<!--
Copyright 2026 Stanford University, NVIDIA Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Creating memories after startup

Realm can't create a memory after startup today. This note records why, what two current limitations need it, and what an implementation would have to do: mainly, page in a memory's metadata on demand on every node that sees the memory for the first time.

## Why a new memory is sometimes needed

The transfer planner chooses a path for a copy from its source and destination memories alone (and caches the choice per pair of memories). It never looks at the instances in them. So every instance in a memory must be reachable in every way the memory is reached: by address over a network, by a GPU that pinned it, by other processes that mapped it. Realm enforces this when an instance is created:

- **The range rule.** A memory with storage of its own (sysmem, zero-copy, a framebuffer) only takes an external buffer that lies inside that storage (`MemoryImpl::external_buffer_in_storage`).
- **The layout rule.** Each memory declares which types of layout pieces its instances may use, and the channels that claim paths to it must handle all of them (`MemoryImpl::layout_piece_types`).

An external resource whose properties match no existing memory then has nowhere to go. The fix is a memory with the right properties. But most runs never need it, and a memory that exists shows up in everyone's machine queries. So the memory should only be created when it is first needed, and Realm can't do that yet. Two cases need it now:

1. **CUDA arrays with UCX.** A CUDA array has no linear address, so it can only live in a memory that nothing reaches by address. Arrays go in the GPU's `GPU_DYNAMIC_MEM`. But UCX registers that memory on demand for GPUDirect RDMA (`-ucx:bindcuda`, on by default), and remote writes then reach instances in it by address. So `GPUDynamicFBMemory::attempt_register_external_resource` refuses a CUDA array while the memory is bound to a network. Today that means only under UCX: GASNet-EX and MPI don't bind on-demand segments. The workaround is `-ucx:bindcuda 0`, at the cost of staging every remote copy to or from GPU memory through host memory. The fix is a separate, never-bound memory per GPU for arrays (zero-size, no network segment, claimed by the GPU channels), created when the first array is registered on that GPU.
2. **User-pinned host buffers outside zero-copy memory.** `ExternalCudaPinnedHostResource` (and the HIP equivalent) suggest zero-copy memory, which is shared by range (with networks, and with other processes through IPC or fabric handles). A buffer outside it falls back to `ext_sysmem`, which no GPU channel claims. So the buffer works, but copies between it and a GPU go through an extra staging buffer, and GPU tasks have no affinity to it. The fix is a never-shared memory per node for user-pinned buffers (zero-size, no segment, treated as pinned by every GPU), created on first use.

## Why Realm can't do it today

Realm freezes the machine at startup, so that every node can plan any copy locally without asking anyone:

- **Per-node memory tables.** Every node keeps a table of every node's memories (`Node::memories`), indexed by the memory index in the memory's ID. Instance IDs carry that index too. The tables are filled from the startup announcements (`MachineImpl::parse_node_announce_data`), and `RuntimeImpl::get_memory_impl` reads them without a lock.
- **Remote memory objects built from the owner's data.** A remote node's entry holds the memory's kind and size. If the memory is reachable over RDMA, the entry is a network-specific subclass built from the owner's registration (`NetworkModule::create_remote_memory`), so even its type depends on the owner.
- **Fixed channel paths.** Each node plans copies using its own copies of every other node's channels (`NODE_ANNOUNCE_DMA_CHANNEL`), each with a path list fixed at startup. A memory created later is in none of them.
- **A fixed query model.** `MachineImpl` builds the queryable machine from processor-memory affinities and from the memory tables, at startup. `Machine::MachineUpdateSubscriber` is declared, but nothing ever fires it.

Growing a table at runtime is easy, since every existing index stays valid. The hard part is that **handles can reach a node before the description of their memory does**:

- `suggested_memory()` and `create_external_instance()` return their handles synchronously.
- The application can send a handle anywhere (task arguments, user data, through a third node), and none of those routes is ordered after an announcement from the memory's owner.
- A receiving node uses the table as soon as it sees the handle. For example, issuing a copy looks up every instance at once (`TransferOperation::start_or_defer`, then `TransferDesc::check_analysis_preconditions`), before the copy's own precondition. `RuntimeImpl::get_instance_impl` asserts that the memory's entry exists.

Holding a handle back until every node has acknowledged the new memory would mean blocking inside `suggested_memory()` or the creation call. That is a hidden wait inside Realm, which must not happen, since it would preempt a task.

## What an implementation needs: paging in memory metadata on demand

Each node must be able to meet a memory it has never heard of and fetch its description from its owner before anything needs it.

1. **Tables that can grow while being read.** `Node::memories`, on every node, needs a structure that can be appended to while other threads read it without a lock. Examples are a chunked table like `DynamicTable`, or one whose capacity is reserved at startup.
2. **Placeholder entries.** On first sight of an unknown memory index, in `get_memory_impl` and `get_instance_impl`, a node installs a placeholder entry. Two threads may get there at once, so installing it must be race-safe. A placeholder is enough to hold the bookkeeping for instances in the memory, which is all `get_instance_impl` needs.
3. **Fetching the description.** The placeholder sends an asynchronous request to the memory's owner (the owner is in the ID), much like the request for instance metadata. The owner answers with:
   - the memory's kind and size;
   - its registration data for each network;
   - the paths its channels have to and from the memory;
   - its processor-memory affinities.
   
   The natural hook is the instance metadata request. Copy analysis already waits for it, so either the response carries the memory's description, or `request_metadata` also waits for the description to arrive.
4. **Entries that can absorb RDMA information later.** A remote memory's object type can't change once other threads hold pointers to it. So either the placeholder takes in the registration data when it arrives (published atomically), or the RDMA-specific parts move out of the subclass into a field that is filled in later.
5. **Answers before the description arrives.** `Memory::kind()` and `Memory::capacity()` answer synchronously; today an unknown memory reports `NO_MEMKIND`. Every caller of `get_memory_impl` that needs the description synchronously has to be audited and made to wait, without blocking on an event. Examples are the planner's kind-based path checks and the RDMA checks through `get_remote_addr`.
6. **Channel paths that can grow.** The owner adds paths for the new memory to its own channels. Every other node adds them to its copies of those channels when the description arrives, synchronized with planners reading them. The path cache is keyed by pairs of memories, so a new memory only adds new pairs. And a new memory that isn't an intermediate buffer doesn't change the best path between existing ones.
7. **The query model.** When the description arrives, add the memory and its affinities to `MachineImpl` and invalidate its query caches. Optionally fire `MachineUpdateSubscriber::memory_updated(..., THING_ADDED, ...)`.
8. **Optional eager broadcast.** The owner may also broadcast the description when it creates the memory. That only narrows the window: the broadcast isn't ordered with handle delivery any more than an announcement is, so steps 2 and 3 are still needed.

Memories would still never be destroyed before shutdown, which keeps all of this append-only.

## A cheaper alternative, if only queries matter

For memories whose existence can be decided at startup, like the two above, there is a much smaller option. Create them at startup like every other memory, but keep them out of the query model until first use:

- Flag them as hidden in the startup announcement.
- Skip hidden memories in the two places the query model picks up memories (`MachineImpl::add_proc_mem_affinity` and `enumerate_mem_mem_affinities`), and hold their processor-memory affinities back.
- When the first instance is created in one, broadcast a message once that adds it and its affinities to every node's query model.

Every node knows the memory from startup, so no handle can arrive before its entry, and none of steps 1 to 6 is needed. The cost is that these memories exist, unused, in every run.
