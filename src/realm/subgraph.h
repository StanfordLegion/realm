/*
 * Copyright 2026 Stanford University, NVIDIA Corporation
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// subgraphs for Realm

#ifndef REALM_SUBGRAPH_H
#define REALM_SUBGRAPH_H

#include "realm/realm_c.h"

#include "realm/event.h"
#include "realm/indexspace.h"
#include "realm/processor.h"
#include "realm/profiling.h"
#include "realm/reservation.h"

namespace Realm {

  // TODO: C equivalent: realm_subgraph_defn_t
  struct SubgraphDefinition;
  struct SubgraphInstantiationProfiling;

  class REALM_PUBLIC_API Subgraph {
  public:
    typedef ::realm_id_t id_t;

    id_t id;
    bool operator<(const Subgraph &rhs) const { return id < rhs.id; }
    bool operator==(const Subgraph &rhs) const { return id == rhs.id; }
    bool operator!=(const Subgraph &rhs) const { return id != rhs.id; }

    static const Subgraph NO_SUBGRAPH;

    bool exists(void) const { return id != 0; }

    static Event create_subgraph(Subgraph &subgraph, const SubgraphDefinition &defn,
                                 const ProfilingRequestSet &prs,
                                 Event wait_on = Event::NO_EVENT);

    // TODO: collective construction

    // Destroys the subgraph once wait_on has triggered. The destroy takes
    // effect at that point: instantiations handled before it are covered
    // (the subgraph goes away once the last of them has released its
    // resources), so "d = destroy(G); e = instantiate(); G.trigger(e)" is
    // valid. Every instantiation must either be issued on the destroying
    // node before the destroy call, or be ordered before wait_on (by its
    // finish event, or something that follows it); instantiating after
    // wait_on has triggered is an error, as is a second destroy while one
    // is pending. The returned event triggers when destruction is complete;
    // it is NO_EVENT if the subgraph could be destroyed immediately. Like
    // every event Realm hands out, a returned event must be chained into
    // the precondition given to Runtime::shutdown (or waited for before
    // it): a destroy not yet in effect at shutdown is an error. Whether an
    // event comes back depends on timing (on whether the last covered
    // instantiation has already released its state), so always chain the
    // result; chaining NO_EVENT costs nothing.
    Event destroy(Event wait_on = Event::NO_EVENT) const;

    // priority_adjust is the priority of the instantiation as a whole. While
    // an instantiation of priority P is executing on a processor, that
    // processor runs only work of priority P or higher (tasks that already
    // started may always resume); a higher-priority instantiation takes
    // precedence over a lower one sharing processors.
    Event instantiate(const void *args, size_t arglen, const ProfilingRequestSet &prs,
                      Event wait_on = Event::NO_EVENT, int priority_adjust = 0) const;

    Event instantiate(const void *args, size_t arglen, const ProfilingRequestSet &prs,
                      const std::vector<Event> &preconditions,
                      std::vector<Event> &postconditions, Event wait_on = Event::NO_EVENT,
                      int priority_adjust = 0) const;

    // Variants with profiling requests for operations of this instantiation
    // (see SubgraphInstantiationProfiling).
    Event instantiate(const void *args, size_t arglen, const ProfilingRequestSet &prs,
                      const SubgraphInstantiationProfiling &profiling,
                      Event wait_on = Event::NO_EVENT, int priority_adjust = 0) const;
    Event instantiate(const void *args, size_t arglen, const ProfilingRequestSet &prs,
                      const SubgraphInstantiationProfiling &profiling,
                      const std::vector<Event> &preconditions,
                      std::vector<Event> &postconditions, Event wait_on = Event::NO_EVENT,
                      int priority_adjust = 0) const;

    // TODO: collective instantiation
  };

  // A subgraph is compiled at creation into per-processor schedules that
  // Realm's task schedulers execute directly, with far lower per-operation
  // overhead than issuing the operations individually. Creation fails
  // fatally, naming the operation and feature, for any definition that uses
  // something the compiled implementation does not support yet; see the
  // notes on each field below for the current restrictions.
  struct REALM_PUBLIC_API SubgraphDefinition {
    SubgraphDefinition();

    // operations permitted in a subgraph:
    //  task spawn
    //  copy/fill
    //  barrier arrival
    //  subgraph instantiation
    //  reservation acquire/release

    // operations not permitted in a subgraph:
    //  instance creation/destruction
    //  subgraph creation/destruction
    //  reservation creation/destruction
    //  barrier creation/destruction
    //  user event creation/triggering
    //  barrier wait (use a precondition)
    //  task registration

    struct TaskDesc {
      TaskDesc(); // initializes all fields
      // currently: proc must be a CPU (LOC_PROC) or CUDA/HIP GPU (TOC_PROC)
      //  of the creating node with task_id registered on it, and priority must
      //  be 0. GPU tasks complete when the work they launched completes; a
      //  task registered with DeferredEffectsProperty (or a stream-aware
      //  prototype) lets GPU tasks after it on the same GPU start as soon as
      //  its function returns, ordered after it on the stream.

      // interpolatable: args
      Processor proc;
      Processor::TaskFuncID task_id;
      ByteArray args;
      int priority /*= 0*/;
      ProfilingRequestSet prs;
    };

    // A copy indirection (some CopyIndirection<N,T>::Base) with the index
    // space type it belongs to, so that CopyDesc can carry indirections for
    // any dimension and coordinate type without being a template. The
    // object it points to must stay valid until Subgraph::create_subgraph
    // returns; the compiled plan keeps what it needs.
    struct IndirectionRef {
      const void *ptr;
      // the (N,T) of the copy's index space, as the DynamicTemplates tag
      // used throughout Realm (NT_TemplateHelper::encode_tag<N,T>())
      DynamicTemplates::TagType type_tag;
    };

    struct CopyDesc {
      CopyDesc(); // initializes all fields

      // Compiled once into a transfer plan and replayed by every
      // instantiation (fresh transfer descriptors each time). The plan
      // depends on the instances, so they must outlive the subgraph.
      // interpolatable: none
      IndexSpaceGeneric space; // type-erase here to avoid template explosion
      std::vector<CopySrcDstField> srcs;
      std::vector<CopySrcDstField> dsts;
      // indirections referenced by the fields' indirect_index, see
      // add_indirection
      std::vector<IndirectionRef> indirects;
      ProfilingRequestSet prs;
      // applied to every destination field that has no reduction of its own
      ReductionOpID redop_id /*= 0*/;
      bool red_fold /*= false*/;
      // added to the instantiation's priority
      int priority /*= 0*/;

      template <int N, typename T>
      CopyDesc &add_indirection(const typename CopyIndirection<N, T>::Base *indirection);
    };

    struct ArrivalDesc {
      ArrivalDesc(); // initializes all fields

      // interpolatable: { barrier, reduce_value }
      Barrier barrier;
      unsigned count /*= 1*/;
      ByteArray reduce_value;
    };

    struct InstantiationDesc {
      InstantiationDesc(); // initializes all fields

      // interpolatable: args
      Subgraph subgraph;
      ByteArray args;
      ProfilingRequestSet prs;
      int priority_adjust;
    };

    struct AcquireDesc {
      AcquireDesc(); // initializes all fields

      // interpolatable: none?
      Reservation rsrv;
      unsigned mode /*= 0*/;
      bool exclusive /*= true*/;
    };

    struct ReleaseDesc {
      ReleaseDesc(); // initializes all fields

      // interpolatable: none?
      Reservation rsrv;
    };

    std::vector<TaskDesc> tasks;
    std::vector<CopyDesc> copies;
    std::vector<ArrivalDesc> arrivals;
    std::vector<InstantiationDesc> instantiations;
    std::vector<AcquireDesc> acquires;
    std::vector<ReleaseDesc> releases;

    // dependencies between subgraph operations and/or external
    //  pre/post-conditions
    // operations are defined by their kind and their index
    // most operations have exactly one input "port" and output "port", but:
    //  arrivals and releases have zero outputs
    //  an instantiation has as many ports as it was defined with (including
    //   the "default port" 0)
    // the same target op/port may be subject to multiple dependencies - the
    //  equivalent of event merging happens behind the scenes

    enum OpKind
    {
      OPKIND_INVALID,
      OPKIND_TASK,
      OPKIND_COPY,
      OPKIND_ARRIVAL,
      OPKIND_INSTANTIATION,
      OPKIND_ACQUIRE,
      OPKIND_RELEASE,
      OPKIND_EXT_PRECOND,
      OPKIND_EXT_POSTCOND,
      OPKIND_COLL_PRECOND,  // these are used to connect subgraph contributions
      OPKIND_COLL_POSTCOND, //  from different ranks in collective construction
    };

    struct Dependency {
      Dependency(); // initializes all fields

      OpKind src_op_kind;
      unsigned src_op_index;
      unsigned src_op_port;
      OpKind tgt_op_kind;
      unsigned tgt_op_index;
      unsigned tgt_op_port;
    };

    std::vector<Dependency> dependencies;

    // interpolation allows values provided at subgraph instantiation time to
    //  overwrite/combine with argument values provided at subgraph creation
    //  time
    // TODO: could use this to allow looking at barrier values?
    // TODO: allow _all_ operation parameters to be interpolated, even if
    //   it means subgraph cannot be pre-compiled?

    struct Interpolation {
      Interpolation(); // initializes all fields

      enum TargetKind
      {
        TARGET_INVALID,

        TARGET_TASK_BASE = OPKIND_TASK << 8,
        TARGET_TASK_ARGS,

        TARGET_COPY_BASE = OPKIND_COPY << 8,

        TARGET_ARRIVAL_BASE = OPKIND_ARRIVAL << 8,
        TARGET_ARRIVAL_BARRIER,
        TARGET_ARRIVAL_VALUE,

        TARGET_INSTANCE_BASE = OPKIND_INSTANTIATION << 8,
        TARGET_INSTANCE_ARGS,

        TARGET_ACQUIRE_BASE = OPKIND_ACQUIRE << 8,

        TARGET_RELEASE_BASE = OPKIND_RELEASE << 8,
      };

      size_t offset; // offset within instantiation args
      size_t bytes;  // size within instantiation args
      TargetKind target_kind;
      unsigned target_index;  // index of operation within its list
      size_t target_offset;   // offset within target field
      ReductionOpID redop_id; // overwrite if 0, reduce apply otherwise
    };

    std::vector<Interpolation> interpolations;

    // concurrency mode - more serial versions may allow the compiled form to
    //  pre-allocate and reuse resources, improving efficiency
    // ONE_SHOT, INSTANTIATION_ORDER and CONCURRENT are implemented;
    //  SERIALIZABLE is rejected at creation. The default is CONCURRENT:
    //  instantiations run independently, ordered only by the events the
    //  application gives them. INSTANTIATION_ORDER starts each one after
    //  the previous one has finished. A ONE_SHOT subgraph may be
    //  instantiated once.
    enum ConcurrencyMode
    {
      ONE_SHOT,            // can only be executed once (e.g. probably not
                           //   worth optimizing)
      INSTANTIATION_ORDER, // implementation may serialize instantiations in
                           //   in the order they were instantiated
      SERIALIZABLE,        // implementations may be serialized, but a later
                           //   instatiation must be able to run even if
                           //   earlier instantiations are waiting for
                           //   satisfaction of their default precondition
      CONCURRENT,          // concurrent execution of instantiations is
                           //   required for correctness
    };

    ConcurrencyMode concurrency_mode;

    // Profiling: a task's prs is honored on every instantiation; see
    //  SubgraphInstantiationProfiling for per-instantiation requests.
    //  Supported measurements for tasks: OperationTimeline,
    //  OperationProcessorUsage, OperationStatus, OperationFinishEvent.

    // longer term possibilites:
    //  conditional execution
    //  loops
    //  local "scratchpad" for small-value-communication
  };

  // Profiling requests for one instantiation, merged with those attached to
  // operations in the definition. Operations are named by their index in the
  // definition's list of that kind.
  struct REALM_PUBLIC_API SubgraphInstantiationProfiling {
    std::vector<std::pair<unsigned, ProfilingRequestSet>> tasks;
    std::vector<std::pair<unsigned, ProfilingRequestSet>> copies;

    bool empty() const { return tasks.empty() && copies.empty(); }
  };

}; // namespace Realm

#include "realm/subgraph.inl"

#endif // ifndef REALM_SUBGRAPH_H
