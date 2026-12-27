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

// Nothing is registered on behalf of an external instance: transfers and
// tasks reach it through whatever registrations its memory advertises.  A
// memory whose storage is registered with a network (e.g. sysmem with
// -ll:ext_sysmem 0) or pinned for a GPU must therefore refuse an external
// buffer that lies outside that storage, rather than let remote writes or GPU
// kernels use a registration that does not cover the buffer.  The memory
// created for external instances (-ll:ext_sysmem 1, the default) has no
// storage or registrations and accepts any buffer.
//
// An external instance whose precondition has not triggered is created later,
// through the memory's allocate_storage_immediate; that path must register
// the resource the same way.

#include "realm/mem_impl.h"
#include "realm/inst_impl.h"
#include "realm/inst_layout.h"
#include "realm/network.h"
#include "realm/event_impl.h"
#include "test_mock.h"

#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <vector>

namespace Realm {
  extern RuntimeImpl *runtime_singleton;
}

using namespace Realm;

class ExternalBufferRegistrationTest : public ::testing::Test {
protected:
  static constexpr size_t kMemSize = 4096;
  static constexpr size_t kElemSize = 8;

  void SetUp() override
  {
    runtime_ = std::make_unique<MockRuntimeImplWithEventFreeList>();
    runtime_->init(1);
    Realm::runtime_singleton = runtime_.get();

    storage_.resize(kMemSize);
    elsewhere_.resize(kMemSize);
  }

  void TearDown() override
  {
    // these instances never became valid, so nothing else frees their metadata
    for(RegionInstanceImpl *inst : insts_) {
      delete inst->metadata.layout;
      inst->metadata.layout = nullptr;
      delete inst->metadata.ext_resource;
      inst->metadata.ext_resource = nullptr;
    }
    insts_.clear();
    mem_.reset();
    Realm::runtime_singleton = nullptr;
    runtime_->finalize();
    runtime_.reset();
  }

  // a system memory over 'storage_', whose segment is optionally bound to a
  //  (fake) network
  void make_memory(bool bound_to_network, NetworkSegmentInfo::FlagsType flags = 0)
  {
    segment_.assign(NetworkSegmentInfo::HostMem, storage_.data(), kMemSize,
                    0 /*memextra*/, flags);
    if(bound_to_network) {
      int rdma_info = 0;
      segment_.add_rdma_info(fake_network(), &rdma_info, sizeof(rdma_info));
    }
    mem_ = std::make_unique<LocalCPUMemory>(runtime_.get(), mem_id(), kMemSize,
                                            /*numa_node=*/0, Memory::SYSTEM_MEM,
                                            storage_.data(), &segment_,
                                            /*enable_ipc=*/false);
  }

  // what -ll:ext_sysmem 1 creates: no storage, no segment
  void make_ext_sysmem()
  {
    mem_ = std::make_unique<LocalCPUMemory>(runtime_.get(), mem_id(), 0 /*size*/,
                                            /*numa_node=*/-1, Memory::SYSTEM_MEM, nullptr,
                                            nullptr, /*enable_ipc=*/false);
  }

  static Memory mem_id()
  {
    return ID::make_memory(/*owner=*/0, /*mem_idx=*/0).convert<Memory>();
  }

  // NetworkSegment only uses the network as a key here
  static NetworkModule *fake_network()
  {
    static char dummy;
    return reinterpret_cast<NetworkModule *>(&dummy);
  }

  static InstanceLayoutGeneric *make_layout(size_t bytes)
  {
    InstanceLayout<1, int> *layout = new InstanceLayout<1, int>();
    const int elems = static_cast<int>(bytes / kElemSize);
    InstanceLayoutGeneric::FieldLayout field_layout;
    field_layout.list_idx = 0;
    field_layout.rel_offset = 0;
    field_layout.size_in_bytes = kElemSize;
    AffineLayoutPiece<1, int> *piece = new AffineLayoutPiece<1, int>();
    piece->bounds = Rect<1, int>(0, elems - 1);
    piece->offset = 0;
    piece->strides[0] = kElemSize;
    layout->space = piece->bounds;
    layout->fields[0] = field_layout;
    layout->piece_lists.resize(1);
    layout->piece_lists[0].pieces.push_back(piece);
    layout->bytes_used = bytes;
    layout->alignment_reqd = 1;
    return layout;
  }

  // asks the memory to take an external resource (which the instance then
  //  owns) under a layout of 'bytes' bytes - on failure, 'reason_' says why
  bool register_resource(ExternalInstanceResource *res, size_t bytes, size_t &inst_offset)
  {
    RegionInstanceImpl *impl = mem_->new_instance(ProfilingRequestSet());
    insts_.push_back(impl);
    impl->metadata.layout = make_layout(bytes);
    impl->metadata.ext_resource = res;
    reason_.clear();
    return mem_->attempt_register_external_resource(impl, inst_offset, reason_);
  }

  // asks the memory to take an external buffer [base, base+bytes)
  bool register_external(const char *base, size_t bytes, size_t &inst_offset)
  {
    return register_resource(
        new ExternalMemoryResource(reinterpret_cast<uintptr_t>(base), bytes, false),
        bytes, inst_offset);
  }

  bool register_external(const char *base, size_t bytes)
  {
    size_t inst_offset;
    return register_external(base, bytes, inst_offset);
  }

  bool reason_mentions(const char *text) const
  {
    return reason_.find(text) != std::string::npos;
  }

  // creates an external instance in 'mem' whose precondition triggers (or is
  //  poisoned) only after the creation request, and returns it once the
  //  memory has acted on the trigger - the instance's metadata is then valid,
  //  so the instance cleans it up itself
  static RegionInstanceImpl *create_deferred(MemoryImpl &mem,
                                             ExternalInstanceResource *res, size_t bytes,
                                             bool poisoned = false)
  {
    RegionInstanceImpl *impl = mem.new_instance(ProfilingRequestSet());
    impl->metadata.layout = make_layout(bytes);
    impl->metadata.ext_resource = res;
    impl->metadata.need_alloc_result = false;
    impl->metadata.need_notify_dealloc = false;
    Event precondition = GenEventImpl::create_genevent()->current_event();
    EXPECT_EQ(MemoryImpl::ALLOC_DEFERRED,
              mem.allocate_storage_deferrable(impl, false /*!need_alloc_result*/,
                                              precondition));
    GenEventImpl::trigger(precondition, poisoned);
    return impl;
  }

  RegionInstanceImpl *create_deferred(const char *base, size_t bytes)
  {
    return create_deferred(
        *mem_,
        new ExternalMemoryResource(reinterpret_cast<uintptr_t>(base), bytes, false),
        bytes);
  }

  std::unique_ptr<MockRuntimeImplWithEventFreeList> runtime_;
  std::vector<char> storage_;
  std::vector<char> elsewhere_;
  NetworkSegment segment_;
  std::unique_ptr<LocalCPUMemory> mem_;
  std::vector<RegionInstanceImpl *> insts_;
  std::string reason_;
};

TEST_F(ExternalBufferRegistrationTest, InsideNetworkRegisteredRangeIsAccepted)
{
  make_memory(true /*bound_to_network*/);
  size_t inst_offset = 0;
  EXPECT_TRUE(register_external(storage_.data() + 512, 1024, inst_offset));
  EXPECT_EQ(inst_offset, 512u);
  EXPECT_TRUE(reason_.empty());
}

TEST_F(ExternalBufferRegistrationTest, OutsideNetworkRegisteredRangeIsRejected)
{
  make_memory(true /*bound_to_network*/);
  EXPECT_FALSE(register_external(elsewhere_.data(), 1024));
  EXPECT_TRUE(reason_mentions("registered with the network"));
  // with -ll:ext_sysmem 0, suggested_memory() is this memory, so the advice
  //  has to name the flag too
  EXPECT_TRUE(reason_mentions("-ll:ext_sysmem 1"));
}

TEST_F(ExternalBufferRegistrationTest, StraddlingNetworkRegisteredEndIsRejected)
{
  make_memory(true /*bound_to_network*/);
  // only the address range is checked - nothing past the end is touched
  EXPECT_FALSE(register_external(storage_.data() + kMemSize - 512, 1024));
  EXPECT_TRUE(reason_mentions("registered with the network"));
}

TEST_F(ExternalBufferRegistrationTest, MemoryNotBoundToNetworkAcceptsAnyBuffer)
{
  make_memory(false /*!bound_to_network*/);
  EXPECT_TRUE(register_external(elsewhere_.data(), 1024));
}

TEST_F(ExternalBufferRegistrationTest, OnDemandRegistrationAcceptsAnyBuffer)
{
  // the network registers whatever range a transfer uses
  make_memory(true /*bound_to_network*/,
              NetworkSegmentInfo::OptionFlags::OnDemandRegistration);
  EXPECT_TRUE(register_external(elsewhere_.data(), 1024));
}

TEST_F(ExternalBufferRegistrationTest, InsideDeviceRegisteredStorageIsAccepted)
{
  make_memory(false /*!bound_to_network*/);
  mem_->device_registered = true;
  size_t inst_offset = 0;
  EXPECT_TRUE(register_external(storage_.data(), kMemSize, inst_offset));
  EXPECT_EQ(inst_offset, 0u);
}

TEST_F(ExternalBufferRegistrationTest, OutsideDeviceRegisteredStorageIsRejected)
{
  make_memory(false /*!bound_to_network*/);
  mem_->device_registered = true;
  EXPECT_FALSE(register_external(elsewhere_.data(), 1024));
  EXPECT_TRUE(reason_mentions("registered for GPU access"));
  EXPECT_FALSE(register_external(storage_.data() + kMemSize - 512, 1024));
  EXPECT_TRUE(reason_mentions("registered for GPU access"));
}

TEST_F(ExternalBufferRegistrationTest, UnsupportedResourceKindIsRejected)
{
  make_memory(false /*!bound_to_network*/);
  size_t inst_offset;
  EXPECT_FALSE(register_resource(
      new ExternalFileResource("unused.dat", REALM_FILE_READ_ONLY), 1024, inst_offset));
  EXPECT_TRUE(reason_mentions("only accepts ExternalMemoryResource"));
}

TEST_F(ExternalBufferRegistrationTest, EmptyBufferIsAccepted)
{
  make_memory(true /*bound_to_network*/);
  mem_->device_registered = true;
  EXPECT_TRUE(register_external(elsewhere_.data(), 0));
}

TEST_F(ExternalBufferRegistrationTest, ExtSysmemAcceptsAnyBuffer)
{
  make_ext_sysmem();
  size_t inst_offset = 0;
  EXPECT_TRUE(register_external(elsewhere_.data(), 1024, inst_offset));
  // with no storage of its own, the "offset" is the buffer's address
  EXPECT_EQ(inst_offset, reinterpret_cast<uintptr_t>(elsewhere_.data()));
}

TEST_F(ExternalBufferRegistrationTest, DeferredCreationRegistersBuffer)
{
  make_memory(true /*bound_to_network*/);
  RegionInstanceImpl *inst = create_deferred(storage_.data() + 512, 1024);
  EXPECT_EQ(inst->metadata.inst_offset, 512u);
}

TEST_F(ExternalBufferRegistrationTest, DeferredCreationInExtSysmem)
{
  // the deferred path used to assert that the memory had a base address
  make_ext_sysmem();
  RegionInstanceImpl *inst = create_deferred(elsewhere_.data(), 1024);
  EXPECT_EQ(inst->metadata.inst_offset, reinterpret_cast<uintptr_t>(elsewhere_.data()));
}

TEST_F(ExternalBufferRegistrationTest, DeferredFileCreationOpensFile)
{
  // file memories used to refuse every deferred external creation
  FileMemory file_mem(runtime_.get(),
                      ID::make_memory(/*owner=*/0, /*mem_idx=*/1).convert<Memory>());
  RegionInstanceImpl *inst = create_deferred(
      file_mem, new ExternalFileResource("/dev/null", REALM_FILE_READ_ONLY), 1024);
  ASSERT_EQ(inst->metadata.inst_offset, 0u);
  EXPECT_NE(inst->metadata.find_mem_specific<FileMemory::OpenFileInfo>(), nullptr);
  file_mem.unregister_external_resource(inst); // closes the file
}

TEST_F(ExternalBufferRegistrationTest, PoisonedDeferredFileCreationIsCancelled)
{
  // ...and treated a poisoned precondition as a failure, which aborts when no
  //  profiling response was requested, rather than as a cancellation
  FileMemory file_mem(runtime_.get(),
                      ID::make_memory(/*owner=*/0, /*mem_idx=*/1).convert<Memory>());
  RegionInstanceImpl *inst = create_deferred(
      file_mem, new ExternalFileResource("/dev/null", REALM_FILE_READ_ONLY), 1024,
      true /*poisoned*/);
  EXPECT_EQ(inst->metadata.inst_offset, RegionInstanceImpl::INSTOFFSET_FAILED);
  EXPECT_EQ(inst->metadata.find_mem_specific<FileMemory::OpenFileInfo>(), nullptr);
}

using ExternalBufferRegistrationDeathTest = ExternalBufferRegistrationTest;

TEST_F(ExternalBufferRegistrationDeathTest, DeferredCreationChecksRegisteredRange)
{
  // the deferred path used to accept any host buffer without the check
  make_memory(true /*bound_to_network*/);
  EXPECT_DEATH(create_deferred(elsewhere_.data(), 1024),
               "external instance creation failed");
}
