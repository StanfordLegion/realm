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

// The transfer planner picks paths from the source and destination memories
// alone, so every instance in a memory must be reachable every way the memory
// is shared.  A memory with storage of its own shares that storage as a whole
// (registered with networks, pinned for GPUs, mapped by other processes on
// the node), so it may only hold an external buffer that lies inside that
// storage - e.g. sysmem with -ll:ext_sysmem 0.  The memory created for
// external instances (-ll:ext_sysmem 1, the default) has no storage and
// accepts any buffer.
//
// An external instance whose precondition has not triggered is created later,
// through the memory's allocate_storage_immediate; that path must register
// the resource the same way.
//
// For the same reason, each memory says which types of layout pieces its
// instances may use (affine, unless the memory says otherwise), and creation
// refuses any other layout.

#include "realm/mem_impl.h"
#include "realm/inst_impl.h"
#include "realm/inst_layout.h"
#include "realm/network.h"
#include "realm/event_impl.h"
#include "test_mock.h"

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <random>
#include <sstream>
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

TEST_F(ExternalBufferRegistrationTest, InsideStorageIsAccepted)
{
  make_memory(true /*bound_to_network*/);
  size_t inst_offset = 0;
  EXPECT_TRUE(register_external(storage_.data() + 512, 1024, inst_offset));
  EXPECT_EQ(inst_offset, 512u);
  EXPECT_TRUE(reason_.empty());
}

TEST_F(ExternalBufferRegistrationTest, WholeStorageIsAccepted)
{
  make_memory(false /*!bound_to_network*/);
  size_t inst_offset = 0;
  EXPECT_TRUE(register_external(storage_.data(), kMemSize, inst_offset));
  EXPECT_EQ(inst_offset, 0u);
}

TEST_F(ExternalBufferRegistrationTest, OutsideStorageIsRejected)
{
  make_memory(true /*bound_to_network*/);
  EXPECT_FALSE(register_external(elsewhere_.data(), 1024));
  EXPECT_TRUE(reason_mentions("outside this memory's storage"));
  // with -ll:ext_sysmem 0, suggested_memory() is this memory, so the advice
  //  has to name the flag too
  EXPECT_TRUE(reason_mentions("-ll:ext_sysmem 1"));
}

TEST_F(ExternalBufferRegistrationTest, StraddlingStorageEndIsRejected)
{
  make_memory(true /*bound_to_network*/);
  // only the address range is checked - nothing past the end is touched
  EXPECT_FALSE(register_external(storage_.data() + kMemSize - 512, 1024));
  EXPECT_TRUE(reason_mentions("outside this memory's storage"));
}

TEST_F(ExternalBufferRegistrationTest, MemoryNotBoundToNetworkRejectsOutsideBuffer)
{
  // a memory that no network binds may still be pinned for GPUs or mapped by
  //  other processes on the node, so the rule doesn't ask how it is shared
  make_memory(false /*!bound_to_network*/);
  EXPECT_FALSE(register_external(elsewhere_.data(), 1024));
  EXPECT_TRUE(reason_mentions("outside this memory's storage"));
  EXPECT_TRUE(register_external(storage_.data(), 1024));
}

TEST_F(ExternalBufferRegistrationTest, OnDemandRegistrationRejectsOutsideBuffer)
{
  make_memory(true /*bound_to_network*/,
              NetworkSegmentInfo::OptionFlags::OnDemandRegistration);
  EXPECT_FALSE(register_external(elsewhere_.data(), 1024));
  EXPECT_TRUE(register_external(storage_.data(), 1024));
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

// a path in the temporary directory that is unique to this run of this test
//  (tests may run in parallel processes)
static std::filesystem::path scratch_path(const char *tag)
{
  std::random_device rd;
  std::ostringstream name;
  name << "realm_extbuf_" << tag << "_" << std::hex << rd() << rd();
  return std::filesystem::temp_directory_path() / name.str();
}

// a file that exists for the life of the test (not /dev/null, which Windows
//  doesn't have)
class ScratchFile {
public:
  ScratchFile()
    : path_(scratch_path("file"))
  {
    std::ofstream(path_, std::ios::binary) << "realm";
  }
  ~ScratchFile()
  {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }
  std::string name() const { return path_.string(); }

private:
  std::filesystem::path path_;
};

TEST_F(ExternalBufferRegistrationTest, DeferredFileCreationOpensFile)
{
  // file memories used to refuse every deferred external creation
  ScratchFile file;
  FileMemory file_mem(runtime_.get(),
                      ID::make_memory(/*owner=*/0, /*mem_idx=*/1).convert<Memory>());
  RegionInstanceImpl *inst = create_deferred(
      file_mem, new ExternalFileResource(file.name(), REALM_FILE_READ_ONLY), 1024);
  ASSERT_EQ(inst->metadata.inst_offset, 0u);
  EXPECT_NE(inst->metadata.find_mem_specific<FileMemory::OpenFileInfo>(), nullptr);
  file_mem.unregister_external_resource(inst); // closes the file
}

TEST_F(ExternalBufferRegistrationTest, PoisonedDeferredFileCreationIsCancelled)
{
  // ...and treated a poisoned precondition as a failure, which aborts when no
  //  profiling response was requested, rather than as a cancellation - the
  //  file doesn't exist, so trying to open it would abort the test too
  FileMemory file_mem(runtime_.get(),
                      ID::make_memory(/*owner=*/0, /*mem_idx=*/1).convert<Memory>());
  RegionInstanceImpl *inst = create_deferred(
      file_mem,
      new ExternalFileResource(scratch_path("missing").string(), REALM_FILE_READ_ONLY),
      1024, true /*poisoned*/);
  EXPECT_EQ(inst->metadata.inst_offset, RegionInstanceImpl::INSTOFFSET_FAILED);
  EXPECT_EQ(inst->metadata.find_mem_specific<FileMemory::OpenFileInfo>(), nullptr);
}

using ExternalBufferRegistrationDeathTest = ExternalBufferRegistrationTest;

TEST_F(ExternalBufferRegistrationDeathTest, DeferredCreationChecksStorageRange)
{
  // the deferred path used to accept any host buffer without the check
  make_memory(true /*bound_to_network*/);
  EXPECT_DEATH(create_deferred(elsewhere_.data(), 1024),
               "external instance creation failed");
}

// PieceLayoutTypes::CudaArrayLayoutType, which only CUDA builds define
static constexpr PieceLayoutTypes::LayoutType kCudaArrayType = 3;
static constexpr uint64_t kAffine = uint64_t(1) << PieceLayoutTypes::AffineLayoutType;
static constexpr uint64_t kCudaArray = uint64_t(1) << kCudaArrayType;

// a stand-in for the non-affine pieces (CUDA arrays, HDF5 datasets) that only
//  CUDA and HDF5 builds define - only its type matters here
class FakePiece : public InstanceLayoutPiece<1, int> {
public:
  FakePiece(PieceLayoutTypes::LayoutType type, const Rect<1, int> &bounds)
    : InstanceLayoutPiece<1, int>(type, bounds)
  {}

  InstanceLayoutPiece<1, int> *clone(void) const override
  {
    return new FakePiece(layout_type, bounds);
  }
  size_t calculate_offset(const Point<1, int> &p) const override { return 0; }
  void relocate(size_t base_offset) override {}
  void print(std::ostream &os) const override
  {
    os << "FakePiece(" << int(layout_type) << ")";
  }
  size_t lookup_inst_size() const override { return 0; }
  PieceLookup::Instruction *create_lookup_inst(void *ptr,
                                               unsigned next_delta) const override
  {
    return nullptr;
  }
};

// a layout with one field for each of 'types', whose piece list holds one
//  piece of that type
static InstanceLayoutGeneric *
make_typed_layout(std::initializer_list<PieceLayoutTypes::LayoutType> types)
{
  const Rect<1, int> bounds(0, 7);
  InstanceLayout<1, int> *layout = new InstanceLayout<1, int>();
  layout->space = bounds;
  layout->bytes_used = 64;
  layout->alignment_reqd = 1;
  for(PieceLayoutTypes::LayoutType type : types) {
    const int idx = static_cast<int>(layout->piece_lists.size());
    layout->piece_lists.resize(idx + 1);
    if(type == PieceLayoutTypes::AffineLayoutType) {
      AffineLayoutPiece<1, int> *piece = new AffineLayoutPiece<1, int>();
      piece->bounds = bounds;
      piece->offset = 0;
      piece->strides[0] = 8;
      layout->piece_lists[idx].pieces.push_back(piece);
    } else {
      layout->piece_lists[idx].pieces.push_back(new FakePiece(type, bounds));
    }
    InstanceLayoutGeneric::FieldLayout &field_layout = layout->fields[idx];
    field_layout.list_idx = idx;
    field_layout.rel_offset = 0;
    field_layout.size_in_bytes = 8;
  }
  return layout;
}

// a memory that holds only CUDA array pieces
class ArrayOnlyMemory : public LocalCPUMemory {
public:
  using LocalCPUMemory::LocalCPUMemory;
  uint64_t layout_piece_types(void) const override { return kCudaArray; }
};

using LayoutTypeTest = ExternalBufferRegistrationTest;

TEST_F(LayoutTypeTest, LayoutsReportTheirPieceTypes)
{
  std::unique_ptr<InstanceLayoutGeneric> affine(make_layout(1024));
  EXPECT_EQ(piece_types_in_layout(*affine), kAffine);
  std::unique_ptr<InstanceLayoutGeneric> mixed(
      make_typed_layout({PieceLayoutTypes::AffineLayoutType, kCudaArrayType}));
  EXPECT_EQ(piece_types_in_layout(*mixed), kAffine | kCudaArray);
  InstanceLayout<1, int> empty;
  EXPECT_EQ(piece_types_in_layout(empty), 0u);
  InstanceLayoutOpaque opaque(1024, 16);
  EXPECT_EQ(piece_types_in_layout(opaque), 0u);
}

TEST_F(LayoutTypeTest, PieceTypesFoundForAnyDimensionAndIndexType)
{
  // the helper has to find the layout's dimension and index type itself
  InstanceLayout<2, long long> layout;
  layout.piece_lists.resize(1);
  AffineLayoutPiece<2, long long> *piece = new AffineLayoutPiece<2, long long>();
  piece->bounds =
      Rect<2, long long>(Point<2, long long>(0, 0), Point<2, long long>(3, 3));
  layout.piece_lists[0].pieces.push_back(piece);
  EXPECT_EQ(piece_types_in_layout(layout), kAffine);
}

TEST_F(LayoutTypeTest, MemoriesHoldAffinePiecesByDefault)
{
  make_memory(false /*!bound_to_network*/);
  std::string reason;
  std::unique_ptr<InstanceLayoutGeneric> affine(
      make_typed_layout({PieceLayoutTypes::AffineLayoutType}));
  EXPECT_TRUE(mem_->layout_is_supported(*affine, reason));
  EXPECT_TRUE(mem_->layout_is_supported(InstanceLayoutOpaque(64, 1), reason));
  EXPECT_TRUE(reason.empty());
  std::unique_ptr<InstanceLayoutGeneric> mixed(
      make_typed_layout({PieceLayoutTypes::AffineLayoutType, kCudaArrayType}));
  EXPECT_FALSE(mem_->layout_is_supported(*mixed, reason));
  EXPECT_NE(reason.find("uses CUDA array pieces"), std::string::npos);
  EXPECT_NE(reason.find("only holds instances made of affine pieces"), std::string::npos);
}

TEST_F(LayoutTypeTest, MemoryDecidesWhichTypesItHolds)
{
  ArrayOnlyMemory mem(runtime_.get(), mem_id(), 0 /*size*/, /*numa_node=*/-1,
                      Memory::SYSTEM_MEM, nullptr, nullptr, /*enable_ipc=*/false);
  std::string reason;
  std::unique_ptr<InstanceLayoutGeneric> array(make_typed_layout({kCudaArrayType}));
  EXPECT_TRUE(mem.layout_is_supported(*array, reason));
  std::unique_ptr<InstanceLayoutGeneric> affine(
      make_typed_layout({PieceLayoutTypes::AffineLayoutType}));
  EXPECT_FALSE(mem.layout_is_supported(*affine, reason));
  EXPECT_NE(reason.find("uses affine pieces"), std::string::npos);
  EXPECT_NE(reason.find("only holds instances made of CUDA array pieces"),
            std::string::npos);
}

using LayoutTypeDeathTest = ExternalBufferRegistrationTest;

TEST_F(LayoutTypeDeathTest, CreationWithUnsupportedLayoutFails)
{
  make_memory(false /*!bound_to_network*/);
  RegionInstanceImpl *impl = mem_->new_instance(ProfilingRequestSet());
  insts_.push_back(impl);
  impl->metadata.layout = make_typed_layout({kCudaArrayType});
  impl->metadata.ext_resource = nullptr;
  impl->metadata.need_alloc_result = false;
  impl->metadata.need_notify_dealloc = false;
  // a precondition that never triggers: the layout is checked first, so
  //  creation fails at once rather than waiting on it
  Event never = GenEventImpl::create_genevent()->current_event();
  EXPECT_DEATH(mem_->allocate_storage_deferrable(impl, false, never),
               "instance creation failed in mem .*: the layout uses CUDA array pieces");
}

// a layout that is neither an InstanceLayout<N,T> nor an InstanceLayoutOpaque
class UnknownLayout : public InstanceLayoutGeneric {
public:
  UnknownLayout()
  {
    bytes_used = 64;
    alignment_reqd = 1;
  }
  InstanceLayoutGeneric *clone(void) const override { return new UnknownLayout; }
  void relocate(size_t adjust_amt) override {}
  void print(std::ostream &os) const override { os << "UnknownLayout"; }
  void compile_lookup_program(PieceLookup::CompiledProgram &p) const override
  {
    p.commit_updates();
  }
};

TEST_F(LayoutTypeDeathTest, UnknownLayoutKindIsFatal)
{
  // rather than let a layout whose pieces it can't see through the check
  EXPECT_DEATH(piece_types_in_layout(UnknownLayout()),
               "unknown kind of instance layout: UnknownLayout");
}
