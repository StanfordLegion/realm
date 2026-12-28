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

// CUDA-specific instance layouts and accessors

#include "realm/cuda/cuda_access.h"

#include "realm/cuda/cuda_module.h"
#include "realm/cuda/cuda_internal.h"

namespace Realm {

  namespace Cuda {
    extern Logger log_gpu;
  };
  using Cuda::log_gpu;

  // finds the gpu with a given cuda device id (logging an error if there is
  //  none)
  static Cuda::GPU *find_gpu_for_external_instance(int cuda_device_id)
  {
    Cuda::CudaModule *mod = get_runtime()->get_module<Cuda::CudaModule>("cuda");
    assert(mod);

    for(Cuda::GPU *gpu : mod->gpus) {
      if(gpu->info->index == cuda_device_id) {
        return gpu;
      }
    }
    log_gpu.error() << "no gpu with device_id=" << cuda_device_id << " found";
    return nullptr;
  }

  // chooses a memory for an external linear buffer [base, base + bytes) on a
  //  given gpu - prefer the dynamic fb, which has no storage of its own and so
  //  takes any buffer, but a normal fb shares its storage as a whole (with
  //  networks and with other processes through CUDA IPC), so it can only take
  //  a buffer that lies inside that storage
  static Memory select_fbmem_for_external_instance(int cuda_device_id, uintptr_t base,
                                                   size_t bytes)
  {
    Cuda::GPU *gpu = find_gpu_for_external_instance(cuda_device_id);
    if(!gpu) {
      return Memory::NO_MEMORY;
    }

    if(gpu->fb_dmem != nullptr) {
      return gpu->fb_dmem->me;
    }

    if(gpu->fbmem != nullptr) {
      std::string reason;
      if(gpu->fbmem->external_buffer_in_storage(base, bytes, reason)) {
        return gpu->fbmem->me;
      }
      log_gpu.info() << "memory " << gpu->fbmem->me
                     << " is unsuitable for this external instance: " << reason;
    }

    return Memory::NO_MEMORY;
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class ExternalCudaMemoryResource
  //

  ExternalCudaMemoryResource::ExternalCudaMemoryResource()
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaMemoryResource))
    , cuda_device_id(-1)
    , base(0)
    , size_in_bytes(0)
    , read_only(false)
  {}

  ExternalCudaMemoryResource::ExternalCudaMemoryResource(int _cuda_device_id,
                                                         uintptr_t _base,
                                                         size_t _size_in_bytes,
                                                         bool _read_only)
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaMemoryResource))
    , cuda_device_id(_cuda_device_id)
    , base(_base)
    , size_in_bytes(_size_in_bytes)
    , read_only(_read_only)
  {}

  ExternalCudaMemoryResource::ExternalCudaMemoryResource(int _cuda_device_id, void *_base,
                                                         size_t _size_in_bytes)
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaMemoryResource))
    , cuda_device_id(_cuda_device_id)
    , base(reinterpret_cast<uintptr_t>(_base))
    , size_in_bytes(_size_in_bytes)
    , read_only(false)
  {}

  ExternalCudaMemoryResource::ExternalCudaMemoryResource(int _cuda_device_id,
                                                         const void *_base,
                                                         size_t _size_in_bytes)
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaMemoryResource))
    , cuda_device_id(_cuda_device_id)
    , base(reinterpret_cast<uintptr_t>(_base))
    , size_in_bytes(_size_in_bytes)
    , read_only(true)
  {}

  bool ExternalCudaMemoryResource::satisfies(const InstanceLayoutGeneric &layout) const
  {
    if(size_in_bytes < layout.bytes_used)
      return false;
    const size_t max_alignment = (base & -base);
    return (layout.alignment_reqd <= max_alignment);
  }

  // returns the suggested memory in which this resource should be created
  Memory ExternalCudaMemoryResource::suggested_memory() const
  {
    return select_fbmem_for_external_instance(cuda_device_id, base, size_in_bytes);
  }

  ExternalInstanceResource *ExternalCudaMemoryResource::clone(void) const
  {
    return new ExternalCudaMemoryResource(cuda_device_id, base, size_in_bytes, read_only);
  }

  void ExternalCudaMemoryResource::print(std::ostream &os) const
  {
    os << "cudamem(dev=" << cuda_device_id << ", base=" << std::hex << base << std::dec
       << ", size=" << size_in_bytes;
    if(read_only)
      os << ", readonly";
    os << ")";
  }

  /*static*/ Serialization::PolymorphicSerdezSubclass<ExternalInstanceResource,
                                                      ExternalCudaMemoryResource>
      ExternalCudaMemoryResource::serdez_subclass;

  ////////////////////////////////////////////////////////////////////////
  //
  // class ExternalCudaArrayResource
  //

  ExternalCudaArrayResource::ExternalCudaArrayResource()
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaArrayResource))
    , cuda_device_id(-1)
    , array(0)
  {}

  ExternalCudaArrayResource::ExternalCudaArrayResource(int _cuda_device_id,
                                                       CUarray_st *_array)
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaArrayResource))
    , cuda_device_id(_cuda_device_id)
    , array(_array)
  {}

  ExternalCudaArrayResource::ExternalCudaArrayResource(int _cuda_device_id,
                                                       cudaArray *_array)
    : ExternalInstanceResource(REALM_HASH_TOKEN(Realm::ExternalCudaArrayResource))
    , cuda_device_id(_cuda_device_id)
    , array(reinterpret_cast<CUarray_st *>(_array))
  {}

  bool ExternalCudaArrayResource::satisfies(const InstanceLayoutGeneric &layout) const
  {
    // the dynamic fb that holds CUDA arrays checks (and explains a failure)
    //  that every piece of the layout is a CudaArrayLayoutPiece - see
    //  GPUDynamicFBMemory::attempt_register_external_resource
    return true;
  }

  // returns the suggested memory in which this resource should be created
  Memory ExternalCudaArrayResource::suggested_memory() const
  {
    // arrays have no linear address, so they can't live in a normal fb, whose
    //  storage is shared by address - only the dynamic fb can hold them (and
    //  only while no network binds it, which it checks)
    Cuda::GPU *gpu = find_gpu_for_external_instance(cuda_device_id);
    if(gpu == nullptr) {
      return Memory::NO_MEMORY;
    }
    if(gpu->fb_dmem == nullptr) {
      log_gpu.error() << "CUDA arrays can only be placed in a GPU's dynamic framebuffer "
                         "memory, which is disabled (-cuda:dynfb 0)";
      return Memory::NO_MEMORY;
    }
    return gpu->fb_dmem->me;
  }

  ExternalInstanceResource *ExternalCudaArrayResource::clone(void) const
  {
    return new ExternalCudaArrayResource(cuda_device_id,
                                         reinterpret_cast<CUarray_st *>(array));
  }

  void ExternalCudaArrayResource::print(std::ostream &os) const
  {
    os << "cudaarray(dev=" << cuda_device_id << ", array=" << std::hex << array
       << std::dec << ")";
  }

  /*static*/ Serialization::PolymorphicSerdezSubclass<ExternalInstanceResource,
                                                      ExternalCudaArrayResource>
      ExternalCudaArrayResource::serdez_subclass;

  ////////////////////////////////////////////////////////////////////////
  //
  // class ExternalCudaPinnedHostResource
  //

  ExternalCudaPinnedHostResource::ExternalCudaPinnedHostResource()
  {
    type_id = REALM_HASH_TOKEN(Realm::ExternalMemoryResource);
  }

  ExternalCudaPinnedHostResource::ExternalCudaPinnedHostResource(uintptr_t _base,
                                                                 size_t _size_in_bytes,
                                                                 bool _read_only)
    : ExternalMemoryResource(_base, _size_in_bytes, _read_only)
  {
    type_id = REALM_HASH_TOKEN(Realm::ExternalMemoryResource);
  }

  ExternalCudaPinnedHostResource::ExternalCudaPinnedHostResource(void *_base,
                                                                 size_t _size_in_bytes)
    : ExternalMemoryResource(_base, _size_in_bytes)
  {
    type_id = REALM_HASH_TOKEN(Realm::ExternalMemoryResource);
  }

  ExternalCudaPinnedHostResource::ExternalCudaPinnedHostResource(const void *_base,
                                                                 size_t _size_in_bytes)
    : ExternalMemoryResource(_base, _size_in_bytes)
  {
    type_id = REALM_HASH_TOKEN(Realm::ExternalMemoryResource);
  }

  // returns the suggested memory in which this resource should be created
  Memory ExternalCudaPinnedHostResource::suggested_memory() const
  {
    // do we have a cuda module and does it have a zcmem?
    Cuda::CudaModule *mod = get_runtime()->get_module<Cuda::CudaModule>("cuda");
    if(mod && mod->zcmem) {
      // the zcmem shares its storage as a whole (with networks, and with
      //  other processes through IPC or fabric handles), so it can only take
      //  a buffer that lies inside that storage
      std::string reason;
      if(mod->zcmem->external_buffer_in_storage(base, size_in_bytes, reason)) {
        return mod->zcmem->me;
      }
      log_gpu.info() << "memory " << mod->zcmem->me
                     << " is unsuitable for this external instance: " << reason;
    }

    // fall through to ExternalMemoryResource, which should suggest a normal
    //  sysmem (i.e. one with no affinity to gpu procs)
    return ExternalMemoryResource::suggested_memory();
  }

  ExternalInstanceResource *ExternalCudaPinnedHostResource::clone(void) const
  {
    return new ExternalCudaPinnedHostResource(base, size_in_bytes, read_only);
  }

  void ExternalCudaPinnedHostResource::print(std::ostream &os) const
  {
    os << "cudahost(base=" << std::hex << base << std::dec;
    os << ", size=" << size_in_bytes;
    if(read_only)
      os << ", readonly";
    os << ")";
  }

  /*static*/ Serialization::PolymorphicSerdezSubclass<ExternalInstanceResource,
                                                      ExternalCudaPinnedHostResource>
      ExternalCudaPinnedHostResource::serdez_subclass;

}; // namespace Realm
