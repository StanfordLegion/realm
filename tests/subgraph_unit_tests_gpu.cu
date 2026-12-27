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

// Kernels for the GPU subgraph tests: a kernel that waits a while and then
// writes a value, so that tests can tell whether the host ran ahead of the
// device and whether dependents saw the device's writes.

#include "realm/realm_config.h"

#ifdef REALM_USE_CUDA
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>

#if defined(REALM_USE_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
__device__ static long long global_timer_ticks()
{
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
static long long timer_ticks(long long ns) { return ns; }
#else
// the shader clock varies in frequency, the wall clock does not; its rate (in
// kHz) is a property of the device
__device__ static long long global_timer_ticks() { return wall_clock64(); }
static long long timer_ticks(long long ns)
{
  int device = 0, rate_khz = 0;
  if((hipGetDevice(&device) != hipSuccess) ||
     (hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, device) !=
      hipSuccess) ||
     (rate_khz <= 0)) {
    fprintf(stderr, "cannot query the device's wall clock rate\n");
    abort();
  }
  return (ns * rate_khz) / 1000000;
}
#endif

// After spin_ticks ticks of the timer, *dst = (src ? *src : 0) + add.
__global__ void spin_add_kernel(int *dst, const int *src, int add,
                                long long spin_ticks)
{
  const long long start = global_timer_ticks();
  while(global_timer_ticks() - start < spin_ticks)
    ;
  const int v = src ? *src : 0;
  *dst = v + add;
}

extern "C" void subgraph_gpu_spin_add(void *stream, int *dst, const int *src, int add,
                                      long long spin_ns)
{
  const long long spin_ticks = timer_ticks(spin_ns);
#ifdef REALM_USE_CUDA
  spin_add_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, add,
                                                                  spin_ticks);
  cudaError_t err = cudaGetLastError();
  if(err != cudaSuccess) {
    fprintf(stderr, "kernel launch failed: %s\n", cudaGetErrorString(err));
    abort();
  }
#else
  spin_add_kernel<<<1, 1, 0, static_cast<hipStream_t>(stream)>>>(dst, src, add,
                                                                 spin_ticks);
  hipError_t err = hipGetLastError();
  if(err != hipSuccess) {
    fprintf(stderr, "kernel launch failed: %s\n", hipGetErrorString(err));
    abort();
  }
#endif
}

// The same on a stream Realm does not know about. It is created on first use,
// for the device current then, and kept: destroying it could wait for its work.
extern "C" void subgraph_gpu_spin_add_other_stream(int *dst, const int *src, int add,
                                                   long long spin_ns)
{
#ifdef REALM_USE_CUDA
  static cudaStream_t stream = nullptr;
  const bool ok = stream || (cudaStreamCreate(&stream) == cudaSuccess);
#else
  static hipStream_t stream = nullptr;
  const bool ok = stream || (hipStreamCreate(&stream) == hipSuccess);
#endif
  if(!ok) {
    fprintf(stderr, "cannot create a stream\n");
    abort();
  }
  subgraph_gpu_spin_add(stream, dst, src, add, spin_ns);
}
