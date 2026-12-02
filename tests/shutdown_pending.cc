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

#include "realm.h"
#include "realm/profiling.h"

#ifdef REALM_USE_CUDA
#include "realm/cuda/cuda_module.h"
#include <cuda.h>
#endif

#ifdef REALM_USE_HIP
#include "realm/hip/hip_module.h"
#include <hip/hip_runtime.h>
#endif

#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>

using namespace Realm;

#ifdef REALM_USE_CUDA
extern void launch_shutdown_spin_kernel(uint64_t t_ns, CUstream stream);
#endif
#ifdef REALM_USE_HIP
extern void launch_shutdown_spin_kernel(uint64_t t_ns, unifiedHipStream_t *stream);
#endif

enum
{
  TOP_LEVEL_TASK = Processor::TASK_ID_FIRST_AVAILABLE + 0,
  IO_DELAY_TASK,
  PROF_RESPONSE_CPU_TASK,
  COPY_PROF_RESPONSE_CPU_TASK,
  CHAIN_PROF_RESPONSE_CPU_TASK,
  LEAK_RESPAWN_CPU_TASK,
  LEAK_SCHED_LOCK_IO_TASK,
  GPU_SPIN_TASK,
  PROF_RESPONSE_GPU_TASK,
};

enum TestMode
{
  MODE_IO = 0,
  MODE_COPY_PROF_RESPONSE,
  MODE_GPU_SPIN,
  MODE_GPU_PROF_RESPONSE,
  MODE_GPU_FOLLOWUP_PROF,
  MODE_GPU_CHAINED_PROF,
  MODE_LEAK_RESPAWN,
  MODE_LEAK_SCHED_LOCK,
};

struct DelayTaskArgs {
  UserEvent body_done;
  uint64_t delay_ns;
};

struct CopyTriggerArgs {
  UserEvent body_done;
  UserEvent trigger_copy;
  Event copy_done;
  uint64_t delay_ns;
};

struct CopyProfArgs {
  RegionInstance src;
  RegionInstance dst;
};

struct ChainProfArgs {
  Processor gpu;
  Processor cpu;
  uint64_t delay_ns;
  int remaining;
};

struct TopLevelArgs {
  TestMode mode;
  uint64_t delay_ns;
};

static constexpr int CHAIN_DEPTH = 4;

static std::atomic<int> io_tasks_completed{0};
static std::atomic<int> cpu_prof_responses{0};

void io_delay_task(const void *args, size_t arglen, const void *userdata, size_t userlen,
                   Processor p)
{
  assert(arglen == sizeof(DelayTaskArgs));
  const DelayTaskArgs *da = static_cast<const DelayTaskArgs *>(args);
  da->body_done.trigger();
  std::this_thread::sleep_for(std::chrono::nanoseconds(da->delay_ns));
  io_tasks_completed.fetch_add(1);
}

void prof_response_cpu_task(const void *args, size_t arglen, const void *userdata,
                            size_t userlen, Processor p)
{
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  cpu_prof_responses.fetch_add(1);
}

void io_copy_trigger_task(const void *args, size_t arglen, const void *userdata,
                          size_t userlen, Processor p)
{
  assert(arglen == sizeof(CopyTriggerArgs));
  const CopyTriggerArgs *ca = static_cast<const CopyTriggerArgs *>(args);
  ca->body_done.trigger();
  // Sleep long enough for the CPU proc's initial shutdown flush NOP to finish
  //  while this IO worker stays active, then trigger the copy and wait (without
  //  suspending the worker) until the copy completes and spawns its CPU
  //  profiling response.
  std::this_thread::sleep_for(std::chrono::nanoseconds(ca->delay_ns));
  ca->trigger_copy.trigger();
  while(!ca->copy_done.has_triggered())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  io_tasks_completed.fetch_add(1);
}

void copy_prof_response_cpu_task(const void *args, size_t arglen, const void *userdata,
                                 size_t userlen, Processor p)
{
  ProfilingResponse resp(args, arglen);
  assert(resp.user_data_size() == sizeof(CopyProfArgs));
  const CopyProfArgs *ca = static_cast<const CopyProfArgs *>(resp.user_data());
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  ca->src.destroy();
  ca->dst.destroy();
  cpu_prof_responses.fetch_add(1);
}

void leak_respawn_cpu_task(const void *args, size_t arglen, const void *userdata,
                           size_t userlen, Processor p)
{
  // Intentional leak: self-respawns at INT_MIN priority so flush NOPs can still
  //  run between respawns (completing one non-NOP task per round).  Shutdown
  //  must hit the stagnant-round limit and abort with "pending operations
  //  during shutdown!" instead of looping forever.
  (void)p.spawn(LEAK_RESPAWN_CPU_TASK, nullptr, 0, Processor::get_current_finish_event(),
                INT_MIN);
}

void leak_sched_lock_io_task(const void *args, size_t arglen, const void *userdata,
                             size_t userlen, Processor p)
{
  assert(arglen == sizeof(DelayTaskArgs));
  const DelayTaskArgs *da = static_cast<const DelayTaskArgs *>(args);
  // Intentional leak: holds the scheduler lock while blocking forever on an
  //  untriggered UserEvent.  On a multi-worker IO proc, shutdown must not hang
  //  in wait_for_idle_workers() and must abort with pending operations.
  Processor::enable_scheduler_lock();
  da->body_done.trigger();
  UserEvent never = UserEvent::create_user_event();
  never.wait();
  Processor::disable_scheduler_lock();
}

#if defined(REALM_USE_CUDA) || defined(REALM_USE_HIP)
void gpu_spin_task(const void *args, size_t arglen, const void *userdata, size_t userlen,
                   Processor p)
{
  assert(arglen == sizeof(DelayTaskArgs));
  const DelayTaskArgs *da = static_cast<const DelayTaskArgs *>(args);
#ifdef REALM_USE_CUDA
  Cuda::set_task_ctxsync_required(false);
  CUstream stream = Cuda::get_task_cuda_stream();
#else
  Hip::set_task_ctxsync_required(false);
  unifiedHipStream_t *stream = Hip::get_task_hip_stream();
#endif
  assert(stream != nullptr);
  if(da->delay_ns > 0)
    launch_shutdown_spin_kernel(da->delay_ns, stream);
  if(da->body_done.exists())
    da->body_done.trigger();
}

void chain_prof_response_cpu_task(const void *args, size_t arglen, const void *userdata,
                                  size_t userlen, Processor p)
{
  ProfilingResponse resp(args, arglen);
  assert(resp.user_data_size() == sizeof(ChainProfArgs));
  const ChainProfArgs *ca = static_cast<const ChainProfArgs *>(resp.user_data());
  cpu_prof_responses.fetch_add(1);
  if(ca->remaining > 0) {
    ChainProfArgs next{ca->gpu, ca->cpu, ca->delay_ns, ca->remaining - 1};
    ProfilingRequestSet prs;
    prs.add_request(ca->cpu, CHAIN_PROF_RESPONSE_CPU_TASK, &next, sizeof(next))
        .add_measurement<ProfilingMeasurements::OperationTimelineGPU>();
    DelayTaskArgs da{UserEvent::NO_USER_EVENT, ca->delay_ns};
    (void)ca->gpu.spawn(GPU_SPIN_TASK, &da, sizeof(da), prs);
  }
}

void prof_response_gpu_task(const void *args, size_t arglen, const void *userdata,
                            size_t userlen, Processor p)
{
  ProfilingResponse resp(args, arglen);
  assert(resp.user_data_size() == sizeof(DelayTaskArgs));
  const DelayTaskArgs *da = static_cast<const DelayTaskArgs *>(resp.user_data());
#ifdef REALM_USE_CUDA
  Cuda::set_task_ctxsync_required(false);
  CUstream stream = Cuda::get_task_cuda_stream();
#else
  Hip::set_task_ctxsync_required(false);
  unifiedHipStream_t *stream = Hip::get_task_hip_stream();
#endif
  assert(stream != nullptr);
  if(da->delay_ns > 0)
    launch_shutdown_spin_kernel(da->delay_ns, stream);
  da->body_done.trigger();
}
#endif

void top_level_task(const void *args, size_t arglen, const void *userdata, size_t userlen,
                    Processor p)
{
  assert(arglen == sizeof(TopLevelArgs));
  const TopLevelArgs *ta = static_cast<const TopLevelArgs *>(args);

  UserEvent body_done = UserEvent::create_user_event();
  DelayTaskArgs da{body_done, ta->delay_ns};

  if(ta->mode == MODE_IO) {
    Processor io = Machine::ProcessorQuery(Machine::get_machine())
                       .local_address_space()
                       .only_kind(Processor::IO_PROC)
                       .first();
    assert(io.exists());
    // Attach a profiling response on the CPU proc so draining the concurrent IO
    // worker also exercises the follow-up NOP flush pass.
    ProfilingRequestSet prs;
    prs.add_request(p, PROF_RESPONSE_CPU_TASK)
        .add_measurement<ProfilingMeasurements::OperationTimeline>();
    (void)io.spawn(IO_DELAY_TASK, &da, sizeof(da), prs);
    body_done.wait();
    return;
  }

  if(ta->mode == MODE_COPY_PROF_RESPONSE) {
    Processor io = Machine::ProcessorQuery(Machine::get_machine())
                       .local_address_space()
                       .only_kind(Processor::IO_PROC)
                       .first();
    assert(io.exists());
    Memory sysmem = Machine::MemoryQuery(Machine::get_machine())
                        .local_address_space()
                        .only_kind(Memory::SYSTEM_MEM)
                        .first();
    assert(sysmem.exists());
    RegionInstance src, dst;
    Rect<1> bounds(0, 1023);
    std::map<FieldID, size_t> fields{{0, sizeof(int)}};
    Event e1 = RegionInstance::create_instance(src, sysmem, bounds, fields, 0,
                                               ProfilingRequestSet());
    Event e2 = RegionInstance::create_instance(dst, sysmem, bounds, fields, 0,
                                               ProfilingRequestSet());
    Event::merge_events(e1, e2).wait();

    // Gate a DMA copy on a UserEvent triggered by an IO worker that remains
    // active past the CPU proc's initial flush NOP, so the copy completes and
    // spawns its CPU profiling response during shutdown and requires a
    // follow-up flush round.
    UserEvent trigger_copy = UserEvent::create_user_event();
    std::vector<CopySrcDstField> srcs(1), dsts(1);
    srcs[0].set_field(src, 0, sizeof(int));
    dsts[0].set_field(dst, 0, sizeof(int));
    CopyProfArgs ca{src, dst};
    ProfilingRequestSet prs;
    prs.add_request(p, COPY_PROF_RESPONSE_CPU_TASK, &ca, sizeof(ca))
        .add_measurement<ProfilingMeasurements::OperationTimeline>();
    Event copy_done = bounds.copy(srcs, dsts, prs, trigger_copy);
    CopyTriggerArgs cta{body_done, trigger_copy, copy_done, ta->delay_ns};
    (void)io.spawn(IO_DELAY_TASK, &cta, sizeof(cta));
    body_done.wait();
    return;
  }

  if(ta->mode == MODE_LEAK_RESPAWN) {
    (void)p.spawn(LEAK_RESPAWN_CPU_TASK, nullptr, 0, Event::NO_EVENT, INT_MIN);
    return;
  }

  if(ta->mode == MODE_LEAK_SCHED_LOCK) {
    Processor io = Machine::ProcessorQuery(Machine::get_machine())
                       .local_address_space()
                       .only_kind(Processor::IO_PROC)
                       .first();
    assert(io.exists());
    (void)io.spawn(LEAK_SCHED_LOCK_IO_TASK, &da, sizeof(da));
    body_done.wait();
    return;
  }

#if defined(REALM_USE_CUDA) || defined(REALM_USE_HIP)
  Processor gpu = Machine::ProcessorQuery(Machine::get_machine())
                      .local_address_space()
                      .only_kind(Processor::TOC_PROC)
                      .first();
  assert(gpu.exists());

  if(ta->mode == MODE_GPU_SPIN) {
    (void)gpu.spawn(GPU_SPIN_TASK, &da, sizeof(da));
    body_done.wait();
  } else if(ta->mode == MODE_GPU_PROF_RESPONSE) {
    // Request an InstanceAllocResult profiling response routed to a GPU
    // processor: the caller cannot obtain the response task's Realm finish
    // event and can only wait on a UserEvent triggered inside its body.
    Memory sysmem = Machine::MemoryQuery(Machine::get_machine())
                        .local_address_space()
                        .only_kind(Memory::SYSTEM_MEM)
                        .first();
    assert(sysmem.exists());
    ProfilingRequestSet prs;
    prs.add_request(gpu, PROF_RESPONSE_GPU_TASK, &da, sizeof(da))
        .add_measurement<ProfilingMeasurements::InstanceAllocResult>();
    RegionInstance inst;
    Rect<1> bounds(0, 15);
    std::map<FieldID, size_t> fields{{0, sizeof(int)}};
    Event e = RegionInstance::create_instance(inst, sysmem, bounds, fields, 0, prs);
    e.wait();
    body_done.wait();
    inst.destroy();
  } else if(ta->mode == MODE_GPU_FOLLOWUP_PROF) {
    // Request OperationTimelineGPU so the profiling response on the CPU
    // processor is spawned only when the GPUWorkFence completes during shutdown.
    ProfilingRequestSet prs;
    prs.add_request(p, PROF_RESPONSE_CPU_TASK)
        .add_measurement<ProfilingMeasurements::OperationTimelineGPU>();
    (void)gpu.spawn(GPU_SPIN_TASK, &da, sizeof(da), prs);
    body_done.wait();
  } else if(ta->mode == MODE_GPU_CHAINED_PROF) {
    // Multi-level chain: GPU task -> CPU profiling response -> next GPU task.
    ChainProfArgs ca{gpu, p, ta->delay_ns, CHAIN_DEPTH - 1};
    ProfilingRequestSet prs;
    prs.add_request(p, CHAIN_PROF_RESPONSE_CPU_TASK, &ca, sizeof(ca))
        .add_measurement<ProfilingMeasurements::OperationTimelineGPU>();
    (void)gpu.spawn(GPU_SPIN_TASK, &da, sizeof(da), prs);
    body_done.wait();
  }
#else
  assert(false && "GPU test mode requested in non-GPU build");
#endif
}

int main(int argc, char **argv)
{
#if defined(REALM_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
  // ROCm multiplexes streams onto GPU_MAX_HW_QUEUES (default 4) hardware
  //  queues per priority, so with Realm's 12 task streams the flush NOP can
  //  land on the spin task's queue and be serialized behind its kernel, which
  //  hides the race these tests exercise - ask for more queues unless the
  //  user has already chosen a value
  setenv("GPU_MAX_HW_QUEUES", "16", 0 /*!overwrite*/);
#endif

  Runtime rt;
  rt.init(&argc, &argv);

  TopLevelArgs ta{MODE_IO, 150000000ULL}; // 150 ms
  for(int i = 1; i < argc; i++) {
    if(strcmp(argv[i], "-mode") == 0 && i + 1 < argc) {
      const char *m = argv[++i];
      if(strcmp(m, "io") == 0)
        ta.mode = MODE_IO;
      else if(strcmp(m, "copy_prof_response") == 0)
        ta.mode = MODE_COPY_PROF_RESPONSE;
      else if(strcmp(m, "gpu_spin") == 0)
        ta.mode = MODE_GPU_SPIN;
      else if(strcmp(m, "gpu_prof_response") == 0)
        ta.mode = MODE_GPU_PROF_RESPONSE;
      else if(strcmp(m, "gpu_followup_prof") == 0)
        ta.mode = MODE_GPU_FOLLOWUP_PROF;
      else if(strcmp(m, "gpu_chained_prof") == 0)
        ta.mode = MODE_GPU_CHAINED_PROF;
      else if(strcmp(m, "leak_respawn") == 0)
        ta.mode = MODE_LEAK_RESPAWN;
      else if(strcmp(m, "leak_sched_lock") == 0)
        ta.mode = MODE_LEAK_SCHED_LOCK;
      else {
        fprintf(stderr, "unknown -mode: %s\n", m);
        return 1;
      }
    } else if(strcmp(argv[i], "-delay_ms") == 0 && i + 1 < argc) {
      ta.delay_ns = static_cast<uint64_t>(atoll(argv[++i])) * 1000000ULL;
    }
  }

  Processor::register_task_by_kind(Processor::LOC_PROC, false /*!global*/, TOP_LEVEL_TASK,
                                   CodeDescriptor(top_level_task), ProfilingRequestSet())
      .wait();
  Processor::register_task_by_kind(
      Processor::LOC_PROC, false /*!global*/, PROF_RESPONSE_CPU_TASK,
      CodeDescriptor(prof_response_cpu_task), ProfilingRequestSet())
      .wait();
  if(ta.mode == MODE_COPY_PROF_RESPONSE) {
    Processor::register_task_by_kind(
        Processor::LOC_PROC, false /*!global*/, COPY_PROF_RESPONSE_CPU_TASK,
        CodeDescriptor(copy_prof_response_cpu_task), ProfilingRequestSet())
        .wait();
  }
  if(ta.mode == MODE_LEAK_RESPAWN) {
    Processor::register_task_by_kind(
        Processor::LOC_PROC, false /*!global*/, LEAK_RESPAWN_CPU_TASK,
        CodeDescriptor(leak_respawn_cpu_task), ProfilingRequestSet())
        .wait();
  }
  if(ta.mode == MODE_IO) {
    Processor::register_task_by_kind(Processor::IO_PROC, false /*!global*/, IO_DELAY_TASK,
                                     CodeDescriptor(io_delay_task), ProfilingRequestSet())
        .wait();
  }
  if(ta.mode == MODE_COPY_PROF_RESPONSE) {
    Processor::register_task_by_kind(Processor::IO_PROC, false /*!global*/, IO_DELAY_TASK,
                                     CodeDescriptor(io_copy_trigger_task),
                                     ProfilingRequestSet())
        .wait();
  }
  if(ta.mode == MODE_LEAK_SCHED_LOCK) {
    Processor::register_task_by_kind(
        Processor::IO_PROC, false /*!global*/, LEAK_SCHED_LOCK_IO_TASK,
        CodeDescriptor(leak_sched_lock_io_task), ProfilingRequestSet())
        .wait();
  }
#if defined(REALM_USE_CUDA) || defined(REALM_USE_HIP)
  bool is_gpu_mode =
      (ta.mode == MODE_GPU_SPIN) || (ta.mode == MODE_GPU_PROF_RESPONSE) ||
      (ta.mode == MODE_GPU_FOLLOWUP_PROF) || (ta.mode == MODE_GPU_CHAINED_PROF);
  if(is_gpu_mode) {
    Processor::register_task_by_kind(Processor::TOC_PROC, false /*!global*/,
                                     GPU_SPIN_TASK, CodeDescriptor(gpu_spin_task),
                                     ProfilingRequestSet())
        .wait();
    Processor::register_task_by_kind(
        Processor::TOC_PROC, false /*!global*/, PROF_RESPONSE_GPU_TASK,
        CodeDescriptor(prof_response_gpu_task), ProfilingRequestSet())
        .wait();
    Processor::register_task_by_kind(
        Processor::LOC_PROC, false /*!global*/, CHAIN_PROF_RESPONSE_CPU_TASK,
        CodeDescriptor(chain_prof_response_cpu_task), ProfilingRequestSet())
        .wait();
  }
#endif

  Processor cpu = Machine::ProcessorQuery(Machine::get_machine())
                      .only_kind(Processor::LOC_PROC)
                      .first();
  assert(cpu.exists());

  bool is_runner_rank = Machine::ProcessorQuery(Machine::get_machine())
                            .local_address_space()
                            .only_kind(Processor::LOC_PROC)
                            .first() == cpu;

  Event e = rt.collective_spawn(cpu, TOP_LEVEL_TASK, &ta, sizeof(ta));
  rt.shutdown(e);
  int ret = rt.wait_for_shutdown();

  if(is_runner_rank) {
    if(ta.mode == MODE_IO || ta.mode == MODE_COPY_PROF_RESPONSE) {
      assert(io_tasks_completed.load() == 1);
      assert(cpu_prof_responses.load() == 1);
    } else if(ta.mode == MODE_GPU_FOLLOWUP_PROF) {
      assert(cpu_prof_responses.load() == 1);
    } else if(ta.mode == MODE_GPU_CHAINED_PROF) {
      assert(cpu_prof_responses.load() == CHAIN_DEPTH);
    }
  }
  return ret;
}
