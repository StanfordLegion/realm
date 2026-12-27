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

// Creating a Realm runtime object must fix glibc's malloc arena limit, so that it
//  does not depend on the CPU affinity of the thread that happens to decide it
//  (glibc bug 30945, see set_malloc_arena_limit in runtime_impl.cc).  The test
//  checks this in two ways:
//  - it records the runtime's mallopt(M_ARENA_MAX) calls (this file defines
//    mallopt and passes every call on), which checks the limit on any glibc;
//  - it makes the race deterministic: unpinned threads fill the process up to the
//    arena count at which glibc decides the limit (nine, three on 32-bit hosts,
//    or MALLOC_ARENA_TEST + 1), then a thread born pinned to one CPU asks for an
//    arena (on an affected glibc the limit is computed from its affinity), then
//    more unpinned threads follow.  Every thread stays alive until the arenas are
//    counted, so no arena is free for reuse and each thread should have one of its
//    own.  On an affected glibc without the runtime's limit the pinned thread caps
//    the process at nine arenas; on a glibc without the bug this part passes
//    either way.
//
// Without arguments, MALLOC_ARENA_MAX, MALLOC_ARENA_TEST and GLIBC_TUNABLES must be
//  unset.  Runs with a malloc arena setting in the environment say which:
//  -env-limit N: the environment limits glibc to N arenas, so the runtime must
//    leave the limit alone;
//  -env-arena-test T: the environment sets glibc's arena_test to T, so the
//    runtime's limit must allow T + 1 arenas (at most INT_MAX).
// -calls-only checks only the mallopt call, for an arena_test too large to fill.
//
// Exits with 77 (skipped) where it cannot control the race: malloc is not glibc's
//  (as under sanitizers), there is one CPU, a thread cannot be pinned, other
//  arenas exist when it starts, or GLIBC_TUNABLES is set for a glibc older than
//  2.26, which ignores it.  Fails if creating the runtime object makes an arena.

#include "realm.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#ifdef __GLIBC__
#include <dlfcn.h>
#include <gnu/libc-version.h>
#include <malloc.h>
#include <pthread.h>
#include <sched.h>
#include <sys/sysinfo.h>

namespace {
  // the mallopt(M_ARENA_MAX) calls made so far
  int arena_max_calls = 0;
  int arena_max_value = 0;
}; // namespace

// records mallopt(M_ARENA_MAX) calls, then passes every call on to the next
//  definition (the C library's, or a sanitizer's); exported even when the build
//  hides symbols by default, so that a shared Realm library calls it
extern "C" __attribute__((visibility("default"))) int mallopt(int param,
                                                              int value) __THROW
{
  typedef int (*MalloptFn)(int, int);
  static const MalloptFn next = reinterpret_cast<MalloptFn>(dlsym(RTLD_NEXT, "mallopt"));
  if(param == M_ARENA_MAX) {
    arena_max_calls++;
    arena_max_value = value;
  }
  return (next != nullptr) ? next(param, value) : 0;
}

namespace {
  // unpinned threads started after the pinned one
  const int LATE = 8;

  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
  int allocated = 0;            // threads that have made their first allocation
  bool release = false;         // set once the arenas have been counted
  std::vector<void *> blocks;   // each thread's first allocation
  std::vector<int> thread_cpus; // how many CPUs each thread may run on

  void *thread_body(void *arg)
  {
    const intptr_t index = reinterpret_cast<intptr_t>(arg);
    cpu_set_t mask;
    thread_cpus[index] =
        (sched_getaffinity(0, sizeof(mask), &mask) == 0) ? CPU_COUNT(&mask) : -1;
    // the first allocation attaches this thread to an arena; the block is kept so
    //  the allocation cannot be optimized away
    blocks[index] = malloc(64);
    pthread_mutex_lock(&lock);
    allocated++;
    pthread_cond_broadcast(&cond);
    while(!release)
      pthread_cond_wait(&cond, &lock);
    pthread_mutex_unlock(&lock);
    return nullptr;
  }

  // starts a thread, pinned to the CPUs in 'pin' if given, and waits until it has
  //  made its first allocation, so threads ask for arenas one at a time; returns
  //  0 if it started, else the test's exit code
  int start_thread(int index, const cpu_set_t *pin, pthread_t *thread)
  {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    int ret = 0;
    if(pin != nullptr)
      ret = pthread_attr_setaffinity_np(&attr, sizeof(cpu_set_t), pin);
    if(ret == 0)
      ret = pthread_create(thread, &attr, thread_body,
                           reinterpret_cast<void *>(intptr_t(index)));
    pthread_attr_destroy(&attr);
    if(ret != 0) {
      const bool cannot_pin = (pin != nullptr) && ((ret == EINVAL) || (ret == EPERM));
      printf("%s: cannot start a%s thread: %s\n", cannot_pin ? "SKIP" : "FAIL",
             (pin != nullptr) ? " pinned" : "n unpinned", strerror(ret));
      return cannot_pin ? 77 : 1;
    }
    pthread_mutex_lock(&lock);
    while(allocated <= index)
      pthread_cond_wait(&cond, &lock);
    pthread_mutex_unlock(&lock);
    return 0;
  }

  // malloc_info prints one <heap nr="..."> element per arena
  int count_arenas(void)
  {
    char *text = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&text, &len);
    if(f == nullptr) {
      perror("FAIL: open_memstream");
      exit(1);
    }
    if(malloc_info(0, f) != 0) {
      perror("FAIL: malloc_info");
      exit(1);
    }
    fclose(f);
    int arenas = 0;
    for(const char *p = strstr(text, "<heap nr="); p != nullptr;
        p = strstr(p + 1, "<heap nr="))
      arenas++;
    free(text);
    return arenas;
  }

  bool glibc_older_than(int major, int minor)
  {
    int running_major = 0, running_minor = 0;
    if(sscanf(gnu_get_libc_version(), "%d.%d", &running_major, &running_minor) != 2)
      return false;
    return (running_major < major) ||
           ((running_major == major) && (running_minor < minor));
  }
}; // namespace
#endif

int main(int argc, char **argv)
{
#ifndef __GLIBC__
  printf("SKIP: the C library is not glibc\n");
  return 77;
#else
  int env_limit = 0;
  unsigned long long env_arena_test = 0;
  bool calls_only = false;
  for(int i = 1; i < argc; i++) {
    if((strcmp(argv[i], "-env-limit") == 0) && (i + 1 < argc))
      env_limit = atoi(argv[++i]);
    else if((strcmp(argv[i], "-env-arena-test") == 0) && (i + 1 < argc))
      env_arena_test = strtoull(argv[++i], nullptr, 10);
    else if(strcmp(argv[i], "-calls-only") == 0)
      calls_only = true;
  }

  if((getenv("GLIBC_TUNABLES") != nullptr) && glibc_older_than(2, 26)) {
    printf("SKIP: glibc %s ignores GLIBC_TUNABLES\n", gnu_get_libc_version());
    return 77;
  }
  const int cpus = get_nprocs();
  if(cpus < 2) {
    printf("SKIP: one CPU\n");
    return 77;
  }
  // glibc's NARENAS_FROM_NCORES(1), which is also its default arena_test
  const int per_cpu = (sizeof(long) == 4) ? 2 : 8;
  const unsigned long long arena_test = (env_arena_test > 0) ? env_arena_test : per_cpu;
  // the limit the runtime must set: the arena count at which glibc without the
  //  bug stops creating arenas (mallopt takes an int)
  const int limit = (arena_test < static_cast<unsigned long long>(cpus * per_cpu))
                        ? (cpus * per_cpu)
                    : (arena_test < INT_MAX) ? static_cast<int>(arena_test + 1)
                                             : INT_MAX;
  if(!calls_only && (arena_test > 1000)) {
    printf("FAIL: an arena_test above 1000 needs -calls-only\n");
    return 1;
  }
  // arenas (the main one included) at which glibc decides its limit, and at the
  //  end if each thread gets its own (-calls-only starts no threads)
  const int fill = calls_only ? 0 : (static_cast<int>(arena_test) + 1);
  const int total = fill + 1 + LATE;
  const int cap = (env_limit > 0) ? env_limit : limit;
  const int expect_filled = (fill < cap) ? fill : cap;
  const int expect_end = (total < cap) ? total : cap;

  // the test can control the race only if the main arena is the only one
  const int at_start = count_arenas();

  // creating the runtime object sets the limit; it starts no threads
  const int calls_before = arena_max_calls;
  Realm::Runtime rt;
  const int calls = arena_max_calls - calls_before;
  bool calls_ok = true;
  if(env_limit > 0) {
    if(calls != 0) {
      printf("FAIL: the runtime called mallopt(M_ARENA_MAX, %d), but the environment "
             "gives the limit\n",
             arena_max_value);
      calls_ok = false;
    }
  } else if((calls != 1) || (arena_max_value != limit)) {
    printf("FAIL: expected the runtime to call mallopt(M_ARENA_MAX, %d) once, got %d "
           "calls (the last with %d)\n",
           limit, calls, arena_max_value);
    calls_ok = false;
  }
  if(calls_only) {
    if(calls_ok)
      printf("PASS (mallopt calls only)\n");
    return calls_ok ? 0 : 1;
  }
  // a thread that allocated in there would take the decision out of the test's hands
  const int after_runtime = count_arenas();
  if(after_runtime != at_start) {
    printf("FAIL: creating the runtime object made %d malloc arenas\n",
           after_runtime - at_start);
    return 1;
  }

  int status = 0; // the exit code, once something has gone wrong
  // the pinned thread gets the first CPU this thread may run on
  cpu_set_t mine, one;
  if(sched_getaffinity(0, sizeof(mine), &mine) != 0) {
    // more CPUs than a cpu_set_t holds
    perror("SKIP: sched_getaffinity");
    status = 77;
  }
  int pin_cpu = 0;
  while((status == 0) && (pin_cpu < CPU_SETSIZE) && !CPU_ISSET(pin_cpu, &mine))
    pin_cpu++;
  CPU_ZERO(&one);
  CPU_SET(pin_cpu, &one);

  if((status == 0) && (at_start != 1)) {
    printf("SKIP: %d malloc arenas exist before the test starts, so it cannot control "
           "which thread decides the limit\n",
           at_start);
    status = 77;
  }

  blocks.assign(total, nullptr);
  thread_cpus.assign(total, 0);
  std::vector<pthread_t> threads(total);
  int started = 0;
  // before the limit is decided, each thread that needs an arena makes a new one
  while((status == 0) && (started < fill - at_start)) {
    status = start_thread(started, nullptr, &threads[started]);
    started += (status == 0) ? 1 : 0;
  }
  const int filled = count_arenas();
  // glibc made no arena for the new threads: something else provides malloc
  if((status == 0) && (filled == at_start) && (expect_filled > at_start)) {
    printf("SKIP: malloc is not glibc's (arenas: start=%d filled=%d)\n", at_start,
           filled);
    status = 77;
  }
  const int pinned = started;
  if(status == 0) {
    status = start_thread(started, &one, &threads[started]);
    started += (status == 0) ? 1 : 0;
  }
  if((status == 0) && (thread_cpus[pinned] != 1)) {
    printf("SKIP: the pinned thread may run on %d CPUs\n", thread_cpus[pinned]);
    status = 77;
  }
  const int after_pinned = count_arenas();
  for(int i = 0; (status == 0) && (i < LATE); i++) {
    status = start_thread(started, nullptr, &threads[started]);
    started += (status == 0) ? 1 : 0;
  }
  const int at_end = count_arenas();

  pthread_mutex_lock(&lock);
  release = true;
  pthread_cond_broadcast(&cond);
  pthread_mutex_unlock(&lock);
  for(int i = 0; i < started; i++) {
    pthread_join(threads[i], nullptr);
    free(blocks[i]);
  }
  // a wrong mallopt call fails the test even where the arenas cannot show it
  if(status != 0)
    return calls_ok ? status : 1;

  printf("cpus=%d pinned to cpu %d; limit set=%s; arenas: start=%d filled=%d "
         "after_pinned=%d end=%d expected=%d\n",
         cpus, pin_cpu, (calls > 0) ? "yes" : "no", at_start, filled, after_pinned,
         at_end, expect_end);
  bool arenas_ok = true;
  if(filled != expect_filled) {
    printf("FAIL: %d arenas after the unpinned threads, expected %d\n", filled,
           expect_filled);
    arenas_ok = false;
  } else if(at_end != expect_end) {
    // an affected glibc limits the process to NARENAS_FROM_NCORES(1) arenas, or
    //  to the arenas it has if there are more
    const bool capped = (at_end == ((filled > per_cpu) ? filled : per_cpu));
    printf("FAIL: %d arenas at the end, expected %d%s\n", at_end, expect_end,
           capped ? ": glibc took its arena limit from the thread pinned to one CPU "
                    "(glibc bug 30945)"
                  : "");
    arenas_ok = false;
  }
  if(!calls_ok || !arenas_ok)
    return 1;
  printf("PASS\n");
  return 0;
#endif
}
