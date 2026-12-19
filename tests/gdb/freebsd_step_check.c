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

/*
 * How often does a PT_STEP leave the trace flag set, on this FreeBSD/amd64
 * machine?  (See REALM_GDB.md, "A stray single-step trap".)  No gdb, no
 * Realm: this single-steps a looping thread, with other threads making
 * system calls and sleeping meanwhile, and after each trap reads the
 * thread's eflags.  The kernel clears the trace flag at the trap only if it
 * sees DR6.BS (amd64 trap.c), so a flag still set ("stuck") is a step whose
 * DR6.BS was lost below the guest.  "preset" counts flags set before a step
 * (none should be).  Informational: it exits 0 unless it couldn't run.
 *
 *   freebsd_step_check [STEPS [HELPERS]]
 *
 * Built and run by the gdb-freebsd CI jobs (.github/workflows/ci.yml).
 */
#include <sys/types.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <machine/psl.h>
#include <machine/reg.h>
#include <err.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static volatile unsigned long sink;

static void *helper(void *arg)
{
  struct timespec ts = {0, 50000};
  (void)arg;
  for(;;) {
    for(int i = 0; i < 200; i++)
      sink += getpid();
    nanosleep(&ts, NULL);
  }
  return NULL;
}

static void child(int helpers)
{
  pthread_t t;
  for(int i = 0; i < helpers; i++)
    pthread_create(&t, NULL, helper, NULL);
  if(ptrace(PT_TRACE_ME, 0, NULL, 0) == -1)
    err(1, "PT_TRACE_ME");
  raise(SIGSTOP);
  for(;;)
    __asm__ __volatile__("1: add $1, %%rax\n\t"
                         "xor %%rcx, %%rcx\n\t"
                         "mov %%rax, %%rdx\n\t"
                         "jmp 1b\n\t" ::
                             : "rax", "rcx", "rdx", "memory");
}

int main(int argc, char **argv)
{
  long steps = argc > 1 ? atol(argv[1]) : 1000000;
  int helpers = argc > 2 ? atoi(argv[2]) : 3;
  long preset = 0, stuck = 0, other = 0;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  pid_t pid = fork();
  if(pid == -1)
    err(1, "fork");
  if(pid == 0)
    child(helpers);
  int status;
  if(waitpid(pid, &status, 0) != pid || !WIFSTOPPED(status))
    errx(1, "the child didn't stop");
  struct ptrace_lwpinfo pl;
  if(ptrace(PT_LWPINFO, pid, (caddr_t)&pl, sizeof pl) == -1)
    err(1, "PT_LWPINFO");
  lwpid_t lwp = pl.pl_lwpid; /* (the thread that raised SIGSTOP) */
  struct reg r;
  int sig = 0;
  for(long i = 0; i < steps; i++) {
    if(ptrace(PT_GETREGS, lwp, (caddr_t)&r, 0) == -1)
      err(1, "PT_GETREGS");
    if(r.r_rflags & PSL_T)
      preset++;
    if(ptrace(PT_STEP, lwp, (caddr_t)1, sig) == -1)
      err(1, "PT_STEP");
    sig = 0;
    for(;;) {
      if(waitpid(pid, &status, 0) != pid)
        err(1, "waitpid");
      if(!WIFSTOPPED(status))
        errx(1, "the child ended");
      if(ptrace(PT_LWPINFO, pid, (caddr_t)&pl, sizeof pl) == -1)
        err(1, "PT_LWPINFO");
      if(pl.pl_lwpid == lwp)
        break;
      /* (A helper's event: let it go.) */
      if(ptrace(PT_CONTINUE, pid, (caddr_t)1, 0) == -1)
        err(1, "PT_CONTINUE");
    }
    if(!(pl.pl_flags & PL_FLAG_SI) || pl.pl_siginfo.si_signo != SIGTRAP ||
       pl.pl_siginfo.si_code != TRAP_TRACE) {
      other++;
      if((pl.pl_flags & PL_FLAG_SI) && pl.pl_siginfo.si_signo != SIGTRAP)
        sig = pl.pl_siginfo.si_signo;
      continue;
    }
    if(ptrace(PT_GETREGS, lwp, (caddr_t)&r, 0) == -1)
      err(1, "PT_GETREGS");
    if(r.r_rflags & PSL_T) {
      stuck++;
      if(stuck <= 10)
        printf("stuck: step %ld, rip %#lx, rflags %#lx\n", i, (unsigned long)r.r_rip,
               (unsigned long)r.r_rflags);
      /* (Clear it, as a debugger would have to.) */
      r.r_rflags &= ~PSL_T;
      if(ptrace(PT_SETREGS, lwp, (caddr_t)&r, 0) == -1)
        err(1, "PT_SETREGS");
    }
  }
  /* (PT_KILL: a SIGKILL doesn't wake a process stopped for its tracer.) */
  if(ptrace(PT_KILL, pid, NULL, 0) == -1)
    err(1, "PT_KILL");
  waitpid(pid, &status, 0);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  printf("freebsd_step_check: %ld steps in %.1f s: %ld left the trace flag set (stuck), "
         "%ld began with it set, %ld stopped for something else\n",
         steps, (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9, stuck, preset,
         other);
  return 0;
}
