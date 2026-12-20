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
 * Realm.  The kernel clears the trace flag at the trap that ends a step only
 * if it sees DR6.BS (amd64 trap.c), so a flag still set after the trap
 * ("stuck") is a step whose DR6.BS was lost below the guest; "preset"
 * counts flags set before a step (none should be).  Informational: it exits
 * 0 unless it couldn't run.
 *
 *   freebsd_step_check hot STEPS [HELPERS]
 *     single-steps a looping thread over and over, as fast as it can;
 *   freebsd_step_check gdb STEPS [HELPERS [SLEEP_US [STOPPED_US]]]
 *     does what gdb does to run a thread on from a breakpoint: the thread
 *     sleeps SLEEP_US, then hits a breakpoint (int3); with the program
 *     stopped, the PC is put back, STOPPED_US pass, the breakpoint's
 *     instruction is put back, the other threads are suspended, and that
 *     thread alone is stepped (PT_STEP) and checked; then the breakpoint goes
 *     back in and the program runs on.
 *
 * Other threads (HELPERS, 3 by default) make system calls and sleep
 * meanwhile.  Built and run by the gdb-freebsd CI jobs (ci.yml).
 */
#include <sys/types.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <machine/psl.h>
#include <machine/reg.h>
#include <err.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* The breakpoint's function: an instruction to step, then more to run. */
void rgt_check_target(void);
__asm__(".text\n"
        ".globl rgt_check_target\n"
        "rgt_check_target:\n"
        "  push %rbp\n"
        "  mov %rsp, %rbp\n"
        "  pop %rbp\n"
        "  ret\n");

static volatile unsigned long sink;
static long sleep_us;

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

static void child(int helpers, int gdb_like)
{
  pthread_t t;
  for(int i = 0; i < helpers; i++)
    pthread_create(&t, NULL, helper, NULL);
  if(ptrace(PT_TRACE_ME, 0, NULL, 0) == -1)
    err(1, "PT_TRACE_ME");
  raise(SIGSTOP);
  if(gdb_like) {
    for(;;) {
      if(sleep_us > 0)
        usleep(sleep_us);
      rgt_check_target();
    }
  }
  for(;;)
    __asm__ __volatile__("1: add $1, %%rax\n\t"
                         "xor %%rcx, %%rcx\n\t"
                         "mov %%rax, %%rdx\n\t"
                         "jmp 1b\n\t" ::
                             : "rax", "rcx", "rdx", "memory");
}

static pid_t pid;
static lwpid_t lwp;

/* Wait for the next stop, and whose it is. */
static void wait_stop(struct ptrace_lwpinfo *pl)
{
  int status;
  if(waitpid(pid, &status, 0) != pid)
    err(1, "waitpid");
  if(!WIFSTOPPED(status))
    errx(1, "the child ended");
  if(ptrace(PT_LWPINFO, pid, (caddr_t)pl, sizeof *pl) == -1)
    err(1, "PT_LWPINFO");
}

static int is_trap(const struct ptrace_lwpinfo *pl, int code)
{
  return pl->pl_lwpid == lwp && (pl->pl_flags & PL_FLAG_SI) &&
         pl->pl_siginfo.si_signo == SIGTRAP && pl->pl_siginfo.si_code == code;
}

/* Suspend (or resume) every thread but the stepped one. */
static void others(int request)
{
  lwpid_t lwps[256];
  int n = ptrace(PT_GETLWPLIST, pid, (caddr_t)lwps, 256);
  if(n == -1)
    err(1, "PT_GETLWPLIST");
  for(int i = 0; i < n; i++)
    if(lwps[i] != lwp && ptrace(request, lwps[i], NULL, 0) == -1)
      err(1, request == PT_SUSPEND ? "PT_SUSPEND" : "PT_RESUME");
}

static long preset, stuck, other;

/* PT_STEP the thread once, and count what its flag was before and after. */
static void step_and_check(long i)
{
  struct reg r;
  struct ptrace_lwpinfo pl;
  if(ptrace(PT_GETREGS, lwp, (caddr_t)&r, 0) == -1)
    err(1, "PT_GETREGS");
  if(r.r_rflags & PSL_T)
    preset++;
  if(ptrace(PT_STEP, lwp, (caddr_t)1, 0) == -1)
    err(1, "PT_STEP");
  for(;;) {
    wait_stop(&pl);
    if(pl.pl_lwpid == lwp)
      break;
    /* (A helper's event, in hot mode: let it go.) */
    if(ptrace(PT_CONTINUE, pid, (caddr_t)1, 0) == -1)
      err(1, "PT_CONTINUE");
  }
  if(!is_trap(&pl, TRAP_TRACE)) {
    other++;
    return;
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

int main(int argc, char **argv)
{
  int gdb_like = argc > 1 && strcmp(argv[1], "gdb") == 0;
  if(argc < 3 || (!gdb_like && strcmp(argv[1], "hot") != 0))
    errx(2, "usage: %s hot|gdb STEPS [HELPERS [SLEEP_US [STOPPED_US]]]", argv[0]);
  long steps = atol(argv[2]);
  int helpers = argc > 3 ? atoi(argv[3]) : 3;
  sleep_us = argc > 4 ? atol(argv[4]) : 1000;
  long stopped_us = argc > 5 ? atol(argv[5]) : 1000;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  pid = fork();
  if(pid == -1)
    err(1, "fork");
  if(pid == 0)
    child(helpers, gdb_like);
  struct ptrace_lwpinfo pl;
  wait_stop(&pl);
  lwp = pl.pl_lwpid; /* (the thread that raised SIGSTOP) */
  if(!gdb_like) {
    for(long i = 0; i < steps; i++)
      step_and_check(i);
  } else {
    caddr_t bp = (caddr_t)rgt_check_target;
    errno = 0;
    int word = ptrace(PT_READ_I, pid, bp, 0);
    if(word == -1 && errno)
      err(1, "PT_READ_I");
    int trap = (word & ~0xff) | 0xcc;
    if(ptrace(PT_WRITE_I, pid, bp, trap) == -1)
      err(1, "PT_WRITE_I");
    if(ptrace(PT_CONTINUE, pid, (caddr_t)1, 0) == -1)
      err(1, "PT_CONTINUE");
    for(long i = 0; i < steps;) {
      wait_stop(&pl);
      if(!is_trap(&pl, TRAP_BRKPT)) {
        /* (Not the breakpoint: pass a signal on, else let it go.) */
        int sig = (pl.pl_flags & PL_FLAG_SI) && pl.pl_siginfo.si_signo != SIGTRAP
                      ? pl.pl_siginfo.si_signo
                      : 0;
        if(sig == 0 && pl.pl_lwpid == lwp)
          other++;
        if(ptrace(PT_CONTINUE, pid, (caddr_t)1, sig) == -1)
          err(1, "PT_CONTINUE");
        continue;
      }
      struct reg r;
      if(ptrace(PT_GETREGS, lwp, (caddr_t)&r, 0) == -1)
        err(1, "PT_GETREGS");
      r.r_rip = (register_t)bp; /* (back over the int3, as gdb does) */
      if(ptrace(PT_SETREGS, lwp, (caddr_t)&r, 0) == -1)
        err(1, "PT_SETREGS");
      if(stopped_us > 0)
        usleep(stopped_us);
      if(ptrace(PT_WRITE_I, pid, bp, word) == -1)
        err(1, "PT_WRITE_I");
      others(PT_SUSPEND);
      step_and_check(i++);
      if(ptrace(PT_WRITE_I, pid, bp, trap) == -1)
        err(1, "PT_WRITE_I");
      others(PT_RESUME);
      if(ptrace(PT_CONTINUE, pid, (caddr_t)1, 0) == -1)
        err(1, "PT_CONTINUE");
    }
  }
  /* (PT_KILL: a SIGKILL doesn't wake a process stopped for its tracer.  A
     running one, as gdb mode leaves it, takes a SIGKILL.) */
  int status;
  if(ptrace(PT_KILL, pid, NULL, 0) == -1) {
    if(errno != EBUSY)
      err(1, "PT_KILL");
    kill(pid, SIGKILL);
  }
  waitpid(pid, &status, 0);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  printf(
      "freebsd_step_check %s: %ld steps in %.1f s: %ld left the trace flag set (stuck), "
      "%ld began with it set, %ld stopped for something else\n",
      gdb_like ? "gdb" : "hot", steps,
      (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9, stuck, preset, other);
  return 0;
}
