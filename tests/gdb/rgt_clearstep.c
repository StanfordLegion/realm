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
 * Preloaded into the gdb of the tests on FreeBSD (LD_PRELOAD, by the
 * gdb-clearstep wrapper that tests/gdb/CMakeLists.txt writes): before gdb
 * resumes a process (PT_CONTINUE, PT_STEP, PT_SYSCALL, PT_TO_SCE, PT_TO_SCX,
 * PT_DETACH), clears the trace flag of each of its threads that has it set
 * (PT_CLEARSTEP), but a thread whose step is under way.  gdb sets the flag
 * itself, with PT_STEP, for the thread it steps, and the step is under way
 * until gdb reads an event of that thread's (PT_LWPINFO): in between, gdb
 * may continue the process again, as it does after taking an event of
 * another thread's (one it defers, or its own SIGSTOP), so that the stepped
 * thread finishes its step.
 *
 * FreeBSD's kernel clears a thread's trace flag at the trap that ends a
 * PT_STEP only if it sees DR6.BS.  In the CI's FreeBSD VM, on Azure's Intel
 * runners, now and then it doesn't (REALM_GDB.md, "A stray single-step
 * trap"), and the flag left set would trap after the thread's next
 * instruction, once gdb resumes it: in the middle of `continue`, `finish`,
 * `next`, or a function call gdb makes.  Cleared, it can't.
 *
 * For the tests: `rgt_clearstep_cleared` counts the flags found set and
 * cleared; `rgt_clearstep_enabled` (1) turns it off when 0, and
 * rgt_clearstep_now(PID) clears them at once (for the tests that set a trace
 * flag on purpose).  With $RGT_CLEARSTEP_LOG set to a file name, each one is
 * logged there too.  Neither the variable nor LD_PRELOAD's entry for this
 * library passes on to the programs gdb runs.
 */
#include <sys/types.h>
#include <sys/ptrace.h>
#include <machine/psl.h>
#include <machine/reg.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int rgt_clearstep_enabled = 1;
long rgt_clearstep_cleared = 0;

static int (*real_ptrace)(int, pid_t, caddr_t, int);
static int log_fd = -1;

/* The threads whose PT_STEP is under way (gdb steps one at a time). */
#define MAX_STEPPING 64
static lwpid_t stepping[MAX_STEPPING];
static int num_stepping;

static int is_stepping(lwpid_t lwp)
{
  for(int i = 0; i < num_stepping; i++)
    if(stepping[i] == lwp)
      return 1;
  return 0;
}

static void step_over(lwpid_t lwp)
{
  for(int i = 0; i < num_stepping; i++)
    if(stepping[i] == lwp)
      stepping[i--] = stepping[--num_stepping];
}

/* Take this library's entry out of LD_PRELOAD (a list separated by colons
   or spaces). */
static void unpreload(void)
{
  const char *list = getenv("LD_PRELOAD");
  Dl_info info;
  if(list == NULL || !dladdr((void *)unpreload, &info) || info.dli_fname == NULL)
    return;
  const char *self = strrchr(info.dli_fname, '/');
  self = self ? self + 1 : info.dli_fname;
  char *rest = malloc(strlen(list) + 1);
  if(rest == NULL)
    return;
  rest[0] = '\0';
  char *copy = strdup(list);
  if(copy == NULL) {
    free(rest);
    return;
  }
  for(char *save, *entry = strtok_r(copy, ": ", &save); entry != NULL;
      entry = strtok_r(NULL, ": ", &save)) {
    const char *base = strrchr(entry, '/');
    if(strcmp(base ? base + 1 : entry, self) == 0)
      continue;
    if(rest[0] != '\0')
      strcat(rest, ":");
    strcat(rest, entry);
  }
  if(rest[0] != '\0')
    setenv("LD_PRELOAD", rest, 1);
  else
    unsetenv("LD_PRELOAD");
  free(copy);
  free(rest);
}

__attribute__((constructor)) static void rgt_clearstep_init(void)
{
  real_ptrace = (int (*)(int, pid_t, caddr_t, int))dlsym(RTLD_NEXT, "ptrace");
  const char *log = getenv("RGT_CLEARSTEP_LOG");
  if(log != NULL && log[0] != '\0')
    log_fd = open(log, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
  unsetenv("RGT_CLEARSTEP_LOG");
  unpreload();
}

static const char *resume_name(int req)
{
  switch(req) {
  case PT_CONTINUE:
    return "PT_CONTINUE";
  case PT_STEP:
    return "PT_STEP";
  case PT_SYSCALL:
    return "PT_SYSCALL";
  case PT_TO_SCE:
    return "PT_TO_SCE";
  case PT_TO_SCX:
    return "PT_TO_SCX";
  case PT_DETACH:
    return "PT_DETACH";
  default:
    return NULL;
  }
}

/* Clear the trace flag of every thread of `pid` (a process or one of its
   threads) that has it set, but those whose step is under way. */
static void clear_steps(pid_t pid, const char *before)
{
  int n = real_ptrace(PT_GETNUMLWPS, pid, NULL, 0);
  if(n <= 0)
    return;
  lwpid_t *lwps = calloc(n, sizeof *lwps);
  if(lwps == NULL)
    return;
  n = real_ptrace(PT_GETLWPLIST, pid, (caddr_t)lwps, n);
  for(int i = 0; i < n; i++) {
    struct reg r;
    if(is_stepping(lwps[i]))
      continue;
    if(real_ptrace(PT_GETREGS, lwps[i], (caddr_t)&r, 0) == -1 || !(r.r_rflags & PSL_T))
      continue;
    if(real_ptrace(PT_CLEARSTEP, lwps[i], NULL, 0) == -1)
      continue;
    rgt_clearstep_cleared++;
    if(log_fd >= 0) {
      char line[160];
      int len = snprintf(line, sizeof line,
                         "rgt_clearstep: gdb %d cleared the trace flag of LWP %d at "
                         "%#lx, before %s\n",
                         (int)getpid(), (int)lwps[i], (unsigned long)r.r_rip, before);
      if(len > 0)
        (void)write(log_fd, line,
                    (size_t)len < sizeof line ? (size_t)len : sizeof line - 1);
    }
  }
  free(lwps);
}

int rgt_clearstep_now(pid_t pid)
{
  long before = rgt_clearstep_cleared;
  clear_steps(pid, "rgt_clearstep_now");
  return (int)(rgt_clearstep_cleared - before);
}

/* The thread a request for `pid` (a process or one of its threads) is for:
   for a process, the one whose event was reported (as the kernel takes). */
static lwpid_t thread_of(pid_t pid)
{
  struct ptrace_lwpinfo pl;
  if(real_ptrace(PT_LWPINFO, pid, (caddr_t)&pl, sizeof pl) == -1)
    return -1;
  return pl.pl_lwpid;
}

int ptrace(int req, pid_t pid, caddr_t addr, int data)
{
  int saved = errno;
  if(req == PT_LWPINFO) {
    int ret = real_ptrace(req, pid, addr, data);
    /* (An event of the thread's: its step is over.) */
    struct ptrace_lwpinfo *pl = (struct ptrace_lwpinfo *)addr;
    if(ret == 0 &&
       data >= (int)(offsetof(struct ptrace_lwpinfo, pl_event) + sizeof pl->pl_event) &&
       pl->pl_event == PL_EVENT_SIGNAL)
      step_over(pl->pl_lwpid);
    return ret;
  }
  const char *name = resume_name(req);
  lwpid_t stepped = -1;
  if(name != NULL) {
    if(req == PT_DETACH)
      num_stepping = 0;
    if(req == PT_STEP) {
      stepped = thread_of(pid);
      step_over(stepped);
    }
    if(rgt_clearstep_enabled)
      clear_steps(pid, name);
    errno = saved;
  }
  int ret = real_ptrace(req, pid, addr, data);
  if(ret == 0 && stepped != -1 && num_stepping < MAX_STEPPING)
    stepping[num_stepping++] = stepped;
  return ret;
}
