# Copyright 2026 Stanford University, NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stray single-step traps (see REALM_GDB.md, "A stray single-step trap").

gdb steps a thread over a breakpoint with one PT_STEP.  FreeBSD's kernel
clears the thread's trace flag (PSL_T) at the trap that ends the step only
if the CPU's DR6 says it was a single step (DR6.BS, amd64 trap.c).  In CI's
FreeBSD VM (QEMU with KVM, inside the runner's own VM), on the runners with
Intel CPUs under Hyper-V, between about 1 step in 4,000 and 1 in 100,000,
the guest's read of DR6 doesn't reach KVM, and the guest reads a DR6 that
isn't its own, without DR6.BS: the flag stays, the thread traps again after
its next instruction, and gdb, whose step is over, reports that second trap
as a SIGTRAP of the program's ("Trace trap.").  The program itself is fine.
On FreeBSD x86-64 the tests' gdb has rgt_clearstep preloaded, which clears
such a flag before gdb resumes the program (rgt_clearstep.c), so this
doesn't happen there.

This module runs inside gdb.  install() classifies every stop as it happens
(as it looks then: a later function call or command can change it), for
the failures' messages; and, with RGT_STRAY_TRACE_TRAPS=1 (which no CI job
sets now), the tests' drivers continue past a stop that matches the
signature exactly, saying so, once a command that ran the program on
(`run`, `continue`, `signal 0`, in the background too) or a wait for one
ends there:

  - a SIGTRAP with si_code TRAP_TRACE, reported as a plain stop (gdb reports
    breakpoints and watchpoints as BreakpointEvents) for which gdb gives no
    reason of its own (StopEvent.details: the end of a step says
    "end-stepping-range"; with a gdb that has no details, no stop is taken
    for a stray trap);
  - the thread's trace flag clear again (the second trap saw DR6.BS and
    cleared it; one still set is a flag put back by a register write, which
    traps after every instruction, and is reported instead);
  - realm-gdb idle (no window, no registers left to put back, no call);
  - and the thread's pc exactly two instructions past a breakpoint (gdb's
    own, for shared-library events, included), or one past where its
    last stop ended a step: where the trap after the step's instruction left
    it, plus the instruction the stray flag then trapped after.

Only with RGT_STRAY_TRACE_TRAPS=1 in gdb's environment (CI's FreeBSD jobs,
and the harness's self-test): elsewhere such a stop fails the test, as any
unexpected stop does, and the failure message says what it was.

Nothing at module level needs gdb (the drivers import their own modules
outside gdb)."""

import os
import re
import sys

_TRAP_TRACE = 2  # (si_code: FreeBSD's and Linux's alike)
_TF = 0x100      # (x86's trace flag in eflags)

# The latest stop's record (see _classify), a count of stops, and each
# thread's last stop that ended a step: {(pid, lwp): pc}.
_state = {"last": None, "seq": 0, "stepped": {}, "installed": False, "before": []}


def enabled():
    """Whether to continue past stray traps (see the module's docstring)."""
    return os.environ.get("RGT_STRAY_TRACE_TRAPS") == "1"


def install():
    """Classify every stop from now on.  (Once per gdb.)"""
    import gdb
    if not _state["installed"]:
        gdb.events.stop.connect(_on_stop)
        _state["installed"] = True


def mark():
    """A mark of the stops so far, for stray_since."""
    return _state["seq"]


def before_next_stop(fn):
    """Have fn() run at the next stop, before it is classified (the
    harness's self-test changes the thread's registers there)."""
    _state["before"].append(fn)


def _on_stop(event):
    _state["details"] = hasattr(event, "details")
    before, _state["before"] = _state["before"], []
    for fn in before:
        try:
            fn()
        except Exception:
            pass
    try:
        _state["seq"] += 1
        # (Not the last stop's record, should classifying fail.)
        _state["last"] = {"absorb": False, "trace_stop": False, "seq": _state["seq"],
                          "why": "not classified"}
        rec = _classify(event)
        rec["seq"] = _state["seq"]
        _state["last"] = rec
        key = rec.get("thread")
        if key is not None:
            if rec.get("step_end"):
                # (The end of a step, `stepi`'s or `next`'s: one that didn't
                # clear the trace flag would trap after the next instruction.)
                _state["stepped"][key] = rec["pc"]
            else:
                _state["stepped"].pop(key, None)
    except Exception:
        # (A Python error printed here would fail the test for nothing.)
        pass


def _classify(event):
    """{"absorb": bool, "why": str, "trace_stop": bool, ...} for gdb's stop
    event `event`."""
    import gdb
    rec = {"absorb": False, "trace_stop": False, "why": "not a trace trap"}
    if type(event) is not gdb.StopEvent:
        return rec
    details = getattr(event, "details", None)
    # (Why gdb stopped, as MI says it: none, for a SIGTRAP it takes for the
    # program's; "end-stepping-range" at the end of `stepi`, say.)
    reason = None if details is None else details.get("reason", ())
    thread = gdb.selected_thread()
    if thread is None:
        return rec
    rec["thread"] = (thread.inferior.pid, thread.ptid[1])
    try:
        info = gdb.parse_and_eval("$_siginfo")
        signo, code = int(info["si_signo"]), int(info["si_code"])
    except gdb.error:
        return rec
    import signal
    if signo != int(signal.SIGTRAP) or code != _TRAP_TRACE:
        return rec
    rec["trace_stop"] = True
    rec["step_end"] = reason == "end-stepping-range"
    frame = gdb.newest_frame()
    arch = frame.architecture()
    pc = int(frame.pc())
    rec["pc"] = pc
    rec["func"] = frame.name() or "??"
    if "x86-64" not in arch.name() and "i386" not in arch.name():
        rec["why"] = "not x86 ({})".format(arch.name())
        return rec
    try:
        eflags = int(gdb.parse_and_eval("$eflags")) & 0xffffffff
        sp = int(gdb.parse_and_eval("$sp")) & 0xffffffffffffffff
    except gdb.error as e:
        rec["why"] = "registers unreadable ({})".format(e)
        return rec
    rec["eflags"] = eflags
    if reason is None:
        rec["why"] = "this gdb's stop events don't say why it stopped (StopEvent.details)"
        return rec
    if reason not in ((), "signal-received"):
        rec["why"] = "gdb stopped for its own reason ({})".format(reason)
        rec["own_reason"] = True
        return rec
    if eflags & _TF:
        rec["why"] = ("its trace flag is still set (eflags {:#x}): put back by a register "
                      "write after its step (an unwound call, a window's restore), it traps "
                      "after every instruction".format(eflags))
        return rec
    busy = _realm_gdb_busy()
    if busy:
        rec["why"] = "realm-gdb isn't idle ({})".format(busy)
        return rec
    where = _signature(arch, pc, sp, rec["thread"])
    if where is None:
        rec["why"] = "pc {:#x} isn't two instructions past a breakpoint, nor one past a step".format(pc)
        return rec
    rec["absorb"] = True
    rec["why"] = where
    return rec


def _realm_gdb_busy():
    """What realm-gdb (if loaded, in __main__) is in the middle of, if
    anything: a stop then may be its own doing (a SIGINT that cut a step
    short, say)."""
    main = sys.modules.get("__main__")
    if getattr(main, "_window", None) is not None:
        return "a window is open"
    if getattr(main, "_unrestored", None):
        return "registers are left to put back"
    if getattr(main, "_infcall_depth", 0):
        return "a function call runs"
    return None


def _signature(arch, pc, sp, thread):
    """Where the stray trap's step began, if `pc` is exactly where it would
    stop: two instructions past a breakpoint (the step over it, then the
    next), or one past the thread's last step's end."""
    for bp in _breakpoint_addresses():
        first = _sequential(arch, bp)
        if first is not None and pc in _ends(arch, first, sp):
            return "two instructions past the breakpoint at {:#x}".format(bp)
    stepped = _state["stepped"].get(thread)
    if stepped is not None and pc in _ends(arch, stepped, sp):
        return "one instruction past its step's end at {:#x}".format(stepped)
    return None


def _insn(arch, addr):
    """(length, mnemonic) of the instruction at `addr`, as gdb shows it (a
    breakpoint's own instruction, not the trap gdb put there)."""
    try:
        d = arch.disassemble(addr, count=1)[0]
    except Exception:
        return None
    words = d["asm"].split()
    while words and words[0] in _PREFIXES:
        words = words[1:]
    return d["length"], (words[0] if words else ""), d["asm"]


_PREFIXES = ("rep", "repz", "repe", "repnz", "repne", "lock", "bnd", "notrack", "data16",
             "addr32")


def _sequential(arch, addr):
    """The address of the instruction after the one at `addr`, if that one
    can only go on to it (not a jump, call or return)."""
    insn = _insn(arch, addr)
    if insn is None:
        return None
    length, mnem, _ = insn
    if mnem.startswith(("j", "call", "ret", "loop", "syscall", "int", "iret", "sysenter")) or \
            insn[2].split()[0] in _PREFIXES[:5]:
        return None
    return addr + length


def _ends(arch, addr, sp):
    """Where the instruction at `addr` can have left a thread whose stack
    pointer is now `sp`: the next instruction, a direct jump's target, or
    the address a return popped (still just below the stack pointer)."""
    insn = _insn(arch, addr)
    if insn is None:
        return set()
    length, mnem, asm = insn
    nxt = addr + length
    if mnem.startswith("ret"):
        # (`ret $N` popped N bytes more.)
        m = re.search(r"\$?(0x[0-9a-f]+|\d+)\s*$", asm.split(mnem, 1)[1])
        pop = 8 + (int(m.group(1), 0) if m else 0)
        try:
            import gdb
            raw = bytes(gdb.selected_inferior().read_memory(sp - pop, 8))
            return {int.from_bytes(raw, "little")}
        except Exception:
            return set()
    if mnem.startswith(("call", "j", "loop")) and "*" in asm:
        return set()  # (Indirect: no telling where it went.)
    m = re.search(r"\b0x([0-9a-f]+)\b", asm)
    if mnem.startswith("call"):
        return {int(m.group(1), 16)} if m else set()
    if mnem.startswith(("j", "loop")):
        targets = {int(m.group(1), 16)} if m else set()
        return targets | ({nxt} if mnem not in ("jmp", "jmpq") else set())
    if mnem.startswith(("int", "iret", "sysenter")):
        return set()
    if asm.split()[0] in _PREFIXES[:5]:
        return {addr, nxt}  # (A repeated string instruction traps at each round.)
    return {nxt}  # (A `syscall` too: a traced one traps after it.)


def _breakpoint_addresses():
    """The addresses of every enabled breakpoint gdb has inserted: the
    user's, and gdb's own for shared-library events."""
    import gdb
    addrs = set()
    try:
        text = gdb.execute("maint info breakpoints", to_string=True)
    except gdb.error:
        text = ""
    # Num Type Disp Enb Address What, and a breakpoint's locations below it
    # ("1.1 y 0x... in f at ..."): watchpoints and catchpoints have none.
    # A location of a disabled breakpoint shows "y-".
    on = False
    for line in text.splitlines():
        m = re.match(r"^(-?\d+)\s+(.*?)\s+(?:keep|del|dis|dstp)\s+([yn])\s*(0x[0-9a-f]+)?", line)
        if m:
            on = m.group(3) == "y" and _stepped_over(m.group(2))
            if on and m.group(4):
                addrs.add(int(m.group(4), 16))
            continue
        m = re.match(r"^\s*-?\d+\.\d+\s+(\S+)\s+(0x[0-9a-f]+)", line)
        if m and on and m.group(1) == "y":
            addrs.add(int(m.group(2), 16))
    return addrs


def _stepped_over(kind):
    """Whether gdb steps a thread over a breakpoint of type `kind` (as `maint
    info breakpoints` gives it) to resume it: not a watchpoint's or a
    catchpoint's."""
    return "watchpoint" not in kind and "catchpoint" not in kind


def stray_since(seq):
    """The record of the program's stop if it came after mark `seq`, is a
    stray trap to continue past (with that enabled), and the program is still
    stopped there; else None."""
    import gdb
    rec = _state["last"]
    if rec is None or rec["seq"] <= seq or not rec["absorb"] or not enabled():
        return None
    try:
        inferior = gdb.selected_inferior()
        if not inferior.pid or any(t.is_valid() and t.is_running() for t in inferior.threads()):
            return None
    except Exception:
        return None
    return rec


def note(rec):
    """What a driver says as it continues past stray trap `rec` (which it
    then has done: see describe_last)."""
    rec["continued"] = True
    return ("RGT: NOTE: continuing past a stray single-step trap in {} ({:#x}, eflags {:#x}: "
            "{}): see REALM_GDB.md, \"A stray single-step trap\"\n".format(
                rec.get("func"), rec.get("pc", 0), rec.get("eflags", 0), rec["why"]))


def continue_past(cmd="continue", limit=3):
    """For a driver that runs gdb commands itself (`-ex`, typed): run the
    program on with `cmd` (`continue &` after `continue &`) past stray traps
    the latest stop is one of, at most `limit` times, saying so."""
    import gdb
    for _ in range(limit):
        rec = stray_since(0)
        if rec is None:
            return
        sys.stdout.write(note(rec))
        sys.stdout.flush()
        gdb.execute(cmd)


def describe_last():
    """For a failure message: what the latest stop was, if it was a trace
    trap (stray or not), else ""."""
    rec = _state["last"]
    if rec is None or not rec.get("trace_stop") or rec.get("own_reason"):
        return ""
    if rec.get("continued"):
        what = "a stray single-step trap ({}), which the harness continued past".format(
            rec["why"])
    elif rec["absorb"]:
        what = ("a stray single-step trap ({}), which the harness continues past only after "
                "`run`, `continue` or `signal 0`, and only with RGT_STRAY_TRACE_TRAPS=1{}"
                .format(rec["why"], "" if enabled() else " (unset here)"))
    else:
        what = "a single-step trap that isn't a stray one: {}".format(rec["why"])
    return "\n(the last stop, in {} at {:#x}, was {}: see REALM_GDB.md, \"A stray single-step trap\")".format(
        rec.get("func"), rec.get("pc", 0), what)
