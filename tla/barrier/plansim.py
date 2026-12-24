# Copyright 2026 Stanford University, NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Plan-stabilisation simulator.
#
# A faithful transcription of the state machine in build_new_plan_locked
# (src/realm/barrier_impl.cc, the plan_is_new / last_plan_hash /
# prev_plan_hash / repeat_plan_hash / gather_backoff block), so that a
# proposed change to it can be evaluated against the performance contract
# BEFORE the C++ is touched.
#
# The contract (event.h, and the round-7 response section 0):
#   R1  a REPEATED arrival pattern must be fast  -> "wrong-plan" must be 0
#       and installs must stop.
#   R2  a CHANGED pattern must be correct, recovering within a small integer
#       number of generations.  Latency under alternation does not matter.
#
# It exists because the audit of this state (Finding A) proposed replacing the
# three hashes with a single consecutive-match counter, and the simulation
# showed that BOTH readings of that proposal are worse than what is there -
# see STATE_AUDIT.md.  Run it before changing this logic.

# build_new_plan_locked (barrier_impl.cc:3053-3116), to test what it actually
# does under a steady pattern and under an A,B,A,B alternation.
# Mirrors the code exactly; no behaviour is inferred.

class Owner:
    def __init__(self):
        self.my_epoch = 0
        self.last = 0; self.prev = 0; self.repeat = 0
        self.backoff = 0; self.declines_until_gather = 0
        self.installs = 0; self.skips = 0; self.defers = 0
        self.held = None          # what the nodes actually hold

    def gather(self, h, answered_declaration=True, plan_retired=False):
        plan_is_new = (self.my_epoch == 0) or ((h != self.last) and (h != self.prev))
        if not plan_is_new:
            if answered_declaration:
                self.backoff = 1 if self.backoff == 0 else (self.backoff*2 if self.backoff < 32 else 32)
                self.declines_until_gather = self.backoff
            if not plan_retired:
                if h == self.last:
                    self.skips += 1; return "skip"
                if h != self.repeat:
                    self.repeat = h; self.defers += 1; return "defer"
        else:
            self.backoff = 0; self.declines_until_gather = 0
        # install
        if h != self.last:
            self.prev = self.last; self.last = h
        self.repeat = 0
        self.my_epoch += 1
        self.installs += 1
        self.held = h
        return "install"

def run(name, seq):
    o = Owner(); acts = []; mismatched = 0
    for h in seq:
        a = o.gather(h); acts.append(a[0])
        if o.held != h:            # nodes hold a plan that is not the current pattern
            mismatched += 1
    print("%-14s %s" % (name, "".join(acts)))
    print("%-14s installs=%d skips=%d defers=%d backoff=%d  generations-with-wrong-plan=%d/%d"
          % ("", o.installs, o.skips, o.defers, o.backoff, mismatched, len(seq)))

run("steady A",      ["A"]*16)
run("A,B,A,B",       ["A","B"]*8)
run("A,A,B,B,...",   (["A"]*3 + ["B"]*3)*3)
run("settles to B",  ["A","B","C","B","B","B","B","B","B","B"])

# ---- the replacement Finding A proposed: ONE counter of consecutive
#      identical hashes, stabilised := run_len >= K.  'last' is kept because
#      "what do the nodes hold" is a separate, necessary question.
class Proposed:
    def __init__(self, K=2, gate_install=False):
        self.K = K; self.gate_install = gate_install
        self.last = 0; self.run = 0; self.cur = None
        self.backoff = 0; self.installs = 0; self.skips = 0; self.defers = 0
        self.gathers = 0; self.held = None

    def gather(self, h):
        self.gathers += 1
        if h == self.cur: self.run += 1
        else: self.cur = h; self.run = 1
        stabilised = (self.run >= self.K)
        if stabilised:
            self.backoff = 1 if self.backoff == 0 else (self.backoff*2 if self.backoff < 32 else 32)
        else:
            self.backoff = 0
        if h == self.last:
            self.skips += 1; return "skip"
        if self.gate_install and not stabilised:
            self.defers += 1; return "defer"
        self.last = h; self.held = h; self.installs += 1
        return "install"

def run2(name, seq, **kw):
    o = Proposed(**kw); acts = []; mismatched = 0
    for h in seq:
        a = o.gather(h); acts.append(a[0])
        if o.held != h: mismatched += 1
    print("%-14s %s" % (name, "".join(acts)))
    print("%-14s installs=%d skips=%d defers=%d final-backoff=%d  wrong-plan=%d/%d"
          % ("", o.installs, o.skips, o.defers, o.backoff, mismatched, len(seq)))

print()
print("=== PROPOSED replacement, install ungated ===")
run2("steady A",     ["A"]*16)
run2("A,B,A,B",      ["A","B"]*8)
run2("settles to B", ["A","B","C","B","B","B","B","B","B","B"])
print()
print("=== PROPOSED replacement, install gated on stabilised (K=2) ===")
run2("steady A",     ["A"]*16,                                  gate_install=True)
run2("A,B,A,B",      ["A","B"]*8,                               gate_install=True)
run2("settles to B", ["A","B","C","B","B","B","B","B","B","B"], gate_install=True)
