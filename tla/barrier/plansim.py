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
#
# ROUND 9 FOUND IT WAS NOT FAITHFUL (E9-08).  'declines_until_gather' was
# written and never read, so the driver gathered on EVERY generation and the
# model had no backoff in it at all - the opposite of the mechanism it exists
# to evaluate.  The withdrawal of Finding A rested on that, so the conclusion
# was RE-DERIVED against the corrected model rather than assumed to survive -
# and it does survive, for the same reason as before: on A,B,A,B the proposed
# single-counter replacement installs on EVERY generation (16 installs in 16)
# where the current state machine installs 3.  That is the plan churn the three
# hashes exist to avoid, and it is the same objection round 8 measured in C++
# when it tried to admit those gatherings (0.67 flush/gen at R=2 against 0.50).
#
# Two things are modelled now that were not: the decline countdown that gates a
# gathering, and the quiet-run decay that clears the backoff (RULINGS.md
# P4/P5).  A conforming generation does not call the gathering logic at all -
# the deviation path is its only caller - which is what lets a quiet run
# forget.

# build_new_plan_locked (barrier_impl.cc:3053-3116), to test what it actually
# does under a steady pattern and under an A,B,A,B alternation.
# Mirrors the code exactly; no behaviour is inferred.

class Owner:
    def __init__(self):
        self.my_epoch = 0
        self.last = 0; self.prev = 0; self.repeat = 0
        self.backoff = 0; self.declines_until_gather = 0
        self.run_quiet = 0; self.forgotten = 0; self.declined = 0
        self.installs = 0; self.skips = 0; self.defers = 0
        self.held = None          # what the nodes actually hold

    # RULINGS.md P4/P5: a long enough run of CONFORMING generations forgets the
    #  backoff.  Without it a few one-off deviations leave it armed for the
    #  barrier's life and delay the next genuine change by up to 32 generations.
    FORGET = 32

    def conforming(self):
        self.run_quiet += 1
        if self.run_quiet >= self.FORGET:
            self.run_quiet = 0
            if self.backoff:
                self.forgotten += 1
            self.backoff = 0
            self.declines_until_gather = 0

    def gather(self, h, answered_declaration=True, plan_retired=False):
        self.run_quiet = 0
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
        if o.held == h:
            # A CONFORMING GENERATION DOES NOT GATHER AT ALL.  The deviation
            #  path is the only caller of the gathering logic, so a generation
            #  whose pattern the nodes already hold simply passes - and it is
            #  what lets a quiet run forget the backoff.
            o.conforming(); acts.append('-')
            continue
        # THE DECLINE COUNTDOWN GATES THE GATHERING, and this is the infidelity
        #  round 9 found (E9-08): 'declines_until_gather' was WRITTEN here and
        #  never READ, so every deviation gathered and the simulator described
        #  a world with no backoff at all - the opposite of the mechanism it
        #  exists to evaluate.  Any conclusion drawn from it about the backoff,
        #  including the withdrawal of audit Finding A, rested on that.
        if o.declines_until_gather > 0:
            o.declines_until_gather -= 1
            o.declined += 1
            acts.append('.')
            mismatched += 1        # still holding the wrong plan, and not asking
            continue
        a = o.gather(h); acts.append(a[0])
        if o.held != h:            # nodes hold a plan that is not the current pattern
            mismatched += 1
    print("%-14s %s" % (name, "".join(acts)))
    print("%-14s installs=%d skips=%d defers=%d declined=%d forgotten=%d backoff=%d"
          "  generations-with-wrong-plan=%d/%d"
          % ("", o.installs, o.skips, o.defers, o.declined, o.forgotten, o.backoff,
             mismatched, len(seq)))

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
