<!--
Copyright 2026 Stanford University, NVIDIA Corporation
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->


# Settled barrier semantics — maintainer rulings

**These are decisions, not proposals.** Each was put to the maintainer and
answered. They are recorded here so that nobody — human or agent — has to
re-derive them, and so that a change that contradicts one is recognisable as
a change to the contract rather than a bug fix.

**If you are an agent working on this barrier implementation: read this file
before proposing a semantic change, and do not relitigate a ruling here.** If
you believe a ruling is wrong, say so explicitly and say why; do not quietly
implement something else. If your change makes one of these statements false,
that is the finding, not an incidental cost.

`event.h` is the normative text for clients. This file is the record of what
was decided and why, including the decisions whose implementation is still
outstanding. Where the two disagree, `event.h` is wrong and should be fixed.

Dated 2026-12-25, extended 2026-12-28. Rulings are grouped by subject; the IDs
are the review rounds they came from (R7-* = round 7 tier 3, Q8-* = round 8,
M-01..M-22 = the maintainer's answers to the merged round-9 question set,
M-23..M-35 = round 10 and the discussion after it, M-36 = round 11,
M-37..M-38 = round 12. M-23 is WITHDRAWN - see the note under P1 - and the
number is retained rather than reused so that an older citation of it is
recognisable).

M-36 IS ONE ID FOR SEVERAL ANSWERS given in one round-11 exchange, which is a
departure from one-id-per-answer and is deliberate: all of them are
CLARIFICATIONS OR NARROWINGS of rulings already recorded, not new rules, and
splitting them would make an existing entry cite a higher id than itself for a
correction to its own wording. They are: the destruction rule's wording ("cause
one generation to trigger", not "complete one generation before destruction",
under L1); M-34's scope narrowed to barrier message protocols; A7's `k+1-j`
with a floor at zero and the invariant that makes it one; and the absence of
any guarantee or query for a recycled slot's phase and poison budget (under
L2). The costed acceptances of M-32 and M-35 were re-confirmed in the same
exchange and are recorded in place rather than renumbered.

---

## 1. The performance contract

This is the contract the implementation owes a caller. It is the standard a
performance finding is judged against, in both directions: a finding outside
it is not a defect, and a finding inside it is, however awkward the fix.

**P1. A repeated arrival pattern must be fast and scalable, and "scalable"
means LATENCY.** (M-21, 2026-12-25.) If the pattern of arrivals repeats from
one generation to the next, the critical path from the last arrival to the
trigger must be **strictly sublinear in N** — o(N). No particular bound is
required: O(log N) is what a radix tree gives, but O(sqrt(N)) or anything else
sublinear satisfies the contract.

**What counts toward that path: a process that must handle k messages
contributes k serialized steps.** This is the whole point of the rule. N
processes unicasting to the owner is O(N) latency even though every send
happens in parallel, because the owner handles them one after another. A
radix-r tree is O(log_r N) because no process handles more than r. So
"no process may handle Omega(N) messages per generation" is not a second rule
to check; it is the thing that MAKES latency linear.

**A PROCESS THAT CONSULTS ON A PERIOD MUST STOP LEAVING AND REJOINING.**
(M-32, 2026-12-28.) The departure hysteresis removes a process from the
owner's notification set once it has been silent for K generations, and doubles
K when the process comes back — so that a process which keeps coming back
converges to staying subscribed. The doubling used to be armed only when the
return landed within a fixed 64-generation window of the departure, which has
an unbounded failure mode: a process consulting on any period LONGER than the
window departs and returns for ever, because the backoff can only grow if the
detector fires and the detector can only fire if the backoff has already grown.
Round 10 measured 68 subscribes and 61 departures over 400 generations at 8
ranks with a period of 80, with all N-1 processes doing it in the same
generation.

**Any return is churn now, whatever the gap.** K then passes any period after
about four cycles and the process stops asking. The maintainer's ruling asked
for *"a simple solution that slightly errs on the side of remaining subscribed
longer, since changing the notification pattern is expensive, but just sending
some extra notifications generally doesn't cost too much."* The cost is
bounded and pruning still happens: a process that genuinely went idle and
returns once in a long while has its K doubled too, so it stays subscribed for
at most `DEPART_K_MAX` generations of silence before departing again. The only
processes never pruned are those that keep returning inside their own K, which
is the correct steady state for a process that is genuinely using the barrier.

**HOUSEKEEPING IS NOT EXEMPT.** (M-27, 2026-12-28.) A message nobody is
waiting on still contributes its serialized step to the process that handles
it, so the rule covers protocol bookkeeping exactly as it covers arrivals.
Asked whether a subscribe/depart pair that no trigger depends on - the
watermark pull an arrival-only process makes so its generation records can be
freed - was outside the rule because it delays nothing, the maintainer's
answer was that it is inside it: *"We don't want any non-scalable message
storms ever under any circumstances in the repeated arrival cases."*

Two consequences, and the second is the one that cost a round:

  - **Spreading a spike is not a fix.** A per-process stagger turns one burst
    of N-1 messages into N-1 messages spread over J generations. The owner's
    amortised load is still Theta(N) per generation, so the rule is still
    broken; the stagger is smoothing, and a fix has to remove the recurrence.
  - **A periodic protocol cost recurring every K generations is Theta(N)/K,
    not O(1).** K is a constant and N is not.

**Total messages machine-wide is NOT the metric and is not bounded.** It can
never be sublinear — every process sends at least one arrival, so the total is
Theta(N) by necessity. A finding that counts total messages has not found
anything.

**The bound is LAYER-AGNOSTIC.** If the owner serially handles N messages per
generation it is O(N) latency whether they are barrier messages, event-layer
messages, or anything else. Moving a fan-in from one subsystem to another does
not satisfy P1; it hides the violation from a barrier-only count.

**MEASURED, 2026-12-26** (`amsg` in the barrier regression test; messages
handled AT THE OWNER per generation, radix 2, each figure against a control
with identical harness traffic):

| | N=4 | N=8 | N=16 |
|---|---|---|---|
| barrier layer, driver paces each generation | 2.00 | 2.00 | 2.00 |
| barrier layer, arrivals FREE-RUNNING | **3.00** | **7.00** | **15.00** |
| event layer, every arrival deferred on an OWNER-hosted event | +3 | +7 | +15 |
| event layer, deferred on a NEIGHBOUR's event | +1 | +1 | +1 |

One gap, now closed by a scope ruling, and one withdrawal:

  - **THE EVENT LAYER IS OUT OF SCOPE, and R9-11 is not a defect.** (M-34,
    2026-12-28; NARROWED 2026-12-29, see the note at the end of this entry.) A program in which every process defers its arrival on the
    SAME event, hosted on the barrier's owner, costs the owner N-1 event-layer
    subscribes per generation when a fresh event is minted each generation.
    Barrier aggregation stays intact - the barrier layer is flat at the radix -
    so this is entirely the event layer. The maintainer's ruling: *"The
    non-scalable behavior where all nodes are subscribing to the owner node's
    precondition event is outside the barrier implementation and therefore not
    in scope for the rule that I gave you."* The pattern is unusual, and the
    client-side form dominates any fix Realm could make: if every process gates
    on one shared event, ONE process arriving with count N on it removes both
    the subscribes and the extra hop, and needs nothing from the runtime.

    **AND THE FORWARD IS NOT COMING BACK.** Realm used to hand a deferred
    arrival to the node hosting its precondition, so that when the event fired
    the arrival was issued there - one hop after the trigger instead of two.
    Round 5's review item 10(c) is about that behaviour; it was retired in
    round 8, and there are three independent reasons not to restore it:

      1. **It destroys aggregation.** An arrival issued by the host is credited
         there, so as far as the plan is concerned the original process never
         arrived. Measured at 8 ranks with every process deferring on an
         owner-hosted event: fan-in 7.00 of a possible 7, zero reports, zero
         timestamped arrivals. No tree at all.
      2. **It is not stable across generations.** A precondition that is
         sometimes already triggered and sometimes not alternates the arrival
         between "issued locally and counted in the tree" and "relocated and
         counted somewhere else", so the evidence the owner gathers never
         settles and no plan can fit.
      3. **A conditional forward cannot be decided locally.** The stranding
         half is - a process knows whether a live plan gives it a quota - but
         the EVIDENCE half is not: the owner declares its gathering generation
         one generation ahead and a process does not know which generation that
         is, so "no pattern here, forwarding is free" can be wrong by the time
         that generation is gathered. The result is plan churn rather than a
         hang, and an install is an invalidate-and-reinstall broadcast, which
         P4's measured curve says costs more than the hop saves.

    A precondition on a NEIGHBOUR costs nothing either way.

    **AND THE SCOPE OF THIS RULING IS BARRIER MESSAGE PROTOCOLS, NOT EVERY
    EVENT DATA STRUCTURE.** (M-36, 2026-12-29.) Round 10's write-up and the
    response built on it generalised M-34 into a statement about the event
    layer as a whole - that no scalability obligation attaches to any event
    data structure. Asked directly, the maintainer said: *"I think you over
    generalised my statement to all event data structures. Do you agree with
    that?"* - and the generalisation is wrong. What was ruled out of scope is
    ONE thing: the cost of N-1 processes subscribing to a precondition event
    hosted on the barrier's owner, which happens outside the barrier
    implementation and is not reachable from any barrier message protocol. It
    is not a ruling that `GenEventImpl`'s own subscriber handling, or any other
    event structure, is exempt from the scalability rules in this file. Those
    were not asked about and are not settled here. Any claim of the broader
    form in an earlier response document is withdrawn.
  - **WITHDRAWN: M-23, the drift ruling. The measurement behind it was
    start-up cost.** (2026-12-28.) It reported the owner handling up to 9.80
    messages per generation at a lead of 16, and the maintainer ruled that
    cost allowed. Both round-10 reviewers re-measured over 500-1000
    generations and found **the owner handles 2.00 messages per generation -
    exactly the radix - at EVERY lead from 0 to 32 and every size from 4 to 16
    ranks.** The in-tree probe agrees once it runs long enough: `amsg
    -variant 6` at 16 ranks and lead 16 reads 15.00 over its default 30
    generations and **2.14 over 3,000**.

    The 30-generation run was almost entirely warm-up. Until the first plan is
    installed every report goes straight to the owner, and with a lead of K
    about K+1 generations are issued before that happens - so at a lead of 16
    the measured window was mostly the period before any tree existed. There
    is no steady-state cost to permit, and a ruling permitting one tells the
    next reader something false.

    **BOUNDED DRIFT COSTS NOTHING IN STEADY STATE.** That is the finding.

  - **What drift DOES cost is settling after a change, and that is
    ACCEPTABLE.** (M-24, 2026-12-28.) After a permanent pattern change a
    barrier takes roughly two to six times the lead to settle - about 50
    generations at a lead of 16, up to 171 at a lead of 32, measured over 140
    runs. Every run settled.

    The cause is structural: the owner declares its gathering generation one
    generation ahead, but processes running ahead have already arrived there,
    so the evidence is partial and the plan is retired; the replacement goes
    through the same thing, once per generation of lead.

    The maintainer's ruling: **it is acceptable for recovery to be a function
    of how far ahead the client runs**, since most clients will not be far
    ahead. So P4's "small integer number of repetitions" is a lock-step
    figure, and a client that runs K generations ahead may wait on the order
    of K to settle. This is NOT licence for the steady state to cost anything
    - see the withdrawal above.

**HOW THIS WAS GOT WRONG TWICE, because the pattern is worth more than the
result.** It was first recorded here as "a producer that does not pace itself
defeats aggregation entirely" and called a violation larger than anything in
round 9. A lead sweep corrected that to "a constant factor at bounded drift",
which earned a ruling permitting the cost. Round 10 then showed there is no
cost at all in steady state: both earlier figures were the same 30-generation
window measuring start-up, and the second reading looked more careful than the
first only because it had more rows.

The lesson for whoever measures this next: **a barrier that has not yet
installed a plan reports everything direct, so any window short enough to
include that period measures the warm-up and not the thing.** Warm the run,
measure a late window, and state which window the number came from. The
mechanism behind the settling cost in M-24 is understood - partial evidence at
the declared gathering generation - and needed no hypothesis once the right
window was used.

**P2. THE PATTERN IS DEFINED PURELY BY WHICH ARRIVALS OCCUR IN WHICH
PROCESSES, AND BY NOTHING ELSE.** (Q8-05.) Not the handle an arrival was made
on, not whether it was deferred, not which process hosted the precondition,
not whether the count was reached by an EARLIER alteration (but see the
carve-out below), not whether the barrier carries a reduction operator. If the
per-process counts repeat, the fast path
is owed. This is the only definition that makes sense to a user, and it is
deliberately stronger than any routing detail.

**CARVE-OUT: calling `alter_arrival_count` IS a potential change of pattern.**
(M-02, 2026-12-25.) A generation in which some process calls
`alter_arrival_count` is not owed the fast path, even if the per-process
arrival counts in that generation are identical to the one before. A client
that alters every generation therefore gets no fast path at all, and that is
not a defect.

This is narrower than it sounds, and it does not weaken P5. The distinction:

  - **An alteration in the PAST may not disqualify a settled pattern.** Stop
    altering, let the counts repeat, and the fast path is owed again within N
    repetitions. That is P5's first bullet and it still holds in full.
  - **A generation containing an alteration is a pattern change** for the
    purposes of P1/P4. Nothing is owed for it.
  - **THE CARVE-OUT COVERS THE GENERATION THE CALL NAMES, NOT THE ONE THAT
    HAPPENED TO BE OPEN WHEN IT WAS MADE.** (M-30, 2026-12-28.) An
    alteration names a generation, and `expected()` is unchanged below it, so
    every generation between the call and the one it names has an arrival
    pattern identical to the ones before it and is owed the fast path in full.
    A process that raises the count for a generation 100 ahead must keep the
    repeated-arrival fast path for the 99 generations in between: *"We should
    be able to continue using the repeated arrival pattern right up to the
    generation that it no longer applies."* Asked whether the carve-out
    covered the open generation, the named one, or both, the maintainer ruled
    that it covers the named one.
  - **AND IT COVERS THE ARRIVAL THE RAISE OBLIGES, NOT ONLY THE ALTERATION.**
    (M-38, 2027-01-01.  The MECHANISM this ruling was implemented with has
    since been deleted as redundant - see the note at the end of the entry -
    but the ruling stands: the carve-out covers the arrival.) A raise of `+k` obliges `k+1` arrivals at the
    generation it names, and a client may make them as soon as it has called -
    A5 only requires that it still owed one at the time. Those arrivals carry
    the handle's timestamp, so they BYPASS the tree, and the owner used to
    retire the live plan the moment it saw the first bypassed arrival from a
    node whatever generation that arrival named - which charged every
    generation between the call and the named one an eager run, on an arrival
    pattern that never changed. That is the same cost the bullet above removes,
    reached through the other half of the same call, so the same answer
    applies: the plan is wrong from the named generation ON and not before it.
    Round 11 implemented this on the strength of the maintainer's statement of
    intent - *"nothing would interfere with the repeated generations up to the
    point that the repeated pattern is broken"* - and round 12 pointed out
    that the extension lived only in a code comment and a response document
    while the whole fix rested on it. Asked directly whether it is a ruling,
    the maintainer confirmed it is, so it is written here.

    **AND THE IMPLEMENTATION OF IT WAS DELETED IN ROUND 12 (R12-05), because
    the slack valve already covered every case.** The first-bypass retirement
    - round 2's guard, deferred by R11-05 with a set of generations, a
    function and a sixty-line invariant - is gone. What enforces the ruling
    now is that NOTHING retires the plan for a bypassed arrival at all, so
    nothing can retire it early either; the valve flushes the affected
    generation when the arrivals are counted, and its install half does so
    when a plan is built over them. The argument and the evidence are on the
    deletion in `handle_remote_ts_arrival`. This is a case where the cheapest
    way to satisfy a carve-out turned out to be to remove the mechanism the
    carve-out was carving.

The maintainer's reasoning: a client written to alter every generation — as
Regent's codegen was — is evidence that the OLD barrier semantics were broken
and that the client needs updating, not that the implementation owes that
shape a fast path. Such clients are expected to change.

**P3. A changed pattern must be CORRECT at any cost in latency.** It must
never trigger before every arrival is in, and it must never hang. How long it
takes to recover does not matter.

**P4. Recovery takes a SMALL INTEGER number of repetitions, and that integer
is a standing target to minimise.** (Q8-06, refined 2026-12-24.) Call it N:
the number of times a pattern must repeat before the barrier is on the fast
path for it. "Eventually" is not good enough and "never again" is a defect,
but **no specific value of N is prescribed, deliberately.**

The maintainer's words: N must be a small integer, N > 2 is acceptable today
(it "could be two if you come with a super efficient implementation"), and
somewhere around 8 is where it would start to be a problem. No tighter number
is fixed because the right one cannot be chosen in advance of the
implementation, and fixing it early would foreclose optimisations.

**So N is not a boundary that puts patterns out of scope - it is a figure of
merit.** Two consequences follow, and the second is easy to get backwards:

  - A pattern that repeats indefinitely is ALWAYS owed the fast path. N
    governs how soon, never whether.
  - A cycle whose runs are SHORTER than the current N - A,A,B,B,A,A,B,B with
    runs of two - is slow today only AS A CONSEQUENCE of N, not because it is
    excluded. Reducing N makes more such patterns fast. Do not record it as a
    carve-out; record it as a measurement of N.

**What IS carved out is narrower than it looks: a pattern that never repeats
at all** - A,B,A,B with runs of one - has nothing to be fast about, and may be
slow for ever. That is the whole of the exemption.

Anyone changing this code should know the current N and should not increase
it. It is a measurable quantity, not a matter of opinion.

**MEASURED, 2026-12-24** (`cycleN` and `recovery` in the barrier regression
test, 8 ranks, radix 2, flush episodes per generation):

  - A **single permanent change** settles in **one** generation. Switch at
    generation 20, last flush at generation 20, quiet for the following
    twenty. For a one-off pattern shift, N = 1.
  - A **cycle** `A^R B^R` **never settles, at any run length tested**:

        R         1     2     3     4     6     8
        measured  0.54  0.50  0.54  0.50  0.42  0.42
        1/R       1.00  0.50  0.33  0.25  0.17  0.12
        rebuilds  0.00  0.04  0.00  0.04  0.04  0.04
        declined  0.50  0.42  0.46  0.42  0.38  0.33

    The rate is **flat in R**, and at R=8 it is worse than an implementation
    that retains nothing at all (the `1/R` row is what re-learning from
    scratch at every switch would cost). `rebuilds` near zero with `declined`
    positive is the direct evidence: the cost is **declined gatherings**, so
    the plan is pinned to one phase rather than re-learned. The rates are
    identical at base=1 and base=2, which rules out a rank dropping to zero
    arrivals as the cause, since the cost does not depend on arrival counts.

**So for a cycle, N is effectively infinite today.** By P2 a cycle with runs
of eight is a pattern that repeats, and by P4 a pattern that repeats
indefinitely is always owed the fast path, so **this is an open gap against
the contract, not a carve-out.** It is recorded here rather than argued away.

**The obvious repair does not work, and this was measured.** The gathering
backoff advances whenever a gathering reproduces a plan matching either of the
two remembered hashes; an alternating pattern matches the *previous* slot at
every switch and so never produces a "new" plan, which runs the backoff to its
cap and starves the second gathering the install needs. Gating the advance on a
*current*-slot match only — one condition — makes the curve **worse**: 0.67 at
R=2, 1.00 at R=4, 0.67 at R=6, with `rebuilds` rising 0.04 → 0.25. An install
is not cheap: it retires the live plan with an invalidation broadcast, so
admitting those gatherings buys plan churn, which costs more than leaving the
plan pinned. Do not re-attempt that change; `cycleN`'s regression guard will
reject it.

Closing the gap needs a mechanism where a node can hold more than one live
plan and switch between them **without an invalidate-and-reinstall round
trip** — plan caching keyed by epoch at the nodes — not merely more frequent
gatherings. Until then `cycleN` records the curve and guards it.

**A SECOND, SEPARATE P4/P5 DEFECT, found in round 9 and FIXED in rounds 9 and
10, with one part still open.** The backoff above never decayed on quiet
generations: it doubled when a gathering reproduced a known plan, and only a
gathering that found a NEW plan cleared it. After a permanent change, that
gathering is precisely the one the backoff delays. So a handful of one-off
deviations, however long ago, left the counter armed and inflated the NEXT
genuine permanent change from N <= 4 to N = 33 or 34. Two reviewers measured
that independently; 200 and even 1000 quiet generations in between did not
help.

**This directly violates P5's closing sentence — "the history is not allowed
to make N larger."** It was a defect, not a carve-out. Note the fix had to be
the QUIET-GENERATION one: gating the advance on a current-slot match was tried
and makes the cycle curve worse, as recorded above.

  - **Round 9** made a run of `GATHER_BACKOFF_FORGET` consecutive quiet
    generations clear the backoff.
  - **Round 10** made that forgetting clear `prev_plan_hash` and
    `repeat_plan_hash` as well. Forgetting the backoff while keeping the hash
    slots that armed it left the state self-contradictory: the second slot
    exists to make an ALTERNATION recognisable, so a return to an earlier plan
    after a long quiet run was still charged a confirming gathering
    (A -> B(100 quiet) -> A settled in 5 generations against 3 for A -> B(100)
    -> C), and a stale repeat watch let a two-generation hiccup install a plan
    on sight. `planreturn -variant 1` is the probe, and its oracle is P5's own
    sentence: a return must not take longer than a move to a brand-new
    pattern.
  - **THE REMAINING COST IS ACCEPTED, AND IT IS NOT A DEFECT.** (M-35,
    2026-12-29.) `conforming_run` resets on any flush, so it takes 32
    CONSECUTIVE quiet generations to forget the backoff: 31 quiet generations
    forget nothing and 32 forget everything (measured: N = 35 against N = 3),
    and a workload that deviates for one generation every 20 never forgets at
    all (N = 14), because the counter is reset before it can reach the
    threshold. A permanent change on such a barrier therefore waits out the
    armed backoff before the owner even begins to learn the new pattern.

    The maintainer's ruling: **this is acceptable.** *"It's a bounded cost ...
    I'm ok if it takes longer to swap over to the new pattern if the previous
    pattern was repeated a very large number of times as long as the swap over
    does happen and it is relatively bounded."*

    **WHAT THE BOUND ACTUALLY IS**, stated so that a later reader can check it
    rather than trust it:

      * `gather_backoff` caps at `GATHER_BACKOFF_FORGET` (32), and
        `declines_until_gather` is set from it, so the owner declines at most
        32 gatherings.
      * A genuine permanent change ends the cycle in ONE pass: the gathering it
        eventually declares finds a NEW plan, installs it, and clears the
        backoff to zero. It does not re-arm, because re-arming requires a
        gathering that reproduced a plan already held.
      * So the worst case is about 32 deviating generations of eager fan-in -
        O(N) at the owner, since an eager generation is one where every process
        reports directly - plus one gathering generation and the install. Paid
        ONCE per permanent change.
      * **FOR A RETURN TO AN EARLIER PATTERN IT IS ABOUT 64, NOT 32**, and
        round 11 asked for that to be stated. A plan matching the SECOND hash
        slot is not installed on sight: R6-01 requires the same plan from two
        gatherings running, so that an alternation is not churned. The second
        of those two gatherings has to get past the backoff as well, so a
        return pays up to two full countdowns - about 64 deviating generations
        - where a move to a brand-new plan pays one. That is still bounded, is
        still paid once, and the maintainer's acceptance covers it: *"The
        acceptance still stands."* P5's own sentence - a return must not take
        longer than a move to a brand-new pattern - is about the SETTLING
        COUNT N, which `planreturn -variant 1` measures in flush episodes and
        which is 1 in both cases; it is not about the countdown in front of
        the first gathering.

    **AND WHAT IT IS PROPORTIONAL TO, which is not duration.** The ruling's
    reasoning was that the cost scales with how long the previous pattern ran.
    It does not, in two ways, and the distinction matters for anyone tuning
    this:

      * **It saturates after six events.** The doubling is 1, 2, 4, 8, 16, 32,
        so six arming gatherings reach the cap - which can happen in the first
        thirty generations of a barrier's life. After that a pattern that ran
        50 generations and one that ran 50,000 pay exactly the same.
      * **It counts OSCILLATIONS, not duration.** A barrier that ran one
        pattern for 50,000 generations with no deviations has
        `gather_backoff = 0` and pays nothing at all. A barrier that ran 30
        generations containing six deviations pays the full 32.

    So what the counter measures is **how much evidence the owner has that
    gathering is a waste of time**, and that is the justification for keeping
    it: every arming event is a gathering that sacrificed a generation's
    aggregation and reproduced a plan the nodes already held. Replacing the
    threshold with a decay would lower it for every pattern, and the
    measurement above says admitting more gatherings can cost more than it
    saves - an install is an invalidate-and-reinstall broadcast, not a free
    switch. **If it is ever revisited, measure the cycle curve at every R
    before and after rather than arguing it.**

**P5. NO EVENT MAY PERMANENTLY REMOVE A PROCESS FROM THE FAST PATH.**
(Q8-06.) In particular, none of the following may do so once the pattern has
settled:

  - the process issued an `alter_arrival_count`, at any earlier generation;
  - the process's arrival is deferred on an event hosted by another process,
    including the owner;
  - **the process only ever ARRIVES and never waits, or has departed.**
    (M-05, 2026-12-25.) Producers that arrive plus one consumer that waits is
    an ordinary use of a barrier. A process that never waits is never told the
    watermark, and anything that waits on being told is a P5 violation for it.

  A process that altered at generation 1 and then repeats a steady pattern is
  entitled to the fast path on the same terms as one that never altered: after
  N repetitions, for whatever N the implementation currently achieves (P4).
  The history is not allowed to make N larger for it, and is certainly not
  allowed to make it infinite.

**WITHDRAWN: the reduction-operator bullet.** (M-03, 2026-12-25.) P5 used to
name "the barrier carries a reduction operator" here. That is withdrawn. The
maintainer's instruction is explicit: **do not, under any circumstances, do
anything to make reduction barriers faster.** They stay on the O(N) legacy
path, the feature is being removed, and L4 already exempts their slots from
recycling. A finding that reduction barriers are O(N) is NOT a defect and must
not be fixed.

**WITHDRAWN: the oversized bullet.** P5 used to name "the process makes more
arrivals in one generation than a plan quota can hold". That case is now
illegal rather than slow — see N2 — so there is nothing left for P5 to
promise about it.

**What follows, and is NOT a defect:** a pattern that NEVER REPEATS - A,B,A,B
with runs of one - may be slow for ever, because there is nothing for the
implementation to recognise. A single changed generation may cost extra
messages. A pattern that changes every generation has no fast path to be
owed.

**What IS a defect:** any permanent or unbounded slowdown on a pattern whose
per-process counts repeat, whatever the mechanism. If you find yourself
explaining why a repeating pattern is legitimately slow because of how it was
established, you have found a defect — see P2.

## 2. The expected arrival count

**N1. THE EXPECTED ARRIVAL COUNT IS NEVER ZERO WHERE IT CAN BE OBSERVED.**
(M-01, 2026-12-25; narrowed M-25, 2026-12-28.) It must be positive at creation
and positive **at the moment a generation becomes eligible to trigger**. A
barrier that expects no arrivals has no defined meaning: there is nothing for a
generation to wait for, and zero is also the value Realm uses internally for
"not yet known".

**A TRANSIENT DIP IS LEGAL WHERE CAUSAL ORDERING MAKES IT UNOBSERVABLE.** This
clause was originally written as "under every ordering of alterations", which
was stricter than both the implementation and the intent, and made the in-tree
`crossgen` program illegal. The maintainer's narrowing: *"the 'any possible
ordering' clause should only apply to messages unordered by causal
timestamps"* - the implementation can handle crossed messages whose Lamport
clocks order them, and cannot handle messages nothing orders.

So the obligation falls where the order is genuinely indeterminate:

  - **Ordered, so the dip may not be observable and is permitted.** A process
    raises generation 1 and holds the reserved arrival the raise obliges, then
    cancels it with a decrement naming generation 2. Delivered out of order the
    decrement lands first and generation 2 is briefly non-positive - but
    generation 2 cannot trigger until generation 1 has, and generation 1
    cannot trigger until the held arrival lands, so nothing can ever see it.
    (Note the ordering here comes from the generation sequence plus the held
    arrival, not from comparing two timestamps: the decrement carries none.
    `crossgen` is exactly this program.)
  - **Unordered, so the client must keep the count positive under any
    interleaving.** Two processes alter the same generation with nothing
    relating their messages. The implementation cannot determine the order, so
    neither may the client assume one.

The check lives where this says it does: the fatal is at the trigger test, not
at the point an alteration is applied.

This rule was already in `event.h` (the `create_barrier` doc) but had never
been copied here, which is why a round-9 reviewer could treat it as an open
question. The maintainer's position: *"I don't see how you can define the
semantics of a barrier generation if that is not a rule."*

**It follows that a program which leaves a generation's count at zero WHEN
THAT GENERATION COMES UP is ILLEGAL**, including the case where every process
lowers the count of the generation after its last one until the final process
takes it to zero. That one is not a transient dip and no ordering excuses it:
the zero is still there when the generation becomes eligible to trigger. The
abort that catches it is correct behaviour, not a defect, even though nobody
would have arrived at that generation.

The narrowing above changes which programs are illegal, not where the check
lives. The trigger test is both the place the rule is judged and the place the
`winddown` shape is caught, so both readings of N1 reject it.

**N2. THE EXPECTED ARRIVAL COUNT MAY NEVER EXCEED `UINT32_MAX`, UNDER ANY
POSSIBLE ORDERING OF MESSAGES.** (M-04, 2026-12-25.) Not merely in the steady
state: because alterations are persistent and arrive asynchronously, the
positive deltas applying to a generation must keep it under the limit no
matter when the negative ones land.

**This is a LEGALITY rule, replacing a performance mechanism.** Earlier rounds
treated a process whose own arrivals exceeded what a plan quota could carry as
a process to be EXCLUDED from the plan and reported directly, which is where
R7-01, R8-01 and R9-01 all came from — each was one more test that had not
been told about the excluded share. Since a per-generation total at or below
`UINT32_MAX` means no single process's share can exceed it either (over-arrival
being illegal already), no process can ever be oversized, and the entire
exclusion mechanism is unreachable and should be deleted rather than repaired.

The limit must be documented in `event.h` and `realm_c.h`, not only here. Per
M-16 the implementation checks what it can at the call and may abort at the
owner for what it discovers later.

## 3. Lifetime, destruction and reuse

**L1. `destroy_barrier` is called EXACTLY ONCE, anywhere in the machine, on a
handle naming THE LAST GENERATION OF THE BARRIER ANYWHERE IN THE MACHINE.**
(Q8-01; clarified M-07, 2026-12-25.) It is not collective, but it is a GLOBAL
primitive: the generation it names is the last one any process arrived at, not
the last one the calling process arrived at. If process A arrives at
generations 1-3 while process B arrives at 1-5, a call made by A must still
name generation 5. Advancing past the last used generation and destroying that
handle is wrong: nobody arrives there.

  - **It may be called before the named generation has triggered.** (M-06.)
    There is no requirement to wait. The system reclaims the `BarrierImpl`
    once that generation has triggered, which is the implementation's problem
    and not the caller's. (`realm_c.h` carried the deleted deadline text until
    round 9 and no longer does — see L3.)
  - **A barrier must CAUSE at least one generation to trigger.** (M-08,
    reworded under M-36.) There is no legal way to destroy a barrier that was
    created and never used: *"Why did it allocate the barrier otherwise?"* A
    client with an error path that may create a barrier and skip it must still
    run one generation.

    **THE WORDING MATTERS AND THE OLD WORDING WAS WRONG.** (M-36, 2026-12-29.)
    This rule read "a barrier must complete at least one generation **before
    destruction**", and the maintainer corrected it: *"I never said a barrier
    must complete one generation before being destroyed. I said a barrier must
    cause one generation to trigger before being destroyed."* The obligation is
    on the PROGRAM - the barrier must cause a generation to trigger - and not
    on the ORDERING of that against the `destroy_barrier()` call. Destroying a
    barrier whose arrivals have all been made but whose generation has not yet
    triggered is legal; M-06 already says destruction may be called before the
    named generation has triggered, and the two statements were in tension. No
    implementation change follows: nothing in the implementation reads the
    ordering, and `destroy_barrier()` is a no-op that defers reclamation to the
    trigger either way.
  - **`NO_BARRIER.destroy_barrier()` is ILLEGAL**, in C++ as well as in C.
    (M-08.) It fails the lookup of the barrier data structure. Note this does
    NOT conflict with Z1: a zero-delta `arrive`/`alter` on `NO_BARRIER` is a
    no-op, but destruction is not a zero call.
  - **A HANDLE ONE PAST THE LAST USED GENERATION IS NOT ACCEPTED, AND LEGION
    IS WRONG.** (M-28, 2026-12-28.) Round 10 reported that Legion's own
    `ReplBarrier` destroys on a handle naming one generation past the last one
    anybody arrived at. Asked whether the rule should widen to accept that or
    whether Legion needs a fix, the maintainer ruled: **Legion is wrong and
    needs a fix.** It is harmless while destruction is a no-op and will matter
    as soon as slots are recycled, so the rule above stands as written and the
    call site is a Legion bug, not a Realm one.
  - **Destroying on a handle whose timestamp is non-zero is legal.** (M-09.)
    The timestamp is how the system passes Lamport clocks around; it carries
    no meaning for the caller, and the implementation may not even use it on a
    single node.

**L2. A `BarrierImpl` is a generational event data structure like any other.**
(Q8-02, Q8-03.) Destruction does not invalidate handles. It makes the slot
eligible to be handed out again; a reused slot starts at the first generation
past the last one used, so old handles continue to name generations in the
past and remain queryable for ever. `has_triggered()` and `wait()` on a
destroyed barrier's generations are legal and always will be.

What a recycled slot promises (M-10 … M-13, 2026-12-25):

  - **Generations are tracked PER ALLOCATION, and a client may not look back
    past its own.** (M-10.) `get_previous_phase()` on the first generation of
    a reused slot returns `NO_BARRIER`, not the previous allocation's last
    phase. Reaching backwards into a destroyed barrier's generations from a
    new allocation of the same slot is not something a client may do.
  - **A recycled slot does inherit the old poison, but nothing can observe
    it.** (M-11.) Given M-10 there is no handle from the new allocation that
    names a poisoned old generation, so the only thing that matters is the
    poisoned-generation budget the new allocation has left.
  - **`create_barrier` may return a barrier with FEWER than `MAX_PHASES`
    phases remaining.** (M-12.) Not implemented today, and deliberately not
    precluded: a client may not assume a fresh barrier has the full range.
  - **AND THERE IS NO GUARANTEE ABOUT THE POISON BUDGET EITHER, NOR ANY WAY TO
    ASK.** (M-36, 2026-12-29.) Round 11 asked what a client may assume about
    the remaining phase and poisoned-generation budget of a recycled slot. The
    maintainer's ruling: *"I don't think the implementation provides any
    guarantee about this today. We may want to provide interfaces to query how
    many remaining generations are in a barrier or how many poisoned
    generations have been used, but there's no guarantee you get a fresh
    barrier that still has the maximum available number of generations or
    poisoned generations."* So M-12 extends to the poison budget, and the
    absence of a query is recorded as a known gap rather than an oversight: a
    client that needs to know cannot find out, and a `create_barrier` that
    silently hands back a slot with one poisoned generation left is conforming.
    Any future interface for this is new API, not a bug fix.
  - **An alteration naming a generation beyond the destroyed one is UNDEFINED
    BEHAVIOUR.** (M-13.) So is any other in-flight operation that reaches past
    the end of the allocation. This is a use-after-free; the implementation may
    make a best effort to detect it but guarantees nothing.

**L3. There is no "destruction deadline" for readers.** An earlier draft of
`event.h` told clients to order every `get_result()` before the event
returned by `destroy_barrier`. That is not a rule a client can follow — the
event is Realm's — and it is not needed. Delete it wherever it appears.

**L4. A SLOT THAT CARRIED REDUCTION DATA IS NEVER RECYCLED.** (Q8-02.)
Reduction results stay readable indefinitely, for the life of the process.
This is simpler than making reduction values outlive a slot's reuse, and it
confines the cost to a feature that is being removed over time. Non-reduction
barriers recycle freely.

## 4. Zero-count and zero-delta calls

**Z1. `arrive(0)` and `alter_arrival_count(0)` do nothing, ALWAYS.** (Q8-04.)
Including on a generation that has already triggered, on a destroyed barrier,
and on `NO_BARRIER`. The model is `free(nullptr)`: the allocator ignores it.
A zero call touches no state, so it cannot be a use-after-free, and a process
that computes a share of zero and calls `arrive(0)` late is a correct
program. The dead-handle check belongs BELOW the zero test, not above it.

**No warning is logged.** (M-17, 2026-12-25.) `arrive(0)` used to log a
`warning()`. Remove it: Z1 makes this a correct program, and an allocator does
not warn you for `free(nullptr)`. The C API must behave exactly as the C++ API
does here, including returning success rather than an error for
`arrive(..., REALM_NO_BARRIER, 0)` and the same for `alter_arrival_count`.
(`c_barrier.cc` asserted the opposite until round 9; it now asserts this.)

## 5. Alterations

**A1. Alterations are PERSISTENT.** A delta applies to the generation it names
and to every generation after it.

**A2. A chained raise's arrivals may be SPLIT ALONG THE CHAIN.** (Q8-07.) For
`h1 = b.alter(+1); h2 = h1.alter(+1)`, both "three arrivals on `h2`" and "one
on `h1` and two on `h2`" are legal. The rule is `k+1` arrivals on the
returned handle or on one descended from it; either split satisfies the
happens-before relationship that makes the raise safe. `event.h` must state
the rule, not one example of it.

**AT THE GENERATION THE RAISE NAMES.** A raise is persistent, so it adds an
arrival at its own generation and at every generation after it. The `k+1` rule
is about the obligations at the generation the handle names; the recurring
obligations at later generations may use any handle. A generation-5 arrival
cannot be "on" a generation-1 handle in any case — advancing clears the
timestamp, and forcing it would be released as above the gate window.

**IT BINDS THE ALTERING PROCESS TOO.** (M-33, 2026-12-28.) A process that
raises and then makes the arrivals itself must still make them on the handle it
got back. It is tempting to argue otherwise, and the argument is sound for the
implementation as it stands: an altering process cannot escape its own arrival
floor, so every arrival it makes at or above its earliest outstanding
alteration already carries that floor's timestamp, and the per-node chain
orders its alterations among themselves — so the owner holds all of them until
every alteration has been applied, whatever the network does to the message
order.

**That is not something a client may rely on, and the contract says so in
terms.** `event.h`: *"Realm does not derive ordering from scheduling, and the
rules below are the whole of what it does derive: a handle's timestamp, and
nothing else."* The arrival floor is a mechanism of this implementation; a
future one need not have it. The maintainer's ruling: *"the client needs to be
able to reason about what is safe independently of the implementation ... The
semantics of the interface should be something the client can reason about
independently of any particular implementation."* A test that leans on the
floor is testing the implementation rather than the contract — `gatephase`
variant 1 did, and was corrected.

**A3. A decrement on a reduction barrier is AN ARRIVAL WITHOUT A VALUE.**
(Q8-08.) The "every arrival carries a value" rule does not apply to it.

**A4. ALTERATIONS TAKE NO PRECONDITION**, in C++ or in C, and this is
deliberate. Any text about a decrement being poisoned by its own precondition
describes something that cannot happen and must be deleted. (Q8-09.)

**A5. Who may raise:** you may raise a generation's count only while you still
owe it an arrival, your own or one handed to you on a handle.

**A6. "Positive after the previous generation has triggered" is BY THE OWNER'S
CLOCK.** (M-14, 2026-12-25.) The owner is what decides when the previous
generation triggered, and it buffers alterations until that happens. A client
must not try to reason about whether its alteration is seen before or after a
trigger: the ordering question is the owner's to answer, not the caller's.

**The example this ruling used to carry was ILLEGAL and has been removed.**
(M-26, 2026-12-28.) It read `h = b.alter(-1); h.alter(+1)` on a count of 1, and
it violates two rules above it: the decrement takes the count to zero, which N1
forbids, and it is the process's own chained sequence so the order is not in
doubt - there is no crossed message to excuse it. A5 then forbids the raise,
because after the decrement this process owes no arrival. It aborts in practice.

It came from a reviewer's question list and was transcribed here as an
illustration without being checked against the two rules it sits beside. The
ruling about whose clock decides is unaffected; only the example was wrong.

**A7. A chained raise of `+k` followed by `-j` needs `max(k+1-j, 0)` arrivals
on the handle.** (M-15, 2026-12-25; the floor and the invariant are M-36,
2026-12-29.) Partial cancellation composes exactly as the arithmetic suggests.
`event.h` documents only the full `-(k+1)` cancellation, which is one case of
this rule rather than the rule itself; it should state the general form.

**THE FLOOR IS AT ZERO, AND `j > k+1` IS LEGAL.** Round 11 asked whether a
chain may cancel MORE than the raise obliged - `+1` then `-3`, say, which the
bare arithmetic makes "minus one arrivals". The maintainer's ruling: **yes,
this is allowed**, and what bounds it is not the arrival obligation but the
count:

> *"The invariant we want to maintain is that total expected arrival count
> never goes negative."*

So the obligation on the caller is `max(k+1-j, 0)` arrivals - a chain that
over-cancels owes none - and the thing that makes a chain illegal is driving a
generation's expected count to zero or below, which is N1 and is checked where
it is real rather than transient (at the trigger test, and at `watermark + 1`
when the alteration is applied). The two rules are independent: `+1` then `-3`
on a barrier expecting 8 leaves 6 and owes no arrival, and the same chain on a
barrier expecting 2 is illegal because the count, not the arithmetic, goes
wrong.

**AND THE INVARIANT IS ABOUT EVERY ORDERING, NOT THE ONE THAT HAPPENED.**
(M-37, 2027-01-01.) The quotation above is how round 11 recorded it and it is
too weak. Asked again in round 12, the maintainer stated it in full:

> *"the expected arrival count never goes negative under all possible orderings
> of message arrivals (that aren't already implied by handle timestamps)"*

The parenthesis is the operative part. A handle's timestamp is the ONLY thing
that pins one message before another; every ordering it does not pin is an
ordering the client must remain correct under. So a chain is legal when no
admissible ordering drives the count non-positive - not merely when the
ordering the client has in mind does not.

**WHICH SETTLES WHETHER AN AGREED CANCELLATION MAY WITHDRAW THE ARRIVAL THAT
RESERVES A RAISE: it may not.** (M-37.) `event.h` lets one process's decrement
cancel an arrival another has agreed not to make. That is safe for an ORDINARY
arrival and unsafe for the one holding an outstanding raise open, because that
arrival IS the pin: cancel it and nothing orders the raise before the
generation completes, so an admissible ordering exists in which the generation
triggers at the old count and the raise then lands on a generation that has
already gone. Round 12 demonstrated it rather than arguing it - with the raise
0.2 s late the barrier **triggered early and then aborted**. No new rule is
needed; this is the invariant above applied to the one arrival whose whole
purpose is to constrain an ordering.

**A7 DOES NOT NARROW A2's SPLIT.** (M-37.) A2 lets a chained raise's arrivals
go on any handle along the chain, and A7's wording - "on the handle", which an
earlier draft of this entry wrote as "on the LAST handle in the chain" - was
not meant to take that freedom away after a cancellation. The maintainer's
ruling: **any split is safe there too, and the documentation should say so.**
What `max(k+1-j, 0)` fixes is HOW MANY arrivals are owed, not which handle in
the chain carries them; each must still be the returned handle or one descended
from it, which is what orders them after the alteration.

A7's general arithmetic is exercised in tree by `a7chain` (`+3` then `-1`) and
`a7chain -variant 1` (`+1` then `-3`, the over-cancelling case), with `netzero`
covering the full cancellation `k = j = 1`. The oracle is the OWNER'S OWN
`expected()` before and after the chain and at the generation below the one it
names, not merely that the run completes. (An earlier draft of this paragraph
said `k != j` was a recorded gap; it was closed in the same round and the
sentence was left behind.)

## 6. The C API

**C1. THE C API RETURNS A STATUS WHERE C++ ABORTS.** (Q8-10.) A C caller has
no stack to unwind, and a status-returning API that aborts is a poor
contract. This is a deliberate divergence from the C++ interface, not drift.
Where C++ calls `abort()` on misuse, the C binding returns an error code.

**C2. The C binding must not contradict C++ on semantics**, only on how
failure is reported. An alteration is persistent in both. A null initial
value is substituted with the reduction operator's identity in both.

**C1 COVERS ONLY WHAT IS CHECKABLE AT THE CALL.** (M-16, 2026-12-25.) A C
caller gets a status for misuse the implementation can detect locally and
synchronously. Misuse that is only discovered later and elsewhere — a remote
over-arrival, a remote reduction-size mismatch — cannot be returned from the
call that caused it, and the implementation may abort there. The maintainer's
position: *"Some things are going to explode inside the runtime due to the
asynchronous nature of Realm, so that is unavoidable."* Do not contort the API
to report asynchronous errors synchronously.

**C1 DOES NOT WIDEN BECAUSE THE CALLER HAPPENS TO BE THE OWNER.** (M-29,
2026-12-28.) Three kinds of misuse - driving the count to zero, driving it past
`UINT32_MAX`, and over-arriving - are locally detectable when the calling
process is the barrier's owner, and abort today. Asked whether they should
return a status in that case, the maintainer ruled **no: they keep aborting.**
The reasoning is that the same program would then fail differently depending
on which process made the call, which is worse than failing consistently; and
these are contract violations rather than the recoverable argument errors C1
exists for. Do not "improve" this.

**UNDEFINED BEHAVIOUR IS UNDEFINED, BUT A DETECTED VIOLATION IS REPORTED IN
EVERY BUILD.** (M-31, 2026-12-28.) Where the implementation already looks at
something and can see that the contract has been broken, the report is a
`log_barrier.fatal()` and an `abort()`, never a bare `assert()`: an assert
compiles out under `-DNDEBUG` and the same misuse then corrupts state
silently. This is not a promise to detect misuse - a program that violates the
contract has no defined behaviour and the implementation is not obliged to
notice - but a check that exists must not be conditional on the build.

**C3. `advance_barrier()` on `NO_BARRIER` is an ERROR**, exactly like
destroying `NO_BARRIER`. (M-19, 2026-12-25.) It used to return a corrupt
handle with `id = 0x1` that fails `is_barrier()` and crashes downstream; it
returns `REALM_BARRIER_ERROR_INVALID_BARRIER` as of round 10.

**A HANDLE NAMING GENERATION 0 IS NOT A PHASE EITHER**, and is rejected by
every barrier call for the same reason. Generations are 1-based, so the phase
before the first one is `NO_BARRIER` rather than a handle naming generation 0;
such a handle can only be built by hand. `arrive`, `alter_arrival_count` and
`get_result` have rejected it since round 9, and round 10 added `destroy`,
`advance` and `get_previous_phase` - `advance` had been SYNTHESISING
generation 1 from it and reporting success.

**C4. The PRealm binding must match.** (M-18, 2026-12-25.)
`PRealm::Barrier::arrive(0)` must skip profiling — Z1 says it does nothing, so
there is nothing to profile — and `PRealm::Barrier::destroy_barrier()` must
return the `Event` that the Realm call returns, rather than `void`.

**A ZERO COUNT CARRYING A VALUE IS NOT AN ERROR AND IS NOT WARNED ABOUT, ON A
REDUCTION BARRIER EITHER.** (M-36, 2026-12-29.) Round 11 reported
`realm_barrier_arrive(&v, 0)` as a defect on both kinds of barrier - a value
silently dropped. It is not: Z1 says a zero count does nothing and `realm_c.h`
says in terms that it ignores `reduce_value`, and on a reduction barrier a count
of zero satisfies no arrival, so there is no arrival for the value to belong to.
Asked whether it should at least WARN for the reduction case, the maintainer
offered one - *"If we want we can issue a warning about that case"* - and on
being shown the argument below **ruled that it should not**: *"I agree with
your logic. You can record it as a decision."* (The argument was recorded here
before that confirmation, which made a recommendation look like a decision in a
file that holds only decisions; round 12 caught it. The reasoning is unchanged,
the status is not.) It should not warn because **M-17 already covers it**. A value supplied with
a count of zero only loses information if the caller believed it was
contributing while computing a share of zero, which is a MISCOMPUTED COUNT, and
M-17 ruled that warning about a miscomputed zero count trains callers to silence
the log. The reduction barrier makes the consequence worse - a wrong reduction
result as well as a possible hang - but not the detection any different, so it
does not escape the ruling. The one case where it genuinely loses a contribution
is C5's split of more than `INT_MAX` reduction arrivals, where a zero-count call
carrying the real value instead of the identity drops it; that is expert-only and
is recorded here rather than guarded.

What WAS wrong is that nothing said why `create` and `arrive` differ about a
value the call cannot use, so the asymmetry has been reported as drift more than
once. `realm_c.h` now states it: `create`'s value is the IDENTITY and its size is
how the identity is validated (C5), so a value with a zero size there is a
mis-specified operator; `arrive`'s value is one contribution and its count says
how many arrivals it belongs to, and at zero it belongs to none.

**C5. A reduction identity is validated by SIZE ALONE.** (M-20,
2026-12-25.) Checking `sizeof(LHS) == sizeof(RHS)` is sufficient to accept a
value as an identity; the implementation does not need to prove the types
correspond. When a client must split more than `INT_MAX` reduction arrivals
across several calls, the calls that do not carry the real value pass the
operator's identity, **and are treated as separate reductions.** This is
deliberately loose because the reduction path is being removed.

## 7. Subscription and polling

**S1. A client may subscribe once and then poll, for the generation it
subscribed to or any earlier one.** (M-22, 2026-12-25.) It may NOT poll a
later generation: nothing guarantees it will be told about one it never asked
for. This is already what the implementation enforces — an outstanding
subscription above the watermark counts as a waiter and prevents the process
from departing, and a process dropped while it still needs to be in
re-subscribes — so this ruling documents existing behaviour rather than asking
for a change.

---

## How to use this file

- A change that makes any statement here false is a CONTRACT CHANGE. Raise it
  as such and get a ruling; do not ship it as a fix.
- A performance finding is judged against section 1. Cite the rule number.
- `CONTRACT_LEDGER.md` tracks whether each `event.h` rule is TESTED. This file
  tracks what was DECIDED. They answer different questions and both are
  needed: a ruling with no ledger row is untested, and a ledger row with no
  ruling is an assumption.
- Outstanding implementation work against these rulings belongs in the review
  response, not here. This file does not track status; it states the target.
