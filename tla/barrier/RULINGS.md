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

Dated 2026-12-21. Rulings are grouped by subject; the IDs are the review
rounds they came from (R7-* = round 7 tier 3, Q8-* = round 8).

---

## 1. The performance contract

This is the contract the implementation owes a caller. It is the standard a
performance finding is judged against, in both directions: a finding outside
it is not a defect, and a finding inside it is, however awkward the fix.

**P1. A repeated arrival pattern must be fast and scalable.** If the pattern
of arrivals repeats from one generation to the next, triggering must be
scalable — O(log N) messages, not O(N).

**P2. THE PATTERN IS DEFINED PURELY BY WHICH ARRIVALS OCCUR IN WHICH
PROCESSES, AND BY NOTHING ELSE.** (Q8-05.) Not the handle an arrival was made
on, not whether it was deferred, not which process hosted the precondition,
not whether the count was reached by an alteration, not whether the barrier
carries a reduction operator. If the per-process counts repeat, the fast path
is owed. This is the only definition that makes sense to a user, and it is
deliberately stronger than any routing detail.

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

**P5. NO EVENT MAY PERMANENTLY REMOVE A PROCESS FROM THE FAST PATH.**
(Q8-06.) In particular, none of the following may do so once the pattern has
settled:

  - the process issued an `alter_arrival_count`, at any earlier generation;
  - the barrier carries a reduction operator;
  - the process's arrival is deferred on an event hosted by another process,
    including the owner;
  - the process makes more arrivals in one generation than a plan quota can
    hold.

  A process that altered at generation 1 and then repeats a steady pattern is
  entitled to the fast path on the same terms as one that never altered: after
  N repetitions, for whatever N the implementation currently achieves (P4).
  The history is not allowed to make N larger for it, and is certainly not
  allowed to make it infinite.

**What follows, and is NOT a defect:** a pattern that NEVER REPEATS - A,B,A,B
with runs of one - may be slow for ever, because there is nothing for the
implementation to recognise. A single changed generation may cost extra
messages. A pattern that changes every generation has no fast path to be
owed.

**What IS a defect:** any permanent or unbounded slowdown on a pattern whose
per-process counts repeat, whatever the mechanism. If you find yourself
explaining why a repeating pattern is legitimately slow because of how it was
established, you have found a defect — see P2.

## 2. Lifetime, destruction and reuse

**L1. `destroy_barrier` is called EXACTLY ONCE, anywhere in the machine, on a
handle naming the last generation you ARRIVED AT and intend to use.**
(Q8-01.) It is not collective. Advancing past your last used generation and
destroying that handle is wrong: nobody arrives there.

**L2. A `BarrierImpl` is a generational event data structure like any other.**
(Q8-02, Q8-03.) Destruction does not invalidate handles. It makes the slot
eligible to be handed out again; a reused slot starts at the first generation
past the last one used, so old handles continue to name generations in the
past and remain queryable for ever. `has_triggered()` and `wait()` on a
destroyed barrier's generations are legal and always will be.

**L3. There is no "destruction deadline" for readers.** An earlier draft of
`event.h` told clients to order every `get_result()` before the event
returned by `destroy_barrier`. That is not a rule a client can follow — the
event is Realm's — and it is not needed. Delete it wherever it appears.

**L4. A SLOT THAT CARRIED REDUCTION DATA IS NEVER RECYCLED.** (Q8-02.)
Reduction results stay readable indefinitely, for the life of the process.
This is simpler than making reduction values outlive a slot's reuse, and it
confines the cost to a feature that is being removed over time. Non-reduction
barriers recycle freely.

## 3. Zero-count and zero-delta calls

**Z1. `arrive(0)` and `alter_arrival_count(0)` do nothing, ALWAYS.** (Q8-04.)
Including on a generation that has already triggered, on a destroyed barrier,
and on `NO_BARRIER`. The model is `free(nullptr)`: the allocator ignores it.
A zero call touches no state, so it cannot be a use-after-free, and a process
that computes a share of zero and calls `arrive(0)` late is a correct
program. The dead-handle check belongs BELOW the zero test, not above it.

## 4. Alterations

**A1. Alterations are PERSISTENT.** A delta applies to the generation it names
and to every generation after it.

**A2. A chained raise's arrivals may be SPLIT ALONG THE CHAIN.** (Q8-07.) For
`h1 = b.alter(+1); h2 = h1.alter(+1)`, both "three arrivals on `h2`" and "one
on `h1` and two on `h2`" are legal. The rule is `k+1` arrivals on the
returned handle or on one descended from it; either split satisfies the
happens-before relationship that makes the raise safe. `event.h` must state
the rule, not one example of it.

**A3. A decrement on a reduction barrier is AN ARRIVAL WITHOUT A VALUE.**
(Q8-08.) The "every arrival carries a value" rule does not apply to it.

**A4. ALTERATIONS TAKE NO PRECONDITION**, in C++ or in C, and this is
deliberate. Any text about a decrement being poisoned by its own precondition
describes something that cannot happen and must be deleted. (Q8-09.)

**A5. Who may raise:** you may raise a generation's count only while you still
owe it an arrival, your own or one handed to you on a handle.

## 5. The C API

**C1. THE C API RETURNS A STATUS WHERE C++ ABORTS.** (Q8-10.) A C caller has
no stack to unwind, and a status-returning API that aborts is a poor
contract. This is a deliberate divergence from the C++ interface, not drift.
Where C++ calls `abort()` on misuse, the C binding returns an error code.

**C2. The C binding must not contradict C++ on semantics**, only on how
failure is reported. An alteration is persistent in both. A null initial
value is substituted with the reduction operator's identity in both.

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
