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

# The barrier contract ledger

One row per normative statement in `src/realm/event.h`, and the test that holds
it up. The point is to make disagreement between the prose and the tests
visible: `event.h` has been rewritten several times and each rewrite drifted
from what the tests actually do.

Status values:

- **held** - a test exercises the rule and would fail if the rule were broken.
- **named** - a test covers the area, but nothing shows it would fail if this
  particular rule were violated. Weaker than it looks.
- **GAP** - no test.
- **CONTRADICTED** - evidence says the implementation does not do what the
  prose says.
- **n/a** - not a testable contract rule: a performance claim, or a bound no
  program can reach. Distinguished from GAP on purpose - a GAP is work
  outstanding, and an n/a is work that will never be done, so calling the
  second a GAP is how a ledger stops being read.

Re-check this table whenever `event.h` changes. A rule with no row is a rule
nobody agreed to.

**TWO NUMBERING SCHEMES, AND THEY COLLIDE.** The `A`/`D` ids in the sections
below are this ledger's own, one per normative sentence in `event.h`, and they
predate `RULINGS.md`. `RULINGS.md` has its own `A1..A7`, and they are NOT the
same rules - this ledger's `A7` is "arrive exactly as many times as the count
says" while `RULINGS.md`'s `A7` is the `k+1-j` arithmetic of a partially
cancelled raise. The last section of this file covers the `RULINGS.md` rules
and always writes them as `RULINGS <id>`. When citing a rule anywhere, say
which document it is from.

## `alter_arrival_count`

| # | Rule | Test | Status |
|---|---|---|---|
| A1 | The change is PERSISTENT and alterations accumulate | `P_ALTER`, `P_REALTER`, `ownerchain` | held |
| A2 | A `+k` alteration needs `k + 1` arrivals on the returned handle or one descended from it: the reserved one and the `k` it added. Later generations may use any handle | `MCGiven` (battery: "received handle drops its causal timestamp"), `gateswb`, `P_ALTER` | **named** - the rule was widened from "one arrival" to `k + 1` this round, and nothing yet drives a `+k` whose added arrivals go on a plain handle. The review's `e3_a1_added_plain` shows that program violating `TriggerCorrect`; an in-tree probe is owed |
| A3 | A POSITIVE alteration keeps an arrival in reserve and makes it on the RETURNED handle - not on the pre-alteration one, which carries no timestamp and cannot be told from an arrival issued before the alteration; a negative one needs no reserved arrival | `MCAlter` (battery: "no reserved-arrival contract guard"), `MCNegative`, `unheldalter` | held for the reserve; **named** for "the returned handle" - the altering node's own arrival floor masks it locally, so only a remote alterer distinguishes the two, and nothing in tree does that |
| A3b | An unheld raising alteration is REPORTED where the generation triggers (best effort; the harmful case - triggering without the alteration - aborts instead) | `unheldalter`, which now asserts the `unheld_raises_reported` counter rather than printing "the warning must appear above" | held - fails against a build with the report removed (exit 5), passes on head. It is still best effort: it goes silent after any earlier alterer, which is a property of the check and not of the test |
| A4 | A handle ORDERS arrivals, it does not assign them: the obligation may move or stay, so long as the `k + 1` arrivals are ordered after the alteration | `P_HANDOFF` (the alterer hands the handle out AND keeps the added arrival), `MCGiven`, `MCHandoff` | held - but note `P_HANDOFF` itself was reshaped this round: it used to stamp one alteration's timestamp onto handles at every later generation, which the generation-scope rule now forbids |
| A5 | An arrival another node still owes is NOT yours to count. You may RAISE a generation's count only while you still owe it an arrival; LOWERING carries no such requirement | `latedec` (all three variants assert the generation does NOT trigger while P still owes 2), `zerocount` for the part that is detectable | **named** - `latedec` prints its oracle rather than checking it (round-6 R6-05). The raise rule is a client obligation the runtime cannot check at all, since it does not track who owes what; only "the count may not be driven to zero or below" is detectable (rule 9) |
| A5b | A handle's timestamp is Realm's and belongs to ONE generation: it may be copied to another handle for the same generation, never invented, never moved to an earlier or later generation | `gateswb`, `P_HANDOFF` (handing a timestamp to another node at its own generation) | **named** - both of the in-tree programs that moved a timestamp across generations were fixed this round rather than kept as evidence, so nothing now drives the illegal case |
| A6 | Two alterations on one handle each need their own reserved arrival | `gateswb` variant 1 (two chained alterations, four streams) | named |
| A7 | ARRIVE EXACTLY AS MANY TIMES AS THE COUNT SAYS; surplus is undefined | `MCOver` (battery: "no eager flush on over-arrival"), `P_OVER`, `gatewin` | held |
| A8 | KEEP THE COUNT POSITIVE IN EVERY ORDER, including the owner's receive order - and Realm ABORTS when a count is driven to zero or below at any open generation | `MCNegative` (battery: "owner ignores NEGATIVE alterations"), `latedec`, `negzero`/`negmask` | held |
| A9 | CHAIN YOUR DECREMENTS so the two orders agree | `MCChainSign` ("before its PREDECESSOR"), `MCHandoff` ("before its ANCESTOR"), `ownerchain` | held |
| A10 | A negative alteration IS an arrival for its generation plus a persistent count change; the generation's count may still be positive afterwards | `MCNegative` (node 2 cancels its own arrival while nodes 1 and 3 still owe; battery control "prev hold removed, negative alteration FIRST") | held |
| A11 | Nonblocking, no round trip to the owner | none, by decision | n/a - a performance property, not a behaviour a program can observe as right or wrong. `barrier_bench` measures it; nothing can falsify it as a contract rule |

## `advance_barrier` / `get_previous_phase`

| # | Rule | Test | Status |
|---|---|---|---|
| B1 | Advancing beyond the last phase returns `NO_BARRIER` | `advpast` | held - with the guard removed the probe fails (exit 5), so the row is not resting on the guard merely existing |
| B2 | `advance_barrier` returns a handle carrying NO adjustment branch, whichever handle it advanced | `gatephase`, `P_ALTER`, `P_HANDOFF` | named |
| C1 | `get_previous_phase` likewise carries no branch - carrying one backwards would set the gate window below the generation that needs it | `gatephase` variant 0 | named |

## `arrive`

| # | Rule | Test | Status |
|---|---|---|---|
| D1 | A poisoned `wait_on` poisons the generation; the arrival still counts | `P_POISON`, `poisonchurn` | held |
| D2 | A poisoned precondition on a REDUCTION barrier aborts | `redpoison` (the owner-side remote arm, which is the one R5-07 found open) | held - the R5-07 fix catches this in three places, and `redpoison` drives the hardest of them: a remote rank that has not yet learned `redop_id` and so passes both local tests. The row previously read GAP + CONTRADICTED; that was stale, written before the fix landed |
| D3 | A count of zero does nothing at all: no arrival, no gating, no poison, no reduction value | `bigcount` variants 4 and 5 (a deferred zero-count arrival is never sent, so it cannot land late) | held |
| D4 | At most 16 poisoned generations; beyond that, abort naming the limit | `poisoncap` (16 passes, 17 aborts), ctest `barrier_regression_poisoncap_overflow` | held |
| D5 | `REALM_BARRIER_POISON_LIMIT` raises the cap, and requires rebuilding Realm | review's `poison32` run (32 passes, 33 aborts) | named - not in-tree |
| D6 | A count above `INT_MAX` WITH a reduction value aborts | `redbig` | held - and the probe had to be rebuilt to earn this: the first version created the barrier expecting 1 arrival, so with the rule removed it still aborted, on over-arrival. Both arms died and it discriminated nothing. It now expects the full count, so a run without the rule splits the call and survives |
| D7 | One node's arrivals for one generation stay below `INT64_MAX >> ID::NODE_FIELD_WIDTH` (inclusive max `2^47 - 1` by default); the ceiling moves with the node-id width | none - the `ceiling` probe was RETIRED in round 9 | **n/a** - unreachable by a legal program, and the probe said so itself: it had to raise `expected` above the ceiling first so that the over-arrival check could not be what aborted, which is precisely the raise `RULINGS.md` N2 now refuses. It therefore died on N2 instead of on the ceiling and failed its pinned message, which is the harness working. `check_node_ceiling_locked` and `check_pool_ceiling_locked` are KEPT as defence in depth against an over-arrival that is not caught; the reasoning is in `tests/CMakeLists.txt` beside the retirement. A future probe for them would have to be an illegal program |

## `RULINGS.md` - the settled semantics

`RULINGS.md` is the record of what the maintainer decided, and it outranks
`event.h`: where the two disagree, `event.h` is wrong. It therefore needs rows
here as much as the header does, and it had none until round 10. Ids are
written `RULINGS <id>` throughout, because this file's own `A*` ids are
different rules (see the warning at the top).

| # | Rule | Test | Status |
|---|---|---|---|
| RULINGS P1 | A repeated arrival pattern is fast and scalable, and scalable means LATENCY: o(N) on the critical path, so no process handles Omega(N) messages per generation | `amsg` (messages AT THE OWNER per generation, by handler name), `pullstag`, `arronly`, `allalter`, `cycleN` | held - flat at the radix for every size and lead measured, and `pullstag` plus `amsg` show the owner's control traffic is one subscribe per process for the barrier's life rather than a periodic burst. The event-layer fan-in from N processes subscribing to one owner-hosted precondition is **out of scope** (M-34), not a gap |
| RULINGS M-32 | A process that consults on a period must stop leaving and rejoining the notification set, whatever the period | `pwait` - a process consulting every 80 generations must stop asking to leave, having first asked at least once; `hysteresis` for "one return, one backoff, not a ratchet"; `arrdepart` for a rank that departs and goes on ARRIVING | held - `pwait` fails against a build with the churn window restored (about one departure per checkpoint, for ever) and `arrdepart` against `noarrivereturn` (the return is never counted, so depart_K stays at 8). `hysteresis` has NO discriminating arm and the measurement says why: `churnwindow` reports the same numbers on both arms, because a DEPARTED node is told no watermark, so its own clock froze at the departure and `now_wm - last_depart_wm` is about zero at the rejoin - the window never excludes anything measured from inside. That is what the note beside `judge_rejoin_locked` says and why PF-6 deleted it. `hysteresis` earns its place differently: it failed 12 runs out of 12 before round 11 and now reports `departs_sent=1, leave_rejoin=1, churn_backoffs=1, depart_K=16` at 2 and at 8 ranks, which is this rule stated as numbers |
| RULINGS M-32 (the ceiling) | `DEPART_K_MAX` is 1024, so a process consulting on a period ABOVE that still churns | none, by decision | **n/a** - accepted by ruling in round 11: the constant stays as it is and may be tuned later. Measured by the reviewer at `1024 + id % 32`: `P = 1024` converges, `P = 1025` leaves for ever on some ranks, `P >= 1055` on all of them |
| RULINGS M-33 | The `k+1`-arrivals-on-the-handle rule binds the ALTERING process too, because the arrival floor that would otherwise order its arrivals is an implementation mechanism and not part of the contract | `gatephase` variants 0 and 1, `arronly`, `selfchain -variant 3` | **named** - every in-tree program conforms now, but nothing DRIVES the non-conforming shape, because the implementation accepts it. A probe for it would have to assert on an internal gate |
| RULINGS M-27 | Housekeeping nobody waits on is INSIDE P1, and spreading a spike is not a fix | `pullstag` - at most one watermark pull and no departures per rank over 300 generations | held - fails against `nodepguard` (4 pulls, 4 departs per rank), passes on head |
| RULINGS P2 | The pattern is defined purely by which arrivals occur in which processes - not the handle, not deferral, not who hosted the precondition, not a reduction operator | `farfut`, `relocall`, `relocswitch`, `allalter`, `arronly` | held for routing; **named** for the reduction case, which M-03 then exempts from being made faster anyway |
| RULINGS M-02 | CARVE-OUT: a generation in which some process calls `alter_arrival_count` is owed no fast path | none, by decision | **n/a** - a licence, not an obligation. Nothing can fail by being too fast |
| RULINGS M-30 | ... but the carve-out covers the generation the call NAMES, not the one open when it was made | `farfut`'s M-30 window: ten warm generations, the far-future raise, then twenty more, over which the owner must record no flush episode and no rebuild. `farfut -variant 1` for the coalescing drain, `-variant 2` for the ARRIVAL the raise obliges (R11-05), `stepreact` for the evidence the drain gathered | held - fails against `eagerretire` (one flush, one rebuild inside the window), `noabsorb` (no step retirement across a coalescing drain), `eagerbypass` (one rebuild and one bypass retirement in the window) and `stalerebuild` (a reactivation inside the trigger that retired the plan); passes on head |
| RULINGS M-30 (the spec side) | The deferred retirement and the evidence that follows it are NOT MODELLED | none, by decision | **n/a for TLA+** - `BarrierArrive.tla` takes its plans from a fixed `Plans` constant with a `PlanStart` per epoch, so plan CONSTRUCTION - the aggregation of per-node evidence, the hash slots, the backoff - is outside the model entirely, and `Trigger` carries only the over-predict retirement (`SubQ > expected[g+1]`) and a plan switch, which it makes mutually exclusive. G11-01 lives in the gap between the retirement and the build that follows it IN THE SAME CRITICAL SECTION, and no state in the spec distinguishes the plan the owner would compute from the one it holds. Modelling it means modelling plan construction, which is a different and much larger spec; recorded as an abstraction boundary rather than an oversight. What carries the claim instead is `stepreact` with the `stalerebuild` arm, measured at 4 and 8 ranks |
| RULINGS P3 | A changed pattern is CORRECT at any cost in latency: never early, never hung | the whole regression suite plus `battery.py` - every CATCH row is an instance | held |
| RULINGS P4 | Recovery takes a small integer number of repetitions, and that integer is a standing target to minimise | `recovery`, `hist`, `cycleN`, `planreturn` | held. The quiet-run threshold that forgets the gathering backoff is a knife edge (31 quiet generations forget nothing, 32 forget everything) and a workload that deviates once every 20 generations never forgets at all - **accepted, not a defect** (M-35): the cost is bounded at about 32 eager generations, paid once per permanent change, and only on a barrier whose history contains at least six gatherings that taught the owner nothing |
| RULINGS M-24 | Settling may be a function of how far ahead the client runs (two to six times the lead) | `amsg -variant 6`, the review's drift sweeps | **named** - the figure is measured but nothing asserts a bound, deliberately: P4 fixes no value |
| RULINGS P5 | No event may permanently remove a process from the fast path - including an arrival-only or a departed process | `allalter`, `arronly` + `arr_judge` (judged on the ARRIVING rank, because the owner's copy of the counter is structurally zero), `valveleaf`, `planreturn -variant 1`, and the `ReadmitReach.cfg` pair in `battery.py` | held - `arronly` fails against `m1_no_floor_pull` / `floorrev`, and the TLA+ witness is checked on both arms (violated on the shipped spec, holds once the floor's expiry is deleted) |
| RULINGS N1 | The expected count is positive at the moment a generation becomes ELIGIBLE TO TRIGGER; a transient dip at a FUTURE generation is legal while the alteration cancelling it is in flight | `zerocount`, `futzero`, `crossgen`, and `battery.py`'s `DipNoRaise.cfg` row (a required violation of `TriggerCountPositive`) | held |
| RULINGS N2 | The expected count of any generation never exceeds `UINT32_MAX`, under EVERY ordering of alterations - the running peak, not the final total | `overmax` (an expect-fatal probe), `bigcount`, and three `barrier_plan_test` unit tests for `max_expected_locked` | held - the unit tests distinguish the peak from the final total and from the largest single step |
| RULINGS L1 | `destroy_barrier` is called exactly once, anywhere in the machine, on a handle naming the last generation anybody arrived at | `c_barrier.cc` `DestroyValidation` (including a hand-built generation-0 handle), the C++ `NO_BARRIER` abort | **named** - what is checked is the handles that are REFUSED. "Exactly once, anywhere in the machine" and "the last generation ANYBODY arrived at" are client obligations the runtime cannot see, and Legion's own `ReplBarrier` violates the second (M-28: Legion is wrong and needs a fix) |
| RULINGS L2 | A `BarrierImpl` is a generational data structure like any other: destruction does not invalidate handles, it makes the slot reusable | none | **GAP** - slot recycling is not implemented, so there is nothing to test yet. Round 10 added the one piece that was already wrong: `init()` now frees the generation records left by the previous life of the slot (`barrier_plan_test`), which it did not |
| RULINGS L3 | There is no destruction deadline for readers | none | **n/a** - a negative statement. What can be tested is the absence of the deleted deadline text from `realm_c.h`, which is a review item, not a test |
| RULINGS L4 | A slot that carried reduction data is never recycled | none | **GAP** - same reason as L2 |
| RULINGS Z1 | A zero call does nothing, ALWAYS - including on `NO_BARRIER` and on a dead handle. The model is `free(NULL)`, and no warning is logged | `c_barrier.cc` `ZeroCallsOnADeadHandleAreNoOps` and the zero-delta case in `AlterArrivalCountValidation` (now on a real generation-0 handle), `advpast` | held |
| RULINGS A2 | A `+k` raise needs `k+1` arrivals on the returned handle or one descended from it, and the split along a chain is free | `arronly` (both arrivals on the returned handle), `selfchain -variant 3`, `MCGiven` | **named, AND ONE QUESTION IS OPEN**: whether a handle obtained by `get_previous_phase` counts as "descended from" (that is what `gatephase -variant 0` relies on), and whether the rule binds the ALTERING node at all, whose own arrival floor already orders its arrivals behind its alteration (`gatephase -variant 1`). Round 10 reads both as illegal; the implementation gates both correctly either way |
| RULINGS A3 | A decrement on a reduction barrier is an arrival WITHOUT a value | `reclaimlead -variant 1` is the reduction barrier in tree, but it arrives with values; the decrement case is covered by `MCNegative` in the model only | **named** - and note the implementation accepts a count-only arrival on a reduction barrier from any caller, not just a decrement, which is how `reclaimlead` came to be an illegal program that passed |
| RULINGS A4 | Alterations take NO precondition, in C++ or in C | the signatures | **n/a** - there is no argument to pass, so no program can test it |
| RULINGS A5 | You may RAISE a generation's count only while you still owe it an arrival | `latedec`, `unheldalter` (the best-effort report), `zerocount` for the detectable part | **named** - mostly a client obligation the runtime cannot check, since it does not track who owes what |
| RULINGS A6 | "Positive after the previous generation has triggered" is BY THE OWNER'S CLOCK | `crossgen`, `futzero` | **named** - what is tested is that the owner decides. The example this ruling used to carry was itself illegal and was removed in round 10 (M-26) |
| RULINGS A7 | A chained `+k` then `-j` needs `max(k+1-j, 0)` arrivals on the handle | `netzero` (`k=j=1`), `a7chain` (`+3,-1`), `a7chain -variant 1` (`+1,-3`, the over-cancelling case M-36 ruled legal), `event.h`'s prose | held - "none in tree" was wrong from the round in which `netzero` was written, and the general `k != j` arithmetic in both directions is covered as of round 11. The oracle is the OWNER'S OWN `expected()` at three points - after the chain, and at the generation below the one it names - and not merely that the run completes. |
| RULINGS C1 | The C API returns a status where C++ aborts, for misuse it can detect locally and synchronously | `c_barrier.cc` throughout - every validation test is an instance | held |
| RULINGS M-29 | ... and it does NOT widen because the caller happens to be the owner: driving the count to zero, past `UINT32_MAX`, or over-arriving keep aborting | `zerocount`, `overmax` (both expect-fatal) | held - they abort on the owner, which is where those probes run |
| RULINGS C2 | The C binding must not contradict C++ on semantics, only on how failure is reported | `NullInitialValueWithoutAUsableIdentityReturnsAStatus` (a null initial value means the operator's identity in both, and returns a status rather than aborting when the operator cannot supply one) | held |
| RULINGS C3 | `advance_barrier()` on `NO_BARRIER` is an ERROR, and so is a handle naming generation 0 | `c_barrier.cc` `AdvanceValidationAndSemantics` and `GetPreviousPhaseValidationAndSemantics`, both with hand-built generation-0 handles | held - round 10 found `advance` synthesising generation 1 from a generation-0 handle and reporting success |
| RULINGS C4 | The PRealm binding must match: `arrive(0)` skips profiling, `destroy_barrier()` returns the `Event` | the PRealm build (`-DREALM_ENABLE_PREALM=ON`) plus `prealm` smoke coverage | **named** - it compiles and runs, but nothing asserts the profiling is skipped. PRealm is not built by CI (TE-9) |
| RULINGS C5 | A reduction identity is validated by SIZE ALONE | `TestReductionOpWide` in `c_barrier.cc` (LHS wider than RHS, so the identity cannot serve as an LHS) | held |
| RULINGS S1 | A process may subscribe once and poll, and auto-departure must not break that | `reclaimlead -variant 2` (a waiter registered across an auto-departure) | **named** - the polling loop is exercised, but nothing asserts the subscription survived rather than being re-established |
| RULINGS R2-04 (the over-predict decline) | A rebuild whose gathered total exceeds what its first generation expects is declined | `overpred` - but it now reaches the decline through NEITHER guard being named: the G11-01 discard fires first | **UNREACHABLE AS FAR AS IS KNOWN, KEPT AND INSTRUMENTED.** Every way the gathered evidence can over-predict the generation the plan would govern needs the count to drop between the gathered generation and that one, which is a step at `watermark + 1` or a step absorbed above the gathered generation in the same drain - and the discard covers both. Measured: `noovpred` no longer breaks `overpred`, which reports `over_predict_declines=0` with `stale_evidence_discarded=1`. The check is kept as defence in depth and WARNS ONCE PER PROCESS AT DEFAULT LEVEL if it ever fires, which is the agreed way to find out whether the claim is wrong: a sighting resolves this row to reachable, earns a probe, and only then is removing the decline worth discussing. |
| RULINGS R3-07 (the first-bypass retirement) | The plan is retired when a node's arrival first bypasses the tree | **DELETED in round 12 (R12-05)** | **n/a - the mechanism is gone.** The slack valve covers every case. The argument: under one plan with everything delivered, if the owner never flushed, then (1) nobody exceeded its own quota and no outsider arrived through the tree, or a `direct` report would have reached the owner; (2) so the tree carried at most the sum of the quotas; (3) the valve being quiet means bypassed arrivals plus that sum do not exceed `expected()`, and all arrivals are in, so the tree carried at least that sum; (4) so every quota was met exactly. Checked exhaustively on every tree of 4 and 5 nodes with small quotas - 703,666 states, none stuck; 2,936 stuck without the valve, 3,567 without rule 2's upward `direct`. A generation spanning TWO plans is outside the argument and is covered by the valve's install half, which `installslack` hangs without at 4 and 8 ranks. `farfut -variant 2` and `stepreact -variant 2`, which tested the deleted mechanism, are removed with it rather than left to pass vacuously. |
| RULINGS R11-02 (the conforming half) | A generation that fits the live plan clears the repeat watch, so a deferred plan is not installed on sight after it | **NONE THAT DISCRIMINATES** | **UNGUARDED, measured rather than assumed** (round 12). Five oracles fail to separate the `conformclear` arm from a clean build: `netzero` at 4 and 8 ranks both before and after the plan-history change; `cycleN -variant 1` at 4 ranks (0.51 flush/gen on both, five runs each here and twenty each in round 11); `planreturn -variant 2` on settling latency (8 of 60 on both); and the same probe on PLAN INSTALLS (11 over 410 generations, 0.027/gen, byte-identical, three runs each). The round-11 reviewer reproduced the defect at 9 of 20 runs on a quiet machine, so the FIX is not in doubt - the missing thing is a probe of ours. It needs a watch armed for plan A, conforming generations of plan B, then one gathering of A while the backoff still permits it. The DECLINE half (`declineclear`) is caught, by `netzero` before the plan-history change and by `planreturn -variant 2` after it. |
| RULINGS M-31 | A check that exists is reported in EVERY build: a detected contract violation is a logged fatal and an abort, never a bare `assert` | `nullval`, `overmax`, `zerocount`, `futzero`, `redbig`, and round 11's `gen0alter`, `gen0arrive`, `gen0result`, `evprev`, `evarrive` - all expect-fatal probes, which pin the MESSAGE and so cannot pass on an abort from somewhere else | held for the checks that have probes. Round 11 found five more on the C++ surface (G11-07): a generation-0 handle passed `arrive` and `alter_arrival_count` untouched because the triggered-generation test carried a `(gen != 0)` exemption, and on a NON-OWNER the OWNER then died tens of milliseconds later with nothing left to name the call; `get_result` and `get_previous_phase` reached `get_barrier_impl`'s bare assert; and `get_barrier_impl` / `get_genevent_impl` asserted the handle kind and then indexed their table with index bits from it, which under `-DNDEBUG` is a silent out-of-bounds read. All five now have a fatal and a probe. `-DNDEBUG` builds remain out of scope by ruling, since default Realm Release strips the flag - but the five above were reachable in a DEBUG build too, as a bare assert with no message rather than a diagnosis |
| RULINGS M-36 | A barrier must CAUSE one generation to trigger; the ordering against `destroy_barrier` is unconstrained | none, by decision | **n/a** - a wording correction with no implementation consequence: nothing reads the ordering and `destroy_barrier` defers reclamation to the trigger either way. Recorded so the next reader does not re-derive the stricter rule from the old text |
| RULINGS M-36 (the recycled slot's budget) | No guarantee about a recycled slot's remaining phase or poison budget, and no way to ask | none | **GAP, by ruling** - the absence of a query is recorded as a known gap, not an oversight. Any future interface is new API |

## What this exposes

**Round 6 reopened this table.** The round-5 sweep left every row `held`,
`named` or `n/a`; the round-6 review then showed that several rows rested on
tests which print their oracle without checking it, that two in-tree programs
cited as evidence were themselves illegal under the contract they were meant
to support, and that D7's `n/a` was simply wrong. Those rows are now `named`
or `GAP` again.

That is the table working, not failing. A row that drops from `held` to
`named` has not become less true - it has stopped claiming evidence it did not
have.

How the four GAPs and two contradictions closed, because the split matters:

- **Two were real and are now tested.** B1 (advancing past the last phase) and
  D6 (an oversized count carrying a reduction value) had nothing behind them.
  `advpast`, `redbig` and `zerocount` were written for them and each was run
  against a build with the rule removed; all three fail there. A probe that
  was never run against code lacking the rule is a `named` row wearing a
  `held` label.
- **Three were stale rather than open.** A5's first clause was already carried
  by `latedec`, and D2 by `redpoison` once the R5-07 fix landed. The table had
  simply not been re-read after the tests that closed them were written, which
  is the same failure it was built to catch, pointed the other way: the first
  time it was used it over-reported a gap, having previously under-reported
  one.
- **Two were never testable.** A11 is a performance claim and D7 needs ~1.4e14
  arrivals. Both are now **n/a** with the reason stated, rather than GAPs
  implying work that was never going to be done.

The first use of this table corrected one of its own rows: D2 was written
against `poisoncap` variant 1 on the assumption that it was the reduction case.
It is not - the variants are owner versus non-owner on a plain barrier - so the
rule had no test rather than a weak one. That is the failure mode the table is
for: a rule believed covered by a test that covers something adjacent.

**D3 is settled** - a zero count is now universally ignored, which removes the
inconsistency R5-07(b) found (poison on 3 of 5 placements) by removing the case
rather than by plumbing a bit through a full message header.
