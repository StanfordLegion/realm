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
| D7 | One node's arrivals for one generation stay below `INT64_MAX >> ID::NODE_FIELD_WIDTH` (inclusive max `2^47 - 1` by default); the ceiling moves with the node-id width | none in tree | **GAP** - this row and the round-5 response both claimed the bound needed ~1.4e14 arrivals and that no probe could run in finite time. That was wrong: one `arrive()` call carries up to `2^32 - 1` arrivals, so round 6 crossed the ceiling in **0.07 s**. The check also runs only where a flush map is decoded, so the owner path and the `ts_arrival` path pass it unenforced. A probe is owed, and `event.h`'s "fatal error naming the limit" overstates what two of the three paths do |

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
