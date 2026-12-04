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

Re-check this table whenever `event.h` changes. A rule with no row is a rule
nobody agreed to.

## `alter_arrival_count`

| # | Rule | Test | Status |
|---|---|---|---|
| A1 | The change is PERSISTENT and alterations accumulate | `P_ALTER`, `P_REALTER`, `ownerchain` | held |
| A2 | One arrival for the altering generation, on the returned handle or one descended from it - and that is the whole requirement; later generations may use any handle | `MCGiven` (battery: "received handle drops its causal timestamp"), `gateswb`, `P_HANDOFF`, `P_ALTER` | held |
| A3 | A POSITIVE alteration keeps an arrival in reserve and makes it on the returned handle; a negative one needs no reserved arrival and its handle needs no arrival of its own | `MCAlter` (battery: "no reserved-arrival contract guard"), `MCNegative`, `unheldalter` | held |
| A3b | An unheld raising alteration is REPORTED where the generation triggers (best effort; the harmful case - triggering without the alteration - aborts instead) | `unheldalter` fires the warning, `gatephase` does not | held |
| A4 | A handle ORDERS arrivals, it does not assign them: the obligation may move or stay, so long as some arrival is ordered after the alteration | `P_HANDOFF` (the alterer hands the handle out AND keeps the added arrival), `MCGiven`, `MCHandoff` | held |
| A5 | An arrival another node still owes is NOT yours to count; a node owing nothing must not alter | none | **GAP** |
| A6 | Two alterations on one handle each need their own reserved arrival | `gateswb` variant 1 (two chained alterations, four streams) | named |
| A7 | ARRIVE EXACTLY AS MANY TIMES AS THE COUNT SAYS; surplus is undefined | `MCOver` (battery: "no eager flush on over-arrival"), `P_OVER`, `gatewin` | held |
| A8 | KEEP THE COUNT POSITIVE IN EVERY ORDER, including the owner's receive order - and Realm ABORTS when a count is driven to zero or below at any open generation | `MCNegative` (battery: "owner ignores NEGATIVE alterations"), `latedec`, `negzero`/`negmask` | held |
| A9 | CHAIN YOUR DECREMENTS so the two orders agree | `MCChainSign` ("before its PREDECESSOR"), `MCHandoff` ("before its ANCESTOR"), `ownerchain` | held |
| A10 | A negative alteration IS an arrival for its generation plus a persistent count change; the generation's count may still be positive afterwards | `MCNegative` (node 2 cancels its own arrival while nodes 1 and 3 still owe; battery control "prev hold removed, negative alteration FIRST") | held |
| A11 | Nonblocking, no round trip to the owner | none | **GAP** (a performance property; arguably not testable as a contract rule) |

## `advance_barrier` / `get_previous_phase`

| # | Rule | Test | Status |
|---|---|---|---|
| B1 | Advancing beyond the last phase returns `NO_BARRIER` | none | **GAP** - and `MAX_PHASES` is where review R5-10(a) reports a leak |
| B2 | `advance_barrier` returns a handle carrying NO adjustment branch, whichever handle it advanced | `gatephase`, `P_ALTER`, `P_HANDOFF` | named |
| C1 | `get_previous_phase` likewise carries no branch - carrying one backwards would set the gate window below the generation that needs it | `gatephase` variant 0 | named |

## `arrive`

| # | Rule | Test | Status |
|---|---|---|---|
| D1 | A poisoned `wait_on` poisons the generation; the arrival still counts | `P_POISON`, `poisonchurn` | held |
| D2 | A poisoned precondition on a REDUCTION barrier aborts | none - `poisoncap` variants are owner/non-owner on a plain barrier, and `barrier_reduce.cc` has no poison at all | **GAP + CONTRADICTED** - untested in-tree, and review R5-07(a) reports a remote count-only arrival neither aborts nor poisons consistently (`owner=1, sub=0`) |
| D3 | A count of zero does nothing at all: no arrival, no gating, no poison, no reduction value | `bigcount` variants 4 and 5 (a deferred zero-count arrival is never sent, so it cannot land late) | held |
| D4 | At most 16 poisoned generations; beyond that, abort naming the limit | `poisoncap` (16 passes, 17 aborts), ctest `barrier_regression_poisoncap_overflow` | held |
| D5 | `REALM_BARRIER_POISON_LIMIT` raises the cap, and requires rebuilding Realm | review's `poison32` run (32 passes, 33 aborts) | named - not in-tree |
| D6 | A count above `INT_MAX` WITH a reduction value aborts | none in-tree | **GAP** - the reviewer's `redbig` covers it |
| D7 | One node's arrivals for one generation stay below `INT64_MAX >> ID::NODE_FIELD_WIDTH` (~2^47 by default); the ceiling moves with the node-id width | none in-tree | **GAP** - reachable only by a program making ~1.4e14 arrivals |

## What this exposes

Four gaps and two contradictions, all of which existed before the table did:

- **A5** has no test at all, and it is the rule that round 4 spent the most
  discussion on (whether a node that owes nothing may alter).
- **B1**/**D6** are untested boundaries; both are places review round 5 found
  defects nearby (`MAX_PHASES`, `arrive(count > INT_MAX, &v)`).
- **D2** is the important one: the prose states poison behaviour that R5-07
  reports the implementation does not have, AND it has no in-tree test.
  **D3 is settled** - a zero count is now universally ignored, which removes the
  inconsistency R5-07(b) found (poison on 3 of 5 placements) by removing the
  case rather than by plumbing a bit through a full message header. Either the code is wrong or the documentation is, and until that is
  settled no client can rely on either.

The first use of this table corrected one of its own rows: D2 was written
against `poisoncap` variant 1 on the assumption that it was the reduction case.
It is not - the variants are owner versus non-owner on a plain barrier - so the
rule had no test rather than a weak one. That is the failure mode the table is
for: a rule believed covered by a test that covers something adjacent.
