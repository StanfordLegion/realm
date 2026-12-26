\* Copyright 2026 Stanford University, NVIDIA Corporation
\* SPDX-License-Identifier: Apache-2.0
\*
\* Licensed under the Apache License, Version 2.0 (the "License");
\* you may not use this file except in compliance with the License.
\* You may obtain a copy of the License at
\*
\*     http://www.apache.org/licenses/LICENSE-2.0
\*
\* Unless required by applicable law or agreed to in writing, software
\* distributed under the License is distributed on an "AS IS" BASIS,
\* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
\* See the License for the specific language governing permissions and
\* limitations under the License.

-------------------------- MODULE MCReadmitAlter --------------------------

-------------------------------- MODULE MCDip --------------------------------
(***************************************************************************)
(* PR 467 review, round 8 (F5).  THE CROSS-GENERATION DIP.                 *)
(*                                                                         *)
(* Round 7 ruled that issue order across generations is free: "one node    *)
(* may lower G+1 before another raises G, with no synchronization between  *)
(* them".  The Alter guard was relaxed this round to allow it (rule 9 now  *)
(* constrains only the generation that is next to trigger), and no in-tree *)
(* scenario exercises the relaxed guard.                                   *)
(*                                                                         *)
(*   base:   g1: 1->1          g2: 2->1          count 1 and 1             *)
(*   node 1 raises g1 by 1 (persistent), so it makes 2 at g1 and 1 at g2   *)
(*   node 2 lowers g2 by 1, cancelling its own arrival there               *)
(*   final:  g1 count 2, g2 count 1                                        *)
(*                                                                         *)
(* If the decrement reaches the owner first, expected[2] is 0 until the    *)
(* raise lands.  Nothing may observe that: generation 1 cannot trigger     *)
(* before the raise (its arrivals are gated on it).                        *)
(*                                                                         *)
(* THE MODEL CANNOT SAY "node 1 WILL raise".  Every AlterOp is optional,    *)
(* so with the relaxed guard the model also contains the ILLEGAL program   *)
(* in which node 2 lowers g2 and node 1 then spends its one arrival        *)
(* without ever raising: g2 triggers on a count of 0, and plain            *)
(* TriggerCountPositive reports it.  The legal program is the set of       *)
(* behaviours in which the raise is issued, so that is what Dip.cfg        *)
(* conditions on.                                                          *)
(*                                                                         *)
(*   Dip.cfg         PositiveIfRaised in place of TriggerCountPositive;    *)
(*                   EXPECT clean                                          *)
(*   DipReach.cfg    adds DipNotReached; EXPECT IT VIOLATED - the proof    *)
(*                   that the issue-order dip is reached with the raise    *)
(*                   still to come, so Dip.cfg is not vacuous              *)
(*   DipNoRaise.cfg  the illegal program alone (no raise in AlterOps);     *)
(*                   EXPECT TriggerCountPositive VIOLATED                  *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2}
MCOwner  == 0
MCMaxGen == 2

MCPattern ==
    [ g \in 1..2 |->
        [n \in MCNodes |-> CASE n = 1 -> (IF g = 1 THEN 1 ELSE 0)
                             [] n = 2 -> (IF g = 2 THEN 1 ELSE 0)
                             [] OTHER -> 0 ] ]

\* nobody but the owner is in the plan: every arrival reports direct
MCPlan1 ==
    [n \in MCNodes |->
        IF n = 0 THEN [quota |-> 0, inplan |-> TRUE,  kids |-> {}]
                 ELSE [quota |-> 0, inplan |-> FALSE, kids |-> {}] ]

MCNumPlans  == 1
MCPlans     == <<MCPlan1>>
MCPlanStart == <<1>>

MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]

TheRaise == [node |-> 1, gen |-> 1, delta |-> 1, ts |-> 1, prev |-> 0, anc |-> 0,
             givento |-> NoTarget]
TheLower == [node |-> 2, gen |-> 2, delta |-> -1, ts |-> 2, prev |-> 0, anc |-> 0,
             givento |-> NoTarget]

MCAlterOps        == {TheRaise, TheLower}
MCAlterOpsNoRaise == {TheLower}

RaiseIssued == TheRaise \notin unaltered

\* Rule 9 for the LEGAL behaviours: the ones in which the raise is issued.
PositiveIfRaised ==
    RaiseIssued => (\A g \in Gens : triggered[g] => (expected[g] > 0))

\* Stated to be VIOLATED (DipReach.cfg): the decrement has been APPLIED,
\*  generation 2's count is non-positive, the raise has not been issued yet,
\*  and node 1 still owes the arrival that lets it raise.
DipNotReached == ~( (~RaiseIssued) /\ (expected[2] <= 0) /\ (unissued[1][1] > 0) )

=============================================================================
