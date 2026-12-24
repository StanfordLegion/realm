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
------------------------------ MODULE MCOvSlack ------------------------------
(***************************************************************************)
(* PR 467 review, round 8 (R8-07).  THE EXCLUDED SHARE IN THE SLACK TESTS. *)
(*                                                                         *)
(* R7-01 had two halves.  The exemption test (how much an excluded node    *)
(* may report before it reads as a deviation) is covered by MCOversized,   *)
(* MCOvSteady and MCOvChange.  The other half - the slack valve has to     *)
(* count the excluded share, or it compares against a total the tree can   *)
(* never reach - put '+ OvQSum' into two places in the spec, and no        *)
(* scenario needs it: the three scenarios with an 'ovq' have no            *)
(* alteration, so no timestamped arrival ever meets an excluded node.      *)
(* This one does.                                                          *)
(*                                                                         *)
(*        0   owner, quota 0                                               *)
(*        |- 2  quota 2                                                    *)
(*        1   excluded as oversized, ovq 1                                 *)
(*        3   altered at g1, so its arrivals bypass the tree               *)
(*                                                                         *)
(*   g1:  1->1  2->2  3->1, and node 3 raises by 1: it makes 2  count 5    *)
(*   g2:  1->1  2->1  3->2 (+1 from the raise = 3)              count 5    *)
(*                                                                         *)
(* At g2 node 3 takes one of node 2's arrivals.  Node 2 holds one arrival  *)
(* below its quota of two and says nothing; node 1 reports its recorded    *)
(* amount and is exempt.  The only thing that can un-gate node 2 is the    *)
(* owner noticing that the bypassed arrivals (3), the tree's prediction    *)
(* (2) and the excluded share (1) add up to more than the count (5).       *)
(* Without the excluded share the sum is exactly 5 and nothing fires.      *)
(*                                                                         *)
(* Plan 2 (from g2) is plan 1 again: node 3's first bypass retires plan 1  *)
(* (tsSeenBypassing), and the rebuild reproduces it.                       *)
(*                                                                         *)
(*   spec as it stands               EXPECT clean                          *)
(*   noovslack1 (tla_mutate.py)      EXPECT NextCanTrigger VIOLATED        *)
(*   noovslack2                      EXPECT NextCanTrigger VIOLATED        *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2, 3}
MCOwner  == 0
MCMaxGen == 2

MCPattern ==
    [ g \in 1..2 |->
        [n \in MCNodes |-> CASE n = 1 -> 1
                             [] n = 2 -> (IF g = 1 THEN 2 ELSE 1)
                             [] n = 3 -> (IF g = 1 THEN 1 ELSE 2)
                             [] OTHER -> 0 ] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

MCPlanA ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 0, inplan |-> TRUE,  kids |-> {2}]
          [] n = 1 -> [quota |-> 0, inplan |-> FALSE, kids |-> {}, ovq |-> 1]
          [] n = 2 -> [quota |-> 2, inplan |-> TRUE,  kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 2
MCPlans     == <<MCPlanA, MCPlanA>>
MCPlanStart == <<1, 2>>

MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]
MCAlterOps  == { [node |-> 3, gen |-> 1, delta |-> 1, ts |-> 1, prev |-> 0, anc |-> 0,
                  givento |-> NoTarget] }

AllIssued == \A n \in MCNodes, g \in Gens : unissued[n][g] = 0

\* NO HANG.  Once every arrival and every alteration has been issued and
\*  nothing is in flight, the NEXT generation to trigger holds its whole
\*  count - so Trigger is enabled and the run can go on.
NextCanTrigger ==
    (AllIssued /\ (msgs = {}) /\ (unaltered = {}))
        => (\A g \in Gens :
              (g = watermark + 1) =>
                  (ownerAcc[g] + Accounted(MCOwner, g) + TsTotal(g) = expected[g]))

=============================================================================
