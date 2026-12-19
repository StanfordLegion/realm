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

----------------------------- MODULE MCOvChange -----------------------------
(***************************************************************************)
(* REQUIREMENT 2: WHEN THE PATTERN CHANGES, BE SLOW BUT NEVER WRONG.      *)
(*                                                                         *)
(* The mirror of MCOvSteady.  Same tree, same exclusion, but at generation  *)
(* 2 the excluded node contributes 3 where the plan recorded 2.  The plan   *)
(* has not been rebuilt yet, so the owner is holding a stale amount - which *)
(* is exactly the situation a conservative valve exists for.                *)
(*                                                                         *)
(*        0                 g1: 1->2  2->1  3->1   (matches ovq: fast)     *)
(*        |- 2  q1          g2: 1->3  2->1  3->0   (deviates: must flush)  *)
(*        |  |- 3  q1                                                      *)
(*        1  excluded, ovq 2                                               *)
(*                                                                         *)
(* At g2 the excluded node takes node 3's arrival, so relay 2 is one short  *)
(* of its subtree quota and gated.  Only the owner reading the mismatch as  *)
(* a deviation can un-gate it.                                             *)
(*                                                                         *)
(* THIS SCENARIO DELIBERATELY DOES NOT ASSERT 'OwnerNeverFlushes'.  A flush *)
(* here is the correct outcome, not a defect: the pattern changed, and a    *)
(* flush that was not needed costs a broadcast while a flush withheld       *)
(* strands a relay for ever.  What IS asserted is that the owner ends up    *)
(* holding the whole count - no hang - which is the only thing requirement  *)
(* 2 forbids.                                                              *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2, 3}
MCOwner  == 0
MCMaxGen == 2

MCPattern ==
    [ g \in 1..2 |->
        [n \in MCNodes |-> CASE n = 1 -> (IF g = 1 THEN 2 ELSE 3)
                             [] n = 2 -> 1
                             [] n = 3 -> (IF g = 1 THEN 1 ELSE 0)
                             [] OTHER -> 0 ] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 0, inplan |-> TRUE,  kids |-> {2}]
          [] n = 1 -> [quota |-> 0, inplan |-> FALSE, kids |-> {}, ovq |-> 2]
          [] n = 2 -> [quota |-> 1, inplan |-> TRUE,  kids |-> {3}]
          [] n = 3 -> [quota |-> 1, inplan |-> TRUE,  kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 1
MCPlans     == <<MCPlan1>>
MCPlanStart == <<1>>

MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]
MCAlterOps  == {}

AllIssued == \A n \in MCNodes, g \in Gens : unissued[n][g] = 0

\* No hang: once every arrival is issued and nothing is in flight, the owner
\*  holds the whole count for every generation.  Does not mention 'triggered'
\*  - that is a step of its own and may simply not have been taken yet.
OwnerHasAll == (AllIssued /\ (msgs = {}))
                 => (\A g \in Gens :
                       ownerAcc[g] + localTotal[MCOwner][g] + TsTotal(g) = expected[g])

=============================================================================
