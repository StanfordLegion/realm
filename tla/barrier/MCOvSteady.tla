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

----------------------------- MODULE MCOvSteady -----------------------------
(***************************************************************************)
(* REQUIREMENT 1: THE SAME PATTERN REPEATED MUST STAY FAST.               *)
(*                                                                         *)
(* An excluded node contributes EXACTLY what the plan recorded for it, in   *)
(* every generation.  That is the repeated pattern the arrival tree exists  *)
(* to make cheap, and the owner must not flush for it - not once, and not   *)
(* once per generation.  MCOvChange is the mirror: the same shape with the  *)
(* count CHANGED, where a flush is correct and only the hang is forbidden.  *)
(*                                                                         *)
(*        0                 g1: node 1 -> 2   node 2 -> 1   node 3 -> 1     *)
(*        |- 2  q1          g2: node 1 -> 3   node 2 -> 1   node 3 -> 1     *)
(*        |  |- 3  q1                                                       *)
(*        1  excluded                                                       *)
(*                                                                         *)
(* Node 1 is permanently off-tree and its count RISES between generations,  *)
(* which is legal and ordinary: the application simply issued more arrivals *)
(* there.  The tree is unchanged, so no plan is rebuilt and no exemption is *)
(* re-recorded.                                                            *)
(*                                                                         *)
(* WHAT THIS CATCHES.  An exemption remembered as a fixed amount is stale    *)
(* the moment the workload moves, and the owner then reads every one of     *)
(* node 1's reports as a deviation and flushes EVERY GENERATION - which is  *)
(* precisely the condition R6-02 was written to remove.  Fixing R7-01 with  *)
(* a remembered cap therefore reintroduces R6-02, and the in-tree           *)
(* 'oversized' probe measured exactly that (1.00 flushes/gen).              *)
(*                                                                         *)
(* The amount has to be DERIVED from what the plan leaves room for at the   *)
(* CURRENT expected count - expected(g) minus what the tree accounts for -  *)
(* so that it tracks the workload without any rebuild.  Identity is a plan  *)
(* fact and is stored; quantity is a current fact and must not be.          *)
(*                                                                         *)
(* This is a PERFORMANCE property, and the specs had no way to say one.     *)
(* 'flushing' is monotone per generation (every assignment preserves the    *)
(* old value in its ELSE), so the number of generations the owner flushed   *)
(* in is just a cardinality over existing state - no extra variable, no     *)
(* state-space cost.  Kept local to this module so no existing config is    *)
(* affected.                                                               *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2, 3}
MCOwner  == 0
MCMaxGen == 2

MCPattern ==
    [ g \in 1..2 |->
        [n \in MCNodes |-> CASE n = 1 -> 2
                             [] n = 2 -> 1
                             [] n = 3 -> 1
                             [] OTHER -> 0 ] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

\* 'ovq' is what the owner recorded when it excluded node 1 - the count it saw
\*  AT THAT TIME.  Generation 2 exceeds it legitimately.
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

\* THE R6-02 PROPERTY, stated at last.  Nothing in this scenario needs a
\*  flush: the tree reaches its subtree quota on its own and node 1's count
\*  reaches the owner directly.  An owner that flushes here is flushing
\*  because it misread an excluded node's ordinary arrivals as an anomaly.
OwnerNeverFlushes == Cardinality({g \in Gens : flushing[MCOwner][g]}) = 0

=============================================================================
