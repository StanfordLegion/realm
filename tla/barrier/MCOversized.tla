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

----------------------------- MODULE MCOversized -----------------------------
(***************************************************************************)
(* AN OVERSIZED EXCLUSION THAT EXCEEDS WHAT IT WAS GRANTED (R7-01, S1).    *)
(*                                                                         *)
(* Node 1's count does not fit a uint32 quota, so build_new_plan_locked     *)
(* leaves it OUT of the tree and the owner anticipates 'ovq' arrivals from  *)
(* it outside the tree.  Here it makes ONE MORE than that.                  *)
(*                                                                         *)
(*        0                 pattern g1:  node 1 -> 3  (excluded, ovq 2:     *)
(*        |- 2  q1                        ONE OVER what was anticipated)    *)
(*        |  |- 3  q1       node 2 -> 1  (relay, holds its own count)       *)
(*                          node 3 -> 0  (under: relay's quota unreachable) *)
(*        1  excluded, ovq 2                                                *)
(*                                                                         *)
(* Relay 2's subtree quota is 2 and its subtree total is 1, so it is GATED  *)
(* and its own arrival never reaches the owner on its own.  The only thing  *)
(* that can un-gate it is the owner reading node 1's direct report as a     *)
(* deviation and flushing the generation down the tree.                     *)
(*                                                                         *)
(* THE EXEMPTION MUST THEREFORE BE A QUANTITY, NOT A MEMBERSHIP.  Node 1 is *)
(* permanently off-tree, so "is it in the plan" is FALSE for ever and says  *)
(* nothing about whether THIS report is anomalous.  Only 'val > ovq' does.  *)
(* R6-02 recorded membership (std::set<NodeID> oversized_nodes) and         *)
(* suppressed the valve unconditionally; on this scenario that strands      *)
(* relay 2 and the barrier never triggers.                                  *)
(*                                                                         *)
(* EXERCISE PROOF: mutate OwnerDeviant's second arm back to the R6-02 form  *)
(*   \/ /\ m.from \notin KidsOf(Owner)                                      *)
(*      /\ OvQOf(myEpoch[Owner], m.from) = 0                                *)
(* and TLC reports a deadlock.  The battery carries this as a mutation so   *)
(* the scenario cannot silently stop testing anything.                      *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2, 3}
MCOwner  == 0
MCMaxGen == 1

MCPattern ==
    [ g \in 1..1 |->
        [n \in MCNodes |-> CASE n = 1 -> 3
                             [] n = 2 -> 1
                             [] OTHER -> 0 ] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

\* Node 1 is excluded but ANTICIPATED: ovq 2.  Every other record omits the
\*  field entirely, which reads as 0 - the pre-R7-01 shape, unchanged.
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

=============================================================================
