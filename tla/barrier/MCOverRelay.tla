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

---------------------------- MODULE MCOverRelay ----------------------------
(***************************************************************************)
(* ISOLATES CASE 2 WHERE IT IS ACTUALLY LOAD-BEARING - an over-arrival at   *)
(* an INTERIOR RELAY whose child has not arrived.                           *)
(*                                                                         *)
(* MCOver cannot do this.  Its over-arriving node is a LEAF, so its subtree *)
(* total is its own total and already meets its subtree quota: case 1 sends *)
(* the report whether or not case 2 exists, and removing case 2 changes     *)
(* nothing.  (Removing it there USED to look like a catch, but only because *)
(* the mutation also disabled the arrival itself - see battery.py.)         *)
(*                                                                         *)
(* Here node 1 is a relay: quota 1, child 3 with quota 2, so SubQ(1) = 3.   *)
(* Node 1 arrives TWICE - over its own quota - while node 3 arrives not at  *)
(* all.  So node 1 holds sub = 2, which is OVER its quota but UNDER its     *)
(* subtree quota.  Case 1 requires sub >= SubQ and is not enabled; without  *)
(* case 2 the relay takes the SILENCE branch and the generation never       *)
(* completes.                                                               *)
(*                                                                         *)
(*     0 = owner                                                            *)
(*     |- 1  quota 1, kids {3}   <- arrives 2 (over quota, under SubQ 3)    *)
(*     |  |- 3  quota 2          <- arrives 0 (the plan is wrong about it)  *)
(*     |- 2  quota 1             <- arrives 1                               *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2, 3}
MCOwner  == 0
MCMaxGen == 1

MCPattern ==
    [ g \in 1..1 |->
        [n \in MCNodes |-> CASE n = 0 -> 0
                             [] n = 1 -> 2
                             [] n = 2 -> 1
                             [] n = 3 -> 0 ] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 0, inplan |-> TRUE, kids |-> {1, 2}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {3}]
          [] n = 2 -> [quota |-> 1, inplan |-> TRUE, kids |-> {}]
          [] n = 3 -> [quota |-> 2, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 1
MCPlans     == <<MCPlan1>>
MCPlanStart == <<1>>

\* No alterations: the base count is exactly what the pattern issues.
MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]
MCAlterOps  == {}

=============================================================================
