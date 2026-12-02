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
----------------------------- MODULE MCGivenValve -----------------------------
(***************************************************************************)
(* MCGiven's scenario against the VALVE FORK.                              *)
(*                                                                         *)
(* R5-05: the fork's only scenario, MCValveSlack, gives no handle to       *)
(* anybody (givento = NoTarget), so ArriveOnGivenHandle was unreachable    *)
(* there and nothing ever checked it.  It was a copy of the production     *)
(* spec's action, and the fork has a variable the production spec does not *)
(* - tsSeenBypassing - which the copy left out of its UNCHANGED tuple.     *)
(* TLC rejects every successor state of an action that does not specify    *)
(* every variable, so the fork was sound only because the broken action    *)
(* could never fire.                                                       *)
(*                                                                         *)
(* This scenario hands node 2 the handle, exactly as MCGiven does, so the  *)
(* action fires and the fork is checked where it used to be vacuous.       *)
(***************************************************************************)
EXTENDS BarrierArrive_Valve

MCNodes  == {0, 1, 2}
MCOwner  == 0
MCMaxGen == 3

MCPattern == [ g \in 1..3 |-> [n \in MCNodes |-> IF n = 1 THEN 1 ELSE 0] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 0, inplan |-> TRUE, kids |-> {1}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 1
MCPlans     == <<MCPlan1>>
MCPlanStart == <<1>>

MCBaseCount == [g \in 1..3 |-> 1]

MCAlterOps  == { [node |-> 1, gen |-> 1, delta |-> 1, ts |-> 1,
                  prev |-> 0, anc |-> 0, givento |-> 2] }

=============================================================================
