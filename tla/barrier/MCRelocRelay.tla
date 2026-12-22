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
---------------------------- MODULE MCRelocRelay ----------------------------
(***************************************************************************)
(* PR 467 review, round 8 (B5).  RELOCATION UNDER A RELAY.                 *)
(*                                                                         *)
(* MCReloc - the scenario R7-03b's fix was proven on - has no tree: the    *)
(* owner predicts everything and nothing waits on anyone.  This is the     *)
(* smallest tree in which a relocating node sits BELOW a relay:            *)
(*                                                                         *)
(*        0   owner, quota 0                                               *)
(*        |- 1  relay, quota 1                                             *)
(*           |- 2  leaf, quota 1, and in RelocNodes                        *)
(*                                                                         *)
(* When node 2 relocates its arrival, the owner is credited (relocTotal)   *)
(* and node 2 never speaks.  Relay 1 holds its own arrival below a subtree *)
(* quota of 2 and waits for a child that will not report.                  *)
(*                                                                         *)
(* barrier_impl.cc un-sticks this with the owner's rule-2 self-flush: the  *)
(* relocated arrival puts accounted() above the owner's quota, the owner   *)
(* enters flush and fans it down.  That is the fix for "Finding 1" of the  *)
(* round-7 adversarial pass, and in-tree 'relocswitch' covers it.          *)
(*                                                                         *)
(* ArriveRelocated in BarrierArrive.tla has no such reaction - it moves a  *)
(* count and leaves 'flushing' and 'msgs' UNCHANGED - so EXPECT A          *)
(* VIOLATION of NextCanTrigger (or a deadlock) on the spec as it stands.   *)
(* tla_mutate.py's 'relocfix' adds the owner reaction; with it this        *)
(* scenario must be clean.                                                 *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2}
MCOwner  == 0
MCMaxGen == 1

MCPattern ==
    [ g \in 1..1 |-> [n \in MCNodes |-> IF n = 0 THEN 0 ELSE 1] ]

MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 0, inplan |-> TRUE, kids |-> {1}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {2}]
          [] OTHER  -> [quota |-> 1, inplan |-> TRUE, kids |-> {}] ]

MCNumPlans  == 1
MCPlans     == <<MCPlan1>>
MCPlanStart == <<1>>

MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]
MCAlterOps  == {}

AllIssued == \A n \in MCNodes, g \in Gens : unissued[n][g] = 0

\* NO HANG.  Once every arrival and every alteration has been issued and
\*  nothing is in flight, the NEXT generation to trigger holds its whole
\*  count - so Trigger is enabled and the run can go on.  Stated about the
\*  next generation only: a later one may legitimately be waiting on what
\*  that trigger does (a retirement, a plan switch).
NextCanTrigger ==
    (AllIssued /\ (msgs = {}) /\ (unaltered = {}))
        => (\A g \in Gens :
              (g = watermark + 1) =>
                  (ownerAcc[g] + Accounted(MCOwner, g) + TsTotal(g) = expected[g]))

=============================================================================
