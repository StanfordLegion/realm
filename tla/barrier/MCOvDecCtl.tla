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
----------------------------- MODULE MCOvDecCtl -----------------------------
(***************************************************************************)
(* PR 467 review, round 8.  CONTROL for MCOvDec: the same program, with    *)
(* node 1 INSIDE the tree (an owner kid, quota 1) and not excluded.        *)
(* A DECREMENT NAMING A FUTURE GENERATION,                                 *)
(* UNDER A PLAN THAT LEAVES AN OVERSIZED NODE OUT.                         *)
(*                                                                         *)
(*        0   owner, quota 0                                               *)
(*        |- 2  quota 2                                                    *)
(*        1   excluded as oversized, ovq 1                                 *)
(*        3   makes no arrivals; issues the decrement                      *)
(*                                                                         *)
(*   g1, g2:        2->2          count 2                                  *)
(*   g3:      1->1  2->1          count 2, lowered from 3 by node 3        *)
(*                                                                         *)
(* (Node 1 sits g1 and g2 out.  That keeps the state space small and       *)
(* changes nothing that matters: its recorded amount is 1, and what the    *)
(* scenario needs from it is one arrival at g3, at or below that amount.)  *)
(*                                                                         *)
(* Node 3 lowers generation 3 by one on behalf of node 2, which then makes *)
(* one arrival there and not two.  The model's Alter cancels the ALTERER's *)
(* own unissued arrival, so the arrival being cancelled is booked to node  *)
(* 3 at g3 (Pattern[3][3] = 1, Pattern[3][2] = 1); once the alteration is  *)
(* issued nobody makes it, which is exactly the on-behalf program.         *)
(*                                                                         *)
(* Node 2 then holds one arrival below its quota of two and says nothing.  *)
(* (The C++ reproducer 'ovdec' strands a relay instead; four nodes is what *)
(* the checker used here can generate, and a gated leaf is the same        *)
(* silence.)                                                               *)
(*                                                                         *)
(* Plan 2 (from g2) is plan 1 again: it is what a rebuild from g1's        *)
(* evidence produces after the alteration retires plan 1.                  *)
(*                                                                         *)
(* THE SPEC AS IT STANDS IS CLEAN HERE, and the reason is the finding.     *)
(* When the alteration is applied the model's owner flushes generation 3   *)
(* at once (negAff), and the install of plan 2 audits generation 3 against *)
(* the new slack (the Valve term of 'deviant').  Both range over EVERY     *)
(* future generation.  barrier_impl.cc can do neither for a generation     *)
(* nobody has touched: enter_flush_from_locked and the install-time loop   *)
(* walk 'generations', the records that EXIST, and generation 3 has none.  *)
(* What the code has instead is retire_at_negative_step_locked - the       *)
(* model's 'retireNeg' - and that test leaves the excluded node's share    *)
(* out, so it does not fire.                                               *)
(*                                                                         *)
(* tla_mutate.py makes the three variants that show it:                    *)
(*   records           the owner reacts only for generations it has a      *)
(*                     record of  ->  EXPECT NextCanTrigger VIOLATED       *)
(*   records + ovfix   and retireNeg counts OvQSum  ->  clean              *)
(*   records, on MCOvDecCtl (node 1 in the tree)  ->  clean: retireNeg     *)
(*                     fires when the share is inside the tree             *)
(***************************************************************************)
EXTENDS BarrierArrive

MCNodes  == {0, 1, 2, 3}
MCOwner  == 0
MCMaxGen == 3

MCPattern ==
    [ g \in 1..3 |->
        [n \in MCNodes |-> CASE n = 1 -> (IF g = 3 THEN 1 ELSE 0)
                             [] n = 2 -> (IF g = 3 THEN 1 ELSE 2)
                             [] n = 3 -> (IF g = 3 THEN 1 ELSE 0)
                             [] OTHER -> 0 ] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

MCPlanA ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 0, inplan |-> TRUE,  kids |-> {1, 2}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE,  kids |-> {}]
          [] n = 2 -> [quota |-> 2, inplan |-> TRUE,  kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 2
MCPlans     == <<MCPlanA, MCPlanA>>
MCPlanStart == <<1, 2>>

MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]
MCAlterOps  == { [node |-> 3, gen |-> 3, delta |-> -1, ts |-> 1, prev |-> 0, anc |-> 0,
                   givento |-> NoTarget] }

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
