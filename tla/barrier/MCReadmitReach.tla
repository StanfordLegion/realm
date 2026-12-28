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

-------------------------- MODULE MCReadmitReach --------------------------
EXTENDS BarrierArrive

\* P5's NON-VACUITY WITNESS, on the smallest scenario that can carry it.
\*
\* MCReadmitAlter is the scenario; this is the same setup with MaxGen cut from
\* 3 to 2, and it exists for one reason: THE WITNESS HAS TO BE CHECKED ON BOTH
\* ARMS, AND A MUST-HOLD ARM NEEDS AN EXHAUSTIVE RUN.  MCReadmitAlter does not
\* exhaust - its own unmutated control is reported as "bounded clean to depth 21
\* (900s)" by battery.py, so neither arm of a two-sided proof could be more than
\* bounded on it.  "No violation found in 900 seconds" is evidence; it is not
\* the claim the row makes.
\*
\* Generation 3 is not needed.  The witness is about node 2's arrivals at
\* GENERATION 2 - the first generation after the one it altered - so a run that
\* reaches generation 2 reaches everything the property is about.
\*
\* THE WITNESS, and why it reads '< 2' rather than '= 0'.  Round 9 wrote it as
\* 'localTotal[2][2] = 0' and round 10 found three separate things wrong with
\* that; all three are recorded on the invariant in MCReadmitAlter.tla, because
\* each is a different way a witness can be useless.  The short form:
\*
\*   - EVERY AlterOp IS OPTIONAL, so node 2 can make its generation-2 arrival
\*     BEFORE it ever raises generation 1.  At that moment it has no floor, the
\*     arrival is an ordinary tree arrival, and 'localTotal[2][2]' is 1 without
\*     re-admission having happened at all - so '= 0' is violated for a reason
\*     that has nothing to do with the expiry.
\*   - ASKING FOR TWO closes that.  Node 2 owes one base arrival per generation
\*     and ONE MORE from the raise, which is exactly the quota MCPlan2 gives it.
\*     A second tree arrival at generation 2 therefore requires both that the
\*     raise was issued (hence a floor at generation 1) and that the floor
\*     expired (hence re-admission).  Neither half can be skipped.
\*   - IT IS STATED IN TERMS OF 'localTotal' ALONE, which no mutation of the
\*     gate can redefine.  The property it replaces was written in terms of
\*     'Bypassing', which is DEFINED by TsGated - so the battery row that
\*     deletes the expiry from TsGated rewrote the property as well as the
\*     transition relation, and its violation said nothing about where the
\*     expiry is used.
\*
\* battery.py checks this on BOTH arms: it must be VIOLATED on the shipped spec
\* (the state is reachable) and must HOLD once the expiry is deleted (node 2
\* never gets back into the tree).  That pair is the proof.
MCNodes  == {0, 1, 2}
MCOwner  == 0
MCMaxGen == 2

\* THE BASE ONLY - one arrival per node.  Alter ADDS its delta to the altering
\*  node's 'unissued', so the raise creates its own obligation and must not be
\*  pre-counted here.
MCPattern ==
    [ g \in 1..2 |-> [n \in MCNodes |-> 1] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

\* plan 1: node 2 is altering, so it is out of the tree - correct for gen 1
MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 1, inplan |-> TRUE, kids |-> {1}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

\* plan 2: node 2 is BACK, as a leaf under node 1 with a quota of two
MCPlan2 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 1, inplan |-> TRUE, kids |-> {1}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {2}]
          [] n = 2 -> [quota |-> 2, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 2
MCPlans     == <<MCPlan1, MCPlan2>>
MCPlanStart == <<1, 2>>

\* the count BEFORE the alteration: one arrival per node
MCBaseCount == [g \in 1..MCMaxGen |-> 3]

MCAlterOps  == { [node |-> 2, gen |-> 1, delta |-> 1, ts |-> 1,
                  prev |-> 0, anc |-> 0, givento |-> NoTarget] }

Node2NeverFullTree == localTotal[2][2] < 2

=============================================================================
