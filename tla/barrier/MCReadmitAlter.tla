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
EXTENDS BarrierArrive

\* P5 (RULINGS.md): AN ALTERATION MUST NOT COST A NODE THE FAST PATH FOR EVER.
\*
\* Node 2 alters at generation 1, so its arrivals carry a floor and bypass the
\* tree.  Plan 1 therefore leaves it out, which is correct WHILE the alteration
\* is outstanding.  Plan 2, from generation 2, puts it back under node 1 with a
\* quota of two - the shape the owner would build once the alteration has
\* landed and node 2's arrivals are in the evidence again.
\*
\* WITH the floor expiring (myTsGen[2] = 1 <= watermark from generation 2 on),
\* node 2's arrivals go through the tree, node 1's subtree quota of three is
\* reachable, and the run completes.
\*
\* WITHOUT it the floor is permanent: node 2 keeps bypassing, node 1 waits on
\* rule 1's child-wait for a report that never comes, and its whole subtree is
\* stranded.  That is the deadlock P5 exists to prevent, and it is also what a
\* permanent exclusion costs in the field - O(N) messages for ever.
MCNodes  == {0, 1, 2}
MCOwner  == 0
MCMaxGen == 3

\* THE BASE ONLY - one arrival per node.  Alter ADDS its delta to the altering
\*  node's 'unissued', so the raise creates its own obligation and must not be
\*  pre-counted here.  Doing so made Total(g) one higher than the arrivals the
\*  scenario could issue, and both arms violated TriggerCorrect - a broken
\*  scenario, not a finding.
MCPattern ==
    [ g \in 1..3 |-> [n \in MCNodes |-> 1] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

\* plan 1: node 2 is altering, so it is out of the tree - correct for gen 1
MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 1, inplan |-> TRUE, kids |-> {1}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

\* plan 2: node 2 is BACK, as a leaf under node 1
MCPlan2 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 1, inplan |-> TRUE, kids |-> {1}]
          [] n = 1 -> [quota |-> 1, inplan |-> TRUE, kids |-> {2}]
          [] n = 2 -> [quota |-> 2, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 2
MCPlans     == <<MCPlan1, MCPlan2>>
MCPlanStart == <<1, 2>>

\* the count BEFORE the alteration: one arrival per node.  The raise takes
\*  every generation to four, which is what Pattern sums to.
MCBaseCount == [g \in 1..MCMaxGen |-> 3]

MCAlterOps  == { [node |-> 2, gen |-> 1, delta |-> 1, ts |-> 1,
                  prev |-> 0, anc |-> 0, givento |-> NoTarget] }

TheRaise    == CHOOSE a \in MCAlterOps : TRUE
RaiseIssued == TheRaise \notin unaltered

\* P5, AS A SAFETY PROPERTY.
\*
\*  Deadlock detection cannot answer this question.  Every AlterOp is
\*  optional, so the model also contains the behaviour in which node 2 never
\*  raises - and there MCPlan2's quota of two is unreachable for a reason that
\*  has nothing to do with the floor, so BOTH arms deadlock and the experiment
\*  says nothing.  (That is what the first run of this scenario did.)
\*
\*  State it directly instead: once the raise has been issued and the
\*  generation it named has TRIGGERED, node 2's arrivals must no longer be
\*  routed around the tree.  With the floor expiring this holds; with the
\*  floor permanent it is false from generation 2 on, which is precisely the
\*  "an alteration costs the fast path for ever" that RULINGS.md P5 forbids.
ReadmittedAfterRaise ==
    (RaiseIssued /\ (watermark >= 1) /\ (watermark < MCMaxGen))
        => ~Bypassing(2, watermark + 1)

\* NON-VACUITY WITNESS, AND IT IS MEANT TO BE VIOLATED.
\*
\*  The property above is a safety property, so it is satisfied just as well by
\*  a run that never reaches the interesting state at all.  Round 9 showed that
\*  is not hypothetical here: 'Bypassing' was referenced by nothing except that
\*  property, while 'Arrive' routed on a bare 'myTs[n][g] > 0' which never
\*  expires, so node 2 never once got back into the tree in ANY of 433,387
\*  states and the property held for the wrong reason entirely.
\*
\*  Checking THIS invariant must FAIL, and the counterexample is the proof that
\*  the state is reachable: node 2 making an arrival at generation 2 that is
\*  counted in the tree rather than sent around it.  A run in which it passes
\*  means the expiry is no longer wired into the transition relation and
\*  ReadmittedAfterRaise has gone back to being true by definition.
NeverBackInTree == localTotal[2][2] = 0

=============================================================================
