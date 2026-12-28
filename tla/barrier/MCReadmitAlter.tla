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
\*  the state is reachable.  A run in which it passes means the expiry is no
\*  longer wired into the transition relation and ReadmittedAfterRaise has gone
\*  back to being true by definition.
\*
\* ROUND 10 FOUND THREE THINGS WRONG WITH THE FIRST VERSION OF THIS, and all
\* three are worth recording because each is a different way a witness can be
\* useless.
\*
\*  (a) IT WAS NEVER WIRED.  It appeared in no .cfg and in no battery row, so
\*      it had never been evaluated once.  A witness nobody runs is a comment.
\*      It is now checked by the ReadmitReach.cfg rows in battery.py's
\*      SCENARIOS list, which also state the outcome each must give.
\*
\*  (b) IT WAS TRUE FOR THE WRONG REASON WHEN WIRED.  It read
\*      'localTotal[2][2] = 0' and was violated in 4 steps even with 'Arrive'
\*      decoupled from the gate entirely.  Every AlterOp is optional and may be
\*      issued at any point, so node 2 can make its generation-2 arrival BEFORE
\*      it ever raises generation 1: at that moment it has no floor, the
\*      arrival is an ordinary tree arrival, and 'localTotal[2][2]' is 1
\*      without re-admission having happened at all.  The repair is to ask for
\*      TWO tree arrivals from node 2 at generation 2, which is the quota
\*      MCPlan2 gives it: node 2 owes one base arrival per generation and ONE
\*      MORE from the raise, so a second arrival at generation 2 requires the
\*      raise to have been issued (hence a floor at generation 1) and the floor
\*      to have expired (hence re-admission).  Neither half can be skipped.
\*
\*  (c) THE MUTATION PAIRED WITH IT WAS TAUTOLOGICAL.  The battery row deletes
\*      the expiry from 'TsGated', and 'ReadmittedAfterRaise' is written in
\*      terms of 'Bypassing', which is DEFINED by TsGated - so the mutation
\*      rewrites the property as well as the transition relation, and its
\*      violation says nothing about where the expiry is used.  This witness is
\*      written purely in terms of 'localTotal', which no mutation of the gate
\*      can redefine, and it is checked on BOTH arms: it must be violated on
\*      the shipped spec (the state is reachable) and must HOLD once the expiry
\*      is deleted (node 2 never gets back into the tree).  That pair is the
\*      proof; the ReadmittedAfterRaise row above is retained as a statement of
\*      the property, not as evidence.
\*  WHERE IT LIVES: MCReadmitReach.tla, which is this scenario with MaxGen cut
\*  from 3 to 2.  Not here, because the must-hold arm of the pair needs an
\*  EXHAUSTIVE run and this scenario does not exhaust - its own unmutated
\*  control is reported as "bounded clean to depth 21 (900s)" by battery.py.
\*  Generation 3 is not part of what the witness is about.

=============================================================================
