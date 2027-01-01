#!/usr/bin/env python3
# Copyright 2026 Stanford University, NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The MUTATION BATTERY for the scalable-barrier specifications.
#
# Both protocol documents end with the same instruction: "if you change any of
# these rules, re-run the battery."  This is the battery.  Each row disables
# one protocol rule and model-checks a scenario CHOSEN TO CATCH exactly that
# mutation - the pairing is load-bearing, not cosmetic: this project produced
# two false verification results from mutations paired with scenarios that
# lacked the structure to catch them (see ARRIVAL_PROTOCOL.md section 7, the
# masking note).
#
# Verdicts:
#   OK  caught      - the scenario rejects the mutated spec, as expected
#   OK  benign      - a deliberate negative control passed, as expected
#   XX  ...         - a mismatch: either a rule has silently become redundant
#                     (investigate before celebrating - see the child-wait and
#                     stale-edge histories, which went opposite ways) or a
#                     scenario has lost its teeth
#   EDIT-FAIL       - a mutation pattern no longer matches the spec exactly
#                     once; the battery REFUSES to run rather than silently
#                     testing the wrong site (this exact failure produced a
#                     false result once)
#
# Usage:  python3 battery.py [arrival|gate|alter|notify|valve|liveness|all]
#         'liveness' also runs the SCENARIOS list - unmutated runs whose
#         expected outcome is stated, including the ones that MUST be violated.
# Needs:  java on PATH or at JAVA below; tools/tla2tools.jar (see README.md).
# Time:   ~15-30 min for 'all', of which the liveness suite is ~2 min.  Rows that catch stop at the violation and are
#         fast; NOT-CAUGHT rows and negative controls explore the whole state
#         space.  TLC scratch can reach tens of GB - it is confined to a
#         temp dir and removed per row.
#
# NEVER point this at the canonical .tla files in place: every row runs on a
# COPY in a scratch directory.  A killed run must not be able to leave a
# mutated spec on disk (that also happened once).

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
JAVA = os.environ.get("TLA_JAVA", "/opt/homebrew/opt/openjdk/bin/java")
if not os.path.exists(JAVA):
    JAVA = "java"
JAR = os.environ.get("TLA_JAR", os.path.join(HERE, "tools", "tla2tools.jar"))

# (name, config, module, expect, [(old, new), ...][, {allowed invariants}])
#   expect:  "CATCH"  - the mutation must be caught, and by a protocol
#                       property (see NOT_A_CATCH) and, if the row names a
#                       set, by one of those
#            "BENIGN" - a negative control: the mutation must NOT be caught
#   The SCENARIO is part of the claim, not a backdrop.  The same mutation can
#   be load-bearing in one scenario and benign in another - ANCESTOR_HOLD is
#   caught on MCHandoff and benign on MCAlter, because on MCAlter the altering
#   node's own arrival floor already gates the generation.
ARRIVAL = [
 ("no deferral: park condition disabled", "Park.cfg", "MCPark", "CATCH",
  [("         ELSE IF curPlan[m.to].inplan /\\ (invalEpoch[m.to] < myEpoch[m.to])",
    "         ELSE IF FALSE")]),
 ("forget the child list BEFORE forwarding the invalidation", "Park.cfg", "MCPark", "CATCH",
  [("""                                 \\cup { [ kind |-> "invalidate", from |-> m.to,
                                          to |-> c, epoch |-> m.epoch ] : c \\in kids }""", "")]),
 ("accept stale reports (running total may go down)", "Double.cfg", "MCDouble", "CATCH",
  [("    /\\ m.val > childAcc[m.to][m.from][m.gen]\n", "")]),
 # SUBSUMED BY THE OWNER VALVE (BarrierArrive rule 6): under quota-gated
 #  forwarding the mask probe found NO scenario that strands without the
 #  case-3 flush signal - the owner's non-kid/value tests recover every one.
 #  The signal stays in the implementation regardless: its flush traffic is
 #  the plan-learning evidence (ARRIVAL_PROTOCOL.md section 11).
 ("case 3 sends its count but NO flush signal (subsumed)", "Stale.cfg", "MCStale", "BENIGN",
  [("""                /\\ msgs' = msgs \\cup Send(n, g, sub)
                           \\cup {[ kind |-> "flush", from |-> n, to |-> Owner, gen |-> g,
                                   cum |-> sub ]}""",
    """                /\\ msgs' = msgs \\cup Send(n, g, sub)""")]),
 # R6-22: THE MUTATION HAS TO LEAVE THE NODE ABLE TO ARRIVE.  Setting case
 #  2's guard to FALSE on its own also disables the LAST disjunct for the same
 #  state, because that one requires 'lt <= quota' - so a node with lt > quota
 #  had no enabled disjunct and the run deadlocked.  That deadlock was the
 #  mutation breaking Arrive, not evidence that eager flush matters.  Widening
 #  the last guard to TRUE removes the FLUSH while keeping the ARRIVAL, which
 #  is what the row claims to test.
 ("no eager flush on over-arrival", "OverRelay.cfg", "MCOverRelay", "CATCH",
  [("                /\\ lt > curPlan[n].quota                            \\* case 2: over-arrival",
    "                /\\ FALSE"),
   ("                /\\ lt <= curPlan[n].quota",
    "                /\\ TRUE")]),
 # THE LEAF SCENARIO CANNOT SEE IT, and saying so is the point.  MCOver's
 #  over-arriving node is a LEAF, so its subtree total IS its own total and
 #  already meets its subtree quota: case 1 reports whether or not case 2
 #  exists.  Recorded as a negative control so that a future change which
 #  makes this fire is visible as a change in meaning - and so nobody
 #  re-points the row above back at the scenario that taught nothing.
 ("no eager flush on over-arrival, at a LEAF (control)", "Over.cfg", "MCOver", "BENIGN",
  [("                /\\ lt > curPlan[n].quota                            \\* case 2: over-arrival",
    "                /\\ FALSE"),
   ("                /\\ lt <= curPlan[n].quota",
    "                /\\ TRUE")]),
 ("no pinning: reports follow the current plan", "Double.cfg", "MCDouble", "CATCH",
  [("TargetOf(n, g) == IF reportTo[n][g] # NoTarget THEN reportTo[n][g] ELSE ParentOf(n)",
    "TargetOf(n, g) == ParentOf(n)")]),
 # T4-05 / T4-02: the R2-09 and R3-06 plan-switch guards are UNREACHABLE in
 #  every scenario with three plans or fewer, which was all of them.  Plan4Tiny
 #  is the minimal 3-node, 4-plan scenario that executes all four branches, so
 #  these two rows are the first thing that can tell us whether the guards
 #  matter.  The round-4 TLA+ review claims both are safety-critical, contrary
 #  to the "convergence only" comments; these rows decide it.
 ("R2-09: stale invalidation clears a newer installed plan", "Plan4Tiny.cfg", "MCPlan4Tiny", "CATCH",
  [("""                      /\\ curPlan' = IF live THEN [curPlan EXCEPT ![m.to] = Plans[dk][m.to]]
                                     ELSE IF myEpoch[m.to] > m.epoch THEN curPlan""",
    """                      /\\ curPlan' = IF live THEN [curPlan EXCEPT ![m.to] = Plans[dk][m.to]]
                                     ELSE IF FALSE THEN curPlan""")],
  {"ReachableWhileHolding"}),
 ("R3-06: stale invalidation unparks a newer plan", "Plan4Tiny.cfg", "MCPlan4Tiny", "CATCH",
  [("                      live == (dk > m.epoch) /\\ (myEpoch[m.to] <= m.epoch)",
    "                      live == (dk > m.epoch)")]),
 ("no live guard: parked plan installed by its own retirement", "Strand2.cfg", "MCStrand2", "CATCH",
  # R3-06 added the myEpoch conjunct; the mutation still removes the liveness
  #  guard, which is what it tests.
  [("                      live == (dk > m.epoch) /\\ (myEpoch[m.to] <= m.epoch)",
    "                      live == (dk > 0) /\\ (myEpoch[m.to] <= m.epoch)")]),
 # R5-12 - IS GUARD #3 SAFETY OR CONVERGENCE?  Round 4 put "this is SAFETY, not
 #  convergence" on the RecvNewPlan guard that keeps the NEWER parked epoch.
 #  Review round 5 says that is the wrong guard: the install guard above already
 #  drops a newplan no newer than what this node holds, so letting an older one
 #  displace a newer PARK costs convergence, not safety.  Recorded as BENIGN so
 #  the battery states the answer rather than the claim - if it is ever caught,
 #  this row fails and the comment goes back.
 ("older newplan displaces a newer parked plan (convergence, not safety)",
  "Plan4Tiny.cfg", "MCPlan4Tiny", "BENIGN",
  [("""                     /\\ deferEpoch' = [deferEpoch EXCEPT ![m.to] =
                                         IF m.epoch > deferEpoch[m.to]
                                           THEN m.epoch ELSE deferEpoch[m.to]]""",
    """                     /\\ deferEpoch' = [deferEpoch EXCEPT ![m.to] = m.epoch]""")]),
 # R5-13: a row that applied the SAME edit as "unparks a newer plan" above,
 #  under a name claiming it covered the DEFERRED guard as well.  It did not -
 #  identical mutations cannot test different guards - and the dk conjunct it
 #  was supposed to reach is already covered by the "dk > 0" row above it.
 #  Removed rather than renamed: two names for one mutation inflate what the
 #  battery looks like it checks.
 ("no install guard: newplan installed after its retirement was seen", "Strand2.cfg", "MCStrand2", "CATCH",
  [("    /\\ IF (myEpoch[m.to] >= m.epoch) \\/ (invalEpoch[m.to] >= m.epoch)",
    "    /\\ IF myEpoch[m.to] >= m.epoch")]),
 # REPOINTED under quota-gated forwarding: the owner valve rescues MCStale's
 #  strand, but five other scenarios still catch this one.
 ("no planless-outsider", "Double.cfg", "MCDouble", "CATCH",
  # R2-09 reshaped this branch (the stale-invalidation guard); the mutation
  #  still removes the planless-outsider transition, which is what it tests.
  [("""                                     ELSE IF myEpoch[m.to] > m.epoch THEN curPlan
                                     ELSE [curPlan EXCEPT ![m.to] =
                                             [quota |-> 0, inplan |-> FALSE,
                                              kids |-> {}]]""",
    """                                     ELSE curPlan""")]),
 # SUBSUMED BY THE OWNER VALVE, same verdict and same caveat as the
 #  immediate case-3 signal above: retained for plan learning.
 ("no retroactive case 3 (subsumed)", "Stale.cfg", "MCStale", "BENIGN",
  [("""                                 \\cup (IF ~live /\\ (m.to # Owner)
                                         THEN { [ kind |-> "flush", from |-> m.to,
                                                  to |-> Owner, gen |-> g ] :
                                                  g \\in { h \\in Gens :
                                                            ~triggered[h]
                                                            /\\ Accounted(m.to, h) > 0 } }
                                         ELSE {})""", "")]),
 # R6-22: and the same correction here.  A flushing OUTSIDER had no enabled
 #  disjunct once case 3 required ~flushing, because the "already eager"
 #  branch requires inplan - so again the catch was a broken Arrive.  Letting
 #  the eager branch take a flushing outsider is what "flushing wins over case
 #  3" actually means.
 # SUBSUMED BY THE OWNER VALVE, like the two 'subsumed' rows above.  Letting
 #  'flushing' win over case 3 drops the case-3 flush signal, and the owner's
 #  receipt valve recovers it; the run explores a few MORE states rather than
 #  fewer, so it is not vacuous.  It was recorded as a CATCH on the strength
 #  of a deadlock that the mutation itself caused by leaving a flushing
 #  outsider with no enabled disjunct (R6-22).
 ("case 3 loses priority to the flushing flag (subsumed)", "Stale.cfg", "MCStale", "BENIGN",
  [("""             \\/ /\\ ~curPlan[n].inplan                                \\* case 3""",
    """             \\/ /\\ ~flushing[n][g] /\\ ~curPlan[n].inplan            \\* case 3"""),
   ("""             \\/ /\\ flushing[n][g] /\\ curPlan[n].inplan              \\* already eager""",
    """             \\/ /\\ flushing[n][g]                                    \\* already eager""")]),
 ("a plan install clears flush (the race)", "Stale.cfg", "MCStale", "CATCH",
  [("""                             \\* a plan install NEVER clears flush: a flushed
                             \\*  generation stays eager until it triggers (see
                             \\*  RecvInvalidate).  Planned mode is what governs
                             \\*  the generations that are NOT flushed.
                             /\\ UNCHANGED flushing""",
    """                             /\\ flushing' = [flushing EXCEPT ![m.to] =
                                               [g \\in Gens |-> IF ~triggered[g] THEN FALSE
                                                                        ELSE flushing[m.to][g]]]""")]),
 ("no stale-edge forwarding", "Double.cfg", "MCDouble", "CATCH",
  [("                      \\/ (m.from \\notin KidsOf(m.to))", "")]),
 # SUBSUMED, kept as a documented negative result (ARRIVAL_PROTOCOL rule 6):
 #  the rule-10 machinery covers what invalidate-time all-generation flushing
 #  used to.  If this row ever starts CATCHING, rule 6's honesty note is stale.
 ("flush only the switch generation at invalidate (subsumed)", "Strand2.cfg", "MCStrand2", "BENIGN",
  [("""                                           IF ~triggered[g] /\\ SubtreeKnown(m.to, g) > 0
                                             THEN TRUE""",
    """                                           IF (g = watermark + 1) /\\ ~triggered[g]
                                                /\\ SubtreeKnown(m.to, g) > 0
                                             THEN TRUE""")]),
]

# QUOTA-GATED FORWARDING (BarrierArrive rules 1 and 6).  Each row removes one
#  of the gate's mechanisms; the MCGate* scenarios were each built to strand
#  without exactly one of them (the iteration record is SCALE_TEST_PLAN.md).
#  MCGatePark catches two different mechanisms through its two interleavings:
#  counts arriving before the parked install need the re-fan, counts arriving
#  after it need the stale-edge signal.
GATE = [
 ("audit: switch-time value/orphan audit removed", "GateMove.cfg", "MCGateMove", "CATCH",
  [("""                                     /\\ \\/ flushing[Owner][h]
                                        \\/ /\\ Valve
                                           /\\ OwnerRec(h)
                                           /\\ (TsTotal(h) + SubQ(k, Owner)
                                                 > expected[h])
                                        \\/ \\E s \\in Nodes \\ {Owner} :
                                             \\/ childAcc[Owner][s][h] > SubQ(k, s)
                                             \\/ /\\ childAcc[Owner][s][h] > 0
                                                /\\ s \\notin Plans[k][Owner].kids }""",
    """                                     /\\ flushing[Owner][h] }""")]),
 ("valve: receipt-time value-exceeds test removed", "GateOver.cfg", "MCGateOver", "CATCH",
  [("""OwnerDeviant(m) == /\\ m.to = Owner
                   /\\ \\/ /\\ m.from \\in KidsOf(Owner)
                         /\\ m.val > SubQ(myEpoch[Owner], m.from)
                      \\/ m.from \\notin KidsOf(Owner)""",
    """OwnerDeviant(m) == /\\ m.to = Owner
                   /\\ m.from \\notin KidsOf(Owner)""")]),
 ("valve: receipt-time non-kid test removed", "GateDemote.cfg", "MCGateDemote", "CATCH",
  [("""OwnerDeviant(m) == /\\ m.to = Owner
                   /\\ \\/ /\\ m.from \\in KidsOf(Owner)
                         /\\ m.val > SubQ(myEpoch[Owner], m.from)
                      \\/ m.from \\notin KidsOf(Owner)""",
    """OwnerDeviant(m) == /\\ m.to = Owner
                   /\\ /\\ m.from \\in KidsOf(Owner)
                      /\\ m.val > SubQ(myEpoch[Owner], m.from)""")]),
 # RULINGS.md N2 (M-04, 2026-12-25) RETIRED THREE ROWS THAT LIVED HERE.
 #  They were the R7-01 family: that the oversized exemption is a QUANTITY and
 #  not mere membership (S1), that it must hold at or below the recorded
 #  amount rather than only at equality (requirement 1), and that ignoring the
 #  amount is the R6-02 regression (requirement 2).  All three mutated
 #  'OvWithin', which no longer exists: an expected count above UINT32_MAX is
 #  now illegal, so no node can be excluded and there is no exemption to get
 #  wrong.  The scenarios they drove - Oversized, OvSteady, OvChange, and the
 #  unwired OvDec, OvDecCtl and OvSlack - are retired with them.
 #
 #  They are not replaced.  Three deadlocks came out of that mechanism and the
 #  rows were what stopped them returning; the mechanism being gone is a
 #  stronger guarantee than the rows were, and 'NoNodeExcluded' in
 #  BarrierArrive.tla is what now forbids a scenario from reintroducing it.
 ("audit: orphaned-sender branch removed", "GateDemote.cfg", "MCGateDemote", "CATCH",
  [("""                                             \\/ /\\ childAcc[Owner][s][h] > 0
                                                /\\ s \\notin Plans[k][Owner].kids }""",
    """                                             }""")]),
 ("re-fan: newplan install does not re-announce flush", "GateDemote.cfg", "MCGateDemote", "CATCH",
  [("""                                        \\cup (UNION { { [ kind |-> "flush", from |-> m.to,
                                                          to |-> c, gen |-> h ] :
                                                          c \\in Plans[m.epoch][m.to].kids } :
                                                        h \\in { x \\in Gens :
                                                                  ~triggered[x]
                                                                  /\\ flushing[m.to][x] } })
""", "")]),
 ("re-fan: parked install does not re-announce flush", "GatePark.cfg", "MCGatePark", "CATCH",
  [("""                                              \\cup
                                              (UNION { { [ kind |-> "flush", from |-> m.to,
                                                           to |-> c, gen |-> x ] :
                                                           c \\in Plans[dk][m.to].kids } :
                                                         x \\in { h \\in Gens :
                                                                   ~triggered[h]
                                                                   /\\ (flushing[m.to][h]
                                                                        \\/ SubtreeKnown(m.to, h) > 0) } })
""", "")]),
 ("stale-edge receipt sends no owner flush signal", "GatePark.cfg", "MCGatePark", "CATCH",
  [("""                      \\cup (IF (m.from \\notin KidsOf(m.to)) /\\ (m.to # Owner)
                              THEN {[ kind |-> "flush", from |-> m.to, to |-> Owner,
                                      gen |-> m.gen ]} ELSE {})
""", "")]),
 ("gate: closes on exact equality (>= becomes =)", "GateJump.cfg", "MCGateJump", "CATCH",
  [("""                /\\ \\/ /\\ sub >= SubQCur(n)                          \\* case 1: subtree done""",
    """                /\\ \\/ /\\ sub = SubQCur(n)                           \\* case 1: subtree done"""),
   ("""                   \\/ /\\ sub < SubQCur(n)""",
    """                   \\/ /\\ ~( sub = SubQCur(n) )"""),
   ("""                         /\\ sub2 >= SubQCur(m.to)""",
    """                         /\\ sub2 = SubQCur(m.to)""")]),
 # the gate itself is an OPTIMIZATION: removing it reverts to the previously
 #  verified eager design, so its removal is documented-benign.
 ("gate removed entirely (reverts to verified eager design)", "GateMove.cfg", "MCGateMove", "BENIGN",
  [("""                /\\ \\/ /\\ sub >= SubQCur(n)                          \\* case 1: subtree done""",
    """                /\\ \\/ /\\ TRUE                                       \\* eager: no gate"""),
   ("""                   \\/ /\\ sub < SubQCur(n)""",
    """                   \\/ /\\ FALSE"""),
   ("""                         /\\ sub2 >= SubQCur(m.to)""",
    """                         /\\ localTotal[m.to][m.gen] = curPlan[m.to].quota""")]),
]

ALTER = [
 ("owner counts a ts arrival WITHOUT applying its alteration", "Alter.cfg", "MCAlter", "CATCH",
  # anchored on RecvTsDirect's header: DropStale tests the same gate, at a
  #  different indentation, and must keep it - dropping a message whose gate is
  #  still shut is a different mutation with a different meaning.
  [("""    /\\ m \\in msgs /\\ m.kind = "tsdirect"
    /\\ TsGateOpen(m)
""", """    /\\ m \\in msgs /\\ m.kind = "tsdirect"
""")],
  {"TriggerCorrect", "NoEarlyTrigger", "NoOverCount"}),
 ("timestamped arrivals aggregate through the TREE (ts erased)", "Alter.cfg", "MCAlter", "CATCH",
  [("          /\\ TsGated(n, g)\n", "          /\\ FALSE\n"),
   ("       \\/ /\\ ~TsGated(n, g)\n", "       \\/ /\\ TRUE\n")]),
 ("altering node does NOT enter eager flush (stops relaying)", "Alter.cfg", "MCAlter", "CATCH",
  [("""       IN  /\\ flushing' = [flushing EXCEPT ![a.node] =
                             [g \\in Gens |-> IF g \\in aff THEN TRUE
                                                          ELSE flushing[a.node][g]]]""",
    """       IN  /\\ flushing' = flushing""")]),
 ("no reserved-arrival contract guard", "Alter.cfg", "MCAlter", "CATCH",
  [("    /\\ unissued[a.node][a.gen] > 0\n", "")],
  {"TriggerCorrect", "NoEarlyTrigger"}),
 # THE CROSS-NODE ANCESTRY HOLD.  Runs on MCHandoff, where the ancestor's node
 #  makes no arrivals of its own, so nothing local gates the generation; on
 #  MCAlter the altering node's own floor hides the hazard and this mutation
 #  is benign, which is why the scenario is part of the row and not an
 #  afterthought.
 ("owner applies an alteration before its ANCESTOR", "Handoff.cfg", "MCHandoff", "CATCH",
  [("    /\\ ((m.anc  = 0) \\/ (m.anc  \\in appliedTs))\n", "")],
  {"TriggerCorrect", "NoEarlyTrigger", "NoOverCount"}),
 # THE SAME-NODE CHAIN HOLD.  The scenario has to be MCChainSign and not
 #  MCNegative, and the battery is how we found that out: on MCNegative the
 #  chain is -1 then +1, and applying the +1 first only ever leaves 'expected'
 #  too HIGH, so the trigger waits instead of firing early and the mutation is
 #  benign.  +1 then -1 is what puts the owner BELOW the count the application
 #  asked for.
 ("owner applies an alteration before its PREDECESSOR", "ChainSign.cfg", "MCChainSign", "CATCH",
  [("    /\\ ((m.prev = 0) \\/ (m.prev \\in appliedTs))\n", "")],
  {"TriggerCorrect", "NoEarlyTrigger", "NoOverCount"}),
 # HOW LONG A RECEIVED HANDLE GATES.  advance_barrier preserves the causal
 #  timestamp, so as shipped a handle gates for ever and its recipient never
 #  returns to the tree - which is why the owner must exclude recipients from
 #  every future plan.  Narrowing the window to the generation the alteration
 #  NAMED lets the recipient back in, and MCReadmit is the scenario that says
 #  whether re-admitting it is then safe: node 3 is outside plan 1 (it
 #  contributed nothing through the tree) and taken back in plan 2.
 #
 #  Widening the window again must be caught.  NOTE the asymmetry: under the
 #  spec as written this invariant is vacuous, so what establishes SAFETY is
 #  MCReadmit running exhaustively clean with deadlock detection on - not
 #  this row.  This row establishes that the OLD behaviour was unsafe.
 # RULINGS.md P5, AND THE ROW THAT MAKES THAT PROOF A PROOF.  Round 9 found
 #  'Bypassing' - the definition carrying the floor's expiry - was referenced by
 #  nothing but MCReadmitAlter's invariant, while 'Arrive' routed on a bare
 #  'myTs[n][g] > 0' that never expires.  The invariant was therefore true by
 #  definition, the arm meant to fail failed by definition, and exhaustive
 #  checking showed the altered node never once got back into the tree.  The
 #  expiry now lives in 'TsGated', which Arrive uses, so removing it has to be
 #  visible - and this row is what says so.
 ("the arrival floor never expires, so an alteration is permanent (P5)",
  "ReadmitAlter.cfg", "MCReadmitAlter", "CATCH",
  [(r"""TsGated(m, g) == /\ myTs[m][g] # 0
                 /\ myTsGen[m] > watermark""",
    r"""TsGated(m, g) == myTs[m][g] # 0""")],
  {"ReadmittedAfterRaise"}),
 ("a received handle gates for ever (the recipient never rejoins)", "Readmit.cfg", "MCReadmit", "CATCH",
  [("HandleGateWindow(a, g) == g = a.gen", "HandleGateWindow(a, g) == g >= a.gen")],
  {"NoLingeringBypasser", "deadlock"}),
 ("received handle drops its causal timestamp on the gated generation", "Given.cfg", "MCGiven", "CATCH",
  [("ts |-> a.ts, local_ts |-> 0,", "ts |-> 0, local_ts |-> 0,")],
  {"TriggerCorrect", "NoEarlyTrigger"}),
 # THE ALTERING NODE'S FLUSH FAN IS NOT LOAD-BEARING, and the implementation
 #  relies on that: adjust_arrival's bypass branches only announce to their
 #  children while the plan still gives this node a quota, so that one
 #  alteration costs a few generations of re-learning instead of eager flush
 #  for the rest of the barrier's life.  MCAlter is the scenario that can
 #  speak to it - its altering node is a RELAY WITH A CHILD, which is the
 #  structure a lost announcement would strand.  The altering node still has
 #  'flushing' set by Alter, so it keeps reporting eagerly and the child's
 #  counts still flow up; the child never needed to be eager itself.
 #
 #  Recorded as BENIGN so that a future change which makes it fire shows up as
 #  a change in meaning.  NOTE: this mutation is VACUOUS on any scenario whose
 #  AlterOps is empty, and on one whose altering node is a leaf - check the
 #  distinct-state count moved before believing a pass.
 ("altering node never announces to its children (control)", "Alter.cfg", "MCAlter", "BENIGN",
  [("                      \\cup (UNION { FlushFan(a.node, g) : g \\in aff })\n", "")]),
 # NEGATIVE CONTROL for the prev-hold row: the same mutation, the same rule,
 #  the other sign order - and it must NOT be caught.  Recorded so that a future
 #  change which makes it fire is visible as a change in meaning.
 ("prev hold removed, negative alteration FIRST (control)", "Negative.cfg", "MCNegative", "BENIGN",
  [("    /\\ ((m.prev = 0) \\/ (m.prev \\in appliedTs))\n", "")]),
 # NEGATIVE ALTERATIONS ARE REAL WORK, not a no-op the owner may skip.  An
 #  owner that drops them never lowers 'expected', so the terminal-negative
 #  generation is owed an arrival that will never come: no invariant fires,
 #  the run simply stops, and DEADLOCK is the catch.
 ("owner ignores NEGATIVE alterations", "Negative.cfg", "MCNegative", "CATCH",
  [("""       IN  /\\ expected' = [g \\in Gens |-> IF g >= m.gen THEN expected[g] + m.delta
                                                         ELSE expected[g]]""",
    """       IN  /\\ expected' = [g \\in Gens |-> IF (g >= m.gen) /\\ (m.delta > 0)
                                           THEN expected[g] + m.delta
                                           ELSE expected[g]]""")],
  {"deadlock", "ExpectedSane"}),
]

NOTIFY = [
 ("apply a delta notification DESPITE a gap", "Notify.cfg", "MCNotify", "CATCH",
  [("           gap   == m.prev > known[m.to]", "           gap   == FALSE")]),
 ("no recovery: removed node with a live waiter does NOT re-subscribe", "Notify.cfg", "MCNotify", "CATCH",
  [('           resub == (mem0 = "NO") /\\ (w2 # {})', "           resub == FALSE")]),
 ("no version gate: stale notify may resurrect membership", "Notify.cfg", "MCNotify", "CATCH",
  [('''           mem0  == IF newv THEN (IF m.inset THEN "YES" ELSE "NO")
                            ELSE member[m.to]''',
    '''           mem0  == IF m.inset THEN "YES" ELSE "NO"''')]),
 ("no version gate on subscribe reply: stale reply may resurrect membership", "Small.cfg", "MCNotifySmall", "CATCH",
  [('''           /\\ member'    = [member    EXCEPT ![m.to] =
                              IF newv THEN "YES" ELSE member[m.to]]''',
    '''           /\\ member'    = [member    EXCEPT ![m.to] = "YES"]''')],
  {"MembershipPublished"}),
 ("shrink published to the POST-shrink set", "Notify.cfg", "MCNotify", "CATCH",
  [("inset |-> (c \\notin R), sv |-> sv2 ] : c \\in subSet }",
    "inset |-> (c \\notin R), sv |-> sv2 ] : c \\in (subSet \\ R) }")]),
 ("adds are discretionary (owner may refuse a subscribe)", "Notify.cfg", "MCNotify", "CATCH",
  [("""    /\\ LET sv2 == IF m.from \\in subSet THEN setVer ELSE setVer + 1
       IN  /\\ subSet'  = subSet \\cup {m.from}""",
    """    /\\ \\E addit \\in BOOLEAN :
       LET sv2 == IF (m.from \\in subSet) \\/ ~addit THEN setVer ELSE setVer + 1
       IN  /\\ subSet'  = IF addit THEN subSet \\cup {m.from} ELSE subSet""")]),
 ("subscribe reply carries no watermark", "Notify.cfg", "MCNotify", "CATCH",
  [('{[ kind |-> "reply", to |-> m.from, wm |-> watermark,',
    '{[ kind |-> "reply", to |-> m.from, wm |-> 0,')]),
 # anchored on the RecvReply comment: RecvNotify contains an identically-worded
 #  merge line, and an unanchored replace once silently mutated the wrong site
 ("delta reply SUBSTITUTED rather than merged", "Notify.cfg", "MCNotify", "CATCH",
  [("""\\*  is unioned in - substituting it would drop older poison
           np    == IF fresh THEN knownPois[m.to] \\cup m.pois ELSE knownPois[m.to]""",
    """\\*  is unioned in - substituting it would drop older poison
           np    == IF fresh THEN m.pois ELSE knownPois[m.to]""")]),
 # NEGATIVE CONTROL: the depart guard is an optimisation; rule 6's recovery is
 #  the correctness rule.  Runs on the SMALL scenario - a guard removal grows
 #  the state space, and MCNotify cannot finish it.
 ("may depart while holding a waiter (control)", "Small.cfg", "MCNotifySmall", "BENIGN",
  [("    /\\ waiting[n] = {}\n", "")]),
]

VALVE = [
 # T4-03 - the R3-07 owner slack valve, which is the ONLY mechanism carrying
 #  ARRIVAL_PROTOCOL rule 8.4 since the recipient-side flush was removed.  It
 #  used to live in an AUXILIARY module (BarrierArrive_Valve.tla) and now lives
 #  in BarrierArrive.tla behind the Valve constant.  It still needs its own
 #  suite, because only the two Valve = TRUE scenarios turn these reactions on.
 #  The fork existed so plan construction could stay out of the production
 #  spec's scope; merging removed the drift it caused without removing that
 #  separation, which the constant now carries.
 ("no receipt valve: a bypassed credit past the plan's slack does not flush",
  "ValveSlack.cfg", "MCValveSlack", "CATCH",
  [("                        /\\ (newTsTot + SubQ(myEpoch[Owner], Owner)\n                              > expected[m.gen])",
    "                        /\\ FALSE")]),
 # R5-05 - the fork's ONLY scenario handed no handle to anybody, so
 #  ArriveOnGivenHandle was unreachable and its missing frame variable could not
 #  bite.  MCGivenValve reaches it.  The mutation drops the handle's causal
 #  timestamp, which is what the gate is made of: without this row the scenario
 #  would prove only that the fork still parses.
 ("given handle arrives without its causal timestamp",
  "GivenValve.cfg", "MCGivenValve", "CATCH",
  [("                      ts |-> a.ts, local_ts |-> 0,",
    "                      ts |-> 0, local_ts |-> 0,")]),
 # T4-03b - the OTHER half of the same valve: the switch-time over_slack test
 #  in Trigger's deviant audit.  The receipt row above only covers the case
 #  where the bypassed arrival lands AFTER the plan installs; this one covers
 #  it running ahead of the install, when the owner has no tree state to show
 #  for the credit but the new tree still cannot reach its predicted total.
 #  Without this row the install half was in the spec and in the checked state
 #  space, but nothing showed it was load-bearing rather than subsumed by the
 #  receipt check.
 ("no install valve: a bypassed credit past the NEW plan's slack is not re-announced",
  "ValveSlack.cfg", "MCValveSlack", "CATCH",
  [("                                        \\/ /\\ Valve\n                                           /\\ OwnerRec(h)\n                                           /\\ (TsTotal(h) + SubQ(k, Owner)\n                                                 > expected[h])",
    "                                        \\/ FALSE")]),
]

SUITES = {
    "arrival": ("BarrierArrive.tla", ARRIVAL),
    "gate": ("BarrierArrive.tla", GATE),
    "alter": ("BarrierArrive.tla", ALTER),
    "notify": ("BarrierNotify.tla", NOTIFY),
    "valve": ("BarrierArrive.tla", VALVE),
}


# THE LIVENESS RUNS.  These are NOT mutation rows: nothing is edited, and the
#  claim is about the canonical spec itself.  They are here because the four
#  *Live.cfg configs existed but nothing ever ran them (R5-13), which is the
#  state in which a temporal property rots: the properties are declared, the
#  fairness conjuncts drift, and no one finds out because the safety battery
#  never evaluates either.
#
# WHY A TIMEOUT IS A FAILURE HERE, unlike everywhere else above.  Safety is
#  prefix-closed, so a truncated safety run has still established something
#  about every state it reached, and the battery records it as "bounded clean".
#  Liveness is not: <>P is only decided over a COMPLETE behaviour, and TLC
#  evaluates temporal properties against the finished state graph.  A liveness
#  run that was killed has established NOTHING, so it may not be reported as
#  anything but a failure.  Raise TLA_LIVE_TIMEOUT rather than reading a
#  timeout as a pass.
#
# NO SYMMETRY in any of these configs - symmetry reduction is unsound for
#  temporal properties.  The configs say so; this is the note for whoever adds
#  the next one.
# SCENARIOS THAT EXPECT A PARTICULAR OUTCOME ON THE UNMUTATED SPEC.
#
#  A mutation row asks "does breaking X get caught".  Some claims are not of
#  that shape: they are about what the SHIPPED spec does on a given scenario,
#  and two of them matter enough to check every run.
#
#    "clean"            the scenario must explore out with no violation
#    "<InvariantName>"  that invariant must be VIOLATED, and its counterexample
#                       is the point - it proves the interesting state is
#                       REACHED.  A safety property is satisfied just as well by
#                       a run that never gets there, which is exactly how the
#                       P5 proof came to be vacuous for a whole round: nothing
#                       in the transition relation consulted the definition the
#                       invariant was written against, so the altered node never
#                       once re-entered the tree and the property held anyway.
#
#  (name, specfile, cfg, module, expect)
SCENARIOS = [
    # Round 8's response claimed MCDip was imported and it never was; round 9
    #  found the files absent (T9-03).  It is the only scenario covering the
    #  RELAXED rule-9 guard - round 7 ruled that issue order across generations
    #  is free, so one node may lower G+1 before another raises G - and nothing
    #  in-tree exercises that.  Imported from the round-9 review artifacts.
    ("cross-generation dip: issue order across generations is free",
     "BarrierArrive.tla", "Dip.cfg", "MCDip", "clean"),
    # ... and the proof that the row above is not vacuous.  Without this, a
    #  spec that never reached the dip would pass it in silence.
    ("cross-generation dip is actually REACHED (must be violated)",
     "BarrierArrive.tla", "DipReach.cfg", "MCDip", "DipNotReached"),
    # The ILLEGAL program the relaxed guard also admits: node 2 lowers G+1 and
    #  node 1 spends its arrival without ever raising, so the generation
    #  triggers on a count of zero.  RULINGS.md N1 forbids it, and plain
    #  TriggerCountPositive must say so.
    ("a generation driven to zero by the relaxed guard (must be violated)",
     "BarrierArrive.tla", "DipNoRaise.cfg", "MCDip", "TriggerCountPositive"),
    # RULINGS.md P5's NON-VACUITY WITNESS, both sides of it.  The pair replaces
    #  a witness that was never wired, was violated for the wrong reason when
    #  it was, and was paired with a mutation that rewrote the property it was
    #  judged by - all three recorded on the invariant in MCReadmitAlter.tla.
    #  'localTotal' is the tree-counted total and no mutation of the gate can
    #  redefine it, which is what makes these two rows evidence.
    #  MCReadmitReach, not MCReadmitAlter: the must-hold arm needs an
    #  EXHAUSTIVE run, and MCReadmitAlter does not exhaust - its own unmutated
    #  control is reported as "bounded clean to depth 21 (900s)".  The smaller
    #  module cuts MaxGen from 3 to 2, which is everything the witness is about.
    ("P5: node 2 really does get back into the tree (must be violated)",
     "BarrierArrive.tla", "ReadmitReach.cfg", "MCReadmitReach",
     "Node2NeverFullTree"),
    ("P5: ... and it is the FLOOR'S EXPIRY that puts it there (must hold)",
     "BarrierArrive.tla", "ReadmitReach.cfg", "MCReadmitReach", "clean",
     [(r"""TsGated(m, g) == /\ myTs[m][g] # 0
                 /\ myTsGen[m] > watermark""",
       r"""TsGated(m, g) == myTs[m][g] # 0""")]),
]

LIVENESS = [
    ("arrival progress under alteration", "BarrierArrive.tla", "AlterLive.cfg",
     "MCAlter"),
    ("arrival progress across a gate handoff", "BarrierArrive.tla",
     "HandoffLive.cfg", "MCHandoff"),
    ("arrival progress with four plans", "BarrierArrive.tla",
     "Plan4TinyLive.cfg", "MCPlan4Tiny"),
    ("notification progress: every waiter wakes", "BarrierNotify.tla",
     "SmallLive.cfg", "MCNotifySmall"),
]


# Invariants that are NOT acceptable as a mutation catch.  Both describe the
#  SCENARIO rather than the protocol: TypeOK catches a value leaving its
#  declared range, ExpectedSane catches a mis-specified alteration set.  A
#  mutation "caught" by one of these has not demonstrated that the rule it
#  removed was protecting anything - it has demonstrated that the mutated spec
#  no longer type-checks, which is a different and much weaker claim.
#  (ExpectedSane is NOT in here: it used to be a scenario bound, but it now
#  states an equality about the owner's applied-alteration set, which is a
#  protocol property and a legitimate thing for a mutation to break.)
NOT_A_CATCH = {"TypeOK"}


# How long a single TLC run may take.  A MUTATION is expected to be caught, and
#  a catch is usually shallow, so it does not need long; a CONTROL has to
#  explore, and the canonical notification scenario is ~150M distinct states.
#  Neither is allowed to run unbounded: a battery nobody can finish is a
#  battery nobody runs.
MUT_TIMEOUT = int(os.environ.get("TLA_MUT_TIMEOUT", "1800"))
CTRL_TIMEOUT = int(os.environ.get("TLA_CTRL_TIMEOUT", "900"))
# Liveness costs more than safety on the same scenario: TLC builds the whole
#  state graph and then checks the temporal properties over it.  And it cannot
#  be cut short (see LIVENESS), so the budget is the real one.
LIVE_TIMEOUT = int(os.environ.get("TLA_LIVE_TIMEOUT", "3600"))


def states_of(out):
    """The distinct-state count TLC reports, or 0 if it did not report one.

    Worth printing beside a verdict: it is the one number that distinguishes an
    EXHAUSTIVE run from a bounded one at a glance, and this battery spent a
    round reporting a must-hold row that had only ever reached "no violation
    found in 900 seconds" - which run_scenario refused, correctly, but which
    nothing in the output made visible until it did.
    """
    # THE TOKEN BEFORE THE WORD 'distinct', not the first number on the line.
    #  TLC prints "N states generated, M distinct states found, K states left on
    #  queue", so taking the first digit token returned the GENERATED count -
    #  several times larger than the distinct count on every run, and every
    #  "clean over N states" figure this battery has printed was that number
    #  (round 11).  The two answer different questions: 'generated' counts
    #  transitions explored, 'distinct' counts the state space covered, and only
    #  the second says how much of the model was actually checked.
    # AND THE LAST SUCH LINE, not the first: TLC's Progress lines carry the same
    #  words, with the count so far (round 12).
    n = 0
    for line in out.splitlines():
        if "distinct states found" in line:
            toks = line.replace(",", "").split()
            for i, tok in enumerate(toks):
                if tok == "distinct" and i > 0 and toks[i - 1].isdigit():
                    n = int(toks[i - 1])
    return n


def depth_of(out):
    d = 0
    for line in out.splitlines():
        if line.startswith("Progress("):
            try:
                d = max(d, int(line.split("(", 1)[1].split(")", 1)[0]))
            except ValueError:
                pass
    return d


# A run that did not finish.  It is NOT a catcher - nothing was found - but it
#  is also NOT clean, and conflating it with clean is what let an ERRORed
#  control pass the gate below and report as OK (R5-13).
ERRORED = "ERROR"


def classify(out, rc, err):
    """Return (verdict, catcher).  'catcher' is the invariant name, "deadlock",
    ERRORED for a run that did not finish, or None for a clean run."""
    # NOTE the 'Error:' prefix: grepping for the bare 'Invariant ... is
    #  violated' misses it, which once degraded every verdict to a fallback.
    if "Error: Invariant" in out:
        inv = out.split("Error: Invariant")[1].split("is violated")[0].strip()
        return ("caught: " + inv, inv)
    if "Error: Temporal properties were violated" in out:
        return ("caught: temporal", "temporal")
    if "Deadlock reached" in out:
        return ("caught: deadlock", "deadlock")
    # A clean verdict needs a clean EXIT.  A run that printed the line and then
    #  died did not establish anything (round 11, G11-09).
    if ("No error has been found" in out) and (rc == 0):
        return ("not caught", None)
    # NEITHER verdict line appeared.  That is a run that did not finish - a
    #  parse error, an out-of-memory, a timeout, a java that would not start -
    #  and it used to fall through to a bare string that a startswith("caught")
    #  test read as a pass.  The exit status and stderr say which.
    # R6-26: SAY WHICH ERROR.  TLC reports a parse error, a semantic error and
    #  most of its other failures on STDOUT; reporting only the stderr tail
    #  printed "no stderr" and discarded the one line that explains the run.
    #  Prefer a line that looks like TLC's own diagnosis, from either stream.
    def _diagnosis(text):
        best = None
        for line in (text or "").splitlines():
            line = line.strip()
            if not line:
                continue
            # R10-04 (T10-04): 'StackOverflowError' and the other
            #  java.lang.Error subclasses are not Exceptions and do not start
            #  with 'Error:', so neither this nor the 'broken' test below saw
            #  them - a deep-recursion failure reported the stderr tail, and a
            #  killed run that had also blown the stack was reported as
            #  'bounded clean'.  An Error is not a bound.
            if line.startswith("Error:") or line.startswith("***") or (
                    "Exception" in line) or ("OutOfMemory" in line) or (
                    "StackOverflowError" in line) or line.startswith("java.lang.") or (
                    ("java.lang." in line) and ("Error" in line)):
                best = line
        return best

    hint = _diagnosis(out) or _diagnosis(err)
    if hint is None:
        tail = (err or "").strip().splitlines()
        hint = tail[-1] if tail else "no diagnosis on either stream"
    return ("ERROR rc=%s %s" % (rc, hint[:100]), ERRORED)


# ANY java.lang.* Error, NOT A LIST OF THE ONES WE HAVE SEEN (round 11, G11-09).
#  The timeout scan used to look for the literal substring 'java.lang.Error',
#  which NEVER APPEARS: Java prints the subclass name, so NoClassDefFoundError,
#  InternalError and AssertionError all went unmatched and a run that died of
#  one was reported as 'bounded clean to depth N'.  Matching the package prefix
#  catches the whole family including the ones nobody has hit yet, which is the
#  point - an enumerated list of failure modes is a list of the failures that
#  have already cost a round.
#
#  'Exception' stays as a bare substring because TLC prints its own
#  'Exception in thread ...' banner and some messages name an exception without
#  a package.  'OutOfMemory' likewise appears as 'java.lang.OutOfMemoryError'
#  and also inside TLC's own advice text.
def jvm_broke(text):
    t = text or ""
    if ("OutOfMemory" in t) or ("Exception" in t):
        return True
    for line in t.splitlines():
        line = line.strip()
        # 'java.lang.<Something>Error', anywhere on the line: a stack trace
        #  indents the frames but names the class at the head of the block, and
        #  TLC sometimes prefixes it.
        if ("java.lang." in line) and ("Error" in line):
            return True
    return False


def run_tlc(specfile, spec, cfg, module, timeout, stats=None):
    with tempfile.TemporaryDirectory(prefix="battery_") as d:
        os.makedirs(os.path.join(d, "jtmp"))
        shutil.copy(os.path.join(HERE, cfg), d)
        shutil.copy(os.path.join(HERE, module + ".tla"), d)
        open(os.path.join(d, specfile), "w").write(spec)
        try:
            r = subprocess.run(
                [JAVA, "-Xmx8g", "-XX:+UseParallelGC",
                 "-Djava.io.tmpdir=" + os.path.join(d, "jtmp"),
                 "-cp", JAR, "tlc2.TLC", "-workers", "8", "-config", cfg,
                 module + ".tla"],
                capture_output=True, text=True, cwd=d, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            # A killed run is BOUNDED-CLEAN to the depth it reached, and never
            #  a pass.  Say which, and say to what depth, so a timeout is not
            #  quietly read as either verdict.
            out = e.stdout or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            errtxt = e.stderr or ""
            if isinstance(errtxt, bytes):
                errtxt = errtxt.decode("utf-8", "replace")
            v, catcher = classify(out, "timeout", errtxt)
            if (catcher is not None) and (catcher != ERRORED):
                return (v, catcher)   # it found something before it ran out
            # R6-26: A KILLED RUN THAT WAS ALSO BROKEN IS NOT 'BOUNDED CLEAN'.
            #  An out-of-memory or an exception reached the timeout without
            #  exploring anything trustworthy, and 'bounded clean' is accepted
            #  as a healthy control - so an OOM control passed the gate and
            #  every mutation measured against it meant nothing.
            d = depth_of(out)
            both = out + errtxt
            broken = jvm_broke(both)
            if broken or (d == 0):
                return ("ERROR killed at depth %d after %ds%s"
                        % (d, timeout, " (out of memory / exception)" if broken else
                           " having explored nothing"), ERRORED)
            return ("bounded clean to depth %d (%ds)" % (d, timeout), None)
        if stats is not None:
            stats["states"] = states_of(r.stdout)
            stats["depth"] = depth_of(r.stdout)
        return classify(r.stdout, r.returncode, r.stderr)


_control_cache = {}


def control(specfile, cfg, module):
    """THE HEALTHY CONTROL.  Check the UNMUTATED spec against this scenario
    before believing anything a mutation of it reports.  Without this an
    already-broken canonical scenario makes every mutation of it 'caught', and
    the battery reports a clean sweep while checking nothing at all.

    Bounded on purpose.  The canonical notification scenario is 242,950,786
    distinct states (1,858,224,240 generated, depth 42 - measured, where this
    used to carry a guess of ~150M), and exhausting it at the 8 workers below
    costs more than the whole rest of the battery; what this has to rule out
    is a canonical scenario that is ALREADY FAILING, and that shows up early.
    A bounded control is recorded as bounded, never as a pass.

    The bound is a property of TLC's throughput, not of the scenario.  TLC
    exhausts this config in 825 s given 224 workers, and not at all in 900 s
    given the 8 below; an explicit-state checker that compiles the spec
    (warpspec) does it in 125 s on the same node.  So this control CAN be
    made exhaustive - it needs either more workers and a longer
    CTRL_TIMEOUT, or a faster checker - and the reason it is not is cost,
    not impossibility."""
    key = (specfile, cfg, module)
    if key not in _control_cache:
        spec = open(os.path.join(HERE, specfile)).read()
        _control_cache[key] = run_tlc(specfile, spec, cfg, module, CTRL_TIMEOUT)
    return _control_cache[key]


def run_row(specfile, name, cfg, module, expect, edits, allowed=None):
    # R6-26: a typo in 'expect' used to fall through to the BENIGN arm, so
    #  "CATCHE" reported OK on a mutation nothing caught.  There are two
    #  values; anything else is a broken row, not a benign one.
    if expect not in ("CATCH", "BENIGN"):
        return ("ROW-FAIL", "expect=%r is neither CATCH nor BENIGN" % (expect,))
    cv, ccatch = control(specfile, cfg, module)
    if ccatch is not None:
        # includes ERRORED: a control that did not finish has not shown the
        #  scenario healthy, so nothing a mutation of it reports means anything
        return ("CTRL", "control run is not clean: " + cv)
    spec = open(os.path.join(HERE, specfile)).read()
    for old, new in edits:
        n = spec.count(old)
        if n != 1:
            return ("EDIT-FAIL", "pattern matches %d sites (need exactly 1)" % n)
        spec = spec.replace(old, new, 1)
    v, catcher = run_tlc(specfile, spec, cfg, module, MUT_TIMEOUT)
    if expect == "CATCH":
        if not v.startswith("caught"):
            return ("XX", v)
        if catcher in NOT_A_CATCH:
            return ("XX", v + " (scenario/type check, not a protocol property)")
        if allowed and catcher not in allowed:
            return ("XX", v + " (expected one of %s)" % "/".join(sorted(allowed)))
        return ("OK", v)
    # a BENIGN row has to be EXHAUSTED to mean anything: "nothing found so far"
    #  is not "nothing to find".
    return ("OK" if v == "not caught" else "XX", v + " (expected benign)")


def run_liveness(name, specfile, cfg, module):
    """Run the UNMUTATED spec against a liveness config.  The only acceptable
    result is an exhausted run with no violation; see LIVENESS for why a
    truncated one is a failure and not a 'bounded clean'."""
    spec = open(os.path.join(HERE, specfile)).read()
    v, catcher = run_tlc(specfile, spec, cfg, module, LIVE_TIMEOUT)
    if v == "not caught":
        return ("OK", "properties hold")
    if catcher == ERRORED:
        return ("XX", v)
    if v.startswith("bounded"):
        return ("XX", v + " - liveness needs a COMPLETE run; raise "
                          "TLA_LIVE_TIMEOUT")
    return ("XX", v)


def run_scenario(name, specfile, cfg, module, expect, edits=None):
    """Run the spec and check it gives the stated outcome.  'clean' means no
    violation; anything else names an invariant that MUST be violated, whose
    counterexample is the proof the scenario reaches what it claims.

    'edits' is normally None - these rows exist to say what the SHIPPED spec
    does.  A row may carry edits when the claim is about what a mutation makes
    a witness do rather than about what it makes a property catch: a witness
    that must be VIOLATED on the shipped spec and must HOLD once a rule is
    deleted is a two-sided proof that the rule is load-bearing, and unlike a
    CATCH row it cannot be satisfied by a mutation that merely rewrites the
    property it is checked against (see MCReadmitAlter.tla, note (c))."""
    spec = open(os.path.join(HERE, specfile)).read()
    for old, new in (edits or []):
        n = spec.count(old)
        if n != 1:
            return ("EDIT-FAIL", "pattern matches %d sites (need exactly 1)" % n)
        spec = spec.replace(old, new, 1)
    stats = {}
    v, catcher = run_tlc(specfile, spec, cfg, module, CTRL_TIMEOUT, stats)
    size = (" (%s distinct states)" % format(stats.get("states", 0), ",")
            if stats.get("states") else "")
    if catcher == ERRORED:
        return ("XX", v)
    if expect == "clean":
        if v == "not caught":
            return ("OK", "clean" + size)
        return ("XX", v + " - expected a clean run")
    # a REQUIRED violation, by the named invariant and no other
    if catcher == expect:
        return ("OK", ("violated %s, as it must" % expect) + size)
    if v == "not caught":
        return ("XX", "NOT violated - %s held, so the scenario never reached "
                      "what it claims to reach and anything checked on it is "
                      "vacuous" % expect)
    if v.startswith("bounded"):
        return ("XX", v + " - a required violation needs a COMPLETE run")
    return ("XX", "violated the WRONG property (%s, wanted %s)" % (catcher, expect))


def check_patterns_match():
    """FAIL FAST on a mutation pattern that no longer matches its spec.  Every
    row is already checked when it runs, but a row late in the battery reports
    its EDIT-FAIL half an hour in, and the usual cause is an edit to the spec
    that moved text out from under several patterns at once (the UNION
    parenthesization did exactly that to two of them).  This needs no TLC, so
    there is no reason to learn it the slow way."""
    bad = 0
    for suite, (specfile, rows) in SUITES.items():
        spec = open(os.path.join(HERE, specfile)).read()
        for row in rows:
            cur = spec
            for old, new in row[4]:
                n = cur.count(old)
                if n != 1:
                    print("  EDIT-FAIL [%s] %s - pattern matches %d sites"
                          % (suite, row[0], n))
                    bad += 1
                    break
                cur = cur.replace(old, new, 1)
    return bad


def check_no_duplicate_rows():
    """R5-13: two rows applying the SAME edit to the same scenario cannot be
    testing two different guards, however they are named - they just make the
    battery look like it checks more than it does.  Refuse to run instead.

    R6-24: KEY ON THE MUTATED SPEC, NOT ON THE EDIT TEXT.  repr(edits)
    compares how an edit is WRITTEN, so two rows reaching the same spec by
    different spellings slipped past.  Hashing the result catches those.

    WHAT THIS STILL CANNOT SEE is TLA+ semantic equivalence.  Replacing a
    guard with FALSE and deleting the arm that carries it produce DIFFERENT
    text that means the same thing, and the pair removed this round (both
    for R2-09 on MCPlan4Tiny) was exactly that - found by noticing the two
    rows hit the same invariant at identical state counts, not by any check
    here.  A row that merely rephrases another will still get through."""
    seen = {}
    bad = 0
    for suite, (specfile, rows) in SUITES.items():
        base = open(os.path.join(HERE, specfile)).read()
        for row in rows:
            mutated = base
            ok = True
            for old, new in row[4]:
                if mutated.count(old) != 1:
                    ok = False   # check_patterns_match reports this one
                    break
                mutated = mutated.replace(old, new, 1)
            fingerprint = (hashlib.sha256(mutated.encode("utf-8")).hexdigest()
                           if ok else repr(row[4]))
            key = (specfile, row[1], row[2], fingerprint)
            if key in seen:
                print("  DUPLICATE MUTATION on %s / %s:" % (row[2], row[1]))
                print("      %s" % seen[key])
                print("      %s" % row[0])
                bad += 1
            else:
                seen[key] = row[0]
    return bad


# A NEGATIVE SELF-TEST FOR THE TWO READERS THAT DECIDE VERDICTS (round 11,
#  G11-09).  Both had silently stopped reading what they claim to read -
#  states_of() returned the GENERATED count rather than the distinct one, and
#  the timeout scan looked for a literal 'java.lang.Error' that Java never
#  prints - and in both cases the battery went on reporting clean sweeps.  A
#  reader of TLC's output is a parser, and a parser with no negative test is a
#  parser that will one day accept anything.  Runs in milliseconds with no Java.
def selftest():
    bad = 0

    def check(what, got, want):
        nonlocal bad
        ok = (got == want)
        bad += (0 if ok else 1)
        print("  %-5s %-46s got %r, want %r" % ("ok" if ok else "FAIL", what,
                                                got, want))

    # states_of: the DISTINCT count, which is the token before the word
    #  'distinct' and not the first number on the line
    check("states_of: distinct, not generated",
          states_of("Model checking completed.  No error has been found.\n"
                    "827102 states generated, 106935 distinct states found, "
                    "0 states left on queue.\n"),
          106935)
    check("states_of: commas stripped",
          states_of("1,000 states generated, 250 distinct states found.\n"), 250)
    check("states_of: the summary, not a Progress line",
          states_of("Progress(12) at 2026-12-27 17:20:01: 60,113 states generated"
                    " (60,113 s/min), 19,874 distinct states found (19,874 ds/min),"
                    " 11,002 states left on queue.\n"
                    "98192 states generated, 27864 distinct states found, 12227"
                    " states left on queue.\n"),
          27864)
    clean = "Model checking completed. No error has been found.\n"
    check("classify: a clean run", classify(clean, 0, "")[0], "not caught")
    check("classify: said it was clean, then died",
          classify(clean, 137, "java.lang.OutOfMemoryError")[1], ERRORED)
    check("states_of: no such line", states_of("Progress(3) at ...\n"), 0)

    # jvm_broke: every java.lang.*Error, not an enumerated list of the ones
    #  that have already cost a round
    for name in ("NoClassDefFoundError", "InternalError", "AssertionError",
                 "OutOfMemoryError", "StackOverflowError"):
        check("jvm_broke: java.lang.%s" % name,
              jvm_broke("java.lang.%s: something\n" % name), True)
    check("jvm_broke: nested in a stack trace",
          jvm_broke("\tat tlc2.TLC.main(TLC.java:1)\njava.lang.AssertionError\n"),
          True)
    check("jvm_broke: a healthy progress line",
          jvm_broke("Progress(21) at 2026-12-29: 827102 states generated\n"), False)
    check("jvm_broke: a healthy completion",
          jvm_broke("Model checking completed. No error has been found.\n"), False)

    # depth_of, since the timeout path treats depth 0 as 'explored nothing'
    check("depth_of: reads the last Progress line",
          depth_of("Progress(3) at x: 1 states\nProgress(21) at y: 2 states\n"), 21)
    check("depth_of: none", depth_of("nothing here\n"), 0)

    print("battery selftest:", "PASS" if bad == 0 else "%d FAILURE(S)" % bad)
    return 0 if bad == 0 else 1


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "selftest":
        return selftest()
    names = list(SUITES) if which == "all" else [which]
    # 'liveness' is not a mutation suite, so it is not in SUITES; 'all' still
    #  has to run it, or 'all' does not mean all.
    do_live = which in ("all", "liveness")
    # A MISTYPED SUITE NAME MUST NOT LOOK LIKE A CLEAN RUN.  Filtering the
    #  name away silently left an empty battery reporting PASS, which is the
    #  worst possible answer to "did the battery pass".
    if (which != "all") and (which not in SUITES) and not do_live:
        print("battery: unknown suite %r - choose from %s, liveness, selftest,"
              " all" % (which, ", ".join(sorted(SUITES))))
        return 2
    names = [n for n in names if n in SUITES]
    # patterns first: the duplicate check below mutates the spec to fingerprint
    #  each row, which only means anything for edits that still apply
    broken = check_patterns_match()
    if broken:
        print("battery: %d PATTERN(S) NO LONGER MATCH - refusing to run"
              % broken)
        return 1
    dups = check_no_duplicate_rows()
    if dups:
        print("battery: %d DUPLICATE ROW(S) - refusing to run" % dups)
        return 1
    failures = 0
    for suite in names:
        specfile, rows = SUITES[suite]
        print("== %s (%s) ==" % (suite, specfile))
        for row in rows:
            name, cfg, module, expect, edits = row[:5]
            allowed = row[5] if len(row) > 5 else None
            tag, verdict = run_row(specfile, name, cfg, module, expect, edits,
                                   allowed)
            if tag != "OK":
                failures += 1
            print("  %-8s %-13s %-40s %s" % (tag, module, verdict, name),
                  flush=True)
    if do_live:
        # Run BEFORE liveness, because a scenario that does not reach what it
        #  claims makes everything checked on it vacuous, and that is the more
        #  useful thing to learn first.
        print("== scenarios (no mutation: what the shipped spec does) ==")
        for row in SCENARIOS:
            name, specfile, cfg, module, expect = row[:5]
            edits = row[5] if len(row) > 5 else None
            tag, verdict = run_scenario(name, specfile, cfg, module, expect,
                                        edits)
            if tag != "OK":
                failures += 1
            print("  %-8s %-13s %-40s %s" % (tag, module, verdict, name),
                  flush=True)
        print("== liveness (no mutation: the canonical specs) ==")
        for name, specfile, cfg, module in LIVENESS:
            tag, verdict = run_liveness(name, specfile, cfg, module)
            if tag != "OK":
                failures += 1
            print("  %-8s %-13s %-40s %s" % (tag, module, verdict, name),
                  flush=True)
    # the controls are results too: print them so a clean sweep can be seen to
    #  have been measured against something
    print("-- controls --")
    for (sf, cfg, mod), (v, c) in sorted(_control_cache.items()):
        print("  %-8s %-13s %s" % ("OK" if c is None else "XX", mod, v))
    print("battery:", "PASS" if failures == 0 else "%d FAILURES" % failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
