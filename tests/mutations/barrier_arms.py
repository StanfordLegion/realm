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

"""THE SECOND ARM.  One catalogue of source mutations, each paired with the
probe it must break.

WHY THIS EXISTS.  "The test suite passes" says nothing about whether any test
would NOTICE the guard being removed, and on this barrier it repeatedly did
not: a probe measured a rate that recovered for a different reason, an
invariant was true by definition, an oracle compared two zeroes.  Every claim
of the form "X guards Y" in this branch's history was made by building the arm
below, running the probe against it, and reporting both numbers.  This file is
that list, so the claims can be re-checked rather than believed.

It is a CATALOGUE, not a runner: applying an arm needs a build, and a build of
Realm needs a machine.  `--check` is the part that runs anywhere, and it is the
part that rots - an edit that moves code out from under an anchor silently
turns an arm into one that cannot be applied, and an arm that cannot be applied
is a guard with no second arm again.  Run `--check` in the same breath as
clang-format.

  python3 tests/mutations/barrier_arms.py --check [--src DIR]
      every anchor must match its file exactly once.  Exit 1 if not.
  python3 tests/mutations/barrier_arms.py --list
      the arms, their probes and the expected verdicts.
  python3 tests/mutations/barrier_arms.py --apply ARM --src DIR
      apply one arm to a COPY of the tree (never the working tree you build
      from by habit - these are deliberate defects).

ARMS ARE DELIBERATE DEFECTS.  Several of them hang rather than fail, which is
the point: a stranding is the failure mode the aggregation tree's guards exist
to prevent, and a hang is what it looks like from outside.  Run them under a
timeout.
"""

import argparse
import os
import sys

BARRIER_CC = "src/realm/barrier_impl.cc"
EVENT_CC = "src/realm/event_impl.cc"

# name -> dict(file, edits=[(old, new)], probe, expect, why)
#
#   'probe'  - the in-tree mode(s) that must notice.  A probe that PASSES on an
#              arm has not demonstrated anything about that guard.
#   'expect' - what the probe does on the arm.  "FAIL" is an oracle firing;
#              "HANG" is the generation never triggering, which `watch` reports
#              as a stall (exit 3) or the job's timeout kills (124).
ARMS = {
    "nodepguard": {
        "file": BARRIER_CC,
        "edits": [(
            """    const gen_t active_wm =
        (last_arrive_gen > last_consult_wm) ? last_arrive_gen : last_consult_wm;""",
            """    const gen_t active_wm = last_consult_wm;""",
        )],
        "probe": "pullstag",
        "expect": "FAIL (about G/64 pulls and G/64 departure requests per rank)",
        "why": "RULINGS.md P1/M-27.  The departure hysteresis measures idleness"
               " as 'how long since the APPLICATION asked this barrier"
               " anything', which for a rank that only ever arrives reads 'for"
               " ever'.  Without an arrival counting as activity, B01's"
               " bookkeeping pull makes such a rank a member and the hysteresis"
               " throws the membership away in the same critical section,"
               " for the life of the barrier.",
    },
    "eagerretire": {
        "file": BARRIER_CC,
        "edits": [(
            """      if(apply_gen <= (watermark + 1)) {
        retire_plan_locked(sends);
      }""",
            """      retire_plan_locked(sends);""",
        )],
        "probe": "farfut",
        "expect": "FAIL (one flush episode and one plan rebuild inside the"
                  " warm window after the far-future raise)",
        "why": "RULINGS.md M-30.  expected() is unchanged below the generation"
               " an alteration names, so the live plan still describes the"
               " generations in between and they are owed the fast path."
               "  Retiring at the call charges them a rebuild for nothing.",
    },
    "noovpred": {
        "file": BARRIER_CC,
        # ANCHORED ON THE TEST AND ITS RETURN, not on the whole block.  The
        #  block now carries a one-shot warning (round 11), and anchoring on its
        #  full text made this arm un-appliable the moment that landed - which
        #  --check caught, which is what --check is for.  Disabling the test is
        #  enough to disable the guard; the body then cannot run.
        "edits": [(
            """    if(total > expected) {""",
            """    if(false && (total > expected)) {""",
        )],
        "probe": "overpred",
        "expect": "UNKNOWN as of round 11 - probably UNCAUGHT.  See 'why'",
        "why": "R2-04.  A plan gathered before a decrement takes effect"
               " predicts the pre-alteration total; installing it leaves a"
               " relay below a subtree quota no arrival can reach, and a relay"
               " below quota goes silent.  Round 10 deleted this and EVERY"
               " in-tree test still passed, which is why 'overpred' exists."
               "\n\n"
               "ROUND 11 MOVED THE GUARD THAT ACTUALLY FIRES.  The G11-01"
               " discard throws the pre-step evidence away at the trigger"
               " BEFORE build_new_plan_locked computes a plan to decline, so"
               " 'overpred' now reports over_predict_declines=0 on a correct"
               " build and this arm is probably not caught by it any more."
               " Every way the gathered evidence can over-predict the"
               " generation the plan would govern needs the count to drop"
               " between the gathered generation and that one, which is a step"
               " at 'watermark + 1' or a step absorbed above the gathered"
               " generation in the same drain - and the discard covers both."
               " The decline is kept as defence in depth, and this arm is kept"
               " so the claim can be re-checked rather than believed.  Do not"
               " delete either on the strength of this note alone."
               "\n\n"
               "AND IT NOW SAYS WHEN IT FIRES.  The decline warns once per"
               " process at DEFAULT log level, because a guard nothing can reach"
               " is a guard nothing is testing: if that warning is ever seen,"
               " the UNKNOWN above resolves to REACHABLE, this arm gets a probe"
               " that drives the case, and only then is the question of"
               " removing the decline worth asking.",
    },
    "noforget": {
        "file": BARRIER_CC,
        "edits": [(
            """        } else if(++conforming_run >= GATHER_BACKOFF_FORGET) {""",
            """        } else if(++conforming_run >= (GATHER_BACKOFF_FORGET * 1000000u)) {""",
        )],
        "probe": "hist",
        "expect": "FAIL (the with-history run takes materially longer to"
                  " settle, and 'forgotten' stays 0)",
        "why": "RULINGS.md P5's closing sentence.  The gathering backoff"
               " doubles on a gathering that reproduces a known plan and is"
               " cleared only by one that finds a new plan - which, after a"
               " permanent change, is exactly the gathering it delays.",
    },
    "nohashclear": {
        "file": BARRIER_CC,
        "edits": [
            ("""            repeat_plan_hash = 0;
            counters.identical_plans_skipped++;""",
             """            counters.identical_plans_skipped++;"""),
            ("""          prev_plan_hash = 0;
          repeat_plan_hash = 0;""",
             """          (void)0;"""),
        ],
        "probe": "planreturn -variant 1",
        "expect": "FAIL (a RETURN to an earlier pattern settles more slowly"
                  " than a move to a brand-new one)",
        "why": "RULINGS.md P5 / R10-04.  Forgetting the backoff while keeping"
               " the hash slots that armed it leaves the state"
               " self-contradictory: the second slot still describes an"
               " oscillation that has not happened for a hundred generations.",
    },
    "noabsorb": {
        "file": BARRIER_CC,
        "edits": [(
            """    const gen_t stepped_at =
        step_opens_next ? next_gen : absorbed_step_gen; // next_gen > absorbed""",
            """    const gen_t stepped_at = step_opens_next ? next_gen : 0;""",
        )],
        "probe": "farfut -variant 1",
        "expect": "FAIL (step_retirements stays 0 across the coalescing drain)",
        "why": "RULINGS.md M-30, and the hole a hostile read of the M-30 change"
               " found.  The drain advances the watermark as far as the"
               " completed generations reach, in one critical section; if it"
               " steps over the generation an alteration names, the prune folds"
               " the step away and the look-ahead test finds nothing.  A"
               " POSITIVE alteration has no other backstop, because the quota"
               " comparison beside it only trips on a plan that OVER-predicts.",
    },
    "noslackreopen": {
        "file": BARRIER_CC,
        "edits": [(
            """        check_bypass_slack_locked(it->first, g, sends);""",
            """        (void)sends;""",
        )],
        "probe": "realm_unit_tests --gtest_filter=*OpeningAGateReweighsTheBypassSlack*",
        "expect": "FAIL (the generation does not go eager when the gate opens)",
        "why": "R11-01.  A bypassed arrival is weighed against the plan's slack"
               " when it is RECEIVED; one whose gate is still shut has not been"
               " counted yet, so that check passes on it, and the line this arm"
               " removes is the one that counts it.  Before M-30 every"
               " alteration retired the plan and covered this by accident; M-30"
               " retires only at the alteration's own generation, and not at all"
               " when the step nets to zero - so with a net-zero step nothing"
               " looks and the relay waiting on the bypassing node's share waits"
               " for ever.  The only arm here whose probe is a unit test, because"
               " reaching it in a running program takes a race.",
    },
    "nobypassdiscard": {
        "file": BARRIER_CC,
        "edits": [(
            """    const gen_t invalidated_at = (stepped_at > bypassed_at) ? stepped_at : bypassed_at;""",
            """    const gen_t invalidated_at = stepped_at;""",
        )],
        "probe": "stepreact -variant 2",
        "expect": "FAIL (plan_reactivations rises inside the trigger that retired"
                  " the plan for a bypassing node)",
        "why": "The DUAL of G11-01, found by a hostile read of the G11-01 fix"
               " itself.  The discard weighs the gathered evidence against the"
               " generation at which the critical section learned the arrival"
               " pattern changes, and there are TWO sources of that: a count"
               " step and a deferred bypass retirement (R11-05).  Weighing only"
               " the step left the bypass path with the whole defect intact: a"
               " trigger that retires the plan for a bypassing node then hands"
               " the pre-bypass evidence - gathered where that node still"
               " arrived THROUGH THE TREE - to build_new_plan_locked, whose hash"
               " matches last_plan_hash, whose identical-plan skip is bypassed"
               " because the retirement has just made plan_retired_locked()"
               " true, and whose reactivation arm puts the stale plan back out.",
    },
    "stalerebuild": {
        "file": BARRIER_CC,
        "edits": [(
            """      have_agg = false;
      counters.stale_evidence_discarded++;""",
            """      counters.stale_evidence_discarded++;""",
        )],
        "probe": "stepreact, and stepreact -variant 1",
        "expect": "FAIL (plan_reactivations rises inside the trigger that"
                  " retired the plan, and the reinstated plan under-predicts)",
        "why": "G11-01.  The retirement M-30 performs on the trigger path is"
               " undone two statements later: the plan built from evidence"
               " gathered BELOW the step reproduces the pre-step plan, its hash"
               " matches 'last_plan_hash', and because the retirement has just"
               " made plan_retired_locked() true the identical-plan skip is"
               " bypassed and the REACTIVATION arm runs instead.  The arm leaves"
               " the counter in place on purpose, so a probe that judged on the"
               " counter rather than on the symptom would pass against it - that"
               " is what the arm is for.",
    },
    "noarrivereturn": {
        "file": BARRIER_CC,
        "edits": [(
            """    if(last_depart_wm != 0) {
      depart_was_bookkeeping = false; // taking part counts either way
      note_rejoin_locked();
    }""",
            """        (void)0;""",
        )],
        "probe": "arrdepart",
        "expect": "FAIL (leave_rejoin=0 and depart_K stays 8; measured at 8"
                  " ranks: clean 1/1/1/16 against 1/0/0/8 for"
                  " departs/rejoins/backoffs/K)",
        "why": "RULINGS.md M-32, round 11 G11-08.  An arrival issued after a"
               " departure request is proof the node is still participating, so"
               " the departure was premature.  Without this the only thing that"
               " counted as a return was re-entering the notification set, which"
               " an arrival-only rank never does - so depart_K stayed at 8, the"
               " next gap asked to leave after the same 8 generations, and"
               " 'producers that take turns' leave and rejoin for the life of"
               " the barrier.  Same circular shape as the churn window: the"
               " backoff could only grow if the detector fired, and the detector"
               " could only fire if the node came back.",
    },
    "turnsfree": {
        "file": BARRIER_CC,
        "edits": [(
            """      depart_was_bookkeeping = false; // taking part counts either way
""",
            "",
        )],
        "probe": "taketurns",
        "expect": "FAIL (the same number of departures at every turn, for ever)",
        "why": "RULINGS.md M-27/M-32, round 12.  A rank that has never waited in its"
               " current membership left it for bookkeeping, so its next WAIT is not"
               " a return.  Its next ARRIVAL is.  Exempting both let producers that"
               " take turns leave and rejoin for the life of the barrier, and"
               " 'arrdepart' cannot see it because its rank waits once.",
    },
    "altreturn": {
        "file": BARRIER_CC,
        "edits": [(
            """      //  generation, which no longer looks new.
      note_participation_locked(barrier_gen);""",
            """      //  generation, which no longer looks new.
      if(barrier_gen > last_arrive_gen) {
        last_arrive_gen = barrier_gen;
      }""",
        )],
        "probe": "taketurns -variant 1",
        "expect": "FAIL (it leaves at every other round, for ever)",
        "why": "RULINGS.md M-32, round 12.  An alteration is participation, so it moves"
               " 'last_arrive_gen'.  Doing that without asking whether the node had left"
               " hides the return, and the arrival that follows at the same generation"
               " is not judged either.",
    },
    "nostrandpull": {
        "file": BARRIER_CC,
        "edits": [(
            """        //  minted, and a node that has gone quiet mints none.
        maybe_reclaim_pull_locked(sends);""",
            """        //  minted, and a node that has gone quiet mints none.""",
        )],
        "probe": "stranded",
        "expect": "FAIL (300 records are left)",
        "why": "R11-11.  A node removed while it holds a backlog has nothing left that"
               " would make it ask for the watermark.  The same test in the reply handler"
               " covers a removal that overtakes the reply; no in-tree probe reaches"
               " that one, because it needs two messages to change places.",
    },
    "eagerbypass": {
        "file": BARRIER_CC,
        "edits": [(
            """          const gen_t wm = generation.load();
          if(arrival_gen <= (wm + 1)) {""",
            """          const gen_t wm = generation.load();
          if(true || (arrival_gen <= (wm + 1))) {""",
        )],
        "probe": "farfut -variant 2",
        "expect": "FAIL (a plan rebuild and a bypass retirement inside the"
                  " window whose arrival pattern never changed)",
        "why": "R11-05, and M-30 for the other half of the same call.  The raise"
               " obliges k+1 arrivals at the generation it NAMES, and a client"
               " may make them straight away; they carry the handle's timestamp,"
               " so they bypass the tree.  Retiring the live plan on receipt"
               " charges every generation between the call and the named one an"
               " eager run, on an arrival pattern that never changed.  The plan"
               " is wrong from the named generation on and not before it: below"
               " it, the node arrives through the tree and the plan describes it"
               " exactly.  'farfut -variant 0' cannot catch this - it makes the"
               " alteration with a count of ZERO, so no bypassed arrival is ever"
               " sent.",
    },
    "declineclear": {
        "file": BARRIER_CC,
        "edits": [
            ("""      log_barrier.info() << "declining barrier plan rebuild (partial evidence): " << me""",
             """      repeat_plan_hash = 0;
      log_barrier.info() << "declining barrier plan rebuild (partial evidence): " << me"""),
            ("""    if(total <= 0) {
      return;
    }""",
             """    if(total <= 0) {
      repeat_plan_hash = 0;
      return;
    }"""),
            ("""      counters.plan_rebuilds_declined++;
      counters.over_predict_declines++;""",
             """      counters.plan_rebuilds_declined++;
      repeat_plan_hash = 0;
      counters.over_predict_declines++;"""),
        ],
        "probe": "planreturn -variant 2 (netzero no longer reaches the"
                  " confirmation once the plan-history change lands)",
        "expect": "FAIL (the owner flushes every generation for the rest of the"
                  " run after one alteration that changed nothing)",
        "why": "R11-02.  This restores what round 10 did: clearing the repeat"
               " watch on the DECLINE paths.  Every deviating generation"
               " between two gatherings declines for partial evidence, so the"
               " first gathering's memory is erased before the second can run,"
               " the two-gathering confirmation becomes unreachable, and a"
               " return to an earlier plan never installs.  The reasoning was"
               " sound and the placement was fatal - it is the arm for the"
               " half of R11-02 that can be reproduced without a race.",
    },
    "conformclear": {
        "file": BARRIER_CC,
        "edits": [(
            """        if(conformed) {
          repeat_plan_hash = 0;
        }""",
            """        if(false) {
          repeat_plan_hash = 0;
        }""",
        )],
        "probe": "NONE THAT DISCRIMINATES - see 'why'",
        "expect": "UNKNOWN.  No probe in this tree separates this arm from a"
                  " clean build",
        "why": "R11-02 / G11-02c.  'repeat_plan_hash' says the gathering before"
               " this one proposed exactly this plan, and a generation that"
               " fits the LIVE plan is positive evidence the pattern is not"
               " switching - so the watch must not survive it.  Without this,"
               " 'B -> A(conforming) -> B' lets a single gathering of A match a"
               " watch armed before the conforming generation and install A on"
               " sight.  Round 10 put the clear on the DECLINE paths instead,"
               " where it fires on every deviating generation and makes the"
               " two-gathering confirmation unreachable."
               "\n\nTHIS ARM IS NOT CAUGHT BY ANYTHING HERE, measured rather"
               " than assumed (round 12).  Five oracles failed to separate it"
               " from a clean build: 'netzero' at 4 and 8 ranks, both BEFORE"
               " the plan-history change and after it; 'cycleN -variant 1' at"
               " 4 ranks (0.51 flush/gen on both arms, five runs each here and"
               " twenty each in round 11); 'planreturn -variant 2' on settling"
               " latency (8 of 60 generations on both arms); and the same probe"
               " on PLAN INSTALLS, which was the hypothesis that the damage is"
               " churn rather than latency (11 installs over 410 generations,"
               " 0.027/gen, byte-identical on both arms, three runs each)."
               "  An earlier note claimed the plan-history change moved this"
               " guard off netzero.  It did not: netzero never caught this arm,"
               " and 'declineclear' is the half it does catch."
               "  The round-11 reviewer reproduced the defect at 9 of 20 runs"
               " on a quiet machine, so the FIX is not in doubt - what is"
               " missing is a probe of ours that demonstrates it.  Driving it"
               " needs a watch armed for plan A, conforming generations of plan"
               " B, then a single gathering of A while the backoff still"
               " permits one.  Until that exists this guard is UNGUARDED and"
               " CONTRACT_LEDGER.md says so.  The arm is kept precisely so the"
               " claim can be re-tested; do not delete the clear on the"
               " strength of this note.",
    },
    "churnwindow": {
        "file": BARRIER_CC,
        "edits": [(
            """    counters.churn_backoffs++;
    if(depart_K < DEPART_K_MAX) {""",
            """    if((now_wm - last_depart_wm) > 64) {
      last_depart_wm = 0;
      rejoin_judge_pending = false;
      return;
    }
    counters.churn_backoffs++;
    if(depart_K < DEPART_K_MAX) {""",
        )],
        "probe": "pwait",
        "expect": "FAIL (about one departure per checkpoint, for ever)",
        "why": "RULINGS.md M-32.  The departure backoff used to be armed only"
               " when the return landed within 64 generations of the"
               " departure, so a process consulting on ANY longer period left"
               " and rejoined the notification set for the life of the"
               " barrier - the backoff could only grow if the detector fired,"
               " and the detector could only fire if the backoff had already"
               " grown.  All N-1 processes do it in the same generation.",
    },
    "floorrev": {
        "file": BARRIER_CC,
        "edits": [(
            """    if(((generations.size() >= reclaim_pull_threshold()) || floor_may_have_expired) &&
       (member == MEMBER_NO) && !pull_outstanding) {""",
            """    if((generations.size() >= reclaim_pull_threshold()) &&
       (member == MEMBER_NO) && !pull_outstanding) {""",
        )],
        "probe": "arronly",
        "expect": "FAIL (floor_pulls=0 and the tree collapsed - 0.00"
                  " reports/gen against ~N-1 bypassed arrivals/gen)",
        "why": "RULINGS.md P5 / M-05.  A rank that only arrives is never told a"
               " watermark, so its arrival floor never expires and every later"
               " arrival bypasses the tree for good.  The probe runs FEWER"
               " generations than the record-count threshold on purpose, so"
               " that path cannot rescue it and the arms cannot agree.",
    },
    "novalve_receipt": {
        "file": BARRIER_CC,
        "edits": [(
            """    if((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) > expected_locked(gen)) {""",
            """    if(false && ((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
                 expected_locked(gen))) {""",
        )],
        "probe": "valveleaf -variant 1 (8 ranks)",
        "expect": "HANG at the generation the net-zero step names",
        "why": "R3-07, the half that weighs a bypassed arrival when it is counted."
               "  'novalve' removes both halves and so cannot say which one a"
               " probe needs; the install half cannot help here, because the plan"
               " was installed before the arrivals came.",
    },
    "novalve_install": {
        "file": BARRIER_CC,
        "edits": [(
            """        const bool over_slack =
            (it->second->ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
            expected_locked(it->first);""",
            """        const bool over_slack = false;""",
        )],
        "probe": "installslack",
        "expect": "HANG at generation 20",
        "why": "R3-07, the half that weighs a NEW plan against bypassed arrivals"
               " that were counted while there was no live plan.  M-30 and R11-05"
               " moved the retirements this probe used to rely on, and for one"
               " round nothing in the tree failed without this check (round 12).",
    },
    "prevbypass": {
        "file": BARRIER_CC,
        "edits": [(
            """        prev_plan_hash = evidence_bypassed ? 0 : last_plan_hash;""",
            """        prev_plan_hash = last_plan_hash;""",
        )],
        "probe": "netzero -variant 1",
        "expect": "FAIL (the owner flushes every generation)",
        "why": "Round 12.  A plan learned from a generation with bypassed arrivals"
               " is about to be replaced by the one before it.  Remembering that"
               " one as 'prev' charges every alteration the two gatherings and"
               " the backoff that are meant for an oscillation.",
    },
    "novalve_receipt": {
        "file": BARRIER_CC,
        "edits": [(
            """    if((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) > expected_locked(gen)) {""",
            """    if(false && ((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
                 expected_locked(gen))) {""",
        )],
        "probe": "valveleaf -variant 1 (8 ranks)",
        "expect": "HANG at the generation the net-zero step names",
        "why": "R3-07, the half that weighs a bypassed arrival when it is counted."
               "  'novalve' removes both halves and so cannot say which one a"
               " probe needs; the install half cannot help here, because the plan"
               " was installed before the arrivals came.",
    },
    "novalve_install": {
        "file": BARRIER_CC,
        "edits": [(
            """        const bool over_slack =
            (it->second->ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
            expected_locked(it->first);""",
            """        const bool over_slack = false;""",
        )],
        "probe": "installslack",
        "expect": "HANG at generation 20",
        "why": "R3-07, the half that weighs a NEW plan against bypassed arrivals"
               " that were counted while there was no live plan.  M-30 and R11-05"
               " moved the retirements this probe used to rely on, and for one"
               " round nothing in the tree failed without this check (round 12).",
    },
    "novalve": {
        "file": BARRIER_CC,
        # BOTH HALVES, and that correction is the arm (round 11, G11-05).  This
        #  used to remove only the RECEIPT-time half, and round 10 then widened
        #  'valveleaf' to accept a flush from EITHER half - because either can
        #  legitimately be the one that fires, depending on when the plan is
        #  installed relative to the bypassing arrival.  The two changes landed
        #  in the same round and between them disarmed the arm: with the
        #  install-time half intact the probe saw slack_install=1, exited 0, and
        #  the published claim that this arm makes 'valveleaf' HANG was false.
        #  An arm that removes one of two interchangeable guards tests nothing.
        "edits": [
            ("""    if((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) > expected_locked(gen)) {""",
             """    if(false && ((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
                 expected_locked(gen))) {"""),
            ("""        const bool over_slack =
            (it->second->ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
            expected_locked(it->first);""",
             """        const bool over_slack = false;"""),
        ],
        "probe": "valveleaf -variant 1",
        "expect": "HANG at the generation the net-zero chain names",
        "why": "R3-07.  With rule 8.1's membership set deleted, the owner's"
               " slack valve is the ONLY thing that stops a bypassing leaf"
               " stranding its relay.  No in-tree test failed without it until"
               " 'valveleaf' was written - barrier_scale_test's own slack phase"
               " passes with the valve deleted.  The valve has TWO halves, one"
               " at receipt of a bypassed arrival and one at plan install, and"
               " an arm has to remove both: they guard the same thing from two"
               " directions and either alone is enough to keep the probe alive."
               "\n\n"
               "AND THE PROBE IS VARIANT 1, NOT VARIANT 0.  Removing both halves"
               " of the valve is still not enough to make variant 0 hang:"
               " measured at 8 ranks it COMPLETES, because the BYPASS RETIREMENT"
               " fires on the first bypassed arrival the owner ever sees from a"
               " node and makes everything eager, and the plan switch that"
               " follows covers the rest.  An oracle that reads the valve's own"
               " counter cannot see this either, since the arm deletes the"
               " increment: clean and arm both report zero.  Variant 1 spends"
               " the one bypass retirement early and then uses a NET-ZERO chain,"
               " which neither rule 9 nor M-30 retires for - so nothing is left"
               " covering and the oracle is the hang itself.",
    },
}


def load(path):
    with open(path, "r") as f:
        return f.read()


def check(src):
    bad = 0
    for name in sorted(ARMS):
        arm = ARMS[name]
        path = os.path.join(src, arm["file"])
        if not os.path.exists(path):
            print("  MISSING  %-14s %s" % (name, path))
            bad += 1
            continue
        text = load(path)
        for i, (old, new) in enumerate(arm["edits"]):
            n = text.count(old)
            if n != 1:
                print("  ANCHOR   %-14s edit %d matches %d sites (need 1)"
                      % (name, i, n))
                print("           first line: %s" % old.strip().splitlines()[0][:90])
                bad += 1
            else:
                text = text.replace(old, new, 1)
        if all(load(path).count(o) == 1 for o, _ in arm["edits"]):
            print("  ok       %-14s -> %s" % (name, arm["probe"]))
    print("----")
    print("arms: %d  broken: %d" % (len(ARMS), bad))
    return 1 if bad else 0


def listing():
    for name in sorted(ARMS):
        arm = ARMS[name]
        print("%s\n  file:   %s\n  probe:  %s\n  expect: %s\n  why:    %s\n"
              % (name, arm["file"], arm["probe"], arm["expect"], arm["why"]))
    return 0


def apply_arm(src, name):
    if name not in ARMS:
        sys.exit("unknown arm %r - try --list" % name)
    arm = ARMS[name]
    path = os.path.join(src, arm["file"])
    text = load(path)
    for old, new in arm["edits"]:
        n = text.count(old)
        if n != 1:
            sys.exit("arm %s: anchor matches %d sites (need 1)" % (name, n))
        text = text.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(text)
    print("applied %s to %s (%d edit(s)) - %s must %s"
          % (name, path, len(arm["edits"]), arm["probe"], arm["expect"]))
    return 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_src = os.path.abspath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=default_src,
                    help="the Realm source tree (default: the one this file is in)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--apply", metavar="ARM")
    a = ap.parse_args()
    if a.list:
        return listing()
    if a.apply:
        return apply_arm(a.src, a.apply)
    if a.check or True:
        return check(a.src)


if __name__ == "__main__":
    sys.exit(main())
