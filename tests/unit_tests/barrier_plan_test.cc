/*
 * Copyright 2026 Stanford University, NVIDIA Corporation
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// RULINGS.md N2 - THE EXPECTED COUNT MAY NEVER EXCEED UINT32_MAX, UNDER ANY
// ORDERING OF ALTERATIONS.
//
// These tests replace two that asserted the behaviour N2 retired.  Until this
// round, a node whose predicted count for a generation exceeded UINT32_MAX was
// EXCLUDED from the plan and left reporting directly, with its amount recorded
// so those reports read as the repeated pattern.  That mechanism produced
// R7-01, R8-01 and R9-01 - each a further test that had not been told about
// the excluded share - so the maintainer made the case illegal instead of
// adding a fourth fix (M-04).  With a per-generation total at or below
// UINT32_MAX, no single node's share can exceed it either, because
// over-arrival is already illegal.
//
// What is worth unit-testing is the one subtle thing the enforcement rests on:
// THE PEAK IS THE RUNNING MAXIMUM, NOT THE TOTAL AFTER THE LAST STEP.
// Alterations are persistent and land in any order, so N2 asks whether ANY
// ordering exceeds the limit.  A raise that breaks it and is cancelled by a
// later decrement still broke it, and expected_locked() at the final step
// cannot see that - the count has come back down by then.
//
// (They live here rather than in tests/unit_tests/barrier_test.cc because that
//  file is in no build target and no longer compiles - see the note in
//  tests/CMakeLists.txt.)

#include "realm/barrier_impl.h"
#include "realm/id.h"
#include "realm/network.h"

#include <gtest/gtest.h>

using namespace Realm;

namespace {

  void seed(BarrierImpl &b, NodeID owner, unsigned base)
  {
    b.init(ID::make_barrier(owner, 0, 0), owner);
    b.base_arrival_count = base;
  }

} // namespace

TEST(BarrierPlanTest, PeakExpectedCountIsTheRunningMaximumNotTheFinalTotal)
{
  const NodeID owner = Network::my_node_id;
  BarrierImpl barrier;
  seed(barrier, owner, 4);

  // a raise that breaks the limit at generation 5, cancelled at generation 9.
  //  The count is back to 4 by the end, so the total after the last step says
  //  nothing happened; the PEAK is what N2 judges.
  const int64_t over = static_cast<int64_t>(UINT32_MAX);
  barrier.alter_steps[5] = over;
  barrier.alter_steps[9] = -over;

  BarrierImpl::gen_t at = 0;
  int64_t peak = 0;
  {
    AutoLock<> al(barrier.mutex);
    // the final total has come back down ...
    EXPECT_EQ(barrier.expected_locked(20), 4);
    // ... but the peak has not, and it names the generation holding it
    peak = barrier.max_expected_locked(&at);
  }
  EXPECT_EQ(peak, over + 4);
  EXPECT_EQ(at, 5u);
  EXPECT_GT(peak, static_cast<int64_t>(UINT32_MAX));
}

// Without this, the test above would pass for an implementation that simply
// returned the largest single step, or the sum of the positive ones.
TEST(BarrierPlanTest, PeakExpectedCountTracksCancellationsBetweenRaises)
{
  const NodeID owner = Network::my_node_id;
  BarrierImpl barrier;
  seed(barrier, owner, 10);

  // +100, -90, +100: the peak is 10+100-90+100 = 120 at generation 7, not the
  //  200 a naive sum of the raises would report, and not the 110 the largest
  //  single step would suggest.
  barrier.alter_steps[3] = 100;
  barrier.alter_steps[5] = -90;
  barrier.alter_steps[7] = 100;

  BarrierImpl::gen_t at = 0;
  int64_t peak = 0;
  {
    AutoLock<> al(barrier.mutex);
    peak = barrier.max_expected_locked(&at);
  }
  EXPECT_EQ(peak, 120);
  EXPECT_EQ(at, 7u);
}

TEST(BarrierPlanTest, PeakExpectedCountIsTheBaseWhenNothingWasAltered)
{
  const NodeID owner = Network::my_node_id;
  BarrierImpl barrier;
  seed(barrier, owner, 7);

  BarrierImpl::gen_t at = 123; // must be overwritten
  int64_t peak = 0;
  {
    AutoLock<> al(barrier.mutex);
    peak = barrier.max_expected_locked(&at);
  }
  EXPECT_EQ(peak, 7);
  EXPECT_EQ(at, 0u);
}

// A RECYCLED SLOT MUST NOT INHERIT THE PREVIOUS BARRIER'S GENERATION RECORDS.
//
// 'generations' owns its Generation objects.  The trigger drain and the
// watermark publication free the records they pass, but a node that is not a
// subscriber is never told a watermark and so frees nothing - which is the
// whole reason B01's reclaim pull exists.  A barrier torn down or recycled
// while such a node holds a backlog therefore reaches init() with the backlog
// intact, and nothing freed it: the records survived into the next life of the
// slot, carrying the old barrier's counts, flush flag and bypassed-arrival map
// under generation numbers the new barrier reaches again.
//
// This is a unit test rather than a probe because the state it is about is
// invisible from outside: a leak shows up as memory and a stale record shows
// up as a wrong count much later, in a run that looks like something else.
TEST(BarrierPlanTest, InitFreesTheRecordsLeftByThePreviousLifeOfTheSlot)
{
  const NodeID owner = Network::my_node_id;
  BarrierImpl barrier;
  seed(barrier, owner, 4);

  // the backlog a non-subscriber accumulates: records minted and never freed
  {
    AutoLock<> al(barrier.mutex);
    for(BarrierImpl::gen_t g = 1; g <= 8; g++) {
      BarrierImpl::Generation *rec = barrier.get_generation_locked(g);
      ASSERT_NE(rec, nullptr);
      rec->flushing = true; // something a new barrier must not inherit
    }
    EXPECT_EQ(barrier.generations.size(), 8u);
  }

  // the slot is handed to a new barrier
  seed(barrier, owner, 2);

  EXPECT_TRUE(barrier.generations.empty())
      << "init() left " << barrier.generations.size()
      << " generation record(s) from the previous life of this slot";
}

// R11-01 - AN ARRIVAL RELEASED BY AN ALTERATION MUST BE RE-WEIGHED AGAINST THE
// PLAN'S SLACK, AND NOT DOING SO IS A HANG.
//
// Every bypassed arrival is weighed against the plan's slack WHEN IT IS
// RECEIVED.  An arrival whose gate is still shut has not been counted yet, so
// that check passes on it; `open_ts_gates_locked` counts it later, and until
// round 11 it did not check again.
//
// That used to be covered by accident: applying ANY alteration retired the live
// plan, and a retired plan makes every generation eager.  M-30 retires only
// when the alteration's generation is the one about to open, and deliberately
// not at all when the step nets to zero - a `+k` and a `-k` naming the same
// generation leave the count unchanged, so the plan still fits.  With a
// net-zero step nothing looks, the bypassed total grows past the slack, the
// tree can no longer reach its predicted total, and the relay waiting on the
// bypassing process's share waits for ever.
//
// A UNIT TEST RATHER THAN A PROBE, and that is the point.  Reaching this in a
// running program takes a race between two senders - round 11 needed a 0.2 s
// delay on one message, and saw it in 12 of 55 fuzz runs with 30% of messages
// delayed and never without.  A test that needs a race is a test that passes
// for the wrong reason most of the time.  Here the state is built directly and
// the result is deterministic.
TEST(BarrierPlanTest, OpeningAGateReweighsTheBypassSlack)
{
  const NodeID owner = Network::my_node_id;
  BarrierImpl barrier;
  seed(barrier, owner, 8); // expected(g) == 8, no alterations

  // a live plan that predicts the whole count through the tree
  barrier.my_epoch = 1;
  barrier.inval_epoch = 0;
  barrier.cur_plan.inplan = true;
  barrier.cur_plan.subtree_quota = 8;

  const Barrier::timestamp_t ts = 0x5000000000001ULL;
  const BarrierImpl::gen_t gen = 5;
  BarrierImpl::PendingSends sends;
  {
    AutoLock<> al(barrier.mutex);
    // a bypassed arrival parked behind a gate that has not opened yet
    BarrierImpl::Generation *g = barrier.get_generation_locked(gen);
    ASSERT_NE(g, nullptr);
    BarrierImpl::Generation::TsStreamKey key;
    key.from = 3;
    key.gate.ts = ts;
    g->ts_streams[key].seen = 1;
    g->ts_streams[key].counted = false;

    // nothing has been credited, so the slack still holds and the valve must
    //  NOT have fired yet - without this the test could pass on a build that
    //  flushes everything unconditionally
    ASSERT_EQ(g->ts_acc, 0);
    ASSERT_FALSE(g->flushing);

    // the alteration lands: the gate opens and the parked arrival is counted
    barrier.applied_ts[ts] = gen;
    barrier.open_ts_gates_locked(ts, sends);

    EXPECT_EQ(g->ts_acc, 1) << "the parked arrival was not credited at all";
    // 1 bypassed + a predicted 8 through the tree is 9 against an expected 8,
    //  so the tree can no longer reach its total and this generation has to go
    //  eager.  THIS is the line that hangs without the fix.
    EXPECT_TRUE(g->flushing)
        << "the generation's bypassed total passed the plan's slack when the "
           "gate opened and nothing re-weighed it: the tree cannot reach its "
           "predicted total, every tree node sits at or below quota, and the "
           "relay waiting on node 3's share waits for ever (R11-01)";
  }
}
