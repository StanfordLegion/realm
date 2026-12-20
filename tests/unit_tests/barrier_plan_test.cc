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

// S4 - THE OWNER IS NOT SUBJECT TO THE UINT32 QUOTA LIMIT.
//
// build_new_plan_locked excludes any node whose predicted count exceeds
// UINT32_MAX, because a plan quota is a u32 ON THE WIRE.  It used to apply
// that test to the OWNER too, so an owner whose own count passed 2^32
// excluded ITSELF: it landed in 'oversized_quota', every report it made read
// as a structural outsider, and it flushed every generation for the life of
// the barrier.
//
// These are UNIT tests and not system probes on purpose.  Driving an owner
// past 2^32 through the public API needs alterations to raise the count that
// far, and every contract-conforming shape for that collapses the scenario: a
// rank that ALTERS bypasses the tree for ever (rule 8.1) and so can never be
// the oversized node, and a rank arriving on a GIVEN handle carries a
// timestamp and bypasses too.  Reaching the oversized-exclusion path needs a
// node whose arrivals are IN the tree, which is what holding a handle
// prevents.  build_new_plan_locked is where the representation limit actually
// lives, so the tests call it.
//
// (They live here rather than in tests/unit_tests/barrier_test.cc because
//  that file is in no build target and no longer compiles - see the note in
//  tests/CMakeLists.txt.)

#include "realm/barrier_impl.h"
#include "realm/id.h"
#include "realm/network.h"

#include <gtest/gtest.h>

using namespace Realm;

namespace {

  // the count must cover the plan, or the rebuild is declined for
  //  over-predicting before the exclusion test is ever reached
  void seed(BarrierImpl &b, NodeID owner, int64_t total)
  {
    b.init(ID::make_barrier(owner, 0, 0), owner);
    b.alter_floor = total;
  }

} // namespace

TEST(BarrierPlanTest, OwnerExceedingUint32IsNotExcludedFromItsOwnPlan)
{
  const NodeID owner = Network::my_node_id;
  const int64_t fat = static_cast<int64_t>(UINT32_MAX) + 10;
  const int64_t total = fat + 4;

  BarrierImpl barrier;
  seed(barrier, owner, total);

  std::map<NodeID, int64_t> agg;
  agg[owner] = fat; // the owner's OWN count, past the wire's u32
  agg[owner + 1] = 2;
  agg[owner + 2] = 2;

  BarrierImpl::PendingSends sends;
  {
    AutoLock<> al(barrier.mutex);
    barrier.build_new_plan_locked(agg, total, sends);
  }

  // the owner must NOT have excluded itself
  EXPECT_EQ(barrier.oversized_quota.count(owner), 0u);
  EXPECT_EQ(barrier.oversized_quota_sum, 0);
  // ... and its own quota must carry the full amount, not a truncated one
  EXPECT_EQ(barrier.cur_plan.quota, fat);
  EXPECT_TRUE(barrier.cur_plan.inplan);
  // the subtree quota is the whole tree, so the owner's share must still be
  //  in it - that is the sub_q[0] seeding the fix had to add, and nothing
  //  else would have caught it
  EXPECT_EQ(barrier.cur_plan.subtree_quota, total);
}

// Without this, the test above would also pass if the exclusion had simply
// been deleted for everybody.
TEST(BarrierPlanTest, NonOwnerExceedingUint32IsStillExcluded)
{
  const NodeID owner = Network::my_node_id;
  const int64_t fat = static_cast<int64_t>(UINT32_MAX) + 10;
  const int64_t total = fat + 4;

  BarrierImpl barrier;
  seed(barrier, owner, total);

  std::map<NodeID, int64_t> agg;
  agg[owner] = 2;
  agg[owner + 1] = fat; // a NON-owner, past the wire's u32
  agg[owner + 2] = 2;

  BarrierImpl::PendingSends sends;
  {
    AutoLock<> al(barrier.mutex);
    barrier.build_new_plan_locked(agg, total, sends);
  }

  // excluded, AND the amount remembered - R7-01's requirement
  EXPECT_EQ(barrier.oversized_quota.count(owner + 1), 1u);
  EXPECT_EQ(barrier.oversized_quota[owner + 1], fat);
  EXPECT_EQ(barrier.oversized_quota_sum, fat);
  EXPECT_EQ(barrier.cur_plan.quota, 2);
}
