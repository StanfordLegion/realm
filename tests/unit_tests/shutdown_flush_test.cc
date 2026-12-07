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

#include "realm/proc_impl.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

using namespace Realm;

static_assert(alignof(AsyncWorkCounter) >= 64,
              "AsyncWorkCounter should be cache-line aligned");

TEST(AsyncWorkCounterTest, InitiallyZeroReturnsImmediately)
{
  AsyncWorkCounter counter;
  EXPECT_EQ(counter.get_pending_count(), 0u);
  counter.wait_for_zero();
  EXPECT_EQ(counter.get_pending_count(), 0u);
}

TEST(AsyncWorkCounterTest, IncrementDecrementWithoutWaiter)
{
  AsyncWorkCounter counter;
  counter.increment();
  counter.increment();
  EXPECT_EQ(counter.get_pending_count(), 2u);

  counter.decrement();
  EXPECT_EQ(counter.get_pending_count(), 1u);

  counter.decrement();
  EXPECT_EQ(counter.get_pending_count(), 0u);

  counter.wait_for_zero();
  EXPECT_EQ(counter.get_pending_count(), 0u);
}

TEST(AsyncWorkCounterTest, WaiterBlocksUntilCompletionAndSeesWrites)
{
  AsyncWorkCounter counter;
  int payload = 0;

  counter.increment();
  std::thread worker([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    payload = 42;
    counter.decrement();
  });

  counter.wait_for_zero();
  // Happens-before from decrement() to wait_for_zero() must make payload visible.
  EXPECT_EQ(payload, 42);
  EXPECT_EQ(counter.get_pending_count(), 0u);
  worker.join();
}

TEST(AsyncWorkCounterTest, IncrementWhileWaitingExtendsWait)
{
  AsyncWorkCounter counter;
  std::atomic<bool> second_done{false};

  counter.increment();
  std::thread worker1([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    // Add a second item before finishing the first so the counter stays > 0.
    counter.increment();
    std::thread worker2([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      second_done.store(true, std::memory_order_relaxed);
      counter.decrement();
    });
    counter.decrement();
    worker2.join();
  });

  counter.wait_for_zero();
  EXPECT_TRUE(second_done.load(std::memory_order_relaxed));
  EXPECT_EQ(counter.get_pending_count(), 0u);
  worker1.join();
}

TEST(AsyncWorkCounterTest, MultipleConcurrentWaitersWakeCleanly)
{
  AsyncWorkCounter counter;
  counter.increment();

  constexpr int NUM_WAITERS = 4;
  std::atomic<int> woken{0};
  std::vector<std::thread> waiters;
  waiters.reserve(NUM_WAITERS);
  for(int i = 0; i < NUM_WAITERS; i++) {
    waiters.emplace_back([&] {
      counter.wait_for_zero();
      woken.fetch_add(1, std::memory_order_relaxed);
    });
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  EXPECT_EQ(woken.load(std::memory_order_relaxed), 0);

  counter.decrement();
  for(std::thread &t : waiters)
    t.join();

  EXPECT_EQ(woken.load(std::memory_order_relaxed), NUM_WAITERS);
  EXPECT_EQ(counter.get_pending_count(), 0u);
}

TEST(AsyncWorkCounterTest, ReincrementAfterZeroDoesNotLoseWakeup)
{
  // Drives 1 -> 0 -> 1 -> 0 while a waiter is blocked so the reincrement
  // lands after decrement() clears WAITER_BIT and broadcasts, before the
  // woken waiter reacquires the mutex.  Without re-setting WAITER_BIT on
  // every pass through the wait loop, the second decrement() never wakes
  // the waiter and this test hangs.
  AsyncWorkCounter counter;
  constexpr int NUM_ROUNDS = 100;

  for(int r = 0; r < NUM_ROUNDS; r++) {
    counter.increment();
    std::atomic<bool> waiter_started{false};
    std::thread waiter([&] {
      waiter_started.store(true, std::memory_order_release);
      counter.wait_for_zero();
    });

    while(!waiter_started.load(std::memory_order_acquire))
      std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::microseconds(200));

    // Back-to-back 1 -> 0 -> 1 so the reincrement wins the race against the
    // woken waiter retaking the mutex.
    counter.decrement();
    counter.increment();

    // Give the woken waiter time to observe 1 and go back to sleep.
    std::this_thread::sleep_for(std::chrono::microseconds(200));

    counter.decrement();
    waiter.join();
    EXPECT_EQ(counter.get_pending_count(), 0u);
  }
}

TEST(AsyncWorkCounterTest, MultipleWaitersReincrementAfterZero)
{
  AsyncWorkCounter counter;
  constexpr int NUM_ROUNDS = 25;
  constexpr int NUM_WAITERS = 4;

  for(int r = 0; r < NUM_ROUNDS; r++) {
    counter.increment();
    std::atomic<int> waiters_started{0};
    std::vector<std::thread> waiters;
    waiters.reserve(NUM_WAITERS);
    for(int i = 0; i < NUM_WAITERS; i++) {
      waiters.emplace_back([&] {
        waiters_started.fetch_add(1, std::memory_order_release);
        counter.wait_for_zero();
      });
    }

    while(waiters_started.load(std::memory_order_acquire) < NUM_WAITERS)
      std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::microseconds(300));

    counter.decrement();
    counter.increment();
    std::this_thread::sleep_for(std::chrono::microseconds(300));

    counter.decrement();
    for(std::thread &t : waiters)
      t.join();
    EXPECT_EQ(counter.get_pending_count(), 0u);
  }
}

TEST(AsyncWorkCounterTest, HighContentionStress)
{
  AsyncWorkCounter counter;
  constexpr int NUM_ROUNDS = 500;
  constexpr int WORKERS_PER_ROUND = 4;

  for(int r = 0; r < NUM_ROUNDS; r++) {
    std::vector<std::thread> workers;
    workers.reserve(WORKERS_PER_ROUND);
    for(int w = 0; w < WORKERS_PER_ROUND; w++) {
      counter.increment();
      workers.emplace_back([&] {
        std::this_thread::yield();
        counter.decrement();
      });
    }
    counter.wait_for_zero();
    for(std::thread &t : workers)
      t.join();
    EXPECT_EQ(counter.get_pending_count(), 0u);
  }
}

TEST(LocalEventCountsTest, PackedPendingAndCompletedWraparound)
{
  // Verify the packed (completed << 32) | pending arithmetic used by
  // RuntimeImpl::local_event_counts, including 32-bit completed wraparound.
  constexpr uint64_t PENDING_MASK = RuntimeImpl::EVENT_COUNT_PENDING_MASK;
  constexpr uint64_t COMPLETED_INC = RuntimeImpl::EVENT_COUNT_COMPLETED_INC;

  atomic<uint64_t> counts(0);
  counts.fetch_add(1);
  counts.fetch_add(1);
  uint64_t v = counts.load_acquire();
  EXPECT_EQ(static_cast<uint32_t>(v & PENDING_MASK), 2u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32), 0u);

  counts.fetch_add_acqrel(COMPLETED_INC - 1);
  v = counts.load_acquire();
  EXPECT_EQ(static_cast<uint32_t>(v & PENDING_MASK), 1u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32), 1u);

  counts.fetch_add_acqrel(COMPLETED_INC - 1);
  v = counts.load_acquire();
  EXPECT_EQ(static_cast<uint32_t>(v & PENDING_MASK), 0u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32), 2u);

  // Start near UINT32_MAX in the upper 32 bits with pending = 2 and verify
  // that wrapping completed across 2^32 does not corrupt pending.
  counts.store((uint64_t(0xffffffffu) << 32) | 2u);
  uint32_t before = static_cast<uint32_t>(counts.load_acquire() >> 32);
  counts.fetch_add_acqrel(COMPLETED_INC - 1);
  v = counts.load_acquire();
  EXPECT_EQ(static_cast<uint32_t>(v & PENDING_MASK), 1u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32), 0u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32) - before, 1u);

  counts.fetch_add_acqrel(COMPLETED_INC - 1);
  v = counts.load_acquire();
  EXPECT_EQ(static_cast<uint32_t>(v & PENDING_MASK), 0u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32), 1u);
  EXPECT_EQ(static_cast<uint32_t>(v >> 32) - before, 2u);
}
