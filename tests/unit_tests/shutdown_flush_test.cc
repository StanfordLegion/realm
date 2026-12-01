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

TEST(AsyncWorkCounterTest, InitiallyZeroReturnsImmediately)
{
  AsyncWorkCounter counter;
  EXPECT_EQ(counter.get_pending_count(), 0u);
  EXPECT_EQ(counter.get_completed_count(), 0u);
  counter.wait_for_zero();
  EXPECT_EQ(counter.get_pending_count(), 0u);
  EXPECT_EQ(counter.get_completed_count(), 0u);
}

TEST(AsyncWorkCounterTest, IncrementDecrementWithoutWaiter)
{
  AsyncWorkCounter counter;
  counter.increment();
  counter.increment();
  EXPECT_EQ(counter.get_pending_count(), 2u);
  EXPECT_EQ(counter.get_completed_count(), 0u);

  counter.decrement();
  EXPECT_EQ(counter.get_pending_count(), 1u);
  EXPECT_EQ(counter.get_completed_count(), 1u);

  counter.decrement();
  EXPECT_EQ(counter.get_pending_count(), 0u);
  EXPECT_EQ(counter.get_completed_count(), 2u);

  counter.wait_for_zero();
  EXPECT_EQ(counter.get_pending_count(), 0u);
  EXPECT_EQ(counter.get_completed_count(), 2u);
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
  EXPECT_EQ(counter.get_completed_count(), 1u);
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
  EXPECT_EQ(counter.get_completed_count(), 2u);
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
  EXPECT_EQ(counter.get_completed_count(), 1u);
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
    EXPECT_EQ(counter.get_completed_count(),
              static_cast<uint64_t>((r + 1) * WORKERS_PER_ROUND));
  }
}
