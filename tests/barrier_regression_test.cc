// Copyright 2026 Stanford University, NVIDIA Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// THE BARRIER REGRESSION CORPUS.  One named mode per bug found in review of the
// scalable-barrier work, kept so a fix in one round cannot be undone silently in
// the next.  Previously these lived outside the tree and were re-derived by hand
// every round, which is why findings recurred.
//
// One binary, one mode per run; '-variant N' selects a variant.  A mode that
// needs more ranks than the job has exits 77, which ctest reports as SKIPPED.
// Hangs exit 3 (watchdog); a white-box invariant failure exits 5.
//
//   gateswb    4 ranks  (idea 1) white-box on the owner: random delivery orders
//                       of alterations, cumulative ts arrivals and reports for
//                       one generation.  0 = two independent gates (A, B each
//                       +2, both handles given to C); 1 = one node altering
//                       twice (T1, then T2 chained on it) with four streams
//                       {0,T1} {T1,T2} {T2,T2} {0,T2}; 2 = variant 0 plus C
//                       altering on A's handle, so every C stream has both
//                       gate components.  -iters K (default 3000).
//   ownerchain 3 ranks  (idea 7) white-box on the owner: the owner alters on a
//                       handle from A's alteration before A's message lands,
//                       then alters again on the returned handle.  Every
//                       interleaving of A's (and B's) messages with the owner's
//                       four program steps.  0 = owner's first alteration on a
//                       plain handle; 1 = on a handle from B's alteration too;
//                       2 = the owner's descendant is a -1 that cancels the
//                       arrival A's +1 added (applying it before A's
//                       alteration would trigger early).
//   gatewin    4 ranks  (idea 22d/b) white-box on the owner: A alters +2 for
//                       generation 1 and gives the handle to B and C, who each
//                       make one arrival per generation on it.  Every gen-2
//                       arrival that the window releases into the tree lands
//                       before A's alteration, so gen 2's count exceeds its
//                       pre-alteration expectation.
//   gatephase  N ranks  (idea 22a/c) public API.  0 = future alteration for gen
//                       5 used at gen 1 via get_previous_phase; 1 = the same
//                       node alters gen 5 and then gen 1 (reverse order).
//   bigcount   2 ranks  (idea 12) 0 = a non-owner's per-generation count above
//                       UINT32_MAX through the tree; 1 = control (the extra
//                       arrivals bypass); 2 = arrive(count > INT_MAX) on a
//                       non-owner; 3 = the same on the owner; 4 = a deferred
//                       arrive(0) released after its generation triggered, on a
//                       non-owner; 5 = the same on the owner; 6 =
//                       create_barrier(0) then a +2 alteration.
//   poisoncap  2/3 ranks (idea 28) one poisoned arrival per generation for
//                       -gens G generations.  0 = poisoned by rank 1; 1 = by
//                       the owner; 2 = rank 2 subscribes only after the last.
//   selfchain  N ranks  (idea 29) every rank's gen-g arrival waits on gen g-1
//                       of the same barrier.  0 = all -gens issued up front;
//                       1 = paced (gen g issued after g-2 triggered); 2 = rank
//                       N-1 has altered (+1) and arrives on its handle; 3 = rank
//                       N-1 altered and gave its handle to rank 1.
//   gatherconv N ranks  (idea 30) ranks 0..N/2-1 arrive and wait; ranks
//                       N/2..N-1 only arrive, -lead L generations ahead.  At
//                       gen 20 one arrival moves for good from rank N/2+1 to
//                       rank N/2+2 (variant 0) or from rank 1 to rank 2
//                       (variant 1, waiting ranks only).  Owner counters are
//                       reported over gens 20..G.
//   reclaimlead 2 ranks (idea 21) rank 1 only arrives, exactly -lead L
//                       generations ahead of the owner.  0 = scalable barrier;
//                       1 = reduction barrier (rank 1 count-only, owner gives
//                       the value); 2 = rank 1 registers a far-future waiter
//                       BEFORE running ahead, so it is dropped while holding a
//                       waiter; 3 = rank 1's application consults the barrier
//                       again at gen G/2, after it has departed.
//   poisonchurn N ranks (idea 4) radix 2; two arrivals per rank per generation,
//                       one with a precondition.  A set of generations is
//                       poisoned through one rank's precondition (before or
//                       after registration); arrivals move between ranks every
//                       10 generations.  Every rank waits fault-aware on every
//                       generation and the owner checks every answer.
//   shutdown   N ranks  (idea 26) four barriers; the final generation of each
//                       has an alteration, run-ahead arrival-only ranks and
//                       waiting ranks, then the runtime shuts down at once.

#include "realm.h"
#include "osdep.h" // usleep on MSVC, which has no <unistd.h>
#include "realm/barrier_impl.h"
#include "realm/runtime_impl.h"
#include "realm/network.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace Realm;

enum
{
  TOP = Processor::TASK_ID_FIRST_AVAILABLE,
  ARR,
  INSPECT,
  ALTERSET,
  BIG_R1,
  OV_ARRIVE,
  PC_ARRIVE,
  PC_LATE,
  SC_ISSUE,
  GC_WAITARR,
  RL_ARR,
  RL_COUNTERS,
  PCH_ARR,
  PCH_REPORT,
  SD_ARR,
  GP_TASK,
  PLANQ,
  PLANSET,
  LD_OP,
  DA_R,
  DA_REL,
  RL_WAITER,
  HY_ARRIVE,
  HY_WAIT,
  HY_JUDGE,
  RP_ARRIVE,
  RL_FIRSTWAIT,
  RPC_MAKE,
  RPC_FIRE,
  RPC_RECV,
};

enum
{
  REDOP_SUM = 77
};

struct SumInt {
  typedef int LHS;
  typedef int RHS;
  template <bool EXCL>
  static void apply(LHS &lhs, RHS rhs)
  {
    lhs += rhs;
  }
  static const RHS identity;
  template <bool EXCL>
  static void fold(RHS &rhs1, RHS rhs2)
  {
    rhs1 += rhs2;
  }
};
const SumInt::RHS SumInt::identity = 0;

static std::string mode;
static int variant = 0;
static int opt_gens = -1;
static int opt_iters = 3000;
static int opt_lead = 1;
static unsigned opt_seed = 12345;

static Processor cpu(unsigned node)
{
  Machine::ProcessorQuery q(Machine::get_machine());
  q.only_kind(Processor::LOC_PROC);
  for(auto p : q) {
    if(p.address_space() == node) {
      return p;
    }
  }
  std::abort();
}

// a processor on 'node' that is NOT the one TOP runs on: TOP polls with
//  usleep, and a task queued behind it on the same processor never runs
static Processor wcpu(unsigned node)
{
  Machine::ProcessorQuery q(Machine::get_machine());
  q.only_kind(Processor::LOC_PROC);
  Processor first = Processor::NO_PROC;
  for(auto p : q) {
    if(p.address_space() == node) {
      if(first.exists()) {
        return p;
      }
      first = p;
    }
  }
  if((node == 0) || !first.exists()) {
    printf("need -ll:cpu 2 (rank %u has one processor)\n", node);
    std::abort();
  }
  return first;
}

static int num_ranks(void)
{
  std::set<AddressSpace> s;
  Machine::ProcessorQuery q(Machine::get_machine());
  q.only_kind(Processor::LOC_PROC);
  for(auto p : q) {
    s.insert(p.address_space());
  }
  return s.size();
}

static Barrier at_gen(Barrier b, int gen)
{
  // 'b' names generation 1
  for(int i = 1; i < gen; i++) {
    b = b.advance_barrier();
  }
  return b;
}

static Barrier with_ts(Barrier b, Barrier::timestamp_t ts)
{
  Barrier h = b;
  h.timestamp = ts;
  return h;
}

static void dump_state(Barrier b, const char *tag)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  const EventImpl::gen_t gen = ID(b).barrier_generation();
  AutoLock<> lock(impl->mutex);
  std::string kids;
  for(NodeID k : impl->cur_plan.kids) {
    kids += std::to_string(k) + ",";
  }
  printf("%s rank=%d gen=%u wm=%u epoch=%u inval=%u defer=%u inplan=%d quota=%lld "
         "parent=%d kids=[%s] subq=%lld member=%d retained=%zu",
         tag, Network::my_node_id, unsigned(gen), unsigned(impl->generation.load()),
         impl->my_epoch, impl->inval_epoch, impl->defer_epoch, int(impl->cur_plan.inplan),
         (long long)impl->cur_plan.quota, int(impl->cur_plan.parent), kids.c_str(),
         (long long)impl->cur_plan.subtree_quota, int(impl->member),
         impl->generations.size());
  auto it = impl->generations.find(gen);
  if(it != impl->generations.end()) {
    const BarrierImpl::Generation &g = *it->second;
    printf(" | local=%lld child_sum=%lld reported_up=%lld ts_acc=%lld unguarded=%d "
           "flushing=%d poisoned=%d streams=%zu",
           (long long)g.local_total, (long long)g.child_sum, (long long)g.reported_up,
           (long long)g.ts_acc, int(g.unguarded_delta), int(g.flushing), int(g.poisoned),
           g.ts_streams.size());
  } else {
    printf(" | no record");
  }
  if(impl->owner == Network::my_node_id) {
    printf(" | expected=%lld held=%zu", (long long)impl->expected_locked(gen),
           impl->held_alters.size());
  }
  printf("\n");
  fflush(stdout);
}

static void inspect_task(const void *data, size_t, const void *, size_t, Processor)
{
  dump_state(*static_cast<const Barrier *>(data), "STATE");
}

static bool watch(Barrier b, const char *tag, int secs = 15)
{
  auto t0 = std::chrono::steady_clock::now();
  bool poisoned = false; // fault-aware: a poisoned generation is a trigger too
  while(!b.has_triggered_faultaware(poisoned)) {
    if(std::chrono::steady_clock::now() - t0 > std::chrono::seconds(secs)) {
      printf("%s: HANG at gen %u (no trigger in %d s)\n", tag,
             unsigned(ID(b).barrier_generation()), secs);
      fflush(stdout);
      const int N = num_ranks();
      for(int r = 0; r < N; r++) {
        cpu(r).spawn(INSPECT, &b, sizeof(b)).wait();
      }
      return false;
    }
    usleep(200);
  }
  return true;
}

static void print_owner_counters(Barrier b, const char *tag)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  const BarrierImpl::BarrierCounters &c = impl->counters;
  printf(
      "%s: owner flush_episodes=%llu plan_rebuilds=%llu declined=%llu "
      "gathering=%llu identical_skipped=%llu reactivations=%llu valve=%llu "
      "reports_received=%llu ts_arrivals=%llu retro=%llu bypass_retire=%llu "
      "quota=%lld subq=%lld gather_failed_retire=%llu slack_valve=%llu "
      "slack_install=%llu\n",
      tag, (unsigned long long)c.flush_episodes, (unsigned long long)c.plan_rebuilds,
      (unsigned long long)c.plan_rebuilds_declined,
      (unsigned long long)c.gathering_declared,
      (unsigned long long)c.identical_plans_skipped,
      (unsigned long long)c.plan_reactivations, (unsigned long long)c.owner_valve_flushes,
      (unsigned long long)c.reports_received, (unsigned long long)c.ts_arrivals_received,
      (unsigned long long)c.retro_flushes_sent, (unsigned long long)c.bypass_retirements,
      (long long)impl->cur_plan.quota, (long long)impl->cur_plan.subtree_quota,
      (unsigned long long)c.gathering_failed_retirements,
      (unsigned long long)c.slack_valve_flushes,
      (unsigned long long)c.slack_install_flushes);
  fflush(stdout);
}

struct CounterSnap {
  unsigned long long flush, rebuilds, declined, gathering, reports, valve, ts, reloc;
};

// what the R4-03 gathering probes judge: the retirement count, the declaration
//  still armed, and the backoff the identical-plan skip has reached.
struct GatherSnap {
  unsigned long long retires, reactivations, skipped, rebuilds, declined, overpred;
  unsigned long long readmissions;
  unsigned long long declared_for;
  unsigned backoff;
};

// A3b: how many times the best-effort unheld-raise check fired on this
//  barrier.  Reading it beats reading the log, which a test cannot do.
static unsigned long long unheld_reports(Barrier b)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  return impl->counters.unheld_raises_reported;
}

static GatherSnap gsnap(Barrier b)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  const BarrierImpl::BarrierCounters &c = impl->counters;
  GatherSnap g;
  g.retires = c.gathering_failed_retirements;
  g.reactivations = c.plan_reactivations;
  g.skipped = c.identical_plans_skipped;
  g.rebuilds = c.plan_rebuilds;
  g.declined = c.plan_rebuilds_declined;
  g.overpred = c.over_predict_declines;
  g.readmissions = c.bypass_readmissions;
  g.declared_for = impl->gather_declared_for;
  g.backoff = impl->gather_backoff;
  return g;
}

static CounterSnap snap(Barrier b)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  const BarrierImpl::BarrierCounters &c = impl->counters;
  return CounterSnap{c.flush_episodes,         c.plan_rebuilds,
                     c.plan_rebuilds_declined, c.gathering_declared,
                     c.reports_received,       c.owner_valve_flushes,
                     c.ts_arrivals_received,   c.reloc_arrivals_received};
}

////////////////////////////////////////////////////////////////////////
// generic arrival task

static std::atomic<unsigned long long> my_ts{0};

struct ArrArgs {
  Barrier b;
  int count;
  int use_ts;
  int alter;
  int give_to;
  Event pre;
};

struct SetTs {
  unsigned long long ts;
};

static void alterset_task(const void *data, size_t, const void *, size_t, Processor)
{
  my_ts.store(static_cast<const SetTs *>(data)->ts);
}

static void arr_task(const void *data, size_t, const void *, size_t, Processor)
{
  const ArrArgs &a = *static_cast<const ArrArgs *>(data);
  Barrier h = a.b;
  if(a.alter != 0) {
    Barrier r = h.alter_arrival_count(a.alter);
    // THE ALTERER KEEPS THE HANDLE EVEN WHEN IT HANDS ONE OVER.
    //  alter_arrival_count returns the handle TO THE CALLER, and a raise
    //  obliges the caller to make its reserved arrival ON IT - so dropping it
    //  here left the alterer unable to satisfy event.h at all, and every
    //  caller that gave a handle away then arrived on a plain one instead.
    //  Handing a copy to another rank is a separate act and does not consume
    //  it.  This one helper is why four of the probes flagged in round 7 were
    //  exercising illegal programs: the conforming shape could not be written.
    my_ts.store(r.timestamp);
    if(a.give_to >= 0) {
      SetTs st{(unsigned long long)r.timestamp};
      cpu(a.give_to).spawn(ALTERSET, &st, sizeof(st)).wait();
    }
  }
  if(a.use_ts) {
    h.timestamp = (Barrier::timestamp_t)my_ts.load();
  }
  for(int i = 0; i < a.count; i++) {
    h.arrive(1, a.pre);
  }
}

static void arrive_on(int rank, Barrier bg, int count, int use_ts = 0, int alter = 0,
                      int give_to = -1, Event pre = Event::NO_EVENT)
{
  ArrArgs a{bg, count, use_ts, alter, give_to, pre};
  cpu(rank).spawn(ARR, &a, sizeof(a)).wait();
}

struct PlanInfo {
  // 'quota' is int64_t on ArrivalPlan since S4 - an owner's own quota is not
  //  bounded by the wire's u32.  Narrowing it here would hide exactly the
  //  case S4 exists for.
  int rank, inplan, parent;
  int64_t quota;
};
static PlanInfo plan_info[128];

static void planset_task(const void *data, size_t, const void *, size_t, Processor)
{
  const PlanInfo &pi = *static_cast<const PlanInfo *>(data);
  plan_info[pi.rank] = pi;
}

static void planq_task(const void *data, size_t, const void *, size_t, Processor)
{
  Barrier b = *static_cast<const Barrier *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  PlanInfo pi;
  {
    AutoLock<> lock(impl->mutex);
    pi.rank = Network::my_node_id;
    pi.inplan = impl->cur_plan.inplan;
    pi.quota = impl->cur_plan.quota;
    pi.parent = impl->cur_plan.parent;
  }
  cpu(0).spawn(PLANSET, &pi, sizeof(pi)).wait();
}

static void query_plans(Barrier b, int N, const char *tag)
{
  for(int r = 1; r < N; r++) {
    cpu(r).spawn(PLANQ, &b, sizeof(b)).wait();
  }
  printf("%s: plan at gen %u:", tag, unsigned(ID(b).barrier_generation()));
  for(int r = 1; r < N; r++) {
    printf(" %d(%s,parent=%d,q=%d)", r, plan_info[r].inplan ? "in" : "out",
           plan_info[r].parent, plan_info[r].quota);
  }
  printf("\n");
  fflush(stdout);
}

////////////////////////////////////////////////////////////////////////
// white-box delivery machinery (gateswb, ownerchain, gatewin)
//
// A 'Step' is one message delivered to the owner, or one action of the
//  owner's own program.  'needed' marks the steps the generation cannot
//  complete without: every alteration, every report/arrival that carries the
//  final value of its stream.  The generation must trigger exactly at the
//  last needed step and not one step before it.

enum StepKind
{
  S_ALTER,   // handle_remote_alter
  S_TS,      // handle_remote_ts_arrival
  S_REPORT,  // handle_remote_report
  S_OWN_ARR, // owner arrives (count 1) on a handle
  S_OWN_ALT, // owner alters on a handle (stores the result in slot 'slot')
};

struct Step {
  StepKind kind;
  NodeID from;
  int gen;
  int64_t val;
  int delta;
  Barrier::timestamp_t ts, a2, a3; // alter: ts, prev, anc; ts arrival: ts, local_ts
  int slot;                        // S_OWN_*: handle slot to use / fill
  int needed;
  const char *name;
};

static TimeLimit no_limit(void) { return TimeLimit(); }

struct WbCtx {
  Barrier b;
  BarrierImpl *impl;
  Barrier slots[8];
};

static void deliver(WbCtx &c, const Step &s)
{
  switch(s.kind) {
  case S_ALTER:
    c.impl->handle_remote_alter(s.from, s.gen, s.delta, s.ts, s.a2, s.a3, no_limit());
    break;
  case S_TS:
    c.impl->handle_remote_ts_arrival(s.from, s.gen, s.val, s.ts, s.a2, false, no_limit());
    break;
  case S_REPORT:
    c.impl->handle_remote_report(s.from, s.gen, s.val, true, false, nullptr, 0,
                                 no_limit());
    break;
  case S_OWN_ARR:
  {
    Barrier h = (s.slot >= 0) ? c.slots[s.slot] : at_gen(c.b, s.gen);
    h.arrive(1);
    break;
  }
  case S_OWN_ALT:
  {
    Barrier h = (s.val >= 0) ? c.slots[s.val] : with_ts(at_gen(c.b, s.gen), s.a3);
    c.slots[s.slot] = h.alter_arrival_count(s.delta);
    break;
  }
  }
}

static bool gen_done(WbCtx &c, int gen)
{
  return c.impl->generation.load() >= EventImpl::gen_t(gen);
}

// run one delivery order; returns false (after printing) on a violation
static bool run_order(const std::vector<Step> &steps, unsigned base, int check_gen,
                      int64_t expect_final, const char *tag, int iter)
{
  WbCtx c;
  c.b = Barrier::create_barrier(base);
  c.impl = get_runtime()->get_barrier_impl(c.b);
  int last_needed = -1;
  for(size_t i = 0; i < steps.size(); i++) {
    if(steps[i].needed) {
      last_needed = i;
    }
  }
  for(size_t i = 0; i < steps.size(); i++) {
    deliver(c, steps[i]);
    const bool done = gen_done(c, check_gen);
    const bool should = (int(i) >= last_needed);
    if(done != should) {
      printf("%s: iter %d VIOLATION after step %zu (%s): triggered=%d, expected %d\n",
             tag, iter, i, steps[i].name, int(done), int(should));
      printf("%s: order:", tag);
      for(size_t j = 0; j < steps.size(); j++) {
        printf(" %s%s", steps[j].name, steps[j].needed ? "" : "(stale)");
      }
      printf("\n");
      dump_state(at_gen(c.b, check_gen), "WB");
      fflush(stdout);
      return false;
    }
  }
  {
    AutoLock<> lock(c.impl->mutex);
    if(!c.impl->held_alters.empty()) {
      printf("%s: iter %d VIOLATION: %zu alterations still held\n", tag, iter,
             c.impl->held_alters.size());
      return false;
    }
    if((expect_final > 0) &&
       (c.impl->expected_locked(c.impl->generation.load() + 1) != expect_final)) {
      printf("%s: iter %d VIOLATION: expected(next)=%lld, want %lld\n", tag, iter,
             (long long)c.impl->expected_locked(c.impl->generation.load() + 1),
             (long long)expect_final);
      return false;
    }
  }
  return true;
}

static Step alter_msg(NodeID from, int delta, Barrier::timestamp_t ts,
                      Barrier::timestamp_t prev, Barrier::timestamp_t anc,
                      const char *name, int gen = 1)
{
  Step s{};
  s.kind = S_ALTER;
  s.from = from;
  s.gen = gen;
  s.delta = delta;
  s.ts = ts;
  s.a2 = prev;
  s.a3 = anc;
  s.needed = 1;
  s.name = name;
  return s;
}

static Step ts_msg(NodeID from, int64_t val, Barrier::timestamp_t ts,
                   Barrier::timestamp_t local_ts, int needed, const char *name,
                   int gen = 1)
{
  Step s{};
  s.kind = S_TS;
  s.from = from;
  s.gen = gen;
  s.val = val;
  s.ts = ts;
  s.a2 = local_ts;
  s.needed = needed;
  s.name = name;
  return s;
}

static Step report_msg(NodeID from, int64_t val, int needed, const char *name,
                       int gen = 1)
{
  Step s{};
  s.kind = S_REPORT;
  s.from = from;
  s.gen = gen;
  s.val = val;
  s.needed = needed;
  s.name = name;
  return s;
}

static Step own_arr(int slot, const char *name, int gen = 1)
{
  Step s{};
  s.kind = S_OWN_ARR;
  s.gen = gen;
  s.slot = slot;
  s.needed = 1;
  s.name = name;
  return s;
}

////////////////////////////////////////////////////////////////////////
// gateswb (idea 1)

static void run_gateswb(void)
{
  const Barrier::timestamp_t TA = (Barrier::timestamp_t(1) << 48) + 11;
  const Barrier::timestamp_t TB = (Barrier::timestamp_t(2) << 48) + 22;
  const Barrier::timestamp_t TC = (Barrier::timestamp_t(3) << 48) + 33;
  const Barrier::timestamp_t T1 = (Barrier::timestamp_t(1) << 48) + 41;
  const Barrier::timestamp_t T2 = (Barrier::timestamp_t(1) << 48) + 42;
  std::vector<Step> steps;
  unsigned base = 0;
  int64_t final_expected = 0;
  if(variant == 0) {
    // base 4: owner, A=1, B=2, C=3 owe one each.  A and B alter +2 each while
    //  holding their own arrival; C makes both alterations' added arrivals.
    base = 4;
    final_expected = 8;
    steps.push_back(alter_msg(1, 2, TA, 0, 0, "altA"));
    steps.push_back(alter_msg(2, 2, TB, 0, 0, "altB"));
    steps.push_back(ts_msg(1, 1, 0, TA, 1, "rsvA"));
    steps.push_back(ts_msg(2, 1, 0, TB, 1, "rsvB"));
    steps.push_back(ts_msg(3, 1, TA, 0, 0, "cA1"));
    steps.push_back(ts_msg(3, 2, TA, 0, 1, "cA2"));
    steps.push_back(ts_msg(3, 1, TB, 0, 0, "cB1"));
    steps.push_back(ts_msg(3, 2, TB, 0, 1, "cB2"));
    steps.push_back(report_msg(3, 1, 1, "cBase"));
    steps.push_back(own_arr(-1, "own"));
  } else if(variant == 1) {
    // base 5: owner 1, node 1 three, node 2 one.  Node 1 alters T1 (+1), then
    //  T2 (+1, chained on T1); its five arrivals land on four streams.
    base = 5;
    final_expected = 7;
    steps.push_back(alter_msg(1, 1, T1, 0, 0, "altT1"));
    steps.push_back(alter_msg(1, 1, T2, T1, 0, "altT2"));
    steps.push_back(ts_msg(1, 1, 0, T1, 1, "s0_T1"));
    steps.push_back(ts_msg(1, 1, T1, T2, 1, "sT1_T2"));
    steps.push_back(ts_msg(1, 1, T2, T2, 1, "sT2_T2"));
    steps.push_back(ts_msg(1, 1, 0, T2, 0, "s0_T2v1"));
    steps.push_back(ts_msg(1, 2, 0, T2, 1, "s0_T2v2"));
    steps.push_back(report_msg(2, 1, 1, "n2Base"));
    steps.push_back(own_arr(-1, "own"));
  } else {
    // variant 0, and C alters +1 on A's handle before making any arrival, so
    //  its floor is TC and every one of its streams carries two components
    base = 4;
    final_expected = 9;
    steps.push_back(alter_msg(1, 2, TA, 0, 0, "altA"));
    steps.push_back(alter_msg(2, 2, TB, 0, 0, "altB"));
    steps.push_back(alter_msg(3, 1, TC, 0, TA, "altC"));
    steps.push_back(ts_msg(1, 1, 0, TA, 1, "rsvA"));
    steps.push_back(ts_msg(2, 1, 0, TB, 1, "rsvB"));
    steps.push_back(ts_msg(3, 1, 0, TC, 0, "c0v1"));
    steps.push_back(ts_msg(3, 2, 0, TC, 1, "c0v2"));
    steps.push_back(ts_msg(3, 1, TA, TC, 0, "cAv1"));
    steps.push_back(ts_msg(3, 2, TA, TC, 1, "cAv2"));
    steps.push_back(ts_msg(3, 1, TB, TC, 0, "cBv1"));
    steps.push_back(ts_msg(3, 2, TB, TC, 1, "cBv2"));
    steps.push_back(own_arr(-1, "own"));
  }
  std::mt19937 rng(opt_seed + variant);
  int ok = 0;
  for(int it = 0; it < opt_iters; it++) {
    std::vector<Step> order = steps;
    std::shuffle(order.begin(), order.end(), rng);
    if(!run_order(order, base, 1, final_expected, "gateswb", it)) {
      exit(5);
    }
    ok++;
  }
  printf("gateswb: variant=%d %d of %d random delivery orders correct\n", variant, ok,
         opt_iters);
}

////////////////////////////////////////////////////////////////////////
// ownerchain (idea 7)

static void run_ownerchain(void)
{
  // ranks: owner 0, A 1, B 2.  Base 4: owner 2, A 1, B 1.
  const Barrier::timestamp_t TA = (Barrier::timestamp_t(1) << 48) + 101;
  const Barrier::timestamp_t TB = (Barrier::timestamp_t(2) << 48) + 202;
  // the owner's program: O1 alter (slot 0) on the plain handle (variant 0) or on
  //  a handle from B's alteration (variant 1); O2 alter on A's handle (slot 1);
  //  O3 alter on O2's result (slot 2); O4..O8 five arrivals on slot 2.
  std::vector<Step> local;
  if(variant == 2) {
    // O1: +1 on the plain handle (the owner keeps its two base arrivals and
    //  owes one more); O2: -1 on A's handle, cancelling the arrival A's +1
    //  added - a decrement chained onto the alteration whose arrival it
    //  cancels; O3..O5: the owner's three arrivals on O2's result.
    Step s{};
    s.kind = S_OWN_ALT;
    s.gen = 1;
    s.slot = 0;
    s.val = -1;
    s.delta = 1;
    s.needed = 1;
    s.name = "O1";
    local.push_back(s);
    Step s2{};
    s2.kind = S_OWN_ALT;
    s2.gen = 1;
    s2.slot = 1;
    s2.val = -1;
    s2.delta = -1;
    s2.a3 = TA;
    s2.needed = 1;
    s2.name = "O2neg";
    local.push_back(s2);
    for(int i = 0; i < 3; i++) {
      local.push_back(own_arr(1, "Oarr"));
    }
  } else {
    Step s{};
    s.kind = S_OWN_ALT;
    s.gen = 1;
    s.slot = 0;
    s.val = -1;
    s.delta = 1;
    s.a3 = (variant == 1) ? TB : 0; // plain handle, or one from B's alteration
    s.needed = 1;
    s.name = "O1";
    local.push_back(s);
    Step s2{};
    s2.kind = S_OWN_ALT;
    s2.gen = 1;
    s2.slot = 1;
    s2.val = -1;
    s2.delta = 1;
    s2.a3 = TA;
    s2.needed = 1;
    s2.name = "O2";
    local.push_back(s2);
    Step s3{};
    s3.kind = S_OWN_ALT;
    s3.gen = 1;
    s3.slot = 2;
    s3.val = 1; // on O2's result
    s3.delta = 1;
    s3.a3 = 0;
    s3.needed = 1;
    s3.name = "O3";
    local.push_back(s3);
    for(int i = 0; i < 5; i++) {
      local.push_back(own_arr(2, "Oarr"));
    }
  }
  std::vector<Step> remote;
  remote.push_back(alter_msg(1, 1, TA, 0, 0, "MA"));
  if(variant == 2) {
    remote.push_back(ts_msg(1, 1, 0, TA, 1, "rA")); // A's reserve only
  } else {
    remote.push_back(ts_msg(1, 1, 0, TA, 0, "rA1"));
    remote.push_back(ts_msg(1, 2, 0, TA, 1, "rA2"));
  }
  if(variant == 1) {
    remote.push_back(alter_msg(2, 1, TB, 0, 0, "MB"));
    remote.push_back(ts_msg(2, 2, 0, TB, 1, "rB"));
  } else {
    remote.push_back(report_msg(2, 1, 1, "rB"));
  }
  const unsigned base = 4;
  const int64_t final_expected = (variant == 1) ? 9 : ((variant == 2) ? 5 : 8);
  // every interleaving: choose positions for the remote messages (in every
  //  relative order) among local.size() + remote.size() slots
  const size_t L = local.size(), R = remote.size(), T = L + R;
  std::vector<int> perm(R);
  for(size_t i = 0; i < R; i++) {
    perm[i] = i;
  }
  int orders = 0, iter = 0;
  std::sort(perm.begin(), perm.end());
  do {
    // positions: a combination of R slots out of T
    std::vector<int> pos(T, 0);
    std::fill(pos.begin() + L, pos.end(), 1);
    do {
      std::vector<Step> order;
      size_t li = 0, ri = 0;
      for(size_t k = 0; k < T; k++) {
        if(pos[k]) {
          order.push_back(remote[perm[ri++]]);
        } else {
          order.push_back(local[li++]);
        }
      }
      if(!run_order(order, base, 1, final_expected, "ownerchain", iter)) {
        exit(5);
      }
      orders++;
      iter++;
    } while(std::next_permutation(pos.begin(), pos.end()));
  } while(std::next_permutation(perm.begin(), perm.end()));
  printf("ownerchain: variant=%d all %d interleavings correct\n", variant, orders);
}

////////////////////////////////////////////////////////////////////////
// gatewin (idea 22 b/d)

static void run_gatewin(void)
{
  // ranks: owner 0, A 1, B 2, C 3; base 4.  A alters +2 for gen 1 (persistent)
  //  and gives T to B and C.  Gen 1: B and C each make one gated arrival on T
  //  (first use); gen 2: their arrivals on T are above the window and go
  //  through the tree, so gen 2's ungated count (owner 1 + B 2 + C 2 = 5)
  //  exceeds expected(2) = 4 until T lands.
  const Barrier::timestamp_t T = (Barrier::timestamp_t(1) << 48) + 301;
  std::vector<Step> steps;
  // gen 2 first, all of the ungated part, before anything else
  std::vector<Step> g2;
  g2.push_back(report_msg(2, 2, 1, "B2", 2));
  g2.push_back(report_msg(3, 2, 1, "C2", 2));
  g2.push_back(own_arr(-1, "own2", 2));
  std::vector<Step> rest;
  rest.push_back(ts_msg(1, 1, 0, T, 1, "rsvA2", 2));
  rest.push_back(alter_msg(1, 2, T, 0, 0, "altA"));
  rest.push_back(ts_msg(1, 1, 0, T, 1, "rsvA1"));
  rest.push_back(ts_msg(2, 1, T, 0, 1, "B1T"));
  rest.push_back(ts_msg(3, 1, T, 0, 1, "C1T"));
  rest.push_back(report_msg(2, 1, 1, "B1"));
  rest.push_back(report_msg(3, 1, 1, "C1"));
  rest.push_back(own_arr(-1, "own1", 1));
  std::mt19937 rng(opt_seed);
  int ok = 0;
  for(int it = 0; it < opt_iters; it++) {
    std::vector<Step> order = g2;
    std::vector<Step> r = rest;
    std::shuffle(r.begin(), r.end(), rng);
    order.insert(order.end(), r.begin(), r.end());
    // gen 1 triggers at the last gen-1-needed step; gen 2 at the last step overall
    WbCtx c;
    c.b = Barrier::create_barrier(4);
    c.impl = get_runtime()->get_barrier_impl(c.b);
    int last1 = -1;
    for(size_t i = 0; i < order.size(); i++) {
      if((order[i].gen == 1) || (order[i].kind == S_ALTER)) {
        last1 = i;
      }
    }
    for(size_t i = 0; i < order.size(); i++) {
      deliver(c, order[i]);
      const bool d1 = gen_done(c, 1), d2 = gen_done(c, 2);
      const bool s1 = (int(i) >= last1), s2 = (i + 1 == order.size());
      if((d1 != s1) || (d2 != s2)) {
        printf(
            "gatewin: iter %d VIOLATION after %s: gen1=%d (want %d) gen2=%d (want %d)\n",
            it, order[i].name, int(d1), int(s1), int(d2), int(s2));
        dump_state(at_gen(c.b, 2), "WB");
        exit(5);
      }
    }
    ok++;
  }
  printf("gatewin: %d of %d orders correct (gen 2 over its pre-alteration count first)\n",
         ok, opt_iters);
}

////////////////////////////////////////////////////////////////////////
// gatephase (idea 22 a/c), public API

struct GpArgs {
  Barrier b;
  int step;
};

static void gp_task(const void *data, size_t, const void *, size_t, Processor)
{
  const GpArgs &a = *static_cast<const GpArgs *>(data);
  Barrier h = a.b;
  if(a.step != 2) {
    h.timestamp = (Barrier::timestamp_t)my_ts.load();
  }
  if(a.step == 0) {
    // B: back from gen 5 to gen 1 on the handle A gave it, and arrive there
    for(int i = 0; i < 4; i++) {
      h = h.get_previous_phase();
    }
    h.arrive(1);
  } else {
    h.arrive(1);
  }
}

static void run_gatephase(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 10;
  Barrier b = Barrier::create_barrier(N);
  if(variant == 0) {
    // A = rank N-1 alters gen 5 (+1) while gen 1 is open and gives the handle
    //  to B = rank 1.  B makes its gen-1 base arrival on that handle (via
    //  get_previous_phase) and, from gen 5 on, the added arrival on it too.
    const int A = N - 1, B = 1;
    arrive_on(A, at_gen(b, 5), 0, 0, 1, B); // alter only; handle to B
    for(int g = 1; g <= G; g++) {
      Barrier bg = at_gen(b, g);
      for(int r = 0; r < N; r++) {
        if((r == B) && (g == 1)) {
          GpArgs a{at_gen(b, 5), 0};
          cpu(B).spawn(GP_TASK, &a, sizeof(a)).wait();
          continue;
        }
        arrive_on(r, bg, 1);
      }
      if(g >= 5) {
        // step 1 stamps the alteration's timestamp; step 2 does not.  The
        //  handle belongs to gen 5, so only gen 5 may carry it - the raise is
        //  persistent, so B still owes the extra arrival later, but on a plain
        //  handle.
        GpArgs a{bg, (g == 5) ? 1 : 2};
        cpu(B).spawn(GP_TASK, &a, sizeof(a)).wait();
      }
      if(!watch(bg, "gatephase")) {
        exit(3);
      }
    }
  } else {
    // A = rank N-1 alters gen 5 (T1), arrives at gen 5 once, then alters gen
    //  1 (T2, chained on T1) and arrives at gen 5 again.  Persistent counts:
    //  gens 1-4 N+1 (T2), gens 5+ N+2.  A makes all of the extra arrivals.
    const int A = N - 1;
    arrive_on(A, at_gen(b, 5), 1, 1, 1); // T1, then one arrival ON T1's handle
    arrive_on(A, b, 0, 0, 1);            // T2 for gen 1
    arrive_on(A, at_gen(b, 5), 2);       // two more at gen 5 (floor T2)
    for(int g = 1; g <= G; g++) {
      Barrier bg = at_gen(b, g);
      for(int r = 0; r < N; r++) {
        int c = 1;
        if(r == A) {
          c = (g < 5) ? 2 : ((g == 5) ? 0 : 3);
        }
        if(c > 0) {
          arrive_on(r, bg, c);
        }
      }
      if(!watch(bg, "gatephase")) {
        exit(3);
      }
    }
  }
  printf("gatephase: variant=%d all %d generations triggered\n", variant, G);
}

////////////////////////////////////////////////////////////////////////
// bigcount (idea 12)

struct BigArgs {
  Barrier b;
  int what;
  UserEvent e;
  // the handle a raise returned, handed across so the arrivals that raise
  //  ADDED can be made on it.  NO_BARRIER when the variant has no raise.
  Barrier h;
};

static UserEvent big_held;

struct OvArgs {
  Barrier b;
  unsigned long long count;
};

// ARRIVE A COUNT WIDER THAN AN int.  arrive_on() takes 'int count', so it
//  cannot express the >= 2^32 this probe needs; 'bigcount' has its own task
//  for the same reason.
static void ov_arrive(const void *data, size_t, const void *, size_t, Processor)
{
  const OvArgs &a = *static_cast<const OvArgs *>(data);
  unsigned long long left = a.count;
  while(left > 0) {
    const unsigned chunk =
        (left > (unsigned long long)UINT_MAX) ? UINT_MAX : (unsigned)left;
    a.b.arrive(chunk);
    left -= chunk;
  }
}

static void big_r1(const void *data, size_t, const void *, size_t, Processor)
{
  const BigArgs &a = *static_cast<const BigArgs *>(data);
  switch(a.what) {
  case 0:
    // THREE INT_MAX ARRIVALS, BUT NOT ALL ON THE SAME HANDLE.  Two of them are
    //  this rank's own share of the base count and go through the tree on the
    //  plain handle.  The THIRD is the arrival the owner's +INT_MAX raise
    //  added, and event.h requires the arrivals a raise adds to be made on the
    //  handle that raise returned, or one descended from it - which is why the
    //  owner hands it over here.  All three used to go on the plain handle,
    //  so the probe was exercising a program the contract forbids.
    for(int i = 0; i < 2; i++) {
      a.b.arrive(INT_MAX); // this rank's own share
    }
    a.h.arrive(INT_MAX); // the arrivals the raise added
    break;
  case 1: // two: stays within UINT32_MAX
    for(int i = 0; i < 2; i++) {
      a.b.arrive(INT_MAX);
    }
    break;
  case 2: // count above INT_MAX, then the rest
    a.b.arrive(0x80000001u);
    a.b.arrive(UINT_MAX - 0x80000001u);
    break;
  case 4: // deferred zero-count arrival on an event made HERE (no relocation)
    big_held = UserEvent::create_user_event();
    a.b.arrive(0, big_held);
    a.b.arrive(1);
    break;
  case 40: // release it
    big_held.trigger();
    break;
  }
}

static void run_bigcount(void)
{
  const int v = variant;
  if((v == 0) || (v == 1)) {
    // base UINT_MAX: the owner owes 1, rank 1 owes the rest.  The owner alters
    //  +INT_MAX for gen 1 while holding its own arrival.
    Barrier b = Barrier::create_barrier(UINT_MAX);
    Barrier h = b.alter_arrival_count(INT_MAX);
    BigArgs a{b, v, UserEvent(), h};
    cpu(1).spawn(BIG_R1, &a, sizeof(a)).wait();
    if(v == 1) {
      // the owner makes the extra INT_MAX on its returned handle (bypass)
      h.arrive(INT_MAX);
    }
    h.arrive(1);
    if(!watch(b, "bigcount", 20)) {
      exit(3);
    }
    printf("bigcount: variant=%d gen 1 triggered (expected %lld)\n", v,
           (long long)UINT_MAX + INT_MAX);
  } else if((v == 2) || (v == 3)) {
    Barrier b = Barrier::create_barrier(UINT_MAX);
    if(v == 2) {
      BigArgs a{b, 2, UserEvent(), Barrier::NO_BARRIER};
      cpu(1).spawn(BIG_R1, &a, sizeof(a)).wait();
    } else {
      b.arrive(0x80000001u);
      b.arrive(UINT_MAX - 0x80000001u);
    }
    if(!watch(b, "bigcount", 10)) {
      dump_state(b, "OWNER");
      exit(3);
    }
    printf("bigcount: variant=%d gen 1 triggered\n", v);
  } else if((v == 4) || (v == 5)) {
    Barrier b = Barrier::create_barrier(2);
    if(v == 4) {
      BigArgs a{b, 4, UserEvent(), Barrier::NO_BARRIER};
      cpu(1).spawn(BIG_R1, &a, sizeof(a)).wait();
      b.arrive(1);
      if(!watch(b, "bigcount")) {
        exit(3);
      }
      printf("bigcount: variant=4 gen 1 triggered; releasing the zero-count arrival\n");
      fflush(stdout);
      BigArgs r{b, 40, UserEvent()};
      cpu(1).spawn(BIG_R1, &r, sizeof(r)).wait();
    } else {
      UserEvent ev = UserEvent::create_user_event();
      b.arrive(0, ev);
      b.arrive(2);
      if(!watch(b, "bigcount")) {
        exit(3);
      }
      printf("bigcount: variant=5 gen 1 triggered; releasing the zero-count arrival\n");
      fflush(stdout);
      ev.trigger();
    }
    usleep(500000);
    printf("bigcount: variant=%d survived the late zero-count arrival\n", v);
  } else if(v == 6) {
    // A ZERO BASE COUNT IS ILLEGAL, and this variant used to assert that
    //  create_barrier(0) followed by alter(+2) triggers.  It never did: it
    //  aborted in every build on the base-count assert.  It now says what it
    //  is - a refusal probe - and passes by dying.
    printf("bigcount: variant=6 create_barrier(0) must be refused\n");
    fflush(stdout);
    Barrier b = Barrier::create_barrier(0);
    (void)b;
    printf("bigcount: FAIL - a barrier with a zero arrival count was created\n");
    fflush(stdout);
    exit(5);
  }
}

////////////////////////////////////////////////////////////////////////
// poisoncap (idea 28)

struct PcArgs {
  Barrier b;
  int gens;
  int poison_here;
};

static void pc_arrive(const void *data, size_t, const void *, size_t, Processor)
{
  const PcArgs &a = *static_cast<const PcArgs *>(data);
  Barrier bg = a.b;
  for(int g = 1; g <= a.gens; g++) {
    if(a.poison_here) {
      UserEvent e = UserEvent::create_user_event();
      e.cancel();
      bg.arrive(1, e);
    } else {
      bg.arrive(1);
    }
    bool p = false;
    bg.wait_faultaware(p);
    printf("poisoncap: rank %d gen %d poisoned=%d\n", Network::my_node_id, g, int(p));
    fflush(stdout);
    bg = bg.advance_barrier();
  }
}

static void pc_late(const void *data, size_t, const void *, size_t, Processor)
{
  const PcArgs &a = *static_cast<const PcArgs *>(data);
  Barrier bg = at_gen(a.b, a.gens);
  bool p = false;
  bg.wait_faultaware(p);
  int npois = 0;
  Barrier h = a.b;
  for(int g = 1; g <= a.gens; g++) {
    bool q = false;
    bool t = h.has_triggered_faultaware(q);
    npois += (t && q) ? 1 : 0;
    h = h.advance_barrier();
  }
  printf("poisoncap: late subscriber rank %d sees %d poisoned of %d\n",
         Network::my_node_id, npois, a.gens);
  fflush(stdout);
}

static void run_poisoncap(void)
{
  // DERIVED FROM THE LIMIT, never a literal.  The cap is a build-time setting
  //  (-DREALM_BARRIER_POISON_LIMIT), and a probe that hardcodes 16 is only
  //  correct for the default build: at a smaller cap it sails past the limit
  //  and aborts for a reason that has nothing to do with what it tests, while
  //  at a larger one it stops short and tests nothing at all.
  //
  //  Default is the LAST ACCEPTED count, because a regression test's default
  //  has to be the passing one.  '-gens 0' asks for the OVERFLOW case, which
  //  aborts by design - spelled that way so no caller has to know the number
  //  either.
  const int LIMIT = BarrierImpl::POISONED_GENERATION_LIMIT;
  //  opt_gens defaults to -1 (no flag): that is the PASSING case, G = LIMIT.
  //  '-gens 0' is the overflow case, G = LIMIT + 1.
  const int G = (opt_gens > 0) ? opt_gens : ((opt_gens == 0) ? (LIMIT + 1) : LIMIT);
  Barrier b = Barrier::create_barrier(2);
  PcArgs r1{b, G, (variant != 1) ? 1 : 0};
  Event e1 = cpu(1).spawn(PC_ARRIVE, &r1, sizeof(r1));
  PcArgs r0{b, G, (variant == 1) ? 1 : 0};
  pc_arrive(&r0, sizeof(r0), nullptr, 0, Processor::NO_PROC);
  e1.wait();
  if(variant == 2) {
    // R6-06: THIS VARIANT NEEDS A THIRD RANK.  The late subscriber has to be a
    //  rank that did not arrive, and at two ranks both of them do.  min_ranks
    //  is declared per MODE, and variants 0 and 1 are honest at two, so this
    //  variant declares its own need rather than aborting on a cpu(2) that is
    //  not there.
    if(num_ranks() < 3) {
      printf("poisoncap: variant=2 needs >=3 ranks for a late subscriber,"
             " have %d\n",
             num_ranks());
      fflush(stdout);
      exit(77);
    }
    PcArgs l{b, G, 0};
    cpu(2).spawn(PC_LATE, &l, sizeof(l)).wait();
  }
  printf("poisoncap: variant=%d all %d generations triggered\n", variant, G);
}

////////////////////////////////////////////////////////////////////////
// selfchain (idea 29)

struct ScArgs {
  Barrier b;
  int from, to;
  int count;
  int use_ts;
};

static void sc_issue(const void *data, size_t, const void *, size_t, Processor)
{
  const ScArgs &a = *static_cast<const ScArgs *>(data);
  Barrier bg = at_gen(a.b, a.from);
  for(int g = a.from; g <= a.to; g++) {
    Barrier h = bg;
    // A TIMESTAMP BELONGS TO ONE GENERATION, so it goes on the handle for the
    //  generation the alteration named and nowhere else.  This used to stamp
    //  the same timestamp onto every generation in the loop, which event.h
    //  forbids: carrying one forward keeps its node out of the arrival tree
    //  for generations that never needed it, and the probe was then measuring
    //  a shape no legal program can produce.
    if(a.use_ts && (g == a.from)) {
      h.timestamp = (Barrier::timestamp_t)my_ts.load();
    }
    Event pre = (g >= 2) ? Event(bg.get_previous_phase()) : Event::NO_EVENT;
    for(int i = 0; i < a.count; i++) {
      h.arrive(1, pre);
    }
    bg = bg.advance_barrier();
  }
}

static void run_selfchain(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 64;
  Barrier b = Barrier::create_barrier(N);
  const int A = N - 1;
  if(variant >= 2) {
    // A alters +1 for gen 1 while holding its own arrival
    arrive_on(A, b, 0, 0, 1, (variant == 3) ? 1 : -1);
  }
  auto count_of = [&](int r) {
    if((variant == 2) && (r == A)) {
      return 2;
    }
    if((variant == 3) && (r == 1)) {
      return 1; // plus one on the handle, issued separately
    }
    return 1;
  };
  auto issue = [&](int from, int to, bool waitdone) {
    std::vector<Event> evs;
    for(int r = 0; r < N; r++) {
      ScArgs a{b, from, to, count_of(r), ((variant == 2) && (r == A)) ? 1 : 0};
      evs.push_back(cpu(r).spawn(SC_ISSUE, &a, sizeof(a)));
      if(variant == 3 && r == 1) {
        ScArgs a2{b, from, to, 1, 1};
        evs.push_back(cpu(1).spawn(SC_ISSUE, &a2, sizeof(a2)));
      }
    }
    if(waitdone) {
      Event::merge_events(evs).wait();
    }
  };
  auto t0 = std::chrono::steady_clock::now();
  if(variant == 1) {
    for(int g = 1; g <= G; g++) {
      if(g >= 3) {
        if(!watch(at_gen(b, g - 2), "selfchain")) {
          exit(3);
        }
      }
      issue(g, g, true);
    }
  } else {
    issue(1, G, true);
  }
  if(!watch(at_gen(b, G), "selfchain", 60)) {
    exit(3);
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("selfchain: variant=%d all %d generations triggered in %.3f s\n", variant, G,
         secs);
  print_owner_counters(b, "selfchain");
  query_plans(at_gen(b, G), N, "selfchain");
}

////////////////////////////////////////////////////////////////////////
// gatherconv (idea 30)

struct GcArgs {
  Barrier b;
  int count;
  int wait;
};

static void gc_waitarr(const void *data, size_t, const void *, size_t, Processor)
{
  const GcArgs &a = *static_cast<const GcArgs *>(data);
  if(a.count > 0) {
    a.b.arrive(a.count);
  }
  if(a.wait) {
    a.b.wait();
  }
}

static void run_gatherconv(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 200;
  const int L = opt_lead;
  const int S = 20;
  // variant 2: the control - every rank waits
  const int half = (variant == 2) ? N : (N / 2);
  Barrier b = Barrier::create_barrier(N);
  const int from = (variant == 0) ? (half + 1) : 1;
  const int to = (variant == 0) ? (half + 2) : 2;
  auto count_of = [&](int r, int g) {
    if(g >= S) {
      if(r == from) {
        return 0;
      }
      if(r == to) {
        return 2;
      }
    }
    return 1;
  };
  std::vector<Event> prev(N, Event::NO_EVENT);
  auto launch = [&](int r, int g) {
    if((g < 1) || (g > G)) {
      return;
    }
    if(r == 0) {
      const int c0 = count_of(0, g);
      if(c0 > 0) {
        at_gen(b, g).arrive(c0); // the owner: inline, TOP watches the trigger
      }
      return;
    }
    GcArgs a{at_gen(b, g), count_of(r, g), (r < half) ? 1 : 0};
    // the arrival-only ranks' tasks are chained so they arrive in order
    prev[r] =
        wcpu(r).spawn(GC_WAITARR, &a, sizeof(a), (r < half) ? Event::NO_EVENT : prev[r]);
  };
  for(int r = half; r < N; r++) {
    for(int g = 1; g <= L; g++) {
      launch(r, g);
    }
  }
  CounterSnap at_s{};
  for(int g = 1; g <= G; g++) {
    for(int r = 0; r < half; r++) {
      launch(r, g);
    }
    for(int r = half; r < N; r++) {
      launch(r, g + L);
    }
    if(!watch(at_gen(b, g), "gatherconv", 30)) {
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  CounterSnap end = snap(b);
  printf("gatherconv: variant=%d lead=%d gens %d..%d: flush_episodes=%llu rebuilds=%llu "
         "declined=%llu gathering=%llu reports=%llu valve=%llu (per gen: flush %.2f, "
         "reports %.2f)\n",
         variant, L, S, G, end.flush - at_s.flush, end.rebuilds - at_s.rebuilds,
         end.declined - at_s.declined, end.gathering - at_s.gathering,
         end.reports - at_s.reports, end.valve - at_s.valve,
         double(end.flush - at_s.flush) / (G - S),
         double(end.reports - at_s.reports) / (G - S));
  print_owner_counters(b, "gatherconv");
}

////////////////////////////////////////////////////////////////////////
// reclaimlead (idea 21)

struct RlArgs {
  Barrier b;
  int gen;
  int red;
};

static void rl_arr(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  at_gen(a.b, a.gen).arrive(1);
}

static void rl_counters(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  AutoLock<> lock(impl->mutex);
  const BarrierImpl::BarrierCounters &c = impl->counters;
  printf("reclaimlead: rank %d lead=%d red=%d retained=%zu wm=%u member=%d depart_K=%u "
         "reclaim_pulls=%llu departs_sent=%llu leave_rejoin=%llu churn_backoffs=%llu "
         "notifies=%llu redop=%d\n",
         Network::my_node_id, opt_lead, a.red, impl->generations.size(),
         unsigned(impl->generation.load()), int(impl->member), impl->depart_K,
         (unsigned long long)c.reclaim_pulls, (unsigned long long)c.departs_sent,
         (unsigned long long)c.leave_rejoin_cycles, (unsigned long long)c.churn_backoffs,
         (unsigned long long)c.notifies_received, int(impl->redop_id));
  fflush(stdout);
}

// R5-08 - A FIRST CONSULTATION IS NOT A REJOIN.  Judged on rank 1, which is the
//  node that owns these counters.
static void rl_firstwait(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  uint64_t rejoins = 0, backoffs = 0;
  unsigned k = 0;
  {
    AutoLock<> lock(impl->mutex);
    rejoins = impl->counters.leave_rejoin_cycles;
    backoffs = impl->counters.churn_backoffs;
    k = impl->depart_K;
  }
  printf("reclaimlead: firstwait judgement rank %d leave_rejoin=%llu churn_backoffs=%llu "
         "depart_K=%u\n",
         Network::my_node_id, (unsigned long long)rejoins, (unsigned long long)backoffs,
         k);
  fflush(stdout);
  if((rejoins != 0) || (backoffs != 0) || (k != BarrierImpl::DEPART_K_INITIAL)) {
    printf("reclaimlead: FAIL - a first wait() after bookkeeping pulls was judged as "
           "churn (leave_rejoin=%llu backoffs=%llu depart_K=%u)\n",
           (unsigned long long)rejoins, (unsigned long long)backoffs, k);
    fflush(stdout);
    exit(5);
  }
  printf("reclaimlead: PASS - first wait() not judged as churn\n");
  fflush(stdout);
}

static void run_reclaimlead(void)
{
  const int G = (opt_gens > 0) ? opt_gens : 2000;
  const int L = opt_lead;
  const int red = (variant == 1);
  int init = 0;
  Barrier b = red ? Barrier::create_barrier(2, REDOP_SUM, &init, sizeof(init))
                  : Barrier::create_barrier(2);
  Event waiter = Event::NO_EVENT;
  Event consult = Event::NO_EVENT;
  if(variant == 2) {
    RlArgs w{b, G / 2, 0};
    waiter = wcpu(1).spawn(RL_WAITER, &w, sizeof(w));
    usleep(100000); // registered before rank 1 runs ahead
  }
  Event chain = Event::NO_EVENT;
  for(int g = 1; g <= L && g <= G; g++) {
    RlArgs a{b, g, red};
    chain = cpu(1).spawn(RL_ARR, &a, sizeof(a), chain);
  }
  for(int g = 1; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    if(red) {
      int one = 1;
      bg.arrive(1, Event::NO_EVENT, &one, sizeof(one));
    } else {
      bg.arrive(1);
    }
    if(!watch(bg, "reclaimlead", 30)) {
      exit(3);
    }
    if(g + L <= G) {
      RlArgs a{b, g + L, red};
      chain = cpu(1).spawn(RL_ARR, &a, sizeof(a), chain);
    }
    // variant 3: once rank 1 has run ahead and been idle long enough to have
    //  DEPARTED, make its application consult the barrier again.  That is the
    //  consult_subscribe_locked rejoin - the one path left counting
    //  leave_rejoin_cycles for a node that asked to leave (R4-04 removed the
    //  reclaim pull from this accounting, which is why it needs its own probe).
    if((variant == 3) && (g == G / 2) && ((G / 2) + 20 <= G)) {
      RlArgs w{b, (G / 2) + 20, red};
      consult = wcpu(1).spawn(RL_WAITER, &w, sizeof(w));
    }
  }
  chain.wait();
  waiter.wait();
  consult.wait();
  // R5-08 variant 4: rank 1 has been ARRIVAL-ONLY throughout, so every
  //  departure it made was bookkeeping (B01's reclaim pull) and the application
  //  has never consulted.  Its FIRST wait() is therefore a first consultation,
  //  not a rejoin, and must not be judged as churn.
  if(variant == 4) {
    usleep(200000);
    RlArgs w{b, G, 0};
    cpu(1).spawn(RL_WAITER, &w, sizeof(w)).wait();
  }
  usleep(300000);
  RlArgs a{b, 0, red};
  cpu(1).spawn(RL_COUNTERS, &a, sizeof(a)).wait();
  printf("reclaimlead: variant=%d lead=%d all %d generations triggered\n", variant, L, G);
  if(variant == 4) {
    // the counters were just printed by RL_COUNTERS on rank 1; judge them there
    RlArgs j{b, 0, red};
    cpu(1).spawn(RL_FIRSTWAIT, &j, sizeof(j)).wait();
  }
}

////////////////////////////////////////////////////////////////////////
// poisonchurn (idea 4)

static std::mutex pch_mu;
static std::map<std::pair<int, int>, int> pch_seen; // (rank, gen) -> poisoned

struct PchArgs {
  Barrier b;
  int gen;
  int clean_count;
  int pre_count;
  int poison; // 0 none, 1 cancelled before arrive, 2 cancelled after
  int wait;
};

struct PchReport {
  int rank, gen, poisoned;
};

static void pch_report(const void *data, size_t, const void *, size_t, Processor)
{
  const PchReport &r = *static_cast<const PchReport *>(data);
  std::lock_guard<std::mutex> lk(pch_mu);
  pch_seen[std::make_pair(r.rank, r.gen)] = r.poisoned;
}

static void pch_arr(const void *data, size_t, const void *, size_t, Processor)
{
  const PchArgs &a = *static_cast<const PchArgs *>(data);
  for(int i = 0; i < a.pre_count; i++) {
    UserEvent e = UserEvent::create_user_event();
    if((a.poison == 1) && (i == 0)) {
      e.cancel();
      a.b.arrive(1, e);
    } else {
      a.b.arrive(1, e);
      if((a.poison == 2) && (i == 0)) {
        usleep(200);
        e.cancel();
      } else {
        e.trigger();
      }
    }
  }
  if(a.clean_count > 0) {
    a.b.arrive(a.clean_count);
  }
  if(a.wait) {
    bool p = false;
    a.b.wait_faultaware(p);
    PchReport r{Network::my_node_id, a.gen, int(p)};
    wcpu(0).spawn(PCH_REPORT, &r, sizeof(r)).wait();
  }
}

static void run_poisonchurn(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  Barrier b = Barrier::create_barrier(2 * N);
  std::set<int> pg;
  for(int g = 3; g <= G && pg.size() < 15; g += 3) {
    pg.insert(g);
  }
  std::vector<Event> all;
  for(int g = 1; g <= G; g++) {
    // the arrival pattern shifts every 10 generations: rank (g/10)%(N-1)+1
    //  gives one arrival to rank ((g/10)+1)%(N-1)+1
    const int giver = ((g / 10) % (N - 1)) + 1;
    const int taker = (((g / 10) + 1) % (N - 1)) + 1;
    const int poisoner = (g % (N - 1)) + 1;
    std::vector<Event> evs;
    for(int r = 0; r < N; r++) {
      int clean = 1, pre = 1;
      if(r == giver) {
        clean = 0;
      }
      if(r == taker) {
        clean = 2;
      }
      int poison = 0;
      if(pg.count(g) && (r == poisoner)) {
        poison = (variant == 0) ? 1 : 2;
      }
      PchArgs a{at_gen(b, g), g, clean, pre, poison, 1};
      evs.push_back(wcpu(r).spawn(PCH_ARR, &a, sizeof(a)));
    }
    if(!watch(at_gen(b, g), "poisonchurn", 30)) {
      exit(3);
    }
    all.insert(all.end(), evs.begin(), evs.end());
  }
  Event::merge_events(all).wait();
  int bad = 0;
  for(int g = 1; g <= G; g++) {
    for(int r = 0; r < N; r++) {
      auto it = pch_seen.find(std::make_pair(r, g));
      const int want = pg.count(g) ? 1 : 0;
      if((it == pch_seen.end()) || (it->second != want)) {
        printf("poisonchurn: rank %d gen %d poisoned=%d, want %d\n", r, g,
               (it == pch_seen.end()) ? -1 : it->second, want);
        bad++;
      }
    }
  }
  print_owner_counters(b, "poisonchurn");
  printf("poisonchurn: variant=%d %d generations (%zu poisoned) x %d ranks: %d wrong\n",
         variant, G, pg.size(), N, bad);
  fflush(stdout);
  if(bad != 0) {
    printf("poisonchurn: FAIL - %d generation/rank poison states disagree with"
           " what was arrived\n",
           bad);
    fflush(stdout);
    exit(5);
  }
  printf("poisonchurn: PASS\n");
}

////////////////////////////////////////////////////////////////////////
// shutdown (idea 26)

struct SdArgs {
  Barrier b;
  int from, to;
  int wait;
  int alter_at; // alter +1 at this generation (0 = never), on this rank
};

static void sd_arr(const void *data, size_t, const void *, size_t, Processor)
{
  const SdArgs &a = *static_cast<const SdArgs *>(data);
  Barrier bg = at_gen(a.b, a.from);
  for(int g = a.from; g <= a.to; g++) {
    Barrier h = bg;
    int extra = 0;
    if(a.alter_at == g) {
      // A TIMESTAMP BELONGS TO ONE GENERATION.  This used to keep the altered
      //  handle's timestamp in a local and stamp it onto a handle at every
      //  LATER generation, which event.h now rules out: carrying one forward
      //  keeps the node out of the arrival tree for generations that never
      //  needed it.  The raise is held by the arrival below, at its own
      //  generation, which is the whole requirement.
      Barrier hts = h.alter_arrival_count(1);
      h.timestamp = hts.timestamp;
      extra = 1;
    }
    h.arrive(1 + extra);
    if(a.wait) {
      h.wait();
    }
    bg = bg.advance_barrier();
  }
}

static void run_shutdown(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 24;
  std::vector<Barrier> bs;
  std::vector<Event> evs;
  for(int k = 0; k < 4; k++) {
    Barrier b = Barrier::create_barrier(N);
    bs.push_back(b);
    for(int r = 0; r < N; r++) {
      SdArgs a{b, 1, G, (r < N / 2) ? 1 : 0, (r == N - 1) ? G : 0};
      evs.push_back(cpu(r).spawn(SD_ARR, &a, sizeof(a)));
    }
  }
  for(Barrier b : bs) {
    at_gen(b, G).wait();
  }
  Event::merge_events(evs).wait();
  printf("shutdown: variant=%d %zu barriers x %d generations done; shutting down\n",
         variant, bs.size(), G);
  fflush(stdout);
}

////////////////////////////////////////////////////////////////////////
// latedec (idea 10): base 4, P = rank 1 owes 2, Q = rank 2 owes 2.
//  0: Q makes both of its arrivals, then issues -1 on P's handle while P
//     still owes its two (non-terminal, chained, Q owes nothing of its own);
//  1: the same -1 issued last, when every arrival is made (terminal);
//  2: Q, done with its own two, alters +1 on P's handle: its reservation is
//     the arrival P's +1 added, which came to Q with the handle.

struct LdArgs {
  Barrier b;
  int op; // 0 arrive plain, 1 alter on my_ts handle (store result), 2 arrive on my_ts
  int n;
};

static void ld_op(const void *data, size_t, const void *, size_t, Processor)
{
  const LdArgs &a = *static_cast<const LdArgs *>(data);
  Barrier h = a.b;
  if(a.op == 0) {
    h.arrive(a.n);
  } else if(a.op == 1) {
    h.timestamp = (Barrier::timestamp_t)my_ts.load();
    Barrier r = h.alter_arrival_count(a.n);
    my_ts.store(r.timestamp);
  } else {
    h.timestamp = (Barrier::timestamp_t)my_ts.load();
    h.arrive(a.n);
  }
}

static void ld(int rank, Barrier b, int op, int n)
{
  LdArgs a{b, op, n};
  cpu(rank).spawn(LD_OP, &a, sizeof(a)).wait();
}

static bool triggered_now(Barrier b)
{
  usleep(200000);
  bool p = false;
  return b.has_triggered_faultaware(p);
}

// R6-05: these probes printed "(must be 0)" and exited 0 whatever the value
//  was.  A test that states its oracle and does not check it is not a test.
static void must_not_be_triggered(Barrier b, const char *tag, const char *when)
{
  const int t = int(triggered_now(b));
  if(t != 0) {
    printf("%s: FAIL - the generation triggered %s, which the count forbids\n", tag,
           when);
    fflush(stdout);
    exit(5);
  }
}

static void run_latedec(void)
{
  Barrier b = Barrier::create_barrier(4);
  const int P = 1, Q = 2;
  // P alters +1 and KEEPS the handle - a +1 raise owes k+1 = 2 arrivals on it,
  //  which P makes below.  Q gets a copy so it can chain its decrement.
  arrive_on(P, b, 0, 0, 1, Q);
  if(variant == 0) {
    ld(Q, b, 0, 2);
    ld(Q, b, 1, -1);
    printf("latedec: variant=0 after Q's -1: triggered=%d (must be 0: P owes 2)\n",
           int(triggered_now(b)));
    must_not_be_triggered(b, "latedec", "after Q's -1 while P still owes 2");
    arrive_on(P, b, 2, 1); // on the raise's handle, not a plain one
  } else if(variant == 1) {
    arrive_on(P, b, 2, 1); // on the raise's handle, not a plain one
    ld(Q, b, 0, 2);
    printf("latedec: variant=1 before Q's -1: triggered=%d (must be 0)\n",
           int(triggered_now(b)));
    must_not_be_triggered(b, "latedec", "before Q's -1");
    ld(Q, b, 1, -1);
  } else {
    ld(Q, b, 0, 2);
    ld(Q, b, 1, +1);
    ld(Q, b, 2, 2);
    printf("latedec: variant=2 before P's arrivals: triggered=%d (must be 0)\n",
           int(triggered_now(b)));
    must_not_be_triggered(b, "latedec", "before P's arrivals");
    arrive_on(P, b, 2, 1); // on the raise's handle, not a plain one
  }
  if(!watch(b, "latedec")) {
    exit(3);
  }
  // the persistent count must still be met at gen 2
  Barrier b2 = b.advance_barrier();
  const int c2 = (variant == 2) ? 6 : 4;
  arrive_on(P, b2, 2);
  arrive_on(Q, b2, c2 - 2);
  if(!watch(b2, "latedec")) {
    exit(3);
  }
  printf("latedec: variant=%d gens 1 and 2 triggered\n", variant);
}

////////////////////////////////////////////////////////////////////////
// deferalter (idea 3): N ranks, base N+1 (rank N-1 owes 2).  At gen K rank
//  N-1 issues a deferred arrival D on a clean handle, then alters +1, makes
//  its reserved arrival and the added one, and D is released last.  0 = D's
//  event made on rank N-1 (deferred there); 1 = made on the owner (D is
//  forwarded); 2 = D's event released by a second task on rank N-1 racing the
//  alteration (needs -ll:cpu 2), repeated over -iters barriers.

static std::atomic<int> da_go{0};
static UserEvent da_event;

struct DaArgs {
  Barrier b;
  int variant;
  UserEvent e;
};

static void da_r(const void *data, size_t, const void *, size_t, Processor)
{
  const DaArgs &a = *static_cast<const DaArgs *>(data);
  UserEvent e = a.e;
  if(a.variant != 1) {
    e = UserEvent::create_user_event();
    da_event = e;
  }
  a.b.arrive(1, e); // D: deferred, issued before the alteration
  if(a.variant == 2) {
    da_go.store(1);
  }
  Barrier h = a.b.alter_arrival_count(1);
  // BOTH ARRIVALS GO ON THE RETURNED HANDLE.  A +1 alteration needs k+1 = 2
  //  arrivals on 'h' or a descendant: the one held in reserve and the one the
  //  raise added.  This used to make the reserved arrival on the PRE-alteration
  //  handle and lean on the alterer's own arrival floor to gate it.  The floor
  //  does catch it - that is why the probe passed - but it is the
  //  implementation being more permissive than event.h, and a probe that
  //  depends on that is testing a promise the contract does not make.
  h.arrive(1); // the reserved arrival
  h.arrive(1); // the added arrival
}

static void da_rel(const void *data, size_t, const void *, size_t, Processor)
{
  const DaArgs &a = *static_cast<const DaArgs *>(data);
  if(a.variant == 2) {
    // race the alteration: DA_R (same process) sets da_go right after D
    while(da_go.load() == 0) {
    }
  }
  da_event.trigger();
  da_go.store(0);
}

static void run_deferalter(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 16;
  const int K = 8;
  const int iters = (variant == 2) ? opt_iters : 1;
  const int R = N - 1;
  for(int it = 0; it < iters; it++) {
    Barrier b = Barrier::create_barrier(N + 1);
    for(int g = 1; g <= G; g++) {
      Barrier bg = at_gen(b, g);
      for(int r = 0; r < N; r++) {
        if((r == R) && (g == K)) {
          continue;
        }
        int c = (r == R) ? ((g > K) ? 3 : 2) : 1;
        arrive_on(r, bg, c);
      }
      if(g == K) {
        UserEvent e = UserEvent::create_user_event();
        DaArgs a{bg, variant, e};
        if(variant == 2) {
          Event rel = wcpu(R).spawn(DA_REL, &a, sizeof(a));
          cpu(R).spawn(DA_R, &a, sizeof(a)).wait();
          rel.wait();
        } else {
          cpu(R).spawn(DA_R, &a, sizeof(a)).wait();
          bool p = false;
          usleep(100000);
          if(bg.has_triggered_faultaware(p)) {
            printf("deferalter: EARLY: gen %d triggered with D outstanding\n", g);
            exit(5);
          }
          if(variant == 1) {
            e.trigger(); // made here, on the owner
          } else {
            cpu(R).spawn(DA_REL, &a, sizeof(a)).wait(); // made on rank R
          }
        }
      }
      if(!watch(bg, "deferalter")) {
        exit(3);
      }
    }
  }
  printf("deferalter: variant=%d all %d generations triggered (%d barriers)\n", variant,
         G, iters);
}

////////////////////////////////////////////////////////////////////////
// reclaimlead variant 2 (idea 8): the run-ahead rank also waits on a
//  far-future generation it registered before running ahead

static void rl_waiter(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  Barrier w = at_gen(a.b, a.gen);
  bool p = false;
  w.wait_faultaware(p);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  unsigned wm = impl->generation.load();
  printf("reclaimlead: rank %d waiter for gen %d woke, poisoned=%d local wm=%u\n",
         Network::my_node_id, a.gen, int(p), wm);
  fflush(stdout);
}

////////////////////////////////////////////////////////////////////////
// installslack (idea 31): exercise the INSTALL-time half of the slack valve.
//  8 ranks, radix 2.  A = rank 7 alters +1 for gen 20 (retiring the plan) and
//  gives its handle to X = rank 6, a leaf under relay 2.  A's reserved arrival
//  and X's two arrivals for gen 20 all bypass the tree and are credited while
//  the plan is retired, so the receipt check skips them.  Then gen 19 drains
//  with complete (eager) evidence and the rebuild admits X with quota 1.  Gen
//  20's other arrivals come only after that.  Variant 1 (control): X arrives at
//  gen 20 after the rebuild, so the receipt check sees it.

static void run_installslack(void)
{
  const int N = num_ranks();
  const int A = N - 1, X = N - 2;
  const int G = (opt_gens > 0) ? opt_gens : 24;
  Barrier b = Barrier::create_barrier(N);
  for(int g = 1; g <= 18; g++) {
    Barrier bg = at_gen(b, g);
    for(int r = 0; r < N; r++) {
      arrive_on(r, bg, 1);
    }
    if(!watch(bg, "installslack")) {
      exit(3);
    }
  }
  query_plans(at_gen(b, 19), N, "installslack (before)");
  Barrier b19 = at_gen(b, 19), b20 = at_gen(b, 20);
  arrive_on(A, b20, 0, 0, 1, X); // +1 for gen 20; handle to X; plan retired
  usleep(200000);
  // A's reserved arrival goes ON THE RAISE'S HANDLE.  It used to go on a plain
  //  b20 and rely on A's own arrival floor to gate it - which works, but is
  //  the implementation being more permissive than event.h.
  arrive_on(A, b20, 1, 1);
  if(variant == 0) {
    arrive_on(X, b20, 2, 1); // X's base and A's added arrival, on the handle
  }
  usleep(200000);
  for(int r = 0; r < N; r++) {
    arrive_on(r, b19, 1);
  }
  if(!watch(b19, "installslack")) {
    exit(3);
  }
  usleep(200000);
  query_plans(b20, N, "installslack (after gen 19)");
  if(variant == 1) {
    arrive_on(X, b20, 2, 1);
  }
  for(int r = 0; r < N; r++) {
    if((r != A) && (r != X)) {
      arrive_on(r, b20, 1);
    }
  }
  if(!watch(b20, "installslack")) {
    printf("installslack: variant=%d HANG at gen 20\n", variant);
    exit(3);
  }
  for(int g = 21; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    for(int r = 0; r < N; r++) {
      // X still makes TWO arrivals - the +1 raise is persistent - but on a
      //  PLAIN handle.  The handle it was given belongs to gen 20; carrying
      //  its timestamp into later generations keeps X out of the arrival tree
      //  for generations that never needed it, which event.h forbids.
      arrive_on(r, bg, (r == X) ? 2 : 1, 0);
    }
    if(!watch(bg, "installslack")) {
      exit(3);
    }
  }
  print_owner_counters(b, "installslack");
  printf("installslack: variant=%d all %d generations triggered\n", variant, G);
}

////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////
// shrinklatch (R5-01)

// R5-01 - SUBSCRIBER SHRINKING MUST CONVERGE.  All ranks wait for a while and
//  then stop, so every subscriber goes idle and asks to leave.  Once nobody is
//  waiting the owner's set must drain; a set that never drains is the latch.
static void run_shrinklatch(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 160;
  const int stop_wait = 20;
  Barrier b = Barrier::create_barrier(N);
  std::vector<Event> prev(N, Event::NO_EVENT);
  // Every rank keeps ARRIVING throughout and stops WAITING after 'stop_wait', so
  //  the subscribers go idle while the barrier stays in use.  Letting the owner
  //  supply the whole count instead makes the idle ranks fall behind and
  //  re-subscribe to pull, which perturbs the set and masks the very behaviour
  //  this probe exists to catch.
  for(int g = 1; g <= G; g++) {
    at_gen(b, g).arrive(1);
    for(int r = 1; r < N; r++) {
      GcArgs a{at_gen(b, g), 1, (g <= stop_wait) ? 1 : 0};
      prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
    }
    if(!watch(at_gen(b, g), "shrinklatch", 30)) {
      exit(3);
    }
  }
  Event::merge_events(prev).wait();
  usleep(300000);

  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  size_t set_sz = 0;
  uint64_t applied = 0, declined = 0;
  {
    AutoLock<> lock(impl->mutex);
    set_sz = impl->sub_set.size();
    applied = impl->counters.shrinks_applied;
    declined = impl->counters.shrinks_declined;
  }
  printf("shrinklatch: N=%d gens=%d sub_set=%zu applied=%llu declined=%llu\n", N, G,
         set_sz, (unsigned long long)applied, (unsigned long long)declined);
  fflush(stdout);
  // THE ORACLE is the LATCH, not the drain.  'sub_set' races the last rejoin -
  //  a rank can always re-subscribe in the final generation - but a cost test
  //  that has stopped paying out at all cannot be explained away.
  if(applied == 0) {
    printf("shrinklatch: FAIL - shrinking latched off (N=%d, applied=0), remaining:", N);
    {
      AutoLock<> lock(impl->mutex);
      for(MulticastTargetSet::const_iterator it = impl->sub_set.begin();
          it != impl->sub_set.end(); ++it) {
        printf(" %d", int(*it));
      }
    }
    printf("\n");
    fflush(stdout);
    exit(5);
  }
  // WHAT THIS RUN DID AND DID NOT EXERCISE.  'applied > 0' above catches
  //  shrinking being latched OFF, which is the R5-01 regression this probe is
  //  named for.  It cannot catch the opposite - a cost test that says yes to
  //  everything - because at a small rank count shrink_pays_locked never says
  //  no anyway: measured at N=8, applied=16 and declined=0, so an
  //  always-true gate is indistinguishable from the real one here.
  //
  //  The gate only starts declining when removing a node stops reducing the
  //  multicast cost, which needs a sub_set large enough to have structure -
  //  around 69 ranks on the default fanout.  Rather than declare min_ranks=69
  //  and make every min-rank sweep pay for 69 ranks, the probe says plainly
  //  which half it covered, and asserts the other half only where it is
  //  reachable.
  if(declined == 0) {
    printf("shrinklatch: NOTE - the cost test never declined at N=%d, so this"
           " run covered 'shrinking still happens' but NOT 'shrinking is"
           " correctly gated'.  The gated half needs ~69 ranks.\n",
           N);
  } else {
    printf("shrinklatch: the cost test declined %llu time(s), so the gate was"
           " exercised in both directions\n",
           (unsigned long long)declined);
  }
  printf("shrinklatch: PASS - shrinking still live (applied=%llu, left=%zu)\n",
         (unsigned long long)applied, set_sz);
}

////////////////////////////////////////////////////////////////////////
// gathercoalesce (R5-04b) / gatherwaitonly (R5-04c)

// R5-04(b) - TWO GENERATIONS DRAINING AT ONCE MUST NOT LOSE THE COMPLETE ONE.
//  Gen 12 is declared and completes with full maps; gen 13 deviates mid-flight
//  and completes with a partial one.  Holding the owner's gen-12 arrival makes
//  both drain in one critical section, where the higher used to win outright
//  and the rebuild then retired a live plan for "failing to gather".
static void run_gathercoalesce(void)
{
  const int N = num_ranks();
  Barrier b = Barrier::create_barrier(N);
  for(int g = 1; g <= 10; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "gathercoalesce")) {
      exit(3);
    }
  }
  usleep(100000);
  // gen 11 declines on partial evidence, which declares gen 12
  for(int r = 3; r < N; r++) {
    arrive_on(r, at_gen(b, 11), 1);
  }
  usleep(50000);
  arrive_on(1, at_gen(b, 11), 2);
  at_gen(b, 11).arrive(1);
  if(!watch(at_gen(b, 11), "gathercoalesce")) {
    exit(3);
  }
  usleep(100000);

  // gen 12: everyone else reports eagerly, so its maps are COMPLETE.  The
  //  owner's own arrival waits on a user event, so gen 12 cannot trigger yet.
  UserEvent ue = UserEvent::create_user_event();
  at_gen(b, 12).arrive(1, ue);
  arrive_on(1, at_gen(b, 12), 2);
  for(int r = 3; r < N; r++) {
    arrive_on(r, at_gen(b, 12), 1);
  }
  usleep(100000);

  // THE CONTROL has to release gen 12 BEFORE gen 13 exists at all.  Issuing
  //  13's arrivals first and only then triggering makes both variants coalesce,
  //  which is a duplicate of v0 wearing a control's name.
  if(variant == 1) {
    ue.trigger();
    if(!watch(at_gen(b, 12), "gathercoalesce")) {
      exit(3);
    }
    usleep(100000);
  }

  // gen 13: bare counts first, then an over-arrival - a PARTIAL map
  for(int r = 3; r < N; r++) {
    arrive_on(r, at_gen(b, 13), 1);
  }
  usleep(50000);
  arrive_on(1, at_gen(b, 13), 2);
  at_gen(b, 13).arrive(1);
  usleep(100000);

  if(variant == 0) {
    ue.trigger(); // 12 and 13 drain together
  }
  if(!watch(at_gen(b, 13), "gathercoalesce")) {
    exit(3);
  }
  usleep(200000);

  const GatherSnap g = gsnap(b);
  printf("gathercoalesce: variant=%d retires=%llu rebuilds=%llu declined=%llu "
         "declared_for=%llu\n",
         variant, g.retires, g.rebuilds, g.declined, g.declared_for);
  fflush(stdout);
  // gen 12's evidence was complete, so the declaration SUCCEEDED and nothing
  //  may retire the plan for it.
  if(g.retires != 0) {
    printf("gathercoalesce: FAIL - %llu retirement(s) despite complete evidence "
           "at the declared generation\n",
           g.retires);
    fflush(stdout);
    exit(5);
  }
  printf("gathercoalesce: PASS\n");
}

// R5-04(c) - A DECLARATION THAT DRAINS WITH NO EVIDENCE MUST STILL BE ANSWERED.
//  A wait-only owner merges an empty map when every arriving rank runs ahead, so
//  the rebuild never runs at the declared generation and the declaration stayed
//  armed until some later, unrelated generation retired a live plan.
static void run_gatherwaitonly(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 26;
  // the owner owes nothing: the other N-1 ranks carry the whole count
  Barrier b = Barrier::create_barrier(N - 1);
  std::vector<Event> prev(N, Event::NO_EVENT);
  // RUN AHEAD IN TIME, not in generation: every generation still gets all of its
  //  arrivals, they are just all issued before the owner waits on the first one.
  //  Retargeting them to a later generation instead leaves the early ones short
  //  for ever, which is a hung probe rather than a run-ahead one.
  // A PLAN HAS TO EXIST BEFORE A DEVIATION CAN DECLINE.  Issuing every arrival
  //  up front leaves every node planless and eager, so every report carries a
  //  map, evidence is always complete, and nothing ever declines - the probe
  //  then passes without reaching what it exists to test.  So: steady
  //  generations first, in step with the owner, until a plan installs.
  const int S = G / 3;
  for(int g = 1; g < S; g++) {
    for(int r = 1; r < N; r++) {
      GcArgs a{at_gen(b, g), 1, 0};
      prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
    }
    if(!watch(at_gen(b, g), "gatherwaitonly", 30)) {
      exit(3);
    }
  }
  usleep(200000);
  // NOW run ahead and deviate: rank 1 hands its arrival to rank 2, and every
  //  remaining generation is issued at once so the arriving ranks are far ahead
  //  of the wait-only owner when the flush for the declared generation lands.
  for(int g = S; g <= G; g++) {
    for(int r = 1; r < N; r++) {
      const int cnt = (r == 1) ? 0 : ((r == 2) ? 2 : 1);
      if(cnt > 0) {
        GcArgs a{at_gen(b, g), cnt, 0};
        prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
      }
    }
  }
  for(int g = S; g <= G; g++) {
    if(!watch(at_gen(b, g), "gatherwaitonly", 30)) {
      exit(3);
    }
  }
  Event::merge_events(prev).wait();
  usleep(300000);
  const GatherSnap g = gsnap(b);
  printf("gatherwaitonly: N=%d gens=%d retires=%llu declined=%llu declared_for=%llu\n", N,
         G, g.retires, g.declined, g.declared_for);
  fflush(stdout);
  // whatever happened, no declaration may still be armed once the generations
  //  it was declared for have long since triggered
  if((g.declared_for != 0) && (g.declared_for <= (unsigned long long)G)) {
    printf("gatherwaitonly: FAIL - declaration for gen %llu still armed after gen %d\n",
           g.declared_for, G);
    fflush(stdout);
    exit(5);
  }
  // R6-05 SAYS THIS ORACLE IS WEAK, AND IT IS - but the strengthening the
  //  review proposes does not hold here.  It reports head at retires=0 and
  //  the R5-04(c)-reverted mutant at retires=1, so that an added
  //  'retires == 0' would discriminate.  Measured at 4 ranks over GASNet with
  //  radix 2, BOTH give retires=1 (declined 20 against 19, which is noise),
  //  so that assertion fails on correct code and separates nothing.  It is
  //  not added: a test that fails on correct code is worse than one that
  //  cannot fail.
  //
  //  So this mode still only checks that no declaration is left armed, and
  //  that is NOT shown to fail against the revert it is meant to guard.
  //  Treat it as 'named', not 'held', until someone finds the configuration
  //  the review measured or a different oracle.
  //
  //  AND NOW THE REASON, which round 7 supplied.  The branch this mode is
  //  meant to guard - R5-04(c)'s '!have_agg' arm, where a gathering
  //  generation yields nothing - is STRUCTURALLY UNREACHABLE from this
  //  scenario.  Rank 2 over-arrives (2 instead of 1) at every g >= S, so the
  //  owner is in flush mode and every report carries a per-node map; 'merged'
  //  is therefore never empty, 'have_agg' is always true, and the arm is
  //  never taken.  The deviation is the whole point of the scenario, so this
  //  is not a tuning mistake: reaching that arm needs a generation that
  //  gathers and finds NOTHING, which this shape cannot produce.
  //
  //  A probe for it would need a different scenario - a gathering declared on
  //  a generation whose deviation has already resolved - rather than a
  //  stronger assertion on this one.  Named here so the gap is specific
  //  instead of a general warning that the oracle is weak.
  printf("gatherwaitonly: PASS (weak: see the comment above)\n");
}

////////////////////////////////////////////////////////////////////////
// gatherresolved (R5-04c, the arm gatherwaitonly cannot reach)
//
// gatherwaitonly names a gap it cannot close: the '!have_agg' arm of
// check_triggers_locked - a DECLARED gathering generation that drains yielding
// NOTHING - is structurally unreachable from its scenario, because its
// deviation is SUSTAINED.  Rank 2 over-arrives at every generation from S on,
// so the owner is in flush mode throughout, every report carries a per-node
// map, 'merged' is never empty and 'have_agg' is always true.
//
// This scenario deviates exactly ONCE.  The declaration is always for wm + 1
// (build_new_plan_locked's caller), and enter_flush_locked forces that
// generation into flush mode at the OWNER - but the flush it fans out only
// makes a report carry a map if it reaches the other ranks BEFORE they report.
// So: install a plan, deviate once, and issue every remaining arrival UP FRONT
// so the arriving ranks are far past the declared generation by the time the
// flush is sent.  That generation then drains with no map in any report,
// 'merged' is empty, and the arm runs.
//
// THE ORACLE IS A COUNTER, NOT A SYMPTOM: 'retires' is
// counters.gathering_failed_retirements, incremented only inside that arm, so
// a non-zero value is proof the branch executed rather than evidence that
// something downstream looked right.  gatherwaitonly asserts the opposite
// direction (no declaration left armed) and keeps doing so here, because with
// R5-04(c) reverted this scenario leaks the declaration instead.
static void run_gatherresolved(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 26;
  Barrier b = Barrier::create_barrier(N - 1);
  std::vector<Event> prev(N, Event::NO_EVENT);

  // phase 1 - lockstep until a plan exists.  A deviation cannot decline, and a
  //  gathering cannot be declared, while every node is still planless.
  const int S = G / 3;
  for(int g = 1; g < S; g++) {
    for(int r = 1; r < N; r++) {
      GcArgs a{at_gen(b, g), 1, 0};
      prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
    }
    if(!watch(at_gen(b, g), "gatherresolved", 30)) {
      exit(3);
    }
  }
  usleep(200000);

  // phase 2 - ONE deviating generation, then back to the predicted pattern,
  //  and everything issued at once so the arrivals run far ahead of the
  //  wait-only owner.  g == S is the only generation whose shape differs.
  for(int g = S; g <= G; g++) {
    for(int r = 1; r < N; r++) {
      int cnt = 1;
      if(g == S) {
        cnt = (r == 1) ? 0 : ((r == 2) ? 2 : 1);
      }
      if(cnt > 0) {
        GcArgs a{at_gen(b, g), cnt, 0};
        prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
      }
    }
  }
  for(int g = S; g <= G; g++) {
    if(!watch(at_gen(b, g), "gatherresolved", 30)) {
      exit(3);
    }
  }
  Event::merge_events(prev).wait();
  usleep(300000);

  const GatherSnap g = gsnap(b);
  printf("gatherresolved: N=%d gens=%d retires=%llu declined=%llu rebuilds=%llu "
         "declared_for=%llu\n",
         N, G, g.retires, g.declined, g.rebuilds, g.declared_for);
  fflush(stdout);

  // the same check gatherwaitonly makes: nothing may be left armed
  if((g.declared_for != 0) && (g.declared_for <= (unsigned long long)G)) {
    printf("gatherresolved: FAIL - declaration for gen %llu still armed after gen %d\n",
           g.declared_for, G);
    fflush(stdout);
    exit(5);
  }
  // ... and the one it cannot make: the arm actually ran
  if(g.retires == 0) {
    printf("gatherresolved: FAIL - no declared gathering ever drained empty, so the "
           "R5-04(c) arm did not execute and this probe proved nothing\n");
    fflush(stdout);
    exit(6);
  }
  printf("gatherresolved: PASS - the R5-04(c) arm ran %llu time(s)\n", g.retires);
}

////////////////////////////////////////////////////////////////////////
// redpoison (R5-07)

struct RpArgs {
  Barrier b;
};

// The arriving rank has never seen a trigger for this barrier, so its own
//  'redop_id' is still 0 and neither sender-side test can recognise a reduction
//  barrier.  It arrives COUNT-ONLY, so there is no value to give it away either.
static void rp_arrive(const void *data, size_t, const void *, size_t, Processor)
{
  const RpArgs &a = *static_cast<const RpArgs *>(data);
  UserEvent e = UserEvent::create_user_event();
  e.cancel();
  a.b.arrive(1, e);
}

// R5-07 - A POISONED PRECONDITION ON A REDUCTION BARRIER MUST ABORT, and the
//  owner is the only node that always knows it is one.  Without the owner-side
//  test this run completes with the owner holding poisoned=1 and the
//  subscribers holding poisoned=0 for the same generation, silently.
static void run_redpoison(void)
{
  const int N = num_ranks();
  int init = 0;
  Barrier b = Barrier::create_barrier(N, REDOP_SUM, &init, sizeof(init));
  printf("redpoison: N=%d - a remote count-only poisoned arrival on a reduction"
         " barrier must abort the job\n",
         N);
  fflush(stdout);
  RpArgs a{b};
  // rank 2 if there is one: a non-owner that is not the owner's only child
  Event e = cpu((N > 2) ? 2 : 1).spawn(RP_ARRIVE, &a, sizeof(a));
  int one = 1;
  b.arrive(1, Event::NO_EVENT, &one, sizeof(one));
  for(int r = 1; r < N; r++) {
    if(r != ((N > 2) ? 2 : 1)) {
      arrive_on(r, b, 1);
    }
  }
  e.wait();
  if(!watch(b, "redpoison", 20)) {
    printf("redpoison: no abort and no trigger\n");
    exit(3);
  }
  // reaching here at all is the failure: the arrival should have killed the job
  printf("redpoison: FAIL - the job survived a poisoned precondition on a"
         " reduction barrier\n");
  fflush(stdout);
  exit(5);
}

////////////////////////////////////////////////////////////////////////
// unheldalter (R5-11 detection, POSITIVE CONTROL)

// R5-11 - A COUNT-RAISING ALTERATION THAT NOTHING HOLDS.  The owner alters +1
//  and then makes NO arrival of its own, so nothing bypasses the tree; the
//  other ranks cover the raised count with ordinary ungated arrivals.  That is
//  the illegal program the best-effort check exists to notice.  The owner
//  alters inline, so the alteration is always applied before the trigger - the
//  run therefore survives, which is exactly the "got lucky" case.  It must
//  produce the warning, and it is the only program here that may.
static void run_unheldalter(void)
{
  const int N = num_ranks();
  Barrier b = Barrier::create_barrier(N);
  // The owner must make NO arrival from the altering generation on: altering
  //  sets its arrival floor, so any arrival of its own would bypass the tree
  //  and record exactly the stream whose absence this probe needs.  The
  //  non-owners cover the whole raised count with ordinary ungated arrivals.
  //  The raise is PERSISTENT, so every later generation needs it too.
  for(int g = 1; g <= 3; g++) {
    Barrier bg = at_gen(b, g);
    if(g == 1) {
      bg.arrive(1);
      for(int r = 1; r < N; r++) {
        arrive_on(r, bg, 1);
      }
    } else {
      if(g == 2) {
        Barrier raised = bg.alter_arrival_count(1);
        (void)raised; // never used: that is the violation
        usleep(100000);
      }
      // N + 1 arrivals, all from the non-owners, none of them gated
      for(int r = 1; r < N; r++) {
        arrive_on(r, bg, (r == 1) ? 3 : 1);
      }
    }
    if(!watch(bg, "unheldalter", 30)) {
      printf("unheldalter: stalled at generation %d\n", g);
      exit(3);
    }
  }
  // R6-05: assert the check FIRED, rather than printing "the warning must
  //  appear above" and exiting 0 whether it did or not.
  const unsigned long long reported = unheld_reports(b);
  printf("unheldalter: completed - unheld raises reported=%llu\n", reported);
  fflush(stdout);
  if(reported == 0) {
    printf("unheldalter: FAIL - the unheld-raise check never fired on a program"
           " built to trip it\n");
    fflush(stdout);
    exit(5);
  }
  printf("unheldalter: PASS\n");
}

////////////////////////////////////////////////////////////////////////
// remoteprecond (R5-10c)

// A UserEvent created on a NON-OWNER rank, pushed back to the owner so every
//  rank can gate its arrivals on it.  That makes wait_node a node that is
//  neither the arriving rank nor the owner - the case R5-10(c) is about.
static atomic<unsigned long long> rpc_event_id(0);
static UserEvent rpc_hosted;

struct RpcPush {
  unsigned long long id;
};

static void rpc_recv(const void *data, size_t, const void *, size_t, Processor)
{
  rpc_event_id.store(static_cast<const RpcPush *>(data)->id);
}

static void rpc_make(const void *data, size_t, const void *, size_t, Processor)
{
  rpc_hosted = UserEvent::create_user_event();
  RpcPush p{(unsigned long long)rpc_hosted.id};
  cpu(0).spawn(RPC_RECV, &p, sizeof(p)).wait();
}

static void rpc_fire(const void *, size_t, const void *, size_t, Processor)
{
  rpc_hosted.trigger();
}

// R5-10(c) - A HALO PATTERN MUST STILL USE THE TREE.  Every rank arrives gated
//  on a NEIGHBOUR's event.  Relocating such arrivals to the owner credits them
//  to the owner's own total, so no rank arrives as far as the plan is
//  concerned: O(N) unicasts and a plan that describes nothing.  Judged on the
//  owner's learned plan - a tree has kids; a collapsed one does not.
// zerohang (R8-06) - RULE 9 ON A GENERATION NOBODY TOUCHES.  ILLEGAL on purpose.
//
// A decrement drives a FUTURE generation's count to zero.  Nobody ever arrives
// there, so it never gets a Generation record - and check_triggers_locked
// evaluates rule 9 only for records that exist.  When the watermark reached it
// nothing looked, the generation could never complete, and the barrier hung
// WITH NO MESSAGE.  event.h promises an abort here, so the silence was the
// defect rather than the hang.
//
// The in-tree 'futzero' covers the variant where an arrival creates the
// record; this is the one where none ever does.
//
// EXPECTS AN ABORT, so it is registered with expect_fatal and pinned to the
// message, not merely to "it died" - a probe that passes on any death cannot
// tell a diagnostic from a crash.
static void run_zerohang(void)
{
  const int N = num_ranks();
  Barrier b = Barrier::create_barrier((unsigned)N);

  // generation 1 completes normally
  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, 1), 1);
  }
  if(!watch(at_gen(b, 1), "zerohang", 30)) {
    exit(3);
  }

  // drive generation 3 to zero while it is still in the future, and never
  //  arrive there.  A decrement needs no owed arrival.
  arrive_on(0, at_gen(b, 3), 0, 0, /*alter=*/-N);

  // THE MARKER GOES FIRST.  At one rank arrive_on is synchronous, so
  //  generation 2's arrival triggers the generation, moves the watermark and
  //  reaches the abort INSIDE that call - printing afterwards never happens,
  //  and the harness then fails on a missing REACHED marker rather than on
  //  the behaviour.  (It did exactly that on the first run.)
  printf("zerohang: generation 2 issued; generation 3 expects zero and has no"
         " record - the abort must come from the watermark moving\n");
  fflush(stdout);

  // generation 2 completes, which moves the watermark to 2 and makes
  //  generation 3 the next one to trigger.  THAT is where the abort must come
  //  from: nothing has ever touched generation 3.
  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, 2), 1);
  }
  if(!watch(at_gen(b, 2), "zerohang", 30)) {
    printf("zerohang: FAIL - stalled before the watermark reached the zeroed"
           " generation, so the probe never got that far\n");
    fflush(stdout);
    exit(3);
  }
  // if we are still here, the runtime did not abort: that is the R8-06 defect
  usleep(500000);
  printf("zerohang: FAIL - generation 3 expects zero, the watermark has passed"
         " generation 2, and Realm did not abort.  event.h promises it does\n");
  fflush(stdout);
  exit(5);
}

// cycleN (RULINGS.md P4) - AT WHAT RUN LENGTH DOES A CYCLE GO FAST?
//
// 'recovery' measures the cost of ONE permanent change.  That is the easy
// case and it is not the case the contract argues about.  P4's own example is
// a CYCLE: A,A,B,B,A,A,B,B, whose runs are short enough that the pattern may
// never sit still long enough to be recognised.  P4 says such a cycle is slow
// only AS A CONSEQUENCE of N and must not be recorded as a carve-out, so the
// honest way to report it is a curve, not a verdict.
//
// The probe runs A for R generations then B for R generations, repeating, and
// reports the steady-state flush rate.  '-variant R' sets the run length.
//
// HOW TO READ THE NUMBER.  Two reference points bracket the result:
//
//   flush/gen ~ 1/R   the implementation re-learns at every switch and
//                     remembers nothing: each run pays one flush, amortised
//                     over R generations.  Halving the cost means raising R,
//                     never reaching zero.
//   flush/gen ~ 0     the implementation RETAINED both plans, so a switch
//                     back to an already-known pattern costs nothing and the
//                     cycle is genuinely on the fast path at this R.
//
// Those are different implementations, not different luck, and the curve
// distinguishes them.  This is the measurement P4 asks anyone changing the
// code to know, which is why it prints rather than asserts a bound.
//
// What it DOES assert is liveness: a cycle must never stall, at any R.  That
// much the contract fixes (P3) whatever the flush rate turns out to be.
static void run_cycleN(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 48;
  const int R = (variant > 0) ? variant : 1; // run length, '-variant R'
  const int from = 1, to = 2;
  // BASE ARRIVAL COUNT, '-lead B'.  This is the knob that separates the two
  //  explanations for a flush rate that does not fall with R.
  //
  //  With base 1 the B half of the cycle leaves rank 'from' making ZERO
  //  arrivals, so every B generation contains a silent rank that the plan
  //  gave a quota to.  If the cost is paid per SILENT GENERATION rather than
  //  per SWITCH, the rate pins near 0.5 - the fraction of generations in the
  //  B half - for every R, which is what a rate flat in R looks like.
  //
  //  With base 2 the same arrival moves between the same two ranks and the
  //  same per-process counts change, but nobody is silent: from arrives 1,
  //  to arrives 3.  The cycle is identical in every respect that P2 says
  //  defines a pattern.  So if the rate falls to ~1/R here, the cycle is
  //  fine and the defect is specifically about a rank that stops arriving;
  //  if it stays flat, the cycle itself never settles.
  const int base = (opt_lead > 1) ? opt_lead : 1;
  Barrier b = Barrier::create_barrier(N * base);

  // steady state only: the first half is where the cycle is still being
  //  established, and including it would blur the rate being measured.
  const int warm = G / 2;
  unsigned long long flush_warm = 0, rebuilds_warm = 0, declined_warm = 0;

  std::vector<Event> prev(N, Event::NO_EVENT);
  for(int g = 1; g <= G; g++) {
    // which half of the cycle is this generation in?
    const bool inB = (((g - 1) / R) % 2) == 1;
    at_gen(b, g).arrive(base); // the owner inline, at the same base count
    for(int r = 1; r < N; r++) {
      int cnt = base;
      if(inB && (r == from)) {
        cnt = base - 1; // 0 when base == 1: a SILENT rank
      } else if(inB && (r == to)) {
        cnt = base + 1;
      }
      if(cnt > 0) {
        GcArgs a{at_gen(b, g), cnt, 1};
        prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
      }
    }
    if(!watch(at_gen(b, g), "cycleN", 60)) {
      printf("cycleN: FAIL - stalled at generation %d with run length %d."
             "  P3 forbids a stall on ANY pattern, whatever its flush rate\n",
             g, R);
      fflush(stdout);
      exit(3);
    }
    if(g == warm) {
      const CounterSnap w = snap(b);
      flush_warm = w.flush;
      rebuilds_warm = w.rebuilds;
      declined_warm = w.declined;
    }
  }
  Event::merge_events(prev).wait();

  const CounterSnap e = snap(b);
  const int measured_gens = G - warm;
  const double per_gen = (double)(e.flush - flush_warm) / (double)measured_gens;
  // WATCH THE BRANCH, do not infer it from the rate.  A flush rate alone
  //  cannot say WHY a cycle is slow.  These two separate the candidates:
  //    rebuilds  > 0, declined ~ 0 : the plan is being rebuilt at each switch
  //                                  and the cost is genuine re-learning.
  //    rebuilds ~ 0, declined  > 0 : the plan is PINNED to one phase and the
  //                                  backoff is refusing to rebuild, so the
  //                                  other phase flushes for ever.  That is a
  //                                  cycle that never settles, not re-learning.
  const double reb_gen = (double)(e.rebuilds - rebuilds_warm) / (double)measured_gens;
  const double dec_gen = (double)(e.declined - declined_warm) / (double)measured_gens;
  printf("cycleN: N=%d gens=%d runlen=%d base=%d silent=%s flush/gen=%.2f"
         " (relearn baseline 1/R=%.2f) over gens %d-%d\n",
         N, G, R, base, (base == 1) ? "yes" : "no", per_gen, 1.0 / (double)R,
         warm, G);
  printf("cycleN: runlen=%d base=%d rebuilds/gen=%.2f declined/gen=%.2f\n", R,
         base, reb_gen, dec_gen);
  printf("cycleN: MEASURED - compare against the baseline above; a rate at or"
         " near 1/R means no plan was retained across the switch\n");
  fflush(stdout);

  // THE JUDGEMENT.  A REGRESSION GUARD, NOT THE CONTRACT BOUND.
  //
  //  P4 fixes no value of N deliberately, so this cannot assert one, and the
  //  mechanism-derived bound it is tempting to assert - 2/R or 3/R, from "one
  //  generation to notice the switch and one to install" - is a bound THIS
  //  IMPLEMENTATION DOES NOT MEET.  Asserting it would leave the suite red on
  //  correct code and say nothing a reader cannot get from the printed curve.
  //
  //  What is asserted instead is that the measured curve does not get WORSE.
  //  The full curve at the time of writing (8 ranks, radix 2, flush episodes
  //  per generation; identical at base=1 and base=2, which is what rules out
  //  a silent rank as the cause):
  //
  //    R         1     2     3     4     6     8
  //    measured  0.54  0.50  0.54  0.50  0.42  0.42
  //    1/R       1.00  0.50  0.33  0.25  0.17  0.12
  //    rebuilds  0.00  0.04  0.00  0.04  0.04  0.04
  //    declined  0.50  0.42  0.46  0.42  0.38  0.33
  //
  //  The rate is FLAT IN R and at R=8 is worse than an implementation that
  //  retains nothing, so a cycle does not reach the fast path at any run
  //  length.  That is a real gap against P2/P4 and it is recorded as one in
  //  RULINGS.md - not closed here, and not explained away.
  //
  //  THIS GUARD EARNED ITS KEEP.  The obvious repair - advancing the gathering
  //  backoff only on a 'last' hash match, so a 'prev' match no longer starves
  //  the confirmation - made the curve WORSE, and this probe is what caught
  //  it: 0.67 at R=2, 1.00 at R=4, 0.67 at R=6, with rebuilds/gen rising from
  //  0.04 to 0.25.  An install is not cheap (it retires the live plan with an
  //  invalidation broadcast), so admitting those gatherings buys plan churn.
  //  The guard below fires on exactly that kind of change.
  //
  //  0.60 sits just above the 0.54 worst case across the whole curve.  It is
  //  a number taken from the measurement, with no contractual meaning: raising
  //  it means the curve got worse and wants explaining, not a bigger constant.
  const double guard = 0.60;
  if(per_gen > guard) {
    printf("cycleN: FAIL - %.2f flush/gen at run length %d is above the %.2f"
           " REGRESSION GUARD (the measured curve peaks at 0.54).  This is not"
           " the P4 contract bound - P4 fixes no value - it says the curve got"
           " WORSE.  rebuilds/gen=%.2f declined/gen=%.2f: rebuilds rising means"
           " plan churn (an install retires the live plan and broadcasts an"
           " invalidation), declines rising means the plan pinned harder.  Do"
           " not raise this constant to make the test pass\n",
           per_gen, R, guard, reb_gen, dec_gen);
    fflush(stdout);
    exit(5);
  }
  printf("cycleN: PASS - %.2f flush/gen at run length %d is within the %.2f"
         " regression guard (rebuilds/gen=%.2f declined/gen=%.2f).  NOTE: this"
         " does NOT mean the cycle is on the fast path - the curve is flat in R"
         " and the P4 gap is open; see RULINGS.md P4\n",
         per_gen, R, guard, reb_gen, dec_gen);
  fflush(stdout);
}

// recovery (RULINGS.md P4) - HOW MANY REPETITIONS IS N?
//
// P4 says a settled pattern must reach the fast path after a SMALL INTEGER
// number of repetitions, and that the integer is a standing target to
// minimise rather than a prescribed threshold.  That makes N a measurable
// property of the implementation, and nothing measured it.
//
// A steady pattern runs until it has long settled; then ONE arrival moves
// between two ranks and the new pattern repeats for the rest of the run.  The
// probe records the flush count after every generation and reports how many
// generations past the switch the last flush occurred - that span IS N.
//
// It prints N rather than asserting a bound, because P4 deliberately fixes no
// value.  What it does assert is that recovery HAPPENS: a run that is still
// flushing at the end has not settled at all, which is a defect under P1
// whatever N turns out to be.
static void run_recovery(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int settle = G / 2;  // the switch happens here, long after plan 1
  const int from = 1, to = 2; // one arrival moves from rank 1 to rank 2
  Barrier b = Barrier::create_barrier(N);
  std::vector<unsigned long long> flush_at(G + 1, 0);

  std::vector<Event> prev(N, Event::NO_EVENT);
  for(int g = 1; g <= G; g++) {
    const bool shifted = (g >= settle);
    at_gen(b, g).arrive(1); // the owner inline
    for(int r = 1; r < N; r++) {
      int cnt = 1;
      if(shifted && (r == from)) {
        cnt = 0;
      } else if(shifted && (r == to)) {
        cnt = 2;
      }
      if(cnt > 0) {
        GcArgs a{at_gen(b, g), cnt, 1};
        prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
      }
    }
    if(!watch(at_gen(b, g), "recovery", 60)) {
      printf("recovery: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    flush_at[g] = snap(b).flush;
  }
  Event::merge_events(prev).wait();

  // the last generation at or after the switch that still flushed
  int last_flush = 0;
  for(int g = settle; g <= G; g++) {
    if(flush_at[g] > flush_at[g - 1]) {
      last_flush = g;
    }
  }
  printf("recovery: N=%d gens=%d switch_at=%d last_flush_at=%d => N_repetitions=%d\n",
         N, G, settle, last_flush, (last_flush == 0) ? 0 : (last_flush - settle + 1));
  fflush(stdout);

  // RECOVERY MUST HAPPEN.  No bound is asserted - P4 fixes no value - but a
  //  run still flushing at the end never settled, which P1 forbids whatever N
  //  is.  The last quarter is the quiet window.
  const int quiet_from = G - (G / 4);
  if(last_flush > quiet_from) {
    printf("recovery: FAIL - still flushing at generation %d of %d, so the pattern"
           " never settled; P1 is violated regardless of what N is\n",
           last_flush, G);
    fflush(stdout);
    exit(5);
  }
  printf("recovery: PASS - settled %d repetition(s) after the switch, quiet from"
         " generation %d\n", (last_flush == 0) ? 0 : (last_flush - settle + 1),
         last_flush + 1);
  fflush(stdout);
}

// relocall - WHAT RELOCATION STILL COSTS, measured rather than argued.
//
// Every rank's arrival is deferred on an event hosted BY THE OWNER, so every
// one of them is forwarded there (R5-10(c)) instead of aggregating.  The
// per-rank counts never change, so RULINGS.md P2 says the route must not
// matter - and the question is whether it does.
//
// THE FAN-IN WAS INVISIBLE.  A forwarded arrival comes in on
// BarrierAdjustMessage, which is neither a report nor a ts arrival, so the
// header's note that "real fan-in is reports + ts" missed it entirely.  This
// probe exists because that gap had to be closed before the cost could be
// judged: it prints reports, ts AND relocated arrivals per generation.
//
// It does not assert a bound yet.  The point is a number: if relocated fan-in
// is O(N) per generation on a repeating pattern, that is a P2 defect and the
// fix is per-issuer attribution through the gathering map - new state, so the
// model first.  If it is not, the "plan cannot describe the traffic" cost is
// cosmetic and should be documented rather than engineered away.
static void run_relocall(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 30;
  const int S = (2 * G) / 3;
  Barrier b = Barrier::create_barrier(N);

  CounterSnap at_s{};
  for(int g = 1; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    rpc_event_id.store(0);
    cpu(0).spawn(RPC_MAKE, nullptr, 0).wait();
    Event owner_ev = Event::NO_EVENT;
    owner_ev.id = (realm_id_t)rpc_event_id.load();
    // EVERY non-owner defers on the owner's event, so every arrival relocates
    for(int r = 1; r < N; r++) {
      arrive_on(r, bg, 1, 0, 0, -1, owner_ev);
    }
    at_gen(b, g).arrive(1); // the owner's own, inline
    usleep(2000);
    cpu(0).spawn(RPC_FIRE, nullptr, 0).wait();
    if(!watch(bg, "relocall", 30)) {
      printf("relocall: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  const CounterSnap end = snap(b);
  const double rpg = double(end.reports - at_s.reports) / double(G - S);
  const double tpg = double(end.ts - at_s.ts) / double(G - S);
  const double lpg = double(end.reloc - at_s.reloc) / double(G - S);
  printf("relocall: N=%d gens=%d reports/gen=%.2f ts/gen=%.2f reloc/gen=%.2f"
         " (fan-in %.2f of N-1=%d) over gens %d-%d\n",
         N, G, rpg, tpg, lpg, rpg + tpg + lpg, N - 1, S, G);
  fflush(stdout);
  // NOW IT JUDGES.  The first run of this probe measured fan-in 7.00 of 7 at
  //  8 ranks - zero reports, zero ts, everything relocated - and that number
  //  is what retired relocation.  Deferred arrivals stay local, so the
  //  per-rank counts repeating must now buy O(log N) like any other pattern.
  if(lpg > 0.5) {
    printf("relocall: FAIL - %.2f relocated arrivals/gen: deferred arrivals are being"
           " forwarded to the owner again, which costs the tree and makes the route"
           " matter on an unchanging pattern (RULINGS.md P2)\n",
           lpg);
    fflush(stdout);
    exit(5);
  }
  if((rpg < 1.0) || (rpg > 3.0)) {
    printf("relocall: FAIL - %.2f reports/gen at %d ranks: deferring on an"
           " owner-hosted event must still aggregate through the tree\n",
           rpg, N);
    fflush(stdout);
    exit(5);
  }
  printf("relocall: PASS - %.2f reports/gen, %.2f relocated: an owner-hosted"
         " precondition no longer costs the tree\n",
         rpg, lpg);
  fflush(stdout);
}

// farfut (R8-03) - A RAISE NAMING A FAR-FUTURE GENERATION.
//
// A rank raises a far-future generation during generation 2, then arrives normally.
// Its arrivals BELOW the altered generation carry no floor - ts_floor_locked
// returns the greatest entry with key <= gen, and the only entry is at that one -
// so they are ordinary tree arrivals.  But the rank was put in
// 'ts_bypass_nodes' the moment the alteration was issued, so every plan left
// it out, its tree arrivals read as a planless node's direct reports, and the
// owner flushed EVERY generation until the raise landed.  The review measured
// 1.00 flush/gen over 89 generations against 0.00 for the control.
//
// Under RULINGS.md P2 that is a defect: the per-rank counts are identical
// throughout, so the route must not matter.
//
// THIS MAY ALREADY BE FIXED BY P5.  Re-admission puts a node back when it
// appears in the gathering map with a non-zero count, and this rank's
// arrivals ARE in the tree below the altered generation - so it should be
// re-admitted and the flushing should stop.  The probe decides that rather
// than assuming it either way.
static void run_farfut(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int S = (2 * G) / 3;
  // NOT named FAR: that is a legacy Windows macro (windef.h defines it empty
  //  for far-pointer qualifiers), so 'const int FAR = ...' expands to
  //  'const int = ...' and MSVC rejects it.  Caught only by the Windows CI arm.
  const int far_gen = G + 50; // far beyond anything this run reaches
  Barrier b = Barrier::create_barrier(N);

  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, 1), 1);
  }
  if(!watch(at_gen(b, 1), "farfut", 30)) {
    exit(3);
  }

  // generation 2: rank 1 raises a far-future generation.  It still owes its
  //  arrival there, so the raise is legal (RULINGS.md A5), and nothing in
  //  this run ever reaches it.
  arrive_on(1, at_gen(b, far_gen), 0, 0, /*alter=*/1);
  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, 2), 1);
  }
  if(!watch(at_gen(b, 2), "farfut", 30)) {
    exit(3);
  }

  CounterSnap at_s{};
  std::vector<Event> prev(N, Event::NO_EVENT);
  for(int g = 3; g <= G; g++) {
    at_gen(b, g).arrive(1); // the owner inline
    for(int r = 1; r < N; r++) {
      GcArgs a{at_gen(b, g), 1, 1};
      prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
    }
    if(!watch(at_gen(b, g), "farfut", 30)) {
      printf("farfut: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  Event::merge_events(prev).wait();
  const CounterSnap end = snap(b);
  const GatherSnap gs = gsnap(b);
  const double fpg = double(end.flush - at_s.flush) / double(G - S);
  printf("farfut: N=%d gens=%d raise_names=%d flush/gen=%.2f readmissions=%llu"
         " over gens %d-%d\n",
         N, G, far_gen, fpg, gs.readmissions, S, G);
  fflush(stdout);
  if(fpg > 0.5) {
    printf("farfut: FAIL - the owner flushes every generation while a far-future"
           " raise is outstanding, on an arrival pattern that never changes,"
           " which RULINGS.md P1/P2 forbids\n");
    fflush(stdout);
    exit(5);
  }
  printf("farfut: PASS - %.2f flush/gen with a raise outstanding for generation %d"
         " (%llu re-admission(s))\n",
         fpg, far_gen, gs.readmissions);
  fflush(stdout);
}

// allalter (RULINGS.md P5) - AN ALTERATION MUST NOT COST THE FAST PATH FOR EVER.
//
// The contract: the arrival pattern is defined purely by which arrivals occur
// in which processes (P2), and no event may permanently remove a process from
// the fast path (P5).  So this program is owed scalability:
//
//   generation 1:  every rank raises the count by one, then everybody arrives
//   generation 2+: identical per-rank counts, for ever
//
// Before the fix every rank that altered carried an arrival floor for the rest
// of the barrier's life, so every arrival bypassed the tree and went straight
// to the owner.  With every rank altering there was no tree at all: O(N)
// messages per generation instead of O(log N), on a pattern that never
// changes.
//
// ORACLE: reports the owner receives per generation in a settled window.  With
// the tree it is bounded by the radix; without it, it is N-1.  The probe also
// requires bypass_readmissions != 0, so "the pattern settled" cannot be
// reported by a run that never re-admitted anybody.
static void run_allalter(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int S = (2 * G) / 3;
  Barrier b = Barrier::create_barrier(N);

  // generation 1: EVERY rank raises by one and makes its reserved arrival on
  //  the handle the call returned, then its own base arrival.
  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, 1), 1, /*use_ts=*/1, /*alter=*/1);
    arrive_on(r, at_gen(b, 1), 1);
  }
  if(!watch(at_gen(b, 1), "allalter", 60)) {
    printf("allalter: FAIL - stalled at generation 1\n");
    fflush(stdout);
    exit(3);
  }

  // every later generation expects N + N: the raises are persistent, so each
  //  rank owes two arrivals and the pattern never changes again.
  //
  // EVERY RANK WAITS AS WELL AS ARRIVES, and that is load-bearing rather than
  //  incidental.  A rank's arrival floor is dropped by
  //  prune_alter_state_locked, which runs when the rank learns a new
  //  watermark - and a rank that only ARRIVES never subscribes, so it never
  //  receives a trigger notification and never prunes.  (B01's reclaim pull
  //  covers that case only once every RECLAIM_PULL_THRESHOLD generations,
  //  which this run is far too short to reach.)  An earlier version of this
  //  probe had arrival-only ranks and measured 0 reports, 0 ts and 0
  //  re-admissions in BOTH arms: the floor could not expire, so there was
  //  nothing for the fix to do and nothing for the probe to see.
  CounterSnap at_s{};
  std::vector<Event> prev(N, Event::NO_EVENT);
  for(int g = 2; g <= G; g++) {
    // THE OWNER ARRIVES INLINE, as shrinklatch does.  Routing rank 0 through a
    //  waiting task as well left it blocked in that task while the driver was
    //  blocked in watch() on the same rank, and the probe hung at generation 2
    //  in BOTH arms - a probe fault, not a finding.
    at_gen(b, g).arrive(2);
    for(int r = 1; r < N; r++) {
      GcArgs a{at_gen(b, g), 2, 1}; // arrive twice, and wait: waiting is what
      prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]); // subscribes
    }
    if(!watch(at_gen(b, g), "allalter", 60)) {
      printf("allalter: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  Event::merge_events(prev).wait();
  const CounterSnap end = snap(b);
  const GatherSnap gs = gsnap(b);
  const double rpg = double(end.reports - at_s.reports) / double(G - S);
  const double tpg = double(end.ts - at_s.ts) / double(G - S);
  // THE ORACLE RUNS THE OTHER WAY from the first draft of this probe.  A
  //  COLLAPSED tree does not flood the owner with REPORTS - every rank is
  //  bypassing, so it sends a ts arrival instead and 'reports_received' goes
  //  to ZERO.  Reports are what a working tree produces.  The first version
  //  failed a healthy run and passed a collapsed one; both arms read 0.00 and
  //  it took the ts counter beside it to see why.
  printf("allalter: N=%d gens=%d reports/gen=%.2f ts/gen=%.2f readmissions=%llu"
         " over gens %d-%d\n",
         N, G, rpg, tpg, gs.readmissions, S, G);
  fflush(stdout);

  // THE RATE IS THE DEFECT; the counter is only coverage, so the rate is
  //  tested FIRST.  Checking re-admissions first made the pre-fix arm report
  //  "this run does not exercise P5" when what it had actually measured was
  //  P5 being violated.
  //
  // A working tree aggregates: the owner takes about one report per kid per
  //  generation and almost no ts arrivals.  A collapsed one is the reverse -
  //  no reports at all and roughly one ts arrival per rank.
  // THREE WAYS TO FAIL, and the third was missing.  A collapsed tree can
  //  present as no reports at all (every rank on the ts path), or as TOO MANY
  //  reports - every rank reporting DIRECT to the owner rather than
  //  aggregating.  A direct report is still a BarrierReportMessage, so
  //  'reports_received' reads about N-1 and sails past a "too few" test.  The
  //  noreadmit arm did exactly that: the rate looked healthy at ~7.00 and only
  //  the re-admission counter caught it.  A healthy tree gives about the
  //  radix, so cap it.
  const double radix_cap = 3.0; // radix 2 plus slack for a straggling generation
  if((rpg < 1.0) || (rpg > radix_cap) || (tpg > double(N - 2))) {
    printf("allalter: FAIL - %.2f reports/gen and %.2f ts/gen at %d ranks: the tree"
           " collapsed, so an alteration cost every rank the fast path"
           " permanently, which RULINGS.md P5 forbids\n",
           rpg, tpg, N);
    fflush(stdout);
    exit(5);
  }
  // ... and only then the coverage guard: a run that never re-admitted anybody
  //  has not exercised the mechanism, whatever the rate says.
  if(gs.readmissions == 0) {
    printf("allalter: INCOMPLETE - the message rates are healthy but no node was ever"
           " re-admitted, so this run did not exercise P5\n");
    fflush(stdout);
    exit(7);
  }
  printf("allalter: PASS - %.2f reports/gen, %.2f ts/gen, %llu re-admission(s)\n", rpg,
         tpg, gs.readmissions);
  fflush(stdout);
}

// ovdec (R8-01) - A FUTURE DECREMENT HANGS UNDER A PLAN THAT EXCLUDES AN
// OVERSIZED RANK.
//
// Two tests weigh a plan's prediction against the count, and neither counted
// the share of a node EXCLUDED for being oversized:
//   - retire_at_negative_step_locked compares 'subtree_quota';
//   - build_new_plan_locked's over-predict decline compares 'total'.
// The excluded node's recorded amount IS part of expected() but is in neither
// sum, so both tests pass by exactly that share.  A decrement naming a FUTURE
// generation then leaves an over-predicting plan live; the excluded node's
// reports are exempt at or below its recorded amount, so nothing else
// notices, and the relay holding the cancelled arrival waits for ever.
//
// R7-01 taught the SLACK VALVE about the excluded share.  These two were not
// taught - same family, one test over.
//
// THE PROGRAM IS LEGAL.  Rank N-1 raises twice and makes each raise's reserved
// arrival on the handle that raise returned (RULINGS.md A5); later generations
// may use any handle, so rank 1 carries the large count on plain handles from
// generation 2 (RULINGS.md A2/P2).  Lowering needs no owed arrival and may
// name a future generation on another rank's behalf.
static void run_ovdec(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 30;
  const int S = G / 2;    // the plan has long settled by here
  const int LOW = S + 5;  // the lowered generation, far enough ahead to matter
  const int leaf = N - 4; // a leaf under a relay; it stops arriving at LOW
  const int alt = N - 1;  // the rank that raises, and later lowers

  Barrier b = Barrier::create_barrier((unsigned)N);
  // D = 2*INT_MAX + 4, so one rank's per-generation share lands above UINT32_MAX
  // and the plan must exclude it.
  const unsigned long long D = 2ULL * (unsigned long long)INT_MAX + 4ULL;
  const unsigned long long expected = (unsigned long long)N + D;

  printf("ovdec: N=%d gens=%d expected=%llu/gen, rank 1 carries %llu, lowering gen %d\n",
         N, G, expected, D + 2, LOW);
  fflush(stdout);

  // generation 1: three raises by 'alt', each with its own reserved arrival on
  //  the handle it returned.
  arrive_on(alt, at_gen(b, 1), 1, /*use_ts=*/1, /*alter=*/INT_MAX);
  arrive_on(alt, at_gen(b, 1), 1, /*use_ts=*/1, /*alter=*/INT_MAX);
  arrive_on(alt, at_gen(b, 1), 1, /*use_ts=*/1, /*alter=*/4);
  for(int r = 0; r < N; r++) {
    if((r != alt) && (r != 1)) {
      arrive_on(r, at_gen(b, 1), 1);
    }
  }
  {
    // rank 1 makes up the rest, which puts it over the quota a plan can hold
    OvArgs ov{at_gen(b, 1), expected - 3ULL - (unsigned long long)(N - 2)};
    cpu(1).spawn(OV_ARRIVE, &ov, sizeof(ov)).wait();
  }
  if(!watch(at_gen(b, 1), "ovdec", 60)) {
    printf("ovdec: FAIL - stalled at generation 1\n");
    fflush(stdout);
    exit(3);
  }

  for(int g = 2; g <= G; g++) {
    const bool lowered = (g >= LOW);
    if(g == S) {
      // lower a FUTURE generation on the leaf's behalf, while the watermark is
      //  still well below it.  No arrival is owed for a decrement.
      arrive_on(alt, at_gen(b, LOW), 0, 0, /*alter=*/-1);
    }
    const unsigned long long want = expected - (lowered ? 1ULL : 0ULL);
    // A DEVIATION IMMEDIATELY BEFORE THE LOWERED GENERATION.  Without one the
    //  pattern never changes around the decrement, so no gathering is ever
    //  declared there and no rebuild is proposed - which leaves the
    //  over-predict decline in build_new_plan_locked unexercised.  It only
    //  bites when the evidence is OLDER than the decrement: counts gathered at
    //  g, installed at g+1 where expected() has just dropped.  Swapping one
    //  arrival between two tree ranks keeps the total exact while making the
    //  shape differ, which is what declares the gathering.
    const bool deviate = (g == (LOW - 1));
    unsigned long long others = 0;
    for(int r = 0; r < N; r++) {
      if((r == 1) || (r == alt)) {
        continue;
      }
      if(lowered && (r == leaf)) {
        continue; // its arrival is the one that was cancelled
      }
      int cnt = 1;
      if(deviate && (r == 2)) {
        cnt = 2;
      } else if(deviate && (r == 3)) {
        cnt = 0;
      }
      if(cnt > 0) {
        arrive_on(r, at_gen(b, g), cnt);
      }
      others += (unsigned long long)cnt;
    }
    OvArgs ov{at_gen(b, g), want - others};
    cpu(1).spawn(OV_ARRIVE, &ov, sizeof(ov)).wait();
    if(!watch(at_gen(b, g), "ovdec", 60)) {
      printf("ovdec: FAIL - stalled at generation %d (the lowered generation is %d)."
             "  A decrement naming a future generation left a plan live that"
             " over-predicts by the excluded rank's share, and the relay holding"
             " rank %d's cancelled arrival is gated for ever\n",
             g, LOW, leaf);
      fflush(stdout);
      exit(3);
    }
  }
  const GatherSnap gs = gsnap(b);
  printf("ovdec: retires=%llu declined=%llu overpred=%llu\n", gs.retires, gs.declined,
         gs.overpred);
  fflush(stdout);
  // WHAT EACH HALF OF R8-01'S FIX IS WORTH, measured rather than asserted:
  //
  //   - the PLAN-LIFETIME test is load-bearing.  Revert it and this probe
  //     stalls at the lowered generation (exit 3).
  //   - the OVER-PREDICT DECLINE fires here (overpred >= 1) but its absence
  //     does not hang THIS program: the lifetime test catches the same plan
  //     one step later.  It is kept because the two act at different moments
  //     - the decline stops an over-predicting plan being INSTALLED, the
  //     lifetime test stops one STAYING live - and installing a plan already
  //     known to over-predict is the precondition for the hang.
  //
  //  Requiring overpred != 0 keeps the second half honest: if a later change
  //  stops the decline firing, this says so instead of passing quietly.  In a
  //  build with that half deliberately reverted, exit 7 IS the expected
  //  discriminating result.
  if(gs.overpred == 0) {
    printf("ovdec: the over-predict decline never fired (overpred=0).  On a clean"
           " build that is a COVERAGE REGRESSION - the probe no longer reaches the"
           " second half of the R8-01 fix.  On a build with that half reverted it"
           " is the expected result.  The hang itself is covered either way:"
           " revert the plan-lifetime test and this stalls at exit 3\n");
    fflush(stdout);
    exit(7);
  }
  printf("ovdec: PASS - a future decrement under a plan with an excluded rank still"
         " completes (%d generations), and the over-predict decline fired %llu"
         " time(s)\n",
         G, gs.overpred);
  fflush(stdout);
}

// relocflush (R8-02) - A REPEATED PATTERN THAT NEVER SETTLES.
//
// RULINGS.md P1/P2: if the per-process arrival counts repeat, the fast path is
// owed, whatever route the arrivals take.  Here they repeat exactly and the
// owner flushes EVERY generation for the life of the barrier.
//
// Cause: once the owner has altered it is in 'ts_bypass_nodes', and the plan
// builder skipped every node in that set.  The set exists because an altering
// node's local_total stops growing, so a quota would be unreachable - but that
// argument does not apply to the owner, whose gathering-map entry is
// accounted(), i.e. exactly the arrivals OTHER nodes relocated to it.  Those
// carry no timestamp and are perfectly reachable.  Excluded, the owner's quota
// was pinned at 0, so every relocated arrival read as an over-arrival.
//
// ORACLE: flushes per generation over a steady window.  Pre-fix 1.00, post 0.00.
static void run_relocflush(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int S = (2 * G) / 3; // measure only once the plan has long settled
  Barrier b = Barrier::create_barrier(N);

  // generation 1: THE OWNER alters, and makes its reserved arrival on the
  //  handle the call returned (RULINGS.md A5).  The raise is persistent, so
  //  every later generation expects N+1 too.
  arrive_on(0, at_gen(b, 1), 1, /*use_ts=*/1, /*alter=*/1);
  arrive_on(0, at_gen(b, 1), 1);
  for(int r = 1; r < N; r++) {
    arrive_on(r, at_gen(b, 1), 1);
  }
  if(!watch(at_gen(b, 1), "relocflush", 30)) {
    exit(3);
  }

  CounterSnap at_s{};
  for(int g = 2; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    // rank 1's arrival is deferred on an event hosted BY THE OWNER, so it is
    //  relocated there (R5-10(c)) and lands in the owner's accounted().
    rpc_event_id.store(0);
    cpu(0).spawn(RPC_MAKE, nullptr, 0).wait();
    Event owner_ev = Event::NO_EVENT;
    owner_ev.id = (realm_id_t)rpc_event_id.load();
    arrive_on(0, bg, 2); // its own, plus the one its raise added
    arrive_on(1, bg, 1, 0, 0, -1, owner_ev);
    for(int r = 2; r < N; r++) {
      arrive_on(r, bg, 1);
    }
    usleep(2000);
    cpu(0).spawn(RPC_FIRE, nullptr, 0).wait();
    if(!watch(bg, "relocflush", 30)) {
      printf("relocflush: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  const CounterSnap end = snap(b);
  const double fpg = double(end.flush - at_s.flush) / double(G - S);
  printf("relocflush: N=%d gens=%d flush/gen=%.2f over gens %d-%d\n", N, G, fpg, S, G);
  fflush(stdout);
  if(fpg > 0.5) {
    printf("relocflush: FAIL - the owner flushes every generation on an arrival"
           " pattern that never changes, which RULINGS.md P1/P2 forbids\n");
    fflush(stdout);
    exit(5);
  }
  printf("relocflush: PASS - the pattern settles (%.2f flush/gen)\n", fpg);
  fflush(stdout);
}

// relocswitch - THE GUARD ON A PREMISE, no longer a reproducer.
//
// WHAT CHANGED.  This probe was written as the reproducer for the R7-03b
// follow-up hang, which needed a plan-path arrival to be FORWARDED to the
// owner: R5-10(c) sent a deferred arrival there when its precondition lived
// at the owner.  That forward has since been removed - see the comment at its
// old site in barrier_impl.cc, and 'relocall' for the measurement that
// justified removing it.  With no forward, the scenario below cannot put an
// arrival on the owner's 'reloc_total', so the hang it reproduced is
// unreachable and the probe no longer discriminates: its mutation arm
// (mutate_reloc.py relocrev, the owner self-flush back on 'local_total') is
// now a NO-OP, because 'reloc_total' is identically 0 on the plan path and
// accounted() == local_total there.
//
// Both arms agreeing is the signature of a dead probe, so it is not left to
// stand as though it still proved something.  It is retargeted instead.
//
// WHAT IT GUARDS NOW.  The premise itself.  'accounted()' is still written in
// place of 'local_total' at all three quota tests, deliberately, as stated at
// barrier_impl.cc's non-owner test: the two are equal only because of how
// arrivals are ROUTED today, not because of anything those tests do.  This
// probe builds the scenario that would relocate if any forward came back -
// a tree installed first, then a precondition hosted on the owner - and
// asserts that NOTHING reaches 'reloc_total' on the plan path.
//
// So it fails in exactly the case that matters: the day a forward to the
// owner is reintroduced, this probe fires and says the quota tests must be
// re-examined, instead of a hang being rediscovered by review a second time.
// The liveness check is kept too - the scenario must still complete.
//
// (Historical note, kept because it explains the shape of the test:)
// THE ORIGINAL HANG.
//
// R5-10(c): a deferred arrival whose precondition lives AT THE OWNER is
// forwarded there, and the owner credits it to its own total.  The relocating
// node therefore never grows its own 'local_total', so the quota its plan gave
// it is unreachable and its PARENT waits on rule 1's child-wait for ever.  The
// only thing that unsticks that is the owner noticing its own total has passed
// its quota and fanning a flush: check_bypass_slack_locked and the
// install-time audit both read 'ts_acc' and a relocated arrival has no ts
// stream, and the receipt valve never runs because no report arrives.
//
// Splitting relocated arrivals into 'reloc_total' while leaving that test on
// 'local_total' removed the detector, and this scenario hangs.  Found by
// adversarial review, not by the suite.
//
// WHY remoteprecond DOES NOT CATCH IT: that probe builds a true halo, so every
// rank waits on a NEIGHBOUR's event and no precondition is ever the owner's.
// It also never changes pattern - it relocates from generation 1, so the plan
// is built already knowing, and the transition that breaks is unreachable.
// This probe installs a real tree FIRST and starts relocating afterwards.
static void run_relocswitch(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 24;
  const int S = G / 3; // steady first, so a tree with real relays installs
  // the relocating rank must be a LEAF under a RELAY, or there is no stranded
  //  parent to hang.  With radix 2 and tv = [0,1,2,3], kids(0) = {1,2} and
  //  kids(1) = {3}, so the last rank is the one to move.
  const int mover = N - 1;
  Barrier b = Barrier::create_barrier(N);

  for(int g = 1; g < S; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "relocswitch", 30)) {
      printf("relocswitch: FAIL - stalled in the STEADY phase at generation %d,"
             " before relocation starts\n",
             g);
      fflush(stdout);
      exit(3);
    }
  }
  usleep(200000);

  for(int g = S; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    // the precondition is hosted ON THE OWNER, which is what makes the
    //  mover's arrival relocate rather than defer locally
    rpc_event_id.store(0);
    cpu(0).spawn(RPC_MAKE, nullptr, 0).wait();
    Event owner_ev = Event::NO_EVENT;
    owner_ev.id = (realm_id_t)rpc_event_id.load();
    for(int r = 0; r < N; r++) {
      if(r == mover) {
        arrive_on(r, bg, 1, 0, 0, -1, owner_ev);
      } else {
        arrive_on(r, bg, 1);
      }
    }
    usleep(2000);
    cpu(0).spawn(RPC_FIRE, nullptr, 0).wait();
    if(!watch(bg, "relocswitch", 30)) {
      printf("relocswitch: FAIL - stalled at generation %d.  Rank %d's arrival was"
             " relocated to the owner, so its own local_total never moved and its"
             " parent is still waiting on a child that will never speak; nothing"
             " flushed because the owner's quota test did not count the relocated"
             " arrival\n",
             g, mover);
      fflush(stdout);
      exit(3);
    }
  }
  // THE PREMISE.  No plan-path arrival may be credited to 'reloc_total'.
  //  This is what makes accounted() == local_total on this path, and the
  //  three quota tests are written on accounted() precisely so that they stay
  //  correct if it ever stops holding.  Assert it rather than assume it.
  const unsigned long long reloc = snap(b).reloc;
  if(reloc != 0) {
    printf("relocswitch: FAIL - %llu arrival(s) reached reloc_total on the PLAN"
           " path.  A forward to the owner has been reintroduced, so accounted()"
           " and local_total have parted company: re-examine all three quota"
           " tests and the D7 pool bound before this is shipped (the R7-03b"
           " follow-up hang lived here)\n",
           reloc);
    fflush(stdout);
    exit(5);
  }
  printf("relocswitch: PASS - the scenario completes (%d generations, rank %d"
         " with a precondition on the owner from generation %d) and nothing"
         " reached reloc_total on the plan path\n",
         G, mover, S);
  fflush(stdout);
}

static void run_remoteprecond(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 30;
  Barrier b = Barrier::create_barrier(N);
  std::vector<Event> ev(N);
  for(int g = 1; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    // A TRUE HALO: every rank hosts an event and waits on its NEIGHBOUR's, so
    //  for every rank the precondition is neither its own nor the owner's.
    //  Sharing one host instead leaves the host and the owner on other paths,
    //  and the tree then survives even unfixed.
    for(int r = 0; r < N; r++) {
      rpc_event_id.store(0);
      cpu(r).spawn(RPC_MAKE, nullptr, 0).wait();
      ev[r].id = (realm_id_t)rpc_event_id.load();
    }
    for(int r = 0; r < N; r++) {
      arrive_on(r, bg, 1, 0, 0, -1, ev[(r + 1) % N]);
    }
    usleep(2000);
    for(int r = 0; r < N; r++) {
      cpu(r).spawn(RPC_FIRE, nullptr, 0).wait();
    }
    if(!watch(bg, "remoteprecond", 30)) {
      exit(3);
    }
  }
  usleep(300000);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  size_t kids = 0;
  // int64_t, not uint32_t: 'cur_plan.quota' widened with S4 because an owner's
  //  own quota is not bounded by the wire's u32.  This value IS this probe's
  //  oracle, so narrowing it would make the probe read the wrong number in
  //  precisely the case S4 exists for.
  int64_t quota = 0;
  uint64_t reports = 0;
  {
    AutoLock<> lock(impl->mutex);
    kids = impl->cur_plan.kids.size();
    quota = impl->cur_plan.quota;
    reports = impl->counters.reports_received;
  }
  printf("remoteprecond: N=%d gens=%d owner_quota=%lld owner_kids=%zu reports=%llu\n", N,
         G, (long long)quota, kids, (unsigned long long)reports);
  fflush(stdout);
  // THE ORACLE is the owner's own quota.  Relocating every arrival credits them
  //  all to the owner, so its quota becomes the whole barrier and the tree has
  //  nothing left to aggregate.
  if((quota >= (int64_t)N) || (kids == 0)) {
    printf("remoteprecond: FAIL - the plan collapsed onto the owner (quota=%lld of N=%d,"
           " kids=%zu): arrivals bypassed the tree\n",
           (long long)quota, N, kids);
    fflush(stdout);
    exit(5);
  }
  printf("remoteprecond: PASS - the tree survived a remote-precondition pattern\n");
}

////////////////////////////////////////////////////////////////////////
// advpast (contract rule B1)

// B1 - ADVANCING PAST THE LAST PHASE RETURNS NO_BARRIER.  A barrier handle
//  carries its generation in a bitfield, so there is a last phase and the
//  question is what the API does at it.  The contract says advance_barrier
//  returns NO_BARRIER rather than wrapping to generation 0 - wrapping would
//  silently alias the LAST phase onto the FIRST, and an arrival meant for the
//  end of a program would land on a generation that has already triggered.
//  Nothing in the tree tested this, which is how it stayed a gap through five
//  review rounds while MAX_PHASES itself was being argued over (R5-10(a)).
//
// This is a pure function of the handle: no runtime traffic, no other rank.
static void run_advpast(void)
{
  Barrier b = Barrier::create_barrier(1);
  ID at_max(b);
  at_max.barrier_generation() = Barrier::MAX_PHASES;
  Barrier last = at_max.convert<Barrier>();
  Barrier past = last.advance_barrier();
  printf("advpast: MAX_PHASES=%llu  advance(last)=%llx\n",
         (unsigned long long)Barrier::MAX_PHASES, (unsigned long long)past.id);
  if(past.exists() || (past.id != Barrier::NO_BARRIER.id)) {
    printf("advpast: FAIL - advancing past the last phase returned a usable"
           " handle instead of NO_BARRIER\n");
    fflush(stdout);
    exit(5);
  }
  // ... and the phase BELOW the last one must still advance, or the check
  //  above would pass on a handle that simply never advances at all.
  ID below(b);
  below.barrier_generation() = Barrier::MAX_PHASES - 1;
  Barrier ok = below.convert<Barrier>().advance_barrier();
  if(!ok.exists() || (ID(ok).barrier_generation() != Barrier::MAX_PHASES)) {
    printf("advpast: FAIL - the phase below the last one did not advance"
           " (gen=%u)\n",
           unsigned(ID(ok).barrier_generation()));
    fflush(stdout);
    exit(5);
  }
  printf("advpast: PASS - the last phase returns NO_BARRIER, the one below"
         " advances\n");
}

////////////////////////////////////////////////////////////////////////
// redbig (contract rule D6)

// D6 - A COUNT ABOVE INT_MAX *WITH* A REDUCTION VALUE IS REFUSED.  An
//  ordinary oversized count is legal and is split into INT_MAX-sized pieces,
//  because the wire delta is a signed int.  A reduction value may not be
//  split with it: the value is applied once per CALL, splitting zeroes
//  'reduce_value_size' for the later pieces, and 'reduce_value_size' is an
//  input to the routing decision - so the two halves of one call would travel
//  by two different protocols into two different accumulators.  The contract
//  therefore refuses the call rather than splitting it, and this probe is the
//  one that shows the refusal actually happens.
//
// PASSES BY DYING (expect_abort).  A clean exit here means the oversized
//  reduction arrival was accepted and silently split.
static void run_redbig(void)
{
  int init = 0;
  const unsigned too_big = static_cast<unsigned>(INT_MAX) + 1u;
  // EXPECT THE WHOLE COUNT.  Creating this barrier with a small expected
  //  count would make the arrival over-arrive, and over-arrival aborts too -
  //  so the probe would "pass by dying" for a reason that has nothing to do
  //  with the rule under test, and would keep passing with the rule removed.
  //  (It did: the first version of this probe aborted on both arms.)  Sized
  //  this way, a run without the guard splits the call and SURVIVES.
  Barrier b = Barrier::create_barrier(too_big, REDOP_SUM, &init, sizeof(init));
  int one = 1;
  printf("redbig: arriving with count=%u (> INT_MAX) and a reduction value -"
         " this must abort the job\n",
         too_big);
  fflush(stdout);
  b.arrive(too_big, Event::NO_EVENT, &one, sizeof(one));
  // reaching here at all is the failure: without the guard the call is split
  //  into an INT_MAX piece carrying the reduction value and a 1 piece without
  //  it, which is the two-protocols-two-accumulators case the rule forbids.
  (void)watch(b, "redbig", 10);
  printf("redbig: FAIL - an oversized count with a reduction value was"
         " accepted and split\n");
  fflush(stdout);
  exit(5);
}

////////////////////////////////////////////////////////////////////////
// zerocount (RULE 9, contract rule A5)

// RULE 9 - THE EXPECTED COUNT MAY NEVER REACH ZERO OR GO BELOW IT.  A
//  negative alteration is a legitimate way to shrink a barrier, but it may
//  not shrink it out of existence: an expected count of zero would make the
//  generation trigger on no arrivals at all, and zero is also the "not yet
//  known" sentinel elsewhere in the implementation, so a real zero and an
//  unknown become indistinguishable.  The runtime refuses the alteration and
//  dies rather than carrying either meaning forward.
//
// PASSES BY DYING (expect_abort).  A clean exit means the count was driven to
//  zero and the job carried on with a barrier nobody has to arrive at.
// zerocreate: event.h says create_barrier()'s count MUST BE POSITIVE.
//
// A SEPARATE MODE, NOT A 'bigcount' VARIANT, and that is the point.  The check
//  was written as 'bigcount -variant 6', but 'bigcount' needs >= 2 ranks for
//  its own reasons, so under the single-rank ctest the whole mode SKIPPED and
//  the probe never ran - for the life of the rule.  Creating a barrier needs
//  no ranks, so this runs wherever ctest runs.
//
// PASSES BY DYING (expect_fatal).  A clean exit here means a zero-count
//  barrier was created, which has no defined meaning: there is nothing for a
//  generation to wait for, and zero is what Realm uses internally for "not
//  yet known", so the failure would surface far away as a generation that
//  never triggers.
static void run_zerocreate(void)
{
  printf("zerocreate: creating a barrier with a zero arrival count - this must"
         " abort the job\n");
  fflush(stdout);
  Barrier b = Barrier::create_barrier(0);
  (void)b;
  printf("zerocreate: FAIL - a barrier with a zero arrival count was created\n");
  fflush(stdout);
  exit(5);
}

// futzero: rule 9 AT THE TRIGGER, which is a different check from zerocount's.
//
// Round 6 split rule 9 in two.  At APPLY time only the next generation to
//  trigger is fatal; a FUTURE generation left non-positive is counted and
//  logged but allowed, because "a correct program reaches this too, and the
//  trigger test is what decides" (barrier_impl.cc, the transient_nonpositive
//  arm).  So the trigger-time 'expected <= 0' check is the ONLY thing standing
//  between a future generation driven to zero and a generation that fires
//  having had no arrivals at all.
//
// Nothing tested it.  Deleting that check left every in-tree test passing,
//  including zerocount - which drives the count to zero at the CURRENT
//  generation and therefore never reaches the trigger path at all.
//
// Here gen 3's count goes to zero while gens 1 and 2 are still running, which
//  the apply-time rule permits.  Gens 1 and 2 then trigger normally, gen 3
//  becomes next with a count of zero, and the trigger test must refuse it.
//
// PASSES BY DYING (expect_fatal).  A clean exit means a generation triggered
//  with no arrivals.
static void run_futzero(void)
{
  Barrier b = Barrier::create_barrier(1);
  // a FUTURE generation - the apply-time check covers only watermark+1, so
  //  this is allowed to sit non-positive until gen 3 is actually reached
  at_gen(b, 3).alter_arrival_count(-1);
  printf("futzero: gen 3 expects 0 while gens 1-2 still run - reaching gen 3"
         " must abort the job\n");
  fflush(stdout);
  for(int g = 1; g <= 2; g++) {
    at_gen(b, g).arrive(1);
    if(!watch(at_gen(b, g), "futzero", 10)) {
      printf("futzero: FAIL - generation %d never triggered, so the probe never"
             " reached gen 3\n",
             g);
      fflush(stdout);
      exit(5);
    }
  }
  // GEN 3 NEEDS A GENERATION RECORD TO BE EVALUATED AT ALL.  check_triggers
  //  walks the map of EXISTING records and only tests the one at watermark+1,
  //  so a generation nobody has touched is never put to the trigger test - it
  //  simply never fires, which is a hang rather than a refusal.  The first
  //  version of this probe stopped here and timed out in BOTH arms, proving
  //  nothing.  Arriving creates the record; the rule is about the COUNT being
  //  non-positive, not about the arrival tally, so the check still decides.
  at_gen(b, 3).arrive(1);
  watch(at_gen(b, 3), "futzero", 10);
  printf("futzero: FAIL - a generation whose count was driven to zero was"
         " allowed to trigger with no arrivals\n");
  fflush(stdout);
  exit(5);
}

static void run_zerocount(void)
{
  Barrier b = Barrier::create_barrier(1);
  printf("zerocount: altering -1 on a barrier expecting 1 - this must abort"
         " the job\n");
  fflush(stdout);
  b.alter_arrival_count(-1);
  // the owner applies its own alteration inline, so if we are still here the
  //  count was accepted
  if(!watch(b, "zerocount", 10)) {
    printf("zerocount: FAIL - no abort, and the generation never triggered\n");
    fflush(stdout);
    exit(5);
  }
  printf("zerocount: FAIL - an alteration drove the expected count to zero and"
         " the job survived\n");
  fflush(stdout);
  exit(5);
}

////////////////////////////////////////////////////////////////////////
// planreturn (R6-01)

// R6-01 - A PATTERN THAT RETURNS TO AN EARLIER PLAN.  The arrival
//  distribution goes A (everyone one) -> B (one rank's arrival moved to a
//  neighbour) -> A again.  That is an ordinary thing for a program to do: a
//  phase changes the work split and then changes it back.
//
//  R5-02 gave the owner two plan-hash slots so that an ALTERNATING pattern
//  would stop resetting the gathering backoff.  The slots answer "did this
//  gathering teach us anything", and that is the right question for the
//  backoff - but the install was asking them too.  A gathering that matches
//  the PREVIOUS slot means the nodes are holding a DIFFERENT plan, so
//  skipping it leaves them there: after the return, plan B stayed live and
//  the owner flushed every generation for the rest of the barrier's life.
//
//  The oracle is the owner's flush rate in the window AFTER the return.  A
//  converged tree flushes rarely; the bug pins it at one per generation.
static void run_planreturn(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 240;
  const int S1 = G / 4; // A -> B
  const int S2 = G / 2; // B -> A, the return
  const int from = 1;
  const int to = 2;
  Barrier b = Barrier::create_barrier(N);
  // plan B moves 'from's arrival to 'to'; A is one arrival each
  auto count_of = [&](int r, int g) {
    if((g >= S1) && (g < S2)) {
      if(r == from) {
        return 0;
      }
      if(r == to) {
        return 2;
      }
    }
    return 1;
  };
  CounterSnap at_ret{};
  for(int g = 1; g <= G; g++) {
    for(int r = 0; r < N; r++) {
      const int c = count_of(r, g);
      if(c <= 0) {
        continue;
      }
      if(r == 0) {
        at_gen(b, g).arrive(c);
      } else {
        // the HANDLE carries the generation; arrive_on's 4th argument is
        //  use_ts, not a generation
        arrive_on(r, at_gen(b, g), c);
      }
    }
    if(!watch(at_gen(b, g), "planreturn", 30)) {
      exit(3);
    }
    // measure from a little after the return, so the one rebuild the return
    //  legitimately costs is not counted against it
    if(g == (S2 + (G / 8))) {
      at_ret = snap(b);
    }
  }
  const CounterSnap end = snap(b);
  const int window = G - (S2 + (G / 8));
  const double flush_per_gen = double(end.flush - at_ret.flush) / window;
  printf("planreturn: N=%d gens=%d A..%d B..%d A..%d | after the return:"
         " flush=%llu over %d gens (%.2f/gen) rebuilds=%llu declined=%llu\n",
         N, G, S1, S2, G, end.flush - at_ret.flush, window, flush_per_gen,
         end.rebuilds - at_ret.rebuilds, end.declined - at_ret.declined);
  print_owner_counters(b, "planreturn");
  fflush(stdout);
  // A CONVERGED TREE BARELY FLUSHES.  The bug holds this at 1.00/gen; the
  //  control patterns in the review sit at 0.00-0.10.
  if(flush_per_gen > 0.25) {
    printf("planreturn: FAIL - the owner is still flushing %.2f times per"
           " generation after the pattern returned: the plan the nodes hold"
           " was never replaced\n",
           flush_per_gen);
    fflush(stdout);
    exit(5);
  }
  printf("planreturn: PASS - the tree reconverged after the pattern returned\n");
}

////////////////////////////////////////////////////////////////////////
// crossgen (rule 9, decided at the trigger)

// A DECREMENT THAT CANCELS A RAISE FROM AN EARLIER GENERATION.  Node 1 raises
//  the count at generation 1 and holds its reserved arrival on the returned
//  handle.  At generation 2 it wants the count back, so it issues the
//  matching decrement there - on generation 2's handle, which carries no
//  branch, because a timestamp belongs to the generation it was made for.
//
//  Delivered out of order at the owner, the decrement lands first and
//  generation 2's count is briefly non-positive.  Rule 9 used to abort on
//  exactly that, which left the client no legal way to cancel a raise from a
//  later generation: there is no handle descended from the raise to chain to.
//  The count is now judged where it matters, at the trigger, and the dip is
//  tolerated because generation 2 cannot be reached until generation 1 has
//  triggered - which it cannot do until the raise has landed.
//
//  Uses the white-box delivery harness so the ORDER is chosen rather than
//  hoped for.
static void run_crossgen(void)
{
  if(Network::my_node_id != 0) {
    return;
  }
  const unsigned base = 1;
  Barrier b = Barrier::create_barrier(base);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  const Barrier::timestamp_t TR = (Barrier::timestamp_t(1) << 48) + 7;
  printf("crossgen: base=%u - a +1 at gen 1 cancelled by a -1 at gen 2,"
         " decrement delivered FIRST\n",
         base);
  fflush(stdout);
  // NO LOCK HERE: these entry points take the mutex themselves, exactly as
  //  the white-box 'deliver' helper above relies on.
  //  the decrement for generation 2 arrives before the raise it cancels, so
  //  expected(2) is transiently non-positive
  impl->handle_remote_alter(1, 2, -1, 0, 0, 0, no_limit());
  //  then the raise for generation 1, carrying its own timestamp
  impl->handle_remote_alter(1, 1, +1, TR, 0, 0, no_limit());
  printf("crossgen: both alterations applied, out of order, without aborting\n");
  fflush(stdout);
  // generation 1 now expects 2: node 1's reserved arrival on the raised
  //  handle, and the owner's own
  impl->handle_remote_ts_arrival(1, 1, 1, TR, 0, false, no_limit());
  at_gen(b, 1).arrive(1);
  if(!watch(at_gen(b, 1), "crossgen", 20)) {
    printf("crossgen: FAIL - generation 1 never triggered\n");
    fflush(stdout);
    exit(5);
  }
  // and generation 2 is back to the base count, satisfied by one arrival
  at_gen(b, 2).arrive(1);
  if(!watch(at_gen(b, 2), "crossgen", 20)) {
    printf("crossgen: FAIL - generation 2 never triggered: the decrement and"
           " the raise did not net out\n");
    fflush(stdout);
    exit(5);
  }
  printf("crossgen: PASS - the transient was tolerated and both generations"
         " triggered at the right counts\n");
}

////////////////////////////////////////////////////////////////////////
// oversized (R6-02)

// R6-02 - A NODE WHOSE COUNT WILL NOT FIT IN A QUOTA.  A plan quota is a
//  uint32, so a node making 2^32 or more arrivals for one generation cannot
//  be given one.  R5-10(b) excludes just that node rather than refusing the
//  whole plan, which was right - but an excluded node has no plan edge, so it
//  reports DIRECT, and a direct report opened the owner's valve.  The owner
//  then entered flush EVERY generation for the life of the barrier, which is
//  most of what having a plan was supposed to avoid.  A ts-bypassing node
//  never meets that valve because its arrivals take the ts path; an oversized
//  node has no such path.
//
//  THE ARITHMETIC, because it has to balance exactly or nothing triggers.
//  Base count is N (one per rank).  The owner raises it by D = 2^32 + 2,
//  which takes three alterations (INT_MAX, INT_MAX, 4) and so owes three
//  reserved arrivals, each on the handle its own alteration returned.
//  Alterations are persistent, so from generation 1 on, expected = N + D.
//
//    generation 1   owner 1 + 3 reserved = 4, others 1 each,
//                   fat = N + D - 4 - (N-2) = D - 3 + 1 = 2^32
//    later gens     owner 1, others 1 each,
//                   fat = N + D - 1 - (N-2) = D + 1 = 2^32 + 3
//
//  Either way the fat rank's count for the generation is at least 2^32, which
//  is what puts it past a uint32 quota.  The flush rate is measured well
//  after the plan has settled.
// KNOWN CONTRACT VIOLATION AT GENERATION 1, LEFT IN DELIBERATELY (R7-12).
//
//  event.h requires the arrivals a +k raise ADDS to be made on the handle that
//  raise returned, or one descended from it.  Here the owner raises
//  2*INT_MAX+4 across h1/h2/h3 and the fat rank makes most of those arrivals
//  on a PLAIN handle, so generation 1 is not a legal program.  Generations 2
//  and up are fine: the raise is persistent and no handle exists for them, so
//  plain arrivals are the only thing that can be made.
//
//  WHY IT IS NOT FIXED HERE.  The arithmetic does not close.  h1 and h2 each
//  need INT_MAX+1 arrivals and h3 needs 5, so the handles must absorb D+3
//  arrivals; the owner supplies 3 reserves, leaving the fat rank owing D, but
//  its share of 'expected' is only D-2.  Making it legal means moving who owes
//  LEGAL AS OF ROUND 8.  This probe used to make three SIBLING alterations
//  off 'b', which is illegal: an arrival on one sibling says nothing about
//  the others (RULINGS.md A2), so the handles needed D+3 arrivals against an
//  expected of N+D.  Round 7 recorded that as an arithmetic that "does not
//  close" and concluded no legal shape existed.  That was wrong, and round 8
//  said so: CHAINING the alterations makes h3 descend from all three, so D+1
//  arrivals on h3 discharge the whole raise exactly.
//
//  The owner discharges its raise at generation 1; from generation 2 a
//  DIFFERENT rank carries the large count on plain handles, which is what
//  puts a node in the tree's evidence with a count no quota can hold.  The
//  owner cannot be that node - once it has altered its arrivals bypass the
//  tree - which is why the carrier has to change after generation 1.
//
//  This probe and 'ovshift' caught BOTH failed attempts at R7-01, so the
//  reshape is verified against those same two regressions rather than only
//  against a green run.
static void run_oversized(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int S = G / 2; // measure only once the plan has long since settled
  const int fat = 1;   // a non-owner: an altering owner bypasses anyway
  Barrier b = Barrier::create_barrier((unsigned)N);
  // THE ALTERATIONS ARE CHAINED, AND THAT IS WHAT MAKES THIS PROGRAM LEGAL.
  //
  //  They used to be three SIBLINGS off 'b'.  An arrival on one sibling says
  //  nothing about the others (RULINGS.md A2), so h1 and h2 each needed
  //  INT_MAX+1 arrivals and h3 needed 5 - D+3 in total against an expected of
  //  N+D, which over-arrives by two.  That is the arithmetic that "does not
  //  close", and round 7 recorded it as a violation no legal shape could fix.
  //
  //  Chaining fixes it: h3 descends from all three, so by A2 every arrival on
  //  h3 satisfies all three, and D+1 arrivals on h3 discharge the whole raise
  //  exactly.  Round 8 pointed this out; the obstacle was mine, not the
  //  contract's.
  Barrier h1 = b.alter_arrival_count(INT_MAX);
  Barrier h2 = h1.alter_arrival_count(INT_MAX);
  Barrier h3 = h2.alter_arrival_count(4);
  const uint64_t D = (uint64_t)INT_MAX + (uint64_t)INT_MAX + 4;
  printf("oversized: N=%d gens=%d expected=%llu/gen, rank %d carries >= 2^32\n", N, G,
         (unsigned long long)((uint64_t)N + D), fat);
  fflush(stdout);
  CounterSnap at_s{};
  for(int g = 1; g <= G; g++) {
    const uint64_t expected = (uint64_t)N + D;
    if(g == 1) {
      // GENERATION 1: the owner discharges its own raise, in full, on the
      //  handle the chain returned.  D+1 arrivals on h3 satisfy all three
      //  alterations (A2); every other rank makes its single base arrival.
      OvArgs ov{h3, D + 1};
      cpu(0).spawn(OV_ARRIVE, &ov, sizeof(ov)).wait();
      for(int r = 1; r < N; r++) {
        arrive_on(r, at_gen(b, g), 1);
      }
    } else {
      // GENERATION 2 ON: the owner has altered, so its arrivals bypass the
      //  tree for good and it is not the rank that can be oversized.  A
      //  DIFFERENT rank carries the large count on PLAIN handles - "later
      //  generations may use any handle" - which is what puts a node in the
      //  tree's evidence with a count no quota can hold, and so exercises the
      //  exclusion this probe is about.
      const uint64_t others = (uint64_t)(N - 2); // all but the owner and 'fat'
      const uint64_t fat_cnt = expected - others;
      OvArgs ov{at_gen(b, g), fat_cnt};
      cpu(fat).spawn(OV_ARRIVE, &ov, sizeof(ov)).wait();
      for(int r = 2; r < N; r++) {
        arrive_on(r, at_gen(b, g), 1);
      }
    }
    if(!watch(at_gen(b, g), "oversized", 30)) {
      printf("oversized: stalled at generation %d\n", g);
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  const CounterSnap end = snap(b);
  const double fpg = double(end.flush - at_s.flush) / (G - S);
  printf("oversized: after settling: flush=%llu over %d gens (%.2f/gen)"
         " rebuilds=%llu\n",
         end.flush - at_s.flush, G - S, fpg, end.rebuilds - at_s.rebuilds);
  print_owner_counters(b, "oversized");
  fflush(stdout);
  if(fpg > 0.25) {
    printf("oversized: FAIL - the owner flushes %.2f times per generation: an"
           " excluded node's direct reports are still read as deviations\n",
           fpg);
    fflush(stdout);
    exit(5);
  }
  printf("oversized: PASS - an excluded node no longer keeps the tree flushing\n");
}

// ovshift (R7-01 S1)
//
// THE SAME EXCLUDED NODE, NOW ARRIVING MORE THAN WAS ANTICIPATED.  'oversized'
//  above proves the owner stops treating an excluded node's direct reports as
//  deviations.  This proves it STARTS AGAIN the moment that node exceeds what
//  the plan anticipated - which is the whole difference between remembering
//  the FACT of an exclusion and remembering the AMOUNT.
//
// The shift is a legal arrival redistribution (event.h: the count is what must
//  match, not who makes it).  With radix 2 and rank 1 excluded, the tree is
//  owner -> {2,3} and 2 -> {4,5}, so rank 5 is a leaf INSIDE relay 2's
//  subtree and the fat rank is outside it.  Moving one arrival from 5 to the
//  fat rank leaves relay 2 one short of its subtree quota - permanently gated
//  - while the surplus sits where only the owner can see it.  The only thing
//  that can un-gate relay 2 is the owner reading the fat rank's report as a
//  deviation and flushing.
//
// Under R6-02's membership exemption the owner never does, and the generation
//  never triggers: 'watch' times out and this probe exits 3.  That is the
//  deadlock, and it is why this probe must be run against the pre-fix build.
static void run_ovshift(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int shift_at = G - 4; // long after the plan has settled and excluded 'fat'
  const int fat = 1;
  const int leaf = 5; // under relay 2 at radix 2; see the header
  Barrier b = Barrier::create_barrier((unsigned)N);
  // CHAINED, for the reason spelled out above run_oversized: h3 descends from
  //  all three, so D+1 arrivals on it discharge the whole raise exactly, and
  //  the program is legal under RULINGS.md A2.
  Barrier h1 = b.alter_arrival_count(INT_MAX);
  Barrier h2 = h1.alter_arrival_count(INT_MAX);
  Barrier h3 = h2.alter_arrival_count(4);
  const uint64_t D = (uint64_t)INT_MAX + (uint64_t)INT_MAX + 4;
  printf("ovshift: N=%d gens=%d shift_at=%d: rank %d takes one arrival from"
         " rank %d\n",
         N, G, shift_at, fat, leaf);
  fflush(stdout);
  for(int g = 1; g <= G; g++) {
    const uint64_t expected = (uint64_t)N + D;
    const bool shifting = (g == shift_at);
    if(g == 1) {
      // the owner discharges its own raise in full, on the chained handle
      OvArgs ov{h3, D + 1};
      cpu(0).spawn(OV_ARRIVE, &ov, sizeof(ov)).wait();
      for(int r = 1; r < N; r++) {
        arrive_on(r, at_gen(b, g), 1);
      }
    } else {
      // from here a DIFFERENT rank carries the large count on plain handles
      // the leaf stands down for the shifted generation; 'fat' covers it
      const uint64_t others = (uint64_t)(N - 2) - (shifting ? 1 : 0);
      const uint64_t fat_cnt = expected - others;
      OvArgs ov{at_gen(b, g), fat_cnt};
      cpu(fat).spawn(OV_ARRIVE, &ov, sizeof(ov)).wait();
      for(int r = 2; r < N; r++) {
        if(shifting && (r == leaf)) {
          continue; // its arrival moved to 'fat'
        }
        arrive_on(r, at_gen(b, g), 1);
      }
    }
    if(!watch(at_gen(b, g), "ovshift", 30)) {
      printf("ovshift: FAIL - stalled at generation %d%s.  An excluded node's"
             " surplus did not reopen the owner's valve, so the relay holding"
             " rank %d's subtree is gated forever\n",
             g, shifting ? " (the shifted one)" : "", leaf);
      fflush(stdout);
      exit(3);
    }
  }
  print_owner_counters(b, "ovshift");
  printf("ovshift: PASS - an excluded node's surplus still reaches the owner\n");
  fflush(stdout);
}

////////////////////////////////////////////////////////////////////////
// hysteresis (R6-03)

// R6-03 - A RANK THAT COMES BACK AFTER A LONG IDLE STRETCH.  Rule 8's
//  departure hysteresis measures idleness in watermark generations since the
//  application last consulted.  Two things made a returning rank look idle
//  the moment it came back:
//
//   (a) 'last_consult_wm' was recorded from this node's OWN watermark, which
//       on a departed rank is frozen far behind the owner's.  The subscribe
//       reply advances the watermark and step 6 then sees an enormous idle
//       distance, so the rank departs again inside the same critical section
//       - with the waiter it just woke already gone.  Its next wait is a
//       rejoin inside the churn window, and depart_K doubles.
//   (b) the churn judgment was armed from "has this node EVER consulted",
//       so a reclaim pull - which rejoins a node for bookkeeping alone -
//       made the first wait after an arrival-only stretch count as churn.
//
//  The oracle is rank 1's depart_K and churn_backoffs after it returns.  A
//  rank that waits, goes quiet for a long time, and then waits again has done
//  nothing wrong, so the backoff should not have ratcheted.
struct HyArgs {
  Barrier b;
  int gen;
  unsigned k_cap;
};

static void hy_arrive(const void *data, size_t, const void *, size_t, Processor)
{
  const HyArgs &a = *static_cast<const HyArgs *>(data);
  at_gen(a.b, a.gen).arrive(1);
}

static void hy_wait(const void *data, size_t, const void *, size_t, Processor)
{
  const HyArgs &a = *static_cast<const HyArgs *>(data);
  at_gen(a.b, a.gen).arrive(1);
  at_gen(a.b, a.gen).wait();
}

static void hy_judge(const void *data, size_t, const void *, size_t, Processor)
{
  const HyArgs &a = *static_cast<const HyArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  AutoLock<> lock(impl->mutex);
  const BarrierImpl::BarrierCounters &c = impl->counters;
  printf("hysteresis: rank %d depart_K=%u churn_backoffs=%llu leave_rejoin=%llu"
         " departs_sent=%llu member=%d\n",
         Network::my_node_id, impl->depart_K, (unsigned long long)c.churn_backoffs,
         (unsigned long long)c.leave_rejoin_cycles, (unsigned long long)c.departs_sent,
         int(impl->member));
  fflush(stdout);
  if(impl->depart_K > a.k_cap) {
    printf("hysteresis: FAIL - depart_K ratcheted to %u on a rank that waited,"
           " went quiet, and waited again\n",
           impl->depart_K);
    fflush(stdout);
    exit(5);
  }
  // THE RANK MUST ACTUALLY HAVE DEPARTED, and checking depart_K alone does not
  //  say so.  This probe was written for R6-03, where a rank that waited, went
  //  quiet and waited again had its depart_K ratcheted as if it were churning.
  //  But 'depart_K' only moves when a departure is JUDGED, so a build where no
  //  rank ever departs leaves it at its initial value and sails past the test
  //  above - the probe reports PASS exactly when the machinery it exists for
  //  is dead.  That is not hypothetical: the R6-03 fix itself regressed that
  //  way once, every rank stopped departing, and only the full min-rank sweep
  //  caught it.  Asserting the departure happened is what makes this probe
  //  able to fail.
  if(c.departs_sent == 0) {
    printf("hysteresis: FAIL - this rank went quiet for a whole stretch and"
           " never departed (departs_sent=0), so nothing here exercised the"
           " hysteresis it is meant to measure\n");
    fflush(stdout);
    exit(5);
  }
  printf("hysteresis: PASS\n");
}

static void run_hysteresis(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 320;
  const int quiet_from = 3;
  const int back_at = G - 10;
  Barrier b = Barrier::create_barrier((unsigned)N);
  printf("hysteresis: N=%d gens=%d - rank 1 waits on 1..%d, is arrival-only to"
         " %d, then waits again\n",
         N, G, quiet_from - 1, back_at - 1);
  fflush(stdout);
  for(int g = 1; g <= G; g++) {
    // every rank but 0 and 1 just arrives
    for(int r = 2; r < N; r++) {
      HyArgs x{b, g, 0};
      cpu(r).spawn(HY_ARRIVE, &x, sizeof(x)).wait();
    }
    // rank 1: waits at the start and at the end, arrival-only in between.
    //
    // DO NOT JOIN A WAITER BEFORE ARRIVING.  HY_WAIT arrives and then BLOCKS
    //  until the generation triggers, and the trigger needs this rank's
    //  arrival below - joining it first deadlocks the probe, which is what the
    //  first version did (both arms hung, which is the signature of a broken
    //  probe rather than a broken fix).
    const bool waits = (g < quiet_from) || (g >= back_at);
    HyArgs x{b, g, 0};
    Event w = Event::NO_EVENT;
    if(waits) {
      w = cpu(1).spawn(HY_WAIT, &x, sizeof(x));
    } else {
      cpu(1).spawn(HY_ARRIVE, &x, sizeof(x)).wait();
    }
    at_gen(b, g).arrive(1);
    if(w.exists()) {
      w.wait();
    }
    if(!watch(at_gen(b, g), "hysteresis", 30)) {
      printf("hysteresis: stalled at generation %d\n", g);
      exit(3);
    }
  }
  // depart_K starts at DEPART_K_MIN and doubles on each judged churn; a clean
  //  run leaves it where it started
  HyArgs j{b, 0, 8};
  cpu(1).spawn(HY_JUDGE, &j, sizeof(j)).wait();
}

////////////////////////////////////////////////////////////////////////
// ceiling (contract rule D7)

// D7 - ONE NODE'S ARRIVALS FOR ONE GENERATION HAVE A CEILING of
//  INT64_MAX >> ID::NODE_FIELD_WIDTH, about 2^47 by default.  The bound is
//  derived so the owner's sum of one count per NODE still fits in a signed
//  64-bit integer; past it that sum can overflow, and the overflowed total is
//  what decides whether a generation triggers.
//
// WHY THIS IS A WHITE-BOX PROBE.  Reaching the ceiling through the public API
//  means a barrier that legitimately EXPECTS 2^47 arrivals, which takes some
//  65,000 alterations to set up - and arriving that many times against a
//  smaller count trips the over-arrival check first, long before the ceiling.
//  (It does: an earlier version of this probe died on
//  "generation over-arrived: expected=1 counted=2147483647".)  The ceiling
//  guards against a COUNT THAT ARRIVES IN A MESSAGE, so the honest way to
//  test it is to deliver such a message.
//
// PASSES BY DYING (expect_abort).  A clean exit means a per-node total went
//  past the point where the owner's arithmetic is trustworthy and nothing
//  said so.  The round-5 response claimed this bound needed ~1.4e14 arrivals
//  and could not be probed in finite time; it takes one message.
static void run_ceiling(void)
{
  if(Network::my_node_id != 0) {
    return;
  }
  const uint64_t cap = (uint64_t)INT64_MAX >> 16; // ID::NODE_FIELD_WIDTH
  const int64_t over = (int64_t)cap + 1;
  Barrier b = Barrier::create_barrier(2);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  const Barrier::timestamp_t TS = (Barrier::timestamp_t(1) << 48) + 5;
  printf("ceiling: cap=%llu - delivering a bypass arrival claiming %lld for one"
         " node; this must abort\n",
         (unsigned long long)cap, (long long)over);
  fflush(stdout);
  // RAISE 'expected' ABOVE THE CEILING FIRST, so that the over-arrival check
  //  cannot be what aborts.  Without this the two arms are
  //  indistinguishable: with the ceiling enforced the run dies on the
  //  ceiling, and without it the same arrival dies on over-arrival instead -
  //  same exit code, different reason, nothing proved.  A delta is an int, so
  //  this takes 2^47 / INT_MAX alterations; they fold into one alter_steps
  //  entry, so it costs a loop and not memory.
  const int64_t need = over + 1;
  int64_t raised = 0;
  Barrier::timestamp_t ts = TS;
  while(raised < need) {
    impl->handle_remote_alter(1, 1, INT_MAX, ts, 0, 0, no_limit());
    raised += INT_MAX;
    ts++;
  }
  printf("ceiling: expected raised to %lld, so only the ceiling can abort\n",
         (long long)raised);
  fflush(stdout);
  // the bypass arrival itself, carrying a cumulative count for node 1 that is
  //  past what ONE node may make for one generation - while still well under
  //  what the barrier now expects in total
  impl->handle_remote_ts_arrival(1, 1, over, TS, 0, false, no_limit());
  // reaching here at all is the failure
  printf("ceiling: FAIL - a per-node total of %lld was accepted; the ceiling is"
         " %llu\n",
         (long long)over, (unsigned long long)cap);
  fflush(stdout);
  exit(5);
}

// Each mode's smallest rank count that still reaches what it probes.  Below it
//  the probe degenerates into a steady-state pass, which is worse than not
//  running: it reports success having exercised nothing.
struct ModeInfo {
  const char *name;
  int min_ranks;
  // some modes PASS BY DYING: they assert that an illegal program is refused,
  //  so a clean exit is the failure.  The harness has to be told which, or it
  //  reads a correct abort as a broken test.
  bool expect_abort;
  const char *covers;
};

static const ModeInfo MODES[] = {
    {"gateswb", 4, false, "rule 8.1 handle gating, random owner delivery orders"},
    {"ownerchain", 3, false,
     "owner alters on a handle whose alteration is still in flight"},
    {"gatewin", 4, false, "gate window releases an arrival below its generation's count"},
    {"gatephase", 2, false, "get_previous_phase and reverse-order alterations"},
    {"bigcount", 2, false,
     "R4-01/R4-02 per-node and API counts above UINT32_MAX/INT_MAX"},
    {"poisoncap", 2, false, "R4-05 poisoned-generation cap"},
    {"selfchain", 2, false, "arrivals preconditioned on the same barrier's previous gen"},
    // the moved arrival goes to rank N/2+2, which must exist: N >= 6
    {"gatherconv", 6, false, "R4-03 gathering convergence under run-ahead"},
    {"reclaimlead", 2, false, "R4-04 reclaim pull, depart_K ratchet, rejoin accounting"},
    // giver/taker are taken mod (N-1), so they collapse onto one rank at N=2
    {"poisonchurn", 3, false, "poisoned preconditions while arrivals move between ranks"},
    {"shutdown", 2, false, "alteration and run-ahead racing runtime shutdown"},
    {"installslack", 3, false, "R3-07 install-time half of the bypass slack valve"},
    {"latedec", 3, false, "late detection of an over-decrementing client"},
    {"deferalter", 2, false, "deferred alterations released out of order"},
    {"shrinklatch", 8, false,
     "R5-01 subscriber-shrink convergence after all waiters stop"},
    {"gathercoalesce", 4, false, "R5-04b complete evidence survives a coalesced drain"},
    {"gatherwaitonly", 4, false,
     "R5-04c a declaration that drains empty is still answered"},
    {"gatherresolved", 4, false,
     "R5-04c the arm itself: a declaration whose deviation already resolved"},
    {"redpoison", 3, true, "R5-07 poisoned precondition on a reduction barrier aborts"},
    {"unheldalter", 3, false, "R5-11 an unheld raising alteration is reported"},
    {"remoteprecond", 6, false, "R5-10c a remote-precondition pattern keeps the tree"},
    {"zerohang", 1, true, "R8-06 rule 9 on a future generation nobody ever touches"},
    {"cycleN", 4, false,
     "P4 measures the cycle curve: flush rate vs run length ('-variant R')"},
    {"recovery", 4, false,
     "P4 measures N: how many repetitions until a settled pattern is fast"},
    {"relocall", 4, false,
     "measures what relocation costs when every rank defers on the owner"},
    {"farfut", 4, false,
     "R8-03 a far-future raise must not flush every generation until it lands"},
    {"allalter", 4, false,
     "P5 an alteration must not cost a rank the fast path for ever"},
    {"ovdec", 8, false,
     "R8-01 a future decrement under a plan that excludes an oversized rank"},
    {"relocflush", 4, false,
     "R8-02 a relocated arrival on an altering owner must still settle"},
    {"relocswitch", 4, false,
     "R7-03b relocation that STARTS mid-run must not strand the mover's parent"},
    // both are pure local contract checks: no traffic, no second rank
    {"advpast", 1, false, "B1 advancing past the last phase returns NO_BARRIER"},
    {"redbig", 1, true, "D6 a count above INT_MAX with a reduction value aborts"},
    {"zerocount", 1, true, "rule 9 an alteration may not drive the count to zero"},
    {"zerocreate", 1, true, "create_barrier()'s count must be positive"},
    {"futzero", 1, true, "rule 9 at the TRIGGER: a future generation driven to zero"},
    // the moved arrival needs a neighbour that is not the owner: N >= 4
    {"planreturn", 4, false, "R6-01 a pattern returning to an earlier plan reconverges"},
    {"crossgen", 1, false,
     "rule 9 a cross-generation decrement may land before its raise"},
    // needs a relay to exist so there is a plan worth not flushing: N >= 6
    {"oversized", 6, false, "R6-02 an excluded oversized node stops the tree flushing"},
    {"ovshift", 6, false,
     "R7-01 an excluded node's surplus still opens the owner's valve"},
    {"hysteresis", 2, false, "R6-03 a returning rank is not judged as churn"},
    {"ceiling", 1, true, "D7 one node's arrivals for one generation have a ceiling"},
};

static const ModeInfo *find_mode(const std::string &m)
{
  for(const ModeInfo &mi : MODES) {
    if(m == mi.name) {
      return &mi;
    }
  }
  return nullptr;
}

static void top(const void *, size_t, const void *, size_t, Processor)
{
  if(mode == "gateswb") {
    run_gateswb();
  } else if(mode == "ownerchain") {
    run_ownerchain();
  } else if(mode == "gatewin") {
    run_gatewin();
  } else if(mode == "gatephase") {
    run_gatephase();
  } else if(mode == "bigcount") {
    run_bigcount();
  } else if(mode == "poisoncap") {
    run_poisoncap();
  } else if(mode == "selfchain") {
    run_selfchain();
  } else if(mode == "gatherconv") {
    run_gatherconv();
  } else if(mode == "reclaimlead") {
    run_reclaimlead();
  } else if(mode == "poisonchurn") {
    run_poisonchurn();
  } else if(mode == "shutdown") {
    run_shutdown();
  } else if(mode == "installslack") {
    run_installslack();
  } else if(mode == "latedec") {
    run_latedec();
  } else if(mode == "deferalter") {
    run_deferalter();
  } else if(mode == "shrinklatch") {
    run_shrinklatch();
  } else if(mode == "gathercoalesce") {
    run_gathercoalesce();
  } else if(mode == "gatherwaitonly") {
    run_gatherwaitonly();
  } else if(mode == "gatherresolved") {
    run_gatherresolved();
  } else if(mode == "redpoison") {
    run_redpoison();
  } else if(mode == "unheldalter") {
    run_unheldalter();
  } else if(mode == "zerohang") {
    run_zerohang();
  } else if(mode == "cycleN") {
    run_cycleN();
  } else if(mode == "recovery") {
    run_recovery();
  } else if(mode == "relocall") {
    run_relocall();
  } else if(mode == "farfut") {
    run_farfut();
  } else if(mode == "allalter") {
    run_allalter();
  } else if(mode == "ovdec") {
    run_ovdec();
  } else if(mode == "relocflush") {
    run_relocflush();
  } else if(mode == "relocswitch") {
    run_relocswitch();
  } else if(mode == "remoteprecond") {
    run_remoteprecond();
  } else if(mode == "advpast") {
    run_advpast();
  } else if(mode == "redbig") {
    run_redbig();
  } else if(mode == "zerocreate") {
    run_zerocreate();
  } else if(mode == "futzero") {
    run_futzero();
  } else if(mode == "zerocount") {
    run_zerocount();
  } else if(mode == "planreturn") {
    run_planreturn();
  } else if(mode == "crossgen") {
    run_crossgen();
  } else if(mode == "oversized") {
    run_oversized();
  } else if(mode == "ovshift") {
    run_ovshift();
  } else if(mode == "hysteresis") {
    run_hysteresis();
  } else if(mode == "ceiling") {
    run_ceiling();

  } else {
    printf("unknown mode %s\n", mode.c_str());
    exit(2);
  }
  fflush(stdout);
}

int main(int argc, char **argv)
{
  // '-mode X' as well as a bare first argument: a launcher may insert its own
  //  flags ahead of ours, which would silently displace a positional mode.
  mode = ((argc > 1) && (argv[1][0] != '-')) ? argv[1] : "gateswb";
  for(int i = 1; i + 1 < argc; i++) {
    if(!strcmp(argv[i], "-mode")) {
      mode = argv[++i];
    } else if(!strcmp(argv[i], "-variant")) {
      variant = atoi(argv[++i]);
    } else if(!strcmp(argv[i], "-gens")) {
      opt_gens = atoi(argv[++i]);
    } else if(!strcmp(argv[i], "-iters")) {
      opt_iters = atoi(argv[++i]);
    } else if(!strcmp(argv[i], "-lead")) {
      opt_lead = atoi(argv[++i]);
    } else if(!strcmp(argv[i], "-seed")) {
      opt_seed = atoi(argv[++i]);
    }
  }
  Runtime rt;
  rt.init(&argc, &argv);
  rt.register_reduction<SumInt>(REDOP_SUM);
  struct {
    int id;
    Processor::TaskFuncPtr fn;
  } tasks[] = {{TOP, top},
               {ARR, arr_task},
               {INSPECT, inspect_task},
               {ALTERSET, alterset_task},
               {BIG_R1, big_r1},
               {OV_ARRIVE, ov_arrive},
               {PC_ARRIVE, pc_arrive},
               {PC_LATE, pc_late},
               {SC_ISSUE, sc_issue},
               {GC_WAITARR, gc_waitarr},
               {RL_ARR, rl_arr},
               {RL_COUNTERS, rl_counters},
               {HY_ARRIVE, hy_arrive},
               {HY_WAIT, hy_wait},
               {HY_JUDGE, hy_judge},
               {PCH_ARR, pch_arr},
               {PCH_REPORT, pch_report},
               {SD_ARR, sd_arr},
               {GP_TASK, gp_task},
               {PLANQ, planq_task},
               {PLANSET, planset_task},
               {LD_OP, ld_op},
               {DA_R, da_r},
               {DA_REL, da_rel},
               {RL_WAITER, rl_waiter},
               {RP_ARRIVE, rp_arrive},
               {RL_FIRSTWAIT, rl_firstwait},
               {RPC_MAKE, rpc_make},
               {RPC_FIRE, rpc_fire},
               {RPC_RECV, rpc_recv}};
  for(auto &t : tasks) {
    Processor::register_task_by_kind(Processor::LOC_PROC, false, t.id,
                                     CodeDescriptor(t.fn), ProfilingRequestSet())
        .external_wait();
  }
  // Decide BEFORE spawning, and identically on every rank: the rank count is
  //  the same everywhere, so no rank can run the probe while another skips.
  // 'list' prints the table so a harness never keeps its own copy of the rank
  //  minimums: a stale copy silently runs modes at the wrong size.
  if(mode == "list") {
    for(const ModeInfo &m : MODES) {
      printf("%s %d %s\n", m.name, m.min_ranks, m.expect_abort ? "abort" : "pass");
    }
    fflush(stdout);
    rt.shutdown(Event::NO_EVENT);
    rt.wait_for_shutdown();
    return 0;
  }
  const ModeInfo *mi = find_mode(mode);
  if(mi == nullptr) {
    printf("unknown mode %s; known modes:\n", mode.c_str());
    for(const ModeInfo &m : MODES) {
      printf("  %-14s >=%d ranks  %s%s\n", m.name, m.min_ranks,
             m.expect_abort ? "[must abort] " : "", m.covers);
    }
    fflush(stdout);
    rt.shutdown(Event::NO_EVENT);
    rt.wait_for_shutdown();
    return 2;
  }
  const int nranks = Network::max_node_id + 1;
  if(nranks < mi->min_ranks) {
    printf("SKIP %s: needs >=%d ranks, have %d (%s)\n", mi->name, mi->min_ranks, nranks,
           mi->covers);
    fflush(stdout);
    rt.shutdown(Event::NO_EVENT);
    rt.wait_for_shutdown();
    return 77;
  }

  Event e = rt.collective_spawn(cpu(0), TOP, nullptr, 0);
  rt.shutdown(e);
  return rt.wait_for_shutdown();
}
