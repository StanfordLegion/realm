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
#include "realm/activemsg.h"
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
  PR_LOOP,
  RL_ARR,
  RL_COUNTERS,
  ARR_JUDGE,
  AM_LOOP,
  AM_LEAD,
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
  PS_JUDGE,
  PW_WAIT,
  PW_JUDGE,
  AD_ARRIVE,
  AD_WAITARR,
  AD_JUDGE,
  STR_SET,
  STR_DO,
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
  //
  // AN ADVANCE THAT RETURNS NO_BARRIER IS NOT A HANDLE, AND THIS SAYS SO.
  //  advance_barrier() answers NO_BARRIER past the last phase (B1) and ABORTS
  //  when handed one (C3/M-19), so a single overflow here turns into a death
  //  one iteration later with the message "advance_barrier() called on a handle
  //  that is not a barrier: 0" - which names neither the probe nor the
  //  generation it was reaching for.  Every expect-fatal probe in this file
  //  then dies of the WRONG fatal and reports that its rule is unenforced,
  //  which is a diagnosis about the harness wearing the costume of a defect.
  //
  //  CI's cross-compiled ppc64le arm, run under qemu, did exactly that to
  //  'zerohang' (round 11): the probe pinned "barrier arrival count driven to
  //  zero or below" and died on the advance instead.  The numbers that would
  //  have identified it in one reading - which generation, and what
  //  MAX_PHASES is on that build - were in neither message, so this prints
  //  both and exits 7 (INCOMPLETE) rather than letting the run continue on a
  //  handle that cannot be used.
  for(int i = 1; i < gen; i++) {
    const Barrier next = b.advance_barrier();
    // THE HANDLE IT GAVE BACK MUST NAME THE GENERATION ASKED FOR.  Checking
    //  'exists()' alone was not enough: an advance can also hand back a handle
    //  at the WRONG generation, and every rate and flush oracle in this file
    //  would then measure a different generation from the one it names while
    //  still producing a plausible number.  Both failures are caught by
    //  comparing against the counter this loop already has.
    if(!next.exists() || (next.id == Barrier::NO_BARRIER.id) ||
       (ID(next).barrier_generation() != EventImpl::gen_t(i + 1))) {
      printf("at_gen: INCOMPLETE - advancing from generation %d towards %d gave"
             " back id=%llx (generation %d), wanted generation %d.  MAX_PHASES"
             " is %llu and REALM_BARRIER_MAX_PHASES is %llu on this build."
             "  Nothing below this point is a result\n",
             int(ID(b).barrier_generation()), gen, (unsigned long long)next.id,
             int(ID(next).barrier_generation()), i + 1,
             (unsigned long long)Barrier::MAX_PHASES,
             (unsigned long long)REALM_BARRIER_MAX_PHASES);
      fflush(stdout);
      exit(7);
    }
    b = next;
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
  // RULINGS.md P4/P5: quiet runs that cleared a non-zero gathering backoff
  unsigned long long forgot;
  // the SLACK VALVE, which is now the only thing preventing the stranding
  //  that rule 8.1's membership set used to prevent - see run_valveleaf.  BOTH
  //  HALVES: 'slack' is the receipt-time test in check_bypass_slack_locked and
  //  'slack_install' the one the plan switch makes, and round 10's exhaustive
  //  check (CO1_AdmitBypass, 1.49M states) found each INDIVIDUALLY NECESSARY.
  //  A probe that watches only one of them calls a run in which the other
  //  saved it a run that never reached the hazard.
  unsigned long long slack;
  unsigned long long slack_install;
  // R11-05: plans retired because a node was seen bypassing the tree.  The
  //  oracle for the deferred half - 'flush_episodes' cannot serve, because a
  //  bypassed arrival naming a FUTURE generation legitimately flushes THAT
  //  generation through the slack valve and the counter cannot tell which
  //  generation an episode was for.
  unsigned long long bypass_retire;
};

// what the R4-03 gathering probes judge: the retirement count, the declaration
//  still armed, and the backoff the identical-plan skip has reached.
struct GatherSnap {
  unsigned long long retires, reactivations, skipped, rebuilds, declined, overpred;
  // RULINGS.md P5: reclaim pulls caused by a STALE ARRIVAL FLOOR rather than by
  //  the record-count threshold.  Separate because a rate recovers eventually
  //  in a long enough run for the wrong reason, so only this counter can tell
  //  the fix from the threshold - see run_arronly.
  unsigned long long floor_pulls;
  unsigned long long declared_for;
  // M-30: plans retired because an alteration's step reached the watermark or
  //  the generation about to open.  Attributable, unlike 'declined'.
  unsigned long long step_retirements;
  // ... and whether there is a live plan to retire AT ALL.  A probe that
  //  expects a retirement has to be able to tell "it did not happen" from "the
  //  plan was already retired by something else", which is not a failure and
  //  not a result either.
  bool plan_live;
  unsigned backoff;
  // G11-01: the owner threw away gathered evidence because the count stepped
  //  above the generation it came from.  THE BRANCH ITSELF, which is why it is
  //  here: every symptom of the bug it prevents - a reactivation, a rebuild, a
  //  doubled backoff - is reachable from several other paths, so a probe that
  //  watched only those could not say whether this branch ran.
  unsigned long long stale_discarded;
  // ... and what the live plan predicts, so "the stale plan went back out" can
  //  be stated as a number rather than inferred.
  long long subq;
  // R3-07's slack valve, because it decides WHICH generation a coalescing drain
  //  gathers from: an alteration's own reserved arrival is bypassed, so at the
  //  generation the alteration names 'ts_acc + subtree_quota' can exceed
  //  expected() and the valve flushes that generation - which then yields
  //  evidence of its own, above the step rather than below it.  A probe for
  //  G11-01's prune-side arm has to be able to say whether that happened.
  unsigned long long slack_valve;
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
  g.floor_pulls = c.floor_pulls;
  g.declared_for = impl->gather_declared_for;
  g.step_retirements = c.step_retirements;
  g.plan_live = (impl->my_epoch != 0) && (impl->inval_epoch < impl->my_epoch);
  g.backoff = impl->gather_backoff;
  g.stale_discarded = c.stale_evidence_discarded;
  g.slack_valve = c.slack_valve_flushes;
  g.subq = static_cast<long long>(impl->cur_plan.subtree_quota);
  return g;
}

// THE PLAN RADIX, because a probe whose oracle is a REPORT RATE depends on it.
//
//  At radix 2 the owner has at most two children, so a healthy 8-rank tree
//  gives about 2 reports per generation.  At the DEFAULT radix of 8 the same
//  8-rank run is a FLAT owner-to-all tree whose owner has seven children, and
//  a perfectly healthy tree gives 7 - the exact number those oracles treat as
//  a collapsed tree.
//
//  Round 9 found 'allalter' and 'relocall' passing only at radix 2 and never
//  saying so: both are run from jobs that pass '-ll:barrier_plan_radix 2' on
//  the command line, and at the default radix both FAIL for a reason that is
//  not a defect.  An oracle resting on an unstated precondition is the same
//  mistake as an oracle that cannot fail, so the precondition is now checked.
// EVERY ACTIVE MESSAGE THIS RANK HAS HANDLED, BY NAME.  Realm keeps the counts
//  when Config::profile_activemsg_handlers is on, which run_amsg turns on at
//  startup.  By NAME rather than as a total, because P1's bound is
//  layer-agnostic (M-21) and the total alone cannot say which layer carries the
//  traffic - which is the entire question R9-11 raised.
struct AmCounts {
  std::map<std::string, unsigned long long> n;
};

static AmCounts am_read(void)
{
  AmCounts c;
  for(size_t i = 0; i < activemsg_handler_table.num_handlers(); i++) {
    ActiveMessageHandlerTable::HandlerEntry *h =
        activemsg_handler_table.lookup_message_handler(
            (ActiveMessageHandlerTable::MessageID)i);
    const unsigned long long k = h->stats.count.load();
    if(k > 0) {
      c.n[h->name] += k;
    }
  }
  return c;
}

static void am_print(const char *tag, const AmCounts &a, const AmCounts &b, double gens)
{
  double total = 0;
  printf("%s messages handled at rank %d per generation:", tag, Network::my_node_id);
  for(std::map<std::string, unsigned long long>::const_iterator it = b.n.begin();
      it != b.n.end(); ++it) {
    std::map<std::string, unsigned long long>::const_iterator p = a.n.find(it->first);
    const unsigned long long d = it->second - ((p == a.n.end()) ? 0 : p->second);
    // The driver's own task spawns and their completions are not traffic of the
    //  program under test.  Listed, so nothing is hidden, but kept out of the
    //  total - otherwise the harness swamps the measurement.
    const bool harness = (it->first.find("SpawnTask") != std::string::npos);
    if(d > 0) {
      printf(" %s=%.2f%s", it->first.c_str(), double(d) / gens,
             harness ? "(harness)" : "");
      if(!harness) {
        total += double(d) / gens;
      }
    }
  }
  printf(" | total(excluding harness)=%.2f\n", total);
  fflush(stdout);
}

static size_t plan_radix(void)
{
  int configured = 0;
  RuntimeImpl *runtime = get_runtime();
  if(runtime != nullptr) {
    ModuleConfig *core = runtime->get_module_config("core");
    if((core != nullptr) &&
       (core->get_property("barrier_plan_radix", configured) == REALM_SUCCESS) &&
       (configured >= 2)) {
      return static_cast<size_t>(configured);
    }
  }
  return 8; // barrier_impl.cc's default
}

//  REFUSES rather than skips.  A probe that cannot reach what it measures is
//  not a pass - that is the whole lesson of this round - so it exits non-zero
//  with the reason, exactly as the jobs' DID-NOT-RUN guard does.
static void require_radix(size_t want, const char *mode)
{
  const size_t have = plan_radix();
  if(have != want) {
    printf("%s: DID NOT RUN - this probe's oracle is a report rate and assumes"
           " radix %zu, but the run has radix %zu, at which a HEALTHY tree gives"
           " a different rate and the verdict would be meaningless.  Re-run with"
           " -ll:barrier_plan_radix %zu\n",
           mode, want, have, want);
    fflush(stdout);
    exit(4);
  }
}

static CounterSnap snap(Barrier b)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  const BarrierImpl::BarrierCounters &c = impl->counters;
  return CounterSnap{
      c.flush_episodes,       c.plan_rebuilds,           c.plan_rebuilds_declined,
      c.gathering_declared,   c.reports_received,        c.owner_valve_flushes,
      c.ts_arrivals_received, c.reloc_arrivals_received, c.backoff_forgotten,
      c.slack_valve_flushes,  c.slack_install_flushes,   c.bypass_retirements};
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
  // A SECOND ALTERATION, CHAINED ON THE FIRST ONE'S HANDLE.  'h =
  //  b.alter(+k).alter(-j)' is the shape RULINGS.md A7's arithmetic is about,
  //  and the handle that the k+1-j arrivals must be made on is the LAST one in
  //  the chain.  Zero means no second alteration.
  int alter2 = 0;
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
    if(a.alter2 != 0) {
      // chained, on the handle the first alteration returned.  The owner holds
      //  the second behind the first (the per-node chain), and the arrivals go
      //  on the LAST handle - see ArrArgs::alter2.
      r = r.alter_arrival_count(a.alter2);
    }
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
                      int give_to = -1, Event pre = Event::NO_EVENT, int alter2 = 0)
{
  ArrArgs a{bg, count, use_ts, alter, give_to, pre, alter2};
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
  int step;  // 1 = carry the alteration's timestamp, 2 = a plain handle
  int count; // how many arrivals to make
};

// THERE IS NO LONGER A STEP THAT WALKS BACKWARDS, and that is the point.  It
//  used to take the handle A gave it, step back four phases to generation 1
//  with the timestamp preserved, and arrive there - so an arrival at an
//  EARLIER generation carried a later generation's alteration branch.
//
//  get_previous_phase CLEARS the timestamp precisely to stop that, and the
//  comment there says why (R5-11): handle_gate_locked records the first
//  generation a timestamp is seen at and releases the gate ABOVE it, so a
//  branch carried back sets the window at the earlier generation and the
//  arrival at the alteration's OWN generation - the one that has to hold it -
//  is then released UNGATED.  This task assigned the timestamp by hand and so
//  reached around that.
//
//  The program did not trigger early, but only because generation 1's arrival
//  was gated and generations trigger in order; the arrival that the rule is
//  about was doing nothing.  Round 10 called it illegal and the maintainer
//  agreed.
static void gp_task(const void *data, size_t, const void *, size_t, Processor)
{
  const GpArgs &a = *static_cast<const GpArgs *>(data);
  Barrier h = a.b;
  if(a.step == 1) {
    h.timestamp = (Barrier::timestamp_t)my_ts.load();
  }
  for(int i = 0; i < a.count; i++) {
    h.arrive(1);
  }
}

static void run_gatephase(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 10;
  Barrier b = Barrier::create_barrier(N);
  if(variant == 0) {
    // A = rank N-1 raises generation 5 by one while generation 1 is open and
    //  gives the handle to B = rank 1, which makes the arrivals the raise
    //  obliges.  A +1 raise obliges k+1 = 2 arrivals ON THE RETURNED HANDLE AT
    //  THE GENERATION IT NAMES (RULINGS.md A2), and B owes exactly 2 there -
    //  its base arrival plus the added one - so both go on the handle.
    //
    // The raise is PERSISTENT, so B owes 2 at every later generation too; the
    //  contract says those may use any handle, and they do.  B's arrivals
    //  BELOW generation 5 are ordinary arrivals on ordinary handles: they are
    //  not what holds the raise, and carrying the branch back to them is what
    //  this variant used to do wrongly (see gp_task).
    const int A = N - 1, B = 1;
    arrive_on(A, at_gen(b, 5), 0, 0, 1, B); // alter only; handle to B
    for(int g = 1; g <= G; g++) {
      Barrier bg = at_gen(b, g);
      for(int r = 0; r < N; r++) {
        if((r == B) && (g >= 5)) {
          continue; // B's arrivals for this generation are made below
        }
        arrive_on(r, bg, 1);
      }
      if(g >= 5) {
        // generation 5 carries the branch on BOTH of B's arrivals; later
        //  generations use a plain handle
        GpArgs a{bg, (g == 5) ? 1 : 2, 2};
        cpu(B).spawn(GP_TASK, &a, sizeof(a)).wait();
      }
      if(!watch(bg, "gatephase")) {
        exit(3);
      }
    }
  } else {
    // A = rank N-1 raises generation 5 (T1) and then generation 1 (T2, chained
    //  on T1), and makes every added arrival itself.  Persistent counts: gens
    //  1-4 expect N+1 (T2), gens 5+ expect N+2 (both).
    //
    // THE RULE BINDS THE ALTERING PROCESS TOO (M-33), and this variant used to
    //  assume otherwise: it made one arrival on T1's handle and the rest on
    //  plain ones, on the reasoning that A cannot escape its OWN ARRIVAL FLOOR
    //  - every arrival it makes at or above its earliest outstanding
    //  alteration carries that floor's timestamp automatically, and the
    //  per-node chain orders T2 behind T1, so the owner holds all of them
    //  until both alterations have been applied.  That reasoning is sound for
    //  THIS implementation and is not something a client may rely on: event.h
    //  says the only thing Realm derives ordering from is "a handle's
    //  timestamp, and nothing else", and a future implementation need not have
    //  a floor at all.  A test that depends on it is testing the
    //  implementation rather than the contract.
    //
    // So each raise gets its k+1 = 2 arrivals on its own handle, at the
    //  generation it names: two on T1's handle at generation 5, two on T2's
    //  handle at generation 1.  A owes 3 at generation 5 (base, T1's, T2's),
    //  so the third is an ordinary arrival - the contract lets later
    //  obligations use any handle, and the third one here is not what holds
    //  either raise.
    const int A = N - 1;
    // T1 first, with BOTH of its arrivals, before T2 overwrites the handle the
    //  harness remembers
    arrive_on(A, at_gen(b, 5), 2, /*use_ts=*/1, /*alter=*/1);
    // then T2, chained on T1, with both of ITS arrivals at generation 1
    arrive_on(A, b, 2, /*use_ts=*/1, /*alter=*/1);
    for(int g = 1; g <= G; g++) {
      Barrier bg = at_gen(b, g);
      for(int r = 0; r < N; r++) {
        int c = 1;
        if(r == A) {
          // gen 1: both already made on T2's handle.  gen 5: two already made
          //  on T1's handle, one left.  Otherwise the persistent obligations.
          c = (g == 1) ? 0 : ((g < 5) ? 2 : ((g == 5) ? 1 : 3));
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
    //  ONE INT_MAX of base share, not two: the base is UINT_MAX - INT_MAX now
    //  (see run_bigcount), so this rank's share of it is INT_MAX and the owner
    //  owes the single remaining arrival on the handle.
    a.b.arrive(INT_MAX); // this rank's own share of the base
    a.h.arrive(INT_MAX); // the arrivals the raise added
    break;
  case 1: // the owner makes the raise's arrivals itself; this is base share
    a.b.arrive(INT_MAX);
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
    // THE BASE IS UINT_MAX - INT_MAX, NOT UINT_MAX, and RULINGS.md N2 is why.
    //  These variants raise by +INT_MAX, and a base of UINT_MAX put the
    //  expected count at UINT_MAX + INT_MAX = 6,442,450,942 - above the
    //  UINT32_MAX ceiling N2 makes illegal under any ordering, because a plan
    //  quota travels the wire as a 32-bit value.  CI caught it on four
    //  platforms; this probe is skipped in a build without networks, which is
    //  why the Eos suite did not.
    //
    //  Reduced rather than retired, because what it covers is still legal and
    //  still worth covering: with this base the expected count is exactly
    //  UINT32_MAX, which is above INT_MAX and so still exercises the
    //  wider-than-int API and arrival paths, the +INT_MAX raise, the handle
    //  discipline for the arrivals a raise adds, and (variant 1) the owner's
    //  own bypass.  Only the illegal excess is gone.
    Barrier b = Barrier::create_barrier(UINT_MAX - (unsigned)INT_MAX);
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
    printf("bigcount: variant=%d gen 1 triggered (expected %llu, the N2 ceiling)\n", v,
           (unsigned long long)(UINT_MAX - (unsigned)INT_MAX) + INT_MAX);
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
      // USE_TS FOR EVERY ARRIVAL THE RAISE OBLIGES.  A +1 raise obliges k+1 = 2
      //  arrivals on the handle the raise returned or one descended from it
      //  (RULINGS.md A2), and variant 3 made one of rank 1's two arrivals on a
      //  PLAIN handle - the E9-02 split that 'arronly' and 'ovdec' were fixed
      //  or retired for, missed here (round 10, E10-01).  The arrival COUNT is
      //  unchanged; only where it is made changes.
      const int use_ts =
          (((variant == 2) && (r == A)) || ((variant == 3) && (r == 1))) ? 1 : 0;
      ScArgs a{b, from, to, count_of(r), use_ts};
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
  // EVERY ARRIVAL ON A REDUCTION BARRIER CARRIES A VALUE, and 'a.red' is how
  //  the caller says this barrier has a reduction operator.  Ignoring it sent
  //  200 count-only arrivals to REDOP_SUM on variant 1 - an ILLEGAL program
  //  that passed, because 'legacy_fold' accepts a count-only arrival on a
  //  reduction barrier without complaint (round 10, E10-01/R10-06).  A probe
  //  about the departure hysteresis has no business also being a probe for
  //  whether the reduction path notices missing values.
  if(a.red != 0) {
    int one = 1;
    at_gen(a.b, a.gen).arrive(1, Event::NO_EVENT, &one, sizeof(one));
  } else {
    at_gen(a.b, a.gen).arrive(1);
  }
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

// THE ONLY TASK THAT DRIVES A WHOLE RUN FROM ONE SPAWN, and amsg variant 5
//  needs exactly that.  It arrives once per generation, with NO precondition
//  and NO wait, so the driver touches each rank once for the entire run.
//
//  Neither existing looping task can serve: 'sc_issue' defers every arrival on
//  get_previous_phase(), which is an event the OWNER hosts - precisely the
//  traffic variant 5 exists to exclude - and 'gc_waitarr' handles a single
//  generation, so driving G of them costs G spawns per rank.
static void am_loop(const void *data, size_t, const void *, size_t, Processor)
{
  const ScArgs &a = *static_cast<const ScArgs *>(data);
  Barrier bg = at_gen(a.b, a.from);
  for(int g = a.from; g <= a.to; g++) {
    for(int i = 0; i < a.count; i++) {
      bg.arrive(1);
    }
    bg = bg.advance_barrier();
  }
}

// A BOUNDED LEAD: arrive every generation, but never get more than 'lead'
//  generations ahead of what has triggered.  This is the knob the free-running
//  measurement could not set.
//
//  'AM_LOOP' runs as far ahead as it can, which is the extreme case and says
//  nothing about where between "lock step" and "unbounded skew" aggregation
//  stops working.  Here the process arrives at g and then waits for g-lead, so
//  at most 'lead' generations are ever open from its point of view:
//
//    lead = 1   arrive at g, wait for g-1   - near lock step
//    lead = 8   up to eight generations open at once
//    lead >= G  never waits, i.e. AM_LOOP
//
//  Each process still arrives exactly once per generation, so the per-process
//  arrival pattern is IDENTICAL at every lead and identical to the paced runs.
//  Only how far the processes drift apart changes.
static void am_lead(const void *data, size_t, const void *, size_t, Processor)
{
  const ScArgs &a = *static_cast<const ScArgs *>(data);
  const int lead = (a.use_ts > 0) ? a.use_ts : 1; // 'use_ts' carries the lead
  for(int g = a.from; g <= a.to; g++) {
    at_gen(a.b, g).arrive(1);
    const int behind = g - lead; // hold the window open by at most 'lead'
    if(behind >= a.from) {
      at_gen(a.b, behind).wait();
    }
  }
}

// RULINGS.md P5/M-05 - JUDGED ON THE NODE THAT OWNS THE COUNTER.
//
//  'floor_pulls' is incremented in maybe_reclaim_pull_locked, which returns
//  immediately on the OWNER - so the owner's copy is structurally always zero
//  and reading it from the driver says nothing at all.  The first version of
//  run_arronly did exactly that and reported floor_pulls=0 in both arms while
//  the rates discriminated perfectly: the fix worked and the oracle was blind.
//  Same shape as rl_counters below it, and the same reason.
static void arr_judge(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  uint64_t pulls = 0;
  size_t floors = 0;
  {
    AutoLock<> lock(impl->mutex);
    pulls = impl->counters.floor_pulls;
    floors = impl->ts_floor.size();
  }
  // 'red' selects what this rank must show:
  //   1 - it had to PULL the watermark, because nothing else would tell it one
  //       (an arrival-only rank).  The strong case.
  //   0 - it only has to have ENDED UP with no floor, however it learned the
  //       watermark.  A rank that also waits is told one for free, so demanding
  //       a pull of it would fail a perfectly healthy run.
  const bool need_pull = (a.red != 0);
  printf("p5floor: rank %d floor_pulls=%llu ts_floor_entries=%zu\n", Network::my_node_id,
         (unsigned long long)pulls, floors);
  fflush(stdout);
  if(need_pull && (pulls == 0)) {
    printf("p5floor: FAIL - rank %d made no floor pull, so it never asked for the"
           " watermark that would expire its arrival floor.  An arrival-only rank"
           " is never told one, so without that pull the floor survives, every"
           " arrival bypasses the tree and the rank is off it for good - which"
           " RULINGS.md P5 forbids (M-05 names arrival-only processes)\n",
           Network::my_node_id);
    fflush(stdout);
    exit(5);
  }
  if(floors != 0) {
    printf("p5floor: FAIL - rank %d still holds %zu arrival-floor entr(ies) after"
           " the run, so its arrivals are still bypassing the tree.  RULINGS.md"
           " P5: an alteration may not cost a process the fast path permanently,"
           " and the floor expiring is the mechanism that gives it back\n",
           Network::my_node_id, floors);
    fflush(stdout);
    exit(5);
  }
}

// RULINGS.md P1 / M-21 - JUDGED ON THE ARRIVING RANK, FOR THE SAME REASON
//  arr_judge is.  'reclaim_pulls' and 'departs_sent' are incremented on the
//  node that sends those messages; the owner's copies are structurally zero
//  (maybe_reclaim_pull_locked and consider_departure_locked both return
//  immediately on the owner), so a driver-side read of them cannot tell a
//  silent run from a storm.
static void ps_judge(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  uint64_t pulls = 0, departs = 0;
  size_t records = 0;
  unsigned mem = 0;
  {
    AutoLock<> lock(impl->mutex);
    pulls = impl->counters.reclaim_pulls;
    departs = impl->counters.departs_sent;
    records = impl->generations.size();
    mem = static_cast<unsigned>(impl->member);
  }
  printf("pullstag: rank %d reclaim_pulls=%llu departs_sent=%llu records=%zu member=%u\n",
         Network::my_node_id, (unsigned long long)pulls, (unsigned long long)departs,
         records, mem);
  fflush(stdout);
  // 'a.gen' carries the number of generations the run made, so the pre-fix
  //  expectation is stated in the failure message rather than guessed at.
  const unsigned long long periodic =
      static_cast<unsigned long long>(a.gen) / BarrierImpl::RECLAIM_PULL_THRESHOLD;
  if((pulls > 1) || (departs != 0)) {
    printf("pullstag: FAIL - rank %d made %llu watermark pulls and %llu departure"
           " requests over %d generations (about %llu of each is what one per"
           " RECLAIM_PULL_THRESHOLD generations predicts).  It arrives every"
           " generation and never waits, so the departure hysteresis reads it as"
           " permanently idle and throws away the membership the pull just"
           " bought; the records then pile up again and it pulls again.  Every"
           " such rank does it in the same generation, so the OWNER takes 2(N-1)"
           " unicasts per RECLAIM_PULL_THRESHOLD generations for the life of the"
           " barrier - the per-generation message load that grows with N that"
           " RULINGS.md P1 forbids, on the arrival-only pattern M-05 calls an"
           " ordinary use of a barrier\n",
           Network::my_node_id, (unsigned long long)pulls, (unsigned long long)departs,
           a.gen, periodic);
    fflush(stdout);
    exit(5);
  }
  if(mem != 2 /* MEMBER_YES */) {
    printf("pullstag: FAIL - rank %d ended the run outside the subscriber set"
           " (member=%u), so it is not being told watermarks and the next"
           " threshold crossing will pull again\n",
           Network::my_node_id, mem);
    fflush(stdout);
    exit(5);
  }
  // THE MEMORY HALF, which is what B01's pull exists for in the first place: a
  //  rank that is told a watermark every generation prunes every generation, so
  //  the backlog never approaches the threshold again.
  if(records >= BarrierImpl::RECLAIM_PULL_THRESHOLD) {
    printf("pullstag: FAIL - rank %d still holds %zu generation records, at or"
           " above the pull threshold: it is not being pruned by notifications\n",
           Network::my_node_id, records);
    fflush(stdout);
    exit(5);
  }
}

// A PURELY PERIODIC CONSUMER: waits at one generation and nothing else.  Quiet
//  on purpose - 'pwait' spawns one of these per checkpoint per rank, and a
//  print per wake would bury the verdict.
static void pw_wait(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  bool p = false;
  at_gen(a.b, a.gen).wait_faultaware(p);
}

// RULINGS.md M-32 - JUDGED ON THE CONSULTING RANK.  'departs_sent' and
//  'churn_backoffs' are incremented where the departure is decided, which is
//  never the owner (consider_departure_locked returns immediately there).
static void pw_judge(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  uint64_t departs = 0, backoffs = 0, rejoins = 0;
  unsigned k = 0;
  {
    AutoLock<> lock(impl->mutex);
    departs = impl->counters.departs_sent;
    backoffs = impl->counters.churn_backoffs;
    rejoins = impl->counters.leave_rejoin_cycles;
    k = impl->depart_K;
  }
  // 'a.gen' carries the checkpoint period, 'a.red' the generation count
  const int cycles = (a.red > 0) ? (a.red / ((a.gen > 0) ? a.gen : 1)) : 0;
  printf("pwait: rank %d period=%d gens=%d departs=%llu churn_backoffs=%llu"
         " leave_rejoin=%llu depart_K=%u (one per checkpoint would be ~%d)\n",
         Network::my_node_id, a.gen, a.red, (unsigned long long)departs,
         (unsigned long long)backoffs, (unsigned long long)rejoins, k, cycles);
  fflush(stdout);

  // THE BACKOFF MUST HAVE OUTGROWN THE PERIOD.  K doubles from 8 on every
  //  return, so it passes a period of 80 after four of them; the departures
  //  then stop because the eligibility threshold exceeds the period.  The
  //  allowance is generous - twice the doublings it should need - because what
  //  is being tested is CONVERGENCE, not the exact count.
  const uint64_t allowance = 8;
  if(departs > allowance) {
    printf("pwait: FAIL - rank %d asked to leave %llu times over %d generations"
           " while consulting every %d, which is about one per checkpoint: the"
           " departure backoff never outgrew the period, so this rank and every"
           " other one leave and rejoin the subscriber set for the life of the"
           " barrier.  All N-1 of them do it in the same generation, which is"
           " the Omega(N) burst at the owner RULINGS.md P1 forbids (round 10,"
           " PF-6; M-32 is the ruling that any return counts as churn)\n",
           Network::my_node_id, (unsigned long long)departs, a.red, a.gen);
    fflush(stdout);
    exit(5);
  }
  // ... AND IT MUST HAVE GOT THERE BY BACKING OFF, not by never departing at
  //  all.  A rank that never asked to leave has not exercised the adaptation,
  //  and this probe would pass on code that simply never departs.
  if((departs == 0) || (backoffs == 0)) {
    printf("pwait: INCOMPLETE - rank %d made %llu departure request(s) and"
           " recorded %llu churn backoff(s), so it never reached the"
           " leave-and-return cycle this probe is about.  Raise -gens or lower"
           " the period\n",
           Network::my_node_id, (unsigned long long)departs,
           (unsigned long long)backoffs);
    fflush(stdout);
    exit(7);
  }
  if(k <= BarrierImpl::DEPART_K_INITIAL) {
    printf("pwait: FAIL - rank %d ended with depart_K=%u, so the returns were"
           " not judged as churn at all\n",
           Network::my_node_id, k);
    fflush(stdout);
    exit(5);
  }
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
// installslack: the INSTALL-time half of the slack valve (R3-07).
//  Bypassed arrivals that land while the plan is RETIRED are not weighed on
//  receipt - there is no plan to weigh them against - so the rebuild that
//  follows has to weigh them.  Four other guards can hide that, and each step
//  below is there to keep one of them out of the way:
//    - the leaf X has bypassed once before, so its first-bypass retirement
//      (R11-05) is spent;
//    - the owner lowers its own share for good at generation D, which retires
//      the plan; D's own reports then rebuild it when D triggers;
//    - generation D + 1 is lowered by the owner BEFORE anything has made a record
//      for it, so that lowering cannot flush it, and raised by X, so its count
//      does not move and neither M-30 nor G11-01 has anything to do;
//    - X's two arrivals there reach the owner before D triggers.
//  Without the check the new plan gives X a share it never sends through the
//  tree, X's relay waits for it, and generation D + 1 HANGS.

static void run_installslack(void)
{
  const int N = num_ranks();
  const int X = N - 1; // the last rank is a leaf under a relay from 4 ranks up
  const int D = 19;
  const int G = (opt_gens > D + 1) ? opt_gens : D + 6;
  require_radix(2, "installslack");
  Barrier b = Barrier::create_barrier(N + 1); // the owner makes two arrivals
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  auto step = [&](int g) {
    if(!watch(at_gen(b, g), "installslack", 30)) {
      printf("installslack: FAIL - HANG at generation %d\n", g);
      print_owner_counters(b, "installslack");
      exit(3);
    }
  };
  for(int g = 1; g < D; g++) {
    if(g == 5) {
      // X's one earlier bypass: a raise it takes back, and its arrival
      arrive_on(X, at_gen(b, g), 1, /*use_ts=*/1, /*alter=*/1, -1, Event::NO_EVENT,
                /*alter2=*/-1);
    }
    arrive_on(0, at_gen(b, g), 2);
    for(int r = 1; r < N; r++) {
      if((g != 5) || (r != X)) {
        arrive_on(r, at_gen(b, g), 1);
      }
    }
    step(g);
  }
  const GatherSnap warm = gsnap(b);
  (void)at_gen(b, D).alter_arrival_count(-1);     // one arrival from now on
  (void)at_gen(b, D + 1).alter_arrival_count(-1); // ... and none from D + 1
  const GatherSnap lowered = gsnap(b);
  arrive_on(X, at_gen(b, D + 1), 2, /*use_ts=*/1, /*alter=*/1); // X makes it up
  // wait until the owner has counted both; there is nothing else to wait on
  long long ts_acc = 0;
  for(int i = 0; (i < 5000) && (ts_acc < 2); i++) {
    usleep(1000);
    AutoLock<> lock(impl->mutex);
    auto it = impl->generations.find(D + 1);
    ts_acc = (it != impl->generations.end()) ? (long long)it->second->ts_acc : 0;
  }
  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, D), 1);
  }
  step(D);
  const GatherSnap rebuilt = gsnap(b);
  for(int r = 1; r < X; r++) {
    arrive_on(r, at_gen(b, D + 1), 1);
  }
  step(D + 1);
  for(int g = D + 2; g <= G; g++) {
    for(int r = 1; r < N; r++) {
      arrive_on(r, at_gen(b, g), (r == X) ? 2 : 1);
    }
    step(g);
  }
  printf("installslack: N=%d plan live before=%d, after the lowering=%d, after"
         " generation %d=%d; bypassed arrivals counted early=%lld\n",
         N, int(warm.plan_live), int(lowered.plan_live), D, int(rebuilt.plan_live),
         ts_acc);
  print_owner_counters(b, "installslack");
  if(!warm.plan_live || lowered.plan_live || !rebuilt.plan_live || (ts_acc != 2)) {
    printf("installslack: INCOMPLETE - the plan was not retired and rebuilt around"
           " the early arrivals, so this run did not reach the install check\n");
    fflush(stdout);
    exit(7);
  }
  printf("installslack: PASS - all %d generations triggered\n", G);
  fflush(stdout);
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
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  // UP TO 'stop_wait' every rank arrives and waits; after it they do NEITHER
  //  and the owner supplies the whole count.
  //
  // THEY USED TO GO ON ARRIVING, and that is what broke this probe (round 11,
  //  R11-06).  The comment that used to sit here defended it: "letting the
  //  owner supply the whole count instead makes the idle ranks fall behind and
  //  re-subscribe to pull, which perturbs the set".  M-27 then made an ARRIVAL
  //  evidence of participation, so a rank that is still arriving every
  //  generation is not idle, rightly never asks to leave, nothing shrinks, and
  //  the probe failed its own 'applied == 0' assertion on 6 runs out of 6.  The
  //  code was right and the instrument was wrong.
  for(int g = 1; g <= stop_wait; g++) {
    at_gen(b, g).arrive(1);
    for(int r = 1; r < N; r++) {
      GcArgs a{at_gen(b, g), 1, 1};
      prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
    }
    if(!watch(at_gen(b, g), "shrinklatch", 30)) {
      exit(3);
    }
  }
  Event::merge_events(prev).wait();

  // THE QUIET PHASE RUNS UNTIL THE OBSERVABLE SAYS SO, not for a fixed number
  //  of generations and not behind a sleep.  The owner now satisfies every
  //  generation by itself, so it can run the whole remaining budget faster than
  //  one departure request can cross the network, and a fixed count either
  //  finishes before the requests land (which is the instrument, not the code)
  //  or wastes the rest of the run.  Each idle rank is still a SUBSCRIBER, so
  //  the owner's notifications keep reaching it and are what drive its
  //  departure decision - there is nothing to poll and no timer here: the loop
  //  advances generations, which is the unit the idle counter is measured in,
  //  and stops when every other rank has asked to leave.
  int gens_run = stop_wait;
  size_t quiet_wm = 0;
  for(int g = stop_wait + 1; g <= G; g++) {
    at_gen(b, g).arrive(N);
    if(!watch(at_gen(b, g), "shrinklatch", 30)) {
      exit(3);
    }
    gens_run = g;
    uint64_t received = 0, applied_now = 0;
    {
      AutoLock<> lock(impl->mutex);
      received = impl->counters.departs_received;
      applied_now = impl->counters.shrinks_applied;
      quiet_wm = impl->sub_set.size();
    }
    if((received >= static_cast<uint64_t>(N - 1)) && (applied_now > 0)) {
      break;
    }
  }
  printf("shrinklatch: the quiet phase ran %d generation(s) of a %d budget,"
         " leaving sub_set=%zu\n",
         gens_run - stop_wait, G - stop_wait, quiet_wm);
  fflush(stdout);
  // THE REQUESTS CAN OUTLIVE THE BUDGET.  The owner needs nobody else to finish
  //  a quiet generation, so it can run all of them before the first request
  //  arrives - and it applies a request only when a generation TRIGGERS.  So let
  //  the network catch up and run a few more, until one has been applied.
  for(int i = 0; i < 100; i++) {
    usleep(10000);
    {
      AutoLock<> lock(impl->mutex);
      if((impl->counters.departs_received >= static_cast<uint64_t>(N - 1)) &&
         (impl->counters.shrinks_applied > 0)) {
        break;
      }
    }
    gens_run++;
    at_gen(b, gens_run).arrive(N);
    if(!watch(at_gen(b, gens_run), "shrinklatch", 30)) {
      exit(3);
    }
  }

  size_t set_sz = 0;
  uint64_t applied = 0, declined = 0;
  {
    AutoLock<> lock(impl->mutex);
    set_sz = impl->sub_set.size();
    applied = impl->counters.shrinks_applied;
    declined = impl->counters.shrinks_declined;
  }
  printf("shrinklatch: N=%d gens=%d sub_set=%zu applied=%llu declined=%llu\n", N,
         gens_run, set_sz, (unsigned long long)applied, (unsigned long long)declined);
  fflush(stdout);
  // THE ORACLE is the LATCH, not the drain.  'sub_set' races the last rejoin -
  //  a rank can always re-subscribe in the final generation - but a cost test
  //  that has stopped paying out at all cannot be explained away.
  if(applied == 0) {
    // ... AND SAY WHICH HALF FAILED.  'applied == 0' with no departures
    //  RECEIVED is the idle ranks never asking, which is a different defect
    //  from the owner refusing every request, and the quiet loop above knows
    //  the difference.
    uint64_t received = 0;
    {
      AutoLock<> lock(impl->mutex);
      received = impl->counters.departs_received;
    }
    if(received == 0) {
      printf("shrinklatch: FAIL - no rank ever asked to leave (departs_received=0)"
             " across %d quiet generation(s), so the owner never had a request to"
             " apply.  This is the ARRIVING end, not the shrinking end: an idle"
             " subscriber must ask\n",
             gens_run - stop_wait);
      fflush(stdout);
      exit(5);
    }
    printf("shrinklatch: FAIL - shrinking latched off (N=%d, applied=0,"
           " departs_received=%llu), remaining:",
           N, (unsigned long long)received);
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
  //  64 ranks (round 11, G11-08 measured the first decline at N = 64; an
  //  earlier estimate here said 69).  Rather than declare min_ranks=64
  //  and make every min-rank sweep pay for 64 ranks, the probe says plainly
  //  which half it covered, and asserts the other half only where it is
  //  reachable.
  if(declined == 0) {
    printf("shrinklatch: NOTE - the cost test never declined at N=%d, so this"
           " run covered 'shrinking still happens' but NOT 'shrinking is"
           " correctly gated'.  The gated half needs 64 ranks.\n",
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
  // THE HANDLE AND THE LIMIT, BEFORE ANYTHING ELSE.  CI's cross-compiled
  //  ppc64le arm (qemu) failed this probe by dying of advance_barrier()'s
  //  "handle that is not a barrier: 0" instead of the fatal it pins, on a
  //  WORKER thread rather than the one that printed the marker below - and
  //  neither message names the handle or the phase limit, so two CI rounds
  //  could not localise it.  These are the two numbers that do: if 'b' is not a
  //  barrier at generation 1, or MAX_PHASES is not the full field, the probe's
  //  premise is broken before it starts and nothing after it is a result.
  printf("zerohang: N=%d b=%llx gen=%u MAX_PHASES=%llu procs=%d\n", N,
         (unsigned long long)b.id, unsigned(ID(b).barrier_generation()),
         (unsigned long long)Barrier::MAX_PHASES,
         int(Machine::ProcessorQuery(Machine::get_machine())
                 .only_kind(Processor::LOC_PROC)
                 .count()));
  fflush(stdout);
  // ... AND THE PREMISE IS CHECKED, NOT JUST PRINTED.  ctest's
  //  --output-on-failure means the line above is invisible on a PASS, so a
  //  printf alone tells us nothing about the runs that work - which is how the
  //  first instrumented run came back green and taught us nothing.  This
  //  asserts the two things the probe's premise rests on, so a build where
  //  either is wrong says so on every arm instead of dying later of an
  //  unrelated fatal.
  if((Barrier::MAX_PHASES != REALM_BARRIER_MAX_PHASES) ||
     (ID(b).barrier_generation() != 1)) {
    printf("zerohang: INCOMPLETE - the probe's premise does not hold on this"
           " build: a fresh barrier names generation %u (wanted 1) and"
           " MAX_PHASES is %llu (wanted %llu).  Nothing below this point is a"
           " result\n",
           unsigned(ID(b).barrier_generation()), (unsigned long long)Barrier::MAX_PHASES,
           (unsigned long long)REALM_BARRIER_MAX_PHASES);
    fflush(stdout);
    exit(7);
  }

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

// amsg (RULINGS.md P1, M-21) - P1 IS LAYER-AGNOSTIC, SO MEASURE EVERY LAYER.
//
// M-21 settled what "scalable" means: the critical path from the last arrival
// to the trigger must be strictly sublinear, and a process that must HANDLE k
// messages contributes k serialized steps to that path.  N processes unicasting
// to the owner is O(N) latency even though every send is parallel, because the
// owner handles them one after another.
//
// That makes the bound LAYER-AGNOSTIC, which is why this probe exists.  Round 9
// (R9-11) observed that retiring relocation moved the owner's O(N) traffic into
// the EVENT layer: a deferred arrival used to be forwarded to the owner as a
// barrier message, and now the arrival waits locally while the event layer
// delivers the trigger.  A barrier-only count cannot see the difference, so it
// would report a fan-in as fixed when it had only moved.
//
// WHAT IT COUNTS, AND WHY IT TAKES TWO INSTRUMENTS.
//
//  Realm keeps a per-handler active-message count when
//  Config::profile_activemsg_handlers is on, and that is where this probe
//  started.  IT DOES NOT SEE BARRIER MESSAGES.  Across every variant and every
//  scale it reported exactly two handlers - EventSubscribeMessage and
//  SpawnTaskMessage - and never a BarrierAdjust, BarrierReport or
//  BarrierTrigger, which cannot be right for a 16-rank barrier whose arrivals
//  must reach the owner somehow.  The barrier's handlers are delivered by a
//  path the handler-table stats do not record.
//
//  That mattered because it is silent: the instrument reported 0.00 for a
//  steady barrier and the number looked like an answer.  A layer comparison
//  built on it would have been a comparison of one layer with nothing.
//
//  So both layers are read from their own instrument: the active-message table
//  for the EVENT layer, and BarrierCounters - which the barrier maintains for
//  itself - for the BARRIER layer.  Each is labelled with which it is.
//
// EACH VARIANT IS PAIRED WITH A CONTROL THAT HAS IDENTICAL HARNESS TRAFFIC,
// and that pairing is the whole measurement.  The driver mints and fires the
// precondition events with remote task spawns, and those spawns induce event
// traffic of their own AT THE OWNER - the first version of this probe compared
// a deferred-arrival run against a control with no spawns at all, and its
// "control" showed 15 messages per generation at 16 ranks, which was almost
// entirely the harness.  A control must differ from its variant in ONE thing.
//
//   -variant 0  control for 1: the owner-hosted event is minted and fired
//               exactly as in variant 1, and NOBODY WAITS ON IT.  Arrivals are
//               unconditioned.
//   -variant 1  every rank's arrival deferred on that owner-hosted event.
//               R9-11's case - the one relocation used to forward.
//   -variant 2  control for 3: N neighbour-hosted events minted and fired as in
//               variant 3, nobody waiting on them.
//   -variant 3  a true halo: every rank waits on its NEIGHBOUR's event, so no
//               precondition is the owner's.  Against variant 2 this separates
//               "deferred arrivals cost" from "deferred arrivals AT THE OWNER
//               cost".
//
// So the figure to read is variant1 - variant0 and variant3 - variant2, per
// rank count.  An absolute count here means nothing on its own.
//
//   -variant 4  THE BASELINE ITSELF, driven WITHOUT a per-generation round
//               trip.  Variants 0-3 all leave the owner handling O(N) messages
//               even with nothing deferred, and that is either the driver or
//               the barrier - very different claims, so it has to be settled
//               rather than assumed.  Rank 0 issues roughly 3N remote
//               spawn().wait() pairs per generation in those variants; here the
//               arrivals are driven by tasks CHAINED per rank, as cycleN and
//               hist do, so the driver touches each rank once for the whole run
//               instead of once per generation.  If the owner's count collapses
//               to O(1), variants 0-3's baseline was the harness.  If it stays
//               at N-1, a plain barrier costs the owner O(N) event-layer
//               messages per generation, which is a far larger finding than
//               R9-11 and would be a P1 violation on the steady state itself.
//
//               VARIANT 4 DID NOT SETTLE IT.  Chaining removes the driver's
//               per-generation BLOCKING, not its per-generation TRAFFIC: rank 0
//               still spawns N-1 tasks every generation.  It measured 2.40,
//               6.20 and 14.60 at N = 4, 8, 16 - still linear - which is
//               consistent with either answer, so it decided nothing.
//   -variant 5  THE ACTUAL CONTROL.  One spawn per rank for the WHOLE run
//               (AM_LOOP), arriving once per generation with no precondition
//               and no wait, so the driver's traffic is O(N) ONCE rather than
//               O(N) per generation.  Divided over the measured window that is
//               under 0.1 messages per generation, so anything left at the
//               owner is the barrier's own.
//   -variant 6  THE SAME, WITH A BOUNDED LEAD ('-lead K').  Variant 5 is the
//               extreme - every process racing as far ahead as it can - and it
//               cannot say whether aggregation fails at ANY skew or only at
//               large skew.  Here each process arrives at g and then waits for
//               g-K, so at most K generations are open from its point of view.
//               Sweeping K says where, between lock step and unbounded drift,
//               the owner's report rate leaves the radix - which is the
//               difference between "an edge case at extreme skew" and "any
//               unsynchronised producer".
//
// IT REPORTS AND DOES NOT JUDGE.  P1 fixes no constant, and the question here
// is which layer carries what - a verdict would have to encode a radix, a rank
// count and an opinion about the event layer's own fan-out strategy.  The
// numbers and the handler names are what the contract is argued from.
static void run_amsg(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 30;
  const int S = (2 * G) / 3; // measure once the plan has long since settled
  const int v = variant;
  Barrier b = Barrier::create_barrier(N);
  std::vector<Event> ev(N);
  AmCounts at_s;
  CounterSnap bar_s{};

  printf("amsg: N=%d gens=%d variant=%d (%s)\n", N, G, v,
         (v == 1)   ? "deferred ON THE OWNER"
         : (v == 2) ? "control for 3: neighbour events minted, nobody waits"
         : (v == 3) ? "halo: deferred on a NEIGHBOUR"
         : (v == 4) ? "chained drivers (still N-1 spawns/gen - decides nothing)"
         : (v == 5) ? "BASELINE: ONE spawn per rank for the whole run"
         : (v == 6) ? "BOUNDED LEAD: one spawn per rank, at most -lead ahead"
                    : "control for 1: owner event minted, nobody waits");
  fflush(stdout);

  // variant 4 drives the whole run from chained per-rank tasks, so the driver
  //  does not BLOCK on a remote rank per generation - though it still spawns
  //  one per rank per generation, which is why variant 5 exists.
  std::vector<Event> prev(N, Event::NO_EVENT);

  if(v == 6) {
    // same whole-run accounting as variant 5, and for the same reason
    at_s = am_read();
    bar_s = snap(b);
    for(int r = 1; r < N; r++) {
      ScArgs a{b, 1, G, 1, (opt_lead > 0) ? opt_lead : 1};
      prev[r] = cpu(r).spawn(AM_LEAD, &a, sizeof(a));
    }
  }
  if(v == 5) {
    // MEASURED OVER THE WHOLE RUN, NOT A WINDOW, and that is not a detail.
    //  AM_LOOP arrives for every generation as fast as it can - it never waits
    //  - so all the traffic happens in a burst at the start.  Snapshotting at
    //  generation S like the other variants measured a window the work had
    //  already left, and reported 0.00 messages per generation at every scale,
    //  which is not a cheap barrier but an empty window.  A plain 16-rank
    //  barrier must at least deliver tree reports to the owner, so zero was
    //  the tell.
    at_s = am_read();
    bar_s = snap(b);
    // ONE SPAWN PER RANK FOR THE WHOLE RUN.  The owner arrives inline in the
    //  loop below; every other rank is launched once, here.
    for(int r = 1; r < N; r++) {
      ScArgs a{b, 1, G, 1, 0};
      prev[r] = cpu(r).spawn(AM_LOOP, &a, sizeof(a));
    }
  }

  for(int g = 1; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    if((v == 5) || (v == 6)) {
      // the owner still arrives inline each generation - it is the one rank
      //  that needs no spawn.  Everyone else was launched once before the loop
      //  and is arriving on its own.
      bg.arrive(1);
      if(!watch(bg, "amsg", 60)) {
        printf("amsg: FAIL - stalled at generation %d\n", g);
        fflush(stdout);
        exit(3);
      }
      continue;
    }
    if(v == 4) {
      bg.arrive(1); // the owner inline
      for(int r = 1; r < N; r++) {
        GcArgs a{bg, 1, 0}; // arrive, do NOT wait: waiting is what subscribes
        prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
      }
      if(!watch(bg, "amsg", 60)) {
        printf("amsg: FAIL - stalled at generation %d\n", g);
        fflush(stdout);
        exit(3);
      }
      if(g == S) {
        at_s = am_read();
        bar_s = snap(b); // BOTH snapshots, or the barrier figure is the whole
                         //  run divided by the window - round 10 caught this
      }
      continue;
    }
    // THE HARNESS IS THE SAME IN EVERY VARIANT: the events are minted and
    //  fired identically, and only whether the arrivals WAIT on them differs.
    const bool owner_hosted = (v == 0) || (v == 1);
    const bool deferred = (v == 1) || (v == 3);
    const int hosts = owner_hosted ? 1 : N;
    for(int h = 0; h < hosts; h++) {
      rpc_event_id.store(0);
      cpu(owner_hosted ? 0 : h).spawn(RPC_MAKE, nullptr, 0).wait();
      ev[h].id = (realm_id_t)rpc_event_id.load();
    }
    for(int r = 0; r < N; r++) {
      if(deferred) {
        arrive_on(r, bg, 1, 0, 0, -1, owner_hosted ? ev[0] : ev[(r + 1) % N]);
      } else {
        arrive_on(r, bg, 1);
      }
    }
    usleep(2000);
    for(int h = 0; h < hosts; h++) {
      cpu(owner_hosted ? 0 : h).spawn(RPC_FIRE, nullptr, 0).wait();
    }
    if(!watch(bg, "amsg", 60)) {
      printf("amsg: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_s = am_read();
      bar_s = snap(b);
    }
  }
  if((v == 5) || (v == 6)) {
    // every arrival of the run is inside this span, burst and all
    Event::merge_events(prev).wait();
  }
  const double span = ((v == 5) || (v == 6)) ? double(G) : double(G - S);
  am_print("amsg: EVENT layer,", at_s, am_read(), span);
  // THE BARRIER LAYER, from the barrier's own counters.  'reports' is what
  //  children send their parent, 'ts' what a bypassing node sends the owner,
  //  and 'notifies' what a subscriber receives - so at the OWNER the first two
  //  are its inbound fan-in and the third should be absent.
  const CounterSnap bc = snap(b);
  printf("amsg: BARRIER layer, rank %d per generation: reports=%.2f ts=%.2f"
         " flush=%.2f | total=%.2f\n",
         Network::my_node_id, double(bc.reports - bar_s.reports) / span,
         double(bc.ts - bar_s.ts) / span, double(bc.flush - bar_s.flush) / span,
         double((bc.reports - bar_s.reports) + (bc.ts - bar_s.ts)) / span);
  fflush(stdout);
}

// valveleaf - THE SLACK VALVE IS LOAD-BEARING, AND NOTHING IN-TREE NEEDED IT.
//
// Deleting rule 8.1's membership set made the valve the ONLY protection against
// a particular stranding, and round 9 pointed out that no in-tree test fails
// without the valve: barrier_scale_test's P_SLACK passes with it removed,
// because P5's floor expiry puts the altering rank back before the valve is
// ever needed.  A guard nothing exercises is a guard nobody will notice
// breaking, which is the whole lesson of this round.
//
// THE CASE THE VALVE EXISTS FOR.  A LEAF raises naming a LATER generation, and
// the bypassing window is FROM that generation ON, not before it: the floor
// gates arrivals at or above the generation it names.  So from 'far_gen'
// onwards the leaf's arrivals carry a timestamp and bypass the tree, while the
// plan - built from earlier evidence in which the leaf was counted normally -
// still gives it a quota.  Its parent relay sits below its subtree quota
// waiting on rule 1's child-wait for a report that cannot come.  Nothing in the
// tree can notice: the relay is under quota, every other node is at quota, and
// the leaf speaks to nobody but the owner.
//
// THE LEAF ARRIVES TWICE FROM 'far_gen' ON, AND THAT IS WHAT MAKES THIS LEGAL.
// A raise is PERSISTENT (RULINGS.md A1): +1 naming generation 6 raises the
// count for generation 6 AND every generation after it.  The first version of
// this probe gave the leaf one extra arrival at generation 6 only, so from
// generation 7 the barrier expected N+1 and got N - an illegal program that
// stalled on correct code.  Both arms failed, one generation apart, which is
// the signature of a broken probe rather than a finding; it is the same
// mistake round 9 found in 'ovdec', made again here.
//
// The valve notices from state the owner already holds - a bypassed arrival
// takes a share of expected() the tree never sees, so once those exceed the
// plan's slack the tree cannot reach its predicted total and the owner flushes.
// It needs no knowledge of WHICH nodes bypass, which is why it survives the
// membership set it replaced.
//
// ORACLE: the run completes AND 'slack_valve_flushes' is non-zero.  Completion
// alone is not enough - a run that never reached the stranding also completes,
// which is exactly how P_SLACK came to pass with the valve deleted.
// VARIANT 1 - THE SLACK VALVE WITH NOTHING ELSE COVERING FOR IT (round 11,
// G11-05).
//
// Variant 0 below was published as the probe that makes the 'novalve' arm HANG,
// and it does not: with both halves of the valve compiled out the run COMPLETES.
// Two things cover for the valve there - the bypass retirement, which fires on
// the first bypassed arrival the owner ever sees from a node and makes
// everything eager, and the plan switch that follows it.  A probe whose oracle
// is the valve's own counter cannot see that, because an arm that deletes the
// valve deletes the counter's increment too: the clean run and the arm both
// report zero and the probe says INCOMPLETE either way.  Measured at 8 ranks on
// both arms: slack_valve = 0, slack_install = 1 clean and 0 with the arm, run
// completing in both.
//
// So this variant removes every cover and makes the ORACLE THE HANG:
//
//   - The leaf bypasses ONCE EARLY, at generation A, so the owner adds it to
//     'ts_seen_bypassing' and spends the one bypass retirement it has for that
//     node.  A plan is then rebuilt that accounts for the leaf's two arrivals,
//     and the leaf is back in the tree once its arrival floor expires.
//   - Then a NET-ZERO STEP is built at a far-future generation F out of TWO
//     SEPARATE alterations: the OWNER lowers F by one and the LEAF raises it by
//     one, and the leaf makes both of the arrivals its raise obliges on the
//     handle it got back.  Nothing else can save it: the step at F is ZERO, so
//     neither rule 9 nor M-30's step retirement fires (a +k and a -k at one
//     generation leave the count unchanged and the plan still fits); the node
//     has been seen bypassing, so there is no second bypass retirement; and no
//     plan switch happens in between, so the install-time half never runs.
//
//     TWO CALLS AND NOT A CHAIN, and a chain is what the first version of this
//     used.  'apply_alter_locked' handles a NEGATIVE delta by calling
//     enter_flush_from_locked(apply_gen), which makes that generation eager -
//     so a chained '-j' cancels the very hazard the probe is building.  Issued
//     against a generation that has no record yet, that flush finds nothing to
//     mark and the plan stays live into it.  A lowering needs no arrival on its
//     handle (A5), so the owner owes nothing extra for its half.
//   - At F the owner holds ts_acc = 1 and a subtree quota that still includes
//     the leaf's full share, so the tree cannot reach its predicted total, the
//     relay above the leaf sits at or below quota, and nothing flushes.  The
//     receipt-time valve is the only thing that opens it.
//
// Without the valve this HANGS at F, which 'watch' reports as a timeout.  With
// it, the run completes AND the valve is seen to have fired - both are checked,
// because a run that never reached the hazard also completes.
// WHICH OF THE VALVE'S FOUR EARLY RETURNS STOPPED IT.  'slack_valve = 0' says
//  the receipt-time check did not flush; it does not say why, and three attempts
//  at this probe have now ended with that number and no explanation.
//  check_bypass_slack_locked returns early on a reduction barrier, on a
//  non-owner, on a generation ALREADY FLUSHING, with no plan installed, or with
//  the plan retired - and then flushes only when
//  'ts_acc + subtree_quota > expected(gen)'.  This prints every term, read under
//  the mutex, so "it did not fire" becomes "it did not fire BECAUSE".
static void valve_state(Barrier b, int gen, const char *when)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  const bool live = (impl->my_epoch != 0) && (impl->inval_epoch < impl->my_epoch);
  auto it = impl->generations.find(BarrierImpl::gen_t(gen));
  const bool have = (it != impl->generations.end());
  printf(
      "valveleaf: [%s] gen=%d record=%d flushing=%d ts_acc=%lld"
      " subtree_quota=%lld expected=%lld inplan=%d plan_live=%d"
      " watermark=%llu slack_valve=%llu\n",
      when, gen, int(have), have ? int(it->second->flushing) : -1,
      have ? (long long)it->second->ts_acc : -1, (long long)impl->cur_plan.subtree_quota,
      (long long)impl->expected_locked(BarrierImpl::gen_t(gen)),
      int(impl->cur_plan.inplan), int(live), (unsigned long long)impl->generation.load(),
      (unsigned long long)impl->counters.slack_valve_flushes);
  fflush(stdout);
}

static void run_valveleaf_netzero(void)
{
  const int N = num_ranks();
  if(N < 6) {
    // a LEAF UNDER A RELAY is what this is about, and at radix 2 that needs a
    //  tree of depth 3 - six ranks.  Below that the leaf is the owner's own
    //  child and there is no relay to strand.
    printf("valveleaf: SKIP - variant 1 needs at least 6 ranks for a leaf under"
           " a relay at radix 2, have %d\n",
           N);
    fflush(stdout);
    exit(77);
  }
  require_radix(2, "valveleaf");
  const int leaf = N - 1;
  const int A = 4;     // the first, covered bypass
  const int W = 14;    // settle a plan again after it
  const int F = W + 8; // the generation the net-zero step names
  const int G = (opt_gens > 0) ? opt_gens : (F + 4);
  Barrier b = Barrier::create_barrier(N);
  printf("valveleaf: variant 1, N=%d gens=%d - rank %d bypasses once at"
         " generation %d (spending the one bypass retirement), then the owner"
         " lowers and rank %d raises generation %d - a NET-ZERO step\n",
         N, G, leaf, A, leaf, F);
  fflush(stdout);

  // (1) the first raise, with both of its obliged arrivals on the handle
  arrive_on(leaf, at_gen(b, A), 2, /*use_ts=*/1, /*alter=*/1);

  for(int g = 1; g <= W; g++) {
    for(int r = 0; r < N; r++) {
      int cnt = 1;
      if(r == leaf) {
        if(g == A) {
          continue; // both already made, on the handle the raise returned
        }
        if(g > A) {
          cnt = 2; // the raise is persistent
        }
      }
      arrive_on(r, at_gen(b, g), cnt);
    }
    if(!watch(at_gen(b, g), "valveleaf", 60)) {
      printf("valveleaf: FAIL - stalled at generation %d, before the case under"
             " study (the first raise at %d)\n",
             g, A);
      fflush(stdout);
      exit(3);
    }
  }
  const CounterSnap settled = snap(b);
  printf("valveleaf: after settling: bypass_retirements=%llu rebuilds=%llu"
         " slack=%llu slack_install=%llu\n",
         settled.bypass_retire, settled.rebuilds, settled.slack, settled.slack_install);
  fflush(stdout);

  // (2) THE NET-ZERO CHAIN, and the one arrival A7 leaves owed, on its handle.
  //  The leaf owes 2 arrivals at F in all (its base plus the persistent raise);
  //  one of them goes on the chain's handle and bypasses, the other is plain and
  //  goes through the tree.  That is what leaves the tree one short of its quota
  //  at F with nothing but the valve to notice.
  //  THE OWNER MAKES THE '-1' AND THE LEAF THE '+1', and they are separate
  //  calls rather than a chain on one handle.  A chained '-j' is applied by
  //  'apply_alter_locked' with delta < 0, which calls
  //  enter_flush_from_locked(apply_gen) and makes that generation EAGER - so a
  //  chain cancels the very hazard the probe is building.  Issued against a
  //  generation that has no record yet, the flush finds nothing to mark and the
  //  plan stays live into it.  A lowering needs no arrival on its handle (A5),
  //  so the owner owes nothing extra, and the leaf's '+1' still obliges k+1 = 2
  //  there - one of which goes on the handle and bypasses.
  //  THE COUNT AT F, derived once and checked against the probe's own print.
  //  Before the step, expected(F) = N + 1 (the base plus the leaf's persistent
  //  raise from A).  The owner's '-1' takes it to N and the leaf's '+1' puts it
  //  back, so expected(F) = N + 1 throughout - which the 'before the step' and
  //  'after the step' lines print, so a later reader can check it.  Who owes
  //  what there:
  //    - the OWNER owes NOTHING.  Rule 9: a negative alteration behaves as an
  //      arrival - it reduces the count still outstanding, ONE effect applied
  //      once - so the lowering is the owner's arrival at F and arriving again
  //      would over-arrive.
  //    - the LEAF owes THREE: its base one, the one its raise at A added, and
  //      the one this raise adds.  A2 requires k + 1 = 2 of them on the handle
  //      this call returns; all three go there, which is legal because a handle
  //      ORDERS arrivals rather than assigning them (A4).
  //    - the other N - 2 ranks owe one each.
  //  (N - 2) + 3 + 0 = N + 1.  Getting this wrong by one is a HANG at F that
  //  looks exactly like the defect under study - the first version of this
  //  variant gave the leaf two and stalled on BOTH arms, which is the tell.
  valve_state(b, F, "before the step");
  (void)at_gen(b, F).alter_arrival_count(-1);
  arrive_on(leaf, at_gen(b, F), 3, /*use_ts=*/1, /*alter=*/1);
  valve_state(b, F, "after the step and the bypassed arrivals");

  //  At F the count is N+1 again (the owner's -1 and the leaf's +1 cancel), the
  //  leaf has already made its two arrivals on the handle, and the OWNER owes
  //  nothing there - its own share was removed by its own lowering, which is
  //  itself an arrival (rule 9).  So F receives (N-2) + 2 + 1 = N+1.
  for(int g = W + 1; g <= G; g++) {
    for(int r = 0; r < N; r++) {
      if((g == F) && (r == leaf)) {
        continue; // both already made, on the handle the raise returned
      }
      if((g == F) && (r == 0)) {
        // THE OWNER'S LOWERING IS ITS ARRIVAL (rule 9), so arriving again here
        //  would OVER-ARRIVE generation F.  See the derivation above the step:
        //  (N - 2) ranks at one each, the leaf's three on its handle, and
        //  nothing from the owner - which is N + 1 = expected(F).
        continue;
      }
      arrive_on(r, at_gen(b, g), (r == leaf) ? 2 : 1);
    }
    if(g == F) {
      valve_state(b, F, "at F, after every arrival");
    }
    if(!watch(at_gen(b, g), "valveleaf", 60)) {
      printf("valveleaf: FAIL - stalled at generation %d with the net-zero step"
             " at generation %d.  All three of rank %d's arrivals there carry the"
             " raise's timestamp and bypass the tree, while the live plan still"
             " gives it a quota - so the relay above it sits at or below quota"
             " and nothing flushes.  The step is ZERO, so neither"
             " rule 9 nor M-30 retires the plan; the node has already been seen"
             " bypassing, so there is no second bypass retirement; and no plan"
             " switch happens here, so the install-time half of the valve never"
             " runs.  The receipt-time valve is the only thing that opens this,"
             " and this is the hang (round 11, G11-05)\n",
             g, F, leaf);
      fflush(stdout);
      exit(3);
    }
  }

  const CounterSnap end = snap(b);
  print_owner_counters(b, "valveleaf");
  // ---- the preconditions, each of which makes the completion meaningless ----
  if(end.ts == settled.ts) {
    printf("valveleaf: INCOMPLETE - no timestamped arrival reached the owner"
           " after the settling window, so the bypassed arrival this variant is"
           " built around was never sent\n");
    fflush(stdout);
    exit(7);
  }
  if(end.bypass_retire != settled.bypass_retire) {
    printf("valveleaf: INCOMPLETE - the owner retired the plan for a bypassing"
           " node AGAIN (%llu -> %llu) after the settling window.  That covers"
           " for the valve, which is the whole thing this variant removes:"
           " 'ts_seen_bypassing' was supposed to already hold rank %d\n",
           settled.bypass_retire, end.bypass_retire, leaf);
    fflush(stdout);
    exit(7);
  }
  const unsigned long long fired =
      (end.slack - settled.slack) + (end.slack_install - settled.slack_install);
  if(fired == 0) {
    printf("valveleaf: INCOMPLETE - the run completed and NEITHER half of the"
           " valve fired after the settling window, so something else is still"
           " covering for it and the completion proves nothing\n");
    fflush(stdout);
    exit(7);
  }
  printf("valveleaf: PASS - variant 1: %llu valve flush(es) after the settling"
         " window (%llu at receipt, %llu at the plan switch) and generation %d"
         " triggered, with no second bypass retirement to cover for it\n",
         fired, end.slack - settled.slack, end.slack_install - settled.slack_install, F);
  fflush(stdout);
}

static void run_valveleaf(void)
{
  if(variant == 1) {
    run_valveleaf_netzero();
    return;
  }
  const int N = num_ranks();
  const int far_gen = 6; // the generation the raise NAMES
  const int G = (opt_gens > 0) ? opt_gens : (far_gen + 10);
  require_radix(2, "valveleaf"); // a leaf under a relay needs a real tree
  Barrier b = Barrier::create_barrier(N);
  const int leaf = N - 1; // deepest rank: a leaf under a relay at radix 2

  printf("valveleaf: N=%d gens=%d rank %d raises naming generation %d\n", N, G, leaf,
         far_gen);
  fflush(stdout);

  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, 1), 1);
  }
  // THE RAISE, WITH BOTH OF ITS OBLIGED ARRIVALS ON THE RETURNED HANDLE.
  //  A +1 raise needs k+1 = 2 there (RULINGS.md A2/A7).  This used to make one
  //  here and leave the second to the loop below, on a PLAIN handle - the same
  //  illegal split round 9 flagged in allalter, and I wrote it into this probe
  //  while fixing that one elsewhere.  Both go here; the loop skips the leaf at
  //  'far_gen' so the generation still receives exactly N+1.
  arrive_on(leaf, at_gen(b, far_gen), 2, /*use_ts=*/1, /*alter=*/1);
  if(!watch(at_gen(b, 1), "valveleaf", 60)) {
    printf("valveleaf: FAIL - stalled at generation 1\n");
    fflush(stdout);
    exit(3);
  }

  for(int g = 2; g <= G; g++) {
    for(int r = 0; r < N; r++) {
      // The raise is persistent, so from the generation it names the leaf owes
      //  TWO arrivals every generation.  At 'far_gen' itself both were already
      //  issued above on the returned handle, so the leaf is skipped here -
      //  arriving again would over-arrive that generation.
      int cnt = 1;
      if(r == leaf) {
        if(g == far_gen) {
          continue; // both already made, on the handle the raise returned
        }
        if(g > far_gen) {
          cnt = 2;
        }
      }
      arrive_on(r, at_gen(b, g), cnt);
    }
    if(!watch(at_gen(b, g), "valveleaf", 60)) {
      printf("valveleaf: FAIL - stalled at generation %d with rank %d's raise for"
             " generation %d outstanding.  Its arrivals bypass the tree while the"
             " plan still gives it a quota, so its parent relay waits on a child"
             " that cannot report, and the slack valve is what must break that\n",
             g, leaf, far_gen);
      fflush(stdout);
      exit(3);
    }
  }

  const CounterSnap end = snap(b);
  print_owner_counters(b, "valveleaf");
  // EITHER HALF COUNTS.  This used to demand 'slack' alone, and the run that
  //  reached the hazard through the PLAN SWITCH instead - which is the other
  //  half of the same valve, and one round 10 proved individually necessary -
  //  was reported as a run that had not exercised anything.  Observed on this
  //  branch at 8 ranks: slack_valve=0 with slack_install=1, reported INCOMPLETE
  //  while the valve had in fact done its job.
  const unsigned long long fired = end.slack + end.slack_install;
  if(fired == 0) {
    printf("valveleaf: INCOMPLETE - the run completed but NEITHER half of the"
           " slack valve fired, so this did not exercise it.  Completion alone"
           " proves nothing here: a run that never reaches the stranding also"
           " completes, which is how barrier_scale_test's P_SLACK came to pass"
           " with the valve deleted (round 9, R9-08)\n");
    fflush(stdout);
    exit(7);
  }
  printf("valveleaf: PASS - %llu slack-valve flush(es) over %d generations with a"
         " leaf's raise outstanding (%llu at receipt, %llu at the plan switch):"
         " the valve broke the stranding that rule 8.1's membership set used to"
         " prevent\n",
         fired, G, end.slack, end.slack_install);
  fflush(stdout);
}

// hist (RULINGS.md P4/P5) - A BARRIER'S HISTORY MUST NOT MAKE N LARGER.
//
// P5 ends with "the history is not allowed to make N larger for it", and that
// sentence was false.  'gather_backoff' doubles whenever a gathering
// reproduces a plan the owner already holds, and is cleared ONLY by a
// gathering that finds a new one - which, after a permanent pattern change, is
// precisely the gathering it delays.  Quiet generations cleared nothing, so a
// handful of one-off deviations left it armed at 32 and inflated the NEXT
// genuine change from N <= 4 to N = 33.  Round 9 measured that independently,
// twice, and found 200 and even 1000 intervening quiet generations did not
// help.
//
// THE ORACLE IS A COMPARISON, NOT A CONSTANT.  P4 fixes no value of N
// deliberately, so this cannot assert one - but P5's claim is relative and can
// be tested exactly as written: run the SAME permanent change twice, once on a
// barrier with a history of one-off deviations and once on a barrier without,
// and the first must not take materially longer than the second.  Both runs
// are in one process so they see the same scheduling.
//
// 'backoff_forgotten' is checked too, because the comparison alone would also
// pass if neither run ever built up a backoff - in which case there was nothing
// to forget and the probe proved nothing about the fix.
struct HistResult {
  int n;                     // generations from the change until it settles
  unsigned long long forgot; // times a quiet run cleared a non-zero backoff
  unsigned long long across; // flush episodes anywhere across the change
};

static HistResult hist_run(int N, int hiccups, const char *tag)
{
  const int STRIDE = 5;                  // generations between hiccups
  const int warm = 1 + hiccups * STRIDE; // where the hiccups end
  const int quiet = 40;                  // > GATHER_BACKOFF_FORGET (32)
  const int change = warm + quiet;       // the one permanent change
  const int G = change + 40;             // room to settle and stay settled
  Barrier b = Barrier::create_barrier(N);
  std::vector<unsigned long long> flush_at(G + 1, 0);
  std::vector<Event> prev(N, Event::NO_EVENT);

  for(int g = 1; g <= G; g++) {
    // a HICCUP is a one-off deviation that keeps the total constant: rank 1
    //  takes rank 2's arrival for this generation only.  Ranks 1 and 2 are the
    //  OWNER'S OWN CHILDREN at radix 2, so each one's subtree total moves and
    //  the owner sees the deviation.
    const bool hic = (g < warm) && (hiccups > 0) && (((g - 1) % STRIDE) == 0);
    // the PERMANENT change moves an arrival between a different pair, for good
    //
    // ... AND THE PAIR HAS TO CROSS A SUBTREE.  This used to move the arrival
    //  from rank 4 to rank 3, which at radix 2 are BOTH CHILDREN OF RELAY 1:
    //  the two moves cancel inside that relay, its subtree total is unchanged,
    //  it reports at quota exactly as before and the owner never learns
    //  anything happened.  N was therefore 0 in both runs - on HEAD and with
    //  the fix deleted alike - and the comparison that is this probe's whole
    //  purpose was between two zeroes (round 10, E10-02).  The secondary
    //  'forgotten' check was the only thing with teeth.  Rank 3 is under relay
    //  1 and rank 5 under relay 2, so the change is visible at the owner.
    const bool chg = (g >= change);
    at_gen(b, g).arrive(1); // the owner inline
    for(int r = 1; r < N; r++) {
      int cnt = 1;
      if(hic && (r == 1)) {
        cnt = 2;
      } else if(hic && (r == 2)) {
        cnt = 0;
      } else if(chg && (r == 3)) {
        cnt = 2;
      } else if(chg && (r == 5)) {
        cnt = 0;
      }
      if(cnt > 0) {
        GcArgs a{at_gen(b, g), cnt, 1};
        prev[r] = cpu(r).spawn(GC_WAITARR, &a, sizeof(a), prev[r]);
      }
    }
    if(!watch(at_gen(b, g), tag, 60)) {
      printf("hist: FAIL - %s stalled at generation %d\n", tag, g);
      fflush(stdout);
      exit(3);
    }
    // one generation late, exactly as run_recovery explains
    if(g >= 2) {
      flush_at[g - 1] = snap(b).flush;
    }
  }
  Event::merge_events(prev).wait();
  flush_at[G] = snap(b).flush;

  // THE DETECTOR IS TWO GENERATIONS WIDE, AND IT HAS TO BE.  'flush_at[k]' is
  //  sampled once generation k+1 has triggered, so it CERTAINLY includes every
  //  flush for generations at or below k and MAY already include generation
  //  k+1's.  The one-generation test 'flush_at[k] > flush_at[k-1]' therefore
  //  misses a flush whenever the earlier sample ran ahead and swallowed it -
  //  and that is not a corner case: a change that costs exactly ONE flush, at
  //  the change generation itself, reported N = 0 every time.  Measured, after
  //  'hist' had already been repaired once for a different reason and STILL
  //  compared two zeroes (round 10).
  //
  //  'flush_at[k] > flush_at[k-2]' is sound in the direction that matters:
  //  flush_at[k] is at least the flushes up to k and flush_at[k-2] is at most
  //  the flushes up to k-1, so a flush at generation k always shows.  It can
  //  also fire for a flush at k-1, which makes N an OVER-estimate by at most
  //  one - the safe direction for an oracle whose job is to notice a
  //  regression, and the reason every comparison below carries one generation
  //  of slack.
  int last_flush = 0;
  for(int g = change; g <= G; g++) {
    if(flush_at[g] > flush_at[g - 2]) {
      last_flush = g;
    }
  }
  const CounterSnap end = snap(b);
  HistResult r;
  r.n = (last_flush == 0) ? 0 : (last_flush - change + 1);
  r.forgot = end.forgot;
  // ... and the same vacuity guard run_recovery carries: if the permanent
  //  change produced no flush episode ANYWHERE, the owner never saw it and N
  //  is not a measurement of anything.
  r.across = flush_at[G] - flush_at[change - 2];
  printf("hist: %s hiccups=%d change_at=%d last_flush_at=%d N=%d forgotten=%llu"
         " flush_across=%llu\n",
         tag, hiccups, change, last_flush, r.n, r.forgot, r.across);
  fflush(stdout);
  return r;
}

static void run_hist(void)
{
  const int N = num_ranks();
  require_radix(2, "hist");
  const int k = (variant > 0) ? variant : 40; // one-off deviations beforehand

  const HistResult clean = hist_run(N, 0, "no-history");
  const HistResult dirty = hist_run(N, k, "with-history");

  // FIRST: DID EITHER RUN SEE THE CHANGE AT ALL?  A comparison of two zeroes
  //  passes whatever the code does, and this probe spent a whole round being
  //  exactly that - first because the pair of ranks it moved an arrival
  //  between were siblings under one relay, so their moves cancelled before
  //  the owner saw them, and then, after that was fixed, because the
  //  per-generation flush detector could not see a flush at the change
  //  generation itself.  Both were found by measuring, not by reading.
  if((clean.across == 0) || (dirty.across == 0)) {
    printf("hist: INCOMPLETE - the permanent change produced no flush episode"
           " anywhere (no-history=%llu with-history=%llu), so the owner never"
           " saw it and neither N is a measurement.  Check that the pair of"
           " ranks the change moves an arrival between are in DIFFERENT"
           " subtrees\n",
           clean.across, dirty.across);
    fflush(stdout);
    exit(7);
  }

  // P5, stated as written: the history may not make N larger.  The allowance
  //  is deliberately generous - a couple of generations of scheduling noise is
  //  not what this is about, and the defect it guards multiplied N by eight.
  const int allowance = clean.n + 4;
  if(dirty.n > allowance) {
    printf("hist: FAIL - the same permanent change took N=%d on a barrier with"
           " %d earlier one-off deviations against N=%d on one with none, after"
           " %d quiet generations in between.  RULINGS.md P5 says the history is"
           " not allowed to make N larger: the gathering backoff is still armed"
           " from deviations that are long over, and it delays exactly the"
           " gathering that would learn the new pattern\n",
           dirty.n, k, clean.n, 40);
    fflush(stdout);
    exit(5);
  }
  // ... and the run must actually have had a backoff to forget, or the
  //  comparison above is vacuous.
  if(dirty.forgot == 0) {
    printf("hist: FAIL - N=%d against %d is within the allowance, but no quiet"
           " run ever cleared a non-zero backoff, so this run never built one"
           " up and says nothing about whether history is forgotten.  Raise the"
           " deviation count (-variant k) or check that the hiccups deviate\n",
           dirty.n, clean.n);
    fflush(stdout);
    exit(5);
  }
  printf("hist: PASS - N=%d with %d earlier deviations against N=%d with none"
         " (allowance %d), and %llu backoff(s) forgotten on quiet runs\n",
         dirty.n, k, clean.n, allowance, dirty.forgot);
  fflush(stdout);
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
  // 200, not 48.  THE GUARD BELOW IS A RATE, AND A RATE NEEDS SAMPLES.
  //  Round 9 measured this probe at 0.29-0.83 across 60 runs on a single node
  //  with shared-memory ranks, against 0.42-0.54 stable across three runs on
  //  eight nodes over InfiniBand - so on a busy machine the environment noise
  //  (a factor of about 2.8) was WIDER than the regression the guard has to
  //  catch (0.50 -> 1.00 at R=4, a factor of 2), and 23 of those 60 runs failed
  //  on unmodified code.  A guard that fires on correct code is worse than no
  //  guard: it trains whoever sees it to raise the constant.
  //
  //  The window is what fixes that, not the constant.  A 48-generation run
  //  measures over 24 generations; 200 measures over 100, which cuts the
  //  standard error by about half, and costs only runtime.  If it is still
  //  noisy where you are, raise '-gens' further rather than the guard - the
  //  printed window size says how many generations backed the number.
  const int G = (opt_gens > 0) ? opt_gens : 200;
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
         " (relearn baseline 1/R=%.2f) over gens %d-%d (%d-generation window)\n",
         N, G, R, base, (base == 1) ? "yes" : "no", per_gen, 1.0 / (double)R, warm, G,
         measured_gens);
  printf("cycleN: runlen=%d base=%d rebuilds/gen=%.2f declined/gen=%.2f\n", R, base,
         reb_gen, dec_gen);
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
  const int settle = G / 2;   // the switch happens here, long after plan 1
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
    // SAMPLED ONE GENERATION LATE, AND THAT IS THE FIX FOR AN OFF-BY-ONE.
    //  Taking the count the instant watch(g) returns is racy: the owner's flush
    //  for generation g is not ordered against the waiter's wakeup, so g's flush
    //  could land in the sample for g+1 and the reported figure drifted by one
    //  between runs on the same code (round 9 saw it print 1 and 2 alternately;
    //  so did this branch's own jobs).
    //
    //  Generations trigger in WATERMARK ORDER and a flush for g is entered while
    //  g is being processed, so once g+1 has triggered, g's flush is certainly
    //  counted.  Sampling with a one-generation lag is therefore exact rather
    //  than merely likelier to be right - it rests on the ordering the protocol
    //  guarantees, not on a delay.
    if(g >= 2) {
      flush_at[g - 1] = snap(b).flush;
    }
  }
  Event::merge_events(prev).wait();
  flush_at[G] = snap(b).flush;

  // the last generation at or after the switch that still flushed
  // THE DETECTOR IS TWO GENERATIONS WIDE, AND IT HAS TO BE.  'flush_at[k]' is
  //  sampled once generation k+1 has triggered, so it CERTAINLY includes every
  //  flush for generations at or below k and MAY already include generation
  //  k+1's.  The one-generation test 'flush_at[k] > flush_at[k-1]' therefore
  //  misses a flush whenever the earlier sample ran ahead and swallowed it -
  //  and that is not a corner case: a change that costs exactly ONE flush, at
  //  the change generation itself, reported N = 0 every time.  Measured, after
  //  'hist' had already been repaired once for a different reason and STILL
  //  compared two zeroes (round 10).
  //
  //  'flush_at[k] > flush_at[k-2]' is sound in the direction that matters:
  //  flush_at[k] is at least the flushes up to k and flush_at[k-2] is at most
  //  the flushes up to k-1, so a flush at generation k always shows.  It can
  //  also fire for a flush at k-1, which makes N an OVER-estimate by at most
  //  one - the safe direction for an oracle whose job is to notice a
  //  regression, and the reason every comparison below carries one generation
  //  of slack.
  int last_flush = 0;
  for(int g = settle; g <= G; g++) {
    if(flush_at[g] > flush_at[g - 2]) {
      last_flush = g;
    }
  }
  printf("recovery: N=%d gens=%d switch_at=%d last_flush_at=%d => N_repetitions=%d\n", N,
         G, settle, last_flush, (last_flush == 0) ? 0 : (last_flush - settle + 1));
  fflush(stdout);

  // A SWITCH THAT COST NOTHING AT ALL DID NOT HAPPEN, and THAT is the failure
  //  mode this probe could not see.  N == 0 is reported for two very different
  //  runs: one that settled inside the sampling lag (good), and one in which
  //  the owner never noticed the pattern change at all - which is exactly how
  //  'hist' came to compare two zeroes for a whole round, because its pair of
  //  ranks were siblings under one relay and their moves cancelled before the
  //  owner saw them (round 10, E10-02).  Ranks 1 and 2 are the owner's OWN
  //  children at radix 2, so the change must be visible here; if the flush
  //  count never moves across the switch at all, the shape of the probe has
  //  drifted and nothing it reports means anything.
  //
  //  Measured across the whole window rather than per generation, because the
  //  per-generation attribution is only accurate to one generation (see the
  //  sampling note above): a flush for the switch generation itself may be
  //  counted in the sample before it, which is why N == 0 is a legitimate
  //  result and not in itself suspicious.
  if(settle >= 2) {
    const unsigned long long across = flush_at[G] - flush_at[settle - 2];
    if(across == 0) {
      printf("recovery: INCOMPLETE - the pattern switch at generation %d produced"
             " no flush episode anywhere in generations %d-%d, so the owner never"
             " saw it.  A probe that measures how long recovery takes cannot run"
             " on a change that needs no recovery\n",
             settle, settle - 1, G);
      fflush(stdout);
      exit(7);
    }
  }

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
         " generation %d\n",
         (last_flush == 0) ? 0 : (last_flush - settle + 1),
         (last_flush == 0) ? settle : (last_flush + 1));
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
  require_radix(2, "relocall"); // the oracle below is a report rate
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
//
// M-30 ADDED THE SECOND, STRICTER HALF.  The tail measurement below answers
// "does the fast path come back", and it always did: the plan is retired at
// the call and rebuilt a few generations later.  The maintainer's ruling is
// stronger than that - the generations between the call and the generation it
// NAMES never changed their arrival pattern, so they are owed the fast path
// and must not pay a rebuild at all.  So the probe now also measures a WARM
// window either side of the call: ten generations to settle, then the raise,
// then twenty more, over which the owner must record no flush episode and no
// plan rebuild whatsoever.  Pre-fix that window contains exactly one rebuild
// and the flush episodes that gather it.
// farfut -variant 1 (M-30, and the hole a hostile read of it found) - THE
// RETIREMENT MUST SURVIVE A DRAIN THAT STEPS OVER THE GENERATION.
//
// M-30 moved rule 9's plan retirement off the call and onto the trigger path,
// where it fires when the generation an alteration NAMES is the one about to
// open.  One generation of look-ahead is not enough on its own: the drain in
// check_triggers_locked advances the watermark as far as the completed
// generations reach, in ONE critical section, and coalescing several triggers
// that way is explicitly supported.  If the drain steps from below the named
// generation to at or above it, the prune folds the step away and the
// look-ahead test finds nothing - and for a POSITIVE alteration there is no
// other backstop, because the quota comparison beside it only trips when a
// plan OVER-predicts and a raise can only make it under-predict.  The plan then
// stays live and under-predicting for the rest of the barrier's life.
//
// This builds that interleaving deliberately: every rank arrives at the named
// generation FIRST, then the generations below it are filled in with the
// earliest completed LAST, so a single arrival completes the whole span.
//
// THE ORACLE IS 'step_retirements', a counter of its own.  A probe for this
// cannot use the flush rate - the owner's slack valve covers for an
// under-predicting plan, which is why there is no hang to see - and it cannot
// use 'plan_rebuilds_declined', which half a dozen paths share.
static void run_farfut_coalesce(void)
{
  const int N = num_ranks();
  const int W = 10;        // warm generations: a plan is installed and settled
  const int G_alt = W + 5; // the generation the raise names
  require_radix(2, "farfut");
  Barrier b = Barrier::create_barrier(N);

  for(int g = 1; g <= W; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "farfut", 30)) {
      printf("farfut: FAIL - stalled warming up at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }

  const GatherSnap pre = gsnap(b);

  // THE OWNER RAISES, and that is load-bearing rather than incidental.  A
  //  REMOTE node's gated arrival reaches the owner as a ts-arrival, and the
  //  owner retires the live plan on the first one it ever sees from that node
  //  (rule 8.1, 'ts_seen_bypassing') - which would leave nothing for the test
  //  under study to retire, and the probe would fail on a correct build for a
  //  reason that has nothing to do with it.  The owner applies its own
  //  alteration inline and sends itself no message, so the plan stays live.
  //
  //  It raises generation G_alt by one and makes BOTH of the arrivals the
  //  raise obliges (k+1 = 2) on the handle it returned - RULINGS.md A2.  It
  //  still owes its base arrival there, so the raise is legal (A5).
  arrive_on(0, at_gen(b, G_alt), 2, /*use_ts=*/1, /*alter=*/1);
  // every other rank arrives at G_alt too, so that generation is COMPLETE
  //  while the watermark is still at W and cannot trigger yet.
  for(int r = 1; r < N; r++) {
    arrive_on(r, at_gen(b, G_alt), 1);
  }

  // fill the span above the watermark, HIGHEST FIRST, so nothing can trigger
  //  until the last one lands
  for(int g = G_alt - 1; g >= W + 2; g--) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
  }
  // ... and now generation W+1, whose completion drains the whole span in one
  //  critical section.  Sampled FIRST: if the plan is already retired at this
  //  point there is nothing for the test under study to retire, and a zero
  //  below would mean nothing.
  const GatherSnap before_drain = gsnap(b);
  for(int r = 0; r < N; r++) {
    arrive_on(r, at_gen(b, W + 1), 1);
  }
  if(!watch(at_gen(b, G_alt), "farfut", 60)) {
    printf("farfut: FAIL - stalled draining generations %d-%d\n", W + 1, G_alt);
    fflush(stdout);
    exit(3);
  }

  const GatherSnap end = gsnap(b);
  printf("farfut: coalesced drain %d-%d (raise names %d) step_retirements=%llu"
         " declined=%llu rebuilds=%llu\n",
         W + 1, G_alt, G_alt, end.step_retirements - pre.step_retirements,
         end.declined - pre.declined, end.rebuilds - pre.rebuilds);
  fflush(stdout);
  if(!before_drain.plan_live) {
    printf("farfut: INCOMPLETE - the plan was already retired before the drain"
           " (epoch state), so there was nothing for the retirement under test"
           " to retire and a count of zero says nothing.  Something else in the"
           " warm-up retired it - check bypass_retirements and the gathering"
           " counters\n");
    fflush(stdout);
    exit(7);
  }
  if(end.step_retirements == pre.step_retirements) {
    printf("farfut: FAIL - the drain advanced the watermark from %d to %d in one"
           " critical section, stepping over the generation the raise names, and"
           " the plan was never retired.  A raise cannot be caught by the quota"
           " comparison (it makes a plan UNDER-predict), so the live plan now"
           " under-predicts every later generation for the life of the barrier"
           " (RULINGS.md M-30)\n",
           W, G_alt);
    fflush(stdout);
    exit(5);
  }
  printf("farfut: PASS - %llu step retirement(s) across a drain that coalesced"
         " generations %d-%d\n",
         end.step_retirements - pre.step_retirements, W + 1, G_alt);
  fflush(stdout);
}

static void run_farfut(void)
{
  if(variant == 1) {
    run_farfut_coalesce();
    return;
  }
  // VARIANT 2 - THE ARRIVAL, NOT THE ALTERATION (round 11, R11-05).  Variant 0
  //  below makes the far-future raise and NO arrival at it (count 0), so no
  //  bypassed arrival ever reaches the owner and the only thing under test is
  //  rule 9's deferral.  But the raise OBLIGES k+1 arrivals at the generation
  //  it names, on the handle it returned, and a client may make them straight
  //  away - A5 only requires that it still owed one when it called.  Those
  //  arrivals carry the handle's timestamp, so they BYPASS the tree, and the
  //  owner used to retire the live plan the moment it saw the first one from a
  //  node, whatever generation it named.  Every generation between then and the
  //  named one then ran eager - the same cost M-30 removed on the alteration
  //  path, reached by the other half of the same call.
  const bool early_arrival = (variant == 2);
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 60;
  // NOT named FAR: that is a legacy Windows macro (windef.h defines it empty
  //  for far-pointer qualifiers), so 'const int FAR = ...' expands to
  //  'const int = ...' and MSVC rejects it.  Caught only by the Windows CI arm.
  const int far_gen = G + 50; // far beyond anything this run reaches
  // the warm window the M-30 half is measured over: W generations to settle a
  //  plan, the raise, then M more.  Both are well inside G.
  const int W = 10;
  const int M = 20;
  Barrier b = Barrier::create_barrier(N);

  // gens 1..W - PLAIN, and long enough for a plan to install and settle, so
  //  that anything the window below records is attributable to the raise.
  for(int g = 1; g <= W; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "farfut", 30)) {
      printf("farfut: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }

  // rank 1 raises a far-future generation.  It still owes its arrival there,
  //  so the raise is legal (RULINGS.md A5), and nothing in this run ever
  //  reaches it.  arrive_on blocks until the call has returned on rank 1.
  const CounterSnap pre = snap(b);
  //  'early_arrival' makes the two arrivals the raise obliges (k + 1 = 2, A2)
  //  on the handle it returns, immediately, which is what sends the bypassed
  //  arrival naming 'far_gen'.
  arrive_on(1, at_gen(b, far_gen), early_arrival ? 2 : 0,
            /*use_ts=*/early_arrival ? 1 : 0,
            /*alter=*/1);

  // gens W+1..W+M - still PLAIN, and the pattern is identical to the window
  //  before the call.  M-30: these generations are owed the fast path.
  for(int g = W + 1; g <= W + M; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "farfut", 30)) {
      printf("farfut: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }
  const CounterSnap mid = snap(b);
  const unsigned long long d_fl = mid.flush - pre.flush;
  const unsigned long long d_reb = mid.rebuilds - pre.rebuilds;
  const unsigned long long d_byp = mid.bypass_retire - pre.bypass_retire;
  printf("farfut: M-30 window gens %d-%d flush=%llu rebuilds=%llu"
         " bypass_retirements=%llu (raise names %d, early_arrival=%d)\n",
         W + 1, W + M, d_fl, d_reb, d_byp, far_gen, int(early_arrival));
  fflush(stdout);
  // VARIANT 2 IS JUDGED ON THE RETIREMENT AND THE REBUILD, NOT ON 'flush'.  A
  //  bypassed arrival naming a FUTURE generation legitimately flushes THAT
  //  generation: R3-07's slack valve sees 'ts_acc + subtree_quota' exceed
  //  expected() there and makes it eager, which is one generation's cost, far
  //  away, and is what stops a relay stranding when it comes.  'flush_episodes'
  //  cannot say which generation an episode was for, so insisting on zero here
  //  would be an oracle that fails on correct behaviour - the broken-instrument
  //  failure this round had four of.  What must be zero is the RETIREMENT of
  //  the live plan and the rebuild that follows it, because those are what cost
  //  the generations in this window their fast path.
  if(early_arrival) {
    if((d_reb != 0) || (d_byp != 0)) {
      printf("farfut: FAIL - the two arrivals the raise obliges at generation %d,"
             " made early, cost %llu plan rebuild(s) and %llu bypass retirement(s)"
             " in generations %d-%d, whose arrival pattern never changed.  The"
             " plan is wrong from the generation the arrival NAMES on and not"
             " before it: for every generation below, rank 1 arrives through the"
             " tree and the plan describes it exactly (round 11, R11-05; M-30 is"
             " the same carve-out on the alteration half of this call)\n",
             far_gen, d_reb, d_byp, W + 1, W + M);
      fflush(stdout);
      exit(5);
    }
    // ... AND THE DEFERRAL MUST ACTUALLY BE ARMED, or this variant is variant 0
    //  with extra steps: without a bypassed arrival having reached the owner
    //  there is nothing to defer and the zeros above mean nothing.
    if(mid.ts == pre.ts) {
      printf("farfut: INCOMPLETE - no timestamped arrival reached the owner in"
             " this window (ts_arrivals_received unchanged), so the bypassed"
             " arrival that this variant exists for was never sent and the"
             " retirement had nothing to defer\n");
      fflush(stdout);
      exit(7);
    }
  } else if((d_fl != 0) || (d_reb != 0)) {
    printf("farfut: FAIL - a raise naming generation %d cost %llu flush episode(s)"
           " and %llu plan rebuild(s) in generations %d-%d, whose arrival pattern"
           " never changed.  RULINGS.md M-30: the carve-out covers the generation"
           " the call NAMES, not the one that happened to be open when it was"
           " made, so rule 9's retirement belongs at that generation and not at"
           " the call\n",
           far_gen, d_fl, d_reb, W + 1, W + M);
    fflush(stdout);
    exit(5);
  }

  // The tail measurement's window, which has to start ABOVE the M-30 window:
  //  taking the last third of the whole run would include generations the
  //  M-30 window already covers, and with a short '-gens' it would not be
  //  reached by the loop at all, leaving 'at_s' zeroed and the rate measured
  //  from generation 1.
  if(G < (W + M + 6)) {
    printf("farfut: FAIL - -gens %d leaves no tail window above the M-30 window"
           " (needs at least %d)\n",
           G, W + M + 6);
    fflush(stdout);
    exit(3);
  }
  const int S = (W + M + 1) + ((G - W - M) / 3);
  CounterSnap at_s{};
  std::vector<Event> prev(N, Event::NO_EVENT);
  for(int g = W + M + 1; g <= G; g++) {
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
  const double fpg = double(end.flush - at_s.flush) / double(G - S);
  printf("farfut: N=%d gens=%d raise_names=%d flush/gen=%.2f over gens %d-%d\n", N, G,
         far_gen, fpg, S, G);
  fflush(stdout);
  if(fpg > 0.5) {
    printf("farfut: FAIL - the owner flushes every generation while a far-future"
           " raise is outstanding, on an arrival pattern that never changes,"
           " which RULINGS.md P1/P2 forbids\n");
    fflush(stdout);
    exit(5);
  }
  printf("farfut: PASS - %.2f flush/gen with a raise outstanding for generation"
         " %d\n",
         fpg, far_gen);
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
// ORACLE: the owner's flush rate per generation in a settled window.  It used
// to PRINT 'bypass_readmissions' beside that rate, but never asserted on it,
// and the counter is gone with rule 8.1's membership set.  No floor check is
// added in its place, and deliberately: this rank raises for a FAR-FUTURE
// generation, so it holds no floor below the generation it altered and floor
// expiry is irrelevant to it.  The rate is the whole oracle here.
// stepreact (round 11, G11-01) - EVIDENCE GATHERED BEFORE A COUNT STEP MUST NOT
// BUILD THE PLAN FOR AFTER IT.
//
// M-30 defers rule 9's retirement to the generation the alteration NAMES, and
// retire_at_count_step_locked performs it on the trigger path.  Two statements
// later, in the SAME critical section, check_triggers_locked builds a plan from
// whatever the drain gathered - and what it gathered came from a generation
// BELOW the step.  The consequences chain:
//
//   - the plan computed from pre-step evidence is the pre-step plan, so its
//     hash matches 'last_plan_hash';
//   - the retirement two statements above has just made plan_retired_locked()
//     true, so the identical-plan SKIP is bypassed and the REACTIVATION arm
//     runs instead;
//   - the stale plan goes straight back out with its pre-step subtree quota -
//     one Invalidate and one NewPlan, back to back - and the gathering backoff
//     doubles for a gathering that taught nothing.
//
// Net effect: the retirement M-30 exists to perform is undone one statement
// after it happens, and 'farfut -variant 1' - which judges the retirement
// itself - cannot see it, because the retirement really did occur.
//
// WHY A RAISE AND NOT A DROP.  Under a drop the reinstated plan OVER-predicts
// and build_new_plan_locked's own over-predict decline catches it, so the only
// loss is the wasted gathering.  Under a RAISE it under-predicts, which no
// test downstream rejects: relays fire early, the remainder arrives behind
// them, nothing hangs and nothing complains.  That is the case this probe
// builds.
//
// THE ORACLE IS 'plan_reactivations', NOT the discard counter.  A mutation that
// leaves the counter and removes only the 'have_agg = false' beside it would
// pass an oracle that read the counter, so the counter is PRINTED as the proof
// the branch ran and the verdict is taken from the symptom: a reactivation
// inside the trigger that retired the plan, leaving a live plan whose
// subtree_quota is below expected() at the generation it now governs.
//
// Variant 0 is the look-ahead arm: the step is at 'watermark + 1' and
// 'alter_steps' still holds it.  Variant 1 is the coalescing arm: the drain
// advances past the step in one critical section and the prune folds the entry
// away, so the evidence is stale against a step that only the prune saw.
static void run_stepreact(void)
{
  const int N = num_ranks();
  if(N < 4) {
    printf("stepreact: SKIP - needs at least 4 ranks, have %d\n", N);
    fflush(stdout);
    exit(77);
  }
  require_radix(2, "stepreact");
  const int W = 10;        // warm generations: a plan is installed and settled
  const int G_alt = W + 5; // the generation the raise names
  Barrier b = Barrier::create_barrier(N);

  for(int g = 1; g <= W; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled warming up at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }

  // VARIANT 2 - THE SAME DEFECT IN THE BYPASS PATH (round 11, the dual).  The
  //  discard weighs the gathered evidence against the generation at which this
  //  critical section learned the pattern changes, and there are TWO sources of
  //  that: a count step and a DEFERRED BYPASS RETIREMENT.  The first version
  //  weighed only the step, so a trigger that retired the plan for a bypassing
  //  node handed the pre-bypass evidence straight to build_new_plan_locked and
  //  reactivated the stale plan - G11-01 exactly, one path over.
  //
  //  The shape is variant 0's with the count step replaced by a NET-ZERO step
  //  built from two calls, so that 'stepped_at' is 0 and only the bypass can
  //  invalidate the evidence: the owner lowers G_alt and the leaf raises it, and
  //  the leaf makes both of the arrivals it owes there on the handle it got
  //  back, which BYPASS.  That bypass is the leaf's first, so it arms the
  //  deferral for G_alt; at the trigger of G_alt - 1 it comes due, retires the
  //  plan, and the evidence gathered at G_alt - 1 - where the leaf still arrived
  //  through the tree - must be discarded rather than rebuilt from.
  //
  //  Counts: expected(g) = N from G_alt on (the owner's -1 and the leaf's +1
  //  cancel).  The owner owes NOTHING from G_alt on - rule 9 makes its lowering
  //  its arrival and the lowering is persistent - the leaf owes TWO (its base
  //  plus the raise), and the other N - 2 owe one each: (N - 2) + 2 = N.
  if(variant == 2) {
    const int leaf = N - 1;
    // generations W+1 .. G_alt-3, above the warm-up loop that has already run
    for(int g = W + 1; g <= G_alt - 3; g++) {
      for(int r = 0; r < N; r++) {
        arrive_on(r, at_gen(b, g), 1);
      }
      if(!watch(at_gen(b, g), "stepreact", 30)) {
        printf("stepreact: FAIL - stalled at generation %d\n", g);
        fflush(stdout);
        exit(3);
      }
    }
    // the deviation that declares a gathering for G_alt - 1
    arrive_on(0, at_gen(b, G_alt - 2), 1);
    for(int r = 3; r < N; r++) {
      arrive_on(r, at_gen(b, G_alt - 2), 1);
    }
    arrive_on(2, at_gen(b, G_alt - 2), 2);
    if(!watch(at_gen(b, G_alt - 2), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled at the deviating generation %d\n", G_alt - 2);
      fflush(stdout);
      exit(3);
    }
    // the net-zero step at G_alt, from two calls, and the leaf's two bypassed
    //  arrivals there.  TWO CALLS AND NOT A CHAIN: a chained '-j' is applied
    //  with delta < 0, which calls enter_flush_from_locked(apply_gen) and makes
    //  that generation eager - and an eager generation yields evidence of its
    //  own, above the step, which is the trap stepreact -variant 1 fell into.
    (void)at_gen(b, G_alt).alter_arrival_count(-1);
    arrive_on(leaf, at_gen(b, G_alt), 2, /*use_ts=*/1, /*alter=*/1);

    const GatherSnap pre2 = gsnap(b);
    printf("stepreact(v2): before the trigger under study: plan_live=%d subq=%lld"
           " declared_for=%llu step_retirements=%llu reactivations=%llu"
           " bypass_pending_at=%d\n",
           int(pre2.plan_live), pre2.subq, pre2.declared_for, pre2.step_retirements,
           pre2.reactivations, G_alt);
    fflush(stdout);

    // G_alt - 1 completes on the OLD uniform pattern: complete evidence that
    //  reproduces the live plan, gathered BELOW the generation the bypass names
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, G_alt - 1), 1);
    }
    if(!watch(at_gen(b, G_alt - 1), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled at generation %d\n", G_alt - 1);
      fflush(stdout);
      exit(3);
    }

    const GatherSnap at2 = gsnap(b);
    printf("stepreact(v2): AFTER: plan_live=%d subq=%lld expected_at_next=%d"
           " step_retirements=+%llu reactivations=+%llu rebuilds=+%llu"
           " stale_discarded=+%llu\n",
           int(at2.plan_live), at2.subq, N, at2.step_retirements - pre2.step_retirements,
           at2.reactivations - pre2.reactivations, at2.rebuilds - pre2.rebuilds,
           at2.stale_discarded - pre2.stale_discarded);
    fflush(stdout);

    // finish legally: expected is N from G_alt on, the owner owes nothing and
    //  the leaf owes two
    for(int g = G_alt; g <= G_alt + 8; g++) {
      for(int r = 1; r < N; r++) {
        if((g == G_alt) && (r == leaf)) {
          continue; // both already made, on the handle the raise returned
        }
        arrive_on(r, at_gen(b, g), (r == leaf) ? 2 : 1);
      }
      if(!watch(at_gen(b, g), "stepreact", 30)) {
        printf("stepreact: FAIL - stalled at generation %d after the net-zero"
               " step (expected=%d)\n",
               g, N);
        fflush(stdout);
        exit(3);
      }
    }

    if(!pre2.plan_live) {
      printf("stepreact: INCOMPLETE - no live plan going into the trigger under"
             " study, so there was nothing for the bypass retirement to retire"
             " and nothing for a reactivation to reinstate\n");
      fflush(stdout);
      exit(7);
    }
    if(at2.reactivations > pre2.reactivations) {
      printf("stepreact: FAIL - the trigger that retired the plan for a BYPASSING"
             " NODE at generation %d REACTIVATED it in the same critical section"
             " (+%llu) from evidence gathered at generation %d, where that node"
             " still arrived through the tree.  The discard weighs only the"
             " count step, and a deferred bypass retirement invalidates the"
             " evidence for the same reason (round 11, the dual of G11-01)\n",
             G_alt, at2.reactivations - pre2.reactivations, G_alt - 1);
      fflush(stdout);
      exit(5);
    }
    if(at2.stale_discarded == pre2.stale_discarded) {
      printf("stepreact: INCOMPLETE - no reactivation, but the discard branch"
             " never ran either, so this run did not reach the case under study."
             " Either no gathering was declared for generation %d, or the"
             " deferral was not armed at %d (check that the leaf's arrivals"
             " there really bypassed), or the net-zero step was not net zero\n",
             G_alt - 1, G_alt);
      fflush(stdout);
      exit(7);
    }
    printf("stepreact: PASS - variant 2: the trigger retired the plan for a"
           " bypassing node at generation %d and discarded the evidence gathered"
           " at %d (+%llu) instead of rebuilding from it; no reactivation\n",
           G_alt, G_alt - 1, at2.stale_discarded - pre2.stale_discarded);
    fflush(stdout);
    return;
  }

  // THE OWNER RAISES, for the same reason farfut -variant 1 makes the owner the
  //  alterer: a REMOTE node's gated arrival reaches the owner as a ts-arrival
  //  and retires the live plan on first sight (rule 8.1), which would leave
  //  nothing for the retirement under study to retire and no live plan for the
  //  reactivation to reinstate.  The owner applies its own alteration inline.
  //
  //  COUNT ZERO: this call ALTERS and does not arrive.  The arrivals the raise
  //  obliges (k + 1 = 2, RULINGS.md A2) are made further down, on the handle
  //  this one returned - 'my_ts' carries it, and 'use_ts' picks it back up.
  arrive_on(0, at_gen(b, G_alt), 0, /*use_ts=*/1, /*alter=*/1);

  // the generations between the warm-up and the deviation run normally
  for(int g = W + 1; g <= G_alt - 3; g++) {
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }

  // ONE DEVIATING GENERATION, to get a gathering DECLARED for the generation
  //  that matters.  Rank 1 skips and rank 2 arrives twice, so the total is
  //  still N and the generation completes, but the owner sees a pattern that
  //  does not match the plan, flushes, and - with the deviating rank's report
  //  arriving last, so the evidence for THIS generation is partial - declares a
  //  gathering for the next one.  That is what puts the owner in flush mode at
  //  G_alt - 1 and arms 'plan_rebuild_pending', which the drain's gather loop
  //  requires before it will merge anything at all.
  arrive_on(0, at_gen(b, G_alt - 2), 1);
  for(int r = 3; r < N; r++) {
    arrive_on(r, at_gen(b, G_alt - 2), 1);
  }
  arrive_on(2, at_gen(b, G_alt - 2), 2);
  if(!watch(at_gen(b, G_alt - 2), "stepreact", 30)) {
    printf("stepreact: FAIL - stalled at the deviating generation %d\n", G_alt - 2);
    fflush(stdout);
    exit(3);
  }

  // SAMPLED BEFORE THE TRIGGER UNDER STUDY.  A zero reactivation count below
  //  means nothing unless there was a live plan to reactivate and a declared
  //  gathering to produce the evidence.
  const GatherSnap pre = gsnap(b);
  printf("stepreact(v%d): before the trigger under study: plan_live=%d subq=%lld"
         " declared_for=%llu step_retirements=%llu reactivations=%llu backoff=%u\n",
         variant, int(pre.plan_live), pre.subq, pre.declared_for, pre.step_retirements,
         pre.reactivations, pre.backoff);
  fflush(stdout);

  if(variant == 0) {
    // LOOK-AHEAD ARM.  Generation G_alt - 1 completes on the OLD uniform
    //  pattern, so the evidence is complete and reproduces the live plan
    //  exactly, and at that trigger 'alter_steps' still holds the step at
    //  G_alt = watermark + 1.
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, G_alt - 1), 1);
    }
    if(!watch(at_gen(b, G_alt - 1), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled at generation %d\n", G_alt - 1);
      fflush(stdout);
      exit(3);
    }
  } else {
    // COALESCING ARM.  G_alt is filled FIRST and G_alt - 1 LAST, so a single
    //  arrival drains both in one critical section: the loop advances the
    //  watermark past the step, the prune folds the entry out of 'alter_steps',
    //  and the look-ahead test above finds nothing.  The evidence still comes
    //  from G_alt - 1, the generation the owner is flushing.
    //
    //  THE OWNER'S TWO ARRIVALS AT G_alt GO LAST.  They bypass the tree, so they
    //  take that generation over the plan's slack and flush it.  Arriving first,
    //  they made every other rank report WITH a map, the drain had complete
    //  evidence from G_alt itself - from after the step - and nothing was stale.
    //  Arriving last, they find the others' bare counts already in.
    for(int r = 1; r < N; r++) {
      arrive_on(r, at_gen(b, G_alt), 1);
    }
    // ... which means waiting until the owner HAS them, and not for a while
    {
      BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
      long long have = 0;
      for(int i = 0; (i < 10000) && (have < N - 1); i++) {
        usleep(1000);
        AutoLock<> lock(impl->mutex);
        auto it = impl->generations.find(G_alt);
        have = (it != impl->generations.end()) ? (long long)it->second->child_sum : 0;
      }
      if(have < N - 1) {
        printf(
            "stepreact: INCOMPLETE - the owner has %lld of the other ranks' %d arrivals"
            " at generation %d\n",
            have, N - 1, G_alt);
        fflush(stdout);
        exit(7);
      }
    }
    arrive_on(0, at_gen(b, G_alt), 2, /*use_ts=*/1, /*alter=*/0);
    for(int r = 0; r < N; r++) {
      arrive_on(r, at_gen(b, G_alt - 1), 1);
    }
    if(!watch(at_gen(b, G_alt), "stepreact", 60)) {
      printf("stepreact: FAIL - stalled draining generations %d-%d\n", G_alt - 1, G_alt);
      fflush(stdout);
      exit(3);
    }
  }

  const GatherSnap at = gsnap(b);
  printf("stepreact(v%d): AFTER: plan_live=%d subq=%lld expected_at_next=%d"
         " step_retirements=+%llu reactivations=+%llu rebuilds=+%llu"
         " stale_discarded=+%llu backoff=%u slack_valve=+%llu\n",
         variant, int(at.plan_live), at.subq, N + 1,
         at.step_retirements - pre.step_retirements, at.reactivations - pre.reactivations,
         at.rebuilds - pre.rebuilds, at.stale_discarded - pre.stale_discarded, at.backoff,
         at.slack_valve - pre.slack_valve);
  fflush(stdout);

  // FINISH THE BARRIER LEGALLY whichever way the judgement goes, so a failure
  //  is reported rather than turning into a hang in some later generation.
  if(variant == 0) {
    arrive_on(0, at_gen(b, G_alt), 2, /*use_ts=*/1, /*alter=*/0);
    for(int r = 1; r < N; r++) {
      arrive_on(r, at_gen(b, G_alt), 1);
    }
    if(!watch(at_gen(b, G_alt), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled completing the altered generation %d\n", G_alt);
      fflush(stdout);
      exit(3);
    }
  }
  // THE RAISE IS PERSISTENT, so every generation above G_alt expects N + 1 and
  //  the owner keeps making two arrivals.  Getting this wrong is a HANG one
  //  generation past the step rather than a verdict: the first run of this
  //  probe had every rank arrive once here, generation G_alt + 1 was one
  //  arrival short, and the probe reported "stalled after the step" on a build
  //  whose fix had just been shown to work by the numbers printed above it.
  //  The arrivals go on a PLAIN handle - the handle the raise returned belongs
  //  to G_alt, and carrying its timestamp forward would keep the owner out of
  //  the arrival tree for generations that never needed it.
  for(int g = G_alt + 1; g <= G_alt + 8; g++) {
    arrive_on(0, at_gen(b, g), 2);
    for(int r = 1; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "stepreact", 30)) {
      printf("stepreact: FAIL - stalled after the step, at generation %d"
             " (expected=%d)\n",
             g, N + 1);
      fflush(stdout);
      exit(3);
    }
  }

  // ---- the preconditions, each of which makes the verdict meaningless ----
  if(!pre.plan_live) {
    printf("stepreact: INCOMPLETE - there was no live plan going into the"
           " trigger under study, so there was nothing for the retirement to"
           " retire and nothing for a reactivation to reinstate.  A zero says"
           " nothing.  Something in the warm-up or the deviating generation"
           " retired it - check the gathering counters above\n");
    fflush(stdout);
    exit(7);
  }
  if(at.step_retirements == pre.step_retirements) {
    printf("stepreact: INCOMPLETE - the trigger under study did not retire the"
           " plan at the alteration step at all, so it never reached the state"
           " in which a stale rebuild REACTIVATES.  That is the M-30 defect"
           " farfut covers, not this one; fix that first\n");
    fflush(stdout);
    exit(7);
  }

  // ---- the verdict ----
  if(at.reactivations > pre.reactivations) {
    printf("stepreact: FAIL - the trigger that retired the plan at the"
           " alteration step (+%llu) REACTIVATED it in the same critical"
           " section (+%llu) from evidence gathered below the step, leaving a"
           " live plan whose subtree_quota is %lld against an expected count of"
           " %d at the generation it now governs.  The M-30 retirement was"
           " undone one statement after it happened (round 11, G11-01)\n",
           at.step_retirements - pre.step_retirements,
           at.reactivations - pre.reactivations, at.subq, N + 1);
    fflush(stdout);
    exit(5);
  }
  if(at.stale_discarded == pre.stale_discarded) {
    printf("stepreact: INCOMPLETE - no reactivation, but the discard branch"
           " never ran either, so this run did not reach the case under study"
           " and the PASS would be free.  Either the drain gathered nothing"
           " (the gathering was not declared, or the owner was not flushing at"
           " generation %d) or the evidence came from AT OR ABOVE the step, in"
           " which case it is post-step and must NOT be discarded.  The"
           " slack_valve count above decides between them: the raise's own"
           " reserved arrival is bypassed, so at generation %d"
           " 'ts_acc + subtree_quota' can exceed expected() and the valve"
           " flushes THAT generation - which then yields evidence of its own,"
           " above the step, and the drain prefers the highest generation that"
           " yields anything\n",
           G_alt - 1, G_alt);
    fflush(stdout);
    exit(7);
  }
  printf("stepreact: PASS - the trigger retired the plan at the step (+%llu)"
         " and discarded the pre-step evidence (+%llu) instead of rebuilding"
         " from it; no reactivation, and the plan is %s\n",
         at.step_retirements - pre.step_retirements,
         at.stale_discarded - pre.stale_discarded,
         at.plan_live ? "live again from post-step evidence" : "retired");
  fflush(stdout);
}

// arronly (RULINGS.md P5, M-05) - A RANK THAT ONLY ARRIVES MUST GET THE TREE
// BACK TOO.
//
// This is 'allalter' with the workaround removed, and the workaround is
// documented in allalter itself: "EVERY RANK WAITS AS WELL AS ARRIVES, and
// that is load-bearing rather than incidental ... An earlier version of this
// probe had arrival-only ranks and measured 0 reports, 0 ts and 0
// re-admissions in BOTH arms".  Round 9 pointed out what that note was really
// recording - not an awkward probe, but a DEFECT the probe had been shaped
// around.  The maintainer has since ruled that P5 covers arrival-only and
// departed processes (M-05), so the shape allalter avoids is the one that
// matters.
//
// A rank that only arrives never subscribes, so it is never told a watermark,
// so prune_alter_state_locked never runs for it and its arrival floor never
// expires.  Every later arrival then carries a timestamp and bypasses the
// tree, 'local_total' never grows, and no plan can give it a reachable quota.
// Measured at ~63 generations before the record-count reclaim pull rescued it,
// and FOR EVER on a barrier shorter than RECLAIM_PULL_THRESHOLD.  Producers
// that arrive with a single consumer that waits is an ordinary use of a
// barrier.
//
// THE ORACLE IS BOTH THE RATE AND 'floor_pulls', AND THE COUNTER IS READ ON
// THE ARRIVING RANK, NOT HERE.  Two things had to be got right:
//
//   - The run is shorter than RECLAIM_PULL_THRESHOLD on purpose.  A rate
//     recovers eventually in a longer run for the WRONG reason - the
//     record-count pull - and a rate measured past that point cannot tell this
//     fix from the threshold.  Below it, the rate is sound and attributable.
//   - 'floor_pulls' is incremented in maybe_reclaim_pull_locked, which returns
//     immediately on the OWNER.  The owner's copy is therefore structurally
//     always zero, and the first version of this probe read it from the driver:
//     it reported floor_pulls=0 in BOTH arms while the rates discriminated
//     perfectly, so the fix worked and the oracle was blind to it.  The counter
//     is now judged by arr_judge, on the rank that owns it.
static void run_arronly(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40; // < RECLAIM_PULL_THRESHOLD (64)
  const int S = (2 * G) / 3;
  require_radix(2, "arronly"); // the oracle below is a report rate
  Barrier b = Barrier::create_barrier(N);

  // generation 1: every rank raises by one and makes its reserved arrival on
  //  the handle the call returned, then its own base arrival.  Identical to
  //  allalter - only the WAITING differs afterwards.
  for(int r = 0; r < N; r++) {
    // BOTH ARRIVALS ON THE RETURNED HANDLE, and that is what makes this legal.
    //  A +1 raise obliges k+1 = 2 arrivals on the handle the raise returned or
    //  one descended from it (RULINGS.md A2/A7).  This used to be two calls -
    //  one on the returned handle and one on a PLAIN handle - which is the
    //  illegal split round 9 flagged as E9-02, and the same shape 'ovdec' and
    //  'relocflush' were retired for.  The arrival COUNT is unchanged at two
    //  per rank; only where they are made changes.
    arrive_on(r, at_gen(b, 1), 2, /*use_ts=*/1, /*alter=*/1);
  }
  if(!watch(at_gen(b, 1), "arronly", 60)) {
    printf("arronly: FAIL - stalled at generation 1\n");
    fflush(stdout);
    exit(3);
  }

  CounterSnap at_s{};
  for(int g = 2; g <= G; g++) {
    // the owner arrives inline and IS the only process that waits; every other
    //  rank arrives twice and never consults the barrier at all.
    at_gen(b, g).arrive(2);
    for(int r = 1; r < N; r++) {
      arrive_on(r, at_gen(b, g), 2);
    }
    if(!watch(at_gen(b, g), "arronly", 60)) {
      printf("arronly: FAIL - stalled at generation %d\n", g);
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
  // NOTE: no floor_pulls here.  It is always zero on the owner - the pull
  //  function returns immediately there - so printing the owner's copy beside
  //  these rates invites exactly the misreading that cost this probe a run.
  //  arr_judge prints the real one, from the rank that makes the pull.
  printf("arronly: N=%d gens=%d reports/gen=%.2f ts/gen=%.2f over gens %d-%d\n", N, G,
         rpg, tpg, S, G);
  fflush(stdout);

  // THE TREE MUST BE BACK.  A collapsed tree does not flood the owner with
  //  reports - every rank bypasses, so 'reports_received' goes to ZERO and the
  //  ts counter carries the traffic instead.  Reports are what a working tree
  //  produces, which is why both numbers are judged; see run_allalter, where
  //  the first draft of that oracle ran the wrong way round.
  const double radix_cap = 3.0; // radix 2 plus slack for a straggling generation
  if((rpg < 1.0) || (rpg > radix_cap) || (tpg > double(N - 2))) {
    printf("arronly: FAIL - %.2f reports/gen and %.2f bypassed arrivals/gen at %d"
           " ranks over %d generations: the tree is collapsed.  An arrival-only"
           " rank is never told a watermark, so its arrival floor never expires"
           " and every arrival bypasses the tree for good - RULINGS.md P5 forbids"
           " an alteration costing a process the fast path permanently, and M-05"
           " names arrival-only processes explicitly\n",
           rpg, tpg, N, G);
    fflush(stdout);
    exit(5);
  }
  // ... AND IT MUST BE BACK FOR THE RIGHT REASON.  Judged on rank 1, which owns
  //  the counter: see arr_judge.  Exits non-zero there on failure.
  RlArgs ja{b, 0, /*red=*/1}; // an arrival-only rank MUST pull
  cpu(1).spawn(ARR_JUDGE, &ja, sizeof(ja)).wait();

  printf("arronly: PASS - %.2f reports/gen, %.2f ts/gen: an arrival-only rank is"
         " back in the tree, and rank 1 pulled the watermark to get there\n",
         rpg, tpg);
  fflush(stdout);
}

// netzero (RULINGS.md P5, round 11 R11-02) - ONE ALTERATION THAT CHANGES
// NOTHING MUST NOT COST THE TREE.
//
// The whole program, done ONCE by one rank and never again:
//
//     Barrier h = b.alter_arrival_count(+1).alter_arrival_count(-1);
//     h.arrive(1);
//
// The count is what it was, every rank's share is what it was, and a raise of
// +1 cancelled by a chained -1 needs k+1-j = 1 arrival on the handle, which is
// the one that rank owed anyway.  P5's first bullet says an alteration in the
// PAST may not cost the fast path: stop altering, let the counts repeat, and
// the tree is owed again.
//
// Round 11 found the owner flushing every generation for the rest of the run
// after exactly this - 9 of 20 runs never settling at 4 ranks.  The cause was
// round 10 clearing the repeat watch on every DECLINING gathering: a return to
// the previous plan needs two gatherings that agree, every deviating
// generation between them declines for partial evidence, so the first
// gathering's memory was erased before the second could run and the
// confirmation became unreachable.
//
// THE ORACLE IS A LATE WINDOW, and a vacuity check on an early one.  A late
// window alone would pass on a build that never deviated at all - so the
// alteration must be SEEN (the flush around it) and then forgotten.
//
// VARIANT 1 REPEATS THE ALTERATION EVERY 20 GENERATIONS, for as long as the
// barrier runs.  The generation it names owes nobody the fast path (M-02), but
// the ones in between are identical and do (P5).  Each alteration used to teach
// the owner a plan without the altering rank, and going back to the real one
// then counted as the return leg of an oscillation: two gatherings, and a
// backoff that doubled every time.  Within a few rounds the owner was flushing
// EVERY generation.  It takes about 0.15 flushes per generation now.
static void run_netzero(void)
{
  const int N = num_ranks();
  const int W = 20;                              // settle a plan first
  const int G = (opt_gens > 0) ? opt_gens : 200; // long enough to be sure
  const int S = W + ((G - W) / 2);               // the late window starts here
  const int every = (variant == 1) ? 20 : 0;     // 0: only once
  require_radix(2, "netzero");
  Barrier b = Barrier::create_barrier(N);
  const int A = N - 1;

  CounterSnap at_alter{};
  CounterSnap at_late{};
  for(int g = 1; g <= G; g++) {
    const bool altered = (g == W) || ((every > 0) && (g > W) && (((g - W) % every) == 0));
    if(g == W) {
      at_alter = snap(b);
    }
    if(altered) {
      // the raise and its chained cancellation, then the ONE arrival the
      //  arithmetic leaves owed, on the handle the chain returned
      arrive_on(A, at_gen(b, g), 1, /*use_ts=*/1, /*alter=*/1, -1, Event::NO_EVENT,
                /*alter2=*/-1);
    }
    for(int r = 0; r < N; r++) {
      if(altered && (r == A)) {
        continue; // already arrived, on the handle
      }
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "netzero", 60)) {
      printf("netzero: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_late = snap(b);
    }
  }
  const CounterSnap end = snap(b);
  const double late = double(end.flush - at_late.flush) / double(G - S);
  const unsigned long long around = at_late.flush - at_alter.flush;
  printf("netzero: N=%d gens=%d altered_at=%d | flush around it=%llu | late window"
         " %d-%d flush/gen=%.3f rebuilds=%llu\n",
         N, G, W, around, S, G, late, end.rebuilds - at_late.rebuilds);
  fflush(stdout);

  if(around == 0) {
    printf("netzero: INCOMPLETE - the alteration produced no flush episode at"
           " all, so the owner never noticed it and a quiet late window says"
           " nothing.  Check that rank %d actually altered\n",
           A);
    fflush(stdout);
    exit(7);
  }
  if((variant == 1) && (late > 0.40)) {
    printf("netzero: FAIL - with one net-zero alteration every %d generations the"
           " owner flushes %.3f times per generation.  The generations in between"
           " are identical, and an alteration in the past may not cost them the"
           " fast path (RULINGS.md P5)\n",
           every, late);
    fflush(stdout);
    exit(5);
  }
  if((variant != 1) && (late > 0.02)) {
    printf("netzero: FAIL - the owner is still flushing %.3f times per generation"
           " %d generations after a single alteration that changed NOTHING - not"
           " the count, not any rank's share.  RULINGS.md P5: an alteration in"
           " the past may not cost the fast path, and this one has been over"
           " since generation %d (R11-02)\n",
           late, G - S, W);
    fflush(stdout);
    exit(5);
  }
  printf("netzero: PASS - %.3f flush/gen in the late window; the tree came back"
         " after a net-zero alteration\n",
         late);
  fflush(stdout);
}

// pwait (RULINGS.md P1/M-32, round 10 PF-6) - A PROCESS THAT CONSULTS ON A
// PERIOD MUST STOP LEAVING AND REJOINING.
//
// The shape: the OWNER supplies every arrival, and the other ranks never
// arrive at all - they only ever WAIT, at one generation in every 'period'.
// Between checkpoints each of them looks idle to the departure hysteresis,
// which is correct, so it asks to leave; at the next checkpoint it consults
// again and comes back.
//
// WHY THE PERIOD IS ABOVE 64.  The backoff that exists to stop that cycle used
// to be armed only when the return landed within 64 generations of the
// departure.  For any period longer than that, the return was judged clean, K
// stayed at its initial value, and the cycle repeated for the life of the
// barrier - N-1 ranks leaving and rejoining together, which is 2(N-1) unicasts
// at the owner per period, for ever.  The window is deleted (M-32): any return
// doubles K, so K passes the period after about four cycles and the ranks stop
// asking.
//
// THE ORACLE IS THE DEPARTURE COUNT ON A CONSULTING RANK, and it is checked
// from both sides: few enough departures to show the backoff outgrew the
// period, and at least one departure AND one backoff to show the cycle was
// reached at all.  Without the second half this probe would pass on an
// implementation that simply never departs, which is a different bug.
// arrdepart (round 11, G11-08 / M-32) - A RANK THAT DEPARTS AND GOES ON
// ARRIVING HAS RETURNED.
//
// M-27 made an arrival evidence of participation, so a rank that arrives every
// generation is never asked to leave.  'Producers that take turns' is the shape
// in between: a rank that arrives in bursts with long quiet gaps between them.
// Each gap is long enough to be judged idle, so it departs; its next arrival
// proves it was still participating, so the departure was premature.
//
// Nothing counted that as a return before this round.  The only thing that did
// was re-entering the notification set, which an arrival-only rank never does -
// so depart_K stayed at its initial 8, the next gap asked to leave after the
// same 8 generations, and the cycle ran for the life of the barrier.  The
// backoff could only grow if the detector fired and the detector could only
// fire if the node came back, which is the circular shape PF-6 found in the
// churn window, one path over.
//
// THE ORACLE IS THE DEPARTURE COUNT AGAINST THE NUMBER OF GAPS.  With the
// backoff charged, K doubles on each return and passes the gap length after a
// handful; without it, the count tracks the number of gaps.  Judged on rank 1,
// which owns the counters.
static void ad_arrive(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  at_gen(a.b, a.gen).arrive(1);
}
static void ad_waitarr(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  at_gen(a.b, a.gen).arrive(1);
  bool p = false;
  at_gen(a.b, a.gen).wait_faultaware(p);
}
static void ad_judge(const void *data, size_t, const void *, size_t, Processor)
{
  const RlArgs &a = *static_cast<const RlArgs *>(data);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  uint64_t departs = 0, backoffs = 0, rejoins = 0;
  unsigned k = 0;
  {
    AutoLock<> lock(impl->mutex);
    departs = impl->counters.departs_sent;
    backoffs = impl->counters.churn_backoffs;
    rejoins = impl->counters.leave_rejoin_cycles;
    k = impl->depart_K;
  }
  const int bursts = (a.red > 0) ? (a.red / ((a.gen > 0) ? a.gen : 1)) : 0;
  printf("arrdepart: rank %d gap=%d gens=%d bursts=%d departs=%llu"
         " churn_backoffs=%llu leave_rejoin=%llu depart_K=%u\n",
         Network::my_node_id, a.gen, a.red, bursts, (unsigned long long)departs,
         (unsigned long long)backoffs, (unsigned long long)rejoins, k);
  fflush(stdout);

  // THE RANK MUST HAVE LEFT AT ALL.  Nothing below means anything otherwise.
  if(departs == 0) {
    printf("arrdepart: INCOMPLETE - rank %d never asked to leave, so there was"
           " no premature departure for an arrival to answer.  Either the gaps"
           " are shorter than the eligibility threshold or something is holding"
           " it in the set; raise the gap\n",
           Network::my_node_id);
    fflush(stdout);
    exit(7);
  }
  // ONE DEPARTURE IS ENOUGH, AND THAT IS WHAT THE RUN PRODUCES.  An earlier
  //  version of this oracle demanded two or more and reported INCOMPLETE on
  //  both arms (measured at gap 64 and 128 over 1,280 and 2,560 generations:
  //  departs = 1 every time).  The reason is structural: a departed rank is no
  //  longer in the notification set, so it is told no watermark, so
  //  consider_departure_locked never runs again for it and it CANNOT depart a
  //  second time - the only ways back in are a wait or a reclaim pull, and an
  //  arrival-only rank with no records does neither.  Asking for a count that
  //  the design forbids is the broken-instrument failure this round had four
  //  of, and both arms agreeing was the tell.
  //
  //  THE CLAIM IS THE CHARGE, NOT THE COUNT.  What the fix does is make the
  //  arrivals after a departure count as a RETURN, so the departure is judged
  //  and the backoff grows - which is what makes the NEXT one, in a longer or
  //  differently shaped run, cost more.  Measured at 8 ranks:
  //    clean          departs=1 leave_rejoin=1 churn_backoffs=1 depart_K=16
  //    noarrivereturn departs=1 leave_rejoin=0 churn_backoffs=0 depart_K=8
  if(rejoins == 0) {
    printf("arrdepart: FAIL - rank %d asked to leave %llu time(s) and then went"
           " on ARRIVING in %d burst(s), which is proof it was still"
           " participating - but no return was counted (leave_rejoin=0).  The"
           " departure was premature and RULINGS.md M-32 charges it: without"
           " that, depart_K stays at %u, the next gap asks to leave after the"
           " same %u generations, and the cycle runs for the life of the"
           " barrier - the backoff can only grow if the detector fires and the"
           " detector can only fire if the node comes back\n",
           Network::my_node_id, (unsigned long long)departs, bursts,
           unsigned(BarrierImpl::DEPART_K_INITIAL),
           unsigned(BarrierImpl::DEPART_K_INITIAL));
    fflush(stdout);
    exit(5);
  }
  // ... AND EVERY RETURN CHARGED EXACTLY ONCE, which is M-32 in both directions
  //  and the same statement 'hysteresis' makes about a consulting rank.
  if(backoffs != rejoins) {
    printf("arrdepart: FAIL - rank %d recorded %llu return(s) and %llu churn"
           " backoff(s).  M-32 charges every return exactly once: fewer means a"
           " return went unjudged, more means one was charged repeatedly and"
           " depart_K ratchets on a rank that is not churning\n",
           Network::my_node_id, (unsigned long long)rejoins,
           (unsigned long long)backoffs);
    fflush(stdout);
    exit(5);
  }
  // ... AND THE DEPARTURES MUST NOT TRACK THE NUMBER OF GAPS.  THIS GUARD CANNOT
  //  FIRE TODAY AND IS NOT PART OF THE CLAIM, which is worth saying out loud
  //  because the text above it cites a ruling about "the cycle running for the
  //  life of the barrier" and THIS RUN CANNOT PRODUCE A SECOND DEPARTURE: a
  //  departed rank is told no watermark, consider_departure_locked never runs
  //  for it again, and an arrival-only rank with no records takes neither way
  //  back in.  So 'departs' is 1, the allowance is 15, and the test below is
  //  dead - it is kept as a guard for a future change that puts such a rank
  //  back in the set, after which the count is what would matter, and the
  //  measured convergence claim would then need a probe that can see it.  What
  //  this probe actually establishes is the two tests above: the return is
  //  counted, and it is charged exactly once (hostile review).
  unsigned doublings = 0;
  for(unsigned t = BarrierImpl::DEPART_K_INITIAL; t < unsigned(a.gen); t *= 2) {
    doublings++;
  }
  const uint64_t allowance = 3 * (doublings + 2);
  if(departs > allowance) {
    printf("arrdepart: FAIL - rank %d asked to leave %llu times over %d"
           " generations in %d burst(s) with a gap of %d.  %llu is of the order"
           " of the number of gaps rather than of log2(gap/%u)=%u, so the"
           " backoff never outgrew the gap and this rank leaves and rejoins for"
           " the life of the barrier\n",
           Network::my_node_id, (unsigned long long)departs, a.red, bursts, a.gen,
           (unsigned long long)departs, unsigned(BarrierImpl::DEPART_K_INITIAL),
           doublings);
    fflush(stdout);
    exit(5);
  }
  if(k <= BarrierImpl::DEPART_K_INITIAL) {
    printf("arrdepart: FAIL - rank %d ended with depart_K=%u, so no return was"
           " ever judged as churn\n",
           Network::my_node_id, k);
    fflush(stdout);
    exit(5);
  }
  printf("arrdepart: PASS - rank %d left %llu time(s) over %d gap(s) and its"
         " later arrivals were counted as %llu return(s), charged %llu backoff(s),"
         " leaving depart_K at %u\n",
         Network::my_node_id, (unsigned long long)departs, bursts,
         (unsigned long long)rejoins, (unsigned long long)backoffs, k);
  fflush(stdout);
}

static void run_arrdepart(void)
{
  const int N = num_ranks();
  const int gap = (variant > 0) ? variant : 64;
  const int G = (opt_gens > 0) ? opt_gens : (gap * 20);
  if(N < 2) {
    printf("arrdepart: SKIP - needs at least 2 ranks\n");
    fflush(stdout);
    exit(77);
  }
  // TWO arrivals per generation.  The owner always makes one; rank 1 makes the
  //  other once per 'gap' generations, and on every other generation the owner
  //  makes it instead.  A barrier's count says how many arrivals, not which
  //  process makes them, so this is a legal program.
  Barrier b = Barrier::create_barrier(2);
  std::vector<Event> pending;

  for(int g = 1; g <= G; g++) {
    const bool burst = ((g % gap) == 0);
    if(g == 1) {
      // ONE WAIT, AT THE START, and it is load-bearing: 'consulted_since_join'
      //  gates the churn judgment, because a rank that has never waited is
      //  leaving a set it joined for bookkeeping alone (R5-08).  Without this
      //  the departures here would never be judged and the probe would measure
      //  that exemption instead of the behaviour under test.
      RlArgs w{b, g, 0};
      pending.push_back(cpu(1).spawn(AD_WAITARR, &w, sizeof(w)));
      usleep(2000);
      at_gen(b, g).arrive(1);
    } else if(burst) {
      RlArgs w{b, g, 0};
      cpu(1).spawn(AD_ARRIVE, &w, sizeof(w)).wait();
      at_gen(b, g).arrive(1);
    } else {
      at_gen(b, g).arrive(2);
    }
    if(!watch(at_gen(b, g), "arrdepart", 60)) {
      printf("arrdepart: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }
  Event::merge_events(pending).wait();

  printf("arrdepart: N=%d gens=%d gap=%d bursts=%d\n", N, G, gap, G / gap);
  fflush(stdout);
  RlArgs ja{b, gap, G};
  cpu(1).spawn(AD_JUDGE, &ja, sizeof(ja)).wait();
}

////////////////////////////////////////////////////////////////////////
// taketurns (round 12, M-27 / M-32) - 'arrdepart' FOR RANKS THAT NEVER WAIT.
//
// Two groups of ranks take turns, 160 generations each, and only ever arrive.
// 'arrdepart' has its rank wait once at the start, because only a rank that had
// waited was judged when it came back - so it cannot see that this shape, the one it
// is named for, was never judged at all.  A rank that has gone quiet pulls a
// watermark for its bookkeeping, joins the set by doing so, leaves it again, and is
// back at the next turn.
//
// THE ORACLE is that the owner stops being asked: depart_K doubles with each return,
// passes the length of a turn after about ten of them, and nobody leaves any more.
//
// VARIANT 1: ONE RANK COMES BACK BY ALTERING.  Every 64 generations it raises the count
// by one and makes both arrivals itself; the owner lowers it again at the next
// generation.  Altering counts as taking part, so it has to count as coming back too:
// the arrival that follows names the same generation and no longer looks new.
static void run_taketurns_alter(void)
{
  const int X = num_ranks() - 1, GAP = 64, ROUNDS = 40;
  Barrier b = Barrier::create_barrier(3);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  unsigned long long first = 0, last = 0, before = 0;
  Barrier h = b;
  bool undo = false;
  for(int g = 1; g <= GAP * ROUNDS; g++) {
    const bool back = ((g % GAP) == 0);
    Barrier mine = undo ? h.alter_arrival_count(-1) : h;
    undo = back;
    if(back) {
      arrive_on(X, h, 2, /*use_ts=*/1, /*alter=*/1);
    }
    mine.arrive(back ? 2 : 3);
    if(!watch(h, "taketurns", 30)) {
      exit(3);
    }
    h = h.advance_barrier();
    if((g % (GAP * ROUNDS / 2)) == 0) {
      AutoLock<> lock(impl->mutex);
      const unsigned long long now = impl->counters.departs_received;
      first = (g == (GAP * ROUNDS / 2)) ? now : first;
      last = now - before;
      before = now;
    }
  }
  printf("taketurns: variant 1, %d rounds of %d generations: %llu departures in the first"
         " half, %llu in the second\n",
         ROUNDS, GAP, first, last);
  if(first == 0) {
    printf("taketurns: INCOMPLETE - rank %d never asked to leave\n", X);
    fflush(stdout);
    exit(7);
  }
  if(last > 1) {
    printf("taketurns: FAIL - a rank that comes back by altering still leaves again and"
           " again (RULINGS.md M-32)\n");
    fflush(stdout);
    exit(5);
  }
  printf("taketurns: PASS - the rank stopped asking to leave\n");
  fflush(stdout);
}

static void run_taketurns(void)
{
  if(variant == 1) {
    run_taketurns_alter();
    return;
  }
  const int N = num_ranks();
  const int H = 160, TURNS = 20;
  const int K = (N - 1) / 2; // ranks 1..K, then K+1..2K
  Barrier b = Barrier::create_barrier(1 + K);
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  unsigned long long early = 0, late = 0, before = 0;
  Barrier h = b;
  for(int g = 1; g <= H * TURNS; g++) {
    const int group = ((g - 1) / H) % 2;
    h.arrive(1);
    for(int r = 1; r <= K; r++) {
      arrive_on(r + (group * K), h, 1);
    }
    if(!watch(h, "taketurns", 30)) {
      exit(3);
    }
    h = h.advance_barrier();
    if((g == (H * TURNS / 4)) || (g == (H * TURNS * 3 / 4)) || (g == (H * TURNS))) {
      AutoLock<> lock(impl->mutex);
      const unsigned long long now = impl->counters.departs_received;
      early = (g == (H * TURNS / 4)) ? now : early;
      late = now - before;
      before = now;
    }
  }
  printf("taketurns: N=%d, %d turns of %d generations: %llu departures in the first"
         " quarter, %llu in the last\n",
         N, TURNS, H, early, late);
  if(early == 0) {
    printf("taketurns: INCOMPLETE - nobody ever asked to leave, so there was nothing"
           " to stop\n");
    fflush(stdout);
    exit(7);
  }
  if(late > 0) {
    printf("taketurns: FAIL - ranks that take turns arriving still leave and rejoin at"
           " every turn (RULINGS.md M-32)\n");
    fflush(stdout);
    exit(5);
  }
  printf("taketurns: PASS - the ranks stopped asking to leave\n");
  fflush(stdout);
}

////////////////////////////////////////////////////////////////////////
// stranded (rounds 11 and 12, R11-11) - RECORDS THAT NOTHING WOULD EVER FREE.
//
// The last rank waits a few times, goes quiet, and asks to leave.  Before the owner has
// answered, it arrives far ahead at 300 generations, and then it is silent for good.  Its
// records can only be freed when it hears that those generations triggered - and it has
// just been taken off the list of ranks that hear.  A new record would make it ask, but
// it makes none.  So the notice that removes it has to make it ask.
struct StrArgs {
  Barrier b;
  int op, first, n;
};
struct StrState {
  int member, asked;
  unsigned long long records;
};
static StrState str_state;

static void str_set(const void *data, size_t, const void *, size_t, Processor)
{
  str_state = *static_cast<const StrState *>(data);
}

static void str_do(const void *data, size_t, const void *, size_t, Processor)
{
  const StrArgs &a = *static_cast<const StrArgs *>(data);
  if(a.op == 1) {
    Barrier h = at_gen(a.b, a.first);
    for(int i = 0; i < a.n; i++) {
      h.arrive(1);
      h = h.advance_barrier();
    }
  } else if(a.op == 2) {
    at_gen(a.b, a.first).arrive(1);
    at_gen(a.b, a.first).wait();
  }
  BarrierImpl *impl = get_runtime()->get_barrier_impl(a.b);
  StrState s;
  {
    AutoLock<> lock(impl->mutex);
    s = StrState{int(impl->member), int(impl->depart_outstanding),
                 impl->generations.size()};
  }
  cpu(0).spawn(STR_SET, &s, sizeof(s)).wait();
}

static void run_stranded(void)
{
  const int N = num_ranks(), Q = N - 1, n = 300;
  Barrier b = Barrier::create_barrier(N);
  auto on_q = [&](int op, int first, int count) {
    StrArgs a{b, op, first, count};
    Event e = cpu(Q).spawn(STR_DO, &a, sizeof(a));
    if(op != 2) {
      e.wait();
    }
    return e;
  };
  int first = 0, last = 0;
  for(int g = 1; (first == 0) || (g <= last + 100); g++) {
    const bool waits = (g <= 5), burst = (first > 0) && (g >= first) && (g <= last);
    Event w = waits ? on_q(2, g, 0) : Event::NO_EVENT;
    for(int r = 0; r < Q; r++) {
      arrive_on(r, at_gen(b, g), ((r == 1) && !waits && !burst) ? 2 : 1);
    }
    if(!watch(at_gen(b, g), "stranded", 30)) {
      exit(3);
    }
    w.wait();
    if((first == 0) && !waits) {
      usleep(1000); // let the notification reach it
      on_q(0, 0, 0);
      if(str_state.asked && (str_state.member == int(BarrierImpl::MEMBER_YES))) {
        first = g + 3;
        last = first + n - 1;
        on_q(1, first, n);
      } else if(g > 300) {
        printf("stranded: INCOMPLETE - rank %d never asked to leave\n", Q);
        fflush(stdout);
        exit(7);
      }
    }
  }
  // its answer may still be on the way
  for(int i = 0; i < 200; i++) {
    on_q(0, 0, 0);
    if(str_state.records < BarrierImpl::RECLAIM_PULL_THRESHOLD) {
      break;
    }
    usleep(10000);
  }
  printf(
      "stranded: rank %d made %d arrivals from generation %d after asking to leave, and"
      " holds %llu records of generations that triggered long ago\n",
      Q, n, first, str_state.records);
  if(str_state.records >= BarrierImpl::RECLAIM_PULL_THRESHOLD) {
    printf("stranded: FAIL - nothing is on its way to free them (R11-11)\n");
    fflush(stdout);
    exit(5);
  }
  printf("stranded: PASS\n");
  fflush(stdout);
}

static void run_pwait(void)
{
  const int N = num_ranks();
  const int period = (variant > 0) ? variant : 80; // > the 64-generation window
  const int G = (opt_gens > 0) ? opt_gens : (period * 15);
  if(N < 2) {
    printf("pwait: SKIP - needs at least 2 ranks\n");
    fflush(stdout);
    exit(77);
  }
  // ONE arrival per generation, and the owner makes it: the other ranks are
  //  pure consumers, which is the case the departure hysteresis is about.
  Barrier b = Barrier::create_barrier(1);
  std::vector<Event> pending;

  for(int g = 1; g <= G; g++) {
    if((g % period) == 0) {
      for(int r = 1; r < N; r++) {
        RlArgs w{b, g, 0};
        pending.push_back(cpu(r).spawn(PW_WAIT, &w, sizeof(w)));
      }
      // let the waits register before the generation triggers, or the rank
      //  consults a generation that has already gone and never subscribes
      usleep(2000);
    }
    at_gen(b, g).arrive(1);
    if(!watch(at_gen(b, g), "pwait", 60)) {
      printf("pwait: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
  }
  Event::merge_events(pending).wait();

  printf("pwait: N=%d gens=%d period=%d checkpoints=%d\n", N, G, period, G / period);
  fflush(stdout);
  // judged on rank 1, which owns those counters - see pw_judge
  RlArgs ja{b, period, G};
  cpu(1).spawn(PW_JUDGE, &ja, sizeof(ja)).wait();
  printf("pwait: PASS - a rank consulting every %d generations stopped asking to"
         " leave\n",
         period);
  fflush(stdout);
}

// overpred (R2-04) - A REBUILD THAT WOULD OVER-PREDICT MUST BE DECLINED, AND
// THE COST OF NOT DECLINING IT IS A HANG.
//
// build_new_plan_locked refuses to install a plan whose predicted total
// exceeds what its FIRST generation will actually wait for.  Round 10 deleted
// that refusal and every test in this file still passed, while a legal
// eight-rank program hung for ever at the generation the alteration named
// (CO-4).  A guard whose removal nothing notices is not a guarded guard, so
// this is that program, in tree.
//
// THE SHAPE, and every number in it matters:
//
//   - The barrier expects N+1, and the extra arrival is rank 1's: ranks 0 and
//     2..6 arrive once each, rank 1 arrives three times, rank 7 never arrives.
//     That is 1 + 3 + 5 + 0 = N+1 at eight ranks.
//   - At generation 15 rank 7 LOWERS generation 21 by one, and from generation
//     21 rank 4 stops arriving.  A lowering is itself an arrival (rule 9), so
//     the count and the arrivals stay in step: expected(21..) = N and the
//     ranks supply exactly N.  Nothing here is oversized and nothing is
//     illegal - a lowering needs no arrival on the returned handle.
//   - At generation 19 ranks 2 and 3 swap one arrival, which keeps the total
//     constant but deviates from the plan.  That is what makes the owner
//     DECLARE A GATHERING for generation 20, and the gathering sees complete
//     evidence summing to N+1 while generation 21 - the first generation the
//     new plan would cover - expects only N.
//
// Without the decline that plan is installed, the relay holding rank 4's old
// quota waits for an arrival that will never be made, and generation 21 never
// triggers.  The probe therefore FAILS BY TIMING OUT, which 'watch' reports -
// and it also checks the counter, because a run that never reached the
// gathering would complete for a reason that says nothing.
static void run_overpred(void)
{
  const int N = num_ranks();
  require_radix(2, "overpred");
  const int alt_g = 15, target_g = 21;
  const int G = (opt_gens > 0) ? opt_gens : 30;
  if((N < 8) || (G < target_g + 5)) {
    printf("overpred: SKIP - needs at least 8 ranks and %d generations\n", target_g + 5);
    fflush(stdout);
    exit(77);
  }
  Barrier b = Barrier::create_barrier(N + 1);

  for(int g = 1; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    if(g == alt_g) {
      // rank 7 lowers generation 21 by one.  Nothing is arrived on the
      //  returned handle: event.h's LOWERING rule says none is owed.
      arrive_on(7, at_gen(b, target_g), 0, 0, /*alter=*/-1);
    }
    bg.arrive(1); // the owner, inline
    for(int r = 1; r < N; r++) {
      int c = 1;
      if(r == 1) {
        c = 3;
      } else if(r == 7) {
        c = 0;
      } else if((r == 4) && (g >= target_g)) {
        c = 0;
      }
      if(g == (target_g - 2)) {
        // the one-generation deviation that makes the owner gather
        if(r == 2) {
          c += 1;
        } else if(r == 3) {
          c -= 1;
        }
      }
      if(c > 0) {
        arrive_on(r, bg, c);
      }
    }
    if(!watch(bg, "overpred", 30)) {
      printf("overpred: FAIL - stalled at generation %d.  A plan gathered at"
             " generation %d predicts the pre-alteration total of %d while"
             " generation %d expects %d; installing it leaves a relay waiting on"
             " a quota no arrival can reach (R2-04)\n",
             g, target_g - 1, N + 1, target_g, N);
      fflush(stdout);
      exit(3);
    }
  }
  const GatherSnap end = gsnap(b);
  printf("overpred: N=%d gens=%d over_predict_declines=%llu"
         " stale_evidence_discarded=%llu declined=%llu rebuilds=%llu\n",
         N, G, end.overpred, end.stale_discarded, end.declined, end.rebuilds);
  fflush(stdout);
  // WHICH GUARD STOPPED IT, AND THE ANSWER CHANGED IN ROUND 11.  This probe
  //  used to require 'over_predict_declines > 0', and on this head it reports
  //  zero: the G11-01 discard now fires FIRST.  The gathering is declared for
  //  generation 20, the lowering's step opens at 21, and at the trigger of 20
  //  retire_at_count_step_locked reports that the count stepped - so the
  //  evidence gathered at 20 is thrown away before build_new_plan_locked ever
  //  computes a plan to decline.  That is strictly cheaper than computing one
  //  and refusing it, and it is the same defect being prevented.
  //
  //  SO THE ORACLE IS 'ONE OF THE TWO FIRED', not a particular one.  Pinning it
  //  to 'over_predict_declines' would now fail on a correct build, which is the
  //  broken-instrument failure this round had four of.  Pinning it to
  //  'stale_evidence_discarded' instead would be the same mistake in the other
  //  direction the next time the order changes.
  //
  //  AND THE OVER-PREDICT DECLINE IS NOW DEFENCE IN DEPTH.  Every way the
  //  gathered evidence can over-predict the generation the plan would govern
  //  requires the count to drop between the gathered generation and that one -
  //  which is a step at 'watermark + 1' or a step absorbed above the gathered
  //  generation in the same drain, and the discard covers both.  No scenario is
  //  known that still reaches the decline, so a mutation arm that removes it
  //  may no longer be caught here; that is recorded rather than papered over.
  if((end.overpred == 0) && (end.stale_discarded == 0)) {
    printf("overpred: INCOMPLETE - the run completed but NEITHER guard fired:"
           " no rebuild was declined for over-predicting and no pre-step"
           " evidence was discarded, so the plan that would over-predict was"
           " never computed at all and this run did not reach the case.  Check"
           " that the gathering was declared for generation %d\n",
           target_g - 1);
    fflush(stdout);
    exit(7);
  }
  printf("overpred: PASS - generation %d triggered; the over-predicting plan was"
         " stopped by %llu over-predict decline(s) and %llu discard(s) of"
         " pre-step evidence\n",
         target_g, end.overpred, end.stale_discarded);
  fflush(stdout);
}

// pullstag (RULINGS.md P1/M-21, M-05) - THE OWNER TAKES NO PERIODIC STORM FROM
// RANKS THAT ONLY ARRIVE.
//
// The pure repeated-arrival pattern, with no alterations anywhere: every rank
// arrives once per generation and only the owner ever waits.  Such a rank
// subscribes to nothing, so nothing frees its generation records
// (publish_watermark_locked needs a notification, and notifications reach only
// subscribers), so every RECLAIM_PULL_THRESHOLD generations it pulls a
// watermark from the owner (B01).  Round 10 measured what happened next: the
// departure hysteresis measures idleness as "how long since the APPLICATION
// asked this barrier anything", which for an arrival-only rank is for ever, so
// it departed in the same critical section as the reply - and then did the
// whole thing again 64 generations later, 60 subscribes and 60 departs over 300
// generations at 16 ranks, with all 15 ranks landing in the same generation.
//
// THE RUN IS DELIBERATELY SEVERAL TIMES THE THRESHOLD.  A run shorter than it
// cannot tell a silent protocol from a storm, because the first pull has not
// happened yet; the oracle is "at most ONE pull and NO departures", which only
// a run long enough for four of them can distinguish.
//
// A STAGGER ALONE WOULD NOT PASS THIS, and that is the point of judging the
// count rather than the spike: spreading the pulls over J generations leaves
// the owner's amortised load at 2(N-1)/64 per generation, which still grows
// with N.  What this probe pins is the structural half - a rank that is still
// arriving keeps its membership, so the pull happens once per barrier and the
// notification it is now entitled to prunes its records every generation.
static void run_pullstag(void)
{
  const int N = num_ranks();
  // > 4x RECLAIM_PULL_THRESHOLD + RECLAIM_STAGGER_J, so a per-threshold pull
  //  would be unmistakable on every rank whatever its stagger offset.
  const int G = (opt_gens > 0) ? opt_gens : 300;
  const int S = (2 * G) / 3;
  require_radix(2, "pullstag"); // the rate check below is radix-sensitive
  Barrier b = Barrier::create_barrier(N);

  CounterSnap at_s{};
  for(int g = 1; g <= G; g++) {
    // the owner arrives inline and is the ONLY process that waits
    at_gen(b, g).arrive(1);
    for(int r = 1; r < N; r++) {
      arrive_on(r, at_gen(b, g), 1);
    }
    if(!watch(at_gen(b, g), "pullstag", 60)) {
      printf("pullstag: FAIL - stalled at generation %d\n", g);
      fflush(stdout);
      exit(3);
    }
    if(g == S) {
      at_s = snap(b);
    }
  }
  const CounterSnap end = snap(b);
  const double rpg = double(end.reports - at_s.reports) / double(G - S);
  printf("pullstag: N=%d gens=%d reports/gen=%.2f over gens %d-%d\n", N, G, rpg, S, G);
  fflush(stdout);
  // The fast path must still BE the fast path: an arrival-only rank that is
  //  now a permanent subscriber must not have stopped using the tree.
  if((rpg < 1.0) || (rpg > 3.0)) {
    printf("pullstag: FAIL - %.2f reports/gen at %d ranks: the tree is not"
           " carrying the arrivals\n",
           rpg, N);
    fflush(stdout);
    exit(5);
  }
  // ... and the owner must have taken no periodic storm.  Judged on rank 1,
  //  which owns those counters: see ps_judge.  Exits non-zero there on failure.
  RlArgs ja{b, G, 0};
  cpu(1).spawn(PS_JUDGE, &ja, sizeof(ja)).wait();

  printf("pullstag: PASS - %.2f reports/gen over %d generations with no periodic"
         " subscribe/depart traffic at the owner\n",
         rpg, G);
  fflush(stdout);
}

static void run_allalter(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 40;
  const int S = (2 * G) / 3;
  require_radix(2, "allalter"); // the oracle below is a report rate
  Barrier b = Barrier::create_barrier(N);

  // generation 1: EVERY rank raises by one and makes its reserved arrival on
  //  the handle the call returned, then its own base arrival.
  for(int r = 0; r < N; r++) {
    // BOTH ARRIVALS ON THE RETURNED HANDLE, and that is what makes this legal.
    //  A +1 raise obliges k+1 = 2 arrivals on the handle the raise returned or
    //  one descended from it (RULINGS.md A2/A7).  This used to be two calls -
    //  one on the returned handle and one on a PLAIN handle - which is the
    //  illegal split round 9 flagged as E9-02, and the same shape 'ovdec' and
    //  'relocflush' were retired for.  The arrival COUNT is unchanged at two
    //  per rank; only where they are made changes.
    arrive_on(r, at_gen(b, 1), 2, /*use_ts=*/1, /*alter=*/1);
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
  const double rpg = double(end.reports - at_s.reports) / double(G - S);
  const double tpg = double(end.ts - at_s.ts) / double(G - S);
  // THE ORACLE RUNS THE OTHER WAY from the first draft of this probe.  A
  //  COLLAPSED tree does not flood the owner with REPORTS - every rank is
  //  bypassing, so it sends a ts arrival instead and 'reports_received' goes
  //  to ZERO.  Reports are what a working tree produces.  The first version
  //  failed a healthy run and passed a collapsed one; both arms read 0.00 and
  //  it took the ts counter beside it to see why.
  printf("allalter: N=%d gens=%d reports/gen=%.2f ts/gen=%.2f over gens %d-%d\n", N, G,
         rpg, tpg, S, G);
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
  //  'reports_received' reads about N-1 and sails past a "too few" test.  A
  //  mutation arm did exactly that - the rate looked healthy at ~7.00 and only
  //  a counter caught it - which is why the cap is here: a healthy tree gives
  //  about the radix.
  const double radix_cap = 3.0; // radix 2 plus slack for a straggling generation
  if((rpg < 1.0) || (rpg > radix_cap) || (tpg > double(N - 2))) {
    printf("allalter: FAIL - %.2f reports/gen and %.2f ts/gen at %d ranks: the tree"
           " collapsed, so an alteration cost every rank the fast path"
           " permanently, which RULINGS.md P5 forbids\n",
           rpg, tpg, N);
    fflush(stdout);
    exit(5);
  }
  // ... and only then the coverage guard, which now asks the right question.
  //  It used to require a non-zero 'bypass_readmissions': a run that never
  //  re-admitted anybody had not exercised P5, whatever the rate said.  Rule
  //  8.1's membership set is gone - its exclusion arm was unreachable and its
  //  stated invariant false - so re-admission is no longer the mechanism.  What
  //  implements P5 now is the ARRIVAL FLOOR EXPIRING, so that is what is
  //  checked, on a rank that altered.  Judged there rather than here: the
  //  floor is that rank's state, and reading the owner's copy is how arronly's
  //  first oracle came to be blind.
  RlArgs ja{b, 0, /*red=*/0}; // every rank waits here, so no pull is required
  cpu(1).spawn(ARR_JUDGE, &ja, sizeof(ja)).wait();

  printf("allalter: PASS - %.2f reports/gen, %.2f ts/gen, and rank 1's arrival"
         " floor expired\n",
         rpg, tpg);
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
// zeroval (RULINGS.md Z1, C1/C2) - A ZERO COUNT DOES NOTHING, WHATEVER ELSE
// THE CALL CARRIES, AND IT DOES IT IN BOTH BINDINGS.
//
// The check that refuses a reduction size with a null value was added this
// round, and the first version of it sat ABOVE arrive()'s zero-count return -
// so arrive(0, ev, nullptr, sizeof v) ABORTED.  Two things make that wrong,
// and this probe pins both:
//
//   - Z1 is unconditional.  A zero count never reads the value, so there is
//     nothing malformed for it to act on, and the shape it aborted is the one
//     Z1 exists to bless: a wrapper that computes a share and calls
//     arrive(n, ev, n ? &v : nullptr, sizeof v) with n == 0.
//   - realm_barrier_arrive returns on count == 0 BEFORE it looks at the
//     pointer, so the same call returned REALM_SUCCESS in C and aborted in
//     C++.  RULINGS.md C1 lets the two bindings differ about how failure is
//     REPORTED and nothing else; C2 says they may not differ about semantics.
//
// A PROBE AND NOT A UNIT TEST, because the thing to demonstrate is that the
// process SURVIVES the call and the barrier still works afterwards, which
// needs a live runtime.  One rank, no traffic - it runs in ctest.
static void run_zeroval(void)
{
  Barrier b = Barrier::create_barrier(1);
  long long v = 7;

  // every zero-count shape Z1 names, none of which may do anything at all
  UserEvent ue = UserEvent::create_user_event();
  at_gen(b, 1).arrive(0, ue, nullptr, sizeof(v)); // a size with no value
  at_gen(b, 1).arrive(0, Event::NO_EVENT, nullptr, sizeof(v));
  at_gen(b, 1).arrive(0, Event::NO_EVENT, &v, sizeof(v)); // a value, discarded
  at_gen(b, 1).arrive(0);
  Barrier::NO_BARRIER.arrive(0, Event::NO_EVENT, nullptr, sizeof(v));
  Barrier::NO_BARRIER.arrive(0);
  ue.trigger(); // the gate on the deferred one: it must gate nothing

  // NOTHING HAPPENED, which is the claim.  The barrier still expects its one
  //  arrival, so it has not triggered; then the real arrival completes it.
  if(at_gen(b, 1).has_triggered()) {
    printf("zeroval: FAIL - generation 1 triggered on zero-count arrivals alone,"
           " so one of them satisfied an arrival.  RULINGS.md Z1: a zero call"
           " does nothing\n");
    fflush(stdout);
    exit(5);
  }
  at_gen(b, 1).arrive(1);
  if(!watch(at_gen(b, 1), "zeroval", 30)) {
    printf("zeroval: FAIL - generation 1 never triggered after its one real"
           " arrival, so a zero-count call consumed state it must not touch\n");
    fflush(stdout);
    exit(3);
  }

  // ... and a zero DELTA likewise, on a live handle and on NO_BARRIER
  Barrier h = at_gen(b, 2).alter_arrival_count(0);
  if(h.id != at_gen(b, 2).id) {
    printf("zeroval: FAIL - a zero delta did not return the handle unchanged\n");
    fflush(stdout);
    exit(5);
  }
  Barrier::NO_BARRIER.alter_arrival_count(0);

  at_gen(b, 2).arrive(1);
  if(!watch(at_gen(b, 2), "zeroval", 30)) {
    printf("zeroval: FAIL - generation 2 never triggered, so the zero delta"
           " changed the count\n");
    fflush(stdout);
    exit(3);
  }
  printf("zeroval: PASS - six zero-count arrivals and two zero deltas, including"
         " a reduction size with a null value, did nothing and cost nothing\n");
  fflush(stdout);
}

// ---------------------------------------------------------------------------
// The four C++-interface misuses of round 11 (G11-07).  Each is a DETECTED
// contract violation, so RULINGS.md M-31 requires a log_barrier.fatal() and an
// abort() in every build - not a bare assert, which compiles out under
// -DNDEBUG and leaves the misuse to corrupt state silently.  Each of these
// four did exactly that before this round.
//
// WHY THEY ARE SEPARATE MODES.  Each has to be the LAST thing its process does,
// because it ends the process; a single mode could only ever test the first of
// them.  Each is registered with expect_fatal.cmake and an EXPECT pin, so the
// test fails if the process dies for any other reason.

// A GENERATION-0 HANDLE IS NOT A PHASE (C3).  On a non-owner this used to
//  become a message naming generation 0, and the OWNER died tens of
//  milliseconds later, in another process, with nothing left to name the call.
//  The check is BEFORE the lookup, so this reproduces on one rank too - which
//  is the point: it fails where the caller is.
static void run_gen0alter(void)
{
  Barrier b = Barrier::create_barrier(num_ranks());
  ID at0(b);
  at0.barrier_generation() = 0;
  Barrier b0 = at0.convert<Barrier>();
  // Z1 FIRST, and it must NOT die: a zero call does nothing on any handle,
  //  including this one, and returns before the rejection below is reached.
  //  Without this the probe could pass against an implementation that rejects
  //  generation 0 too early and breaks the ruling.
  Barrier z = b0.alter_arrival_count(0);
  printf("gen0alter: a zero alteration on a generation-0 handle returned"
         " id=%llx (Z1: it must do nothing, not die)\n",
         (unsigned long long)z.id);
  printf("gen0alter: altering +1 on a handle naming generation 0 - this must"
         " abort HERE, on rank %d\n",
         int(Network::my_node_id));
  fflush(stdout);
  Barrier dead = b0.alter_arrival_count(1);
  printf("gen0alter: FAIL - the call returned (id=%llx) instead of aborting\n",
         (unsigned long long)dead.id);
  fflush(stdout);
  exit(5);
}

static void run_gen0arrive(void)
{
  Barrier b = Barrier::create_barrier(num_ranks());
  ID at0(b);
  at0.barrier_generation() = 0;
  Barrier b0 = at0.convert<Barrier>();
  b0.arrive(0); // Z1 again: must not die
  printf("gen0arrive: arriving on a handle naming generation 0 - this must"
         " abort\n");
  fflush(stdout);
  b0.arrive(1);
  printf("gen0arrive: FAIL - the call returned instead of aborting\n");
  fflush(stdout);
  exit(5);
}

static void run_gen0result(void)
{
  Barrier b = Barrier::create_barrier(num_ranks());
  ID at0(b);
  at0.barrier_generation() = 0;
  Barrier b0 = at0.convert<Barrier>();
  long long v = 0;
  printf("gen0result: get_result on a handle naming generation 0 - this must"
         " abort.  Under -DNDEBUG it used to read out-of-bounds heap memory"
         " and report a triggered result\n");
  fflush(stdout);
  (void)b0.get_result(&v, sizeof(v));
  printf("gen0result: FAIL - the call returned instead of aborting\n");
  fflush(stdout);
  exit(5);
}

// ... and the two C++ calls that never look the barrier up, so nothing refused a
//  generation-0 handle for them: advancing one returned generation 1, and
//  destroying one was accepted.  The C binding refuses both (round 12).
static void run_gen0advance(void)
{
  ID at0(Barrier::create_barrier(num_ranks()));
  at0.barrier_generation() = 0;
  Barrier b0 = at0.convert<Barrier>();
  printf("gen0advance: advancing a handle that names no phase\n");
  fflush(stdout);
  (void)b0.advance_barrier();
  printf("gen0advance: FAIL - the call returned instead of aborting\n");
  fflush(stdout);
  exit(5);
}

static void run_gen0destroy(void)
{
  ID at0(Barrier::create_barrier(num_ranks()));
  at0.barrier_generation() = 0;
  Barrier b0 = at0.convert<Barrier>();
  printf("gen0destroy: destroying on a handle that names no phase\n");
  fflush(stdout);
  (void)b0.destroy_barrier();
  printf("gen0destroy: FAIL - the call returned instead of aborting\n");
  fflush(stdout);
  exit(5);
}

// A USER EVENT IS NOT A BARRIER.  get_previous_phase() used to decrement the
//  'barrier_generation()' BIT FIELD of whatever id it was handed and return the
//  result, so a UserEvent came back as the same event with its low bits changed
//  - a handle the caller then waits on or arrives at.  Returning a corrupted
//  handle silently is the failure M-19 fixed for advance_barrier() on
//  NO_BARRIER, one call over.
static void run_evprev(void)
{
  UserEvent u = UserEvent::create_user_event();
  Barrier fake;
  fake.id = u.id;
  fake.timestamp = 0;
  printf("evprev: user event id=%llx - get_previous_phase on it must abort,"
         " not return a handle with the low bits changed\n",
         (unsigned long long)u.id);
  fflush(stdout);
  Barrier prev = fake.get_previous_phase();
  printf("evprev: FAIL - returned id=%llx (the input was %llx)\n",
         (unsigned long long)prev.id, (unsigned long long)u.id);
  fflush(stdout);
  u.trigger();
  exit(5);
}

// ... and the same handle passed to arrive(), which reaches
//  RuntimeImpl::get_barrier_impl().  That was a bare assert(id.is_barrier()),
//  so under -DNDEBUG the barrier table was indexed with 'barrier_barrier_idx()'
//  bits taken from an event id.
static void run_evarrive(void)
{
  UserEvent u = UserEvent::create_user_event();
  Barrier fake;
  fake.id = u.id;
  fake.timestamp = 0;
  printf("evarrive: user event id=%llx - arriving on it must abort\n",
         (unsigned long long)u.id);
  fflush(stdout);
  fake.arrive(1);
  printf("evarrive: FAIL - the call returned instead of aborting\n");
  fflush(stdout);
  u.trigger();
  exit(5);
}

// a7chain (RULINGS.md A7 / M-36) - PARTIAL AND OVER-CANCELLATION.
//
// A7 says a chained '+k' then '-j' needs max(k+1-j, 0) arrivals on the LAST
// handle in the chain.  Only the full-cancellation case k = j = 1 was exercised
// in tree, by netzero, and the ledger recorded the general arithmetic as a gap.
// This is the general case, in both directions:
//
//   variant 0, UNDER-cancelling: +3 then -1.  Net +2, and 3 arrivals owed on
//      the chain's handle - the one held in reserve plus the three added, less
//      the one withdrawn.  Every generation from here on expects N+2 and the
//      alterer supplies 3 of them.
//   variant 1, OVER-cancelling: +1 then -3.  Net -2, and ZERO arrivals owed:
//      the chain withdraws the alterer's own reserved arrival and one more.
//      M-36 ruled this legal and put the floor at zero - "the invariant we want
//      to maintain is that total expected arrival count never goes negative" -
//      so what bounds it is the COUNT and not the arithmetic.  Every generation
//      from here on expects N-2 and two ranks make no arrival.
//
// THE ORACLE IS THE OWNER'S OWN 'expected' AT EACH STAGE, read under the mutex,
// plus the fact that every generation triggers.  A probe that only checked for
// a hang would pass on an implementation that got the arithmetic wrong in a way
// the drivers happened to compensate for; a probe that only checked 'expected'
// would pass on one that computed it correctly and then hung.
static int64_t owner_expected(Barrier b, int gen)
{
  BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
  AutoLock<> lock(impl->mutex);
  return impl->expected_locked(gen);
}

static void run_a7chain(void)
{
  const int N = num_ranks();
  if(N < 4) {
    printf("a7chain: SKIP - needs at least 4 ranks, have %d\n", N);
    fflush(stdout);
    exit(77);
  }
  const int W = 6; // the generation the chain names
  const int G = (opt_gens > 0) ? opt_gens : 16;
  // THE OWNER IS THE ALTERER, AND THAT IS THE FIX FOR A RACE, not a convenience.
  //  This probe reads the OWNER'S expected() immediately after the alteration
  //  call returns.  A NON-OWNER's alter_arrival_count records a message and
  //  returns once it is emitted; the owner applies it only in
  //  handle_remote_alter, and this file's own note beside the ts-arrival
  //  handler says the transport does not order those sends - so the read could
  //  land before the owner had applied either half of the chain and report
  //  expected(W) == N, failing on a correct build.  A hostile read found that;
  //  the probe is registered in CI, so it would have been a live flake.  The
  //  owner applies its own alteration INLINE, under the same mutex, before the
  //  call returns, which makes the read exact.  Nothing about A7's arithmetic
  //  depends on who alters; 'netzero' covers the remote-alterer path.
  const int A = 0; // the alterer, and the owner
  const int k = (variant == 1) ? 1 : 3;
  const int j = (variant == 1) ? 3 : 1;
  const int owed = ((k + 1 - j) > 0) ? (k + 1 - j) : 0;
  const int net = k - j;
  Barrier b = Barrier::create_barrier(N);

  printf("a7chain: N=%d variant=%d chain=+%d then -%d net=%+d owed_on_handle=%d"
         " (A7: max(k+1-j, 0))\n",
         N, variant, k, j, net, owed);
  fflush(stdout);

  // EXPECTED() IS ONLY EXACT ABOVE THE PRUNED WATERMARK, so the "generations
  //  below the chain are untouched" half of the oracle is sampled WHILE THE
  //  CHAIN IS BEING APPLIED and not at the end of the run.  The first version of
  //  this probe read expected(W - 1) after the run and FAILED on a correct build
  //  in all four configurations: prune_alter_state_locked folds every step at or
  //  below the watermark into 'alter_floor' and erases it, so by then
  //  expected(g) answers base + alter_floor = N + net for every generation below
  //  the pruned watermark.  The function's own declaration says exactly that -
  //  "never query below the generation the prune last absorbed through" - and
  //  the probe violated its precondition.
  int64_t exp_w_before = 0, exp_w_after = 0, exp_below_before = 0;
  for(int g = 1; g <= G; g++) {
    Barrier bg = at_gen(b, g);
    const int64_t exp_before = owner_expected(b, g);
    if(g == W) {
      // sampled with the watermark still at W - 1, so both queries are at or
      //  above 'watermark + 1' and exact
      exp_w_before = owner_expected(b, W);
      exp_below_before = owner_expected(b, W - 1);
      // THE CHAIN, and both alterations go through one call so the second is
      //  made on the handle the first returned (ArrArgs::alter2).  The 'owed'
      //  arrivals are made on that last handle, which is what A7 requires and
      //  what 'use_ts' carries.
      arrive_on(A, bg, owed, /*use_ts=*/1, /*alter=*/k, /*give_to=*/-1, Event::NO_EVENT,
                /*alter2=*/-j);
      exp_w_after = owner_expected(b, W);
    } else if(g > W) {
      // THE RAISE IS PERSISTENT, so the alterer owes 'net' extra arrivals at
      //  every later generation - and they go on a PLAIN handle, because the
      //  chain's handle belongs to generation W (advancing clears the
      //  timestamp, and carrying it forward would gate arrivals that never
      //  needed gating).
      if((1 + net) > 0) {
        arrive_on(A, bg, 1 + net, 0);
      }
    } else {
      arrive_on(A, bg, 1);
    }
    // the other ranks.  Under over-cancellation the count drops by 2 from W on,
    //  and the alterer's own share is already gone with its reserved arrival -
    //  so ONE more rank abstains from W on.  Nothing here is an alteration: a
    //  barrier's count says how many arrivals, not which process makes them.
    for(int r = 1; r < N; r++) {
      const bool abstain = (variant == 1) && (g >= W) && (r == 1);
      if(!abstain) {
        arrive_on(r, bg, 1);
      }
    }
    if(!watch(bg, "a7chain", 30)) {
      printf("a7chain: FAIL - stalled at generation %d.  The owner expected %lld"
             " there; the drivers supplied the arrivals A7's arithmetic says are"
             " owed, so either the arithmetic or the application of the chain is"
             " wrong\n",
             g, (long long)exp_before);
      fflush(stdout);
      exit(3);
    }
  }

  // ---- the arithmetic, read from the owner ----
  const int64_t want_after = int64_t(N) + net;
  printf("a7chain: expected(%d) was %lld before the chain and %lld after"
         " (want %d then N%+d = %lld); expected(%d), below it, was %lld\n",
         W, (long long)exp_w_before, (long long)exp_w_after, N, net,
         (long long)want_after, W - 1, (long long)exp_below_before);
  fflush(stdout);
  if(exp_w_before != int64_t(N)) {
    printf("a7chain: INCOMPLETE - generation %d already expected %lld rather than"
           " %d before the chain was applied, so something else had altered this"
           " barrier and the comparison below says nothing\n",
           W, (long long)exp_w_before, N);
    fflush(stdout);
    exit(7);
  }
  if(exp_w_after != want_after) {
    printf("a7chain: FAIL - a chained +%d then -%d must leave generation %d"
           " expecting N%+d = %lld, and the owner has %lld.  The two alterations"
           " are applied in chain order and both are persistent, so the net is"
           " the sum\n",
           k, j, W, net, (long long)want_after, (long long)exp_w_after);
    fflush(stdout);
    exit(5);
  }
  // ... AND THE GENERATION BELOW THE CHAIN MUST BE UNTOUCHED, measured at the
  //  same moment: both alterations name W, so expected(W-1) is still N.  A
  //  chain that applied at the wrong generation shows here, and after that the
  //  only other evidence is that generations 1..W-1 each completed on exactly N
  //  arrivals - which they did, or the run would have hung or over-arrived.
  if(exp_below_before != int64_t(N)) {
    printf("a7chain: FAIL - generation %d is below the one the chain names and"
           " must still expect %d, not %lld\n",
           W - 1, N, (long long)exp_below_before);
    fflush(stdout);
    exit(5);
  }
  printf("a7chain: PASS - +%d then -%d owed %d arrival(s) on the chain's handle,"
         " moved generation %d from %d to %lld, did not touch generation %d, and"
         " every one of %d generations triggered\n",
         k, j, owed, W, N, (long long)exp_w_after, W - 1, G);
  fflush(stdout);
}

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
// VARIANT 1 (RULINGS.md P5, round 10 R10-04) - A RETURN MUST NOT COST MORE
// THAN A MOVE SOMEWHERE NEW.
//
// Variant 0 asks whether the tree reconverges at all.  This asks P5's
// question - "the history is not allowed to make N larger" - about the one
// piece of history the owner deliberately keeps: 'prev_plan_hash', the second
// hash slot that makes an alternation recognisable.
//
// The run is A, then a QUIET RUN on B long enough that the owner forgets its
// gathering backoff, and then either a RETURN to A or a move to a brand-new
// pattern C.  Both are the same kind of event for the application - one
// permanent change after a settled run - so P5 owes them the same N.  Before
// the fix the return paid more, because the second slot still described an
// oscillation that had not happened for a hundred generations and the return
// had to be confirmed by a second gathering: measured at 5 generations against
// 3 for the move to C (round 10, PF-8).
//
// Both runs are in one process, exactly as 'hist' does it, so they see the
// same scheduling, and the oracle is the comparison rather than a constant.
struct RetResult {
  int n;                     // generations from the change until it settles
  unsigned long long across; // flush episodes anywhere across the change
};

static RetResult ret_run(int N, bool back_to_a, const char *tag)
{
  const int warm = 20;             // settle on A
  const int quiet = 45;            // > GATHER_BACKOFF_FORGET (32), on B
  const int change = warm + quiet; // the one permanent change
  const int G = change + 40;       // room to settle and stay settled
  Barrier b = Barrier::create_barrier(N);
  std::vector<unsigned long long> flush_at(G + 1, 0);

  for(int g = 1; g <= G; g++) {
    for(int r = 0; r < N; r++) {
      int c = 1;
      if((g >= warm) && (g < change)) {
        // pattern B: rank 1's arrival moves to rank 2
        if(r == 1) {
          c = 0;
        } else if(r == 2) {
          c = 2;
        }
      } else if(g >= change) {
        if(back_to_a) {
          c = 1; // pattern A again
        } else if(r == 3) {
          c = 0; // pattern C: a DIFFERENT pair, so no slot can match
        } else if(r == 5) {
          c = 2;
        }
      }
      if(c <= 0) {
        continue;
      }
      if(r == 0) {
        at_gen(b, g).arrive(c);
      } else {
        arrive_on(r, at_gen(b, g), c);
      }
    }
    if(!watch(at_gen(b, g), tag, 60)) {
      printf("planreturn: FAIL - %s stalled at generation %d\n", tag, g);
      fflush(stdout);
      exit(3);
    }
    // sampled one generation late, for the reason run_recovery gives
    if(g >= 2) {
      flush_at[g - 1] = snap(b).flush;
    }
  }
  flush_at[G] = snap(b).flush;

  // THE DETECTOR IS TWO GENERATIONS WIDE, AND IT HAS TO BE.  'flush_at[k]' is
  //  sampled once generation k+1 has triggered, so it CERTAINLY includes every
  //  flush for generations at or below k and MAY already include generation
  //  k+1's.  The one-generation test 'flush_at[k] > flush_at[k-1]' therefore
  //  misses a flush whenever the earlier sample ran ahead and swallowed it -
  //  and that is not a corner case: a change that costs exactly ONE flush, at
  //  the change generation itself, reported N = 0 every time.  Measured, after
  //  'hist' had already been repaired once for a different reason and STILL
  //  compared two zeroes (round 10).
  //
  //  'flush_at[k] > flush_at[k-2]' is sound in the direction that matters:
  //  flush_at[k] is at least the flushes up to k and flush_at[k-2] is at most
  //  the flushes up to k-1, so a flush at generation k always shows.  It can
  //  also fire for a flush at k-1, which makes N an OVER-estimate by at most
  //  one - the safe direction for an oracle whose job is to notice a
  //  regression, and the reason every comparison below carries one generation
  //  of slack.
  int last_flush = 0;
  for(int g = change; g <= G; g++) {
    if(flush_at[g] > flush_at[g - 2]) {
      last_flush = g;
    }
  }
  RetResult r;
  r.n = (last_flush == 0) ? 0 : (last_flush - change + 1);
  r.across = flush_at[G] - flush_at[change - 2];
  printf("planreturn: %s change_at=%d last_flush_at=%d N=%d flush_across=%llu\n", tag,
         change, last_flush, r.n, r.across);
  fflush(stdout);
  return r;
}

static void run_planreturn_compare(void)
{
  const int N = num_ranks();
  require_radix(2, "planreturn");
  if(N < 8) {
    printf("planreturn: SKIP - variant 1 needs at least 8 ranks (pattern C uses"
           " ranks 3 and 5)\n");
    fflush(stdout);
    exit(77);
  }
  // the NEW pattern first, so the return's number is compared against one
  //  measured on a barrier with no more history than it has
  const RetResult fresh = ret_run(N, /*back_to_a=*/false, "to-new");
  const RetResult back = ret_run(N, /*back_to_a=*/true, "returning");

  if((fresh.across == 0) || (back.across == 0)) {
    printf("planreturn: INCOMPLETE - a permanent pattern change produced no flush"
           " episode at all (to-new=%llu returning=%llu), so the owner never saw"
           " it and neither N means anything\n",
           fresh.across, back.across);
    fflush(stdout);
    exit(7);
  }
  // THE ORACLE IS THE EPISODE COUNT, NOT N, and that is a correction.  N is a
  //  generation INDEX measured with a one-generation-wide uncertainty (see the
  //  note in ret_run), so it needs a generation of slack - and the difference
  //  this probe is about is exactly one gathering, which that slack then
  //  swallows.  Measured on this branch: with the fix the return and the move
  //  to a new pattern both settle at N = 1, and WITHOUT it the return is N = 2
  //  against 1 - a real difference the comparison called acceptable.
  //
  //  'across' counts flush EPISODES over the whole window either side of the
  //  change, so the sampling lag does not enter it: an extra confirming
  //  gathering is an extra episode wherever it is attributed.  Both runs are
  //  in one process and the change is deterministic, so the comparison is
  //  strict - a return that costs MORE episodes than a move to a brand-new
  //  pattern is the history making N larger, which is what P5 forbids.
  if(back.across > fresh.across) {
    printf("planreturn: FAIL - returning to an earlier pattern cost %llu flush"
           " episode(s) against %llu for a move to a brand-new one (N = %d"
           " against %d).  RULINGS.md P5: the history is not allowed to make N"
           " larger for it, and the only history that differs between these two"
           " runs is the owner's second plan-hash slot\n",
           back.across, fresh.across, back.n, fresh.n);
    fflush(stdout);
    exit(5);
  }
  // ... and N is still checked, with its slack, because a return that settles
  //  in the same number of episodes but many more generations is also a
  //  regression and the episode count alone would miss it.
  if(back.n > (fresh.n + 1)) {
    printf("planreturn: FAIL - returning took %d generations to settle against %d"
           " for a move to a brand-new one, on equal flush episodes\n",
           back.n, fresh.n);
    fflush(stdout);
    exit(5);
  }
  printf("planreturn: PASS - returning cost %llu flush episode(s) and settled in"
         " %d generation(s), against %llu and %d for a move to a new pattern\n",
         back.across, back.n, fresh.across, fresh.n);
  fflush(stdout);
}

// VARIANT 2 - A SHORT EXCURSION, WITH THE RANKS IN PARALLEL.
//
// The other two stay on B for longer than GATHER_BACKOFF_FORGET, so the owner has
// forgotten the older plan when the pattern returns and the two-gathering
// confirmation of R6-01 never runs.  And their driver arrives rank by rank, so the
// owner learns of the deviation before anybody else reports and even a generation
// nobody declared yields complete evidence.  Here every rank arrives by itself, the
// two ranks whose counts change arrive last, and B lasts ten generations: the
// evidence between two gatherings is partial, as it is in a real program, and the
// confirmation has to survive that.
//
// FIVE EXCURSIONS, because losing the confirmation is a race: with R11-02 put back, one
// excursion fails to settle only about half the time at 4 ranks.
struct PrArgs {
  Barrier b;
  int from, to, first, len, period, count, late;
};

static void pr_loop(const void *data, size_t, const void *, size_t, Processor)
{
  const PrArgs &a = *static_cast<const PrArgs *>(data);
  const int me = Network::my_node_id;
  Barrier h = a.b;
  int worst = 0;
  unsigned long long seen = 0;
  const unsigned long long before = (me == 0) ? snap(a.b).rebuilds : 0;
  for(int g = 1; g <= a.first + (a.count * a.period); g++) {
    const int k = (g > a.first) ? ((g - a.first - 1) % a.period) : a.period;
    const bool away = (k < a.len);
    if((me == a.from) || (me == a.to)) {
      usleep(a.late);
    }
    const int c = !away ? 1 : ((me == a.from) ? 0 : ((me == a.to) ? 2 : 1));
    if(c > 0) {
      h.arrive(c);
    }
    h.wait();
    if(me == 0) {
      const unsigned long long f = snap(a.b).flush;
      // not the last one before the next excursion: a rank that has already moved on
      //  to it may have made the owner flush that generation by now
      if((g > a.first) && !away && (k < (a.period - 1)) && (f > seen)) {
        worst = std::max(worst, k - a.len + 1); // generations since the return
      }
      seen = f;
    }
    h = h.advance_barrier();
  }
  if(me != 0) {
    return;
  }
  // ... AND THE PLAN INSTALLS, which is a DIFFERENT observable from the one
  //  above and the only one that can see the conforming half of R11-02.
  //  Removing the conforming clear lets a watch armed for plan A survive the
  //  conforming generations of plan B, so a later single gathering of A
  //  installs it ON SIGHT - which makes settling FASTER, not slower, and is
  //  therefore invisible to 'worst'.  What it costs is CHURN: an install is an
  //  invalidate-and-reinstall broadcast.  Measured here and asserted below;
  //  the threshold comes from the measurement, not from a guess.
  const unsigned long long installs = snap(a.b).rebuilds - before;
  const int gens = a.first + (a.count * a.period);
  printf("planreturn: %d excursions of %d generations: the slowest return settled after"
         " %d of %d generations; %llu plan install(s) over %d generations (%.3f/gen)\n",
         a.count, a.len, worst, a.period - a.len, installs, gens,
         double(installs) / double(gens));
  if(worst > 16) {
    printf("planreturn: FAIL - the owner was still flushing %d generations after the"
           " pattern returned.  The confirmation a return needs was lost between two"
           " gatherings (R6-01, R11-02)\n",
           worst);
    fflush(stdout);
    exit(5);
  }
  printf("planreturn: PASS - a short excursion does not cost the tree\n");
  fflush(stdout);
}

static void run_planreturn_short(void)
{
  const int N = num_ranks();
  // 60 generations between excursions: long enough to forget the backoff
  PrArgs a{Barrier::create_barrier(N), 2, 1, 60, 10, 70, 5, 500};
  std::vector<Event> done;
  for(int r = 0; r < N; r++) {
    done.push_back(cpu(r).spawn(PR_LOOP, &a, sizeof(a)));
  }
  Event::merge_events(done).wait();
}

static void run_planreturn(void)
{
  if(variant == 1) {
    run_planreturn_compare();
    return;
  }
  if(variant == 2) {
    run_planreturn_short();
    return;
  }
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

// nullval - A REDUCTION SIZE WITH NO VALUE IS REFUSED, not a crash.
//
// Round 10 found that 'b.arrive(1, untriggered_event, nullptr, 8)' SIGSEGVs in
// EVERY build, Debug and Release.  'bytedup' guards a zero length and then
// memcpy's, so a non-zero size with a null pointer copied from null - and the
// deferred path is where it lands, because that is what makes a copy.
//
// THE PRECONDITION MUST BE UNTRIGGERED.  With an already-triggered precondition
// the arrival is applied inline and the value is consumed without being
// duplicated, so the bug does not reproduce.  It needs the arrival to be parked
// on a waiter, which is what forces the copy.  A probe that passed a ready
// event would have reported this fixed while it was still live.
//
// The C binding has always rejected this combination; only C++ let it through.
// It is a caller error either way, so it aborts with a named message rather
// than returning: the arrival path has no status to return.
static void run_nullval(void)
{
  Barrier b = Barrier::create_barrier(2);
  UserEvent u = UserEvent::create_user_event();

  // THE MARKER GOES FIRST, as in run_zerohang: the abort happens inside the
  //  arrive() call below, so anything printed after it never runs.
  printf("nullval: arriving with a reduction size of 8 and a null value, deferred"
         " on an untriggered event - this must abort\n");
  fflush(stdout);

  b.arrive(1, u, nullptr, 8);

  // Reaching here means it was accepted.  Trigger the precondition so a run
  //  that somehow survived does not hang the harness, then say so plainly.
  u.trigger();
  usleep(200000);
  printf("nullval: FAIL - a reduction size of 8 with a null value was accepted."
         " bytedup() copies from that pointer, so this is the SIGSEGV round 10"
         " reported, not a contract question\n");
  fflush(stdout);
  exit(5);
}

// overmax (RULINGS.md N2) - RAISING THE EXPECTED COUNT PAST UINT32_MAX IS
// REFUSED.
//
// This replaces 'oversized', which did the same raise and expected the barrier
// to keep WORKING with the raising node left out of the plan.  That mechanism
// is gone: a node whose share exceeded a u32 quota used to be excluded and
// left reporting directly, with its amount recorded so the reports read as the
// repeated pattern, and that machinery produced R7-01, R8-01 and R9-01 - each
// one a further test that had not been told about the excluded share.  The
// maintainer's ruling (M-04) makes the case illegal rather than slow, so the
// contract is now enforced by REFUSING the program.
//
// The raise is CHAINED, which is what made the old probe a legal program under
// A2: h3 descends from all three alterations, so arrivals on h3 discharge the
// whole raise exactly, where three siblings would have over-arrived by two.
// That shape is kept so the refusal is clearly about the SIZE and not about an
// over-arrival - this program violates N2 and nothing else.
static void run_overmax(void)
{
  const int N = num_ranks();
  Barrier b = Barrier::create_barrier((unsigned)N);

  // THE MARKER GOES FIRST, for the reason spelled out in run_zerohang: the
  //  owner applies its own alteration inside the call, so the abort is reached
  //  before any later printf runs, and the harness would then fail on a
  //  missing REACHED marker rather than on the behaviour.
  printf("overmax: raising the expected count to %llu, past UINT32_MAX (%llu)"
         " - the abort must come from the alteration path\n",
         (unsigned long long)N + 2ULL * (unsigned long long)INT_MAX + 4ULL,
         (unsigned long long)UINT32_MAX);
  fflush(stdout);

  Barrier h1 = b.alter_arrival_count(INT_MAX);
  Barrier h2 = h1.alter_arrival_count(INT_MAX);
  Barrier h3 = h2.alter_arrival_count(4);
  (void)h3;

  // Reaching here means the raise was accepted.  Arrive once so a barrier that
  //  somehow survived still makes progress rather than hanging the harness on
  //  a timeout, then say plainly that the rule was not enforced.
  arrive_on(0, at_gen(b, 1), 1);
  usleep(200000);
  printf("overmax: FAIL - an expected count of %llu was accepted; RULINGS.md N2"
         " makes a count above UINT32_MAX illegal under any ordering, and the"
         " check in the alteration path did not fire\n",
         (unsigned long long)N + 2ULL * (unsigned long long)INT_MAX + 4ULL);
  fflush(stdout);
  exit(5);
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
  // THE RANK MUST ACTUALLY HAVE DEPARTED, and checking depart_K alone does not
  //  say so.  This probe was written for R6-03, where a rank that waited, went
  //  quiet and waited again had its depart_K ratcheted as if it were churning.
  //  But 'depart_K' only moves when a departure is JUDGED, so a build where no
  //  rank ever departs leaves it at its initial value and sails past a cap
  //  test - the probe reports PASS exactly when the machinery it exists for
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
  if(c.leave_rejoin_cycles == 0) {
    printf("hysteresis: FAIL - this rank departed (%llu) but never came back"
           " (leave_rejoin=0), so the RETURN - the half R6-03 and M-32 are"
           " both about - was not exercised\n",
           (unsigned long long)c.departs_sent);
    fflush(stdout);
    exit(5);
  }
  // M-32: EVERY RETURN IS CHARGED, AND CHARGED ONCE.  This replaces the old
  //  'depart_K <= DEPART_K_INITIAL' assertion, which asserted the OPPOSITE of
  //  the ruling that has since been given: R6-03 was read as "a returning rank
  //  is not judged as churn" and the probe demanded that one return leave
  //  depart_K at 8, while M-32 says any return counts as churn and the churn
  //  window that used to exempt a distant return has been deleted (round 10,
  //  PF-6).  The surviving content of R6-03 is the RATCHET: one return must
  //  cost one doubling and not a run of them, which is what the equality below
  //  says and what a cap on its own could not.
  if(c.churn_backoffs != c.leave_rejoin_cycles) {
    printf("hysteresis: FAIL - %llu leave/rejoin cycle(s) but %llu churn"
           " backoff(s).  RULINGS.md M-32 charges every return exactly once:"
           " fewer means a return went unjudged and the backoff can never grow"
           " past the period, more means one return was charged repeatedly and"
           " depart_K ratchets on a rank that is not churning (R6-03)\n",
           (unsigned long long)c.leave_rejoin_cycles,
           (unsigned long long)c.churn_backoffs);
    fflush(stdout);
    exit(5);
  }
  // ... and depart_K is exactly that many doublings from DEPART_K_INITIAL,
  //  saturating at DEPART_K_MAX.  Derived from the counter rather than fixed,
  //  so the test still means something if the run produces a second cycle.
  //  DERIVED FROM THE CONSTANT, not from a literal.  This used to saturate at a
  //  hardcoded 1024; RULINGS.md M-32 says DEPART_K_MAX "may be tuned later", and
  //  tuning it would have turned this into a false FAIL (hostile review).
  unsigned expect_k = a.k_cap;
  for(unsigned long long i = 0; i < c.leave_rejoin_cycles; i++) {
    if((expect_k * 2) <= BarrierImpl::DEPART_K_MAX) {
      expect_k *= 2;
    } else {
      expect_k = BarrierImpl::DEPART_K_MAX;
    }
  }
  if(impl->depart_K != expect_k) {
    printf("hysteresis: FAIL - depart_K is %u, not the %u that %llu doubling(s)"
           " from %u reach\n",
           impl->depart_K, expect_k, (unsigned long long)c.leave_rejoin_cycles, a.k_cap);
    fflush(stdout);
    exit(5);
  }
  // THE RATCHET ITSELF.  One quiet stretch is one return; a rank that keeps
  //  leaving and rejoining across a run in which it was quiet exactly once is
  //  the R6-03 symptom, whatever depart_K happens to read.
  if(c.leave_rejoin_cycles > 2) {
    printf("hysteresis: FAIL - %llu leave/rejoin cycles in a run with ONE quiet"
           " stretch: this rank is being judged as churning when it is not"
           " (R6-03)\n",
           (unsigned long long)c.leave_rejoin_cycles);
    fflush(stdout);
    exit(5);
  }
  printf("hysteresis: PASS - one quiet stretch cost %llu departure(s), %llu"
         " return(s), %llu backoff(s) and left depart_K at %u\n",
         (unsigned long long)c.departs_sent, (unsigned long long)c.leave_rejoin_cycles,
         (unsigned long long)c.churn_backoffs, impl->depart_K);
}

static void run_hysteresis(void)
{
  const int N = num_ranks();
  const int G = (opt_gens > 0) ? opt_gens : 320;
  const int quiet_from = 3;
  const int back_at = G - 10;
  Barrier b = Barrier::create_barrier((unsigned)N);
  printf("hysteresis: N=%d gens=%d - rank 1 waits on 1..%d, does NOTHING to"
         " %d, then waits again\n",
         N, G, quiet_from - 1, back_at - 1);
  fflush(stdout);
  for(int g = 1; g <= G; g++) {
    // every rank but 0 and 1 just arrives
    for(int r = 2; r < N; r++) {
      HyArgs x{b, g, 0};
      cpu(r).spawn(HY_ARRIVE, &x, sizeof(x)).wait();
    }
    // rank 1: waits at the start and at the end, and in between does NEITHER.
    //
    // IT USED TO GO ON ARRIVING, and that is what broke this probe (round 11,
    //  R11-05).  M-27 made an ARRIVAL evidence of participation - a rank that
    //  is still arriving every generation is not idle and must not be asked to
    //  leave - so the quiet stretch stopped being quiet, rank 1 never
    //  departed, and the probe failed its own departs_sent assertion on 12 runs
    //  out of 12 at both 2 and 8 ranks.  The code was right and the instrument
    //  was wrong: a rank that is arrival-only is participating, and the shape
    //  this probe needs is a rank that does nothing at all.
    //
    //  THE DRIVER COVERS THE MISSING ARRIVAL.  With rank 1 silent the
    //  generation is one arrival short, so the owner supplies two.  That is a
    //  legal program - a barrier's count says how many arrivals, not which
    //  process makes them.
    //
    // DO NOT JOIN A WAITER BEFORE ARRIVING.  HY_WAIT arrives and then BLOCKS
    //  until the generation triggers, and the trigger needs this rank's
    //  arrival below - joining it first deadlocks the probe, which is what the
    //  first version did (both arms hung, which is the signature of a broken
    //  probe rather than a broken fix).
    const bool waits = (g < quiet_from) || (g >= back_at);
    Event w = Event::NO_EVENT;
    if(waits) {
      HyArgs x{b, g, 0};
      w = cpu(1).spawn(HY_WAIT, &x, sizeof(x));
    }
    at_gen(b, g).arrive(waits ? 1 : 2);
    if(w.exists()) {
      w.wait();
    }
    if(!watch(at_gen(b, g), "hysteresis", 30)) {
      printf("hysteresis: stalled at generation %d\n", g);
      exit(3);
    }
  }
  // 'k_cap' is DEPART_K_INITIAL - the value depart_K starts at - and hy_judge
  //  doubles it once per leave/rejoin cycle the run actually produced.  It used
  //  to be a CAP, asserting that one return left depart_K at 8; see the note in
  //  hy_judge for why that was the opposite of the ruling that has since been
  //  given (M-32).
  HyArgs j{b, 0, 8};
  cpu(1).spawn(HY_JUDGE, &j, sizeof(j)).wait();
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
    {"installslack", 4, false, "R3-07 install-time half of the bypass slack valve"},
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
    {"amsg", 4, false,
     "P1/M-21 messages the OWNER handles per generation, by handler name"},
    {"valveleaf", 8, false,
     "the slack valve is the only guard against a bypassing leaf stranding a"
     " relay ('-variant 1': G11-05, with nothing else covering for it)"},
    {"hist", 8, false, "P4/P5 a barrier's history must not make the next change slower"},
    {"cycleN", 4, false,
     "P4 measures the cycle curve: flush rate vs run length ('-variant R')"},
    {"recovery", 4, false,
     "P4 measures N: how many repetitions until a settled pattern is fast"},
    {"relocall", 4, false,
     "measures what relocation costs when every rank defers on the owner"},
    {"farfut", 4, false,
     "R8-03 a far-future raise must not flush every generation until it lands"
     " ('-variant 1': M-30, the retirement survives a coalescing drain;"
     " '-variant 2': R11-05, nor may the ARRIVAL the raise obliges)"},
    {"allalter", 4, false,
     "P5 an alteration must not cost a rank the fast path for ever"},
    {"arronly", 4, false, "P5/M-05 an ARRIVAL-ONLY rank must get the tree back too"},
    {"pullstag", 4, false,
     "P1/M-21 arrival-only ranks must not storm the owner every 64 generations"},
    {"overpred", 8, false,
     "R2-04 an over-predicting rebuild must be declined, or a legal run hangs"},
    {"netzero", 4, false,
     "P5/R11-02 one alteration that changes nothing must not cost the tree"},
    {"stepreact", 4, false,
     "M-30/G11-01 pre-step evidence must not rebuild the plan for after the step"
     " ('-variant 1': the same thing across a coalescing drain; '-variant 2':"
     " the same thing when a deferred BYPASS retirement is what invalidates it)"},
    {"pwait", 2, false,
     "P1/M-32 a process consulting on a period must stop leaving and rejoining"
     " ('-variant P' sets the period)"},
    {"arrdepart", 2, false,
     "M-32/G11-08 a rank that departs and goes on ARRIVING has returned, and"
     " pays for it ('-variant G' sets the gap between bursts)"},
    {"taketurns", 4, false,
     "M-27/M-32 ranks that take turns arriving, and never wait, stop leaving"
     " ('-variant 1': one that comes back by altering)"},
    {"stranded", 4, false,
     "R11-11 a rank removed while it holds a backlog asks for the watermark"},
    {"relocswitch", 4, false,
     "R7-03b relocation that STARTS mid-run must not strand the mover's parent"},
    // both are pure local contract checks: no traffic, no second rank
    {"a7chain", 4, false,
     "A7/M-36 a chained +k then -j owes max(k+1-j, 0) arrivals"
     " ('-variant 1': the OVER-cancelling case, +1 then -3)"},
    {"advpast", 1, false, "B1 advancing past the last phase returns NO_BARRIER"},
    // G11-07 / M-31: four detected interface misuses, each of which must be a
    //  fatal in EVERY build.  One mode each, because each ends the process.
    {"gen0alter", 1, true, "C3/M-31 altering a handle naming generation 0 aborts"},
    {"gen0arrive", 1, true, "C3/M-31 arriving on a handle naming generation 0 aborts"},
    {"gen0result", 1, true, "C3/M-31 get_result on a generation-0 handle aborts"},
    {"gen0advance", 1, true, "C3 advance_barrier on a generation-0 handle aborts"},
    {"gen0destroy", 1, true, "L1/C3 destroy_barrier on a generation-0 handle aborts"},
    {"evprev", 1, true, "M-31 get_previous_phase on a user event aborts"},
    {"evarrive", 1, true, "M-31 arriving on a user event aborts"},
    {"zeroval", 1, false,
     "Z1 a zero count does nothing, including with a size and a null value"},
    {"redbig", 1, true, "D6 a count above INT_MAX with a reduction value aborts"},
    {"zerocount", 1, true, "rule 9 an alteration may not drive the count to zero"},
    {"zerocreate", 1, true, "create_barrier()'s count must be positive"},
    {"futzero", 1, true, "rule 9 at the TRIGGER: a future generation driven to zero"},
    // the moved arrival needs a neighbour that is not the owner: N >= 4
    {"planreturn", 4, false,
     "R6-01 a pattern returning to an earlier plan reconverges ('-variant 1':"
     " P5, a return must not cost more than a move somewhere new; '-variant 2': after"
     " a short excursion, with the ranks in parallel)"},
    {"crossgen", 1, false,
     "rule 9 a cross-generation decrement may land before its raise"},
    {"nullval", 1, true, "a reduction size with a null value is refused, not a SIGSEGV"},
    {"overmax", 1, true,
     "N2 an expected count above UINT32_MAX is refused, under any ordering"},
    {"hysteresis", 2, false,
     "R6-03/M-32 one return costs one departure backoff, not a ratchet"},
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
  } else if(mode == "amsg") {
    run_amsg();
  } else if(mode == "valveleaf") {
    run_valveleaf();
  } else if(mode == "hist") {
    run_hist();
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
  } else if(mode == "arronly") {
    run_arronly();
  } else if(mode == "pullstag") {
    run_pullstag();
  } else if(mode == "overpred") {
    run_overpred();
  } else if(mode == "pwait") {
    run_pwait();
  } else if(mode == "stranded") {
    run_stranded();
  } else if(mode == "taketurns") {
    run_taketurns();
  } else if(mode == "arrdepart") {
    run_arrdepart();
  } else if(mode == "netzero") {
    run_netzero();
  } else if(mode == "stepreact") {
    run_stepreact();
  } else if(mode == "relocswitch") {
    run_relocswitch();
  } else if(mode == "remoteprecond") {
    run_remoteprecond();
  } else if(mode == "a7chain") {
    run_a7chain();
  } else if(mode == "gen0alter") {
    run_gen0alter();
  } else if(mode == "gen0arrive") {
    run_gen0arrive();
  } else if(mode == "gen0result") {
    run_gen0result();
  } else if(mode == "gen0advance") {
    run_gen0advance();
  } else if(mode == "gen0destroy") {
    run_gen0destroy();
  } else if(mode == "evprev") {
    run_evprev();
  } else if(mode == "evarrive") {
    run_evarrive();
  } else if(mode == "advpast") {
    run_advpast();
  } else if(mode == "zeroval") {
    run_zeroval();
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
  } else if(mode == "nullval") {
    run_nullval();
  } else if(mode == "overmax") {
    run_overmax();
  } else if(mode == "hysteresis") {
    run_hysteresis();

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
  // 'amsg' counts messages by handler, which Realm records only when this is
  //  on.  SET AFTER init, NOT BEFORE: runtime_impl.cc:2014 copies the core
  //  module's config over this global during init, so setting it beforehand was
  //  silently discarded and the counter stayed off.  That is what made round
  //  9's amsg report only two handler names and conclude, wrongly, that barrier
  //  handlers are invisible to the profiler - they are not, and with the flag
  //  actually on the same probe reports BarrierReportMessage.  Both round-10
  //  reviewers found it.
  //
  //  The flag is read per dispatch (activemsg.cc:984), so setting it here
  //  covers every message this probe goes on to measure.  '-ll:amprofile 1' is
  //  the supported route and works too; this keeps the probe self-contained.
  //
  //  Only for that mode: profiling every handler costs time on every message,
  //  and a probe measuring a flush RATE must not pay it.
  if(mode == "amsg") {
    Config::profile_activemsg_handlers = true;
  }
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
               {PR_LOOP, pr_loop},
               {RL_ARR, rl_arr},
               {RL_COUNTERS, rl_counters},
               {ARR_JUDGE, arr_judge},
               {PS_JUDGE, ps_judge},
               {PW_WAIT, pw_wait},
               {PW_JUDGE, pw_judge},
               {AD_ARRIVE, ad_arrive},
               {AD_WAITARR, ad_waitarr},
               {AD_JUDGE, ad_judge},
               {STR_SET, str_set},
               {STR_DO, str_do},
               {AM_LOOP, am_loop},
               {AM_LEAD, am_lead},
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
