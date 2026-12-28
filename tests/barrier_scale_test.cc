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

// The DEVIATION DRIVER for the scalable-barrier protocols
// (tla/SCALE_TEST_PLAN.md).  The existing barrier tests exercise steady state
// only - none of the deviation machinery (ARRIVAL_PROTOCOL rules 2/3/5/8/10)
// ever executes under them, which the counters prove.  Each phase here forces
// one protocol case; the exercise-proof is the counter dump each barrier
// emits when it is destroyed (build with -DREALM_LOG_LEVEL=INFO and run with
// -level barrier=2 to see it) plus the protocol's own info-level logs.
//
// Every rank computes the same seeded schedule, so the expected arrival total
// per generation is known everywhere and conservation is maintained by
// construction: a phase never changes the total (except ALTER, which changes
// it through the API whose persistence it is testing).
//
// The oracle here is local (v1): in-order exactly-once wakes per rank, poison
// observed exactly where scripted, and phase completion (a hang is caught by
// the ctest timeout).  The cross-rank no-early-trigger ledger of
// SCALE_TEST_PLAN.md section 2 is a follow-up.

#include <assert.h>
#include <set>

#include "realm.h"
#include "osdep.h"
#include "realm/cmdline.h"
#include "realm/id.h"
#include "realm/network.h"

#ifdef __linux__
#include <unistd.h>
#endif

using namespace Realm;

Logger log_app("app");

enum
{
  MAIN_TASK = Processor::TASK_ID_FIRST_AVAILABLE + 0,
  WORKER_TASK,
  HANDOFF_TASK,
};

// P_HANDOFF: the causal timestamp of an altered handle, passed to other ranks
//  as an application may pass a Barrier value.  Written once by HANDOFF_TASK
//  and read unsynchronised: a rank that has not seen it keeps arriving
//  untimestamped, a legal interleaving the phase deliberately explores.
static atomic<unsigned long long> handoff_ts(0);

// A HANDLE FOR ONE GENERATION of a barrier.  A causal timestamp belongs to
//  the generation it was created for, so an alteration whose handle is going
//  to be used at generation G has to be made ON generation G.
static Barrier at_gen(Barrier b, int g)
{
  ID id(b);
  id.barrier_generation() = g;
  return id.convert<Barrier>();
}

static void handoff_task(const void *args, size_t arglen, const void *userdata,
                         size_t userlen, Processor p)
{
  assert(arglen == sizeof(unsigned long long));
  handoff_ts.store(*static_cast<const unsigned long long *>(args));
}

enum Phase
{
  P_STEADY = 0, // rule 1: plan learned once, then pure aggregation
  P_OVER,       // rule 2: rotating over-arrival (+1 / -1 elsewhere)
  P_OUTSIDER,   // rule 3: rotating outsider (a rank with 0 gets 1)
  P_RUNAHEAD,   // rule 10.1/10.4: arrivals sprint ahead of waits
  P_CHURN,      // rules 5/10.2/10.3: pattern rotates EVERY generation
  P_ALTER,      // rules 8/9: persistent count change mid-phase
  P_SPLITWAIT,  // notification: waiters disjoint from arrivers + far-future
  P_POISON,     // Q4: poisoned arrival poisons exactly its generation
  P_CHAOS,      // everything above, seeded random
  P_STEP,       // ONE persistent pattern shift at mid-phase: the realistic
                //  Legion case.  Every post-shift generation deviates from the
                //  stale plan the SAME way, so this is the probe for whether
                //  the owner can ever re-learn a plan whose deviation is
                //  discovered mid-generation (the partial-evidence question).
  P_DEPART,     // notification rules 3/6 + the K-doubling adaptation.  The
                //  upper half of the ranks keeps ARRIVING every generation but
                //  stops CONSULTING (waiting) except at widely spaced
                //  checkpoints, so the delivered-generation watermark crosses
                //  the departure threshold MID-WINDOW and they ask to leave
                //  the subscriber set while triggers are still flowing - the
                //  lower half waits every generation, so the owner always has
                //  a next trigger at which to weigh (and grant) the shrink.
                //  This is what the split phase cannot do: there the departs
                //  are products of the FINAL triggers' notification burst, so
                //  they always arrive after the last trigger and die with the
                //  barrier, never weighed.  Needs -gens >= 384 for the full
                //  cycle count; shorter runs exercise a prefix (>= 128 gets
                //  the churn arm), and the default 32 degenerates to steady.
  P_REALTER,    // rule 9 + plan lifecycle: TWO persistent alterations far
                //  enough apart to rebuild between them.  The second rebuild
                //  is IDENTICAL to the plan just retired, and an owner that
                //  skips on the hash alone never reactivates it and stays
                //  eager for life.  P_ALTER cannot reach this.
  P_HANDOFF,    // rule 8.1 + membership: a rank that altered NOTHING arrives
                //  on a GIVEN handle, so it bypasses the tree while the live
                //  plan still counts it, and its parent waits on a quota
                //  nobody will reach.  The bypassed arrival is the owner's
                //  only view, so it is what must retire the plan.  Elsewhere
                //  only ALTERING ranks bypass, and those are rescued by the
                //  retirement their own alteration causes - hence this phase.
                //  A FAILURE HERE IS A HANG, not a wrong answer.
  P_SLACK,      // R3-07 + T-2: the owner's bypass-slack valve, which is the
                //  ONLY thing carrying rule 8.4 since the recipient-side flush
                //  was removed.  A rank alters early, so every arrival it ever
                //  makes bypasses the tree and the rebuilt plan excludes it -
                //  leaving its bypassed count as the plan's slack.  Later an
                //  arrival MOVES from a leaf under a relay onto that rank.  The
                //  tree can no longer reach its predicted total, yet every tree
                //  node sits at or below quota, so nothing flushes and the
                //  relay waits for ever.  Only the owner can see this, by
                //  comparing ts_acc against the slack.
                //  A FAILURE HERE IS A HANG.  Needs >= 11 ranks (see slack_phase).
  P_NUM_PHASES
};

static const char *phase_names[P_NUM_PHASES] = {
    "steady", "over",  "outsider", "runahead", "churn",   "alter",   "split",
    "poison", "chaos", "step",     "depart",   "realter", "handoff", "slack"};

namespace TestConfig {
  int gens = 32;       // generations per phase
  int runahead = 4;    // max generations arrivals may lead waits (P_RUNAHEAD)
  int phase_mask = -1; // bitmask of phases to run, -1 = all
  int seed = 12345;
  // P_HANDOFF: which rank receives the altered branch; -1 picks the highest,
  //  always a leaf.  Tunable because it must be a rank still AGGREGATING -
  //  one already eager-flushing reports regardless of quota, stranding nobody.
  int handoff_to = -1;
  // P_HANDOFF: how MANY ranks receive the altered branch, from the highest
  //  down.  1 is the correctness probe (one stranded leaf); larger values
  //  sweep the cost of an application passing the RETURNED handle around.
  int handoff_n = 1;
}; // namespace TestConfig

struct WorkerArgs {
  Barrier barrier;
  int phase;
  int rank; // this worker's index == address space
  int nranks;
  int gens;
  int seed;
};

// deterministic per-(seed, phase, gen) mix - every rank computes the same value
static uint64_t mix(uint64_t a, uint64_t b, uint64_t c)
{
  uint64_t x = a * 0x9E3779B97F4A7C15ull + b * 0xBF58476D1CE4E5B9ull +
               c * 0x94D049BB133111EBull + 0x2545F4914F6CDD1Dull;
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  return x;
}

// How many arrivals rank r owes for generation g of this phase.  The sum over
// r is ALWAYS nranks (the create-time expected count), except in P_ALTER where
// the alteration adds one from its generation onward - through the API, which
// is the point.
static int arrivals_for(int phase, int seed, int nranks, int gens, int g, int r)
{
  if(nranks == 1) {
    return 1; // every deviation needs a second rank; degenerate to steady
  }
  switch(phase) {
  case P_OVER:
  {
    // odd generations: one rank +1, its neighbour -1
    if(g % 2 == 0)
      return 1;
    int over = (int)(mix(seed, phase, g) % nranks);
    int under = (over + 1) % nranks;
    if(r == over)
      return 2;
    if(r == under)
      return 0;
    return 1;
  }
  case P_OUTSIDER:
  {
    // rank (g%nranks) is silent for a WINDOW of generations, then returns as
    //  an outsider while its neighbour goes quiet - the plan learned during
    //  the window did not predict it
    int quiet = (g / 4) % nranks;    // rotates every 4 generations
    int loud = (quiet + 1) % nranks; // carries the quiet rank's arrival
    if(r == quiet)
      return 0;
    if(r == loud)
      return 2;
    return 1;
  }
  case P_CHURN:
  {
    // a random pair swaps roles EVERY generation: constant plan rebuilds,
    //  which is what makes the park/dead-plan race windows probable
    int a = (int)(mix(seed, phase * 977, g) % nranks);
    int b = (a + 1 + (int)(mix(seed, phase, g * 31) % (nranks - 1))) % nranks;
    if(r == a)
      return 2;
    if(r == b)
      return 0;
    return 1;
  }
  case P_ALTER:
  case P_REALTER:
  case P_HANDOFF:
    return 1; // the altering rank adds its extra arrivals explicitly (below)
  case P_SLACK:
  {
    // Steady one-each until the shift, then one arrival MOVES from the leaf at
    //  N-2 onto the altering rank at N-1.  The total is unchanged, so the only
    //  thing that changes is WHICH side of the tree/bypass split it lands on -
    //  which is exactly the condition the valve exists to catch.  The alterer's
    //  own extra arrival is added below, as in P_ALTER.
    if(nranks < 11)
      return 1;
    const int shift_at = (2 * gens) / 3;
    if(g < shift_at)
      return 1;
    if(r == (nranks - 2))
      return 0;
    if(r == (nranks - 1))
      return 2;
    return 1;
  }
  case P_SPLITWAIT:
  {
    // first half of the ranks carry all arrivals; second half only waits
    int arrivers = (nranks + 1) / 2;
    if(r >= arrivers)
      return 0;
    // distribute nranks arrivals over 'arrivers' ranks
    int base = nranks / arrivers;
    int extra = nranks % arrivers;
    return base + ((r < extra) ? 1 : 0);
  }
  case P_STEP:
  {
    // pattern A (everyone 1) for the first half; pattern B (rank 0 silent,
    //  rank 1 doubled) for the second - constant within each half, total
    //  conserved.  A healthy plan lifecycle re-learns ONCE at the shift and
    //  aggregates thereafter; a broken one declines and stays eager forever.
    if(g < gens / 2)
      return 1;
    if(r == 0)
      return 0;
    if(r == 1)
      return 2;
    return 1;
  }
  case P_CHAOS:
  {
    // random redistribution with the total conserved: walk the ranks with a
    //  seeded shuffle of +1/-1 pairs
    int v = 1;
    uint64_t h = mix(seed, phase, g);
    int plus = (int)(h % nranks);
    int minus = (plus + 1 + (int)((h >> 16) % (nranks - 1))) % nranks;
    if(r == plus)
      v += 1;
    if(r == minus)
      v -= 1;
    return v;
  }
  case P_STEADY:
  case P_RUNAHEAD:
  case P_POISON:
  case P_DEPART: // deviation is in the WAIT schedule, not the arrivals
  default:
    return 1;
  }
}

static bool poisoned_gen(int phase, int gens, int g)
{
  // one poisoned generation, mid-phase
  return (phase == P_POISON) && (g == gens / 2);
}

// T3 soak instrumentation (SCALE_TEST_PLAN sections 4/5): resident-set samples
//  from rank 0, cheap enough to leave on unconditionally.  A leak in
//  per-generation state shows as MONOTONE GROWTH across a 1e5-generation
//  phase; the expectation is a flat line after the first sample (the
//  generation records, flush maps and aggregation structures all drain as
//  generations trigger - agg_peak_entries is the counter-side view of the
//  same bound).
static long rss_mb(void)
{
#ifdef __linux__
  FILE *f = fopen("/proc/self/statm", "r");
  if(f == NULL) {
    return -1;
  }
  long total = 0, resident = 0;
  int n = fscanf(f, "%ld %ld", &total, &resident);
  fclose(f);
  if(n != 2) {
    return -1;
  }
  return (resident * sysconf(_SC_PAGESIZE)) >> 20;
#else
  return -1; // sampled on the cluster; not meaningful elsewhere
#endif
}

static void worker_task(const void *args, size_t arglen, const void *userdata,
                        size_t userlen, Processor p)
{
  const WorkerArgs wa = *(const WorkerArgs *)args;
  const int N = wa.nranks, G = wa.gens, R = wa.rank;

  // two independent walks over the generation chain: 'ab' is where arrivals
  //  are issued, 'wb' where waits happen.  In P_RUNAHEAD 'ab' leads 'wb' by a
  //  rank-staggered lag, which is what creates run-ahead: arrivals on
  //  generations the previous plan is still current for.
  Barrier ab = wa.barrier;
  int lag = 0;
  if(wa.phase == P_RUNAHEAD && N > 1) {
    lag = 1 + (R % TestConfig::runahead);
  }

  // P_ALTER: rank 0 alters +1 at the midpoint and owes one extra arrival per
  //  generation from then on - the PERSISTENCE is the thing under test
  //  (event.h:271, the pre-existing bug C6 fixed).
  const int alter_at = G / 2;
  const bool i_alter = (wa.phase == P_ALTER) && (R == 0) && (N > 1);

  // P_SLACK: the LAST rank alters EARLY, so the rebuilt plan excludes it and
  //  its bypassed arrivals become the plan's slack.  It must not be the owner
  //  (an altering owner never completes its own gathering evidence) and it
  //  must alter well before the shift, so the plan has time to converge -
  //  the same two constraints P_HANDOFF documents.
  // >= 11, NOT >= 8.  The plan must contain a GRANDCHILD for there to be a
  //  relay to strand, and the default barrier_plan_radix is 8: at N=8 the plan
  //  holds 7 nodes (the alterer is excluded) and every one is a direct child of
  //  the owner, so the phase passes even with the valve deleted.  11 ranks give
  //  a relay at radix 8 and at radix 2 alike.  This is the same mistake
  //  P_HANDOFF's comment records making.
  const bool slack_phase = (wa.phase == P_SLACK) && (N >= 11) && (G >= 12);
  const int slack_alter_at = 2;
  const int slack_shift_at = (2 * G) / 3; // must match arrivals_for's P_SLACK
  (void)slack_shift_at;
  const bool i_slack_alter = slack_phase && (R == (N - 1));

  // P_REALTER: the same rank alters TWICE, a third of the phase apart - wide
  //  enough for the owner to rebuild in between, since the bug is in what the
  //  SECOND retirement does to that rebuilt plan.  The second alteration uses
  //  the handle the first returned, so it carries the first as its ancestor.
  const int realter_1 = G / 3;
  const int realter_2 = (2 * G) / 3;
  const bool i_realter = (wa.phase == P_REALTER) && (R == 0) && (N > 1) && (G >= 6);

  // P_HANDOFF: an early alteration retires the plan, the owner rebuilds over
  //  the ranks that did NOT alter, and only at 'handoff_use' do those ranks
  //  start bypassing - with that rebuilt plan installed and counting them.
  // THE PLAN MUST BE CONVERGED by then or the phase tests nothing (eager
  //  flush reports regardless of quota).  Hence: the alterer is NOT the owner
  //  (an altering owner never completes its own evidence), and it alters
  //  EARLY (one retirement, then the rest of the phase to settle).  The first
  //  version got both wrong: flush_episodes 67/96, rebuilds_declined 50.
  const bool handoff_phase = (wa.phase == P_HANDOFF) && (N > 3) && (G >= 12);
  const int handoff_at = 2;
  const int handoff_use = (2 * G) / 3;
  const int handoff_from = 1;
  const bool i_hand = handoff_phase && (R == handoff_from);
  // EXACTLY ONE RECIPIENT - the hazard is a MIXTURE.  Hand the branch to
  //  everybody and the tree is simply unused, so nothing strands; hand it to
  //  one and its parent keeps aggregating under a plan that counts a node no
  //  longer feeding it, so the subtree quota is unreachable.
  // THE RECIPIENT MUST STILL BE AGGREGATING - an eager-flushing rank reports
  //  regardless of quota and strands nobody.  Measured: at rank N-1 the phase
  //  passes on the BROKEN build (in flush 95 of 96 generations); the sweep
  //  {2,5,10,11,15} at 16 ranks hangs pre-fix on 5, 10 and 11 only.
  const int def_to = (N >= 6) ? (N - 5) : (N - 1);
  const int handoff_to = ((TestConfig::handoff_to >= 0) && (TestConfig::handoff_to < N) &&
                          (TestConfig::handoff_to != handoff_from))
                             ? TestConfig::handoff_to
                             : def_to;
  // With n > 1 the single named recipient is ignored and the top n ranks get
  //  the branch instead - the alterer excluded, since it is already on the
  //  bypass path by its own arrival floor.
  const int handoff_n =
      (TestConfig::handoff_n > 1)
          ? ((TestConfig::handoff_n > (N - 2)) ? (N - 2) : TestConfig::handoff_n)
          : 1;
  const bool i_receive = (handoff_n > 1) ? ((R != handoff_from) && (R >= (N - handoff_n)))
                                         : (R == handoff_to);

  // P_HANDOFF: the handle the alteration returned, naming generation
  //  'handoff_use'.  Issued at 'handoff_at' and used only at 'handoff_use'.
  Barrier hand_h = Barrier::NO_BARRIER;

  // arrivals first walk
  std::vector<Barrier> wait_handles;
  wait_handles.reserve(G);
  for(int g = 0; g < G; g++) {
    wait_handles.push_back(ab);

    if((R == 0) && ((g % 8192) == 0)) {
      const long mb = rss_mb();
      if(mb >= 0) {
        log_app.print() << "rss_mb: phase=" << phase_names[wa.phase] << " gen=" << g
                        << " mb=" << mb;
      }
    }

    int count = arrivals_for(wa.phase, wa.seed, N, G, g, R);
    if(i_alter && (g == alter_at)) {
      // the contract: hold an unissued arrival from the pre-alteration count
      //  while altering, then use the returned (timestamped) handle
      assert(count > 0);
      ab = ab.alter_arrival_count(1);
      wait_handles.back() = ab; // wait on the timestamped branch too
    }
    if(i_alter && (g >= alter_at)) {
      count += 1; // persistent: one extra every generation from the alteration on
    }
    if(i_slack_alter && (g == slack_alter_at)) {
      // same contract as P_ALTER: still owe an arrival while altering, then use
      //  the returned handle.  From here every arrival this rank makes bypasses
      //  the tree, which is what creates the slack the valve measures.
      assert(count > 0);
      ab = ab.alter_arrival_count(1);
      wait_handles.back() = ab;
    }
    if(i_slack_alter && (g >= slack_alter_at)) {
      count += 1; // persistent
    }

    if(i_realter && ((g == realter_1) || (g == realter_2))) {
      assert(count > 0); // the reserved arrival the contract asks for
      ab = ab.alter_arrival_count(1);
      wait_handles.back() = ab;
    }
    if(i_realter) {
      count += ((g >= realter_1) ? 1 : 0) + ((g >= realter_2) ? 1 : 0);
    }

    if(i_hand && (g == handoff_at)) {
      // ALTER THE GENERATION THE HANDLE WILL BE USED AT.  This used to alter
      //  the CURRENT generation and hand that timestamp out for use from
      //  'handoff_use' onwards, which event.h now rules out: a timestamp
      //  applies only to the generation it was created for.  Issuing it here
      //  for 'handoff_use' keeps what the phase is for - the plan retires now
      //  and has the rest of the phase to converge before anyone bypasses -
      //  while the handle is used only at its own generation.
      assert(count > 0); // the reserved arrival the contract asks for
      // THE LOOP INDEX IS NOT A BARRIER GENERATION.  'ab' starts at
      //  wa.barrier and advances once per iteration, so loop index g is
      //  generation (base + g).  Naming the absolute generation
      //  'handoff_use' raised the count one generation BEFORE the iteration
      //  that adds the matching arrival, which left that generation short by
      //  one and hung every seed.  Name the generation this handle will have
      //  when the loop reaches index 'handoff_use'.
      const int target_gen =
          int(ID(ab).barrier_generation()) + (handoff_use - handoff_at);
      hand_h = at_gen(ab, target_gen).alter_arrival_count(1);
      // hand the branch to everybody else.  Fire and forget: a rank that has
      //  not received it by 'handoff_use' simply stays on the tree for a few
      //  more generations, which is just as legal.
      const unsigned long long ts = (unsigned long long)hand_h.timestamp;
      Machine::ProcessorQuery hq =
          Machine::ProcessorQuery(Machine::get_machine()).only_kind(Processor::LOC_PROC);
      // WAIT FOR IT TO LAND.  Fire-and-forget loses the race against the rest
      //  of a single-digit-second phase, so the recipient never sees the
      //  branch and the phase passes for the wrong reason.  Safe: the others
      //  are blocked on this generation and the handoff task touches no
      //  barrier.
      std::vector<Event> handed;
      std::set<AddressSpace> told;
      for(Machine::ProcessorQuery::iterator it = hq.begin(); it != hq.end(); ++it) {
        const AddressSpace sp = (*it).address_space();
        const int sr = (int)sp;
        const bool want = (handoff_n > 1)
                              ? ((sr != handoff_from) && (sr >= (N - handoff_n)))
                              : (sr == handoff_to);
        if(!want || (told.count(sp) != 0)) {
          continue;
        }
        told.insert(sp);
        handed.push_back((*it).spawn(HANDOFF_TASK, &ts, sizeof(ts)));
      }
      assert(!handed.empty());
      Event::merge_events(handed).wait();
      log_app.print() << "handoff: rank " << R << " altered at gen " << g << " ts=" << ts
                      << " -> " << told.size() << " rank(s)";
    }
    if(i_hand && (g == handoff_use)) {
      // the reserved arrival for the alteration above, on the handle it
      //  returned and at the generation it names
      ab.timestamp = hand_h.timestamp;
      wait_handles.back() = ab;
    }
    if(i_hand && (g >= handoff_use)) {
      count += 1; // persistent from the generation the alteration names
    }
    if(handoff_phase && i_receive && (g == handoff_use)) {
      // ARRIVE ON THE HANDLE WE WERE GIVEN.  This rank has altered nothing, so
      //  it has no arrival floor of its own; the only thing putting it on the
      //  bypass path is the timestamp the handle carries.
      const unsigned long long ts = handoff_ts.load();
      // the recipient says so ONCE, so that a phase which passed can be told
      //  apart from a phase that never got the branch at all
      assert(ts != 0); // the handoff was waited for, so it has landed
      if(g == handoff_use) {
        log_app.print() << "handoff: rank " << R << " arriving on the given branch"
                        << " from gen " << g << " ts=" << ts;
      }
      ab.timestamp = (Barrier::timestamp_t)ts;
    }

    if(poisoned_gen(wa.phase, G, g) && (R == (g % N)) && (count > 0)) {
      // one arrival rides a poisoned precondition; Q4 says the generation is
      //  poisoned for every waiter
      UserEvent ue = UserEvent::create_user_event();
      ab.arrive(1, ue);
      ue.cancel(); // poisons the precondition
      count -= 1;
    }
    if(count > 0) {
      ab.arrive(count);
    }

    // waits: everyone waits every generation, except the split phase (only
    //  the non-arrivers wait), run-ahead (waits lag behind arrivals), and
    //  depart (the upper half waits only at checkpoints)
    bool do_wait = true;
    if(wa.phase == P_SPLITWAIT && N > 1) {
      do_wait = (R >= (N + 1) / 2);
    }
    if(wa.phase == P_DEPART && N > 1 && (R >= (N + 1) / 2)) {
      // Checkpoint waits only.  Between checkpoints this rank arrives blind,
      //  so its watermark delta since the last consultation crosses the
      //  departure eligibility threshold - DEPART_K_INITIAL(8) plus a
      //  node_id%DEPART_STAGGER_J(32) stagger, so at most 39 - somewhere
      //  mid-window, and it asks to leave.  The two window sizes used to
      //  bracket a 64-generation churn window: with W=128 the rejoin landed
      //  MORE than 64 generations after the depart, the cycle was judged
      //  clean, K stayed 8, and IT REPEATED EVERY WINDOW FOR EVER - which is
      //  the defect round 10 reported as PF-6, driven by this phase and
      //  asserted by nothing, because this phase's only oracle is that it
      //  completes.  The window is deleted (M-32) and any return doubles K, so
      //  both arms now converge after about four cycles.  The two sizes are
      //  kept because they still exercise a checkpoint period above and below
      //  the old boundary, and 'pwait' in barrier_regression_test.cc is the
      //  probe that actually CHECKS the convergence.
      const int W = ((R % 2) == 0) ? 64 : 128;
      do_wait = ((g % W) == (W - 1));
      if(do_wait) {
        // let the trigger frontier - paced by the lower half's every-generation
        //  waits - run well PAST this rank's depart point before it consults
        //  again.  All this rank's arrivals for the window are already issued,
        //  so the frontier does not need it; without the pause the next waiter
        //  registers within a generation or two of the departure in OWNER-clock
        //  terms and even the honest judge calls every rejoin churn.  A
        //  departed node cannot poll for the frontier instead: it receives no
        //  notifications, so its local knowledge is frozen until it consults.
        //
        // The two arms gate EACH OTHER: the frontier can only pass a sleeping
        //  rank's last issued arrival, so it advances one 64-generation
        //  churn-arm window per churn-arm sleep and stalls exactly at those
        //  64-multiple checkpoints.  The clean arm must therefore sleep past
        //  TWO churn-arm epochs, or its rejoin lands on a stall point exactly
        //  64 generations after its depart - the churn boundary - instead of
        //  the full 128 its window implies.  Oversleeping costs nothing but
        //  wall clock: the frontier caps at this rank's own issued arrivals.
        usleep(((R % 2) == 0) ? 100000 : 250000);
      }
    }
    if(do_wait && (g >= lag)) {
      const int wg = g - lag;
      bool poisoned = false;
      wait_handles[wg].wait_faultaware(poisoned);
      const bool expect = poisoned_gen(wa.phase, G, wg);
      if(poisoned != expect) {
        log_app.fatal() << "poison mismatch: phase=" << phase_names[wa.phase]
                        << " rank=" << R << " gen=" << wg << " got=" << poisoned
                        << " want=" << expect;
        abort();
      }
    }

    ab = ab.advance_barrier();
    assert(ab.exists());
  }

  // drain the lagged waits
  if(lag > 0) {
    for(int wg = G - lag; wg < G; wg++) {
      bool poisoned = false;
      wait_handles[wg].wait_faultaware(poisoned);
      assert(poisoned == poisoned_gen(wa.phase, G, wg));
    }
  }

  if(R == 0) {
    const long mb = rss_mb();
    if(mb >= 0) {
      log_app.print() << "rss_mb: phase=" << phase_names[wa.phase] << " gen=" << G
                      << " mb=" << mb;
    }
  }

  // P_SPLITWAIT far-future check: the last rank ALSO waits on the final
  //  generation up front next phase - modelled here simply by re-waiting the
  //  last handle (already triggered: exercises the has_triggered fast path)
  bool p2 = false;
  wait_handles[G - 1].wait_faultaware(p2);
  assert(p2 == poisoned_gen(wa.phase, G, G - 1));
}

static void main_task(const void *args, size_t arglen, const void *userdata,
                      size_t userlen, Processor p)
{
  // one worker processor per address space
  std::map<AddressSpace, Processor> per_space;
  Machine::ProcessorQuery pq =
      Machine::ProcessorQuery(Machine::get_machine()).only_kind(Processor::LOC_PROC);
  for(Machine::ProcessorQuery::iterator it = pq.begin(); it != pq.end(); ++it) {
    AddressSpace s = (*it).address_space();
    if(per_space.find(s) == per_space.end()) {
      per_space[s] = *it;
    }
  }
  const int N = (int)per_space.size();
  log_app.print() << "barrier_scale_test: ranks=" << N << " gens=" << TestConfig::gens
                  << " seed=" << TestConfig::seed;

  for(int phase = 0; phase < P_NUM_PHASES; phase++) {
    if((TestConfig::phase_mask >= 0) && !((TestConfig::phase_mask >> phase) & 1)) {
      continue;
    }
    // expected per generation == N by construction of arrivals_for()
    Barrier b = Barrier::create_barrier(N);

    std::vector<Event> done;
    int rank = 0;
    for(std::map<AddressSpace, Processor>::iterator it = per_space.begin();
        it != per_space.end(); ++it, ++rank) {
      WorkerArgs wa;
      wa.barrier = b;
      wa.phase = phase;
      wa.rank = rank;
      wa.nranks = N;
      wa.gens = TestConfig::gens;
      wa.seed = TestConfig::seed;
      done.push_back(it->second.spawn(WORKER_TASK, &wa, sizeof(wa)));
    }
    Event::merge_events(done).wait();

    // destruction is what fires the owner-side counter dump ("destroyed") -
    //  the exercise-proof of SCALE_TEST_PLAN section 1
    // RULINGS.md L1: the workers used TestConfig::gens generations starting
    //  at 'b', so the last one arrived at is 'b' advanced gens-1 times.
    //  Destroying the CREATION handle names an earlier generation than the
    //  last used, which under recycling would release a barrier still in use.
    {
      Barrier last = b;
      for(int g = 1; g < TestConfig::gens; g++) {
        last = last.advance_barrier();
      }
      last.destroy_barrier();
    }
    log_app.print() << "phase " << phase_names[phase] << ": PASS";
  }
}

int main(int argc, char **argv)
{
  Runtime rt;
  rt.init(&argc, (char ***)&argv);

  CommandLineParser cp;
  cp.add_option_int("-gens", TestConfig::gens);
  cp.add_option_int("-seed", TestConfig::seed);
  cp.add_option_int("-runahead", TestConfig::runahead);
  cp.add_option_int("-phases", TestConfig::phase_mask);
  cp.add_option_int("-handoff_to", TestConfig::handoff_to);
  cp.add_option_int("-handoff_n", TestConfig::handoff_n);
  bool ok = cp.parse_command_line(argc, const_cast<const char **>(argv));
  assert(ok);

  Processor p = Machine::ProcessorQuery(Machine::get_machine())
                    .only_kind(Processor::LOC_PROC)
                    .first();
  assert(p.exists());

  Processor::register_task_by_kind(Processor::LOC_PROC, false /*!global*/, MAIN_TASK,
                                   CodeDescriptor(main_task), ProfilingRequestSet())
      .external_wait();
  Processor::register_task_by_kind(Processor::LOC_PROC, false /*!global*/, WORKER_TASK,
                                   CodeDescriptor(worker_task), ProfilingRequestSet())
      .external_wait();

  Processor::register_task_by_kind(Processor::LOC_PROC, false /*!global*/, HANDOFF_TASK,
                                   CodeDescriptor(handoff_task), ProfilingRequestSet())
      .external_wait();

  Event e = rt.collective_spawn(p, MAIN_TASK, 0, 0);
  rt.shutdown(e);
  return rt.wait_for_shutdown();
}
