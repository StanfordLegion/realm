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

#include "realm/event_impl.h"
#include "realm/barrier_impl.h"
#include "realm/runtime_impl.h"
#include "realm/logging.h"

#include <algorithm>
#include <limits>
#include <cstring>
#include "realm/runtime_impl.h"
#include "realm/logging.h"
#include "realm/activemsg.h"
#include "realm/multicast.h"

namespace Realm {

  Logger log_barrier("barrier");

  // used in places that don't currently propagate poison but should
  static const bool POISON_FIXME = false;

  ////////////////////////////////////////////////////////////////////////
  //
  // class Barrier
  //

  /*static*/ const Barrier Barrier::NO_BARRIER = {/* zero-initialization */};

  // THE OUT-OF-LINE DEFINITION STAYS, TO KEEP THE EXPORTED SYMBOL.  In C++17 a
  //  'static constexpr' member is implicitly inline and needs no definition
  //  here - but removing this one took Barrier::MAX_PHASES out of the
  //  library's symbol table, so a program compiled against the old header no
  //  longer linked against the new one (round 12, and the ABI job cannot say
  //  so because it ignores its own failures).  The maintainer's ruling is to
  //  keep compatibility.  The member is 'static const' with its value in the
  //  header rather than 'static constexpr' precisely so that this definition
  //  is REQUIRED rather than deprecated: both spellings give a compile-time
  //  constant, and only this one still emits the symbol without a warning.
  //
  // It is NOT here to fix an initialization hazard: see the declaration in
  //  event.h for why the hazard an earlier commit message described never
  //  existed.
  //
  // THE TWO THINGS THAT HAVE TO BE TRUE ABOUT IT, now checked at compile time
  //  on every platform rather than by a DEBUG_REALM assert on a path a probe
  //  has to reach first.
  static_assert(Barrier::MAX_PHASES == REALM_BARRIER_MAX_PHASES,
                "Barrier::MAX_PHASES must equal the C binding's"
                " REALM_BARRIER_MAX_PHASES - the two are the same rule and a"
                " divergence makes C and C++ disagree about which handles exist");
  static_assert(REALM_EVENT_GENERATION_BITS < (8 * sizeof(::realm_event_gen_t)),
                "the generation field must fit in realm_event_gen_t with room"
                " for the shift: '1 << REALM_EVENT_GENERATION_BITS' is undefined"
                " at or above the type's width, which would make MAX_PHASES"
                " garbage rather than merely wrong");
  static_assert(Barrier::MAX_PHASES > 0,
                "a zero MAX_PHASES makes EVERY advance_barrier() return"
                " NO_BARRIER, and advpast passes anyway because it only checks"
                " that advancing the LAST phase does so");

  /*static*/ const ::realm_event_gen_t Barrier::MAX_PHASES;

  /*static*/ Barrier Barrier::create_barrier(unsigned expected_arrivals,
                                             ReductionOpID redop_id /*= 0*/,
                                             const void *initial_value /*= 0*/,
                                             size_t initial_value_size /*= 0*/)
  {
    // event.h: 'expected_arrivals' MUST BE POSITIVE.  A barrier that expects no
    //  arrivals has no defined meaning - there is nothing for a generation to
    //  wait for - and zero is the value Realm itself uses for "not yet known",
    //  so a zero-count barrier is indistinguishable from one whose count has
    //  not been learned.  Refusing it here is the only place the rule can be
    //  enforced: afterwards the barrier is indistinguishable from an ordinary
    //  one whose count happens to be unknown, and the failure surfaces far
    //  away as a generation that never triggers.
    if(expected_arrivals == 0) {
      log_barrier.fatal() << "barrier created with a zero arrival count"
                          << " - see create_barrier() in event.h";
      abort();
    }
    BarrierImpl *impl = BarrierImpl::create_barrier(expected_arrivals, redop_id,
                                                    initial_value, initial_value_size);
    Barrier b = impl->current_barrier();

    return b;
  }

  Event Barrier::destroy_barrier(void)
  {
    // RULINGS.md L1 (M-08) - DESTROYING A NON-BARRIER IS ILLEGAL.  The
    //  maintainer's reasoning: it fails in the lookup of the barrier data
    //  structure, so there is nothing to destroy and nothing to return.  This
    //  is NOT in tension with Z1 - a zero-delta arrive or alter on NO_BARRIER
    //  is a no-op because a zero call touches no state, whereas destruction is
    //  not a zero call.  The C binding returns a status for the same case (C1,
    //  already enforced by check_barrier_validity).
    //
    //  The related rule is stated in event.h rather than checked here: a
    //  barrier must complete at least one generation before it is destroyed,
    //  because there is no legal way to destroy one that was created and never
    //  used.  Nothing local can see whether that happened.
    if(!ID(id).is_barrier()) {
      log_barrier.fatal() << "destroy_barrier() called on a handle that is not a"
                          << " barrier: " << std::hex << id << std::dec
                          << " - there is no barrier to destroy.  See"
                          << " Barrier::destroy_barrier in event.h";
      abort();
    }
    if(ID(id).barrier_generation() == 0) {
      log_barrier.fatal() << "destroy_barrier() called on generation 0 of a barrier: "
                          << *this << " - generations are 1-based.  See"
                          << " Barrier::destroy_barrier in event.h";
      abort();
    }
    log_barrier.info() << "barrier destruction request: " << *this;
    // WHEN RECYCLING IS IMPLEMENTED, two rules from tla/barrier/RULINGS.md
    //  constrain it, and both are easy to lose:
    //   L2 - a reused slot must start at the first generation PAST the last
    //        one used, so handles already held keep naming generations in the
    //        past and stay queryable.  That is what makes destruction
    //        invisible to a holder, as it is for any generational event.
    //   L4 - A SLOT THAT EVER CARRIED REDUCTION DATA IS NEVER RECYCLED.
    //        get_result() reads storage owned by the slot rather than a
    //        generation number, so reuse would hand an old handle the new
    //        barrier's buffer.  Not recycling them keeps results readable for
    //        the life of the process and confines the cost to a feature that
    //        is being removed; non-reduction barriers recycle freely.
    // NOTHING IS RECYCLED YET, so destruction is already complete as far as
    //  any caller can observe, and NO_EVENT is the honest answer: it is the
    //  event that has already triggered.  The CONTRACT in event.h is the real
    //  one - the returned event means "released everywhere, safe to reuse" -
    //  and a caller that chains it into a shutdown precondition today keeps
    //  working unchanged when recycling lands.
    return Event::NO_EVENT;
  }

  Barrier Barrier::advance_barrier(void) const
  {
    // RULINGS.md C3 (M-19) - ADVANCING A NON-BARRIER IS AN ERROR, not a handle.
    //  On NO_BARRIER the arithmetic below produced id = 0x1: a generation of 1
    //  written into an otherwise-zero id, which fails is_barrier() and crashed
    //  whatever used it.  The maintainer's ruling is that this is an error
    //  "just like trying to destroy a NO_BARRIER" - so say so here, where the
    //  caller is still on the stack, rather than hand back something that
    //  cannot be a barrier.  The C binding returns a status for the same case
    //  (C1); this is the C++ side, which aborts on misuse by design.
    if(!ID(id).is_barrier()) {
      log_barrier.fatal() << "advance_barrier() called on a handle that is not a"
                          << " barrier: " << std::hex << id << std::dec
                          << " - NO_BARRIER has no next phase.  See"
                          << " Barrier::advance_barrier in event.h";
      abort();
    }
    // the same rule for a hand-built generation 0, as the C binding has it: it is
    //  not a phase, so there is no next one
    if(ID(id).barrier_generation() == 0) {
      log_barrier.fatal() << "advance_barrier() called on generation 0 of a barrier: "
                          << *this << " - generations are 1-based.  See"
                          << " Barrier::advance_barrier in event.h";
      abort();
    }
    ID nextid(id);
    EventImpl::gen_t gen = ID(id).barrier_generation() + 1;
#ifdef DEBUG_REALM
    assert(MAX_PHASES <= nextid.barrier_generation().MAXVAL);
#endif
    // return NO_BARRIER if the count overflows
    if(gen > MAX_PHASES) {
      return Barrier::NO_BARRIER;
    }
    nextid.barrier_generation() = ID(id).barrier_generation() + 1;

    Barrier nextgen = nextid.convert<Barrier>();
    // R5-11 - ADVANCING CLEARS THE BRANCH.  An alteration is held open by an
    //  arrival at ITS OWN generation, and generations trigger in watermark
    //  order, so every later generation is already held behind that one - rule
    //  8.1 says exactly this where it releases the gate above the first-use
    //  window.  Carrying the timestamp forward instead marked every node that
    //  touched a derived handle as permanently bypassing: one arrival cost that
    //  node its place in the plan for the barrier's life.  (The membership set
    //  that recorded it is gone - see build_new_plan_locked - but the reason
    //  for clearing the timestamp is unchanged.)
    //  A handle that never gets that reserved arrival is an illegal program
    //  now, where preservation used to make it accidentally safe.
    nextgen.timestamp = 0;

    return nextgen;
  }

  /*static*/ atomic<Barrier::timestamp_t> BarrierImpl::barrier_adjustment_timestamp(0);

  // RULE: arriving at or altering a barrier that does not exist, or a
  //  generation this node already knows has triggered, is a LOUD ERROR.
  //
  //  CHECKED HERE AND NOT ON THE WIRE.  Locally the test is exact: a
  //  generation at or below this node's watermark has certainly triggered, so
  //  there are no false positives, and a stale watermark only means we do not
  //  catch it - never that we abort a correct program.  The owner's receive
  //  path deliberately does NOT do this: once a generation's record is freed
  //  it cannot tell a stale cumulative value from a genuinely late arrival,
  //  so a check there would fire on correct programs.  That path keeps
  //  dropping and counting instead.
  static void reject_dead_barrier_use_locked(const Barrier &b, const char *what)
  {
    if(b.id == Barrier::NO_BARRIER.id) {
      log_barrier.fatal() << "barrier " << what << " on NO_BARRIER"
                          << " - see event.h";
      abort();
    }
    // RULINGS.md C3 - A HANDLE NAMING GENERATION 0 IS NOT A PHASE EITHER, and
    //  it is rejected BEFORE the lookup, because generation 0 is not a
    //  generation this barrier can ever have (generations are 1-based).  The
    //  ruling says arrive and alter_arrival_count have rejected it since round
    //  9; the C binding did, and this - the C++ one - did not, because the
    //  triggered-generation test below carries a '(gen != 0)' exemption that
    //  let a generation-0 handle past it entirely (round 11, G11-07).
    //
    //  THE COST OF NOT REJECTING IT WAS NOT LOCAL.  On a NON-OWNER, the
    //  alteration became a message naming generation 0, the owner applied it,
    //  and the OWNER died - tens of milliseconds later, in another process,
    //  with nothing left to name the call that did it.  This is exactly the
    //  case M-31 is about: the implementation is already looking at the
    //  generation here and can see the contract is broken, so it says so where
    //  the caller is.
    //
    //  Z1 IS UNAFFECTED: arrive(0) and alter_arrival_count(0) return before
    //  this function is reached, on any handle, including this one.
    const EventImpl::gen_t gen = ID(b.id).barrier_generation();
    if(gen == 0) {
      log_barrier.fatal() << "barrier " << what << " on a handle naming generation"
                          << " 0: " << b
                          << " - generations are 1-based, so generation 0 is not a"
                             " phase and can only be reached by building a handle by"
                             " hand; get_previous_phase() returns NO_BARRIER rather"
                             " than naming it.  See event.h";
      abort();
    }
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);
    if(gen <= impl->generation.load_acquire()) {
      log_barrier.fatal() << "barrier " << what << " on a generation that has"
                          << " already triggered: " << b << " (watermark "
                          << impl->generation.load_acquire() << ")"
                          << " - see event.h";
      abort();
    }
  }

  Barrier Barrier::alter_arrival_count(int delta) const
  {
    // RULINGS.md Z1 - a zero delta does nothing, ALWAYS, and is tested before
    //  the dead-handle check for the same reason as arrive(0): it touches no
    //  state, so it cannot be a use-after-free.
    // a no-op alteration changes nothing and opens no causal branch, so it
    //  keeps whatever branch this handle was already on
    if(delta == 0) {
      return *this;
    }

    reject_dead_barrier_use_locked(*this, "alteration");

    BarrierImpl *impl = get_runtime()->get_barrier_impl(*this);
    // ARRIVAL_PROTOCOL rules 8 and 9, action AL.  The timestamp is minted inside
    //  the one critical section (section 12) and comes back out on the handle.
    //  'this->timestamp' is the ANCESTOR: the handle may have crossed a node
    //  boundary, which the per-node chain ('prev_ts') cannot express.
    timestamp_t timestamp =
        impl->alter_arrival_count(ID(id).barrier_generation(), delta, this->timestamp);

    Barrier with_ts;
    with_ts.id = id;
    with_ts.timestamp = timestamp;

    return with_ts;
  }

  Barrier Barrier::get_previous_phase(void) const
  {
    // M-31 - A HANDLE THAT IS NOT A BARRIER HAS NO PREVIOUS PHASE.  This used
    //  to decrement the 'barrier_generation()' BIT FIELD of whatever id it was
    //  given: a UserEvent came back as the same event with its low bits
    //  changed (0x8000001000000005 -> ...004), a handle that still compares
    //  equal to nothing in particular and that the caller then waits on or
    //  arrives at.  Silently returning a corrupted handle is the failure mode
    //  M-19 fixed for advance_barrier() on NO_BARRIER (C3), one call over
    //  (round 11, G11-07).
    //
    //  NO_BARRIER is NOT rejected here: its id is 0, so 'gen <= 1' below
    //  returns NO_BARRIER, which is the right answer and not an error - there
    //  is no phase before no barrier.
    if((id != Barrier::NO_BARRIER.id) && !ID(id).is_barrier()) {
      log_barrier.fatal() << "barrier get_previous_phase() on a handle that is not a"
                             " barrier: id="
                          << ID(id)
                          << " - an event or a user event has no phases.  See event.h";
      abort();
    }
    EventImpl::gen_t gen = ID(id).barrier_generation();
    // THERE IS NO PHASE BEFORE THE FIRST ONE, and saying so is better than
    //  inventing one.  Generation 1 is the first a caller can arrive at, so
    //  the phase before it does not exist; this used to CLAMP, handing back
    //  generation 0 - a handle naming a generation nobody can use, which
    //  compares equal to a real barrier and reads as already-triggered.
    //  NO_BARRIER says "no such phase" and still behaves as an
    //  already-triggered precondition, which is the only use the clamped
    //  handle had.
    if(gen <= 1) {
      return Barrier::NO_BARRIER;
    }
    ID previd(id);
    previd.barrier_generation() = gen - 1;

    Barrier prevgen = previd.convert<Barrier>();
    // R5-11: cleared, and going BACKWARDS it would be actively wrong.
    //  handle_gate_locked records the first generation a timestamp is seen at
    //  and releases the gate above it, so a branch carried back to an earlier
    //  generation would set the window there - and the arrival at the
    //  alteration's own generation, the one that has to hold it, would then be
    //  above the window and released UNGATED.
    prevgen.timestamp = 0;

    return prevgen;
  }

  void Barrier::arrive(unsigned count /*= 1*/, Event wait_on /*= Event::NO_EVENT*/,
                       const void *reduce_value /*= 0*/,
                       size_t reduce_value_size /*= 0*/) const
  {
    // A SIZE WITHOUT A POINTER IS A CALLER ERROR, and it used to be a SIGSEGV.
    //  'bytedup' guards datalen == 0 and then memcpy's, so arrive(1, ev,
    //  nullptr, 8) on a DEFERRED arrival copied 8 bytes from null and crashed -
    //  in every build, Debug and Release, because nothing on this path checked.
    //  The C binding has always rejected the same combination
    //  (REALM_BARRIER_ERROR_INVALID_REDUCTION); only C++ let it through.
    //
    //  Checked here rather than in bytedup: by then the caller is off the
    //  stack and the message cannot name what it did wrong.
    //
    //  BELOW THE ZERO-COUNT RETURN, and the first version of this had it
    //  above.  The argument for putting it above was that a null pointer with
    //  a size is malformed whatever the count.  Two things say otherwise, and
    //  they are the reasons Z1 exists:
    //
    //    - Z1 is unconditional.  "A zero call does nothing, ALWAYS - including
    //      on a generation that has already triggered, on a destroyed barrier,
    //      and on NO_BARRIER", and the dead-handle check is placed below the
    //      zero test for exactly this reason.  A zero count never reads the
    //      value, so there is nothing malformed to act on.  The shape this
    //      aborted is the one Z1 was written to bless: a wrapper that computes
    //      a share and calls arrive(n, ev, n ? &v : nullptr, sizeof v).
    //    - IT MADE C AND C++ DISAGREE ABOUT WHAT IS LEGAL.  realm_barrier_arrive
    //      returns on count == 0 before it looks at the pointer, so the same
    //      call returned REALM_SUCCESS in C and aborted in C++.  C1 permits the
    //      two bindings to differ about how failure is REPORTED and nothing
    //      else; C2 says they may not differ about semantics.
    // RULINGS.md Z1 - A ZERO COUNT DOES NOTHING, ALWAYS, and that is tested
    //  BEFORE the dead-handle check deliberately.  A zero call touches no
    //  state, so it cannot be a use-after-free; the model is free(nullptr),
    //  which an allocator ignores.  A rank that computes a share of zero and
    //  calls arrive(0) after the generation completed without it is a correct
    //  program, and event.h says so ("returns without contacting the barrier
    //  at all") - so aborting here contradicted the contract one paragraph
    //  above the one it enforced.
    // D3 - A ZERO COUNT DOES NOTHING, whatever else the call carries.  It
    //  satisfies no arrival, so there is nothing for a precondition to gate and
    //  nothing to report; returning here is what makes that uniform, rather than
    //  depending on which of the three arrival paths the call would have taken.
    //  A deferred zero-count arrival can therefore never land after its
    //  generation has triggered, because it is never sent.
    if(count == 0) {
      // NO WARNING.  (RULINGS.md Z1, M-17.)  This used to log one, on the
      //  reasoning that nothing in Realm asks for a zero-count arrival so one
      //  is more likely a miscomputed count than a deliberate no-op.  The
      //  maintainer's ruling is the other way: a process that computes a share
      //  of zero and calls arrive(0) is a CORRECT program, and the model is
      //  free(nullptr) - an allocator does not warn you for that.  Warning
      //  about a correct program trains callers to silence the log.
      return;
    }

    // ... and now that a real arrival is in hand, a size with no value is a
    //  mistake about the caller's own arguments.  'bytedup' would read
    //  'reduce_value_size' bytes from the null pointer and SIGSEGV, with the
    //  caller already off the stack (R10-06).
    if((reduce_value_size > 0) && (reduce_value == 0)) {
      log_barrier.fatal() << "barrier arrive() with a reduction size but no value: "
                          << *this << " size=" << reduce_value_size
                          << " - a non-zero size says there is a value to copy and the"
                          << " pointer is null.  Pass both or neither; see arrive() in"
                          << " event.h";
      abort();
    }

    reject_dead_barrier_use_locked(*this, "arrival");

    // arrival uses the timestamp stored in this barrier object
    BarrierImpl *impl = get_runtime()->get_barrier_impl(*this);
    // R4-02: 'delta' is a NEGATIVE int, so a count above INT_MAX would wrap to a
    //  POSITIVE delta - which the owner reads as an alteration, raising expected
    //  persistently and excluding this node from future plans, so the generation
    //  never completes.  (A count of exactly 2^31 also negates INT_MIN, which is
    //  undefined.)  Send such a count in pieces instead.  The reduction value is
    //  applied once per CALL, not once per arrival, so it rides the first piece.
    const unsigned max_delta =
        static_cast<unsigned>(std::numeric_limits<int>::max()); // the delta is an int
    if((reduce_value_size > 0) && (count > max_delta)) {
      // Splitting zeroes 'reduce_value_size' for the later pieces, and that is
      //  an input to scalable_route - so the halves of ONE call would travel by
      //  two different protocols into two different accumulators (adversarial
      //  review).  Refuse instead.
      log_barrier.fatal() << "barrier arrive(count > INT_MAX) with a reduction value:"
                          << " count=" << count
                          << " - split the call, or arrive without a value";
      abort();
    }
    while(count > max_delta) {
      impl->adjust_arrival(ID(id).barrier_generation(), -std::numeric_limits<int>::max(),
                           timestamp, wait_on, Network::my_node_id, reduce_value,
                           reduce_value_size, TimeLimit::responsive());
      count -= max_delta;
      reduce_value = 0;
      reduce_value_size = 0;
    }
    impl->adjust_arrival(ID(id).barrier_generation(), -int(count), timestamp, wait_on,
                         Network::my_node_id, reduce_value, reduce_value_size,
                         TimeLimit::responsive());
  }

  bool Barrier::get_result(void *value, size_t value_size) const
  {
    // M-31 / C3 - SAY WHICH MISUSE IT WAS.  Without this, NO_BARRIER and a
    //  generation-0 handle both reached get_barrier_impl() and died on its
    //  'not a barrier handle' report, or - before that report existed - on a
    //  bare assert that compiles out under -DNDEBUG, after which the barrier
    //  table was indexed with bits from a handle that is not a barrier (round
    //  11, G11-07).  The rulings name this call explicitly: C3 for NO_BARRIER
    //  and the generation-0 paragraph beside it for the other.
    if(id == Barrier::NO_BARRIER.id) {
      log_barrier.fatal() << "barrier get_result() on NO_BARRIER - see event.h";
      abort();
    }
    if(ID(id).barrier_generation() == 0) {
      log_barrier.fatal() << "barrier get_result() on a handle naming generation 0: "
                          << *this
                          << " - generations are 1-based, so generation 0 is not a"
                             " phase.  See event.h";
      abort();
    }
    BarrierImpl *impl = get_runtime()->get_barrier_impl(*this);
    return impl->get_result(ID(id).barrier_generation(), value, value_size);
  }

  /*static*/ BarrierImpl *BarrierImpl::create_barrier(unsigned expected_arrivals,
                                                      ReductionOpID redopid,
                                                      const void *initial_value /*= 0*/,
                                                      size_t initial_value_size /*= 0*/)
  {
    return create_barrier(get_runtime(), expected_arrivals, redopid, initial_value,
                          initial_value_size);
  }

  /*static*/ BarrierImpl *BarrierImpl::create_barrier(RuntimeImpl *runtime_impl,
                                                      unsigned expected_arrivals,
                                                      ReductionOpID redopid,
                                                      const void *initial_value /*= 0*/,
                                                      size_t initial_value_size /*= 0*/)
  {
    BarrierImpl *impl = runtime_impl->local_barrier_free_list->alloc_entry();
    assert(impl);
    assert(ID(impl->me).is_barrier());

    // set the arrival count
    impl->base_arrival_count = expected_arrivals;

    if(redopid == 0) {
      // A NON-REDUCTION BARRIER HAS NOTHING TO INITIALISE, so an initial value
      //  is a mistake rather than something to ignore.  This was a debug-only
      //  assert on the size alone, which vanished in release and said nothing
      //  about a non-null pointer.
      if((initial_value != 0) || (initial_value_size != 0)) {
        log_barrier.fatal() << "barrier created with an initial value but no"
                            << " reduction operator - there is nothing for the"
                            << " value to initialise; see create_barrier() in"
                            << " event.h";
        abort();
      }
      impl->redop_id = 0;
      impl->redop = 0;
      impl->initial_value = 0;
      impl->value_capacity = 0;
      impl->final_values.clear();
      impl->legacy.reset();
    } else {
      // reduction barriers stay on the legacy (non-scalable) path
      impl->legacy.reset(new BarrierImpl::LegacyReductionState);
      impl->redop_id = redopid; // keep the ID too so we can share it
      impl->redop = runtime_impl->reduce_op_table.get(redopid, 0);
      if(impl->redop == 0) {
        log_barrier.fatal() << "no reduction op registered for ID " << redopid;
        abort();
      }

      // THE INITIAL VALUE, and where it comes from.  Both of these used to be
      //  debug-only asserts: in a release build a null pointer reached memcpy
      //  and a wrong size copied the wrong number of bytes.
      //
      //  A value the caller supplies always wins, and its size must be the
      //  reduction's LHS size.  With no value supplied, the reduction's own
      //  identity is used - but ONLY when it can serve as an LHS.  'identity'
      //  is an RHS value (ReductionOpUntyped holds REDOP::RHS), so for a
      //  reduction whose LHS and RHS differ it is not a well-typed initial
      //  value and using it would reinterpret bytes.  That case needs an
      //  explicit value, and the test is a property of the operator, so the
      //  error is deterministic rather than data-dependent.
      const size_t lhs_size = impl->redop->sizeof_lhs;
      const void *init_src = initial_value;
      if(initial_value != 0) {
        if(initial_value_size != lhs_size) {
          log_barrier.fatal() << "barrier initial value is the wrong size for reduction "
                              << redopid << ": got " << initial_value_size
                              << ", the operator's"
                              << " LHS is " << lhs_size
                              << "; see create_barrier() in event.h";
          abort();
        }
      } else {
        if(impl->redop->identity == 0) {
          log_barrier.fatal() << "barrier created with no initial value and reduction "
                              << redopid
                              << " defines no identity - there is nothing to reduce"
                              << " into; see create_barrier() in event.h";
          abort();
        }
        if(impl->redop->sizeof_rhs != lhs_size) {
          log_barrier.fatal()
              << "barrier created with no initial value and reduction " << redopid
              << " has LHS " << lhs_size << " but RHS " << impl->redop->sizeof_rhs
              << " - its identity is an RHS value and"
              << " cannot serve as the initial LHS, so supply one explicitly;"
              << " see create_barrier() in event.h";
          abort();
        }
        init_src = impl->redop->identity;
      }

      impl->initial_value = std::make_unique<char[]>(lhs_size);
      memcpy(impl->initial_value.get(), init_src, lhs_size);

      impl->value_capacity = 0;
      impl->final_values.clear();
    }

    // and let the barrier rearm as many times as necessary without being released
    // impl->free_generation = (unsigned)-1;

    log_barrier.info() << "barrier created: " << impl->me << "/"
                       << impl->generation.load()
                       << " base_count=" << impl->base_arrival_count
                       << " redop=" << redopid;
    return impl;
  }

  // active messages

  namespace {
    // NOTIFICATION_PROTOCOL rule 5 - THE PULL.  One message type, two reply
    //  shapes forked at the OWNER (BarrierSubscribeReplyMessage on the scalable
    //  path, BarrierTriggerMessage on the legacy one), which is exactly why a
    //  remote node never has to know in advance whether this is a reduction
    //  barrier (tla/STATE_AND_LOCKING.md D2).
    struct BarrierSubscribeMessage {
      NodeID subscriber;
      ID::IDType barrier_id;
      // what the subscriber NEEDS - used only by the legacy path's one-shot
      //  'remote_subscribe_gens'
      EventImpl::gen_t subscribe_gen;
      // 'lk' - what the subscriber ALREADY KNOWS.  The reply's poison list is
      //  the delta above this, which is what a point-to-point answer can do and
      //  a multicast notification cannot, and it is what replaces the owner's
      //  per-node 'remote_trigger_gens' lookup on the pull path.
      EventImpl::gen_t last_known;

      static void handle_message(NodeID sender, const BarrierSubscribeMessage &args,
                                 const void *data, size_t datalen)
      {
        ID id(args.barrier_id);
        id.barrier_generation() = args.subscribe_gen;
        Barrier b = id.convert<Barrier>();
        BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

        impl->handle_remote_subscription(args.subscriber, args.subscribe_gen,
                                         args.last_known, data, datalen);
      }

      static void send_request(NodeID target, ID::IDType barrier_id,
                               EventImpl::gen_t subscribe_gen,
                               EventImpl::gen_t last_known, NodeID subscriber)
      {
        ActiveMessage<BarrierSubscribeMessage> amsg(target);
        amsg->subscriber = subscriber;
        amsg->barrier_id = barrier_id;
        amsg->subscribe_gen = subscribe_gen;
        amsg->last_known = last_known;
        amsg.commit();
      }
    };

    struct BarrierAdjustMessage {
      NodeID sender;
      int delta;
      Barrier barrier;
      Event wait_on;
      // R2-07 - the SENDER's arrival floor (rule 8.1's myTs[n][g]).  'barrier'
      //  already carries the HANDLE's causal timestamp; this is the other half
      //  of the gate, and only the sending node can know it.  Zero when the
      //  sender has never altered this barrier.
      Barrier::timestamp_t local_ts;

      static void handle_message(NodeID sender, const BarrierAdjustMessage &args,
                                 const void *data, size_t datalen, TimeLimit work_until)
      {
        log_barrier.info() << "received barrier arrival: delta=" << args.delta
                           << " in=" << args.wait_on << " out=" << args.barrier << " ("
                           << args.barrier.timestamp << ")";
        BarrierImpl *impl = get_runtime()->get_barrier_impl(args.barrier);
        EventImpl::gen_t gen = ID(args.barrier).barrier_generation();
        impl->adjust_arrival(gen, args.delta, args.barrier.timestamp, args.wait_on,
                             args.sender, datalen ? data : 0, datalen, work_until,
                             /*poisoned=*/false, args.local_ts);
      }

      static void send_request(NodeID target, Barrier barrier, int delta, Event wait_on,
                               NodeID sender, const void *data, size_t datalen,
                               Barrier::timestamp_t local_ts = 0)
      {
        ActiveMessage<BarrierAdjustMessage> amsg(target, datalen);
        amsg->barrier = barrier;
        amsg->delta = delta;
        amsg->wait_on = wait_on;
        amsg->sender = sender;
        amsg->local_ts = local_ts;
        amsg.add_payload(data, datalen);
        amsg.commit();
      }
    };
  } // namespace

  // NOTE: no handle_inline - every barrier action takes 'mutex' and touches
  //  maps, and the inline contract forbids both (tla/STATE_AND_LOCKING.md D10).
  /*static*/ void BarrierReportMessage::handle_message(NodeID sender,
                                                       const BarrierReportMessage &args,
                                                       const void *data, size_t datalen,
                                                       TimeLimit work_until)
  {
    ID id(args.barrier_id);
    id.barrier_generation() = args.gen;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    impl->handle_remote_report(args.from, args.gen, args.val, args.is_direct,
                               args.poisoned, data, datalen, work_until);
  }

  /*static*/ void BarrierReportMessage::send_request(NodeID target, ID::IDType barrier_id,
                                                     EventImpl::gen_t gen, int64_t val,
                                                     NodeID from, bool is_direct,
                                                     bool poisoned, const void *data,
                                                     size_t datalen)
  {
    // Q6: no hand-rolled chunking - an eager-flush map is O(subtree) and the
    //  active message layer fragments it for us.
    ActiveMessage<BarrierReportMessage> amsg(target, datalen);
    amsg->barrier_id = barrier_id;
    amsg->gen = gen;
    amsg->val = val;
    amsg->from = from;
    amsg->is_direct = is_direct;
    amsg->poisoned = poisoned;
    amsg.add_payload(data, datalen);
    amsg.commit();
  }

  // NOTE: no handle_inline, for the same reason as the report handler above -
  //  this one takes 'mutex' and may create a generation record (D10).
  /*static*/ void BarrierFlushMessage::handle_message(NodeID sender,
                                                      const BarrierFlushMessage &args,
                                                      const void *data, size_t datalen)
  {
    ID id(args.barrier_id);
    id.barrier_generation() = args.gen;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    impl->handle_remote_flush(args.gen);
  }

  /*static*/ void BarrierFlushMessage::send_request(NodeID target, ID::IDType barrier_id,
                                                    EventImpl::gen_t gen)
  {
    ActiveMessage<BarrierFlushMessage> amsg(target);
    amsg->barrier_id = barrier_id;
    amsg->gen = gen;
    amsg.commit();
  }

  // NOTE: no handle_inline (D10) - this one takes 'mutex', walks every open
  //  generation and may install a parked plan.  It needs no TimeLimit: an
  //  invalidation moves no counts, so it can neither complete a generation nor
  //  wake a waiter.
  /*static*/ void
  BarrierInvalidateMessage::handle_message(NodeID sender,
                                           const BarrierInvalidateMessage &args,
                                           const void *data, size_t datalen)
  {
    ID id(args.barrier_id);
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    impl->handle_remote_invalidate(args.epoch);
  }

  /*static*/ void BarrierInvalidateMessage::send_request(NodeID target,
                                                         ID::IDType barrier_id,
                                                         uint32_t epoch)
  {
    ActiveMessage<BarrierInvalidateMessage> amsg(target);
    amsg->barrier_id = barrier_id;
    amsg->epoch = epoch;
    amsg.commit();
  }

  // NOTE: no handle_inline (D10) - takes 'mutex' and copies the payload.  Like
  //  the invalidation it moves no counts, so it needs no TimeLimit.
  /*static*/ void BarrierNewPlanMessage::handle_message(NodeID sender,
                                                        const BarrierNewPlanMessage &args,
                                                        const void *data, size_t datalen)
  {
    ID id(args.barrier_id);
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    // the node that sent us our plan record IS our parent in the new tree
    //  (ARRIVAL_PROTOCOL section 8.1 - the parent is stored, not derived)
    impl->handle_remote_new_plan(sender, args.epoch, data, datalen);
  }

  /*static*/ void BarrierNewPlanMessage::send_request(NodeID target,
                                                      ID::IDType barrier_id,
                                                      uint32_t epoch, const void *data,
                                                      size_t datalen)
  {
    ActiveMessage<BarrierNewPlanMessage> amsg(target, datalen);
    amsg->barrier_id = barrier_id;
    amsg->epoch = epoch;
    amsg.add_payload(data, datalen);
    amsg.commit();
  }

  // NOTE: no handle_inline (D10) - this takes 'mutex', walks the open
  //  generations and may complete one, so it needs a TimeLimit.
  /*static*/ void BarrierAlterMessage::handle_message(NodeID sender,
                                                      const BarrierAlterMessage &args,
                                                      const void *data, size_t datalen,
                                                      TimeLimit work_until)
  {
    ID id(args.barrier_id);
    id.barrier_generation() = args.gen;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    // THE COUNTERPART TO "received barrier arrival" IN
    //  BarrierAdjustMessage::handle_message, and it was missing.  An incoming
    //  ARRIVAL was logged where it landed; an incoming ALTERATION was not
    //  logged at all, and only became visible later - at the point it was
    //  APPLIED, which for a chained alteration can be many generations after
    //  it arrived, or never if its predecessor is still outstanding.  Reading
    //  a trace, that is the difference between "the alteration has not got
    //  here" and "it got here and is being held", which are different bugs.
    //  The two timestamps are included because they are what a holding
    //  decision turns on (see 'held_alters').
    log_barrier.info() << "received barrier alteration: from=" << sender
                       << " gen=" << args.gen << " delta=" << args.delta
                       << " ts=" << args.ts << " prev_ts=" << args.prev_ts
                       << " anc_ts=" << args.anc_ts;

    impl->handle_remote_alter(sender, args.gen, args.delta, args.ts, args.prev_ts,
                              args.anc_ts, work_until);
  }

  /*static*/ void BarrierAlterMessage::send_request(NodeID target, ID::IDType barrier_id,
                                                    EventImpl::gen_t gen, int delta,
                                                    Barrier::timestamp_t ts,
                                                    Barrier::timestamp_t prev_ts,
                                                    Barrier::timestamp_t anc_ts)
  {
    ActiveMessage<BarrierAlterMessage> amsg(target);
    amsg->barrier_id = barrier_id;
    amsg->gen = gen;
    amsg->delta = delta;
    amsg->ts = ts;
    amsg->prev_ts = prev_ts;
    amsg->anc_ts = anc_ts;
    amsg.commit();
  }

  // NOTE: no handle_inline (D10) - this takes 'mutex' and can complete a
  //  generation, so it needs a TimeLimit.
  /*static*/ void BarrierTsArrivalMessage::handle_message(
      NodeID sender, const BarrierTsArrivalMessage &args, const void *data,
      size_t datalen, TimeLimit work_until)
  {
    ID id(args.barrier_id);
    id.barrier_generation() = args.gen;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    impl->handle_remote_ts_arrival(sender, args.gen, args.val, args.ts, args.local_ts,
                                   args.poisoned, work_until);
  }

  /*static*/ void BarrierTsArrivalMessage::send_request(
      NodeID target, ID::IDType barrier_id, EventImpl::gen_t gen, int64_t val,
      Barrier::timestamp_t ts, Barrier::timestamp_t local_ts, bool poisoned)
  {
    ActiveMessage<BarrierTsArrivalMessage> amsg(target);
    amsg->barrier_id = barrier_id;
    amsg->gen = gen;
    amsg->val = val;
    amsg->ts = ts;
    amsg->local_ts = local_ts;
    amsg->poisoned = poisoned;
    amsg.commit();
  }

  /*static*/ void BarrierTriggerMessage::send_request(
      NodeID target, ID::IDType barrier_id, EventImpl::gen_t trigger_gen,
      EventImpl::gen_t previous_gen, EventImpl::gen_t first_generation,
      ReductionOpID redop_id, const void *data, size_t datalen)
  {
    ActiveMessage<BarrierTriggerMessage> amsg(target, datalen);
    amsg->barrier_id = barrier_id;
    amsg->trigger_gen = trigger_gen;
    amsg->previous_gen = previous_gen;
    amsg->first_generation = first_generation;
    amsg->redop_id = redop_id;
    amsg.add_payload(data, datalen);
    amsg.commit();
  }

  /*static*/ void BarrierTriggerMessage::handle_message(NodeID sender,
                                                        const BarrierTriggerMessage &args,
                                                        const void *data, size_t datalen,
                                                        TimeLimit work_until)
  {
    log_barrier.info("received remote barrier trigger: " IDFMT "/%d -> %d",
                     args.barrier_id, args.previous_gen, args.trigger_gen);
    EventImpl::gen_t trigger_gen = args.trigger_gen;

    ID id(args.barrier_id);
    id.barrier_generation() = trigger_gen;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    // LEGACY / REDUCTION PATH ONLY.  The owner sends this message only when
    //  'redop_id != 0' - the scalable path's notification is
    //  BarrierNotifyMessage - so receiving one is itself the proof that this is
    //  a reduction barrier (D2).  The discriminator has to be the message's
    //  redop_id and not impl->redop_id, because this may be the very first
    //  thing this node ever hears about the barrier.
    const bool is_reduction = (args.redop_id != 0);

    // we'll probably end up with a list of local waiters to notify
    EventWaiter::EventWaiterList local_notifications;
    // this message doubles as the LEGACY path's subscribe reply, so it may have
    //  to re-subscribe (see below); that send is recorded here and emitted
    //  after the unlock (S2)
    BarrierImpl::PendingSends sends;
    {
      AutoLock<> a(impl->mutex);

      bool generation_updated = false;

      // it's theoretically possible for multiple trigger messages to arrive out
      //  of order, so check if this message triggers the oldest possible range.
      if(args.previous_gen <= impl->generation.load()) {
        if(is_reduction) {
          // LEGACY ONLY: see if we can pick up any of the held triggers too
          BarrierImpl::LegacyReductionState &ls = impl->legacy_state();
          while(!ls.held_triggers.empty()) {
            std::map<EventImpl::gen_t, EventImpl::gen_t>::iterator it =
                ls.held_triggers.begin();
            // if it's not contiguous, we're done
            if(it->first != trigger_gen)
              break;
            // it is contiguous, so absorb it into this message and remove the held
            // trigger
            log_barrier.info("collapsing future trigger: " IDFMT "/%d -> %d -> %d",
                             args.barrier_id, args.previous_gen, trigger_gen, it->second);
            trigger_gen = it->second;
            ls.held_triggers.erase(it);
          }
        }

        if(trigger_gen > impl->generation.load()) {
          impl->generation.store_release(trigger_gen);
          generation_updated = true;
          // ARRIVAL_PROTOCOL section 8.8 - a non-owner reclaims its own
          //  alteration state here, for the same reason the owner reclaims its
          //  in check_triggers_locked: an arrival can only ever name a
          //  breakpoint above the watermark
          impl->prune_alter_state_locked(trigger_gen);
        }

        // now iterate through any generations up to and including the latest triggered
        //  generation, and accumulate local waiters to notify
        while(!impl->generations.empty()) {
          std::map<EventImpl::gen_t, BarrierImpl::Generation *>::iterator it =
              impl->generations.begin();
          if(it->first > trigger_gen)
            break;

          local_notifications.absorb_append(it->second->local_waiters);
          delete it->second;
          impl->generations.erase(it);
        }
      } else if(is_reduction) {
        // LEGACY ONLY: hold this trigger until we get messages for the earlier
        //  generation(s)
        log_barrier.info("holding future trigger: " IDFMT "/%d (%d -> %d)",
                         args.barrier_id, impl->generation.load(), args.previous_gen,
                         trigger_gen);
        impl->legacy_state().held_triggers[args.previous_gen] = trigger_gen;
      } else {
        // A trigger message for a NON-reduction barrier should not exist: the
        //  scalable path notifies with BarrierNotifyMessage.  Discard rather
        //  than buffer, which is what NOTIFICATION_PROTOCOL rule 4 would do
        //  anyway.
        log_barrier.info("discarding out-of-order trigger: " IDFMT "/%d (%d -> %d)",
                         args.barrier_id, impl->generation.load(), args.previous_gen,
                         trigger_gen);
      }

      // is there any data we need to store?
      if(datalen) {
        // WIRE DATA, SO A REAL CHECK.  Round 9 converted the three guards
        //  further down and left these two, and round 10 pointed out they sit
        //  ABOVE that bounds check - so under -DNDEBUG they vanish and the
        //  code below runs on values nothing has validated.  A payload with no
        //  reduction operator has nothing to be reduced into.
        if(args.redop_id == 0) {
          log_barrier.fatal() << "barrier trigger carries " << datalen
                              << " bytes of reduction data but names no reduction"
                              << " operator: " << impl->me;
          abort();
        }

        // TODO: deal with invalidation of previous instance of a barrier
        impl->redop_id = args.redop_id;
        impl->redop = get_runtime()->reduce_op_table.get(args.redop_id, 0);
        if(impl->redop == 0) {
          log_barrier.fatal() << "no reduction op registered for ID " << args.redop_id;
          abort();
        }
        impl->first_generation = args.first_generation;

        int rel_gen = trigger_gen - impl->first_generation;
        // THIS ONE SIZES AN ALLOCATION, which is why it cannot stay an assert.
        //  'rel_gen' comes from two wire fields, and the resize immediately
        //  below casts it to size_t: a non-positive value becomes enormous, so
        //  with assertions compiled out the allocation happens before the
        //  span check further down ever runs.  That is the same shape as the
        //  memcpy round 9 fixed, one statement earlier in the same handler.
        if(rel_gen <= 0) {
          log_barrier.fatal() << "barrier trigger names a generation at or below the"
                              << " barrier's first: " << impl->me
                              << " trigger_gen=" << trigger_gen
                              << " first_generation=" << impl->first_generation
                              << " - there is no slot for its reduction data";
          abort();
        }
        if(impl->value_capacity < (size_t)rel_gen) {
          size_t new_capacity = rel_gen;
          impl->final_values.resize(new_capacity * impl->redop->sizeof_lhs);
          // no need to initialize new entries - we'll overwrite them now or when data
          // does show up
          impl->value_capacity = new_capacity;
        }
        // THESE GUARD AN OUT-OF-BOUNDS WRITE FROM A REMOTE MESSAGE, so they
        //  cannot be asserts.  Everything below is computed from fields that
        //  arrived on the wire, and all three checks compiled out in Release:
        //
        //   - 'previous_gen' below 'first_generation' makes the destination
        //     offset NEGATIVE, so the memcpy writes before the buffer.
        //   - 'trigger_gen' below 'previous_gen' makes the expected length
        //     negative, which wraps when it is computed unsigned.
        //   - a 'datalen' that does not match the generation span writes a
        //     different number of bytes than the span reserves.
        //
        //  A debug build stopped on each; a release build corrupted the heap
        //  and carried on.  RULINGS.md M-16 accepts that misuse discovered
        //  asynchronously aborts inside the runtime instead of returning a
        //  status - it does not accept the same misuse PROCEEDING.
        //
        //  trigger_gen may have changed above, so args.trigger_gen is the one
        //  that describes this payload.
        const bool span_ok = (args.trigger_gen <= trigger_gen) &&
                             (args.previous_gen >= impl->first_generation) &&
                             (args.trigger_gen >= args.previous_gen);
        const size_t want =
            span_ok ? (impl->redop->sizeof_lhs *
                       static_cast<size_t>(args.trigger_gen - args.previous_gen))
                    : 0;
        const size_t off =
            span_ok ? (static_cast<size_t>(args.previous_gen - impl->first_generation) *
                       impl->redop->sizeof_lhs)
                    : 0;
        if(!span_ok || (datalen != want) ||
           ((off + datalen) > impl->final_values.size())) {
          log_barrier.fatal()
              << "malformed barrier trigger payload: " << impl->me
              << " previous_gen=" << args.previous_gen
              << " trigger_gen=" << args.trigger_gen
              << " first_generation=" << impl->first_generation << " datalen=" << datalen
              << " expected=" << want << " offset=" << off
              << " capacity=" << impl->final_values.size()
              << " - writing it would fall outside the reduction value buffer";
          abort();
        }
        memcpy(impl->final_values.data() + off, data, datalen);
      }

      // THE LEGACY PATH'S SUBSCRIBE REPLY.  This message is what the owner
      //  sends back to a subscribe on a reduction barrier, so it closes the
      //  rule-7 pull window.  A legacy subscription is ONE SHOT - the owner
      //  erases 'remote_subscribe_gens[node]' as soon as it is fulfilled - so
      //  membership goes back to NO, and a node that still holds a waiter has
      //  to ask again.  That is the same recovery NOTIFICATION_PROTOCOL rule 6
      //  makes on the scalable path, and it is needed here for the same reason:
      //  a consultation for a HIGHER generation, made while this pull was in
      //  flight, was suppressed and left no other trace.
      impl->pull_outstanding = false;
      impl->pull_deferred = false;
      impl->member = BarrierImpl::MEMBER_NO;
      if(impl->has_waiters_locked()) {
        impl->consult_subscribe_locked(sends);
      }

      // external waiters need to be signalled inside the lock
      if(generation_updated && impl->has_external_waiters) {
        impl->has_external_waiters = false;
        // also need external waiter mutex
        AutoLock<KernelMutex> al2(impl->external_waiter_mutex);
        impl->external_waiter_condvar.broadcast();
      }
    }

    impl->emit_pending_sends(sends);

    // with lock released, perform any local notifications.  The legacy path
    //  does not carry poison (Q4 is implemented on the scalable path only), so
    //  POISON_FIXME stays here.  external_wait and external_timedwait used to
    //  share it; R2-10 gave them the same is_generation_poisoned() answer
    //  every other wait path reports.
    //
    // KNOWN GAP (narrowed by R3-02, which made the reduction path abort rather
    //  than answer wrongly).  What remains is a count-only arrival on a
    //  reduction barrier from a node that has not yet learned 'redop_id': it
    //  takes the scalable route, so the owner poisons the generation, but the
    //  legacy trigger notification carries no poison and subscribers see a
    //  clean generation.  Closing that needs the bit on the wire.  R2-05 made
    //  adjust_arrival ask the FAULT-AWARE question, so an already-poisoned precondition
    //  no longer aborts; on the scalable path the bit reaches the generation, because
    //  BarrierTsArrivalMessage carries it.  On the LEGACY path it does not: a
    //  non-owner breaks out to 'forward_to_node' before the generation record
    //  is touched, and BarrierAdjustMessage cannot carry the bit - adding a
    //  'bool poisoned' to it fails the fragment-header static_assert
    //  (activemsg.inl:521, MAX_FRAGMENT_HEADER_BYTES = 56; the struct is at
    //  the limit after R2-07's 'local_ts').  TRIED AND REVERTED, so it is not
    //  re-attempted as a field.  It has to be packed - the spare high bits of
    //  'sender' are the obvious home, since Realm node ids stay below 65536.
    //  Until then a forwarded arrival whose precondition was ALREADY poisoned
    //  counts clean where it used to abort: a quiet wrong answer traded for a
    //  loud one, on a path that also still notifies with POISON_FIXME.
    if(!local_notifications.empty())
      get_runtime()->event_triggerer.trigger_event_waiters(local_notifications,
                                                           POISON_FIXME, work_until);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL rules 1, 2, 4 and 5 - the notify and reply messages.
  //
  // Both carry their poison list as a plain ascending array of generations in
  //  the payload.  Neither list can grow without bound: a notification's is
  //  confined to the range it announces, and a reply's to what the subscriber
  //  says it is missing, both capped by POISONED_GENERATION_LIMIT.
  //

  namespace {
    // Shared payload validation for both messages: 'num_poisoned' generations
    //  followed by 'trailing' bytes of something else (the departing set, or
    //  nothing).  The length is checked here rather than trusted, so a
    //  corrupt header can never make the reader walk off the buffer.
    //
    // NOTE the empty case is a NULL payload pointer, not an error: the common
    //  notification carries no poison and no membership at all.  That is why
    //  this returns a status and the pointer separately.
    bool poison_payload_ok(size_t datalen, uint32_t num_poisoned, size_t trailing)
    {
      return datalen == ((num_poisoned * sizeof(EventImpl::gen_t)) + trailing);
    }
  } // namespace

  // NOTE: no handle_inline (D10) - this takes 'mutex', frees generation records
  //  and wakes waiters, so it needs a TimeLimit.
  /*static*/ void BarrierNotifyMessage::handle_message(NodeID sender,
                                                       const BarrierNotifyMessage &args,
                                                       const void *data, size_t datalen,
                                                       TimeLimit work_until)
  {
    log_barrier.info("received barrier notify: " IDFMT "/%d -> %d sv=%llu",
                     args.barrier_id, args.prev, args.wm,
                     (unsigned long long)args.set_ver);

    ID id(args.barrier_id);
    id.barrier_generation() = args.wm;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    if(!poison_payload_ok(datalen, args.num_poisoned, args.departing_bytes)) {
      log_barrier.fatal() << "malformed barrier notification payload: " << b
                          << " bytes=" << datalen << " npois=" << args.num_poisoned
                          << " dep=" << args.departing_bytes;
      std::abort();
    }
    const EventImpl::gen_t *poison =
        (args.num_poisoned > 0) ? static_cast<const EventImpl::gen_t *>(data) : nullptr;

    // RULE 1, the wire detail.  A per-recipient membership flag cannot survive
    //  a multicast, so the message names the DEPARTING SET and each recipient
    //  computes its own membership.  This is EXACT because the notification
    //  goes only to the PRE-SHRINK set: every recipient is in it, so "still a
    //  member" is precisely "not in R".
    //
    // Decoded OUTSIDE the critical section - it is a pure byte codec, and a
    //  payload has no business lengthening an action (ARRIVAL_PROTOCOL 12).
    bool inset = true;
    if(args.departing_bytes > 0) {
      MulticastTargetSet departing;
      const unsigned char *dep = static_cast<const unsigned char *>(data) +
                                 (args.num_poisoned * sizeof(EventImpl::gen_t));
      if(EncodedMulticastTargets::decode(dep, args.departing_bytes,
                                         Network::max_node_id + 1,
                                         departing) != MulticastDecodeStatus::OK) {
        log_barrier.fatal() << "malformed barrier notification departing set: " << b
                            << " bytes=" << args.departing_bytes;
        std::abort();
      }
      inset = !departing.contains(Network::my_node_id);
    }

    impl->handle_remote_notify(args.wm, args.prev, args.gather_gen, args.set_ver, poison,
                               args.num_poisoned, inset, work_until);
  }

  /*static*/ void BarrierNotifyMessage::send_request(
      const MulticastTargetSet &targets, ID::IDType barrier_id, EventImpl::gen_t wm,
      EventImpl::gen_t prev, EventImpl::gen_t gather_gen, uint64_t set_ver,
      const std::vector<EventImpl::gen_t> &poison,
      const std::vector<unsigned char> &departing)
  {
    if(targets.empty()) {
      return;
    }

    std::vector<unsigned char> payload;
    payload.resize((poison.size() * sizeof(EventImpl::gen_t)) + departing.size());
    if(!poison.empty()) {
      memcpy(payload.data(), poison.data(), poison.size() * sizeof(EventImpl::gen_t));
    }
    if(!departing.empty()) {
      memcpy(payload.data() + (poison.size() * sizeof(EventImpl::gen_t)),
             departing.data(), departing.size());
    }

    BarrierNotifyMessage hdr;
    hdr.barrier_id = barrier_id;
    hdr.wm = wm;
    hdr.prev = prev;
    hdr.gather_gen = gather_gen;
    hdr.set_ver = set_ver;
    hdr.num_poisoned = static_cast<uint32_t>(poison.size());
    hdr.departing_bytes = static_cast<uint32_t>(departing.size());

    // The forwarding tree is planned FRESH from the encoded set on every send
    //  (NOTIFICATION_PROTOCOL section 1), which is why this protocol needs none
    //  of the tree-invalidation machinery the arrival one does.
    multicast_message<BarrierNotifyMessage>(
        targets, hdr, payload.empty() ? nullptr : payload.data(), payload.size());
  }

  // NOTE: no handle_inline (D10) - takes 'mutex' and wakes waiters.
  /*static*/ void BarrierSubscribeReplyMessage::handle_message(
      NodeID sender, const BarrierSubscribeReplyMessage &args, const void *data,
      size_t datalen, TimeLimit work_until)
  {
    log_barrier.info("received barrier subscribe reply: " IDFMT " wm=%d sv=%llu",
                     args.barrier_id, args.wm, (unsigned long long)args.set_ver);

    ID id(args.barrier_id);
    id.barrier_generation() = args.wm;
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    if(!poison_payload_ok(datalen, args.num_poisoned, /*trailing=*/0)) {
      log_barrier.fatal() << "malformed barrier subscribe reply payload: " << b
                          << " bytes=" << datalen << " npois=" << args.num_poisoned;
      std::abort();
    }
    const EventImpl::gen_t *poison =
        (args.num_poisoned > 0) ? static_cast<const EventImpl::gen_t *>(data) : nullptr;

    impl->handle_remote_subscribe_reply(args.wm, args.set_ver, poison, args.num_poisoned,
                                        work_until);
  }

  /*static*/ void
  BarrierSubscribeReplyMessage::send_request(NodeID target, ID::IDType barrier_id,
                                             EventImpl::gen_t wm, uint64_t set_ver,
                                             const std::vector<EventImpl::gen_t> &poison)
  {
    const size_t bytes = poison.size() * sizeof(EventImpl::gen_t);
    ActiveMessage<BarrierSubscribeReplyMessage> amsg(target, bytes);
    amsg->barrier_id = barrier_id;
    amsg->wm = wm;
    amsg->set_ver = set_ver;
    amsg->num_poisoned = static_cast<uint32_t>(poison.size());
    if(bytes > 0) {
      amsg.add_payload(poison.data(), bytes);
    }
    amsg.commit();
  }

  // NOTE: no handle_inline (D10) - this takes 'mutex'.  It needs no TimeLimit:
  //  a departure intent moves no counts and no watermark, so it can neither
  //  complete a generation nor wake a waiter.  It cannot even change what the
  //  owner will publish next, because the shrink is not decided here - it is
  //  decided by the cost test at the next trigger.
  /*static*/ void BarrierDepartMessage::handle_message(NodeID sender,
                                                       const BarrierDepartMessage &args,
                                                       const void *data, size_t datalen)
  {
    ID id(args.barrier_id);
    Barrier b = id.convert<Barrier>();
    BarrierImpl *impl = get_runtime()->get_barrier_impl(b);

    impl->handle_remote_depart(args.departing);
  }

  /*static*/ void BarrierDepartMessage::send_request(NodeID target, ID::IDType barrier_id,
                                                     NodeID departing)
  {
    ActiveMessage<BarrierDepartMessage> amsg(target);
    amsg->barrier_id = barrier_id;
    amsg->departing = departing;
    amsg.commit();
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class BarrierImpl
  //

  BarrierImpl::BarrierImpl(void)
    : external_waiter_condvar(external_waiter_mutex)
  {
    remote_subscribe_gens.clear();
    // NOTE on the merge from main: main initialises 'remote_trigger_gens' and
    //  'broadcast_radix' here.  Neither is a member any more.  The fixed
    //  broadcast radix was replaced by the arrival plan (which reads
    //  'barrier_plan_radix' where it is used, not at construction), and
    //  'remote_trigger_gens' moved into LegacyReductionState, which is
    //  allocated on demand and so has nothing to clear up front.
  }

  // THE GENERATION RECORDS ARE OWNED BY THIS MAP, and three places have to
  //  give them back: the trigger drain and the watermark publication free the
  //  ones they pass (they erase as they go), and the two below free whatever
  //  is LEFT.  What is left is not hypothetical - a node that is not a
  //  subscriber frees nothing until it learns a watermark, which is the whole
  //  reason B01's reclaim pull exists, so a barrier torn down while such a
  //  node holds a backlog reaches here with the backlog intact.
  //
  // TWO HONEST NOTES, both from a hostile read of this change.
  //
  //  THE COPY IN init() CANNOT RUN TODAY.  init() is reached only from
  //  DefaultElementConstructor::construct on freshly constructed storage;
  //  DynamicTableFreeList::alloc_entry does not call it, free_entry is never
  //  called for barriers anywhere, and destroy_barrier says so in terms
  //  ("NOTHING IS RECYCLED YET").  So that loop iterates zero times, and
  //  calling it a correctness fix overstates it: it is the correct thing for
  //  the day recycling lands and provably a no-op until then.  WHOEVER LANDS
  //  RECYCLING MUST ALSO GIVE init() THE LOCK - it takes none at all, and these
  //  records are reached under 'mutex' by every *_locked method, every inbound
  //  handler and show_event_waiters.
  //
  //  A GENERATION MAY STILL HOLD LOCAL WAITERS HERE.  Nothing drains
  //  'local_waiters' at shutdown, so at table teardown this deletes records
  //  with a non-empty list.  IntrusiveList's destructor asserts the list is
  //  empty under DEBUG_REALM_LISTS, which is commented out today - so the
  //  waiters are silently dropped, exactly as they were when the whole record
  //  leaked.  A build that enables that macro will assert here.  Waking those
  //  waiters would be wrong (the runtime is going away), so the right fix is
  //  for shutdown to account for them, not for this destructor to.
  BarrierImpl::~BarrierImpl(void)
  {
    dump_counters("destroyed");
    for(std::map<gen_t, Generation *>::iterator it = generations.begin();
        it != generations.end(); ++it) {
      delete it->second;
    }
    generations.clear();
    delete[] poisoned_generations;
  }

  bool BarrierImpl::BarrierCounters::any(void) const
  {
    return (departs_sent | leave_rejoin_cycles | churn_backoffs | subscribe_fan_in |
            departs_received | shrinks_applied | shrinks_declined | nodes_removed |
            flush_episodes | flush_report_bytes | plan_rebuilds | plan_rebuilds_declined |
            gathering_declared | identical_plans_skipped | plan_reactivations |
            bypass_retirements | handle_gates_released | plans_parked |
            parked_plans_applied | dead_plans_discarded | retro_flushes_sent |
            stale_edge_forwards | report_edges_pinned | pin_conflicts_avoided |
            gap_pulls | reports_received | notifies_received | reports_gated |
            ts_arrivals_received | owner_valve_flushes | reclaim_pulls |
            late_arrivals_dropped | gathering_failed_retirements | slack_valve_flushes |
            slack_install_flushes | step_retirements |
            // round 9 found five counters that never reached this expression,
            //  so a barrier whose ONLY activity they recorded reported itself
            //  as untouched and dump_counters stayed silent about it.  Every
            //  counter added from here on belongs in both this list and
            //  dump_counters below; there is no counter worth keeping that is
            //  not worth reporting.
            over_predict_declines | reloc_arrivals_received | transient_nonpositive |
            unheld_raises_reported | floor_pulls | backoff_forgotten |
            stale_evidence_discarded) != 0;
  }

  // IMPLEMENTATION_PLAN section 5 - the counters' way out.  Everything in
  //  BarrierCounters is written under 'mutex' beside the state it describes and
  //  nothing branches on any of it, so without this it would be write-only.
  //  One line, at 'info' level, for any barrier with remote traffic (the
  //  reports/notifies fast-path counters make every remotely-used barrier
  //  report); a purely local barrier is silent.
  void BarrierImpl::dump_counters(const char *why) const
  {
    if(!counters.any()) {
      return;
    }
    log_barrier.info() << "barrier counters (" << why << "): " << me
                       << " departs_sent=" << counters.departs_sent
                       << " leave_rejoin=" << counters.leave_rejoin_cycles
                       << " churn_backoffs=" << counters.churn_backoffs
                       << " depart_K=" << depart_K
                       << " subscribe_fan_in=" << counters.subscribe_fan_in
                       << " departs_received=" << counters.departs_received
                       << " shrinks_applied=" << counters.shrinks_applied
                       << " shrinks_declined=" << counters.shrinks_declined
                       << " nodes_removed=" << counters.nodes_removed
                       << " flush_episodes=" << counters.flush_episodes
                       << " flush_report_bytes=" << counters.flush_report_bytes
                       << " flush_report_bytes_max=" << counters.flush_report_bytes_max
                       << " plan_rebuilds=" << counters.plan_rebuilds
                       << " plan_rebuilds_declined=" << counters.plan_rebuilds_declined
                       << " gathering_declared=" << counters.gathering_declared
                       << " identical_plans_skipped=" << counters.identical_plans_skipped
                       << " plan_reactivations=" << counters.plan_reactivations
                       << " handle_gates_released=" << counters.handle_gates_released
                       << " bypass_retirements=" << counters.bypass_retirements
                       << " agg_peak_entries=" << counters.agg_peak_entries
                       << " plans_parked=" << counters.plans_parked
                       << " parked_plans_applied=" << counters.parked_plans_applied
                       << " dead_plans_discarded=" << counters.dead_plans_discarded
                       << " retro_flushes_sent=" << counters.retro_flushes_sent
                       << " stale_edge_forwards=" << counters.stale_edge_forwards
                       << " report_edges_pinned=" << counters.report_edges_pinned
                       << " pin_conflicts_avoided=" << counters.pin_conflicts_avoided
                       << " gap_pulls=" << counters.gap_pulls
                       << " reports_received=" << counters.reports_received
                       << " notifies_received=" << counters.notifies_received
                       << " reports_gated=" << counters.reports_gated
                       << " ts_arrivals_received=" << counters.ts_arrivals_received
                       << " owner_valve_flushes=" << counters.owner_valve_flushes
                       << " reclaim_pulls=" << counters.reclaim_pulls
                       << " floor_pulls=" << counters.floor_pulls
                       << " backoff_forgotten=" << counters.backoff_forgotten
                       << " over_predict_declines=" << counters.over_predict_declines
                       << " reloc_arrivals_received=" << counters.reloc_arrivals_received
                       << " transient_nonpositive=" << counters.transient_nonpositive
                       << " unheld_raises_reported=" << counters.unheld_raises_reported
                       << " late_arrivals_dropped=" << counters.late_arrivals_dropped
                       << " gathering_failed_retirements="
                       << counters.gathering_failed_retirements
                       << " slack_valve_flushes=" << counters.slack_valve_flushes
                       << " slack_install_flushes=" << counters.slack_install_flushes
                       << " step_retirements=" << counters.step_retirements
                       << " stale_evidence_discarded="
                       << counters.stale_evidence_discarded;
  }

#ifdef DEBUG_REALM
  // THE PLAN-CONTROL COUPLINGS.  Each of these was violated by a real defect;
  //  stating them is what makes the next fix check itself against the last one.
  void BarrierImpl::check_plan_invariants_locked(const char *who) const
  {
    // R5-04(a): a declared gathering generation needs a rebuild armed to answer
    //  it.  enter_flush_locked returns early when the generation is already
    //  flushing, which used to leave the declaration with nothing to act on it.
    if((gather_declared_for != 0) && !plan_rebuild_pending) {
      log_barrier.fatal() << "barrier " << me << ": " << who
                          << "(): gathering declared for gen " << gather_declared_for
                          << " with no rebuild pending";
      abort();
    }
    // R5-04(c)/(d): a declaration names a generation that has NOT triggered.
    //  Once the watermark reaches it, it has either been answered and cleared or
    //  it has leaked to a later, unrelated generation.
    if((gather_declared_for != 0) && (gather_declared_for <= generation.load())) {
      log_barrier.fatal() << "barrier " << me << ": " << who
                          << "(): gathering declared for gen " << gather_declared_for
                          << " but the watermark is already " << generation.load();
      abort();
    }
    // the countdown is loaded from the backoff and only ever decremented
    if(declines_until_gather > gather_backoff) {
      log_barrier.fatal() << "barrier " << me << ": " << who
                          << "(): declines_until_gather " << declines_until_gather
                          << " exceeds gather_backoff " << gather_backoff;
      abort();
    }
  }

  // DEBUG ONLY.  See the declaration: taking 'mutex' here proves NOBODY held
  //  it, and therefore that this caller did not.  Failing to take it proves
  //  nothing (another thread may hold it), so this never fires falsely.
  void BarrierImpl::assert_locked(const char *who) const
  {
    Mutex &m = const_cast<Mutex &>(mutex);
    if(m.trylock()) {
      m.unlock();
      log_barrier.fatal() << "barrier " << me << ": " << who
                          << "() called without holding 'mutex'";
      abort();
    }
  }
#endif

  void BarrierImpl::init(ID _me, unsigned _init_owner)
  {
    // the previous life of this slot is over - say what it did before the
    //  counters are cleared below
    dump_counters("recycled");
    me = _me;
    owner = _init_owner;
    gen_subscribed.store(0);
    first_generation = /*free_generation =*/0;
    // A RECYCLED SLOT MUST NOT INHERIT THE PREVIOUS BARRIER'S RECORDS, and
    //  this is a correctness statement rather than a leak one: a surviving
    //  record carries the old barrier's counts, its flush flag and its
    //  bypassed-arrival map, all keyed by a generation number the new barrier
    //  will reach again.  Nothing freed them here, and the destructor did not
    //  either, so a node holding a backlog when the slot was reused kept it.
    for(std::map<gen_t, Generation *>::iterator git = generations.begin();
        git != generations.end(); ++git) {
      delete git->second;
    }
    generations.clear();
    // decision Q3 - the poison array is per-lifetime.  A stale entry would make
    //  has_triggered() report the NEW barrier's generation poisoned.
    delete[] poisoned_generations;
    poisoned_generations = nullptr;
    num_poisoned_generations.store(0);
    // NOTIFICATION_PROTOCOL: the node's belief about its own membership, and
    //  (on the owner) the published set itself.  Both are per-lifetime: a
    //  surviving 'member == MEMBER_YES' would stop the new barrier ever
    //  subscribing, and a surviving 'sub_set' would multicast the new
    //  barrier's notifications to nodes that never asked.
    member = MEMBER_NO;
    my_set_ver = 0;
    pull_outstanding = false;
    pull_deferred = false;
    sub_set.clear();
    set_ver = 0;
    want_out.clear();
    // rule 8 - the hysteresis state is per-lifetime too.  A surviving idle
    //  counter would make the new barrier's first notification look like K
    //  generations of silence and retire a node that has never been asked for
    //  anything, and a surviving 'depart_outstanding' would suppress the one
    //  request the new barrier is entitled to.  K itself restarts at its
    //  initial value: the churn the previous life observed says nothing about
    //  this one.
    last_consult_wm = 0;
    last_arrive_gen = 0;
    consulted_since_join = false;
    last_depart_wm = 0;
    depart_was_bookkeeping = false;
    rejoin_judge_pending = false;
    depart_K = DEPART_K_INITIAL;
    depart_outstanding = false;
    counters = BarrierCounters();
    next_free = 0;
    remote_subscribe_gens.clear();
    base_arrival_count = 0;
    redop = 0;
    initial_value = 0;
    value_capacity = 0;
    final_values.clear();
    // drops the legacy per-node trigger map and any held triggers left over
    //  from a previous life of this slot
    legacy.reset();
    // the plan record and the epochs are per-lifetime state: a stale parked
    //  plan surviving into the next life of this slot would be installed by the
    //  first invalidation the new barrier ever saw
    cur_plan = ArrivalPlan();
    my_epoch = 0;
    inval_epoch = 0;
    defer_epoch = 0;
    defer_parent = -1;
    std::vector<unsigned char>().swap(deferred_plan_payload);
    // epochs must restart at 1 for the new life of this slot: a node still
    //  holding a plan record from the previous one would otherwise compare the
    //  new epochs against a stale, higher 'my_epoch' and drop them all
    next_epoch = 1;
    plan_rebuild_pending = false;
    // per-lifetime too: a reused slot inheriting the previous user's backoff
    //  starts out refusing to gather, and its plan hashes describe a barrier
    //  that no longer exists
    last_plan_hash = 0;
    prev_plan_hash = 0;
    repeat_plan_hash = 0;
    gather_backoff = 0;
    declines_until_gather = 0;
    conforming_run = 0;
    // the alteration state is per-lifetime too: a stale arrival floor would
    //  make the new barrier's arrivals bypass the tree waiting on an
    //  alteration that belonged to the previous one, and a stale applied-set
    //  would open a gate that has not actually been opened
    ts_floor.clear();
    last_alter_ts = 0;
    alter_floor = 0;
    alter_steps.clear();
    applied_ts.clear();
    held_alters.clear();
    // a node that altered the PREVIOUS life of this slot has no arrival floor
    //  for this one, so it is a legitimate plan member again
    gather_declared_for = 0; // per-lifetime: a stale value retires a plan the
                             //  NEXT barrier on this slot just built
    ts_seen_bypassing.clear();
    ts_bypass_retire_gens.clear(); // per-lifetime: a stale entry retires the
                                   //  next allocation's first plan for this
                                   //  one's reason
    handle_first_gen.clear();
    generation.store_release(0);
  }

  // like strdup, but works on arbitrary byte arrays
  static void *bytedup(const void *data, size_t datalen)
  {
    if(datalen == 0) {
      return 0;
    }
    void *dst = malloc(datalen);
    assert(dst != 0);
    memcpy(dst, data, datalen);
    return dst;
  }

  class DeferredBarrierArrival : public EventWaiter {
  public:
    DeferredBarrierArrival(Barrier _barrier, int _delta, NodeID _sender,
                           const void *_data, size_t _datalen)
      : barrier(_barrier)
      , delta(_delta)
      , sender(_sender)
      , data(bytedup(_data, _datalen))
      , datalen(_datalen)
    {}

    virtual ~DeferredBarrierArrival(void)
    {
      if(data) {
        free(data);
      }
    }

    virtual void event_triggered(bool poisoned, TimeLimit work_until)
    {
      // DECISION Q4 - A POISONED PRECONDITION POISONS THE GENERATION.  The
      //  arrival still happens: withholding it would hang the barrier instead
      //  of poisoning it, and every waiter would then be told nothing at all
      //  rather than told the truth.
      log_barrier.info() << "deferred barrier arrival: " << barrier << " ("
                         << barrier.timestamp << "), delta=" << delta
                         << ", poisoned=" << poisoned;
      BarrierImpl *impl = get_runtime()->get_barrier_impl(barrier);
      impl->adjust_arrival(ID(barrier).barrier_generation(), delta, barrier.timestamp,
                           Event::NO_EVENT, sender, data, datalen, work_until, poisoned);
      // not attached to anything, so delete ourselves when we're done
      delete this;
    }

    virtual void print(std::ostream &os) const
    {
      os << "deferred arrival: barrier=" << barrier << " (" << barrier.timestamp << ")"
         << ", delta=" << delta << " datalen=" << datalen;
    }

    virtual Event get_finish_event(void) const { return barrier; }

  protected:
    Barrier barrier;
    int delta;
    NodeID sender;
    void *data;
    size_t datalen;
  };

  // NOTE: the per-node timestamp-ordering machinery that used to live here
  //  (PerNodeUpdates, with its 'ts <= pn->last_ts' test and its own
  //  "TODO: really need two timestamps to properly order increments") is gone.
  //  It is replaced by the exact-set gate of ARRIVAL_PROTOCOL rule 8: an
  //  arrival names the alteration(s) it depends on, and the owner counts it
  //  only when every one of them IS IN 'applied_ts'.  A "<= the highest
  //  timestamp seen from that node" comparison admits an arrival whose own
  //  alteration has not been applied yet, which is a barrier that triggers too
  //  early - the one failure mode this rule exists to prevent.

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL section 11.1 - the eager-flush report's (node,count) map
  //
  // These are pure byte-level codecs: they touch no barrier state, take no
  //  lock, and are deliberately callable OUTSIDE the critical section so that
  //  decoding an inbound payload does not lengthen an action (section 12).
  //

  namespace {
    // The number of nodes both sides of the multicast codec must agree on.
    NodeID plan_node_count(void) { return Network::max_node_id + 1; }

    // See BarrierReportMessage for the format.  Produces nothing at all for an
    //  empty map: datalen == 0 is what tells the receiver "this report carries
    //  no map", which is NOT the same as "this report says the map is empty".
    //  The distinction matters because maps merge cumulatively and must never
    //  be seen to shrink.
    void encode_flush_map(const std::map<NodeID, int64_t> &counts,
                          std::vector<unsigned char> &out)
    {
      out.clear();

      // D8 / plan section 7.2: the node SET goes through the multicast codec,
      //  which picks the smallest of its eight representations - a contiguous
      //  block of nodes costs one run, not one entry per node.
      MulticastTargetSet nodes;
      for(std::map<NodeID, int64_t>::const_iterator it = counts.begin();
          it != counts.end(); ++it) {
        if(it->second <= 0) {
          continue;
        }
        // std::map iterates in ascending key order, which is exactly the
        //  strictly-increasing order this wants
        if(!nodes.append_increasing_node(it->first)) {
          return;
        }
      }
      if(nodes.empty()) {
        return;
      }

      EncodedMulticastTargets enc =
          EncodedMulticastTargets::encode(nodes, plan_node_count());

      MulticastWire::append_varint(out, enc.bytes());
      const unsigned char *encp = static_cast<const unsigned char *>(enc.data());
      out.insert(out.end(), encp, encp + enc.bytes());

      // the counts, in the set's own (sorted) iteration order - no node id is
      //  repeated on the wire
      for(std::map<NodeID, int64_t>::const_iterator it = counts.begin();
          it != counts.end(); ++it) {
        if(it->second <= 0) {
          continue;
        }
        MulticastWire::append_varint(out, static_cast<uint64_t>(it->second));
      }
    }

    // Rejects anything malformed rather than aborting, and never sizes an
    //  allocation from an unvalidated length: the cardinality comes from the
    //  DECODED set, not from a transmitted count.
    bool decode_flush_map(const void *data, size_t datalen,
                          std::map<NodeID, int64_t> &out)
    {
      out.clear();
      const unsigned char *p = static_cast<const unsigned char *>(data);
      if((p == 0) || (datalen == 0)) {
        return false;
      }

      size_t pos = 0;
      uint64_t set_bytes = 0;
      if(MulticastWire::read_varint(p, datalen, pos, set_bytes) !=
         MulticastDecodeStatus::OK) {
        return false;
      }
      if(set_bytes > (datalen - pos)) {
        return false;
      }

      MulticastTargetSet nodes;
      if(EncodedMulticastTargets::decode(p + pos, static_cast<size_t>(set_bytes),
                                         plan_node_count(),
                                         nodes) != MulticastDecodeStatus::OK) {
        return false;
      }
      pos += static_cast<size_t>(set_bytes);

      for(MulticastTargetSet::const_iterator it = nodes.begin(); it != nodes.end();
          ++it) {
        uint64_t count = 0;
        if(MulticastWire::read_varint(p, datalen, pos, count) !=
           MulticastDecodeStatus::OK) {
          out.clear();
          return false;
        }
        // R4-01: this is a node's cumulative int64 total, NOT a plan quota.  A
        //  count above UINT32_MAX is legal - build_new_plan_locked meets the
        //  same value and simply declines to make it a quota - so only a count
        //  that cannot be an int64 is corrupt.  Applying the quota bound here
        //  aborted the owner on the first eager report carrying such a count.
        // Bounded so that SUMMING one entry per node cannot overflow int64:
        //  build_new_plan_locked adds every entry into 'gathered' BEFORE the
        //  per-entry overflow test, so an unbounded entry is an int64 overflow
        //  inside the function this decoder exists to protect (adversarial
        //  review).  This used to matter doubly, because the per-entry test was
        //  skipped for a node in the membership set; that set is gone, but the
        //  ordering argument stands on its own.
        // R5-03: the bound is DERIVED, not chosen.  A job has at most
        //  2^NODE_FIELD_WIDTH nodes, so reserving that many bits of the int64
        //  leaves this much per node and the sum still fits.  Widening
        //  ID::NODE_FIELD_WIDTH narrows this automatically, which is the
        //  relationship event.h documents.
        if(count > BarrierImpl::MAX_PER_NODE_ARRIVALS) {
          out.clear();
          return false;
        }
        out.insert(out.end(), std::make_pair(*it, static_cast<int64_t>(count)));
      }

      // trailing bytes are malformed, not merely generous
      if(pos != datalen) {
        out.clear();
        return false;
      }
      return true;
    }
  } // namespace

  ////////////////////////////////////////////////////////////////////////
  //
  // scalable arrival helpers - ALL of these require 'mutex'
  //

  BarrierImpl::Generation *BarrierImpl::get_generation_locked(gen_t gen)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    std::map<gen_t, Generation *>::iterator it = generations.find(gen);
    if(it != generations.end()) {
      return it->second;
    }
    Generation *g = new Generation;
    generations[gen] = g;
    log_barrier.info() << "added tracker for barrier " << me << ", generation " << gen;
    return g;
  }

  // (rule 1's steady-state test now lives inline in should_report_locked() -
  //  see QUOTA-GATED FORWARDING below)

  // ARRIVAL_PROTOCOL section 8.1: the parent is STORED in the plan record, not
  //  derived by searching for whoever lists us as a child.  A node outside the
  //  plan has no parent, so its reports go straight to the owner (rule 3).
  NodeID BarrierImpl::report_target_locked(void) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(cur_plan.inplan && (cur_plan.parent != static_cast<NodeID>(-1))) {
      return cur_plan.parent;
    }
    return owner;
  }

  // Has the plan this node holds been RETIRED, with no replacement having
  //  arrived yet?  my_epoch == 0 means "no plan has ever been installed here",
  //  which cur_plan.inplan already reports, so it is excluded.
  //
  // This is the same self-clearing shape as rule 5's deferral guard: applying a
  //  new plan raises my_epoch above inval_epoch, and nothing else has to
  //  remember that a switch happened.
  bool BarrierImpl::plan_retired_locked(void) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    return (my_epoch != 0) && (inval_epoch >= my_epoch);
  }

  // Is this node reporting EAGERLY for 'g' rather than aggregating?  The three
  //  cases below are the same three that make should_report_locked() true
  //  without consulting the plan, and they are also exactly the cases in which
  //  a report carries the (node,count) map of section 11.1: a node that is not
  //  aggregating is a node whose plan does not describe reality, and the map is
  //  how the owner learns what reality is.
  bool BarrierImpl::flush_mode_locked(gen_t gen, const Generation &g) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // eager-flush mode: every arrival reports immediately (rules 2, 3 and 4).
    //  This is also what carries rule 2 past the moment of over-arrival - once
    //  the flag is on, this node never goes back to aggregating for this
    //  generation, which is why there is no 'local_total > quota' test here.
    //  BarrierArrive's RecvReport guard is exactly 'flushing \/ PlanSatisfied'.
    if(g.flushing) {
      return true;
    }
    // rule 3 / MEMBERSHIP (section 3): a node outside the plan has no
    //  completion condition it could ever satisfy, so it is permanently in
    //  eager-flush mode and speaks at once.  BarrierArrive's RecvReport writes this
    //  as 'flushing \/ PlanSatisfied' rather than naming it, because in the
    //  model every un-planned node has already been invalidated and so has
    //  'flushing' set; here the state is reachable before any plan exists at
    //  all, and holding would strand the arrival.
    if(!cur_plan.inplan) {
      return true;
    }
    // A node whose plan has been RETIRED but not yet replaced is in exactly the
    //  same position as rule 3's outsider: the completion condition its record
    //  describes belongs to a tree that no longer exists, so waiting on it is
    //  the silence this protocol exists to prevent.
    //
    // BarrierArrive's RecvInvalidate covers this by setting flushing[n][g] for
    //  every untriggered g the node HAS STATE ON (SubtreeKnown > 0, :452-456)
    //  and making the node an OUTSIDER (inplan = FALSE, :464-467), so its
    //  later arrivals fire case 3 natively; nothing clears the flag again
    //  before the trigger (RecvNewPlan leaves 'flushing' UNCHANGED at
    //  :510-514).
    //
    // Here the outsider transition is DERIVED rather than stored - retiring
    //  the record would lose the old child list, which step 2 of the
    //  invalidation still needs - and the deviation signal is kept alive by:
    //
    //   * this test, which covers the window between the invalidation and the
    //     replacement (and IS self-clearing - installing a plan raises
    //     'my_epoch' above 'inval_epoch');
    //   * 'saw_direct' below, which makes the deviation signal travel THROUGH a
    //     below-quota relay rather than being swallowed by it;
    //   * the retroactive case-3 flush (handle_remote_invalidate step 5),
    //     which signals the owner for arrivals made BEFORE the invalidation
    //     that this test can no longer speak for; and
    //   * the owner's flush of every straddling generation when it installs a
    //     new plan (build_new_plan_locked step 5), which reaches them across
    //     the NEW tree.
    if(plan_retired_locked()) {
      return true;
    }
    // RULE 3, PROPAGATED.  A 'direct' passing through says "the plan does not
    //  describe reality for this generation", and it says it about the path as
    //  much as about the node that raised it.  Without this the flag rides on a
    //  report that a below-quota relay never sends: the signal dies one hop
    //  above the deviation and the owner never learns it has to flush.  That is
    //  the silence BarrierArrive avoids by keeping 'flushing' set forever after an
    //  invalidation, and it is the reason this is a mode and not just a flag to
    //  be copied onto the next outgoing report.
    if(g.saw_direct) {
      return true;
    }
    // RULE 8.3 - this node has issued an alteration covering 'gen', so its own
    //  arrivals BYPASS the tree (rule 8.1) and never reach 'local_total'.  Its
    //  quota is therefore unreachable, and a relay waiting on an unreachable
    //  quota goes silent and strands its children - a caught mutation
    //  (deadlock).  Like plan_retired_locked() above, this is derived rather
    //  than flagged, because the flag would have to be set on generations this
    //  node has no record for yet.
    if(ts_floor_locked(gen) != 0) {
      return true;
    }
    return false;
  }

  // The forwarding decision of action A step 5 and action R step 6.
  bool BarrierImpl::should_report_locked(gen_t gen, const Generation &g) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // the owner has no parent - its subtree total is the answer, not a report
    if(owner == Network::my_node_id) {
      return false;
    }
    // nothing we know that we have not already passed on
    if(!g.holding()) {
      return false;
    }
    // rules 2, 3, 4, 6 and 8 - not aggregating, so speak at once
    if(flush_mode_locked(gen, g)) {
      return true;
    }
    // rule 1 / ARRIVAL_PROTOCOL section 13 - QUOTA-GATED FORWARDING.  In
    //  planned mode a node speaks exactly ONCE per steady generation: when its
    //  cumulative subtree total reaches the plan's subtree quota.  The gate is
    //  >= and never = (MCGateJump: a cumulative REPLACE can jump PAST the
    //  quota in one accepted report).  An earlier design gated on the LOCAL
    //  quota only, which made the owner's fan-in ~N-1 messages per generation
    //  under synchronized arrivals (SCALE_TEST_PLAN.md section 7); gating on
    //  the subtree is safe ONLY because of the valves - the owner's receipt
    //  tests and switch audit, the install re-fan, and the stale-edge signal -
    //  each certified by a scenario that deadlocks without it (the gate
    //  battery suite).  Do not strengthen or weaken this test without re-running
    //  battery.py.
    return cur_plan.inplan && (g.subtree_known() >= cur_plan.subtree_quota);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL rules 8 and 9 - alter_arrival_count.  ALL of these
  //  require 'mutex'.
  //

  // The model's myTs[n][g], stored as a step function because alterations are
  //  PERSISTENT: the entry installed at generation k covers k and everything
  //  after it, until a later alteration installs a new one.
  Barrier::timestamp_t BarrierImpl::ts_floor_locked(gen_t gen) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(ts_floor.empty()) {
      return 0;
    }
    // the greatest entry with key <= gen
    std::map<gen_t, Barrier::timestamp_t>::const_iterator it = ts_floor.upper_bound(gen);
    if(it == ts_floor.begin()) {
      return 0;
    }
    --it;
    return it->second;
  }

  // OWNER ONLY.  expected(gen) - the arrival count this generation is waiting
  //  for, with every alteration that applies to it folded in.  PERSISTENCE
  //  (D5) is exactly the "key <= gen" here: an alteration issued for an earlier
  //  generation still counts for this one.
  int64_t BarrierImpl::expected_locked(gen_t gen) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    int64_t total = static_cast<int64_t>(base_arrival_count) + alter_floor;
    for(std::map<gen_t, int64_t>::const_iterator it = alter_steps.begin();
        (it != alter_steps.end()) && (it->first <= gen); ++it) {
      total += it->second;
    }
    return total;
  }

  int64_t BarrierImpl::max_expected_locked(gen_t *at) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    int64_t total = static_cast<int64_t>(base_arrival_count) + alter_floor;
    int64_t peak = total;
    if(at != 0) {
      *at = 0;
    }
    // the peak is the running maximum, NOT the total after the last step: a
    //  cancelling negative step later in the map brings the count back down,
    //  so a raise that breaks the limit and is then cancelled still broke it.
    for(std::map<gen_t, int64_t>::const_iterator it = alter_steps.begin();
        it != alter_steps.end(); ++it) {
      total += it->second;
      if(total > peak) {
        peak = total;
        if(at != 0) {
          *at = it->first;
        }
      }
    }
    return peak;
  }

  // OWNER ONLY.  EXACT SET MEMBERSHIP, and deliberately not a comparison
  //  against the highest timestamp applied for the sending node: alterations
  //  can be applied out of order, and a "<=" gate would count an arrival whose
  //  own alteration is still in flight.
  bool BarrierImpl::ts_gate_open_locked(const Generation::TsKey &gate) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if((gate.ts != 0) && (applied_ts.count(gate.ts) == 0)) {
      return false;
    }
    if((gate.local_ts != 0) && (applied_ts.count(gate.local_ts) == 0)) {
      return false;
    }
    return true;
  }

  // D7 - ONE NODE'S ARRIVALS FOR ONE GENERATION HAVE A CEILING, and this is
  //  where a per-node total grows past it.  The bound is derived so that the
  //  owner's sum of one count per node still fits in a signed 64-bit integer
  //  (at most 2^NODE_FIELD_WIDTH nodes, this much each); past it that sum can
  //  overflow, and an overflowed total is compared against 'expected' to
  //  decide whether a generation triggers.
  //
  // IT USED TO BE CHECKED IN ONE PLACE ONLY - where a flush map is decoded -
  //  so a count that never travelled in a flush map was never looked at.  The
  //  owner's own arrivals and the bypass path are both like that, and event.h
  //  promised "a fatal error naming the limit" for all of them.
  void BarrierImpl::check_node_ceiling_locked(NodeID who, int64_t total, gen_t gen,
                                              const char *path) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(total >= 0 && static_cast<uint64_t>(total) <= BarrierImpl::MAX_PER_NODE_ARRIVALS) {
      return;
    }
    log_barrier.fatal() << "barrier arrivals for one node exceed the maximum: " << me
                        << "/" << gen << " node=" << who << " total=" << total
                        << " max=" << BarrierImpl::MAX_PER_NODE_ARRIVALS << " (" << path
                        << ") - see arrive() in event.h";
    abort();
  }

  // R8-05: THE CHECK IS ON THE LAST GENERATION OF THE SLICE, not the first.
  //  Every caller copies 'count' generations starting at 'rel_gen', so the
  //  last byte touched is at (rel_gen - 1 + count) * sizeof_lhs.  Checking
  //  only 'rel_gen' passed whenever ANY EARLIER generation had carried a
  //  value, and the copy then ran past the end for the generation that had
  //  none - a heap-buffer-overflow under ASAN instead of the diagnostic this
  //  fatal exists to print.  The diagnostic fired only when the barrier had
  //  never seen a value at all.
  const char *BarrierImpl::final_values_base_locked(int rel_gen, int count) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const size_t need = static_cast<size_t>(rel_gen - 1 + count) *
                        static_cast<size_t>((redop != 0) ? redop->sizeof_lhs : 0);
    if((redop != 0) && (count > 0) && (final_values.size() >= need)) {
      return final_values.data();
    }
    log_barrier.fatal() << "barrier reduction generation has no value to publish: " << me
                        << " rel_gen=" << rel_gen << " count=" << count
                        << " need=" << need << " values=" << final_values.size()
                        << " bytes - no arrival for it carried a reduction value.  On a"
                        << " reduction barrier EVERY arrival carries a value; pass the"
                        << " reduction's identity for one that contributes nothing."
                        << "  See arrive() in event.h";
    abort();
  }

  // D7's POOL FORM.  'reloc_total' holds arrivals issued by SEVERAL nodes, so
  //  the per-node ceiling does not apply to it - the same reason a child's
  //  subtree report is exempt (see MAX_PER_NODE_ARRIVALS).  But it still needs
  //  a bound, and the previous attempt at one was DEAD CODE: it checked a
  //  SINGLE delta, which is an 'int' and so at most 2^31, against a ceiling of
  //  2^46.  It could never fire, and its presence implied a check that was not
  //  there (adversarial review).
  //
  //  The ceiling is sized so the sum over EVERY node fits in an int64
  //  (barrier_impl.h), so the honest bound on a pool holding up to 'num_nodes'
  //  shares is num_nodes * MAX_PER_NODE_ARRIVALS.  Written as a division so
  //  the product itself cannot overflow.
  //
  //  WHAT THIS DOES NOT CATCH, stated rather than implied: a SINGLE node
  //  relocating more than its own share.  A relocating node forwards before
  //  taking the lock and never accumulates a per-generation total of its own,
  //  so neither side holds the per-issuer count that would be needed.  event.h
  //  already says D7 detection is best-effort; this is one of the cases it
  //  cannot see, and closing it needs per-issuer attribution - new state, and
  //  so the model first.
  void BarrierImpl::check_pool_ceiling_locked(const Generation &g, gen_t gen) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const int64_t acc = g.accounted();
    const uint64_t nodes = static_cast<uint64_t>(Network::max_node_id) + 1;
    if((acc >= 0) &&
       ((static_cast<uint64_t>(acc) / nodes) <= BarrierImpl::MAX_PER_NODE_ARRIVALS)) {
      return;
    }
    log_barrier.fatal() << "barrier arrival pool over the ceiling: " << me << "/" << gen
                        << " accounted=" << acc << " nodes=" << nodes
                        << " max_per_node=" << BarrierImpl::MAX_PER_NODE_ARRIVALS
                        << " - more arrivals were issued than any legal program can"
                        << " make; see arrive() in event.h";
    abort();
  }

  // OWNER ONLY.  'count' arrivals have been accounted for.  On the scalable
  //  path they count UP into the generation's bypassed-arrival total (D4); on
  //  the legacy path they count DOWN into 'unguarded_delta', which is that
  //  path's convention and stays there.
  void BarrierImpl::credit_arrivals_locked(Generation &g, int64_t count) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(redop_id != 0) {
      g.unguarded_delta -= count; // 64-bit throughout
    } else {
      g.ts_acc += count;
    }
  }

  // OWNER ONLY - action TS.  One bypass stream per (sender, gate), cumulative
  //  and replace-if-higher exactly like child_acc (rule 7): a value that does
  //  not strictly exceed what we hold is stale and is dropped.
  void BarrierImpl::apply_ts_arrival_locked(NodeID from, gen_t gen, Generation &g,
                                            const Generation::TsKey &gate, int64_t val)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    Generation::TsStreamKey key;
    key.from = from;
    key.gate = gate;

    Generation::TsStream &st = g.ts_streams[key];
    if(val <= st.seen) {
      log_barrier.info() << "dropping stale barrier ts arrival: " << me
                         << " from=" << from << " val=" << val << " have=" << st.seen;
      return;
    }
    // D7: 'val' is this sender's cumulative count for this generation, so it
    //  is a per-node total and the ceiling applies to it directly.
    check_node_ceiling_locked(from, val, gen, "bypassed (ts) arrivals");
    const int64_t added = val - st.seen;
    st.seen = val;

    if(st.counted) {
      credit_arrivals_locked(g, added);
      return;
    }
    // THE GATE (rule 8.2): the owner may not count a timestamped arrival until
    //  every alteration it witnessed has been applied.  Until then the stream
    //  simply sits here - the model expresses this as RecvTsDirect being
    //  DISABLED, which is why it needs no message ordering at all.
    if(!ts_gate_open_locked(gate)) {
      log_barrier.info() << "parking barrier ts arrival: " << me << " from=" << from
                         << " val=" << val << " ts=" << gate.ts
                         << " local_ts=" << gate.local_ts;
      return;
    }
    st.counted = true;
    credit_arrivals_locked(g, st.seen);
  }

  // OWNER ONLY.  An alteration has just been applied, so every stream that was
  //  parked behind it may now be counted.  Fusing this with the application of
  //  the alteration is a legal refinement: the model expresses it as
  //  RecvTsDirect becoming ENABLED, and merging an enabling action with the
  //  action it enables never exposes a state the model does not have.
  void BarrierImpl::open_ts_gates_locked(Barrier::timestamp_t ts, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const gen_t watermark = generation.load();
    for(std::map<gen_t, Generation *>::iterator it = generations.begin();
        it != generations.end(); ++it) {
      if(it->first <= watermark) {
        continue;
      }
      Generation &g = *(it->second);
      for(std::map<Generation::TsStreamKey, Generation::TsStream>::iterator sit =
              g.ts_streams.begin();
          sit != g.ts_streams.end(); ++sit) {
        if(sit->second.counted) {
          continue;
        }
        // only a stream this timestamp is part of can have been unblocked
        if((sit->first.gate.ts != ts) && (sit->first.gate.local_ts != ts)) {
          continue;
        }
        if(!ts_gate_open_locked(sit->first.gate)) {
          continue;
        }
        sit->second.counted = true;
        credit_arrivals_locked(g, sit->second.seen);

        // R11-01 - THE SLACK HAS TO BE RE-WEIGHED HERE, AND THIS IS A HANG.
        //
        //  Every bypassed arrival is weighed against the plan's slack WHEN IT
        //  IS RECEIVED (check_bypass_slack_locked).  An arrival whose gate is
        //  still shut has not been counted yet, so that check passes on it -
        //  and this is the line that counts it, which did not check again.
        //
        //  Until M-30 that was covered by accident: applying ANY alteration
        //  retired the live plan, and a retired plan makes everything eager.
        //  M-30 retires only when the alteration's generation is the one about
        //  to open, and deliberately not at all when the step nets to zero (a
        //  +k and a -k naming the same generation leave the count unchanged, so
        //  the plan still fits).  With a net-zero step, nothing looks: the
        //  bypassed total grows past the slack, the tree can no longer reach
        //  its predicted total, every tree node sits at or below quota, and the
        //  relay waiting on the bypassing node's share waits FOR EVER.
        //
        //  Found in round 11 on a 5-rank program with one message delayed.
        //
        //  THE MODEL AGREES, BUT NOT FROM THIS TREE, and the citation is marked
        //  rather than dropped.  A round-11 review reported that adding only
        //  M-30 to BarrierArrive.tla is clean over 5,049,818 states, that
        //  adding the way this function counts a waiting arrival as well
        //  violates NextCanTrigger, and that adding this check makes it clean
        //  again over 5,703,293.  Two caveats a later reader needs: the spec
        //  edit that produces it is in that review's artifacts and NOT in
        //  tla/barrier, so the run cannot be reproduced from this repository;
        //  and both figures were read before battery.py's states_of() was
        //  corrected, so they are almost certainly GENERATED state counts
        //  rather than distinct ones (round 11, G11-09).  What carries this
        //  change in tree is the deterministic unit test named below.
        //
        //  HERE RATHER THAN AT THE CALL SITE, and the cost is why.  A loop over
        //  every open generation after each alteration is O(K) per alteration
        //  on a barrier holding K of them, which round 11 measured as 1.8x
        //  slower than doing nothing.  A generation's slack can only have
        //  changed if its bypassed total just changed, which is exactly this
        //  branch - so the check is paid once per stream actually unblocked.
        //
        //  check_bypass_slack_locked needs no 'did we retire' guard: it
        //  already returns immediately when the plan is retired or not
        //  installed, which is every case where there is nothing to protect.
        //
        //  ONE BEHAVIOURAL DIFFERENCE FROM THE BASELINE, recorded because the
        //  diff that added this did not mention it (hostile review).  This can
        //  reach enter_flush_locked, which at the owner arms
        //  'plan_rebuild_pending' - and apply_alter_locked runs BEFORE the
        //  check_triggers_locked in the same critical section, so an alteration
        //  that unblocks a parked stream can now arm the gather for the trigger
        //  that follows it, where before it could not.  The gather still
        //  requires flush_mode_locked for the generation it drains, so in the
        //  common case nothing changes; the observable in some interleavings is
        //  one extra partial-evidence decline and gathering declaration.  No
        //  iterator is invalidated: at the owner should_report_locked returns
        //  false unconditionally, so record_report_locked never runs and nothing
        //  inserts into or erases from 'generations' or 'ts_streams'.
        check_bypass_slack_locked(it->first, g, sends);
      }
    }
  }

  // OWNER ONLY - ARRIVAL_PROTOCOL rule 9, "a negative alteration ... invalidates
  //  the current arrival plan", applied here to alterations OF EITHER SIGN.
  //
  // Rule 9 states the negative case, whose plan defect is an unreachable quota.
  //  A POSITIVE alteration produces the same defect by a different route, and
  //  it is the one rule 8.3 is about: the altering node's arrivals now BYPASS
  //  the tree, so its 'local_total' stops growing and the quota the plan gave
  //  it can never be met.  Rule 8.3 keeps that node reporting for its own
  //  children, but nothing in it helps the node's PARENT, which is holding its
  //  whole subtree back on rule 1's child-wait ("every predicted child has
  //  reported at least once").  A leaf that alters strands its parent exactly
  //  as an unreachable quota strands a relay's children.  BarrierArrive does not
  //  see this because MCAlter's altering node reports to the owner, which never
  //  waits on a child - so this is a case the model does not cover rather than
  //  one it rules out.
  //
  // Retiring the plan is the protocol's own answer to "the plan is wrong", it
  //  is rule 6's verified machinery, and it covers the generations this node
  //  has no record for yet - which a per-generation flush cannot.  The cost is
  //  that a barrier altered every generation never settles into a plan and
  //  stays on the eager path; that is today's behaviour for every barrier, and
  //  it is the safe direction.
  void BarrierImpl::retire_plan_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // nothing has ever been distributed, so there is nothing to retire
    if(my_epoch == 0) {
      return;
    }
    // already retired and waiting for a replacement
    if(inval_epoch >= my_epoch) {
      return;
    }

    // RULE 6, FORWARD BEFORE FORGETTING: the targets come from the CURRENT
    //  child list and are resolved into 'sends' inside this section (S3).
    sends.fwd_inval_epoch = my_epoch;
    sends.inval_to.insert(sends.inval_to.end(), cur_plan.kids.begin(),
                          cur_plan.kids.end());
    inval_epoch = my_epoch;
    plan_rebuild_pending = true;
    // R11-05 - A DEFERRED BYPASS RETIREMENT DOES *NOT* DIE WITH THE PLAN, and
    //  the first version of this cleared it right here.  The reasoning was that
    //  "a plan built after a node started bypassing was built from evidence that
    //  already reflects it, so it gives that node no tree share and there is
    //  nothing left to retire".  That is true of the RECEIPT-time retirement
    //  this replaces and FALSE of a deferred one: between the receipt and the
    //  generation it names the node arrives THROUGH THE TREE - which is the
    //  whole premise of the deferral - so a plan rebuilt in that interval does
    //  give it a share and is wrong there.  And because 'ts_seen_bypassing'
    //  already held the node, no replacement could ever be armed, so the
    //  protection was lost for good.  Found by a hostile read; the invariant is
    //  on 'ts_bypass_retire_gens'.

    log_barrier.info() << "retiring barrier plan: " << me << " epoch=" << my_epoch;
  }

  // OWNER ONLY - action RA, ARRIVAL_PROTOCOL rules 8 and 9.
  //
  // The alteration is PERSISTENT: it lands as a STEP in 'alter_steps', so it
  //  raises (or lowers) expected(g) for the generation it names and for every
  //  generation after it.  Nothing here is per-generation, which is precisely
  //  the bug this replaces.
  void BarrierImpl::apply_alter_locked(gen_t alter_gen, int delta,
                                       Barrier::timestamp_t ts,
                                       Barrier::timestamp_t prev_ts,
                                       Barrier::timestamp_t anc_ts, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();

    // a worklist rather than recursion: applying one may release others.  The
    // ordering test is INSIDE the loop - a released alteration may still be
    // waiting on its other predecessor and has to be re-held, not applied.
    std::vector<HeldAlter> ready;
    {
      HeldAlter ha;
      ha.gen = alter_gen;
      ha.delta = delta;
      ha.ts = ts;
      ha.prev_ts = prev_ts;
      ha.anc_ts = anc_ts;
      ready.push_back(ha);
    }

    while(!ready.empty()) {
      const HeldAlter cur = ready.back();
      ready.pop_back();

      // step 0 - ORDERING ON BOTH AXES.  'prev_ts' is this node's previous
      // alteration; 'anc_ts' is the one its HANDLE came from, possibly issued
      // elsewhere.  Exact membership, because timestamps across nodes do not compare.
      {
        Barrier::timestamp_t needs = 0;
        if((cur.prev_ts != 0) && (applied_ts.count(cur.prev_ts) == 0)) {
          needs = cur.prev_ts;
        } else if((cur.anc_ts != 0) && (applied_ts.count(cur.anc_ts) == 0)) {
          needs = cur.anc_ts;
        }
        if(needs != 0) {
          held_alters.insert(std::make_pair(needs, cur));
          log_barrier.info() << "holding barrier alteration: " << me << "/" << cur.gen
                             << " delta=" << cur.delta << " ts=" << cur.ts
                             << " needs=" << needs;
          continue;
        }
      }

      // an alteration is applied EXACTLY ONCE.  The transport does not
      //  duplicate messages, so this is belt and braces - but a delta applied
      //  twice is a barrier that never triggers, which is expensive to debug.
      //  A timestamp of 0 is not an identity: it means "this alteration opens
      //  no causal branch", which several of them can do independently.
      if((cur.ts != 0) && (applied_ts.count(cur.ts) != 0)) {
        log_barrier.info() << "ignoring duplicate barrier alteration: " << me << "/"
                           << cur.gen << " ts=" << cur.ts;
        continue;
      }

      gen_t apply_gen = cur.gen;
      const gen_t watermark = generation.load();
      if(apply_gen <= watermark) {
        // CONTRACT VIOLATION (event.h:302-306) - and it is FATAL.  The
        //  generation the application named has already triggered, so it
        //  triggered WITHOUT this alteration: "a barrier that triggered too
        //  early".
        //
        // This used to log and carry on, re-basing the delta onto the next
        //  open generation so later counts stayed consistent.  That is the
        //  wrong trade: it keeps a barrier the application has already
        //  corrupted limping along, and whether this alteration or the late
        //  arrival (the ts-arrival handler) reaches the owner first is a race - so
        //  warning on one and continuing on the other makes the failure look intermittent
        //  and sends the author hunting for a race in their own code.  Both sides of that
        //  race now terminate.
        log_barrier.fatal() << "barrier alteration for a triggered generation: " << me
                            << "/" << cur.gen << " delta=" << cur.delta
                            << " watermark=" << watermark
                            << " - the barrier triggered without this alteration; see"
                            << " alter_arrival_count's contract in event.h";
        abort();
      }

      alter_steps[apply_gen] += cur.delta;
      // 0 is the "no causal branch" sentinel and never goes in the applied set:
      //  ts_gate_open_locked() already reads a zero in a gate as "no dependency
      //  here", so an entry for it would mean nothing and would collide with
      //  the next untimestamped alteration.
      if(cur.ts != 0) {
        applied_ts[cur.ts] = apply_gen;
      }

      // R5-11: remember that a COUNT-RAISING alteration landed here, so the
      //  trigger below can tell whether anything ever held it.  Only positive
      //  ones: a negative alteration is itself an arrival and reserves nothing.
      if(cur.delta > 0) {
        get_generation_locked(apply_gen)->raised_by_alteration = true;
      } else if(cur.delta < 0) {
        // R7/Q7-01 - A CHAINED DECREMENT DISCHARGES THE RAISE IT CANCELS.
        //  'prev_ts'/'anc_ts' name the alteration this one is chained to, and
        //  applied_ts says which generation that was for.  A decrement
        //  chained to a raise AT THIS GENERATION has cancelled it, so nothing
        //  is left owing and the unheld-raise check below must not report it.
        //  Only a chained one counts: an unrelated decrement says nothing
        //  about whether some other node's raise is still held.
        const Barrier::timestamp_t chain[2] = {cur.prev_ts, cur.anc_ts};
        for(int i = 0; i < 2; i++) {
          if(chain[i] == 0) {
            continue;
          }
          std::map<Barrier::timestamp_t, gen_t>::const_iterator at =
              applied_ts.find(chain[i]);
          if((at != applied_ts.end()) && (at->second == apply_gen)) {
            get_generation_locked(apply_gen)->raise_cancelled = true;
          }
        }
      }

      // RULE 9 - an arrival count of zero or below is an error.  It is also
      //  what makes 0 a safe "not yet known" sentinel elsewhere.
      //
      // WHERE THIS IS DECIDED, and why it is not decided here for a future
      //  generation.  Alterations are applied in RECEIVE order, so a
      //  decrement naming a later generation than the alteration it cancels
      //  can land first and drive that later generation's count
      //  TRANSIENTLY non-positive.  That transient is not observable:
      //  generations trigger in watermark order, the raise is held open by a
      //  reserved arrival at ITS generation, and the later generation cannot
      //  be reached until the earlier one triggers - by which time the raise
      //  has been applied and the count is right again.  Aborting on it made
      //  the application chain decrements ACROSS generations, which it has no
      //  legal way to do: a timestamp belongs to one generation, so an
      //  advanced handle carries no branch to chain to.
      //
      //  So the fatal lives where a non-positive count is real rather than
      //  transient: at the trigger test (generation_complete_locked), which
      //  has to look anyway, because a count of zero or below makes the
      //  completion test vacuously true and would fire the generation on no
      //  arrivals at all.
      //
      //  The generation about to trigger is different: nothing can come after
      //  it to put the count back, so a non-positive count there is decided
      //  now, with the alteration that did it still in hand to name.
      if(expected_locked(watermark + 1) <= 0) {
        log_barrier.fatal() << "barrier arrival count driven to zero or below: " << me
                            << "/" << apply_gen << " delta=" << cur.delta
                            << " - the next generation to trigger (" << (watermark + 1)
                            << ") now expects " << expected_locked(watermark + 1);
        abort();
      }
      // RULINGS.md N2 - AND NEVER ABOVE UINT32_MAX, UNDER ANY ORDERING.
      //  The companion to the rule above, and deliberately WITHOUT the
      //  transient allowance that follows it.  A count left non-positive at a
      //  future generation is legal while the alteration cancelling it is in
      //  flight, because the client cannot control when its decrement lands.
      //  The upper bound is the opposite case: N2 makes it the client's job to
      //  keep EVERY ordering under the limit, so an ordering that exceeds it is
      //  already an illegal program, whether or not a later step brings the
      //  count back down.  Checking the running peak rather than the final
      //  total is what makes that true - see max_expected_locked.
      //
      //  This is the check that replaces the oversized-exclusion machinery.
      //  With the per-generation total bounded by UINT32_MAX, no single
      //  process's share can exceed it either (over-arrival being illegal), so
      //  no process can ever need a quota that does not fit on the wire.
      {
        gen_t peak_gen = 0;
        const int64_t peak = max_expected_locked(&peak_gen);
        if(peak > static_cast<int64_t>(UINT32_MAX)) {
          log_barrier.fatal()
              << "barrier arrival count driven above UINT32_MAX: " << me << "/"
              << apply_gen << " delta=" << cur.delta << " - generation " << peak_gen
              << " now expects " << peak
              << ", and RULINGS.md N2 makes an expected count above UINT32_MAX"
                 " illegal under ANY ordering of alterations";
          abort();
        }
      }
      // A FUTURE generation left non-positive is reported, not fatal.  It is
      //  very often a real bug, and this is the only place that can still
      //  name the alteration responsible, so say so - but a correct program
      //  reaches this too, and the trigger test is what decides.
      //
      // A RUNNING SUM, not expected_locked() per entry (round 11, G11-03b).
      //  'expected_locked(g)' walks 'alter_steps' from the beginning, so
      //  calling it once per entry of that same map made this scan O(K^2) in
      //  the number of outstanding alterations - and the scan runs on every
      //  alteration, so a program that queues K of them paid O(K^3) in total.
      //  Measured at K = 1024: 1,362 ms, against 17.6 ms for the running sum.
      //  Every entry's value is exactly the previous total plus its own step,
      //  which is what 'expected_locked' computes the long way; the identical
      //  accumulation already appears in max_expected_locked beside it.
      {
        int64_t running = static_cast<int64_t>(base_arrival_count) + alter_floor;
        for(std::map<gen_t, int64_t>::const_iterator it = alter_steps.begin();
            it != alter_steps.end(); ++it) {
          running += it->second;
          if((it->first > (watermark + 1)) && (running <= 0)) {
            counters.transient_nonpositive++;
            log_barrier.info() << "barrier arrival count is non-positive at a future"
                               << " generation: " << me << "/" << it->first
                               << " expected=" << running << " (applied " << apply_gen
                               << " delta=" << cur.delta
                               << ") - legal while an alteration it cancels is still in"
                               << " flight; fatal only if it is still so when that"
                               << " generation comes up";
            break;
          }
        }
      }

      // step 2 - the gate this timestamp was holding shut is now open
      if(cur.ts != 0) {
        open_ts_gates_locked(cur.ts, sends);
      }

      // step 3 - RULE 9.  The plan is now wrong whichever way the count moved
      //  (see retire_plan_locked), so it is retired; the next trigger builds a
      //  replacement out of what the resulting eager reports gather.
      //
      // ... BUT IT IS ONLY WRONG FROM 'apply_gen' ON, AND THAT IS WHERE IT IS
      //  RETIRED (M-30).  'expected(g)' is unchanged for every generation
      //  below the one this alteration names, so the live plan still describes
      //  them exactly; retiring here charged a raise naming generation 1000 a
      //  rebuild at generation 5 AND another at 1000, and the generations in
      //  between - whose arrival pattern never changed - paid eager reports
      //  through the first of them for nothing.  The ruling is that the
      //  carve-out covers the generation the call NAMES and not the one that
      //  happened to be open when it was made, so the repeated-arrival fast
      //  path runs right up to it.
      //
      //  The deferred half is the test in retire_at_count_step_locked, which
      //  runs on the trigger path and is derived from 'alter_steps' rather than
      //  remembered in a flag - so a plan BUILT between here and there is
      //  retired too, and nothing has to survive a rebuild, a decline or a
      //  reset to make it happen.  It has two arms, because one generation's
      //  worth of look-ahead is not enough on its own: a drain that coalesces
      //  several generations into one critical section steps straight over
      //  'apply_gen', so the prune's own report that it absorbed a step is the
      //  backstop.  See the comment there.
      if(apply_gen <= (watermark + 1)) {
        retire_plan_locked(sends);
      }

      if(cur.delta < 0) {
        // RULE 9 - a NEGATIVE alteration also behaves as an ARRIVAL: it reduces
        //  the count still outstanding, which on a count-up accumulator is
        //  exactly what lowering 'expected' does.  ONE effect, applied once -
        //  crediting an arrival as well would count it twice.
        //
        // Eager flush over the affected open generations is what the state and
        //  locking document asks for here.  It overlaps the invalidation above,
        //  which flushes every open generation at each node it reaches, but
        //  rule 4 is idempotent so the overlap costs nothing.
        enter_flush_from_locked(apply_gen, sends);

        // LOWERING THE COUNT (event.h, "LOWERING") needs no arrival on the
        //  returned handle.  It cannot trigger early - 'expected' only moves
        //  DOWN, so any generation it completes has already accounted for the
        //  lowered count - and all three callers run check_triggers_locked in
        //  this same critical section (every caller does), which is the only
        //  thing that moves the watermark.
      }

      log_barrier.info() << "applied barrier alteration: " << me << "/" << apply_gen
                         << " delta=" << cur.delta << " ts=" << cur.ts
                         << " expected=" << expected_locked(apply_gen);

      // step 3 - release anything that was waiting for THIS alteration
      std::pair<std::multimap<Barrier::timestamp_t, HeldAlter>::iterator,
                std::multimap<Barrier::timestamp_t, HeldAlter>::iterator>
          range = held_alters.equal_range(cur.ts);
      for(std::multimap<Barrier::timestamp_t, HeldAlter>::iterator it = range.first;
          it != range.second; ++it) {
        ready.push_back(it->second);
      }
      held_alters.erase(range.first, range.second);
    }
  }

  // ARRIVAL_PROTOCOL section 8.8 - retained state must be reclaimable.
  //
  // 'alter_steps' entries at or below the watermark can never be un-applied, so
  //  they fold into the floor.  'ts_floor' answers "the greatest entry with key
  //  <= gen" and arrivals only ever happen above the watermark, so every
  //  breakpoint strictly below the greatest one that is <= watermark + 1 is
  //  unreachable.
  //
  // NOT pruned here: 'applied_ts'.  Dropping an entry would make an alteration
  //  chained behind it (BarrierAlterMessage::prev_ts) wait forever, so it needs
  //  a companion "already pruned, therefore applied" test to be safe.  What is
  //  retained is one entry per alteration ever issued on this barrier, which
  //  tla/STATE_AND_LOCKING.md section 7.3 already calls the residual of this
  //  design; shrinking it to one entry per altering node is deferred.
  // R2-04 / M-30 - retire the live plan when the NEXT generation is where an
  //  alteration takes effect.  Called on the trigger path, after the watermark
  //  has moved, so 'generation.load() + 1' is the generation about to open.
  BarrierImpl::gen_t BarrierImpl::retire_at_count_step_locked(gen_t absorbed_step_gen,
                                                              PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // G11-01 - THE ANSWER IS ABOUT THE COUNT, NOT ABOUT THE PLAN.  Both early
    //  returns below are "there is no live plan to retire", and the caller's
    //  question is a different one: at which generation did the count step?  It
    //  stepped, or it did not, whether or not a plan happened to be installed -
    //  and the caller must discard pre-step evidence either way, because with no
    //  plan installed that evidence is not skipped as identical, it is
    //  INSTALLED, with a quota computed for the count on the other side.
    //
    // THE GENERATION, NOT A FLAG, and this is the whole reason the value is a
    //  generation: the caller compares it against the generation its evidence
    //  came from.  'absorbed_step_gen' may be at or below that one (the step
    //  landed before the gathered generation ran, so the evidence already
    //  reflects it), and 'next_gen' never is.  The MAXIMUM of the two is the
    //  highest generation at which the count is known to have moved, which is
    //  the only one that can invalidate evidence below it.
    const gen_t next_gen = generation.load() + 1;
    const std::map<gen_t, int64_t>::const_iterator step = alter_steps.find(next_gen);
    const bool step_opens_next = (step != alter_steps.end()) && (step->second != 0);
    const gen_t stepped_at =
        step_opens_next ? next_gen : absorbed_step_gen; // next_gen > absorbed
    if(!cur_plan.inplan && cur_plan.kids.empty()) {
      return stepped_at; // nothing installed to retire
    }
    if(plan_retired_locked()) {
      // N-3: nothing to retire, so do not move the counter either
      return stepped_at;
    }
    // M-30 - THE GENERATION A DEFERRED ALTERATION NAMES HAS COME UP.  Rule 9's
    //  retirement in apply_alter_locked fires only for an alteration naming the
    //  generation about to open; one naming a LATER generation is retired
    //  here, when that generation becomes the one about to open.  Derived from
    //  'alter_steps' and not from a flag: prune_alter_state_locked has already
    //  folded every entry at or below the new watermark into 'alter_floor', so
    //  an entry still present at 'generation + 1' is exactly an alteration
    //  whose effect starts now.  A POSITIVE one reaches only this test - it
    //  raises expected(), so the quota comparison below never trips on it -
    //  and it needs the retirement as much as a negative one does: the ranks
    //  the raise obliges may not be in the live plan at all.
    // TWO WAYS THE COUNT CAN HAVE MOVED, AND BOTH ARE NEEDED.
    //
    //   'absorbed_step_gen' - the prune just absorbed a step, i.e. the watermark
    //      has REACHED the generation an alteration named.  This is the only
    //      one that survives a drain which coalesces several generations into
    //      one critical section: the loop advances the watermark past
    //      'apply_gen', the prune folds that entry away, and by the time this
    //      runs there is nothing left in 'alter_steps' to find.  A positive
    //      alteration has no other backstop - the quota comparison below never
    //      trips on one, because a raise only increases 'expected' - so without
    //      this the plan was never retired at all and went on under-predicting
    //      for the rest of the barrier's life.
    //
    //   the step at 'generation + 1' - the alteration's generation is the one
    //      ABOUT TO OPEN, which is one generation earlier and therefore better:
    //      the invalidation goes out before any arrival for it can be
    //      aggregated under a quota that no longer fits.
    //
    //  The first is a backstop for the second, not a replacement: it fires one
    //  generation late, and a generation that ran eager is cheaper than a
    //  generation that stranded.  Both test the VALUE, not just the presence of
    //  an entry: a +k and a -k naming the same generation leave an entry of 0,
    //  and a plan that still fits must not be retired.
    if(stepped_at != 0) {
      counters.plan_rebuilds_declined++; // same signal: the plan stopped fitting
      counters.step_retirements++;       // ... and attributable, unlike that one
      log_barrier.info() << "retiring barrier plan at an alteration step: " << me
                         << " gen=" << stepped_at
                         << (step_opens_next ? " (next)" : " (absorbed)");
      retire_plan_locked(sends);
      return stepped_at;
    }
    // R3-08: test the plan against the COUNT, not against a breakpoint entry.
    //  prune_alter_state_locked runs first and folds every entry at or below
    //  the new watermark into 'alter_floor', so a drain that completes both
    //  the generation before a breakpoint AND the breakpoint itself erases the
    //  entry before this ever looks for it - and the decrease is persistent,
    //  so the plan stayed live and over-predicting from the next generation
    //  on.  Comparing the quota sum with expected() covers that case, the
    //  original one, and a +k/-k pair that nets to zero at one generation.
    //  A purely positive alteration only raises expected(), so it never trips.
    // R8-01 was a second case here: a node EXCLUDED for being oversized sat in
    //  neither the tree nor 'subtree_quota' while its recorded amount WAS part
    //  of 'expected', so comparing the tree alone passed by exactly the
    //  excluded share and left an over-predicting plan live.  N2 made that
    //  case illegal rather than slow, so 'subtree_quota' now accounts for every
    //  node and the comparison below needs no excluded term.
    //
    //  R7-01 taught the SLACK VALVE about the excluded share.  These two tests
    //  - this one and the over-predict decline in build_new_plan_locked - are
    //  the other places that weigh a plan's prediction against the count, and
    //  they were not taught.  Same family, one test over.
    const int64_t expected = expected_locked(next_gen);
    const int64_t predicted = static_cast<int64_t>(cur_plan.subtree_quota);
    if(predicted <= expected) {
      return 0; // 'stepped_at' is 0 on this path, by the test above
    }
    counters.plan_rebuilds_declined++; // same signal: the plan stopped fitting
    log_barrier.info() << "retiring barrier plan that over-predicts: " << me
                       << " gen=" << next_gen << " quota=" << cur_plan.subtree_quota
                       << " predicted=" << predicted << " expected=" << expected;
    retire_plan_locked(sends);
    // ZERO, and the distinction is the whole point of the return value.  This
    //  retirement says the plan no longer fits a count that moved in some
    //  EARLIER critical section - 'stepped_at' is 0 here, so nothing moved in
    //  this one - which means the generation this trigger drained was already
    //  governed by the moved count and the evidence it gathered describes it
    //  correctly.  Discarding that evidence would throw away the very rebuild
    //  this retirement exists to provoke and leave the barrier eager until the
    //  next deviation produced some more.
    return 0;
  }

  // OWNER ONLY - R3-07.  Quota-gated relays rest on a pigeonhole argument: if a
  //  relay sits below its subtree quota, some tree node must be over its own
  //  quota (rule 2) or outside the plan (rule 3), and that node's flush
  //  releases the relay.  That argument counts TREE arrivals only.  Bypassed
  //  arrivals take a share of expected() the tree never sees, so once they
  //  exceed the plan's slack the tree cannot reach its predicted total, every
  //  tree node can sit at or below quota, and nothing flushes - the relay waits
  //  for ever.  Decided entirely from state the owner already holds, so it does
  //  not depend on what the bypassing node knows.
  //
  // In a steady state with an alterer, ts_acc equals the slack exactly, so this
  //  stays quiet; it never fired across the 13 scale phases.
  void BarrierImpl::check_bypass_slack_locked(gen_t gen, Generation &g,
                                              PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if((redop_id != 0) || (owner != Network::my_node_id) || g.flushing ||
       !cur_plan.inplan || plan_retired_locked()) {
      return;
    }
    // R7-01 used to add an excluded node's share here, because such a node's
    //  arrivals were in NEITHER 'subtree_quota' (not in the tree) nor 'ts_acc'
    //  (no timestamp).  N2 made that case illegal rather than slow, so there
    //  are no excluded nodes and every arrival is in one of the two terms.
    if((g.ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) > expected_locked(gen)) {
      counters.slack_valve_flushes++; // T-2: attributable, unlike owner_valve_flushes
      enter_flush_locked(g, gen, sends);
    }
  }

  // R11-05 - the deferred half of the bypass retirement.  Called on the trigger
  //  path, after the watermark has moved, so 'generation.load() + 1' is the
  //  generation about to open - the same place and the same test as
  //  retire_at_count_step_locked's M-30 arm.
  BarrierImpl::gen_t BarrierImpl::retire_bypass_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(ts_bypass_retire_gens.empty()) {
      return 0;
    }
    // AT OR BELOW, not equal: a drain that coalesces several generations into
    //  one critical section steps straight over the named generation, which is
    //  how the M-30 arm beside this one lost its retirement entirely and needed
    //  the prune's answer as a backstop.  Here the state IS a set of generations
    //  rather than a map entry, so nothing folds them away and the comparison
    //  suffices - but SEVERAL may come due in one section, and every one of them
    //  has to be erased or it would fire again for ever.
    const gen_t next_gen = generation.load() + 1;
    gen_t highest = 0;
    std::set<gen_t>::iterator it = ts_bypass_retire_gens.begin();
    while((it != ts_bypass_retire_gens.end()) && (*it <= next_gen)) {
      highest = *it;
      ts_bypass_retire_gens.erase(it++);
    }
    if(highest == 0) {
      return 0;
    }
    // ONE RETIREMENT FOR ALL OF THEM.  Retiring the plan makes every generation
    //  eager, so a second invalidation broadcast in the same section would buy
    //  nothing; the caller is told the HIGHEST generation answered, because that
    //  is the one its gathered evidence has to be weighed against.
    if((my_epoch != 0) && !plan_retired_locked()) {
      counters.bypass_retirements++;
      log_barrier.info() << "retiring barrier plan at the generation a bypassing"
                         << " node's arrival named: " << me << " gen=" << highest
                         << " still_pending=" << ts_bypass_retire_gens.size();
      retire_plan_locked(sends);
    }
    // RETURNED EVEN WHEN THERE WAS NO PLAN TO RETIRE, for the same reason
    //  retire_at_count_step_locked returns its generation in that case: the
    //  question the caller is asking is about the ARRIVAL PATTERN at 'highest',
    //  not about the plan.  With nothing installed the caller's stale evidence
    //  is not skipped as identical, it is INSTALLED.
    return highest;
  }

  BarrierImpl::gen_t BarrierImpl::prune_alter_state_locked(gen_t watermark)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // ... AND SAY WHETHER A STEP WENT.  The caller on the trigger path has to
    //  retire the live plan at the generation an alteration takes effect at,
    //  and a step is absorbed here EXACTLY when the watermark reaches that
    //  generation - so this is the one place that always sees it.  Asking
    //  'alter_steps' afterwards cannot: the entry is gone by then, which is
    //  precisely how a drain that coalesces several generations into one
    //  critical section stepped over the retirement (found by a hostile read
    //  of the M-30 change, and the hole was named in this file's own comments).
    //
    //  A ZERO step does not count.  A +k and a -k naming the same future
    //  generation leave an entry whose value is 0: the count never changes, so
    //  the live plan still fits and retiring it would buy an
    //  invalidate-and-reinstall broadcast for nothing.
    //  ... AND WHICH GENERATION THE LAST OF THEM WAS AT (round 11, G11-01).  A
    //  bare "yes" is enough to decide the retirement, but not enough to decide
    //  whether the caller's GATHERED EVIDENCE is stale: a drain that coalesces
    //  generations g0..g3 into one critical section may hold evidence from g0
    //  and absorb a step at g2, in which case the evidence predates the step -
    //  while a drain that absorbs a step at g0 and gathers at g2 holds evidence
    //  the step has already been applied to.  Only the generation can tell
    //  those apart, so this returns the HIGHEST one it absorbed: if even that
    //  one is at or below the evidence's generation then no step landed above
    //  it, and the evidence is good.  'alter_steps' is a std::map, so the
    //  entries come out in increasing key order and the last one wins.
    gen_t highest_absorbed = 0;
    while(!alter_steps.empty() && (alter_steps.begin()->first <= watermark)) {
      if(alter_steps.begin()->second != 0) {
        highest_absorbed = alter_steps.begin()->first;
      }
      alter_floor += alter_steps.begin()->second;
      alter_steps.erase(alter_steps.begin());
    }

    if(!ts_floor.empty()) {
      // RULINGS.md P5 - THE FLOOR EXPIRES.  The surviving entry used to be
      //  kept for ever, and it is what made an alteration cost this node the
      //  fast path permanently: every later arrival carried a timestamp, so it
      //  bypassed the tree, so 'local_total' never grew, so no plan could give
      //  this node a reachable quota.  A program in which every rank raises
      //  once then has no tree at all - O(N) messages per generation for ever,
      //  on an arrival pattern that never changes.
      //
      //  THE GATE IS NOT NEEDED ONCE THE ALTERED GENERATION HAS TRIGGERED.  It
      //  exists so an arrival is not counted before the alteration it depends
      //  on has been applied; generations trigger in order, so a generation at
      //  or below the watermark could not have completed at the right count
      //  unless its alteration had already landed.  An arrival above the
      //  watermark therefore has nothing left to wait for.
      //
      //  Modelled as 'myTsGen' in BarrierArrive.tla.  THE PROOF IS THE PAIR OF
      //  SCENARIO ROWS, NOT THE CATCH.  'ReadmittedAfterRaise' is written in
      //  terms of 'Bypassing', which is DEFINED by TsGated, so the battery row
      //  that deletes the expiry from TsGated rewrites the property as well as
      //  the transition relation and its violation says nothing about where the
      //  expiry is used - a tautology round 10 found after round 8 cited it as
      //  a proof.  What carries the claim now is ReadmitReach.cfg, checked
      //  twice: 'Node2NeverFullTree' is stated purely in terms of 'localTotal',
      //  must be VIOLATED on the shipped spec (node 2 really does get two tree
      //  arrivals at generation 2, which needs both the raise and the expiry)
      //  and must HOLD once the expiry is deleted.
      std::map<gen_t, Barrier::timestamp_t>::iterator it =
          ts_floor.upper_bound(watermark);
      ts_floor.erase(ts_floor.begin(), it);
    }
    return highest_absorbed;
  }

  // B01 - RECLAMATION FOR A NODE THAT NEVER CONSULTS.  Records are freed only
  // in publish_watermark_locked, reached only by a notification, which reaches
  // only subscribers - so an arrival-only rank never frees anything.  Pull a
  // watermark through the ordinary subscribe path instead.
  /*static*/ size_t BarrierImpl::reclaim_pull_threshold(void)
  {
    return RECLAIM_PULL_THRESHOLD +
           static_cast<size_t>(Network::my_node_id % RECLAIM_STAGGER_J);
  }

  void BarrierImpl::maybe_reclaim_pull_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // the OWNER reclaims when it triggers; without this guard it would record a
    // consultation and count a pull that consult_subscribe_locked never makes.
    if(owner == Network::my_node_id) {
      return;
    }
    // RULINGS.md P5 - AN ARRIVAL-ONLY NODE CANNOT EXPIRE ITS OWN FLOOR.
    //  prune_alter_state_locked drops a 'ts_floor' entry once the watermark
    //  has passed the generation it gates, but it runs only when this node
    //  LEARNS a watermark, and a node that only ever arrives is never told
    //  one.  The floor therefore survives: every later arrival carries a
    //  timestamp and bypasses the tree, 'local_total' never grows, no plan can
    //  give this node a reachable quota, and the node is off the tree for
    //  good.  That is precisely the permanent loss of the fast path P5
    //  forbids, and P5 names arrival-only and departed processes explicitly
    //  (M-05).  Measured at ~63 generations before the record-count threshold
    //  below rescued it, and FOR EVER on a barrier shorter than that -
    //  producers that arrive with one consumer that waits is an ordinary shape.
    //
    //  So the record count is not the only reason to pull.  Once this node is
    //  arriving ABOVE the generation its floor gates, that generation has very
    //  likely triggered and only the owner can say so - ask.  The floor is a
    //  step function keyed by generation, so 'ts_floor.begin()' is the oldest
    //  gate and the one whose expiry would let arrivals back into the tree.
    //
    //  'pull_outstanding' bounds this to one request per membership, exactly
    //  as the record-count case does, so a node that keeps arriving does not
    //  keep asking.
    const bool floor_may_have_expired =
        !ts_floor.empty() && !generations.empty() &&
        (generations.rbegin()->first > ts_floor.begin()->first);
    if(((generations.size() >= reclaim_pull_threshold()) || floor_may_have_expired) &&
       (member == MEMBER_NO) && !pull_outstanding) {
      counters.reclaim_pulls++;
      if(floor_may_have_expired && (generations.size() < reclaim_pull_threshold())) {
        // attributable: this pull happened ONLY because of the stale floor
        counters.floor_pulls++;
      }
      // R4-04: subscribe WITHOUT recording a consultation or a rejoin.  The
      //  application did not ask for anything - this is bookkeeping - so it is
      //  neither evidence that the node still cares about the barrier nor a
      //  rejoin to judge for churn.  Judging it as one ratcheted 'depart_K'
      //  from 8 to 1024 for any arrival-only rank running two or more
      //  generations ahead - at the time, the reply's watermark was always
      //  inside the 64-generation churn window - after which the rank stayed
      //  subscribed and received a notification for nearly every generation.
      //  (The window is gone now, M-32, so EVERY return doubles K; this guard
      //  matters more for it, not less, because a bookkeeping pull must not be
      //  counted as a return at all.)
      member = MEMBER_PENDING;
      pull_outstanding = true;
      pull_deferred = false;
      sends.has_subscribe = true;
      sends.subscribe_lk = generation.load();
      sends.subscribe_need = subscribe_need_locked();
    }
  }

  // RULE 8.1 - HOW LONG A HANDLE'S TIMESTAMP KEEPS AN ARRIVAL OFF THE TREE.
  // Gate every arrival AT OR BELOW the first generation the handle was used at;
  // send the ones above it through the tree.  Those cannot trigger before the
  // gated one, which cannot trigger before the alteration is applied.
  //
  // R2-01: the test is per ARRIVAL and the record is never collapsed.  A node
  // does not process its arrivals in generation order - a deferred arrival
  // reaches adjust_arrival only when its precondition fires - so an arrival at
  // a later generation says nothing about the gated one, which may still be
  // coming.  Collapsing on first use above the window ungated it and the
  // barrier triggered early.
  Barrier::timestamp_t BarrierImpl::handle_gate_locked(Barrier::timestamp_t ts, gen_t gen)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(ts == 0) {
      return 0;
    }
    std::map<Barrier::timestamp_t, gen_t>::iterator it = handle_first_gen.find(ts);
    if(it == handle_first_gen.end()) {
      // first sight: THIS generation is the one that needs the gate
      handle_first_gen[ts] = gen;
      return ts;
    }
    if(gen <= it->second) {
      return ts;
    }
    // above the window: through the tree.  The entry STAYS - it is the window
    // bound, and erasing it would re-arm the gate on a later arrival.
    counters.handle_gates_released++;
    return 0;
  }

  // ARRIVAL_PROTOCOL section 11.1 - the (node,count) map this node speaks for.
  //
  // Merging is per-node REPLACE-IF-HIGHER and never addition.  Each entry is
  //  the count of arrivals that happened AT THAT NODE, so the same node showing
  //  up under two different children - which happens mid-switch, when it has
  //  reported to its old parent and then to its new one, and both are children
  //  of ours - must contribute ONCE, at its highest observed value.  Summing
  //  would inflate the count, and an inflated count becomes an unreachable
  //  quota, which is the one plan defect that deadlocks (see
  //  build_new_plan_locked).
  void BarrierImpl::merge_counts_locked(const Generation &g,
                                        std::map<NodeID, int64_t> &out) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    out.clear();
    // R7-03b: 'accounted()', not 'local_total'.  A relocated arrival used to
    //  sit in 'local_total' and so appeared here attributed to this node; the
    //  split must not make it VANISH from the map, or 'gathered' no longer
    //  adds up to 'tree_arr' and every gathering that saw a relocated arrival
    //  would be discarded as incomplete.  The attribution is still wrong - it
    //  is the owner's, not the issuer's - but that is R5-10(c)'s known cost
    //  ("a plan that cannot describe the traffic"), unchanged by this fix and
    //  not made worse by it.
    if(g.accounted() > 0) {
      out[Network::my_node_id] = g.accounted();
    }
    for(std::map<NodeID, Generation::ChildReport>::const_iterator it =
            g.child_acc.begin();
        it != g.child_acc.end(); ++it) {
      for(std::map<NodeID, int64_t>::const_iterator cit = it->second.counts.begin();
          cit != it->second.counts.end(); ++cit) {
        int64_t &slot = out[cit->first];
        if(cit->second > slot) {
          slot = cit->second;
        }
      }
    }
  }

  // A report is CUMULATIVE (rule 7): 'val' is this node's running subtree total
  //  for the generation, never an increment, so a later report supersedes an
  //  earlier one at the receiver and duplicate or out-of-order delivery is
  //  harmless.  'reported_up' is what makes the next Unreported() test exact.
  void BarrierImpl::record_report_locked(Generation &g, gen_t gen, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // build straight into the outbound slot - the map is a vector, and copying
    //  a PendingReport around would copy it with them
    PendingReport *r;
    if(sends.report.to == static_cast<NodeID>(-1)) {
      // the scalar slot first, so nothing on the steady-state path allocates
      r = &sends.report;
    } else {
      sends.more_reports.push_back(PendingReport());
      r = &sends.more_reports.back();
    }

    r->gen = gen;
    // RULE 7 AND THE PINNED TARGET (Generation::report_to).  The receiver keys
    //  its accumulator on the SENDER and REPLACES that sender's previous
    //  contribution, so this node's contribution to this generation has to
    //  reach the owner down exactly ONE chain.  The first report fixes which
    //  one; a plan installed later replaces 'cur_plan.parent' but must not
    //  re-aim a generation that has already been spoken for, or the same
    //  arrivals arrive at the common ancestor under two sender keys and are
    //  summed - with no way to retract the first, since a cumulative total may
    //  never go down.
    //
    // This is the general form of the hazard the note below describes for a
    //  RETIRED node.  It bites on the FIRST plan too: before any plan exists
    //  every node reports 'direct' to the owner, and the first plan puts most
    //  of them under a relay.
    const NodeID target = report_target_locked();
    if(g.report_to == static_cast<NodeID>(-1)) {
      g.report_to = target;
      counters.report_edges_pinned++;
    } else if(g.report_to != target) {
      // the pin is doing its job: the current plan would have re-aimed this
      //  generation's chain, and rule 10.1 says it must not
      counters.pin_conflicts_avoided++;
    }
    r->to = g.report_to;
    r->val = g.subtree_known();
    // decision Q4 - the poison bit is STICKY for the generation and is OR-ed
    //  into every report this node sends, so it needs no separate message and
    //  no acknowledgement.  It always rides the same report as the arrival
    //  COUNT that set it, which the generation cannot complete without, so it
    //  cannot be lost to the receiver's staleness test.
    r->poisoned = g.poisoned;

    // rule 3: a node holding no plan record - or one whose plan has been
    //  retired - has no completion condition the owner's plan predicted, so its
    //  report is a 'direct': "your plan did not account for me".
    //
    // 'saw_direct' propagates that upward.  The target of a report is the
    //  PINNED one above, never re-aimed mid-generation, because re-aiming would
    //  let the same arrivals reach the owner down two chains and be counted
    //  twice.  Keeping the routing fixed means the signal has to travel as a
    //  flag instead, or the first relay swallows it and the owner never learns
    //  its plan is wrong.  (Not modelled: BarrierArrive's scenarios never have a
    //  previously-planned node deviate.  Over-signalling a flush is always safe
    //  - it only ever causes MORE eager reporting - so this errs in the safe
    //  direction.)
    //
    // Two more cases raise it, and in both a node the plan DID predict is
    //  telling the owner that the plan is wrong:
    //
    //   * an OVER-ARRIVAL (rule 2).  The plan under-predicted this node, and
    //     only the owner can fix that - but rule 2's own fan-out goes DOWNWARD
    //     only, so without this the owner never hears about it and any
    //     below-quota relay between here and there stays silent forever.
    //     BarrierArrive does not need the signal because an invalidated node is
    //     flushing for the rest of the run and forwards regardless; this
    //     implementation lets aggregation resume, so the signal has to be real.
    //   * a report travelling a STALE EDGE, i.e. one whose pinned target is no
    //     longer the parent the current plan gives us.  Its receiver may have
    //     no reason of its own to speak, and everything behind that report
    //     would then be stuck behind ITS completion condition.
    r->is_direct = !cur_plan.inplan || plan_retired_locked() || g.saw_direct ||
                   (g.report_to != target) ||
                   (cur_plan.inplan && (g.accounted() > cur_plan.quota));

    // section 11.1: only an EAGER-FLUSH report carries the per-node map.  A
    //  steady-state rule-1 report stays O(1) - which is the entire reason the
    //  tree exists - so the owner learns the arrival pattern only from the
    //  deviation path, and only for as long as a deviation is in progress.
    if(flush_mode_locked(gen, g)) {
      std::map<NodeID, int64_t> merged;
      merge_counts_locked(g, merged);
      encode_flush_map(merged, r->flush_map);

      // IMPLEMENTATION_PLAN section 5 - EAGER-FLUSH REPORT SIZES.  This is the
      //  only O(subtree) payload the protocol emits, and the peak is what says
      //  whether Q6's "let active-message fragmentation handle it" is still the
      //  right answer at scale.
      counters.flush_report_bytes += r->flush_map.size();
      if(r->flush_map.size() > counters.flush_report_bytes_max) {
        counters.flush_report_bytes_max = r->flush_map.size();
      }
    }

    g.reported_up = r->val;
  }

  // BarrierArrive's 'held' set, shared by RecvInvalidate and RecvNewPlan:
  //
  //   held == { g \in Gens : ~triggered[g] /\ Unreported(m.to, g) > 0 }
  //
  //  Note that this is UNCONDITIONAL - it does not consult 'flushing' or the
  //  plan-satisfied test.  Both rules report everything the node is sitting on,
  //  whatever mode it is in, because the tree that work was being aggregated
  //  for is going away.  The only guard is the model's Send(), which is empty
  //  at the owner: the owner has no parent, and its subtree total is the answer
  //  rather than a report.
  //
  // The target of each report is resolved HERE, inside the critical section and
  //  while cur_plan is still the OLD record - which is what BarrierArrive's
  //  unprimed Send()/ParentOf() means, and what S3 guarantees for free.
  void BarrierImpl::report_held_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(owner == Network::my_node_id) {
      return;
    }

    const gen_t watermark = generation.load();
    for(std::map<gen_t, Generation *>::iterator it = generations.begin();
        it != generations.end(); ++it) {
      // a generation this node already knows has triggered has nothing left to
      //  collect (the model's ~triggered[g])
      if(it->first <= watermark) {
        continue;
      }
      if(it->second->holding()) {
        record_report_locked(*(it->second), it->first, sends);
      }
    }
  }

  // ARRIVAL_PROTOCOL rule 4 - FLUSH IS PER GENERATION AND IDEMPOTENT.
  //
  // This is the shared core of rules 2, 3 and 4, which differ only in what
  //  causes them (an over-arrival here, a 'direct' arriving at the owner, or a
  //  flush announcement from our parent).  In every case:
  //
  //   * a node ALREADY flushing this generation changes nothing and sends
  //     nothing.  THAT IS WHAT TERMINATES THE FAN-OUT - without the early out
  //     the announcement would circulate around the tree forever.
  //   * otherwise the flag goes on for THIS GENERATION ONLY, the announcement
  //     is re-fanned to this node's children, and anything this node is
  //     currently HOLDING for the generation is reported at once.  Reporting
  //     held work on entry is the critical half: a node that has gone quiet
  //     waiting on a completion condition its stale plan will never meet is
  //     exactly the silence this protocol exists to break.
  void BarrierImpl::enter_flush_locked(Generation &g, gen_t gen, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(g.flushing) {
      return;
    }
    g.flushing = true;

    // IMPLEMENTATION_PLAN section 5 - EAGER-FLUSH EPISODES.  One per generation
    //  this node actually entered flush for; the early out above is what makes
    //  it an episode count rather than a message count.
    counters.flush_episodes++;

    // ARRIVAL_PROTOCOL section 11.1 - GATHERING STARTS HERE.  At the owner,
    //  entering flush is the one and only thing that says "my plan does not
    //  describe reality": it happens on a 'direct' from a node the plan did not
    //  predict (rule 3) and on an over-arrival at the owner itself (rule 2),
    //  and never in steady state.  From this moment every report that reaches
    //  the owner for this generation carries a (node,count) map, and the next
    //  trigger turns those maps into the next plan.
    if(owner == Network::my_node_id) {
      plan_rebuild_pending = true;
    }

    // fan out to the children of the plan record AS IT IS NOW.  The targets are
    //  resolved here, inside the critical section, so nothing that later
    //  replaces 'cur_plan' can strand this subtree (S3).
    // One fan PER GENERATION: rule 8's alteration path enters flush for every
    //  affected open generation in a single action, so these accumulate.
    if(!cur_plan.kids.empty()) {
      sends.flushes.push_back(PendingFlush());
      PendingFlush &pf = sends.flushes.back();
      pf.gen = gen;
      pf.to.insert(pf.to.end(), cur_plan.kids.begin(), cur_plan.kids.end());
    }

    // report whatever we are holding.  With 'flushing' now set, this test is
    //  exactly the model's "not the owner and Unreported > 0".
    if(should_report_locked(gen, g)) {
      record_report_locked(g, gen, sends);
    }
  }

  // ARRIVAL_PROTOCOL rule 8.3 - ISSUING AN ALTERATION PUTS THE NODE INTO EAGER
  //  FLUSH FOR EVERY AFFECTED OPEN GENERATION.  This is the easy one to miss,
  //  and removing it is a caught mutation (deadlock, not a safety violation):
  //  a node whose arrivals bypass the tree can never satisfy its own plan
  //  quota, so as a RELAY it would go silent and strand its children.
  //
  // Only generations this node already has a record for can have a flag set
  //  here.  Later ones are covered by flush_mode_locked() consulting the
  //  arrival floor, which is the same trick rule 6 uses for the generations it
  //  cannot flag either.
  void BarrierImpl::enter_flush_from_locked(gen_t from_gen, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const gen_t watermark = generation.load();
    for(std::map<gen_t, Generation *>::iterator it = generations.begin();
        it != generations.end(); ++it) {
      if((it->first < from_gen) || (it->first <= watermark)) {
        continue;
      }
      enter_flush_locked(*(it->second), it->first, sends);
    }
  }

  namespace {
    // The decoded view of one 'newplan' payload - see BarrierNewPlanMessage for
    //  the wire format.  Each child's record is a contiguous slice of the SAME
    //  buffer, so forwarding is a copy of those bytes and never a re-encode.
    struct PlanSubtree {
      uint32_t quota = 0;
      std::vector<NodeID> kids;
      std::vector<std::pair<const unsigned char *, size_t>> kid_payload;
    };

    bool decode_plan_subtree(const void *data, size_t datalen, PlanSubtree &out)
    {
      const unsigned char *p = static_cast<const unsigned char *>(data);
      if((p == 0) || (datalen < (2 * sizeof(uint32_t)))) {
        return false;
      }

      uint32_t quota = 0;
      uint32_t num_kids = 0;
      memcpy(&quota, p, sizeof(uint32_t));
      memcpy(&num_kids, p + sizeof(uint32_t), sizeof(uint32_t));
      size_t off = 2 * sizeof(uint32_t);

      // each child costs at least its own (node, length) header plus an empty
      //  record, so a count above that is a truncated or corrupt payload and
      //  must be rejected BEFORE it is used to size anything
      if(num_kids > ((datalen - off) / (4 * sizeof(uint32_t)))) {
        return false;
      }

      out.quota = quota;
      out.kids.clear();
      out.kid_payload.clear();
      out.kids.reserve(num_kids);
      out.kid_payload.reserve(num_kids);

      for(uint32_t i = 0; i < num_kids; i++) {
        if((datalen - off) < (sizeof(int32_t) + sizeof(uint32_t))) {
          return false;
        }
        int32_t kid = 0;
        uint32_t kid_bytes = 0;
        memcpy(&kid, p + off, sizeof(int32_t));
        off += sizeof(int32_t);
        memcpy(&kid_bytes, p + off, sizeof(uint32_t));
        off += sizeof(uint32_t);
        if((datalen - off) < kid_bytes) {
          return false;
        }
        out.kids.push_back(static_cast<NodeID>(kid));
        out.kid_payload.push_back(
            std::make_pair(p + off, static_cast<size_t>(kid_bytes)));
        off += kid_bytes;
      }

      // a payload with trailing bytes is malformed, not merely generous
      return (off == datalen);
    }

    // Total predicted arrivals in a plan payload - the SUBTREE QUOTA of the
    //  node the payload is addressed to (ARRIVAL_PROTOCOL section 13).  Same
    //  wire format as decode_plan_subtree, summed recursively; -1 on a
    //  malformed slice.  Each node receives its ENTIRE subtree, so this is
    //  computable at install with nothing new on the wire.
    int64_t plan_subtree_total(const void *data, size_t datalen)
    {
      PlanSubtree sub;
      if(!decode_plan_subtree(data, datalen, sub)) {
        return -1;
      }
      int64_t total = sub.quota;
      for(size_t i = 0; i < sub.kids.size(); i++) {
        const int64_t k =
            plan_subtree_total(sub.kid_payload[i].first, sub.kid_payload[i].second);
        if(k < 0) {
          return -1;
        }
        total += k;
      }
      return total;
    }

    // Fan-out of a constructed plan.  This is a shape choice, not a protocol
    //  rule - the model verifies that ANY plan is safe to adopt - and 8 keeps a
    //  few-thousand-node barrier at depth 4.
    //
    // It is overridable (-ll:barrier_plan_radix) because the tree DEPTH is what
    //  makes the rule-10 race windows reachable: below ~radix+2 ranks every
    //  plan is a flat owner->all tree with no relays, so parks, dead-plan
    //  discards and stale edges are structurally impossible.  Radix 2 puts
    //  relay trees at 4 ranks, which is what lets one workstation exercise the
    //  paths TLC verified (tla/SCALE_TEST_PLAN.md).  Values below 2 are
    //  clamped: radix 1 would make a chain of every node, and 0 is meaningless.
    static size_t barrier_plan_radix(void)
    {
      static const size_t radix = []() -> size_t {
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
        return 8;
      }();
      return radix;
    }

    void append_u32(std::vector<unsigned char> &out, uint32_t v)
    {
      const unsigned char *p = reinterpret_cast<const unsigned char *>(&v);
      out.insert(out.end(), p, p + sizeof(uint32_t));
    }

    // ARRIVAL_PROTOCOL section 11.4 - the other half of decode_plan_subtree.
    //
    // The tree is held as a flat array in k-ary heap order: 'tv[0]' is the
    //  owner and the children of index i are i*radix+1 .. i*radix+radix.  That
    //  makes "the subtree rooted at i" a pure index computation, so the
    //  pre-order encoding below needs no auxiliary structure at all.
    //
    // Each child's record is written as a CONTIGUOUS, length-prefixed slice, so
    //  the relay that receives it forwards its own children's slices verbatim -
    //  it never re-encodes, and never has to understand anything below its own
    //  depth.  The length is back-patched because it is not known until the
    //  child's whole subtree has been written.
    void encode_plan_subtree(size_t idx, const std::vector<NodeID> &tv,
                             const std::vector<uint32_t> &quota, size_t radix,
                             std::vector<unsigned char> &out)
    {
      const size_t first_kid = (idx * radix) + 1;
      size_t num_kids = 0;
      while((num_kids < radix) && ((first_kid + num_kids) < tv.size())) {
        num_kids++;
      }

      append_u32(out, quota[idx]);
      append_u32(out, static_cast<uint32_t>(num_kids));

      for(size_t k = 0; k < num_kids; k++) {
        const size_t kid_idx = first_kid + k;
        append_u32(out, static_cast<uint32_t>(static_cast<int32_t>(tv[kid_idx])));
        const size_t len_pos = out.size();
        append_u32(out, 0); // back-patched below
        const size_t start = out.size();
        encode_plan_subtree(kid_idx, tv, quota, radix, out);
        const uint32_t kid_bytes = static_cast<uint32_t>(out.size() - start);
        memcpy(&out[len_pos], &kid_bytes, sizeof(uint32_t));
      }
    }
  } // namespace

  // ARRIVAL_PROTOCOL rule 5 - install a plan record.  Reached from action P
  //  (the plan arrived and this node was free to take it) and from action I
  //  step 5 (a plan that was PARKED is applied once the invalidation lands).
  //
  // The order inside here is load-bearing:
  //
  //   1. the fan-out to the NEW children is recorded from the payload, and each
  //      child's slice is COPIED, because the active-message buffer is dead the
  //      moment the handler returns;
  //   2. held work is reported while cur_plan is still the OLD record.
  //      BarrierArrive evaluates Send()/ParentOf() in the unprimed state, so those
  //      reports are owed to the OLD parent - the node that has been collecting
  //      for this subtree all along and whose childAcc already holds part of
  //      it.  Re-aiming them at the new parent would let the same arrivals
  //      reach the owner down two paths at once;
  //   3. only then is the record replaced.
  //
  // 'flushing' is deliberately NOT set (BarrierArrive RecvNewPlan leaves it alone):
  //  the new plan is authoritative, so the node can go back to aggregating.
  void BarrierImpl::apply_plan_locked(uint32_t epoch, const void *data, size_t datalen,
                                      NodeID parent, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    PlanSubtree sub;
    if(!decode_plan_subtree(data, datalen, sub)) {
      log_barrier.fatal() << "malformed barrier plan payload: " << me
                          << " epoch=" << epoch << " bytes=" << datalen;
      abort();
    }

    // (1) record the fan-out to the new children, copying each subtree slice
    sends.fwd_plan_epoch = epoch;
    for(size_t i = 0; i < sub.kids.size(); i++) {
      PendingPlan pp;
      pp.to = sub.kids[i];
      pp.payload.assign(sub.kid_payload[i].first,
                        sub.kid_payload[i].first + sub.kid_payload[i].second);
      sends.plan_to.push_back(pp);
    }

    // (2) report held work with the OLD plan still in place
    report_held_locked(sends);

    // (3) switch
    cur_plan.quota = sub.quota;
    // MEMBERSHIP (section 3): only nodes with a non-zero expected contribution
    //  are in a plan at all, so being sent a record IS membership.
    cur_plan.inplan = true;
    cur_plan.parent = parent;
    cur_plan.kids = sub.kids;
    // section 13 - the gate's threshold and (owner-read) per-child subtree
    //  totals, from the payload slices already in hand
    cur_plan.kid_subq.clear();
    cur_plan.subtree_quota = sub.quota;
    for(size_t i = 0; i < sub.kids.size(); i++) {
      const int64_t k =
          plan_subtree_total(sub.kid_payload[i].first, sub.kid_payload[i].second);
      if(k < 0) {
        log_barrier.fatal() << "malformed barrier plan kid slice: " << me
                            << " epoch=" << epoch << " kid=" << sub.kids[i];
        abort();
      }
      cur_plan.kid_subq.push_back(k);
      cur_plan.subtree_quota += k;
    }
    my_epoch = epoch;

    // A PLAN INSTALL NEVER CLEARS FLUSH (BarrierArrive, a caught mutation on
    //  MCStale - installing a plan used to return open generations to planned
    //  mode right here, and TLC kills it): the owner's deviation flush and the
    //  newplan RACE, and when the install wins the flush is lost and the
    //  generation strands behind a quota the new plan cannot meet.  A flushed
    //  generation stays eager until IT TRIGGERS, which is naturally bounded -
    //  the flag lives on the Generation record and dies with it.  New
    //  generations start planned under whatever plan this node holds, so
    //  nothing is sticky across the barrier's future.

    // (4) RE-FAN THE FLUSH DOWN THE NEW CHILD LIST.  A flush announcement is
    //  re-fanned by each recipient through the child list IT holds at the
    //  moment it arrives, so an announcement that overtakes this plan on the
    //  wire is fanned into the OLD subtree and never reaches the children this
    //  node has just acquired.  Those children would then go back to
    //  aggregating for a generation the owner is trying to drain.  The flush is
    //  idempotent per generation (rule 4), so a child that already has it drops
    //  this one and the fan-out still terminates.
    if(!cur_plan.kids.empty()) {
      const gen_t watermark = generation.load();
      for(std::map<gen_t, Generation *>::const_iterator it = generations.begin();
          it != generations.end(); ++it) {
        if((it->first <= watermark) || !it->second->flushing) {
          continue;
        }
        sends.flushes.push_back(PendingFlush());
        PendingFlush &pf = sends.flushes.back();
        pf.gen = it->first;
        pf.to.insert(pf.to.end(), cur_plan.kids.begin(), cur_plan.kids.end());
      }
    }

    log_barrier.info() << "installed barrier plan: " << me << " epoch=" << epoch
                       << " quota=" << cur_plan.quota << " parent=" << parent
                       << " kids=" << cur_plan.kids.size();
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL section 11.2 and 11.4 - CONSTRUCTION and DISTRIBUTION.
  //  OWNER ONLY, called from inside the trigger critical section.
  //
  // 'agg' is the merged node -> arrival-count structure of section 11.2, and it
  //  is a LOCAL of the caller: it was merged out of the generation record that
  //  is about to be freed and it dies with the stack frame.  Section 11.3 is
  //  satisfied by there being nowhere for it to persist, which is decision D9 -
  //  a leak here would not fail loudly, it would just cost O(N) per barrier
  //  forever, and that is the exact blow-up this design exists to avoid.
  //
  // THE ONE INVARIANT PLAN CONSTRUCTION MUST NOT BREAK:
  //
  //   sum of quotas <= the arrival count the owner will be waiting for
  //
  // Under-estimating a node's quota is SAFE - it over-arrives, rule 2 puts it
  //  into eager flush, and everything it is holding comes out.  Over-estimating
  //  is FATAL: a node below its quota is silent by design (that silence is the
  //  aggregation), and if the plan asks for arrivals that never happen it stays
  //  silent forever and the generation never triggers.  With the sum bounded,
  //  total arrivals reaching the expected count forces at least one node either
  //  over its quota or outside the plan entirely, and both of those are
  //  deviation signals that break the silence.
  //
  // Because every entry in 'agg' is one node's own cumulative local total for a
  //  generation that has just triggered, their sum is at most that generation's
  //  arrival count - so the invariant holds by construction.  It is still
  //  checked, because it is the one place a construction bug turns into a
  //  hang instead of an assertion.
  void BarrierImpl::build_new_plan_locked(const std::map<NodeID, int64_t> &agg,
                                          int64_t tree_arrivals, bool evidence_bypassed,
                                          PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const NodeID me_node = Network::my_node_id;

    // IMPLEMENTATION_PLAN section 5 - PEAK AGGREGATION SIZE.  'agg' is a LOCAL
    //  of the trigger path (D9), merged out of the generation record that is
    //  about to be freed, so O(N) barriers each holding an O(N) participant map
    //  is structurally impossible rather than merely avoided.  Nothing would
    //  fail loudly if that ever stopped being true - it would just scale badly
    //  - so this is the number that would show it.  Recorded before the
    //  declines below, because a rebuild that is turned down still had to build
    //  the map.
    if(agg.size() > counters.agg_peak_entries) {
      counters.agg_peak_entries = agg.size();
    }

    // (1) MEMBERSHIP (sections 3 and 11.2): ONLY nodes with a non-zero count
    //     appear.  A node with no predicted arrivals is not a leaf, not a
    //     relay, not anything - it is left permanently in eager-flush mode, and
    //     that is what stops a relay ever waiting on a child that will never
    //     speak.
    //
    //     The owner is the one exception: it is always the root, even with a
    //     quota of zero, because it has to hold the top-level child list or
    //     nothing can fan an invalidation or a flush into the tree at all.
    //     (BarrierArrive's own scenarios do this - MCSeven.tla:52 gives node 0
    //     'quota |-> 0, inplan |-> TRUE'.)
    std::vector<NodeID> tv; // tv[0] is the owner; k-ary heap order
    std::vector<uint32_t> quota;
    int64_t total = 0;
    // every arrival the maps ACCOUNT FOR, including the ones belonging to nodes
    //  deliberately left out below.  This is what the completeness test weighs;
    //  'total' is what the over-prediction test weighs.
    int64_t gathered = 0;
    // S4: the owner's own predicted count.  NOT quota[0] - that element feeds
    //  the wire encoder's vector and is a uint32; this one is never
    //  serialised, so it is not bounded by UINT32_MAX.
    int64_t own_quota = 0;

    tv.push_back(me_node);
    quota.push_back(0);

    for(std::map<NodeID, int64_t>::const_iterator it = agg.begin(); it != agg.end();
        ++it) {
      if(it->second <= 0) {
        continue;
      }
      gathered += it->second;
      // RULE 8.1 / MEMBERSHIP.  A node that has altered this barrier bypasses
      //  the tree from its alteration's generation on, FOREVER (the alteration
      //  is persistent), so its 'local_total' never moves again and any quota
      //  this plan gave it would be unreachable.  'agg' is one PAST
      //  generation's counts, so a node that altered for a LATER generation is
      //  still in that evidence and would otherwise be re-admitted by every
      //  rebuild - as a leaf, it strands its parent on rule 1's child-wait
      //  forever; as a relay, it goes silent and strands its whole subtree.
      //  Leaving it out costs only that its arrivals stay on the bypass path,
      //  which is where rule 8.1 puts them anyway.
      // R8-02: THE OWNER IS NEVER LEFT OUT, altered or not.  The reason this
      //  set exists is that an altering node's 'local_total' stops growing, so
      //  any quota it is given is unreachable and its parent strands.  That
      //  argument does not apply to the owner: what the gathering map holds
      //  for it is accounted(), and for an altered owner that is exactly the
      //  arrivals OTHER nodes relocated to it, which carry no timestamp and
      //  are perfectly reachable.
      //
      //  Excluding it pinned the owner's quota at 0, so every relocated
      //  arrival read as an over-arrival and the owner flushed EVERY
      //  GENERATION for the life of the barrier - a repeated pattern that
      //  never settles, which RULINGS.md P1/P2 makes a defect.
      // RULE 8.1 / MEMBERSHIP IS GONE, and RULINGS.md P5 is why.
      //
      //  'ts_bypass_nodes' recorded "this node has altered, so its arrivals
      //  bypass the tree and it must never be given a quota in a plan again" -
      //  a quota it could not meet would strand its parent on rule 1's
      //  child-wait for ever.  P5 then reversed the premise: a node that
      //  altered is ENTITLED to come back once its floor has expired, because
      //  its arrivals go through the tree again and grow 'local_total'.
      //
      //  The re-admission test that implemented P5 made the exclusion arm
      //  UNREACHABLE: the loop above already skips any node whose count is at
      //  or below zero, so the 'is the count positive' test that guarded
      //  re-admission was always true and the exclude-and-continue arm could
      //  never run.  The set's stated invariant - "a node in here gets no
      //  quota" - was therefore false in shipped code, which is the kind of
      //  state this file should not carry.  Round 9 found it independently,
      //  twice.
      //
      //  WHAT PREVENTS THE STRANDING NOW IS THE SLACK VALVE, not membership.
      //  A bypassed arrival takes a share of expected() the tree never sees,
      //  so once those exceed the plan's slack the tree cannot reach its
      //  predicted total and check_bypass_slack_locked flushes.  That covers a
      //  node whose raise names a later generation - the case the exclusion was
      //  written for - and it covers it without having to know which nodes are
      //  bypassing.  Round 9 confirmed it from both directions: 60 raise/arrive
      //  combinations all pass with the valve on and 10 of the 20 with a leaf
      //  as the raiser hang with it off.
      // S4: THE OWNER IS NOT SUBJECT TO THE UINT32 LIMIT, because its own
      //  quota never goes on the wire.  'quota' is the vector the plan
      //  encoder reads, but encode_plan_subtree is only ever entered at index
      //  1 or above (its one call site loops from k = 1, and its recursion
      //  computes first_kid = idx*radix + 1), so index 0 - the owner's own
      //  entry - is unreachable from the encoder.  It is carried in
      //  'own_quota' as an int64_t instead and index 0 is left at zero.
      //
      //  This also used to matter for a second reason (S4): the owner EXCLUDED
      //  ITSELF the moment its own count exceeded UINT32_MAX, every report it
      //  made to itself read as a structural outsider, and it flushed every
      //  generation for the barrier's life.  N2 retired exclusion altogether,
      //  but index 0 is still left at zero for the encoder reason above.
      if(it->first == me_node) {
        total += it->second;
        own_quota = it->second;
        continue;
      }
      // RULINGS.md N2: there is no oversized case to handle here any more.  A
      //  node whose own share exceeded UINT32_MAX used to be EXCLUDED from the
      //  plan and left on the eager path, with its amount remembered so its
      //  direct reports read as the repeated pattern.  That mechanism was the
      //  source of R7-01, R8-01 and R9-01 - each one a further test that had
      //  not been told about the excluded share - and N2 removes the case
      //  instead of adding a fourth: a per-generation expected count at or
      //  below UINT32_MAX means no single node's share can exceed it either,
      //  because over-arrival is already illegal.  The enforcement is in the
      //  alteration path; see max_expected_locked.
      total += it->second;
      {
        // LOAD-BEARING ORDERING: 'agg' is a std::map, so this appends in
        //  ASCENDING NodeID order, and the heap parent of index i is
        //  (i-1)/radix < i.  Every non-owner therefore gets a parent that is
        //  either the owner or a node with a smaller NodeID, in this plan and
        //  in every other one.  That is what keeps a report edge - including a
        //  STALE one, left behind by a plan switch (Generation::report_to, and
        //  a retired node still reporting to its old parent) - strictly
        //  decreasing, and so what makes a cycle of them impossible.
        tv.push_back(it->first);
        quota.push_back(static_cast<uint32_t>(it->second));
      }
    }

    // COMPLETENESS (section 11.2, "from that it has both the participant set
    //  and the expected count per node, which is exactly a plan").  The merged
    //  maps are the participant set only when EVERY participant was eager when
    //  it reported, because only an eager-flush report carries a map (section
    //  11.1).  A node that met its quota under a valid plan reports a bare
    //  count and is then no longer holding anything, so the owner's flush
    //  announcement - which is at least two hops behind a locally satisfied
    //  quota, and is not even emitted until this critical section unlocks -
    //  finds nothing left to re-report and that node contributes no (node,
    //  count) pair at all.
    //
    // Building from partial evidence is SAFE (every omitted node is left
    //  outside the plan and therefore permanently eager) but it is not a plan:
    //  it invalidates nodes that were behaving correctly, and since those nodes
    //  then report eagerly - with maps - while the ones just admitted report
    //  bare counts, the NEXT rebuild gathers the complement and swaps the two
    //  halves back.  The set can oscillate for the life of the barrier, paying
    //  an invalidate and a newplan fan-out every generation and never reaching
    //  the steady state the tree exists to provide.
    //
    // So: build only from evidence that accounts for every arrival that went
    //  through the tree.  Declining costs nothing - the current plan survives
    //  untouched (nothing has been retired at this point), the deviating node
    //  stays on the eager path where rule 3 already puts it, and the next
    //  deviation re-arms the rebuild.  A generation that genuinely cannot
    //  complete under the stale plan forces a full flush before it triggers,
    //  and that flush is exactly what makes the gathering complete.
    if((tree_arrivals > 0) && (gathered != tree_arrivals)) {
      counters.plan_rebuilds_declined++;
      // THE REPEAT WATCH IS NOT CLEARED HERE, AND ROUND 11 IS WHY.  Round 10
      //  cleared it on this path and the two declines below, reasoning that a
      //  gathering which came back with something else should break the
      //  confirmation chain.  The reasoning is fine and the placement is fatal:
      //  EVERY DEVIATING GENERATION BETWEEN TWO GATHERINGS YIELDS PARTIAL
      //  EVIDENCE, so the watch was erased before the second gathering could
      //  ever run, the confirmation became unreachable, and a pattern that
      //  returned to an earlier plan never got its tree back - one rank doing
      //  'alter(+1).alter(-1)' ONCE cost the barrier its tree for the rest of
      //  the run (R11-02, measured at 9 of 20 runs never settling at 4 ranks).
      //
      //  What breaks the chain is a generation that CONFORMS to the live plan -
      //  positive evidence that the plan still fits, so whatever the watch is
      //  waiting to confirm is not what is happening.  That test lives on the
      //  trigger path, beside the quiet-run counter, which is the only place
      //  that sees a generation conform.
      log_barrier.info() << "declining barrier plan rebuild (partial evidence): " << me
                         << " gen=" << (generation.load()) << " gathered=" << gathered
                         << " of " << tree_arrivals;
      // THE GATHERING GENERATION (ARRIVAL_PROTOCOL section 11.5).  Partial
      //  evidence is STRUCTURAL, not transient: a deviation discovered
      //  mid-generation can never yield complete maps, because the traffic
      //  that flowed before the flush reached its senders was bare rule-1
      //  counts.  Declining alone therefore never converges - under a
      //  PERSISTENT pattern shift every generation declines the same way and
      //  the barrier stays eager forever (the P_STEP probe measures exactly
      //  this).  So the owner DECLARES the next generation a gathering
      //  generation: it enters flush for it now, and the fan-out below makes
      //  every node eager for that generation from its first arrival.  Its
      //  evidence is then complete BY CONSTRUCTION, the rebuild at its
      //  trigger succeeds, and the plan it produces governs the generation
      //  after.  Cost: one fully-eager generation per pattern shift.
      //  enter_flush_locked is idempotent and re-arms plan_rebuild_pending,
      //  so repeated declines while the gathering generation is already
      //  declared collapse into one declaration.
      // R4-03 - ... BUT "COMPLETE BY CONSTRUCTION" ONLY HOLDS FOR A WAITER.
      //  The declaration rides the trigger notification, which reaches
      //  SUBSCRIBERS.  An arrival-only rank hears it from a flush instead, and
      //  if it runs ahead it has already arrived at the declared generation
      //  under the old plan, sent a bare count and kept nothing - so the flush
      //  finds nothing to re-report and its map never comes.  Declaring the
      //  next generation then fails the same way, for ever: measured at 8
      //  ranks with half the ranks arrival-only at lead 4, 180 of 180
      //  generations declined, every one reading "gathered=4 of 8", with a
      //  flush every generation and 2.4x the owner reports.
      //
      // So if the generation we declared has now triggered and the evidence is
      //  STILL partial, the declaration failed.  Retire the plan instead.  A
      //  retirement is not addressed to a generation: a node that receives it
      //  is eager for EVERY open generation from that moment, so it catches a
      //  run-ahead rank wherever it happens to be, without the owner needing to
      //  know how far ahead that is.  This is why an ALTERATION never loops
      //  like this - it retires.  Cost: one invalidate and newplan fan-out, and
      //  a few fully-eager generations, instead of unbounded eager traffic.
      const gen_t wm = generation.load();
      if((gather_declared_for != 0) && (gather_declared_for <= wm)) {
        gather_declared_for = 0;
        // 'my_epoch != 0' as well: retire_plan_locked returns immediately when
        //  no plan was ever installed, so without this the counter and the log
        //  claimed retirements that never happened AND the re-declaration below
        //  was skipped, halving the convergence rate (adversarial review).
        if((my_epoch != 0) && !plan_retired_locked()) {
          counters.gathering_failed_retirements++;
          log_barrier.info() << "retiring barrier plan after a gathering generation "
                             << "failed to gather: " << me << " gen=" << wm;
          retire_plan_locked(sends);
          return;
        }
      }
      if(declines_until_gather > 0) {
        // backing off: the last gathering(s) reproduced the current plan, so
        //  this deviation pattern has no better plan to learn right now
        declines_until_gather--;
      } else if(wm >= Barrier::MAX_PHASES) {
        // R5-10(a): there is no generation after the last phase to declare.
        //  Minting one anyway allocated a record no handle can ever name - and
        //  the gather_gen rides the trigger notification, so every SUBSCRIBER
        //  minted the same unreachable record.  advance_barrier already refuses
        //  to go past MAX_PHASES; this is the same edge, reached from inside.
        log_barrier.info() << "not declaring a gathering generation past the last"
                           << " phase: " << me << " wm=" << wm;
      } else {
        const gen_t gather_gen = wm + 1;
        Generation *ng = get_generation_locked(gather_gen);
        if(!ng->flushing) {
          counters.gathering_declared++;
          log_barrier.info() << "declaring gathering generation: " << me
                             << " gen=" << gather_gen;
        }
        gather_declared_for = gather_gen;
        enter_flush_locked(*ng, gather_gen, sends);
        // R5-04(a): enter_flush_locked returns early when the generation is
        //  ALREADY flushing, skipping the 'plan_rebuild_pending = true' that
        //  makes the trigger answer this declaration - so the declaration was
        //  never answered and 'gather_declared_for' leaked to a later generation.
        if(owner == Network::my_node_id) {
          plan_rebuild_pending = true;
        }
      }
      return;
    }

    // THE DECLARATION SUCCEEDED.  Evidence is complete, so whatever happens to
    //  the plan below - installed, skipped as identical, declined as
    //  over-predicting - the gathering generation did its job and must not
    //  cause a retirement later.  Clearing this ONLY on the install path left
    //  it set on the identical-plan skip, so a successful gathering was punished
    //  with a retirement at the next decline and the exponential backoff could
    //  never exceed 1 - re-creating the broadcast storm the backoff exists to
    //  stop (adversarial review).
    //
    // R5-15: remember whether this rebuild ANSWERED a declaration.  The backoff
    //  means "gathering keeps reproducing the plan I have"; a planless startup
    //  generation reproduces it too, and letting those count saturated the
    //  backoff at 32 before any deviation had happened.
    const bool answered_declaration = (gather_declared_for != 0);
    gather_declared_for = 0;

    // R5-04(d): moved below the partial-evidence branch.  A flush map holding
    //  only a bypassing node yields gathered > 0 with total == 0, and returning
    //  above skipped the decline, the declaration, and this clear.
    if(total <= 0) {
      return;
    }

    // THE INVARIANT, measured against the count this plan's FIRST generation
    //  will actually be waiting for - not against 'base_arrival_count', which a
    //  NEGATIVE alteration (rule 9) puts above the truth.  A later positive
    //  alteration only raises expected(), which is the safe direction.
    //
    // R2-04: a later NEGATIVE one does not save us by itself.  Rule 9 retires
    //  the plan when the alteration is ISSUED, not when its generation
    //  arrives, so the rebuild that follows was checked against a count the
    //  decrease had not reached yet and stayed installed when it did.  The
    //  plan's LIFETIME is bounded instead - retire_at_count_step_locked()
    //  on the trigger path retires it before the generation the decrease
    //  takes effect at - so this test only has to fit the count at
    //  'plan_from'.  Testing the minimum over every future breakpoint would
    //  also be safe, but one far-future decrease would then decline every
    //  rebuild until it landed and leave the barrier fully eager for the whole
    //  interval (adversarial review).
    // R8-01 weighed 'total' plus the excluded share here, because 'total'
    //  summed only the nodes the plan PUT IN THE TREE.  With N2 there are no
    //  excluded nodes, so 'total' is the plan's whole prediction.
    const gen_t plan_from = generation.load() + 1;
    const int64_t expected = expected_locked(plan_from);
    if(total > expected) {
      counters.plan_rebuilds_declined++;
      counters.over_predict_declines++;
      // WARNING, NOT INFO, AND ONCE PER PROCESS.  As of round 11 this branch has
      //  no known reachable scenario: every way the gathered evidence can
      //  over-predict the generation the plan would govern needs the count to
      //  drop between the gathered generation and that one, which is a step at
      //  'watermark + 1' or a step absorbed above the gathered generation in the
      //  same drain - and check_triggers_locked's discard covers both, firing
      //  BEFORE this function is reached.  Measured: the 'noovpred' arm no
      //  longer breaks the 'overpred' probe, and 'overpred' reports
      //  over_predict_declines=0 with stale_evidence_discarded=1.
      //
      //  The check is KEPT as defence in depth - "no scenario is known" is not
      //  "no scenario exists" and this costs one comparison - but a guard that
      //  nothing can reach is a guard nothing is testing, so it has to be able
      //  to SAY when it fires.  'info' is off by default and dump_counters only
      //  reports barriers with remote traffic, so a hit in the field would have
      //  been invisible.  This warns at default level instead, and says what to
      //  do with the sighting.
      //
      //  ONE-SHOT, because the unreachability claim might be wrong: if it is,
      //  this could fire on every gathering of a long run, and a flood would be
      //  worse than silence.  The per-barrier count stays in
      //  'over_predict_declines' for attribution; the warning is the alarm.
      {
        static atomic<bool> warned(false);
        bool expected_false = false;
        if(warned.compare_exchange(expected_false, true)) {
          log_barrier.warning()
              << "barrier plan rebuild declined for OVER-PREDICTING, which round"
                 " 11 believed unreachable: "
              << me << " sum=" << total << " expected=" << expected
              << " - the G11-01 discard in check_triggers_locked was expected to"
                 " have thrown this evidence away first.  This is not a failure"
                 " and the generation is safe; it means the branch IS reachable"
                 " and needs a probe.  Please report it with the workload's"
                 " arrival pattern.  Further occurrences are counted in"
                 " 'over_predict_declines' and not warned about again.";
        }
      }
      log_barrier.info() << "declining barrier plan rebuild (would over-predict): " << me
                         << " sum=" << total << " expected=" << expected;
      return;
    }

    // IMPLEMENTATION_PLAN section 5 - PLAN REBUILD FREQUENCY.  Counted past the
    //  declines, so it measures plans actually installed: a steady workload
    //  should build one and then stop.
    // THE IDENTICAL-PLAN SKIP (section 11.5).  Under an ALTERNATING pattern -
    //  no single plan fits, e.g. every odd generation deviates the same way -
    //  each gathering generation reproduces the plan already installed, and
    //  installing it would buy an invalidate+newplan broadcast per rebuild for
    //  nothing (measured: 65 rebuilds per 128 generations on the OVER probe).
    //  A 64-bit hash stands in for the last plan; on a match the install is
    //  skipped and the GATHERING BACKOFF doubles, so an adversarial pattern
    //  decays to the pre-gathering behaviour (deviating generations flush,
    //  conforming ones aggregate) instead of gathering forever.  A pattern
    //  shift that produces a DIFFERENT plan resets the backoff, so a genuine
    //  step-change still converges immediately.
    {
      uint64_t h = 0x9E3779B97F4A7C15ull;
      // S4: fold the owner's own amount explicitly.  It used to ride along as
      //  quota[0]; now that index 0 is always zero, leaving it out would make
      //  a plan whose ONLY change is the owner's own count hash identical to
      //  its predecessor - the install would be skipped as a repeat and the
      //  owner's quota would never update again.  Exactly the R7-01 failure,
      //  one node over.
      h = (h ^ static_cast<uint64_t>(own_quota)) * 0x100000001B3ull;
      for(size_t i = 0; i < tv.size(); i++) {
        h = (h ^ static_cast<uint64_t>(tv[i])) * 0x100000001B3ull;
        h = (h ^ static_cast<uint64_t>(quota[i])) * 0x100000001B3ull;
      }
      // R7-01: THE EXCLUDED NODES' AMOUNTS ARE PART OF THE PLAN.  They were
      //  not in this hash, and an excluded node contributes no tv/quota
      //  entry, so its count could change by any amount and leave the hash
      //  identical - the install was then skipped as a repeat and the amount
      //  the owner had recorded never updated again.  The first generation's
      //  transient count became the barrier's permanent idea of the steady
      //  pattern, so the pattern that actually repeats could never be
      //  learned, and every generation of it read as a deviation.
      //
      //  N2 removed the exclusions this used to fold in, so there is nothing
      //  left to add beyond the tree's own shape and amounts.
      // B03: the hash asks "same as the last plan I computed", but the question is
      // "is the plan the nodes hold still live".  After an alteration the rebuild
      // reproduces it exactly, and skipping leaves everyone invalidated for good.
      // R5-02: TWO slots, not one.  An alternating pattern swaps between two
      //  plans, so each rebuild differs from the immediately preceding one while
      //  teaching nothing new; a single slot read every swap as a brand-new plan
      //  and reset the backoff for the life of the barrier.
      const bool plan_is_new =
          (my_epoch == 0) || ((h != last_plan_hash) && (h != prev_plan_hash));
      if(!plan_is_new) {
        // R5-02/R5-15: the gathering reproduced a plan we already had, so it
        //  taught us nothing - and that is true whether the install is skipped
        //  or has to go out again.  Only a gathering we actually DECLARED may
        //  advance the backoff.
        // P4 - WHY THE BACKOFF ADVANCES ON *EITHER* SLOT MATCH, MEASURED.
        //  'plan_is_new' is false for a match against EITHER of R5-02's two
        //  hash slots, and the backoff advances on both.  That looks wrong,
        //  because the two matches mean opposite things:
        //
        //    h == last_plan_hash : the gathering reproduced the LIVE plan.
        //        Nothing to install, nothing to learn - backing off is plainly
        //        right, and this is the broadcast storm the backoff damps.
        //    h == prev_plan_hash : the nodes hold the OTHER plan, so this
        //        gathering found something worth installing and the
        //        confirmation below needs one more gathering to install it.
        //        Advancing the backoff here starves that gathering.
        //
        //  THE CONSEQUENCE IS REAL.  A cycle A^R B^R never reaches the fast
        //  path at any run length.  Measured with cycleN, 8 ranks, radix 2,
        //  flush episodes per generation against the 1/R re-learn baseline:
        //
        //    R         1     2     3     4     6     8
        //    measured  0.54  0.50  0.54  0.50  0.42  0.42
        //    1/R       1.00  0.50  0.33  0.25  0.17  0.12
        //    rebuilds  0.00  0.04  0.00  0.04  0.04  0.04
        //    declined  0.50  0.42  0.46  0.42  0.38  0.33
        //
        //  Flat in R, and at R=8 worse than remembering nothing at all.  An
        //  alternating pattern matches 'prev' at every switch and so never
        //  produces a 'new' plan: the backoff runs to 32, gatherings fall 32
        //  deviations apart, the two-gathering confirmation cannot complete
        //  inside one run, and the other phase flushes for the barrier's life.
        //  Against P2/P4 - which count a cycle with runs of eight as a pattern
        //  that repeats, and owe a repeating pattern the fast path - that is a
        //  genuine gap, recorded in RULINGS.md rather than explained away.
        //
        //  BUT GATING THE ADVANCE ON 'h == last_plan_hash' MAKES IT WORSE, and
        //  this was measured rather than argued.  With that one condition
        //  added (and nothing else changed):
        //
        //    R         1     2     3     4     6
        //    after     0.54  0.67  0.54  1.00  0.67
        //    rebuilds  0.00  0.17  0.04  0.25  0.17
        //
        //  Worse at every R that changed, and rebuilds/gen rose with it.  The
        //  reason is that an install is NOT cheap: it retires the live plan
        //  with an invalidation broadcast down the old tree and re-installs a
        //  new epoch, so admitting the extra gatherings converts declined
        //  gatherings into plan CHURN, and the churn costs more than leaving
        //  the plan pinned and flushing the deviating phase.  The decay to
        //  'deviating generations flush' really is the cheaper option here.
        //
        //  So DO NOT 'fix' this by letting the prev-match gathering through.
        //  Closing the gap needs a mechanism where a node can hold more than
        //  one live plan and switch between them WITHOUT an invalidate and
        //  re-install round trip - plan caching keyed by epoch at the nodes -
        //  not merely more frequent gatherings.  cycleN measures the curve and
        //  guards it against regression; see RULINGS.md P4, which fixes no
        //  value of N deliberately and records this as an open measurement.
        if(answered_declaration) {
          gather_backoff = (gather_backoff == 0)
                               ? 1
                               : ((gather_backoff < 32) ? (gather_backoff * 2) : 32);
          declines_until_gather = gather_backoff;
        }
        if(!plan_retired_locked()) {
          // R6-01 - SKIP ONLY WHAT THE NODES ALREADY HOLD.  'plan_is_new' is
          //  false for a match against EITHER slot, because that is the right
          //  test for the backoff.  It is the wrong test for the install: a
          //  match against 'prev' means the nodes hold something ELSE, and
          //  skipping leaves them there.  A pattern that goes A -> B -> A
          //  matched 'prev' at every gathering, so plan B stayed live and the
          //  owner flushed every generation for the rest of the barrier's
          //  life.
          if(h == last_plan_hash) {
            // THE REPEAT WATCH IS ABOUT THE *PRECEDING* GATHERING, so this
            //  gathering clears it.  'repeat_plan_hash' means "the gathering
            //  before this one proposed exactly this plan", which is what makes
            //  the two-gathering confirmation below a confirmation; nothing
            //  cleared it on this path, so a watch armed for plan A survived
            //  any number of intervening gatherings that reproduced the live
            //  plan B, and the next single gathering of A matched it and
            //  installed A ON SIGHT.  Round 10 measured that: after a long
            //  quiet run on B, a TWO-GENERATION hiccup of A installed A, and
            //  B's return then cost eight flushes and another rebuild
            //  (R10-04/PF-8).  An install already clears it, below; this is the
            //  other way out of this block.
            repeat_plan_hash = 0;
            counters.identical_plans_skipped++;
            log_barrier.info() << "skipping identical barrier plan: " << me
                               << " gen=" << generation.load()
                               << " backoff=" << gather_backoff;
            return;
          }
          // A 'prev' match: worth installing, but not on sight.  Installing
          //  every one of them churns an alternating pattern, which is what
          //  the second slot is for.  Require the same plan from two
          //  gatherings running - a pattern that has RETURNED keeps proposing
          //  it, one that is ALTERNATING does not.
          if(h != repeat_plan_hash) {
            repeat_plan_hash = h;
            counters.identical_plans_skipped++;
            log_barrier.info() << "deferring a returning barrier plan: " << me
                               << " gen=" << generation.load()
                               << " backoff=" << gather_backoff;
            return;
          }
        }
        // B03 - identical AND retired, so it has to go out again.  Counted separately
        // from plan_rebuilds because it is the proof this path ran: P_REALTER's
        // acceptance check reads it.  R5-02: re-installing is NOT evidence that the
        // plan was new, so the backoff above stands.
        counters.plan_reactivations++;
      } else {
        gather_backoff = 0;
        declines_until_gather = 0;
      }
      // EVERY path that reaches here INSTALLS h, including the reactivation of a
      //  plan that is not the most recent one, so the record of what the nodes
      //  hold has to move with it.  Shift only on a real change, or an identical
      //  reactivation would overwrite the second slot with its own value and
      //  forget the oscillation it exists to remember.
      //
      // ... UNLESS THE EVIDENCE HAD BYPASSED ARRIVALS IN IT.  Such a plan leaves
      //  out a node that is off the tree only until the generation an alteration
      //  named has triggered, so it is about to be replaced again - and if the
      //  shares are what they were, by the plan it is replacing now.  Remembering
      //  that one as 'prev' made the return look like half of an oscillation: it waited
      //  for two gatherings and doubled the backoff, every time.  One rank raising the
      //  count for a single generation in every twenty kept the tree down for most of the
      //  other nineteen (round 12, 'netzero -variant 1').
      if(h != last_plan_hash) {
        prev_plan_hash = evidence_bypassed ? 0 : last_plan_hash;
        last_plan_hash = h;
      }
      // installing clears the repeat watch: the next return has to prove
      //  itself again
      repeat_plan_hash = 0;
      // gather_declared_for was already cleared when evidence came back complete
    }

    counters.plan_rebuilds++;

    const uint32_t new_epoch = next_epoch++;

    // (2) RULE 6, FORWARD BEFORE FORGETTING.  The invalidation goes down the
    //     tree BEING RETIRED, so its targets come from the CURRENT child list
    //     and are resolved into 'sends' here, before step 3 replaces that list.
    //     'my_epoch' is the epoch being retired, which is what the recipients
    //     compare against.  With no plan yet there is nothing to retire, and a
    //     plan an alteration already retired (rule 9) is not retired twice -
    //     the second invalidation would be dropped as stale anyway.
    if((my_epoch != 0) && (inval_epoch < my_epoch)) {
      sends.fwd_inval_epoch = my_epoch;
      sends.inval_to.insert(sends.inval_to.end(), cur_plan.kids.begin(),
                            cur_plan.kids.end());
    }

    // (3) install the owner's own record.  'inval_epoch = new_epoch - 1' is
    //     what BarrierArrive's Trigger does: the owner is never sent its
    //     own invalidation, so it retires the old epoch itself, which leaves
    //     plan_retired_locked() false and lets it aggregate under the new plan
    //     immediately.
    cur_plan.quota = own_quota;
    cur_plan.inplan = true;
    cur_plan.parent = static_cast<NodeID>(-1);
    cur_plan.kids.clear();
    for(size_t k = 1; (k <= barrier_plan_radix()) && (k < tv.size()); k++) {
      cur_plan.kids.push_back(tv[k]);
    }
    // section 13 - subtree quotas from the heap layout: the parent of index i
    //  is (i-1)/radix, so one reverse pass folds every node's quota into its
    //  ancestors.  The owner's own subtree quota is the whole tree.
    {
      const size_t radix = barrier_plan_radix();
      std::vector<int64_t> sub_q(quota.begin(), quota.end());
      sub_q[0] = own_quota; // S4: index 0 of 'quota' is no longer the amount
      for(size_t i = sub_q.size(); i-- > 1;) {
        sub_q[(i - 1) / radix] += sub_q[i];
      }
      cur_plan.subtree_quota = sub_q[0];
      cur_plan.kid_subq.clear();
      for(size_t k = 1; (k <= radix) && (k < sub_q.size()); k++) {
        cur_plan.kid_subq.push_back(sub_q[k]);
      }
    }
    my_epoch = new_epoch;
    inval_epoch = new_epoch - 1;

    // section 13 - THE SWITCH-TIME AUDIT (MCGateMove, MCGateDemote) and the
    //  owner-side flush re-fan (the non-owner half lives in apply_plan_locked
    //  step 4).  The receipt valve judges a report against the plan CURRENT at
    //  delivery, but installing this plan can make an already-accepted value
    //  deviant retroactively: a total that was exactly what the old plan
    //  predicted (a stowaway count inside a legitimate chain), or a sender the
    //  new plan no longer lists under the owner at all.  No further report
    //  ever arrives to re-run the receipt test, so the owner re-judges its
    //  accepted values HERE, and flushes the generations that no longer add
    //  up.  Already-flushed generations are re-announced to the new child
    //  list for the same reason apply_plan_locked re-fans: a flush fan is a
    //  snapshot of the fanning node's kid list.
    {
      const gen_t watermark = generation.load();
      for(std::map<gen_t, Generation *>::const_iterator git = generations.begin();
          git != generations.end(); ++git) {
        if(git->first <= watermark) {
          continue;
        }
        Generation *ng = git->second;
        if(ng->flushing) {
          if(!cur_plan.kids.empty()) {
            sends.flushes.push_back(PendingFlush());
            PendingFlush &pf = sends.flushes.back();
            pf.gen = git->first;
            pf.to.insert(pf.to.end(), cur_plan.kids.begin(), cur_plan.kids.end());
          }
          continue;
        }
        bool deviant = false;
        for(std::map<NodeID, Generation::ChildReport>::const_iterator cit =
                ng->child_acc.begin();
            !deviant && (cit != ng->child_acc.end()); ++cit) {
          if(cit->second.total <= 0) {
            continue;
          }
          size_t ki = 0;
          while((ki < cur_plan.kids.size()) && (cur_plan.kids[ki] != cit->first)) {
            ki++;
          }
          deviant =
              (ki == cur_plan.kids.size()) || (cit->second.total > cur_plan.kid_subq[ki]);
        }
        if(deviant) {
          counters.owner_valve_flushes++;
          enter_flush_locked(*ng, git->first, sends);
        }
      }
    }

    // (4) DISTRIBUTION (section 11.4): each child is sent ITS OWN SUBTREE, not
    //     just an epoch number - its quota, its child list, and recursively
    //     everything below it - because it has to be able to forward its own
    //     children's records without asking anyone.
    if(tv.size() > 1) {
      sends.fwd_plan_epoch = new_epoch;
      for(size_t k = 1; (k <= barrier_plan_radix()) && (k < tv.size()); k++) {
        sends.plan_to.push_back(PendingPlan());
        PendingPlan &pp = sends.plan_to.back();
        pp.to = tv[k];
        encode_plan_subtree(k, tv, quota, barrier_plan_radix(), pp.payload);
      }
    }

    // (5) FLUSH EVERY GENERATION THAT STRADDLES THE SWITCH.
    //
    //     BarrierArrive's RecvInvalidate puts every untriggered generation the
    //     node HAS STATE ON into eager flush at every node it reaches
    //     (SubtreeKnown > 0, :452-456), and nothing takes it off again before
    //     the trigger (RecvNewPlan leaves 'flushing' UNCHANGED, :510-514).
    //     What that buys is the generations already IN FLIGHT when the tree
    //     changed:
    //     their counts were accumulated for the old shape, and the node the new
    //     shape gives them to may have no record of them, no arrival of its own
    //     yet, and a child-wait on a child that has already discharged that
    //     generation to its OLD parent and will never speak again.
    //
    //     The invalidation covers that at each node for the generations that
    //     node has a record for.  This covers it for the generations the OWNER
    //     has a record for - which is where a subtree total that was forwarded
    //     BEFORE the switch ends up - and it fans down the NEW child list, so
    //     it reaches nodes that were nowhere near the old tree.  Together with
    //     'saw_direct' (which makes a straddling report announce itself all the
    //     way here rather than dying at a below-quota relay) that is every
    //     generation any node can be sitting on.
    //
    //     This deliberately does NOT go through enter_flush_locked().  That
    //     function is idempotent per generation - which is what terminates the
    //     fan-out - so for a generation the owner was ALREADY flushing (the
    //     usual case, since a 'direct' for it is often what motivated this
    //     rebuild in the first place) it would do nothing at all, and the
    //     announcement it did send went to the child list that has just been
    //     replaced.  The whole point here is to re-announce down the NEW one.
    //     It also avoids enter_flush_locked's plan_rebuild_pending side effect:
    //     these flushes are the CONSEQUENCE of a rebuild, not a reason for
    //     another one.  The owner never reports, so there is nothing else in
    //     that function this needs.
    if(!cur_plan.kids.empty()) {
      const gen_t watermark = generation.load();
      for(std::map<gen_t, Generation *>::iterator it = generations.begin();
          it != generations.end(); ++it) {
        if(it->first <= watermark) {
          continue;
        }
        // ONLY GENERATIONS WITH STATE OR ALREADY IN FLUSH.  The spec's only
        //  plan-switch flush is per-node at RecvInvalidate, conditioned on
        //  SubtreeKnown > 0 (BarrierArrive :452-456); a no-activity generation is
        //  governed by the plan record alone (BarrierArrive RecvInvalidate), so
        //  converting it to eager mode here forfeits its aggregation for nothing.  A
        //  record CAN exist with zero state - add_waiter creates one for any future
        //  generation a local task waits on - and it is skipped.
        //
        // A record that is ALREADY FLUSHING is re-fanned even with no counts
        //  yet: a count-free flush signal (retroactive case 3) can reach the
        //  owner before the counts it announces, and this loop is the ONLY
        //  re-announcement down the NEW child list - enter_flush_locked's
        //  idempotence means no later signal for this generation will ever
        //  fan again.
        // ... and R3-07: any generation whose BYPASSED arrivals already
        //  exceed the NEW plan's slack.  It has no tree state to show for
        //  them, but the new tree cannot reach its predicted total either.
        const bool over_slack =
            (it->second->ts_acc + static_cast<int64_t>(cur_plan.subtree_quota)) >
            expected_locked(it->first);
        if((it->second->subtree_known() <= 0) && !it->second->flushing && !over_slack) {
          continue;
        }
        if(over_slack && (it->second->subtree_known() <= 0) && !it->second->flushing) {
          counters.slack_install_flushes++; // T-2: this half had no counter at all
        }
        if(!it->second->flushing) {
          it->second->flushing = true;
          counters.flush_episodes++;
        }
        sends.flushes.push_back(PendingFlush());
        PendingFlush &pf = sends.flushes.back();
        pf.gen = it->first;
        pf.to.insert(pf.to.end(), cur_plan.kids.begin(), cur_plan.kids.end());
      }
    }

    log_barrier.info() << "built barrier plan: " << me << " epoch=" << new_epoch
                       << " nodes=" << tv.size() << " arrivals=" << total
                       << " own_quota=" << cur_plan.quota
                       << " kids=" << cur_plan.kids.size();
  }

  // 'mutex' must NOT be held (S2).  Reads only its argument and immutable
  //  members (S3).
  void BarrierImpl::emit_pending_sends(const PendingSends &sends)
  {
    if(sends.report.to != static_cast<NodeID>(-1)) {
      emit_report(sends.report);
    }
    for(std::vector<PendingReport>::const_iterator it = sends.more_reports.begin();
        it != sends.more_reports.end(); ++it) {
      emit_report(*it);
    }

    for(std::vector<PendingFlush>::const_iterator fit = sends.flushes.begin();
        fit != sends.flushes.end(); ++fit) {
      for(std::vector<NodeID>::const_iterator it = fit->to.begin(); it != fit->to.end();
          ++it) {
        log_barrier.info() << "sending barrier flush: " << me << "/" << fit->gen
                           << " dest=" << *it;
        BarrierFlushMessage::send_request(*it, me.id, fit->gen);
      }
    }

    // rule 8 - the alteration and the bypassed arrival both go STRAIGHT TO THE
    //  OWNER.  'owner' is write-once, so reading it here honours S3.
    if(sends.has_alter) {
      log_barrier.info() << "sending barrier alter: " << me << "/" << sends.alter.gen
                         << " delta=" << sends.alter.delta << " ts=" << sends.alter.ts
                         << " prev_ts=" << sends.alter.prev_ts
                         << " anc_ts=" << sends.alter.anc_ts << " dest=" << owner;
      BarrierAlterMessage::send_request(owner, me.id, sends.alter.gen, sends.alter.delta,
                                        sends.alter.ts, sends.alter.prev_ts,
                                        sends.alter.anc_ts);
    }

    if(sends.has_ts_arrival) {
      log_barrier.info() << "sending barrier ts arrival: " << me << "/"
                         << sends.ts_arrival.gen << " val=" << sends.ts_arrival.val
                         << " ts=" << sends.ts_arrival.ts
                         << " local_ts=" << sends.ts_arrival.local_ts
                         << " dest=" << owner;
      BarrierTsArrivalMessage::send_request(
          owner, me.id, sends.ts_arrival.gen, sends.ts_arrival.val, sends.ts_arrival.ts,
          sends.ts_arrival.local_ts, sends.ts_arrival.poisoned);
    }

    if(sends.fwd_inval_epoch != 0) {
      for(std::vector<NodeID>::const_iterator it = sends.inval_to.begin();
          it != sends.inval_to.end(); ++it) {
        log_barrier.info() << "sending barrier invalidate: " << me
                           << " epoch=" << sends.fwd_inval_epoch << " dest=" << *it;
        BarrierInvalidateMessage::send_request(*it, me.id, sends.fwd_inval_epoch);
      }
    }

    if(sends.fwd_plan_epoch != 0) {
      for(std::vector<PendingPlan>::const_iterator it = sends.plan_to.begin();
          it != sends.plan_to.end(); ++it) {
        log_barrier.info() << "sending barrier newplan: " << me
                           << " epoch=" << sends.fwd_plan_epoch << " dest=" << it->to
                           << " bytes=" << it->payload.size();
        BarrierNewPlanMessage::send_request(it->to, me.id, sends.fwd_plan_epoch,
                                            it->payload.data(), it->payload.size());
      }
    }

    // NOTIFICATION_PROTOCOL action T - the multicast notification.  Every byte
    //  of it, INCLUDING THE TARGET SET, was materialised inside the critical
    //  section (S3): the target set is the pre-shrink snapshot, so nothing that
    //  has happened to 'sub_set' since can strand a departing node.
    if(sends.notify.valid) {
      log_barrier.info() << "sending barrier notify: " << me << "/" << sends.notify.prev
                         << " -> " << sends.notify.wm << " sv=" << sends.notify.set_ver
                         << " targets=" << sends.notify.targets.size()
                         << " pois=" << sends.notify.poison.size()
                         << " dep=" << sends.notify.departing.size();
      BarrierNotifyMessage::send_request(sends.notify.targets, me.id, sends.notify.wm,
                                         sends.notify.prev, sends.notify.gather_gen,
                                         sends.notify.set_ver, sends.notify.poison,
                                         sends.notify.departing);
    }

    // NOTIFICATION_PROTOCOL rule 8 - the departure intent.  UNICAST to the
    //  owner, deliberately not aggregated up the multicast ack tree (that tree
    //  carries no payload today, and adding one for a single speculative user
    //  is out of scope).  'owner' is write-once, so reading it here honours S3.
    if(sends.has_depart) {
      log_barrier.info() << "sending barrier depart: " << me << " dest=" << owner;
      BarrierDepartMessage::send_request(owner, me.id, Network::my_node_id);
    }

    // NOTIFICATION_PROTOCOL rule 5 - the pull.  'owner' is write-once, so
    //  reading it here honours S3.
    if(sends.has_subscribe) {
      log_barrier.info() << "subscribing to barrier "
                         << make_barrier(sends.subscribe_need)
                         << " lk=" << sends.subscribe_lk << " dest=" << owner;
      BarrierSubscribeMessage::send_request(owner, me.id, sends.subscribe_need,
                                            sends.subscribe_lk, Network::my_node_id);
    }
  }

  void BarrierImpl::emit_report(const PendingReport &r)
  {
    log_barrier.info() << "sending barrier " << (r.is_direct ? "direct" : "report")
                       << ": " << me << "/" << r.gen << " val=" << r.val
                       << " dest=" << r.to << " map=" << r.flush_map.size()
                       << " poisoned=" << r.poisoned;
    BarrierReportMessage::send_request(r.to, me.id, r.gen, r.val, Network::my_node_id,
                                       r.is_direct, r.poisoned, r.flush_map.data(),
                                       r.flush_map.size());
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL - poison, the watermark, and the pull.
  //

  // LOCK FREE (decision Q3/D7), and identical to
  //  GenEventImpl::is_generation_poisoned.  The acquire load of the count
  //  synchronises with the release store in add_poison_locked, so every slot
  //  below the observed count was written before that store; slots are
  //  append-only and never rewritten, so a concurrent later append can only
  //  extend the array beyond where this scan stops.
  bool BarrierImpl::is_generation_poisoned(gen_t gen) const
  {
    const int npg_cached = num_poisoned_generations.load_acquire();
    if(REALM_LIKELY(npg_cached == 0)) {
      return false;
    }
    for(int i = 0; i < npg_cached; i++) {
      if(poisoned_generations[i] == gen) {
        return true;
      }
    }
    return false;
  }

  // Caller MUST hold 'mutex'.  Idempotent - a notification and a subscribe
  //  reply can both name the same generation, and rule 5's "merge, never
  //  substitute" makes duplicates the normal case rather than the exception.
  void BarrierImpl::add_poison_locked(gen_t gen)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(is_generation_poisoned(gen)) {
      return;
    }
    const int npg = num_poisoned_generations.load();
    if(npg >= POISONED_GENERATION_LIMIT) {
      // decision Q3: there is no representation that stays lock-free past the
      //  cap, and silently forgetting a poisoned generation would wake a waiter
      //  with the wrong poison status - one of the three failure modes this
      //  protocol exists to prevent.
      log_barrier.fatal() << "barrier poisoned more than " << POISONED_GENERATION_LIMIT
                          << " times: " << me << "/" << gen;
      std::abort();
    }
    if(poisoned_generations == nullptr) {
      // allocated at full size ONCE and never reallocated, so a lock-free
      //  reader never sees a dangling array
      poisoned_generations = new gen_t[POISONED_GENERATION_LIMIT];
    }
    // plain store - this slot is not published until the count is
    poisoned_generations[npg] = gen;
    num_poisoned_generations.store_release(npg + 1);
  }

  // Caller MUST hold 'mutex'.  tla/STATE_AND_LOCKING.md section 3.5: the poison
  //  slots are published BEFORE the watermark, so a lock-free reader that sees
  //  the new watermark necessarily sees the poison that goes with it.
  void BarrierImpl::publish_watermark_locked(gen_t wm, const gen_t *poison,
                                             size_t num_poisoned,
                                             EventWaiter::EventWaiterList &clean,
                                             EventWaiter::EventWaiterList &poisoned)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    for(size_t i = 0; i < num_poisoned; i++) {
      add_poison_locked(poison[i]);
    }
    generation.store_release(wm);

    // ARRIVAL_PROTOCOL section 8.8 - a non-owner reclaims its own alteration
    //  state here, for the same reason the owner reclaims its in
    //  check_triggers_locked: an arrival can only ever name a breakpoint above
    //  the watermark.
    prune_alter_state_locked(wm);

    while(!generations.empty()) {
      std::map<gen_t, Generation *>::iterator it = generations.begin();
      if(it->first > wm) {
        break;
      }
      if(is_generation_poisoned(it->first)) {
        poisoned.absorb_append(it->second->local_waiters);
      } else {
        clean.absorb_append(it->second->local_waiters);
      }
      delete it->second;
      generations.erase(it);
    }

    // external waiters are signalled INSIDE the outer section - that is what
    //  pairs with the hand-over-hand handoff in external_wait
    if(has_external_waiters) {
      has_external_waiters = false;
      AutoLock<KernelMutex> al2(external_waiter_mutex);
      external_waiter_condvar.broadcast();
    }
  }

  // the model's 'waiting[n] # {}'
  //
  // BarrierNotify evaluates rule 6 over the waiter set AFTER the watermark has
  //  moved - 'w2 == { g \in waiting[m.to] : g > nk }' in BarrierNotify - and 'waiting[n]'
  //  loses a generation only when 'known[n]' actually REACHES it.  Every test
  //  below is therefore against the CURRENT watermark, and every consultation
  //  has to leave a trace that survives one.
  //
  // 'gen_subscribed' is that trace, and it is the only one an external waiter
  //  or a bare Event::subscribe() leaves:
  //
  //   * external_wait / external_timedwait push nothing into any
  //     'local_waiters' list; they set 'has_external_waiters', which is a
  //     WAKE-UP LATCH that publish_watermark_locked CLEARS when it broadcasts.
  //     Both rule-6 sites run publish_watermark_locked earlier in the SAME
  //     critical section, and the woken thread cannot re-arm the latch until
  //     that section releases 'mutex' - so reading the latch there is a
  //     guaranteed false negative, and the node is dropped from the subscriber
  //     set holding a waiter that will never be told (NoStranded, :261).
  //   * subscribe() records nothing else at all: a node that subscribes and
  //     then polls has_triggered() - which is the documented use of
  //     Event::subscribe, and is the lock-free carve-out that deliberately
  //     records no consultation - would otherwise be invisible here.
  //
  // It is an OVER-approximation: remove_waiter does not lower it, so a node can
  //  stay subscribed longer than it strictly needs to.  That costs bandwidth
  //  and never correctness, which is the same asymmetry rule 3 rests on.
  bool BarrierImpl::has_waiters_locked(void) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(has_external_waiters) {
      return true;
    }
    const gen_t watermark = generation.load();
    if(gen_subscribed.load() > watermark) {
      return true;
    }
    for(std::map<gen_t, Generation *>::const_iterator it = generations.begin();
        it != generations.end(); ++it) {
      if(it->first <= watermark) {
        continue;
      }
      if(!it->second->local_waiters.empty()) {
        return true;
      }
    }
    return false;
  }

  BarrierImpl::gen_t BarrierImpl::subscribe_need_locked(void) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const gen_t watermark = generation.load();
    const gen_t needed = gen_subscribed.load();
    return (needed > watermark) ? needed : (watermark + 1);
  }

  // NOTIFICATION_PROTOCOL action C step 4.  No rule-7 guard: the model's
  //  Consult (BarrierNotify:122-126) has none, because 'member' moving to
  //  PENDING is what suppresses the duplicate.  Guarding this on
  //  'pull_outstanding' instead would let a consultation for a higher
  //  generation be swallowed by an in-flight pull that does not cover it.
  void BarrierImpl::consult_subscribe_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // RULE 8 step 3 - THE CONSULTATION SIGNAL, recorded BEFORE any early out.
    //  A consultation that needs no message is still evidence that this node
    //  cares about the barrier, and the idle counter is the only thing keeping
    //  it in the owner's set.  This is also the whole of the signal for
    //  external_wait / external_timedwait, which reach it through subscribe().
    note_consultation_locked();

    if(owner == Network::my_node_id) {
      return;
    }
    if(member != MEMBER_NO) {
      // R5-08: a bookkeeping pull may already be in flight (MEMBER_PENDING).
      //  The application consulting now IS the rejoin; returning without
      //  recording it left the reply with nothing to judge, so a real churn
      //  episode went uncounted and a stale 'last_depart_wm' survived.
      //  note_rejoin_deferred_locked self-guards on both.
      if(member == MEMBER_PENDING) {
        note_rejoin_deferred_locked();
      }
      return;
    }
    // rule 8 - coming back after having asked to leave is a rejoin, but its
    //  churn judgment waits for the reply: this node's own watermark froze
    //  when it departed, so only the owner's clock can say how long it was
    //  really gone
    note_rejoin_deferred_locked();
    member = MEMBER_PENDING;
    pull_outstanding = true;
    pull_deferred = false;
    sends.has_subscribe = true;
    sends.subscribe_lk = generation.load();
    sends.subscribe_need = subscribe_need_locked();
  }

  // NOTIFICATION_PROTOCOL action N step 5 - the RECOVERY pull, rule 7 gated.
  void BarrierImpl::record_pull_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(owner == Network::my_node_id) {
      return;
    }
    if(pull_outstanding) {
      // RULE 7 - at most one outstanding pull.  The in-flight subscribe carries
      //  an 'lk' at or below what a new one would, so its reply is a superset
      //  of what this pull would ask for... but only until the OWNER consumes
      //  it.  'pull_outstanding' stays set until the reply lands, which is
      //  longer than the model's window, so the request is remembered and
      //  re-issued there rather than dropped.
      pull_deferred = true;
      return;
    }
    pull_outstanding = true;
    pull_deferred = false;
    sends.has_subscribe = true;
    sends.subscribe_lk = generation.load();
    sends.subscribe_need = subscribe_need_locked();
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL rule 8 - DEPARTURE HYSTERESIS.
  //
  // PERFORMANCE ONLY, and the one part of either protocol that is deliberately
  //  NOT MODELLED (NOTIFICATION_PROTOCOL section 8.2).  BarrierNotify lets
  //  'Depart' fire on any eligible node at any time and lets 'Trigger' apply
  //  ANY subset of the collected requests, which is strictly more general than
  //  any tuning - so no choice of K, J or shrink policy can be wrong, and
  //  nothing below can produce anything worse than wasted bandwidth.  What
  //  carries correctness is rule 6 (a node removed while holding a waiter
  //  re-subscribes at once, verified) and the pull path, which has to exist
  //  anyway.
  //

  // Action C step 3 - THE CONSULTATION SIGNAL.
  //
  // Idleness is measured as the WATERMARK DELTA since this node last consulted
  //  the barrier, NOT as a count of notifications received.  That distinction
  //  is the point: the owner coalesces a whole contiguous run of triggers into
  //  a single delta notification whenever it can (action T), so counting
  //  messages would make a busy barrier look idle exactly when it is busiest.
  //
  // Consulting is add_waiter, subscribe, and external_wait / external_timedwait
  //  (which reach this through subscribe).  It is emphatically NOT
  //  has_triggered(): that stays one lock-free acquire load with no member
  //  write of any kind, and putting this signal on it is the regression
  //  tla/STATE_AND_LOCKING.md section 4 spells out.  Every caller of this
  //  function is already holding 'mutex' for other reasons.
  void BarrierImpl::note_consultation_locked(void)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    last_consult_wm = generation.load();
    consulted_since_join = true;
    // whatever this node asked for while it believed itself idle, it is not
    //  idle now.  This is also what makes a DECLINED request eventually
    //  retryable without any acknowledgement from the owner.
    depart_outstanding = false;
  }

  // A node that had asked to leave wants back in.  This is the first metric
  //  IMPLEMENTATION_PLAN section 5 asks for ("leave->rejoin cycles per
  //  barrier; near zero is the expectation"), and it is the same signal the
  //  adaptation uses: a node that comes back has told us K was too small for
  //  this barrier's access pattern, so K doubles.
  //
  // 'last_depart_wm' is the guard, so a node that has never asked to leave -
  //  including one subscribing for the very first time - is never counted.
  //
  // ANY RETURN IS CHURN, WHATEVER THE GAP (M-32).  This used to require the
  //  return to land within DEPART_CHURN_WINDOW generations of the departure,
  //  on the reasoning that a node which stays away longer is not churning and
  //  must not be penalised.  That reasoning has one failure mode and it is
  //  unbounded: a process that CONSULTS on a fixed period LONGER than the
  //  window departs and returns for ever, N-1 of them in the same generation,
  //  because the backoff that exists for exactly this case can only grow if
  //  the detector fires and the detector can only fire if the backoff has
  //  already grown.  Round 10 measured 68 subscribes and 61 departures over
  //  400 generations at 8 ranks with a period of 80 (PF-6).
  //
  //  Dropping the window converges for EVERY period: K doubles on each return
  //  (8, 16, 32, 64, 128...) until K plus the stagger exceeds the period, at
  //  which point the node is never eligible to depart again - about four
  //  cycles, whatever the period is.
  //
  //  WHAT IT COSTS, and why that is the right side to err on: a node that
  //  genuinely went idle and comes back once in a long while now has K doubled
  //  too, so it stays in the subscriber set for up to DEPART_K_MAX generations
  //  of silence before departing again.  That is notifications it does not
  //  need - and a notification is a multicast whose first-hop count is bounded
  //  by the radix, while a subscribe and a departure are unicasts the owner
  //  handles one after another.  Pruning still happens, on a longer timescale;
  //  it does not stop happening.  The maintainer's ruling: a solution that
  //  errs on the side of remaining subscribed longer, because changing the
  //  notification set is expensive and extra notifications generally are not.
  //
  // THE CLOCK NO LONGER DECIDES ANYTHING, and the machinery that made it
  //  honest is kept for a different reason.  A departed node receives no
  //  notifications, so its own watermark froze at the depart point; judging the
  //  GAP against generation.load() read a delta of ~1 however long the node was
  //  really gone, which is why action C defers its judgment to the subscribe
  //  reply's watermark via 'rejoin_judge_pending' (T4-06).  With no gap to
  //  measure that no longer matters - but 'rejoin_judge_pending' also keeps
  //  the episode COUNT at one per episode, which it still has to do, so it
  //  stays.  'now_wm' survives for the log line only.
  void BarrierImpl::judge_rejoin_locked(gen_t now_wm)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(last_depart_wm == 0) {
      return;
    }
    counters.churn_backoffs++;
    if(depart_K < DEPART_K_MAX) {
      depart_K = ((depart_K * 2) < DEPART_K_MAX) ? (depart_K * 2) : DEPART_K_MAX;
    }
    log_barrier.info() << "barrier departure churn: " << me << " wm=" << now_wm
                       << " asked_to_leave_at=" << last_depart_wm
                       << " new_K=" << depart_K;
    last_depart_wm = 0;
    rejoin_judge_pending = false;
  }

  // This node arrived at 'gen', or altered it.  Either is evidence that it is still
  //  taking part (see 'last_arrive_gen' and consider_departure_locked).
  void BarrierImpl::note_participation_locked(gen_t gen)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(gen <= last_arrive_gen) {
      return;
    }
    last_arrive_gen = gen;
    // AND AN ARRIVAL AFTER A DEPARTURE IS A RETURN (M-32, round 11,
    //  G11-08).  'last_depart_wm' non-zero means this node asked to leave
    //  the notification set and the request has not been judged yet.  An
    //  arrival issued after that is proof the node is still participating,
    //  so the departure was premature and is charged as churn - exactly as
    //  a re-subscribe is.  Without this the only thing that counted as a
    //  return was re-entering the set, so a rank that departs and then goes
    //  on ARRIVING - producers that take turns, a rank that waits once
    //  every few thousand generations - was never judged at all: depart_K
    //  stayed at its initial value, the next quiet stretch asked to leave
    //  again after the same 8 generations, and the leave/rejoin ran for the
    //  life of the barrier.  The backoff could only grow if the detector
    //  fired and the detector could only fire if the node came back, which
    //  is the same circular shape PF-6 found in the churn window.
    //
    //  It does NOT re-subscribe: participating is not the same as needing
    //  to be told, and a rank that only arrives still does not want
    //  notifications.  The only effect is on what the NEXT departure costs.
    if(last_depart_wm != 0) {
      depart_was_bookkeeping = false; // taking part counts either way
      note_rejoin_locked();
    }
  }

  void BarrierImpl::note_rejoin_locked(void)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(depart_was_bookkeeping) {
      depart_was_bookkeeping = false;
      last_depart_wm = 0;
    }
    // 0 is an unambiguous "never asked": a departure cannot fire below
    //  watermark DEPART_K_INITIAL, because the eligibility threshold is at
    //  least K generations of watermark movement.
    if(last_depart_wm == 0) {
      return;
    }
    // a deferred judgment reaches here only if this node was removed AGAIN
    //  while its subscribe was in flight; the episode was already counted at
    //  the consult, so only the judgment runs
    if(!rejoin_judge_pending) {
      counters.leave_rejoin_cycles++;
    }
    judge_rejoin_locked(generation.load());
  }

  void BarrierImpl::note_rejoin_deferred_locked(void)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(depart_was_bookkeeping) {
      depart_was_bookkeeping = false;
      last_depart_wm = 0;
    }
    if(last_depart_wm == 0) {
      return;
    }
    if(rejoin_judge_pending) {
      return; // one episode, one count - the reply will judge it
    }
    counters.leave_rejoin_cycles++;
    rejoin_judge_pending = true;
  }

  // Action N step 6 / action RP - the eligibility test.  It lives where the
  //  WATERMARK MOVES, because that is the unit the idle counter is measured in;
  //  it is not a timer and there is nothing to poll.
  //
  // Every guard here is an optimisation.  The "do not depart while holding a
  //  waiter" one in particular is the model's single NEGATIVE CONTROL: removing
  //  it was checked and found benign, so it is here to reduce churn and for no
  //  other reason.  It is NOT sufficient on its own either - a waiter can be
  //  registered after this fires and before the owner applies the shrink -
  //  which is exactly why rule 6's recovery is the correctness rule.
  void BarrierImpl::consider_departure_locked(PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(owner == Network::my_node_id) {
      // the owner is never in its own subscriber set
      return;
    }
    if(member != MEMBER_YES) {
      // not covered, or a pull is still in flight - either way there is nothing
      //  to give up, and asking to leave while PENDING would race the reply
      //  that is about to add us
      return;
    }
    if(pull_outstanding) {
      // A node that is asking the owner for the watermark is not idle, and
      //  action N step 5 can record a GAP pull without ever moving 'member' off
      //  MEMBER_YES - so without this guard one critical section could emit
      //  both a subscribe and a departure, and whichever the owner happened to
      //  process second would win.  Cleared by the reply, where the test is
      //  re-run, so nothing is lost by waiting.
      return;
    }
    // A NODE HOLDING AN ARRIVAL FLOOR IS NOT IDLE, and leaving while it holds
    //  one is what produced round 9's subscribe/depart storm.  The floor pull
    //  added in that round makes this node a member precisely so the owner can
    //  tell it the watermark; departing in the same breath throws that away,
    //  the floor is still unexpired, so the next arrival pulls again - 96
    //  subscribes and 96 departs over 14 open generations at 8 ranks, measured
    //  in round 10.
    //
    //  The floor is the direct statement of "I am waiting to learn something",
    //  which is the same thing 'pull_outstanding' says one step earlier; the
    //  difference is that the floor outlives the reply.  Clearing it is what
    //  ends the episode, and prune_alter_state_locked does that on the
    //  watermark this membership exists to receive.
    if(!ts_floor.empty()) {
      return;
    }
    if(depart_outstanding) {
      // one request per idle episode.  A DECLINED request is simply never
      //  retried until this node consults again, which is what keeps a machine
      //  full of idle nodes from re-asking every generation.
      return;
    }
    if(has_waiters_locked()) {
      return;
    }
    // B01 - a node holding a backlog of generation records is NOT idle: leaving
    //  would freeze its watermark and the backlog with it.
    //
    // THE BARE CONSTANT HERE, NOT THE STAGGERED THRESHOLD, and the difference
    //  is deliberate.  The pull site asks "is it time to ASK for a watermark",
    //  which is what the per-node offset exists to spread.  This asks "do I
    //  hold records only a watermark can free", and the answer does not depend
    //  on my node id: using the staggered value raised this bar by up to
    //  RECLAIM_STAGGER_J - 1, so a node with a backlog in
    //  [RECLAIM_PULL_THRESHOLD, threshold) departed where it previously
    //  stayed, and once departed it is told no watermark and never mints the
    //  record that would make it pull.  Up to 31 records then survive for the
    //  life of the barrier.  Found by a hostile read of this change, not by a
    //  probe - the residue is bounded and invisible from outside.
    if(generations.size() >= RECLAIM_PULL_THRESHOLD) {
      return;
    }

    const gen_t wm = generation.load();

    // A NODE THAT IS STILL ARRIVING IS NOT IDLE, HOWEVER LITTLE IT ASKS.
    //  'last_consult_wm' below measures silence from the APPLICATION's side -
    //  how long since anything waited on this barrier here - and for a rank
    //  that arrives every generation and never waits it reads "for ever".  So
    //  B01's bookkeeping pull made such a rank a member and this test threw the
    //  membership away in the same critical section, the records piled up
    //  again, and it pulled again: 2(N-1) unicasts at the OWNER every
    //  RECLAIM_PULL_THRESHOLD generations, for the life of the barrier, with
    //  all N-1 ranks in the same generation (round 10, PF-2; 60 subscribes and
    //  60 departs over 300 generations at 16 ranks).  A stagger spreads that
    //  spike but leaves the AMORTISED owner load at 2(N-1)/64 per generation,
    //  which is the Omega(N) per-generation message load RULINGS.md P1 forbids
    //  outright - M-05 names arrival-only ranks as an ordinary use of a
    //  barrier, and M-21 does not except housekeeping that nobody waits on.
    //
    //  So the idle counter's origin is the LATER of the two kinds of activity,
    //  and the owner's notification - a multicast, O(1) sends at the owner for
    //  any N - carries the watermark that prunes the node's records.  The pull
    //  then happens ONCE per barrier instead of once per 64 generations, and no
    //  process handles a number of messages that grows with N.
    //
    //  IT STILL DEPARTS when it stops arriving: the origin is frozen at its
    //  last arrival, the watermark climbs past it, and once it is K + stagger
    //  generations clear the test below fires exactly as it always did.  No
    //  timer, and nothing to poll.
    //
    //  ONE RESIDUE, STATED RATHER THAN FIXED: the origin is a generation
    //  number with no bound relative to the watermark, so a rank that arrives
    //  once at generation 1000 and then goes silent holds its place in the
    //  subscriber set until the watermark reaches 1000 - receiving a
    //  notification per generation it does not need.  That is on the
    //  'departs less often' side, so it cannot strand anything, and the rank
    //  did genuinely oblige itself at that generation; bounding it would mean
    //  recording the watermark AT the arrival instead, which reads 0 on a node
    //  that has never been told one and departs it immediately - the failure
    //  this fix exists to prevent.
    //
    //  SATURATING, because the origin can be ABOVE the watermark: these are
    //  unsigned generation numbers and a node is normally arriving at
    //  'watermark + 1' or beyond, so the plain difference would wrap to an
    //  enormous number and depart the most active node on the machine.  The
    //  first version of this test read 'last_arrive_gen > wm' and avoided the
    //  wrap by refusing to depart only while the node was STRICTLY AHEAD - and
    //  a driver that paces one generation at a time leaves it exactly LEVEL
    //  with the watermark at the moment the reply lands, so the test was false
    //  and the probe failed identically on both arms.  (Both arms agreeing is
    //  the harness, not the code: it has been true every time here.)
    const gen_t active_wm =
        (last_arrive_gen > last_consult_wm) ? last_arrive_gen : last_consult_wm;
    const gen_t idle_for = (wm > active_wm) ? (wm - active_wm) : 0;

    // THE STAGGER, and it is expressed in GENERATIONS rather than in time, so
    //  the protocol stays feed-forward and needs no timer.  Phase changes
    //  retire many nodes at once, so this is load bearing rather than
    //  defensive: without it the owner takes an O(N) unicast burst inside a
    //  single generation.  J is sized for spike smoothing and not for
    //  asymptotics - the subscribe path is ALREADY O(N) unicast, so an O(N)
    //  unsubscribe burst is not a new complexity class.
    const gen_t threshold =
        depart_K + static_cast<gen_t>(Network::my_node_id % DEPART_STAGGER_J);
    if(idle_for < threshold) {
      return;
    }

    // R5-01: rule 8's advisory byte USED to suppress this request outright, which
    //  silenced every node that had not yet asked and so kept the owner's batch
    //  from ever growing to a size whose removal pays.  'depart_outstanding'
    //  above already bounds this to one request per idle episode, which is the
    //  traffic bound the hint claimed; the owner now keeps declined intents
    //  (BarrierNotify.tla Trigger) and re-weighs the batch as it grows.

    depart_outstanding = true;
    // R5-08: arm the churn judgment only if this node has ever CONSULTED.  A
    //  rank that has never waited is leaving a set it joined for bookkeeping
    //  alone (B01's reclaim pull), so its FIRST wait() is a first consultation
    //  and not a rejoin.  Judging it as churn doubled depart_K on a rank that
    //  had asked the application for nothing.
    // R6-03: ... and in THIS membership.  A reclaim pull puts a node back in
    //  the set for bookkeeping, so 'has ever consulted' was true for a rank
    //  whose last wait was hundreds of generations ago; its next wait was
    //  then counted as a rejoin and doubled depart_K.
    //
    // An ARRIVAL afterwards is a different matter: it shows this node was still
    //  taking part, whether or not it ever waits.  Producers that take turns never
    //  do, and they left and rejoined for ever (round 12, 'taketurns').  So the
    //  request is always recorded, and which kind it was goes with it.
    last_depart_wm = wm;
    depart_was_bookkeeping = !consulted_since_join;
    counters.departs_sent++;
    sends.has_depart = true;
  }

  namespace {
    // A nominal per-delivery cost, in bytes, for the cost test below.  Only its
    //  RATIO to a target encoding's size matters, and the whole comparison is a
    //  heuristic: NOTIFICATION_PROTOCOL section 8.4 is explicit that what is
    //  verified is that ANY shrink the owner chooses is safe, not that it
    //  chooses well.
    const size_t MULTICAST_ENVELOPE_COST_BYTES = 64;

    // What EncodedMulticastTargets::encode() would produce, WITHOUT producing
    //  it: encode() evaluates every representation that can express the set and
    //  keeps the smallest, and encoded_size() answers that per kind in
    //  O(num_ranges) with no allocation at all.  This runs inside 'mutex', so
    //  not allocating is worth the loop.
    size_t best_encoded_size(const MulticastTargetSet &targets, NodeID num_nodes)
    {
      size_t best = 0;
      for(size_t k = 0; k < MULTICAST_ENCODING_KINDS; k++) {
        const size_t sz = EncodedMulticastTargets::encoded_size(
            targets, num_nodes, static_cast<MulticastTargetEncoding>(k));
        // 0 means "this kind cannot represent this set"
        if((sz != 0) && ((best == 0) || (sz < best))) {
          best = sz;
        }
      }
      return best;
    }

    // The scalar rule 3's cost test compares:
    //
    //    cost(S) = |S| * (ENVELOPE + encoded_size(S))
    //
    // The two factors are the two quantities the rule names - "bytes and
    //  deliveries" - and the PRODUCT is not an accident.  The multicast layer
    //  plans a fresh forwarding tree from the encoded set on every send and
    //  every hop carries a target encoding, so the encoding is paid ONCE PER
    //  DELIVERY rather than once per multicast.  That is precisely why dropping
    //  scattered nodes from an ALL_NODES set can LOSE: it trades away a handful
    //  of deliveries and buys a per-hop bitmap paid |S| times over.
    size_t multicast_cost(const MulticastTargetSet &targets, NodeID num_nodes)
    {
      if(targets.empty()) {
        return 0;
      }
      return targets.size() *
             (MULTICAST_ENVELOPE_COST_BYTES + best_encoded_size(targets, num_nodes));
    }
  } // namespace

  // OWNER ONLY - RULE 3's COST TEST.  "Adds are mandatory, removals are
  //  discretionary": refusing an add strands a waiter, refusing a removal only
  //  costs bandwidth, and that asymmetry is the entire licence for this
  //  function to say no.  A declined removal is simply a publication in which
  //  the node still appears - no message, no state, no recovery needed.
  //
  // All-or-nothing on the requested set.  Rule 3 permits ANY subset R, so
  //  taking either the whole of 'departing' or none of it is a legal choice and
  //  is the simple one; searching for the best-paying subset is not justified
  //  by anything measured.
  bool BarrierImpl::shrink_pays_locked(const MulticastTargetSet &departing) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    if(departing.empty()) {
      return false;
    }

    MulticastTargetSet after = sub_set;
    for(MulticastTargetSet::const_iterator it = departing.begin(); it != departing.end();
        ++it) {
      after.remove(*it);
    }

    const NodeID num_nodes = Network::max_node_id + 1;
    return multicast_cost(after, num_nodes) < multicast_cost(sub_set, num_nodes);
  }

  // 'mutex' must NOT be held (S2)
  /*static*/ void BarrierImpl::deliver_waiters(EventWaiter::EventWaiterList &clean,
                                               EventWaiter::EventWaiterList &poisoned,
                                               TimeLimit work_until)
  {
    if(!clean.empty()) {
      get_runtime()->event_triggerer.trigger_event_waiters(clean, false, work_until);
    }
    if(!poisoned.empty()) {
      get_runtime()->event_triggerer.trigger_event_waiters(poisoned, true, work_until);
    }
  }

  // OWNER ONLY.  D4: on the scalable path every accumulator counts UP, so the
  //  test is "have we accounted for exactly the arrivals we expect", never the
  //  legacy path's count-down.  The owner's accepted total is child_sum - the
  //  model's ownerAcc[g] - which the report handler maintains by REPLACING each
  //  child's previous contribution.
  // DEBUG ONLY.  'child_sum' and 'ts_acc' are CACHES of a sum over a map, each
  //  maintained incrementally at exactly one write site, and both are operands
  //  of the trigger decision below.  A cache that runs HIGH makes the barrier
  //  trigger BEFORE every arrival is in - the one outcome event.h promises can
  //  never happen - and one that runs low hangs it.  Nothing else recomputes
  //  either, so the invariant is checked here, at the point that depends on it.
  //
  // BOTH INVARIANTS ARE CONDITIONAL, and a flat recompute-and-compare would
  //  fire falsely on a reduction barrier:
  //   - 'child_sum' tracks sum(child_acc[*].total) only when NOT the
  //     'legacy_fold' case (owner == me && redop_id != 0), which updates
  //     child_acc and deliberately leaves child_sum alone, folding into
  //     'unguarded_delta' instead (see the report handler).
  //   - 'ts_acc' tracks sum of 'seen' over COUNTED ts_streams only when
  //     redop_id == 0, because credit_arrivals_locked() routes to
  //     'unguarded_delta' otherwise.
  //
  //  AN EARLIER VERSION SAID "both conditions are fixed for the life of a
  //  BarrierImpl".  THAT IS FALSE in general: on a NON-OWNER 'redop_id' flips
  //  0 -> non-zero when BarrierTriggerMessage first carries a value, so the
  //  second condition is not stable there.  What makes this safe is narrower
  //  and worth stating exactly: generation_complete_locked is OWNER ONLY, and
  //  at the owner 'redop_id' is set once in create_barrier and never again.
  //
  //  Two further honesties about this check.  At the owner
  //  'owner == Network::my_node_id' is a tautology, so 'legacy_fold' reduces
  //  to 'redop_id != 0' - meaning on a REDUCTION barrier this audits nothing
  //  at all, which is correct (both counters are unused there) but should not
  //  read as two independent conditions.  And it is O(children + streams) on
  //  every call, so a DEBUG_REALM run of a wide barrier pays it per arrival;
  //  that is affordable for a debug build but it is not free.
  void BarrierImpl::audit_cached_sums_locked(gen_t gen, const Generation &g) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
    const bool legacy_fold = (owner == Network::my_node_id) && (redop_id != 0);
    if(!legacy_fold) {
      int64_t sum = 0;
      for(std::map<NodeID, Generation::ChildReport>::const_iterator it =
              g.child_acc.begin();
          it != g.child_acc.end(); ++it) {
        sum += it->second.total;
      }
      if(sum != g.child_sum) {
        log_barrier.fatal() << "barrier child_sum cache diverged: " << me << "/" << gen
                            << " cached=" << g.child_sum << " recomputed=" << sum
                            << " over " << g.child_acc.size() << " children"
                            << " - the trigger test would fire "
                            << ((g.child_sum > sum) ? "EARLY" : "LATE");
        abort();
      }
    }
    if(redop_id == 0) {
      int64_t sum = 0;
      for(std::map<Generation::TsStreamKey, Generation::TsStream>::const_iterator it =
              g.ts_streams.begin();
          it != g.ts_streams.end(); ++it) {
        if(it->second.counted) {
          sum += it->second.seen;
        }
      }
      if(sum != g.ts_acc) {
        log_barrier.fatal() << "barrier ts_acc cache diverged: " << me << "/" << gen
                            << " cached=" << g.ts_acc << " recomputed=" << sum << " over "
                            << g.ts_streams.size() << " streams"
                            << " - the trigger test would fire "
                            << ((g.ts_acc > sum) ? "EARLY" : "LATE");
        abort();
      }
    }
  }

  bool BarrierImpl::generation_complete_locked(gen_t gen, const Generation &g) const
  {
    REALM_BARRIER_ASSERT_LOCKED();
#ifdef DEBUG_REALM
    audit_cached_sums_locked(gen, g);
#endif
    // expected(gen) is base_arrival_count until somebody alters the barrier,
    //  so both tests below are exactly what they were before stage C6 for a
    //  barrier nobody alters.
    const int64_t expected = expected_locked(gen);
    // RULE 9, DECIDED HERE.  A count of zero or below makes both completion
    //  tests below vacuously true, so the generation would fire having had no
    //  arrivals at all.  Everything that could legally put the count back has
    //  had its chance: this generation is next, and an alteration naming a
    //  generation at or below the watermark is already a fatal error of its
    //  own.
    if(expected <= 0) {
      log_barrier.fatal() << "barrier arrival count driven to zero or below: " << me
                          << "/" << gen << " expected=" << expected
                          << " - this generation would trigger with no arrivals;"
                          << " see alter_arrival_count() in event.h";
      abort();
    }
    if(redop_id != 0) {
      // legacy/reduction path: the count-down convention stays here (D4)
      const int64_t remaining = expected + g.unguarded_delta;
      if(remaining < 0) {
        // CONTRACT VIOLATION - this generation's remaining count went NEGATIVE.
        //  The completion test is an EQUALITY, so without this the generation
        //  could never satisfy it and the barrier would hang with no
        //  explanation.  Fatal: a hang is the worst possible way to be told.
        //
        // WHAT THIS DOES NOT CATCH, and cannot: the owner counts arrivals, it
        //  does not attribute them.  N+1 arrivals for a count of N trigger the
        //  generation at the Nth, and the surplus then lands for a triggered
        //  generation, where it is indistinguishable from a legitimate stale
        //  report (rule 10).  Only an update that OVERSHOOTS in one step - a
        //  cumulative report past the remaining count - is visible here.
        //  Measured: a 2-rank probe issuing three arrivals for a count of two
        //  never reaches this branch.
        log_barrier.fatal() << "barrier generation over-arrived: " << me << "/" << gen
                            << " expected=" << expected << " remaining=" << remaining
                            << " - more arrivals were issued than the count allows;"
                            << " see arrive()/alter_arrival_count() in event.h";
        abort();
      }
      return remaining == 0;
    }
    // the model's ownerAcc[g] + localTotal[Owner][g] + TsTotal(g) = expected[g]
    const int64_t counted = g.accounted() + g.child_sum + g.ts_acc;
    if(counted > expected) {
      // the same violation on the scalable path, and the same limit: only a
      //  single overshooting update is visible, because the generation
      //  triggers the moment 'counted' reaches 'expected'.  A gated arrival is
      //  not in 'ts_acc' until its alteration has been applied, and applying
      //  that alteration is what raised 'expected', so a legal program can
      //  reach equality but never exceed it.
      log_barrier.fatal() << "barrier generation over-arrived: " << me << "/" << gen
                          << " expected=" << expected << " counted=" << counted
                          << " (local=" << g.local_total << " reloc=" << g.reloc_total
                          << " child=" << g.child_sum << " ts=" << g.ts_acc << ")"
                          << " - more arrivals were issued than the count allows;"
                          << " see arrive()/alter_arrival_count() in event.h";
      abort();
    }
    return counted == expected;
  }

  // NOTIFICATION_PROTOCOL action T, the notification half.
  void BarrierImpl::compose_notify_locked(gen_t wm, gen_t prev,
                                          std::vector<gen_t> &poison, PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    // Step 1: choose the shrink.  RULE 3 - removals are DISCRETIONARY, so ANY
    //  subset of the collected intents is a legal choice and the model checks
    //  exactly that ("the owner may shrink by ANY subset").
    MulticastTargetSet departing;
    for(MulticastTargetSet::const_iterator wit = want_out.begin(); wit != want_out.end();
        ++wit) {
      // only a node that is actually IN the set is being removed; anything
      //  else in 'want_out' is a stale intent and changes no version
      if(sub_set.contains(*wit)) {
        departing.append_increasing_node(*wit);
      }
    }

    // Step 1b: RULE 3's COST TEST.  A shrink is only worth its version bump if
    // the departing set is cheap to remove.
    // B01: a node over the retention threshold is never counted as idle.
    if(!departing.empty()) {
      if(shrink_pays_locked(departing)) {
        counters.shrinks_applied++;
        counters.nodes_removed += departing.size();
      } else {
        counters.shrinks_declined++;
        log_barrier.info() << "declining barrier subscriber shrink: " << me
                           << " set=" << sub_set.size()
                           << " departing=" << departing.size();
        departing.clear();
      }
    }

    // Step 2: SNAPSHOT THE PRE-SHRINK SET.  RULE 1 - a shrink must be published to
    // the set as it was, so a departing node hears about its own removal.
    sends.notify.targets = sub_set;

    // Step 3: apply the shrink and bump the version.  RULE 2 - 'set_ver' moves on
    // every change, and that is what makes a stale notification identifiable.
    if(!departing.empty()) {
      for(MulticastTargetSet::const_iterator dit = departing.begin();
          dit != departing.end(); ++dit) {
        sub_set.remove(*dit);
      }
      set_ver += 1;
    }
    // R5-01: keep the intents this shrink did NOT act on.  BarrierNotify.tla's
    //  Trigger removes only the chosen subset ("wantOut' = wantOut \ R"); the
    //  clear() here dropped declined intents too, so the batch could never grow
    //  to a size whose removal pays and the set froze for good at N >= 70.
    MulticastTargetSet still_out;
    for(MulticastTargetSet::const_iterator wit = want_out.begin(); wit != want_out.end();
        ++wit) {
      if(sub_set.contains(*wit)) {
        still_out.append_increasing_node(*wit);
      }
    }
    want_out = still_out;

    // Step 4: compose the delta.  There is nobody to tell if the set is
    //  empty - and a node that is not in it pulls, which is the correctness
    //  guarantee; the set is only a cache.
    if(!sends.notify.targets.empty()) {
      sends.notify.valid = true;
      sends.notify.wm = wm;
      sends.notify.prev = prev;
      // section 11.5: a declared gathering generation rides THIS notification, so
      // the receiver marks it eager in the section that wakes its waiters.
      {
        std::map<gen_t, Generation *>::iterator git = generations.find(wm + 1);
        sends.notify.gather_gen =
            ((git != generations.end()) && git->second->flushing) ? (wm + 1) : 0;
      }
      sends.notify.set_ver = set_ver;
      sends.notify.poison.swap(poison);
      if(!departing.empty()) {
        // only carried when 'set_ver' moved: with an unchanged version no
        //  recipient would apply membership, so the bytes would be waste
        EncodedMulticastTargets enc =
            EncodedMulticastTargets::encode(departing, Network::max_node_id + 1);
        const unsigned char *encp = static_cast<const unsigned char *>(enc.data());
        sends.notify.departing.assign(encp, encp + enc.bytes());
      }
    }
  }

  // OWNER ONLY.  Drains the contiguous run of complete generations.  Nothing is
  //  sent and no waiter is run here (S2) - the caller emits after the unlock.
  EventImpl::gen_t BarrierImpl::check_triggers_locked(
      EventWaiter::EventWaiterList &local_notifications,
      EventWaiter::EventWaiterList &poisoned_notifications,
      std::vector<RemoteNotification> &remote_notifications, gen_t &oldest_previous,
      PendingSends &sends)
  {
    REALM_BARRIER_ASSERT_LOCKED();
    gen_t trigger_gen = 0;

    // BarrierNotify's 'Trigger' shares this section (action T).  'prev' has to
    //  be the watermark BEFORE the whole contiguous chain, so it is captured
    //  here rather than inside the drain: coalescing several triggers into one
    //  delta notification is explicitly supported.
    const gen_t old_watermark = generation.load();
    // the generations in (old_watermark, trigger_gen] that were poisoned, which
    //  is exactly what the notification will carry (rule 4: the poison WITHIN
    //  the announced range, so the message never grows with the barrier's
    //  poison history)
    std::vector<gen_t> newly_poisoned;

    // ARRIVAL_PROTOCOL section 11.2/11.3 - the aggregation structure, and it is
    //  a LOCAL.  It is merged out of each drained generation's flush maps at
    //  the last moment those maps exist, and it is destroyed when this function
    //  returns.  There is deliberately no member to forget (D9).
    std::map<NodeID, int64_t> agg;
    bool have_agg = false;
    bool agg_complete = false;
    // the arrivals the gathered generation took THROUGH THE TREE, which is what
    //  a complete set of maps has to add up to (section 11.2).  Bypassed
    //  arrivals (rule 8.1) never touch a 'local_total' and so are in no map.
    int64_t agg_tree_arrivals = 0;
    // G11-01 - WHICH GENERATION THE EVIDENCE DESCRIBES.  A drain can coalesce
    //  several generations into one critical section and the highest one that
    //  yields anything wins outright, so "the generation that was gathered" is
    //  not 'trigger_gen' and is not knowable after the loop.  It is needed
    //  below, to decide whether an alteration step landed above it.
    gen_t agg_gen = 0;
    // did that generation have arrivals that bypassed the tree?
    bool agg_bypassed = false;

    std::map<gen_t, Generation *>::iterator it = generations.begin();
    while((it != generations.end()) && (it->first == (generation.load() + 1)) &&
          generation_complete_locked(it->first, *(it->second))) {
      // Gather from a generation the owner was in FLUSH mode for - those are
      //  the only ones whose reports carried per-node maps.  The highest one
      //  that yields anything wins OUTRIGHT rather than being merged in:
      //  counts are per generation, so combining two generations' maps would
      //  describe an arrival pattern that never happened.
      // 'flush_mode_locked' and not the bare 'flushing' flag: an alteration
      //  retires the plan (rule 9) rather than setting a per-generation flag,
      //  and a retired plan is exactly the state in which every node - and so
      //  every report reaching us - is eager and carrying a map.
      if((redop_id == 0) && plan_rebuild_pending &&
         flush_mode_locked(it->first, *(it->second))) {
        std::map<NodeID, int64_t> merged;
        merge_counts_locked(*(it->second), merged);
        if(!merged.empty()) {
          // this generation completed, so its accounting is exact:
          //  local_total + child_sum + ts_acc == expected(gen).  Everything but
          //  'ts_acc' came up the tree and is therefore describable by the maps.
          const int64_t tree_arr = expected_locked(it->first) - it->second->ts_acc;
          int64_t gathered = 0;
          for(std::map<NodeID, int64_t>::const_iterator mit = merged.begin();
              mit != merged.end(); ++mit) {
            gathered += mit->second;
          }
          // R5-04(b): when several generations drain in one critical section the
          //  HIGHEST used to win outright, so a deviation discovered mid-flight in
          //  g+1 replaced g's complete evidence with a partial map - and the
          //  rebuild then retired a live plan for failing to gather.
          const bool complete = (gathered == tree_arr);
          if(!have_agg || !agg_complete || complete) {
            agg.swap(merged);
            have_agg = true;
            agg_complete = complete;
            agg_tree_arrivals = tree_arr;
            agg_gen = it->first;
            agg_bypassed = (it->second->ts_acc != 0);
          }
        }
      }

      // R5-11 - BEST-EFFORT: DID ANYTHING HOLD THE ALTERATION OPEN?  A
      //  count-raising alteration requires an arrival ordered after it, at its
      //  own generation, and such an arrival always bypasses the tree - so a
      //  generation that an alteration raised and that recorded no bypassing
      //  arrival at all had nothing holding it.  This run survived only because
      //  the alteration happened to arrive first.
      //
      //  Deliberately coarse.  Matching the specific timestamp would abort
      //  LEGAL programs: an arrival carries its node's FLOOR, which is a
      //  high-water mark, so after altering twice the reserved arrival for the
      //  first one carries the second's timestamp - and holds it anyway,
      //  because the second alteration chains behind the first.
      //
      //  "NO BYPASSING ARRIVAL WHATSOEVER" IS REACHABLE BY A LEGAL PROGRAM,
      //  which this comment used to deny.  'h = b.alter(+k); h.alter(-(k+1));'
      //  raises for k pieces of work and then withdraws all of them and the
      //  alterer's own arrival with them: nothing ever arrives, so there is no
      //  ts stream, and the program is correct (round 7, Q7-01).  That case is
      //  recognised above - a decrement chained to the raise sets
      //  'raise_cancelled' - and only an UNCHAINED decrement still reaches
      //  here, which says nothing about whether some other node's raise is
      //  held.
      //
      //  A warning, not fatal: nothing is wrong with THIS run's result.  The
      //  case that does harm - the generation triggering without the alteration
      //  - already aborts where the alteration is applied.
      if(it->second->raised_by_alteration && !it->second->raise_cancelled &&
         it->second->ts_streams.empty()) {
        counters.unheld_raises_reported++;
        log_barrier.warning()
            << "barrier alteration was never held open: " << me << "/" << it->first
            << " - a count-raising alteration for this generation had no arrival"
            << " ordered after it.  This run was lucky; see alter_arrival_count's"
            << " contract in event.h";
      }

      // decision Q4 - the generation is poisoned if any arrival on it had a
      //  poisoned precondition.  PUBLISHED BEFORE THE WATERMARK
      //  (tla/STATE_AND_LOCKING.md section 3.5), so a lock-free has_triggered()
      //  that sees the new watermark necessarily sees the poison with it.
      if(it->second->poisoned) {
        add_poison_locked(it->first);
        newly_poisoned.push_back(it->first);
        poisoned_notifications.absorb_append(it->second->local_waiters);
      } else {
        // keep the list of local waiters to wake up once we release the lock
        local_notifications.absorb_append(it->second->local_waiters);
      }
      // RULINGS.md P4/P5 - A LONG QUIET RUN FORGETS THE BACKOFF.
      //
      //  'gather_backoff' doubles whenever a gathering reproduces a plan the
      //  owner already has, and is cleared ONLY by a gathering that finds a new
      //  one - which, after a permanent pattern change, is exactly the
      //  gathering the backoff is delaying.  Quiet generations cleared nothing,
      //  so a handful of one-off deviations left the counter armed at 32 and
      //  inflated the NEXT genuine change from N <= 4 to N = 33 or 34.  Two
      //  independent round-9 reviewers measured it; 200 and even 1000 quiet
      //  generations in between did not help.  P5 says in terms that the
      //  history may not make N larger, so this was a defect and not a cost.
      //
      //  A generation that did not flush is the pattern conforming.  Enough of
      //  those in a row and the backoff has nothing left to describe.
      //
      //  OWNER ONLY: every node reaches this loop when its own watermark
      //  advances, but the backoff is the owner's state.
      //
      //  NOT the other repair.  Gating the backoff's ADVANCE on a current-slot
      //  hash match - so that a 'prev' match no longer starves the install -
      //  looks right and makes the cycle curve WORSE (0.67 at R=2, 1.00 at R=4
      //  against 0.50 each), because an install retires the live plan with an
      //  invalidation broadcast and the extra gatherings buy churn.  It was
      //  tried, measured and reverted; see RULINGS.md P4 and mutate_cycle.py.
      if(owner == Network::my_node_id) {
        // WHAT IT MEANS FOR A GENERATION TO CONFORM, in one place, because two
        //  things ask: the quiet-run counter below and the repeat watch.
        //
        //  'did not flush' is NOT enough, and round 11 found both halves of
        //  that.  A generation with no live plan to conform to - a positive
        //  alteration keeping the plan retired while arrivals bypass - has
        //  'flushing == false' and was counted as quiet, so the owner forgot a
        //  backoff on the strength of generations that conformed to nothing
        //  (G11-02a).  So a generation conforms only if there was a live plan
        //  AND it fitted.
        const bool conformed = !it->second->flushing && cur_plan.inplan &&
                               (my_epoch != 0) && !plan_retired_locked();
        // THE REPEAT WATCH IS BROKEN BY POSITIVE EVIDENCE, not by a decline.
        //  'repeat_plan_hash' says "the gathering before this one proposed
        //  exactly this plan", and a generation that fits the LIVE plan says
        //  the pattern is not switching - so whatever the watch is waiting to
        //  confirm is not happening and it must not be allowed to confirm it
        //  later.  Without this, 'B -> A(conforming) -> B' let a single
        //  gathering of A match a watch armed before the conforming generation
        //  and install A on sight, thrashing A and B against each other: 9 of
        //  20 runs of the CI 'cycleN' probe failed its guard on a quiet machine
        //  (G11-02c).  Round 10 put this clear on the DECLINE paths instead,
        //  where it fires on every deviating generation and makes the
        //  confirmation unreachable (R11-02).
        if(conformed) {
          repeat_plan_hash = 0;
        }
        if(!conformed) {
          conforming_run = 0;
        } else if(++conforming_run >= GATHER_BACKOFF_FORGET) {
          conforming_run = 0;
          if(gather_backoff != 0) {
            counters.backoff_forgotten++;
            log_barrier.info() << "forgetting the gathering backoff after a quiet"
                               << " run: " << me << " gen=" << it->first
                               << " backoff=" << gather_backoff;
          }
          gather_backoff = 0;
          declines_until_gather = 0;
          // ... AND THE HISTORY THAT ARMED IT.  'prev_plan_hash' is the second
          //  hash slot, and its only job is to make an ALTERNATION
          //  recognisable: a plan matching it is treated as the other half of
          //  an oscillation and needs a second gathering to confirm it.  After
          //  a quiet run long enough to forget the backoff, that oscillation is
          //  no longer the pattern, and keeping the slot charged the first
          //  RETURN to the earlier plan the full confirmation anyway - A ->
          //  B(100 quiet) -> A settled in 5 generations where A -> B(100) -> C
          //  took 3 (round 10, R10-04/PF-8).  Forgetting half of a piece of
          //  state is how it came to say something the rest of it contradicts.
          //
          //  'last_plan_hash' is NOT cleared: it records what the nodes
          //  actually hold right now, which no amount of quiet changes, and
          //  clearing it would re-install the live plan on the next gathering.
          prev_plan_hash = 0;
          repeat_plan_hash = 0;
        }
      }

      trigger_gen = it->first;
      generation.store_release(it->first);

      // AND HERE THE GATHERED MAPS DIE, with the generation record that owns
      //  them (section 11.3)
      delete it->second;
      generations.erase(it);
      it = generations.begin();
    }

    if(trigger_gen == 0) {
      return 0;
    }

    // R8-06 - RULE 9 FOR A GENERATION WITH NO RECORD.  The drain loop above
    //  evaluates rule 9 only for a generation it HAS a record for, because
    //  that is what it iterates.  A decrement can drive a FUTURE generation to
    //  zero or below, and if nobody ever arrives there it never gets a record
    //  - so when the watermark reaches it, nothing looks, the generation can
    //  never complete, and the barrier hangs WITH NO MESSAGE.  event.h
    //  promises "Realm aborts if the count of the next generation to trigger
    //  is ever zero or below", and this is the case where it did not.
    //
    //  The watermark having just moved is exactly the moment the contract
    //  names: a count may dip while the previous generation has not triggered
    //  (RULINGS.md A1 and the positivity rule), but from that moment on the
    //  generation is reachable and the count has to make sense.  Checked here
    //  rather than in the loop precisely because the loop cannot see it.
    //
    //  'futzero' covers the variant where an arrival creates the record;
    //  'zerohang' covers this one.
    if((owner == Network::my_node_id) && (trigger_gen > 0) &&
       ((trigger_gen + 1) <= Barrier::MAX_PHASES)) {
      const int64_t next_expected = expected_locked(trigger_gen + 1);
      if(next_expected <= 0) {
        log_barrier.fatal()
            << "barrier arrival count driven to zero or below: " << me << "/"
            << (trigger_gen + 1) << " expects " << next_expected << " - generation "
            << trigger_gen << " has triggered, so the next one is"
            << " reachable and can never complete.  An alteration lowered it while it"
            << " was still in the future and no arrival was ever made there, so"
            << " nothing else looked at it; see alter_arrival_count() in event.h";
        abort();
      }
    }

    // ARRIVAL_PROTOCOL section 8.8 - the alteration state a triggered
    //  generation put beyond reach is reclaimed here, while the watermark that
    //  makes it unreachable has just moved.
    //
    // WHY HERE: pruning folds every step at or below 'trigger_gen' into
    //  'alter_floor' and erases it, after which expected_locked() is no longer
    //  exact for any generation BELOW the pruned watermark (see its
    //  declaration).  Running it after the drain keeps the rule trivially
    //  satisfied.
    //
    //  AN EARLIER VERSION OF THIS COMMENT CLAIMED MORE THAN IS TRUE, and the
    //  correction is worth keeping: it said that pruning before the loop would
    //  inflate the loop's expected_locked() calls.  It would not.  The loop
    //  runs while 'it->first == generation.load() + 1' and does not
    //  store_release the new watermark until the END of each iteration, so
    //  every expected_locked(it->first) inside it is a query at watermark + 1,
    //  which no prune through the CURRENT watermark can disturb.  The loop
    //  also calls it only on the gathering path, not for every generation it
    //  drains.  The real requirement is the narrow one on the declaration -
    //  never query below the generation the prune last absorbed through - and
    //  every caller satisfies it today.
    // the generation of the HIGHEST non-zero alteration step this prune absorbed,
    //  or 0 if it absorbed none; see the declaration
    const gen_t absorbed_step_gen = prune_alter_state_locked(trigger_gen);

    // R2-04 - BOUND THE LIVE PLAN'S LIFETIME.  A plan is checked against the
    //  count at its first generation; a decrease recorded for a LATER one
    //  would leave it over-predicting there, and a relay below an unreachable
    //  subtree quota goes silent.  Rule 9's retirement fires when the
    //  alteration is issued, which is too early to help.  So retire here,
    //  while the watermark is one short of the generation the decrease takes
    //  effect at: that generation then runs eager (safe by construction) and
    //  the rebuild at its trigger is measured against the lowered count.
    //
    // M-30 widened it: the same test now also retires the plan when ANY
    //  alteration step - positive or negative - starts at the generation about
    //  to open, which is what lets rule 9's own retirement stay behind for an
    //  alteration naming a far-future generation.
    const gen_t stepped_at = retire_at_count_step_locked(absorbed_step_gen, sends);
    // R11-05 - and the same deferral for a bypassed arrival that named a
    //  generation above the one that was about to open when it arrived.
    //
    //  ITS ANSWER IS FOLDED INTO THE SAME TEST BELOW, which is the dual the
    //  first version of this missed.  A bypass retirement invalidates the
    //  gathered evidence exactly as a count step does, because the node whose
    //  share the evidence records as arriving THROUGH THE TREE does not arrive
    //  that way at the generation the plan would govern.  Without this, the
    //  trigger that retired the plan for a bypassing node handed the pre-bypass
    //  evidence straight to build_new_plan_locked: its hash matched
    //  'last_plan_hash', its identical-plan skip was bypassed because the
    //  retirement had just made plan_retired_locked() true, and its
    //  REACTIVATION arm put the stale plan back out - G11-01 in the bypass
    //  path, found by a hostile read of the G11-01 fix itself.
    const gen_t bypassed_at = retire_bypass_locked(sends);

    // G11-01 - EVIDENCE FROM BEFORE A COUNT STEP DESCRIBES THE WRONG COUNT.
    //  'agg' was merged out of the flush maps of a generation at or below
    //  'trigger_gen', so the arrival amounts in it are the ones that satisfied
    //  expected() on the LOW side of the step 'count_stepped' just reported.
    //  build_new_plan_locked validates and installs for 'generation.load() + 1',
    //  which is on the HIGH side.  Using it here undid the retirement that
    //  happened two lines above, in the same critical section:
    //
    //    - the plan it computes is the pre-step one, so its hash matches
    //      'last_plan_hash';
    //    - the retirement above has just made plan_retired_locked() true, so
    //      the identical-plan skip is bypassed and the REACTIVATION path runs;
    //    - the stale plan goes back out with its pre-step subtree quota, one
    //      Invalidate and one NewPlan back to back, and 'gather_backoff'
    //      doubles for a gathering that taught nothing.
    //
    //  Under a RAISE the reinstated quota under-predicts, which is slow rather
    //  than unsafe - relays fire early and the remainder arrives behind them -
    //  but it is exactly the M-30 deferral that round 10's farfut -variant 1
    //  was written to establish, undone one statement later.  Under a DROP the
    //  over-predict decline in build_new_plan_locked catches it, so the
    //  observable there is only the wasted gathering.
    //
    //  THE ANSWER IS TO THROW THE EVIDENCE AWAY, not to rebuild from it: there
    //  is no post-step evidence to be had yet, because no generation governed
    //  by the new count has run.  The retirement above puts every node eager,
    //  their eager reports carry fresh maps, and enter_flush_locked re-arms
    //  'plan_rebuild_pending' - so the rebuild happens one generation later
    //  against a count that is actually true.  That one eager generation is
    //  the price M-30 already accepted.
    //  THE TEST IS PER-GENERATION, NOT A FLAG.  'invalidated_at' is the
    //  generation at which this critical section learned the pattern changes and
    //  'agg_gen' the generation the evidence came from, and only a change
    //  STRICTLY ABOVE the evidence invalidates it.  A flag got this wrong in
    //  both directions: a coalescing drain that absorbs a step at g0 and gathers
    //  at g2 holds evidence the step is already in, and throwing it away costs
    //  an eager generation for nothing; and the step-at-next arm fires at the
    //  trigger before the prune absorbs the same step, so a flag discarded twice
    //  for one alteration - the second time a generation that really was
    //  governed by the new count.
    //
    //  AND IT TAKES THE MAXIMUM OF TWO SOURCES, not just the count step.  A
    //  deferred bypass retirement invalidates the evidence for the same reason:
    //  the node whose share the evidence records as arriving through the tree
    //  does not arrive that way at the generation the plan would govern.
    //  Weighing only 'stepped_at' left the bypass path with G11-01 intact.
    const gen_t invalidated_at = (stepped_at > bypassed_at) ? stepped_at : bypassed_at;
    if(have_agg && (invalidated_at > agg_gen)) {
      have_agg = false;
      counters.stale_evidence_discarded++;
      log_barrier.info() << "discarding stale gathered evidence: " << me
                         << " gathered_at=" << agg_gen
                         << " invalidated_at=" << invalidated_at
                         << " (stepped_at=" << stepped_at
                         << " bypassed_at=" << bypassed_at << ")"
                         << " trigger_gen=" << trigger_gen << " entries=" << agg.size();
      // THE DECLARATION STILL HAS TO BE ANSWERED, or
      //  check_plan_invariants_locked fires: it requires that a declaration
      //  names a generation above the watermark and has a rebuild armed to act
      //  on it.  A declaration at or below 'trigger_gen' was answered by the
      //  evidence being discarded here - a retry would gather the same maps -
      //  so it is cleared; one naming a LATER generation is untouched and
      //  keeps its rebuild armed.
      if((gather_declared_for != 0) && (gather_declared_for <= trigger_gen)) {
        gather_declared_for = 0;
      }
      plan_rebuild_pending = (gather_declared_for != 0);
    }

    // RULE 5 - the plan switch, in the SAME critical section as the trigger
    //  that motivated it (section 12: "count comparison and the plan switch
    //  that follows it").  At most one switch per section, which keeps this a
    //  faithful refinement of BarrierArrive's one-switch-per-Trigger.
    if(have_agg) {
      // consumed whether or not the build is accepted: retrying against the
      //  same evidence would reach the same answer, and the next deviation
      //  sets the flag again
      plan_rebuild_pending = false;
      build_new_plan_locked(agg, agg_tree_arrivals, agg_bypassed, sends);
    } else if((gather_declared_for != 0) && (gather_declared_for <= trigger_gen)) {
      // R5-04(c): the declared generation drained yielding NOTHING - a wait-only
      //  owner merges an empty map when every arriving rank ran ahead - so
      //  build_new_plan_locked never ran and never saw the failure.  Answer the
      //  declaration here instead of leaving it armed for a later, unrelated
      //  generation to retire a live plan.
      gather_declared_for = 0;
      plan_rebuild_pending = false;
      if((my_epoch != 0) && !plan_retired_locked()) {
        counters.gathering_failed_retirements++;
        log_barrier.info() << "retiring barrier plan after a gathering generation "
                           << "drained with no evidence: " << me
                           << " gen=" << trigger_gen;
        retire_plan_locked(sends);
      }
    }

    if(redop_id != 0) {
      // LEGACY / REDUCTION PATH: one message per subscriber, sliced out of
      //  'final_values' by that node's own 'previous_gen', which is why the
      //  owner has to keep the O(N) per-node map here.  Left exactly as it was.
      std::map<unsigned, gen_t>::iterator it2 = remote_subscribe_gens.begin();
      while(it2 != remote_subscribe_gens.end()) {
        RemoteNotification rn;
        rn.node = it2->first;
        if(it2->second <= trigger_gen) {
          // we have fulfilled the entire subscription
          rn.trigger_gen = it2->second;
          std::map<unsigned, gen_t>::iterator to_nuke = it2++;
          remote_subscribe_gens.erase(to_nuke);
        } else {
          // subscription remains valid
          rn.trigger_gen = trigger_gen;
          ++it2;
        }
        // also figure out what the previous generation this node knew about was
        LegacyReductionState &ls = legacy_state();
        std::map<unsigned, gen_t>::iterator it3 = ls.remote_trigger_gens.find(rn.node);
        if(it3 != ls.remote_trigger_gens.end()) {
          rn.previous_gen = it3->second;
          it3->second = rn.trigger_gen;
        } else {
          rn.previous_gen = first_generation;
          ls.remote_trigger_gens[rn.node] = rn.trigger_gen;
        }

        if(remote_notifications.empty() || (rn.previous_gen < oldest_previous)) {
          oldest_previous = rn.previous_gen;
        }

        remote_notifications.push_back(rn);
      }
    } else {
      // ---- NOTIFICATION_PROTOCOL action T, the notification half -----------
      //
      // 'prev' is the watermark before this whole contiguous chain, so one
      //  delta covers every generation the drain above triggered.
      compose_notify_locked(trigger_gen, old_watermark, newly_poisoned, sends);
    }

    // external waiters need to be signalled inside the lock
    if(has_external_waiters) {
      has_external_waiters = false;
      // also need external waiter mutex
      AutoLock<KernelMutex> al2(external_waiter_mutex);
      external_waiter_condvar.broadcast();
    }

    REALM_BARRIER_CHECK_PLAN();
    return trigger_gen;
  }

  // 'mutex' must NOT be held (S2).  Everything this needs was materialised
  //  inside the critical section; the only members it touches are immutable
  //  ones (S3).
  void BarrierImpl::emit_trigger_notifications(
      gen_t trigger_gen, const std::vector<RemoteNotification> &remote_notifications,
      gen_t oldest_previous, const void *final_values_copy, size_t sizeof_lhs)
  {
    for(std::vector<RemoteNotification>::const_iterator it = remote_notifications.begin();
        it != remote_notifications.end(); it++) {
      // send each remote waiter data up to the generation they asked for
      gen_t tgt_trigger_gen = (*it).trigger_gen;
      log_barrier.info() << "sending remote trigger notification: " << me << "/"
                         << (*it).previous_gen << " -> " << tgt_trigger_gen
                         << ", dest=" << (*it).node;
      const void *data = 0;
      size_t datalen = 0;
      if(final_values_copy) {
        data = static_cast<const char *>(final_values_copy) +
               (((*it).previous_gen - oldest_previous) * sizeof_lhs);
        datalen = (tgt_trigger_gen - (*it).previous_gen) * sizeof_lhs;
      }
      BarrierTriggerMessage::send_request((*it).node, me.id, tgt_trigger_gen,
                                          (*it).previous_gen, first_generation, redop_id,
                                          data, datalen);
    }
  }

  ////////////////////////////////////////////////////////////////////////

  // used to adjust a barrier's arrival count either up or down
  // if delta > 0, timestamp is current time (on requesting node)
  // if delta < 0, timestamp says which positive adjustment this arrival must wait for
  void BarrierImpl::adjust_arrival(gen_t barrier_gen, int delta,
                                   Barrier::timestamp_t timestamp, Event wait_on,
                                   NodeID sender, const void *reduce_value,
                                   size_t reduce_value_size, TimeLimit work_until,
                                   bool poisoned /*= false*/,
                                   Barrier::timestamp_t sender_local_ts /*= 0*/)
  {
    Barrier b = make_barrier(barrier_gen, timestamp);

    // A SIZE WITHOUT A POINTER, AGAIN, because this is the common path.  The
    //  local API refuses it in Barrier::arrive() where the caller can still be
    //  named; this catches the same shape arriving in a MESSAGE, where the size
    //  came off the wire and the pointer is into the payload.  Everything below
    //  hands both to a copy, so neither a deferred arrival nor an immediate one
    //  may be allowed past this point with one and not the other.
    if((reduce_value_size > 0) && (reduce_value == 0)) {
      log_barrier.fatal() << "barrier arrival with a reduction size but no value: " << b
                          << " size=" << reduce_value_size << " sender=" << sender
                          << " - a non-zero size says there is a value to copy and the"
                          << " pointer is null";
      abort();
    }

    // R2-05 - decision Q4 says a poisoned precondition POISONS the generation,
    //  and the deferred path below does that.  has_triggered() is the
    //  fault-INTOLERANT test and aborts on an already-poisoned event, so the
    //  outcome used to depend on whether the poison landed before or after
    //  arrive() registered.  Ask the fault-aware question instead and carry the
    //  poison into the arrival.
    bool wait_on_poisoned = false;
    const bool wait_on_done = wait_on.has_triggered_faultaware(wait_on_poisoned);
    if(wait_on_poisoned) {
      poisoned = true;
    }

    // R3-02 - Q4 IS NOT IMPLEMENTED ON REDUCTION BARRIERS, so fail loudly
    //  rather than fold a failed producer's value into a clean-looking result.
    //  The owner drops the bit for 'redop_id != 0', and the legacy trigger
    //  notification carries no poison, so a poisoned precondition there
    //  produced poisoned=0 with the value still in the reduction - and the
    //  owner and its subscribers could disagree about the same generation.
    //  Base aborted on this; round 2 made it quiet, which is the wrong
    //  direction.
    // Caught in THREE places, because no one of them sees every case.  Here on
    //  the sender, where a value-carrying arrival is a reduction arrival on any
    //  node and needs no lock to recognise.  Under 'mutex' below, where this
    //  node's 'redop_id' is stable - reading it here instead raced the write in
    //  BarrierTriggerMessage (N-12).  And at the OWNER on both report paths,
    //  because a remote rank that has not yet learned 'redop_id' passes both of
    //  the local tests (R5-07).
    if(poisoned && (reduce_value_size > 0)) {
      // SAY WHAT IS KNOWN HERE.  This test is on 'reduce_value_size' alone,
      //  deliberately: a value-carrying arrival is a reduction arrival on any
      //  node and recognising it needs no lock.  But it does NOT establish
      //  that this barrier has a reduction op - passing a value to a barrier
      //  with no redop reaches here too - so the message may not claim one.
      log_barrier.fatal() << "poisoned precondition on a value-carrying (reduction)"
                          << " arrival: " << me << "/" << barrier_gen
                          << " - decision Q4 is implemented on the scalable path only;"
                          << " the reduction path cannot carry poison to the result or"
                          << " to subscribers."
                          << "  (If this barrier has no reduction op, the arrival should"
                          << " not have carried a value at all.)";
      abort();
    }

    if(!wait_on_done) {
      // deferred arrival

      // A DEFERRED ARRIVAL STAYS HERE.  It used to be forwarded to the owner
      //  when the precondition's event lived there (R5-10(c)), to save a hop
      //  when that event fired.  The comment at that site always said what it
      //  cost - "O(N) unicasts to the owner instead of O(log N) aggregation" -
      //  and 'relocall' measured it: with every rank deferring on an
      //  owner-hosted event the owner's fan-in was 7.00 of a possible 7 at 8
      //  ranks, with zero reports and zero ts arrivals.  No aggregation at all.
      //
      //  RULINGS.md P2 settles the trade: the arrival pattern is defined purely
      //  by which arrivals occur in which processes, and explicitly NOT by
      //  whether an arrival was deferred or by which process hosts its
      //  precondition.  So an unchanging pattern that costs O(N) because of
      //  where an event happens to live is a defect, and the hop that
      //  relocation saved is not worth the tree.
      //
      //  Rule 8's constraint that a GATED arrival may never be relocated is
      //  now satisfied by construction rather than by a test, because nothing
      //  is relocated.  The LEGACY forward further down still exists and still
      //  carries this node's floor with it.
      log_barrier.info() << "deferring barrier arrival: delta=" << delta
                         << " in=" << wait_on << " out=" << b << " (" << timestamp << ")";
      EventImpl::add_waiter(
          wait_on,
          new DeferredBarrierArrival(b, delta, sender, reduce_value, reduce_value_size));
      return;
    }

    log_barrier.info() << "barrier adjustment: event=" << b << " delta=" << delta
                       << " ts=" << timestamp;

#ifdef DEBUG_BARRIER_REDUCTIONS
    if(reduce_value_size) {
      char buffer[129];
      for(size_t i = 0; (i < reduce_value_size) && (i < 64); i++) {
        snprintf(buffer + 2 * i, sizeof buffer - 2 * i, "%02x",
                 ((const unsigned char *)reduce_value)[i]);
      }
      log_barrier.info("barrier reduction: event=" IDFMT "/%d size=%zd data=%s", me.id(),
                       barrier_gen, reduce_value_size, buffer);
    }
#endif

    // can't actually trigger while holding the lock, so remember which generation(s),
    //  if any, to trigger and do it at the end
    gen_t trigger_gen = 0;
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    std::vector<RemoteNotification> remote_notifications;
    gen_t oldest_previous = 0;
    void *final_values_copy = 0;
    size_t sizeof_lhs = 0;
    NodeID forward_to_node = (NodeID)-1;
    // R2-07 - this node's floor, captured under the mutex and sent with a
    //  forwarded legacy arrival.
    Barrier::timestamp_t fwd_local_ts = 0;
    // reports and flush announcements are RECORDED under the lock and emitted
    //  after it (S2); the emit phase reads only these locals (S3)
    PendingSends sends;

    do { // so we can use 'break' from the middle
      AutoLock<> a(mutex);

      // ROUTE DECISION (tla/STATE_AND_LOCKING.md D2).  A non-owner cannot know
      //  whether this is a reduction barrier - it learns 'redop_id' only from a
      //  trigger message that carries reduction data - so it takes the scalable
      //  path only when everything about this adjustment says that is safe.
      //  Reduction barriers and alterations (delta > 0, which only ever reaches
      //  here from the legacy path now that alter_arrival_count has its own
      //  entry point) stay on the legacy eager path.  A TIMESTAMPED ARRIVAL no
      //  longer disqualifies the scalable path: rule 8.1 gives it its own
      //  bypass of the tree instead.
      // N-12 / R5-07: the locked read of 'redop_id'.  On the owner this is the
      //  authoritative value, so it is also where a poisoned arrival on a
      //  reduction barrier is caught locally.
      if(poisoned && (redop_id != 0)) {
        log_barrier.fatal() << "poisoned precondition on a reduction barrier: " << me
                            << "/" << barrier_gen
                            << " - decision Q4 is implemented on the scalable path"
                            << " only; the reduction path cannot carry poison to the"
                            << " result or to subscribers";
        abort();
      }

      const bool scalable_route =
          (redop_id == 0) && (reduce_value_size == 0) && (delta < 0);

      // ARRIVAL_PROTOCOL rule 8.1 - THE GATE THIS ARRIVAL CARRIES.  Two
      //  independent dependencies, either or both of which may be absent:
      //  the handle's own causal timestamp, and this node's arrival floor
      //  (the model's myTs[n][g], set by every alteration this node has issued
      //  for this generation or an earlier one).  A non-zero gate means the
      //  arrival BYPASSES THE TREE - a relay would collapse it into a single
      //  integer and erase the timestamps with it.
      Generation::TsKey gate;
      if(scalable_route) {
        gate.ts = handle_gate_locked(timestamp, barrier_gen);
        // R3-04: an arrival processed here on ANOTHER node's behalf - a
        //  deferred arrival a non-owner forwarded to us because the
        //  precondition lives here - carries the SENDER's floor, which was
        //  zero when it was forwarded.  THIS node's floor says nothing about
        //  it, and using ours made an altered owner swallow the arrival into
        //  its own bypass stream, skip the flush (an altering owner has quota
        //  0), and leave the sender's relay waiting for ever.
        gate.local_ts = (sender == Network::my_node_id) ? ts_floor_locked(barrier_gen)
                                                        : sender_local_ts;
      }
      const bool bypass = ((gate.ts != 0) || (gate.local_ts != 0));

      // RULE 8, THE OTHER HALF OF THE IDLE TEST.  An arrival this node ISSUED
      //  is evidence that it is still participating, and it is the only such
      //  evidence a rank that never waits ever produces (see 'last_arrive_gen'
      //  and consider_departure_locked).  'sender' and not my_node_id: an
      //  arrival forwarded here on ANOTHER node's behalf - the deferred
      //  relocation of R5-10(c) - says that THAT node is still participating,
      //  not this one, and crediting it here would hold a genuinely idle node
      //  in the subscriber set.  Monotone: a deferred arrival can reach this
      //  out of generation order, and the highest is the one that says how far
      //  ahead this node has got.
      if(sender == Network::my_node_id) {
        note_participation_locked(barrier_gen);
      }

      // barriers are owned by their creator node for their whole life, but a
      //  non-owner still has to hand the arrival on
      if(owner != Network::my_node_id) {
        if(!scalable_route) {
          // R2-07 - the legacy route forwards without computing a gate, so the
          //  floor has to be captured HERE, under the mutex, and travel with it.
          fwd_local_ts = ts_floor_locked(barrier_gen);
          forward_to_node = owner;
          break;
        }

        // ---- ARRIVAL_PROTOCOL action A, on a non-owner --------------------
        // Guard evaluation, the state update and the send DECISION are all in
        //  this one critical section (section 12).
        // Arriving on a generation that has already triggered is an
        //  APPLICATION error (action A step 1).  That is a different thing from
        //  a stale MESSAGE, which action R drops silently.
        assert(barrier_gen > generation.load());
        Generation *g = get_generation_locked(barrier_gen);

        // decision Q4 - a POISONED PRECONDITION poisons the generation.  The
        //  arrival itself still counts: refusing to count it would hang the
        //  barrier rather than poison it, and every waiter would then be told
        //  nothing at all instead of being told the truth.  The bit is sticky
        //  and travels with the count on whichever of the two paths below this
        //  arrival takes.
        if(poisoned) {
          g->poisoned = true;
        }

        if(bypass) {
          // RULE 8.1 - straight to the owner, carrying this node's CUMULATIVE
          //  count of arrivals issued for this generation under this gate (D4:
          //  replace-if-higher, exactly like every other accumulator here).
          //  'local_total' is deliberately NOT touched - a bypassed arrival
          //  never enters the tree's accounting.
          int64_t &issued = g->ts_issued[gate];
          issued += -static_cast<int64_t>(delta);
          sends.has_ts_arrival = true;
          sends.ts_arrival.gen = barrier_gen;
          sends.ts_arrival.val = issued;
          sends.ts_arrival.ts = gate.ts;
          sends.ts_arrival.local_ts = gate.local_ts;
          sends.ts_arrival.poisoned = g->poisoned;

          // R2-02 / R2-03 used to send the owner a count-free flush here, so
          //  that a handle-only bypasser could not strand its parent.  REMOVED:
          //  R3-07's owner valve (check_bypass_slack_locked) covers the same
          //  hazard and more, from state the owner already holds, so it does
          //  not depend on what the bypassing node knows about a plan it may
          //  not even hold.  Measured, 2x2: with the valve, removing this
          //  changes nothing (rehandoff x4/x6 and pipehandoff all complete);
          //  with neither, both hang.  The guard this send needed was wrong
          //  twice before it was right, which is the other reason to prefer a
          //  mechanism that needs no guard.
          // RULE 8.3, generalised to the arrival rather than the alteration:
          //  an arrival that bypasses the tree never reaches 'local_total', so
          //  this node's quota just became that much less reachable.  A relay
          //  waiting on an unreachable quota goes silent and strands its
          //  children, so it stops aggregating for this generation and reports
          //  what it is already holding.
          // ... BUT ONLY WHILE THE PLAN IS STILL WRONG ABOUT THIS NODE.  Once
          //  the owner has rebuilt, a bypassing node has quota 0, so there is
          //  no quota to miss and announcing again only drags the tree back
          //  into eager mode.  This suppresses the ANNOUNCEMENT TO THE
          //  CHILDREN, who have reachable quotas of their own; this node's own
          //  eager reporting is unaffected (flush_mode_locked derives it from
          //  its arrival floor).  The owner flush above is NOT suppressed with
          //  it - different message, different job.
          if(cur_plan.inplan && (cur_plan.quota > 0)) {
            enter_flush_locked(*g, barrier_gen, sends);
          }

          // B01 ALSO APPLIES HERE, and matters most: the bypass route mints a record,
          // never subscribes, and the 'break' below used to skip the check entirely.
          maybe_reclaim_pull_locked(sends);
          break;
        }

        // R7-03b: WHOSE ARRIVAL IS THIS?  'sender' is the node that issued
        //  it - Network::my_node_id for an arrival made here, and the ORIGINAL
        //  issuer for one that was forwarded (the deferred relocation of
        //  R5-10(c), and the legacy forward).  A forwarded arrival counts
        //  towards completion but is not this node's own, so it is kept out of
        //  'local_total' and therefore out of the D7 per-node ceiling.
        //
        //  Folding it in made the ceiling a sum over several nodes' arrivals
        //  measured against ONE node's limit: with N ranks relocating, the
        //  owner's counter reached N times its share and aborted a program in
        //  which nobody came near the limit.  See Generation::reloc_total and
        //  NodeCeilingSound in BarrierArrive.tla.
        if(sender == Network::my_node_id) {
          g->local_total += -static_cast<int64_t>(delta);
          // D7: this node's own running total for this generation
          check_node_ceiling_locked(Network::my_node_id, g->local_total, barrier_gen,
                                    "local arrivals");
        } else {
          g->reloc_total += -static_cast<int64_t>(delta);
          counters.reloc_arrivals_received++;
          // D7 as a POOL bound: this counter holds several nodes' arrivals, so
          //  the per-node ceiling is the wrong test for it.
          check_pool_ceiling_locked(*g, barrier_gen);
        }

        // the '!flushing' test here is load-bearing, not just idempotence: once
        //  this node IS flushing, every arrival has to fall through to the
        //  reporting branch below instead of being absorbed by the (idempotent,
        //  and therefore silent) flush entry.
        // accounted(), not 'local_total', for the same reason as the owner's
        //  twin below: the quota is in accounted() units.  At a NON-owner the
        //  two are equal today, because no BarrierAdjustMessage is ever sent
        //  to a non-owner and so 'reloc_total' there is always 0 - but that is
        //  a property of the routing, not of this test, and writing
        //  'local_total' here makes the test silently wrong the day it changes.
        if(!g->flushing && cur_plan.inplan && (g->accounted() > cur_plan.quota)) {
          // RULE 2 - OVER-ARRIVAL.  A node the plan DID predict has just taken
          //  more arrivals than its quota, so the plan is wrong: the
          //  completion condition this node would otherwise wait for can never
          //  be met, and waiting is exactly the silence that deadlocks the
          //  generation.  It enters eager-flush mode, reports its cumulative
          //  total upward IMMEDIATELY and fans a flush announcement out to its
          //  children - they are aggregating under the same wrong plan.  From
          //  then on every arrival for this generation reports immediately,
          //  which falls out of the 'flushing' test in should_report_locked().
          enter_flush_locked(*g, barrier_gen, sends);
        } else if(should_report_locked(barrier_gen, *g)) {
          // already flushing, rule 3 (no plan record - report DIRECT to the
          //  owner), or rule 1's steady state (quota met and every predicted
          //  child has spoken)
          record_report_locked(*g, barrier_gen, sends);
        }
        // otherwise: SILENCE.  Below quota, or missing a child, this node says
        //  nothing at all - that is the aggregation that makes this scalable.

        maybe_reclaim_pull_locked(sends);
        break;
      }

      // sanity checks - is this a valid barrier?
      // assert(generation < free_generation);
      assert(base_arrival_count > 0);

      // update whatever generation we're told to.  NOTE: the owner DOES know
      //  whether this is a reduction barrier, so its accumulator choice is
      //  'redop_id == 0' and not the (deliberately conservative) route test
      //  above - otherwise a timestamped arrival on a scalable barrier would
      //  land in the legacy count-down and be lost.
      {
        assert(barrier_gen > generation.load());
        Generation *g = get_generation_locked(barrier_gen);

        // decision Q4, at the owner.  The scalable path publishes this when the
        //  generation triggers; the legacy path has no poison plumbing at all,
        //  so the bit is simply carried and never read there.
        if(poisoned && (redop_id == 0)) {
          g->poisoned = true;
        }

        // R2-07 - the sender's arrival floor.  An arrival made HERE carries no
        //  message, so read it locally; a forwarded one brought it along.
        const Barrier::timestamp_t eff_local_ts = (sender == Network::my_node_id)
                                                      ? ts_floor_locked(barrier_gen)
                                                      : sender_local_ts;

        if(delta > 0) {
          // An ALTERATION that came in through the arrival path.  Nothing
          //  generates this on the scalable path any more - alter_arrival_count
          //  has its own entry point and its own message - but the legacy
          //  forward of a positive delta still lands here, and applying it
          //  persistently (rules 8 and 9) is the whole point of stage C6.
          //
          // rule 8.1, as in handle_remote_alter: an altering node never belongs
          //  in a plan again.  Leaving a node out is always safe, so this errs
          //  towards excluding one that might not have needed it.
          // the HANDLE's timestamp is used as this alteration's own identity, which only
          // works while a handle can carry nothing else.  advance_barrier now preserves
          // the branch, so a derived handle would be discarded as a duplicate.  Nothing
          // produces delta > 0 here today; make it loud if that changes.
          assert((timestamp == 0) || (applied_ts.count(timestamp) == 0));
          apply_alter_locked(barrier_gen, delta, timestamp, /*prev_ts=*/0,
                             /*anc_ts=*/0, sends);
        } else if(bypass) {
          // RULE 8.1 at the owner: the arrival still bypasses the tree, but
          //  the "message" is applied inline rather than sent to ourselves.
          //  Action A step 4 and action TS, fused into one section (S1).
          //
          // There is no membership set to record it in any more, and there
          //  never needed to be one here: THE OWNER CANNOT STRAND ANYBODY - it
          //  has no parent and should_report_locked() returns false for it.
          //  Recording it would have pinned its quota at 0 for ever, so a
          //  later untimestamped arrival of its own would re-enter flush every
          //  generation.  (Historically alter_arrival_count DID record the
          //  owner, and correctly: an alteration is a persistent FLOOR, so
          //  really does bypass.
          int64_t &issued = g->ts_issued[gate];
          issued += -static_cast<int64_t>(delta);
          apply_ts_arrival_locked(Network::my_node_id, barrier_gen, *g, gate, issued);
          check_bypass_slack_locked(barrier_gen, *g, sends);
          // R8-02: NO FLUSH HERE ANY MORE.  This used to announce whenever the
          //  owner's quota was non-zero, reading that as "the plan still
          //  thinks my arrivals come through the tree".  That reading stopped
          //  being true when the owner was allowed to stay in its own plan: an
          //  altered owner's quota is now what it accounts WITHOUT a timestamp
          //  - arrivals relocated to it - so a non-zero quota is the STEADY
          //  STATE, and flushing on it flushed every generation for life.
          //
          //  Nothing is lost.  check_bypass_slack_locked, immediately above,
          //  weighs this very arrival against what the plan left for bypassed
          //  ones; and the general 'accounted() > quota' test further down
          //  still fires when the owner genuinely exceeds its prediction.
        } else if((redop_id != 0) && ((timestamp != 0) || (eff_local_ts != 0))) {
          // A LEGACY arrival that names an alteration.  Reduction barriers stay
          //  on the eager path, but the ordering question is the same one rule
          //  8.2 answers, so they get the same EXACT-SET gate rather than the
          //  "ts <= the highest timestamp from that node" comparison that used
          //  to live here.  The value is accumulated rather than replaced
          //  because a legacy adjustment message carries an INCREMENT - only
          //  the scalable path's own message is cumulative.
          Generation::TsKey lgate;
          lgate.ts = timestamp;
          // R2-07 - and the sender's floor.  Without it, an altered node's
          //  RESERVED arrival - made on the PRE-alteration handle, so
          //  'timestamp' is 0 or an older alteration - was counted at once when
          //  it carried a reduction value, and the generation could trigger
          //  before the alteration landed.  ts_gate_open_locked already
          //  requires BOTH components, so this is the same exact-set gate the
          //  scalable path uses.
          lgate.local_ts = eff_local_ts;
          // R3-05: this message carries an INCREMENT, while a ts arrival from
          //  the SAME sender under the SAME gate - a count-only arrival made
          //  before that node learned the redop - carries a CUMULATIVE count.
          //  Sharing a stream makes replace-if-higher discard one of them as
          //  stale and the generation never completes.  Give the legacy
          //  increments their own key space.
          const NodeID legacy_from = static_cast<NodeID>(sender | LEGACY_STREAM_TAG);
          Generation::TsStreamKey lkey;
          lkey.from = legacy_from;
          lkey.gate = lgate;
          const int64_t sofar = g->ts_streams[lkey].seen;
          apply_ts_arrival_locked(legacy_from, barrier_gen, *g, lgate,
                                  sofar + -static_cast<int64_t>(delta));
        } else if(redop_id != 0) {
          // legacy/reduction path: arrivals count DOWN (D4)
          g->unguarded_delta += delta;
        } else if(sender == Network::my_node_id) {
          g->local_total += -static_cast<int64_t>(delta);
          check_node_ceiling_locked(Network::my_node_id, g->local_total, barrier_gen,
                                    "local arrivals");
        } else {
          // R7-03b, the owner-side half: an arrival forwarded here belongs to
          //  'sender', so it is accounted separately and the per-node ceiling
          //  is bounded as a POOL rather than against one node's ceiling.
          g->reloc_total += -static_cast<int64_t>(delta);
          counters.reloc_arrivals_received++;
          check_pool_ceiling_locked(*g, barrier_gen);
        }

        // The owner arriving on its own barrier is still action A, and the
        //  owner is a node in the tree like any other.  The model writes the
        //  two deviation cases as a message the owner sends to ITSELF - a
        //  'direct' when it is outside the plan (rule 3), a flush fan when it
        //  is in the plan and over quota (rule 2) - and its RecvReport step 5
        //  then puts the owner into flush mode.  We apply that inline rather
        //  than round-tripping a message to ourselves, and deliberately do NOT
        //  route the arrival through 'child_acc' the way the model's literal
        //  self-message does: it is already in 'accounted()', and BarrierArrive's
        //  Trigger guard adds localTotal[Owner] to ownerAcc separately, so
        //  doing both would double-count it.
        //
        // Either way the owner has just learned its plan does not describe
        //  reality, and the flush fan-out is how the rest of the tree finds
        //  out.  The owner itself never reports (it has no parent), so
        //  enter_flush_locked() records only the announcements - and it is
        //  idempotent, so it does nothing at all after the first one.
        // R7-03b FOLLOW-UP, AND THE REASON THIS READS accounted():
        //  'cur_plan.quota' for the OWNER is built from merge_counts_locked,
        //  which reports accounted() - local arrivals AND relocated ones.
        //  Testing 'local_total' here would compare two different quantities.
        //
        //  It is not a tidiness point.  A node that relocates never touches
        //  its own 'local_total' (adjust_arrival forwards before taking the
        //  lock), so the quota the plan gave it is unreachable and its parent
        //  waits on rule 1's child-wait for ever.  THE OWNER'S SELF-FLUSH IS
        //  THE ONLY THING THAT UNSTICKS THAT: check_bypass_slack_locked and
        //  the install-time audit both read 'ts_acc', and a relocated arrival
        //  has no ts stream; the receipt valve never runs because no report
        //  arrives.  Splitting relocated arrivals out of 'local_total' without
        //  changing this test removed the owner's only detector and HUNG a
        //  pattern that had been recovering - found by adversarial review.
        if((redop_id == 0) && (!cur_plan.inplan || (g->accounted() > cur_plan.quota))) {
          enter_flush_locked(*g, barrier_gen, sends);
        }
      }

      // this may have completed one or more generations - and, with them, a
      //  plan rebuild and the notification, both recorded into 'sends' like
      //  everything else
      trigger_gen = check_triggers_locked(local_notifications, poisoned_notifications,
                                          remote_notifications, oldest_previous, sends);

      // do we have reduction data to apply?  we can do this even if the actual
      // adjustment is
      //  being held - no need to have lots of reduce values lying around
      if(reduce_value_size > 0) {
        // A NULL POINTER WITH A SIZE IS AN ERROR, NOT A VALUE.  The SIZE is
        //  what makes an arrival a reduction arrival, so a null pointer got
        //  this far and was handed to the reduction op, which dereferenced
        //  it.  Say so here rather than crashing inside somebody's redop.
        if(reduce_value == 0) {
          log_barrier.fatal() << "barrier reduction arrival with a null value: " << me
                              << "/" << barrier_gen << " size=" << reduce_value_size
                              << " - on a reduction barrier every arrival carries a"
                              << " value; pass the reduction's identity for an arrival"
                              << " that contributes nothing.  See arrive() in event.h";
          abort();
        }
        // RULINGS.md C1/M-16 - THESE TWO GUARD MEMORY SAFETY ON REMOTE INPUT,
        //  so they cannot be asserts.  Both compile out in Release, and both
        //  are reachable from a message another node sent: a null 'redop'
        //  dereferences immediately below at redop->sizeof_lhs, and a wrong
        //  'sizeof_rhs' hands the reduction operator a buffer of the wrong
        //  length to read.  Either is memory corruption in a release build,
        //  silently, where a debug build would have stopped.
        //
        //  M-16 accepts that asynchronously discovered misuse aborts inside
        //  the runtime rather than returning a status - what it does not
        //  accept is the same misuse proceeding.  The null-value check above
        //  was converted for exactly this reason; these are its neighbours.
        if(redop == 0) {
          log_barrier.fatal() << "barrier reduction arrival for an unregistered"
                              << " reduction operator: " << me << "/" << barrier_gen
                              << " redop_id=" << redop_id
                              << " - the sender has a reduction operator this node"
                              << " does not, so there is nothing here to apply it"
                              << " with";
          abort();
        }
        if(redop->sizeof_rhs != reduce_value_size) {
          log_barrier.fatal() << "barrier reduction arrival with the wrong value size: "
                              << me << "/" << barrier_gen << " got " << reduce_value_size
                              << " bytes, reduction operator " << redop_id << " expects "
                              << redop->sizeof_rhs
                              << " - applying it would read past the value.  Every"
                              << " arrival on a reduction barrier carries exactly one"
                              << " RHS; see arrive() in event.h";
          abort();
        }

        // do we have space for this reduction result yet?
        int rel_gen = barrier_gen - first_generation;
        // THE SAME HAZARD AS THE TRIGGER HANDLER'S, one function over, and
        //  found by looking rather than by being told.  This is
        //  adjust_arrival, which also serves BarrierAdjustMessage, so
        //  'barrier_gen' can come off the wire - and the resize below casts
        //  'rel_gen' to size_t, so a non-positive value becomes enormous with
        //  assertions compiled out.  Round 9 promoted three guards in this
        //  file and round 10 found two more it had left; this is the third,
        //  which nobody has reported yet.
        if(rel_gen <= 0) {
          log_barrier.fatal() << "barrier reduction arrival names a generation at or"
                              << " below the barrier's first: " << me
                              << " barrier_gen=" << barrier_gen
                              << " first_generation=" << first_generation
                              << " - there is no slot to reduce into";
          abort();
        }

        if(value_capacity < static_cast<size_t>(rel_gen)) {
          size_t new_capacity = rel_gen;
          size_t old_capacity = value_capacity;
          final_values.resize(new_capacity * redop->sizeof_lhs);
          for(size_t i = old_capacity; i < new_capacity; ++i) {
            std::memcpy(&final_values[i * redop->sizeof_lhs], initial_value.get(),
                        redop->sizeof_lhs);
          }

          value_capacity = new_capacity;
        }

        (redop->cpu_apply_excl_fn)(final_values.data() +
                                       ((rel_gen - 1) * redop->sizeof_lhs),
                                   0, reduce_value, 0, 1, redop->userdata);
      }

      // do this AFTER we actually update the reduction value above :)
      // if any remote notifications are going to occur and we have reduction values,
      // make a copy so
      //  we have something stable after we let go of the lock
      if(trigger_gen && redop) {
        int rel_gen = oldest_previous + 1 - first_generation;
        assert(rel_gen > 0);
        int count = trigger_gen - oldest_previous;
        final_values_copy = bytedup(final_values_base_locked(rel_gen, count) +
                                        ((rel_gen - 1) * redop->sizeof_lhs),
                                    count * redop->sizeof_lhs);
        sizeof_lhs = redop->sizeof_lhs;
      }
    } while(0);

    if(forward_to_node != (NodeID)-1) {
      // decision Q8 - straight to the active message interface, no communicator
      //  indirection
      Barrier b = make_barrier(barrier_gen, timestamp);
      // R2-07 - carry this node's floor.  The scalable route computes the gate
      //  locally and bypasses; the legacy route forwards, so the floor has to
      //  travel with the message or the owner counts the arrival ungated.
      BarrierAdjustMessage::send_request(forward_to_node, b, delta, Event::NO_EVENT,
                                         sender, reduce_value, reduce_value_size,
                                         fwd_local_ts);
      return;
    }

    // everything recorded inside the critical section goes out now (S2)
    emit_pending_sends(sends);

    if(trigger_gen != 0) {
      log_barrier.info() << "barrier trigger: event=" << me << "/" << trigger_gen;

      // notify local waiters first
      deliver_waiters(local_notifications, poisoned_notifications, work_until);

      emit_trigger_notifications(trigger_gen, remote_notifications, oldest_previous,
                                 final_values_copy, sizeof_lhs);
    }

    // free our copy of the final values, if we had one
    if(final_values_copy) {
      free(final_values_copy);
    }
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action R - RecvReport / DropStale (BarrierArrive RecvReport).
  //  One critical section covers the staleness test, the accumulator update,
  //  the recomputed subtree total and the forwarding decision (section 12).
  //
  void BarrierImpl::handle_remote_report(NodeID from, gen_t report_gen, int64_t val,
                                         bool is_direct, bool poisoned, const void *data,
                                         size_t datalen, TimeLimit work_until)
  {
    gen_t trigger_gen = 0;
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    std::vector<RemoteNotification> remote_notifications;
    gen_t oldest_previous = 0;
    void *final_values_copy = 0;
    size_t sizeof_lhs = 0;
    PendingSends sends;

    // ARRIVAL_PROTOCOL section 11.1 - decode the eager-flush (node,count) map
    //  BEFORE taking the lock.  It touches nothing but the message buffer, and
    //  a payload that is O(subtree) has no business lengthening a critical
    //  section (section 12).  This is also the copy out of the active-message
    //  buffer, which is dead the moment this handler returns.
    std::map<NodeID, int64_t> counts;
    bool have_counts = false;
    if(datalen > 0) {
      have_counts = decode_flush_map(data, datalen, counts);
      if(!have_counts) {
        // R5-03: say WHICH of the two it is.  A count over the cap is a
        //  well-formed message carrying more arrivals than a barrier supports,
        //  and calling that "malformed" sends the reader hunting a wire bug.
        log_barrier.fatal() << "unusable barrier flush map: " << me << "/" << report_gen
                            << " from=" << from << " bytes=" << datalen
                            << " - either corrupt, or a node's arrival count for"
                            << " one generation exceeds the maximum of "
                            << MAX_PER_NODE_ARRIVALS;
        abort();
      }
    }

    do {
      AutoLock<> a(mutex);
      counters.reports_received++;

      // step 1: a report for a generation that has already triggered is dropped
      //  SILENTLY.  This is exactly what makes freeing a triggered generation's
      //  record safe: without it the absent child_acc entry would make a late
      //  report look like an increase and it would be counted, and forwarded,
      //  all over again.
      if(report_gen <= generation.load()) {
        log_barrier.info() << "dropping barrier report for triggered generation: " << me
                           << "/" << report_gen << " from=" << from
                           << " direct=" << is_direct;
        break;
      }

      Generation *g = get_generation_locked(report_gen);

      // decision Q4 - the poison bit is OR-ed in BEFORE the staleness test.
      //  It is monotone, so it cannot go backwards and a duplicate costs
      //  nothing; doing it after would let the sticky bit be thrown away with a
      //  report whose COUNT was stale but whose poison was news.
      // R5-07 - THE OWNER IS THE ONE NODE THAT KNOWS.  A remote rank that has
      //  not yet learned 'redop_id' passes the sender-side test and reports a
      //  poisoned arrival on the scalable path; accepting it here recorded
      //  poison the legacy trigger notification cannot carry, leaving the owner
      //  and its subscribers disagreeing about the same generation with nothing
      //  said.  Same rule as the sender's, applied where the fact is known.
      if(poisoned && (redop_id != 0)) {
        log_barrier.fatal() << "poisoned precondition on a reduction barrier: " << me
                            << "/" << report_gen << " from=" << from
                            << " - decision Q4 is implemented on the scalable path"
                            << " only; the reduction path cannot carry poison to the"
                            << " result or to subscribers";
        abort();
      }
      if(poisoned) {
        g->poisoned = true;
      }

      // step 3 - RULE 7.  Cumulative totals only ever increase: a report whose
      //  value does not STRICTLY exceed what we have stored for this sender is
      //  stale and is discarded.  Never treat a report as an increment -
      //  accepting stale reports lets the accepted count go DOWN, which is a
      //  mutation TLC catches.
      //
      // NOTE: the accumulator is keyed on the SENDER and is never checked
      //  against cur_plan.kids.  A receiver MUST accept a report from a node it
      //  does not list as a child (ARRIVAL_PROTOCOL section 8.2): a node whose
      //  parent has already switched plans and dropped it still reports to that
      //  old parent, and the defensive check that looks worth adding here
      //  silently loses those arrivals.
      std::map<NodeID, Generation::ChildReport>::iterator it = g->child_acc.find(from);
      const int64_t prev = (it == g->child_acc.end()) ? 0 : it->second.total;
      if(val <= prev) {
        log_barrier.info() << "dropping stale barrier report: " << me << "/" << report_gen
                           << " from=" << from << " val=" << val << " have=" << prev;
        break;
      }
      if(it == g->child_acc.end()) {
        it = g->child_acc.insert(std::make_pair(from, Generation::ChildReport())).first;
      }
      it->second.total = val;

      // step 4, second half (section 11.1): the (node,count) map is cumulative
      //  in exactly the same way as the count - a relay re-sends its WHOLE
      //  subtree map, so a later report supersedes an earlier one and
      //  reordering stays harmless.  Replace it WHOLESALE when one is carried;
      //  leave the stored map alone when one is not, because "no map" is what a
      //  cheap steady-state report looks like and is not a claim that the
      //  subtree is empty.
      if(have_counts) {
        it->second.counts.swap(counts);
      }

      // rule 3, propagated (see record_report_locked): 'direct' means "your
      //  plan did not account for me", and a relay has to carry that flag on
      //  because the node that raised it still reports through the retired tree
      //  rather than straight to the owner.
      if(is_direct) {
        g->saw_direct = true;
      }

      // D2 fallback: the sender could not know this was a reduction barrier (it
      //  learns redop_id only from a trigger message carrying data), so it
      //  reported cumulatively.  The report is exact, so the increment it
      //  represents goes into the legacy count-down accumulator that path uses,
      //  and 'child_sum' - which only the scalable test reads - is left alone.
      const bool legacy_fold = (owner == Network::my_node_id) && (redop_id != 0);
      if(legacy_fold) {
        g->unguarded_delta -= (val - prev);
      } else {
        // REPLACE this child's contribution, never add to it.  'child_sum' is
        //  the incremental maintenance of the model's
        //  ownerAcc' = @ - childAcc[Owner][from][gen] + val.
        g->child_sum += val - prev;
      }

      if(owner == Network::my_node_id) {
        // step 5 - RULE 3.  A 'direct' is a node telling the owner "your plan
        //  did not predict me": the sender holds no plan record, so it has no
        //  parent and no completion condition it could ever wait for, and it
        //  reported straight here.  The owner treats that as proof its plan is
        //  wrong, enters eager-flush mode FOR THIS GENERATION and fans a flush
        //  out through its children, so that every node still aggregating
        //  under the stale plan stops waiting and speaks.
        //
        // This runs BEFORE the trigger check below, because a trigger frees
        //  '*g'.  Fanning a flush for a generation that then triggers in the
        //  same section is harmless - the recipients' own reports come back
        //  for an already-triggered generation and action R step 1 drops them.
        // section 13 - THE RECEIPT HALF OF THE OWNER VALVE (MCGateAhead,
        //  MCGateOver).  With relays gated on subtree quotas, counts that
        //  route AROUND a gated relay strand it unless the owner notices and
        //  flushes.  Two owner-visible symptoms cover every such routing: a
        //  sender the current plan does not list as an owner child (a retired
        //  relay's invalidation-time forward - 'is_direct' covers the
        //  sender-aware cases, this covers the rest), or a child whose
        //  cumulative total EXCEEDS its predicted subtree quota (an
        //  over-arrival straddling a gated relay elsewhere).  The response is
        //  the same as for a 'direct': flush the generation down the current
        //  tree, which un-gates every holder.
        // R6-02/R7-01 carved out a node this owner had EXCLUDED for being
        //  oversized: it had no plan edge to report along, so it always
        //  reported direct, and treating that as a routing anomaly put the
        //  owner in flush every generation.  The carve-out was exempt only
        //  while the node repeated its recorded amount, since reports are
        //  cumulative.  N2 retired exclusion, so there is no such node and the
        //  carve-out is gone; what follows decides the remaining cases.
        //
        //  (Historical note, kept because it explains the test's shape.)
        //  Reports are cumulative, so a node contributing exactly the amount
        //  climbs to it one arrival at a time; '<=' is the pattern still
        //  unfolding and ABOVE it is the pattern having changed.  A changed
        //  pattern must flush: the surplus here is the mirror of a shortfall
        //  somewhere else, and that shortfall is what leaves a relay gated.
        //
        //  The asymmetry is deliberate.  An unnecessary flush costs one
        //  broadcast; a necessary flush withheld strands a relay for ever.
        //
        //  A CURRENT KID IS JUDGED AS A KID.  A node excluded under an earlier
        //  plan and re-admitted by this one has a real quota again, so the kid
        //  test runs first and the exemption does not apply to it at all.
        size_t ki = 0;
        while((ki < cur_plan.kids.size()) && (cur_plan.kids[ki] != from)) {
          ki++;
        }
        const bool is_kid = (ki != cur_plan.kids.size());
        // N2: 'structurally_direct' used to mean "not a kid, but an EXCLUDED
        //  node reporting no more than the amount its exclusion recorded", so
        //  that an oversized node's direct reports read as the repeated
        //  pattern rather than as a deviation.  With no exclusions there is no
        //  such node, and a non-kid reporting directly is exactly the valve
        //  case the test below decides.
        bool valve = is_direct;
        if(!valve && cur_plan.inplan && !g->flushing && (redop_id == 0)) {
          valve = !is_kid || (it->second.total > cur_plan.kid_subq[ki]);
          if(valve) {
            counters.owner_valve_flushes++;
          }
        }
        if(valve && (redop_id == 0)) {
          enter_flush_locked(*g, report_gen, sends);
        }

        trigger_gen = check_triggers_locked(local_notifications, poisoned_notifications,
                                            remote_notifications, oldest_previous, sends);
        if(trigger_gen && redop) {
          int rel_gen = oldest_previous + 1 - first_generation;
          assert(rel_gen > 0);
          int count = trigger_gen - oldest_previous;
          final_values_copy = bytedup(final_values_base_locked(rel_gen, count) +
                                          ((rel_gen - 1) * redop->sizeof_lhs),
                                      count * redop->sizeof_lhs);
          sizeof_lhs = redop->sizeof_lhs;
        }
      } else {
        // step 6, first half - RULE 10.5, A STALE EDGE (BarrierArrive RecvReport
        //  :293-304, 'm.from \notin KidsOf(m.to)').  The sender pinned this
        //  edge for this generation and a plan change has since moved it out
        //  of our child list.  We are still the only route its contribution
        //  has, so it must be passed on AT ONCE - holding it behind our own
        //  quota strands it, because nothing will ever make that quota
        //  relevant again.  Caught by MCDouble, MCStrand and MCStrand2
        //  (deadlock); ARRIVAL_PROTOCOL rule 10.5 records that it evaded five
        //  scenarios and looked deletable, and is load-bearing.
        //
        // The SENDER-side half of this (record_report_locked flagging
        //  'is_direct' when its pinned target differs from its current parent)
        //  is not enough on its own: it fires only once the sender has SEEN
        //  the newer plan, and the receiver always switches first - the
        //  receiver is the one that forwards the sender's invalidation - so a
        //  report already in flight across that window arrives unflagged.
        //  Only the receiver can see that its own child list has moved on,
        //  which is why the spec puts this disjunct at RecvReport.
        const bool stale_edge =
            g->holding() && (std::find(cur_plan.kids.begin(), cur_plan.kids.end(),
                                       from) == cur_plan.kids.end());
        // step 6, second half: accepting this report may be exactly what
        //  completes this relay
        if(stale_edge) {
          counters.stale_edge_forwards++;
          // section 13 - THE STALE-EDGE SIGNAL (MCGatePark).  This relay is
          //  the one witness that counts are routing over an edge the current
          //  plan disowns; the forward below keeps them flowing, but a gated
          //  holder ANYWHERE can be starving on exactly these counts, hidden
          //  value-legal inside a legitimate chain where the owner's receipt
          //  tests see nothing.  A count-free flush to the owner lets its fan
          //  reach every holder.  Idempotent there, so duplicates cost one
          //  message each and nothing else.
          sends.flushes.push_back(PendingFlush());
          PendingFlush &pf = sends.flushes.back();
          pf.gen = report_gen;
          pf.to.push_back(owner);
        }
        if(stale_edge || should_report_locked(report_gen, *g)) {
          record_report_locked(*g, report_gen, sends);
        } else if(g->holding() && cur_plan.inplan && !flush_mode_locked(report_gen, *g)) {
          // the gate held a forward the local-quota design would have sent -
          //  the message-count saving, made visible (section 13)
          counters.reports_gated++;
        }
        // B01, THE OTHER MINT SITES: get_generation_locked above is
        //  find-OR-CREATE, so a node that neither arrives nor waits still
        //  accumulates records.
        maybe_reclaim_pull_locked(sends);
      }
    } while(0);

    // everything recorded inside the critical section goes out now (S2)
    emit_pending_sends(sends);

    if(trigger_gen != 0) {
      log_barrier.info() << "barrier trigger: event=" << me << "/" << trigger_gen;

      deliver_waiters(local_notifications, poisoned_notifications, work_until);

      emit_trigger_notifications(trigger_gen, remote_notifications, oldest_previous,
                                 final_values_copy, sizeof_lhs);
    }

    if(final_values_copy) {
      free(final_values_copy);
    }
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action F - RecvFlush (BarrierArrive RecvFlush).  Rule 4:
  //  flush is PER GENERATION and IDEMPOTENT.  One critical section covers the
  //  idempotence test, the flag, the re-fan and the report of held work
  //  (section 12).
  //
  void BarrierImpl::handle_remote_flush(gen_t flush_gen)
  {
    PendingSends sends;

    {
      AutoLock<> a(mutex);

      // A flush for a generation that has already triggered HERE has nothing
      //  left to collect: this node's watermark only moves when the owner has
      //  accounted for every arrival in that generation.  Dropping it also
      //  keeps the generation record's lifetime simple - the record is created
      //  once and freed exactly once, when the generation triggers - whereas
      //  creating one below the watermark would leave a record nothing ever
      //  frees.  Action R step 1 drops stale reports for the same reason.
      if(flush_gen <= generation.load()) {
        log_barrier.info() << "dropping barrier flush for triggered generation: " << me
                           << "/" << flush_gen;
      } else {
        // find OR CREATE.  The record has to exist even when no arrival has
        //  happened here yet: without it a later arrival for this generation
        //  would not know it is in flush mode and would go back to
        //  aggregating, which is the silence the announcement came to break.
        Generation *g = get_generation_locked(flush_gen);
        enter_flush_locked(*g, flush_gen, sends);
        // B01, THE OTHER MINT SITES: get_generation_locked above is
        //  find-OR-CREATE, so a node that neither arrives nor waits still
        //  accumulates one record per generation it is told about.
        maybe_reclaim_pull_locked(sends);
      }
    }

    // recorded under the lock, emitted now (S2).  Nothing is triggered here -
    //  a flush moves no counts, so it can never complete a generation.
    emit_pending_sends(sends);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action I - RecvInvalidate (BarrierArrive RecvInvalidate,
  //  rule 6).  ONE critical section, and THE ORDER INSIDE IT IS LOAD-BEARING:
  //  two of the three steps below have their own mutation in the battery, and
  //  TLC catches both.
  //
  void BarrierImpl::handle_remote_invalidate(uint32_t epoch)
  {
    PendingSends sends;

    {
      AutoLock<> a(mutex);

      // step 1 - EPOCH NUMBERING.  An invalidation that is not newer than what
      //  this node has already retired is stale: it is consumed and ignored.
      //  Nothing is forwarded, which is what terminates the fan-out.
      if(inval_epoch >= epoch) {
        log_barrier.info() << "dropping stale barrier invalidate: " << me
                           << " epoch=" << epoch << " have=" << inval_epoch;
      } else {
        // step 2 - FORWARD FIRST, through the CURRENT (old) child list, before
        //  anything below can replace it.  Dropping the child list first
        //  strands the entire subtree underneath - a caught mutation.  The
        //  targets are resolved into 'sends' here, inside the section, so S3
        //  makes this survive step 5 for free.
        sends.fwd_inval_epoch = epoch;
        sends.inval_to.insert(sends.inval_to.end(), cur_plan.kids.begin(),
                              cur_plan.kids.end());

        // step 3 - FLUSH EVERY OPEN GENERATION, not just the one that caused
        //  the switch.  A node may be holding arrivals for generations beyond
        //  it (a node running ahead of the owner), and every one of them was
        //  being aggregated for a tree that is going away.  Flushing only the
        //  switch generation is a caught mutation.
        //
        // Generations this node has no record for yet are covered by
        //  plan_retired_locked() rather than by a flag - see
        //  should_report_locked().
        //
        // 'saw_direct' goes on with it, so that everything reported out of here
        //  is flagged.  Each of these generations STRADDLES the switch: its
        //  counts were accumulated for a tree that is going away, and the node
        //  the new tree gives them to may have no record of them at all and no
        //  reason of its own to speak.  The flag is what carries that fact to
        //  the OWNER, which flushes the generation across the NEW tree.
        //
        // ONLY GENERATIONS THIS NODE HAS STATE ON (BarrierArrive RecvInvalidate
        //  :452-456, 'IF ~triggered[g] /\ SubtreeKnown(m.to, g) > 0').
        //  Generations with no activity are governed by the plan record alone
        //  (BarrierArrive RecvInvalidate) - planless nodes are outsiders, planned nodes
        //  start planned - so nothing here is sticky across future generations.  A record
        //  CAN exist with zero state: add_waiter creates one for any future generation a
        //  local task waits on, and flagging it would convert a perfectly predicted
        //  generation to eager mode until it triggers - every arrival reporting an
        //  O(subtree) map, and the owner rebuilding an identical plan under a new epoch.
        const gen_t watermark = generation.load();
        for(std::map<gen_t, Generation *>::iterator it = generations.begin();
            it != generations.end(); ++it) {
          if((it->first > watermark) && (it->second->subtree_known() > 0)) {
            it->second->flushing = true;
            it->second->saw_direct = true;
          }
        }
        report_held_locked(sends);

        // step 4
        inval_epoch = epoch;

        // step 5 - and only NOW apply any parked plan.  This is the other half
        //  of rule 5's deferral: the node did its invalidation work first, so
        //  the retiring tree was fully served before the new one is adopted.
        //
        // THE LIVE GUARD (BarrierArrive RecvInvalidate 'live', a caught mutation on
        //  MCStrand2): a parked plan whose epoch does not exceed THIS
        //  invalidation's is being delivered by its own death notice.
        //  Installing it would return this node to planned mode under a dead
        //  plan, having just consumed the only invalidation that will ever
        //  name it; forwarding it would do the same to every descendant, who
        //  additionally never see that invalidation at all - the one node
        //  positioned to route it down the dead plan's edges spent it in this
        //  very action.  A dead parked plan is DISCARDED: not installed, not
        //  forwarded.  plan_retired_locked() then keeps this node eager and
        //  its reports flagged 'direct' until a genuinely newer plan arrives.
        // R3-06: an invalidation OLDER than the installed plan retires
        //  nothing this node holds, so it must not install the parked plan
        //  either.  Doing so replaced this node's child list before the
        //  invalidation that DOES retire the installed plan arrived, and that
        //  one could then never be forwarded to the children the old plan
        //  named - leaving a child holding a dead plan that no flush can
        //  reach.  This is the state ReachableWhileHolding forbids, and it
        //  became reachable when R2-09 stopped such an invalidation clearing
        //  the plan.  It neither installs, nor discards, nor clears.
        const bool stale_for_plan = (my_epoch > epoch);
        if(!stale_for_plan && (defer_epoch > epoch)) {
          counters.parked_plans_applied++;
          apply_plan_locked(defer_epoch, deferred_plan_payload.data(),
                            deferred_plan_payload.size(), defer_parent, sends);
        } else {
          if(!stale_for_plan && (defer_epoch != 0)) {
            counters.dead_plans_discarded++;
            log_barrier.info() << "discarding dead parked barrier plan: " << me
                               << " parked=" << defer_epoch << " retired-by=" << epoch;
          }
          // RETROACTIVE CASE 3 (BarrierArrive RecvInvalidate :418-437, rule 10.4).
          //  This node has been invalidated with no live replacement to adopt.
          //  Under R2-09 it may still be HOLDING a newer plan - the guard
          //  below keeps that - so "planless" is no longer exactly the
          //  condition; the signal is sent on any non-live invalidation, which
          //  is what the model does too (the retro-flush conjunct hangs off
          //  ~live, not off planlessness).  Extra eagerness, never less.  A node
          //  that ran ahead arrived believing itself a plan member, so the
          //  outsider rule never fired: its count reached the owner, but a
          //  count is not a signal, and nothing tells the owner the plan
          //  mis-predicts this generation.  On learning it is planless, the
          //  node delivers case 3 late - a COUNT-FREE flush signal to the
          //  owner for each open generation it has arrivals on.  The owner
          //  fans the flush down the CURRENT tree, which is what unsticks
          //  contributions parked behind quotas the retired plan
          //  over-predicted.  Caught by MCStale (deadlock).
          //
          // report_held_locked above is NOT a substitute: it only speaks when
          //  this node is HOLDING (Unreported > 0), and the run-ahead node
          //  that already reported its full count holds nothing - the
          //  'saw_direct' flag set in step 3 has no report left to ride on.
          //  This is the spec's condition exactly: localTotal > 0, independent
          //  of whether anything is unreported.  The signal is count-free (a
          //  flush, idempotent at the owner); the count itself stays on the
          //  pinned edge, because a cumulative value sent off-pin
          //  double-counts.
          if(owner != Network::my_node_id) {
            for(std::map<gen_t, Generation *>::iterator it = generations.begin();
                it != generations.end(); ++it) {
              if((it->first <= watermark) || (it->second->local_total <= 0)) {
                continue;
              }
              counters.retro_flushes_sent++;
              sends.flushes.push_back(PendingFlush());
              PendingFlush &pf = sends.flushes.back();
              pf.gen = it->first;
              pf.to.push_back(owner);
            }
          }

          // A NODE LEFT WITH NO LIVE PLAN IS AN OUTSIDER - BarrierArrive.tla's
          //  RecvInvalidate has always cleared it here.  Keeping the child list
          //  made an excluded node eager-flush down a dead edge list for ever
          //  (11 of 16 ranks at 95 of 96 episodes).  Rule 6 is intact: step 2
          //  resolved the targets long before this line.
          //
          // R2-09: ... BUT ONLY IF THIS INVALIDATION IS ABOUT THE PLAN WE HOLD.
          //  An invalidation OLDER than the installed plan is a death notice
          //  for a plan this node has already moved past, and clearing on it
          //  threw away a live newer plan - leaving this node and the subtree
          //  below it eager until a DIFFERENT plan was built, because the
          //  owner's newer plan is not retired and an identical rebuild is
          //  skipped.
          //  R5-12: this is SAFETY, not merely convergence, and it is this
          //  guard rather than the parked-plan one below that carries it.
          //  Mutating it violates ReachableWhileHolding on MCPlan4Tiny.  The
          //  invalidation's other effects (the retroactive flush, 'inval_epoch') still
          //  apply; only the plan record is kept.
          if(!stale_for_plan) {
            cur_plan = ArrivalPlan();
          } else {
            log_barrier.info() << "keeping newer barrier plan over a stale "
                               << "invalidation: " << me << " have=" << my_epoch
                               << " inval=" << epoch;
          }
        }
        if(!stale_for_plan && (defer_epoch != 0)) {
          defer_epoch = 0;
          defer_parent = -1;
          // BoundedRetention: give the bytes back, do not just clear()
          std::vector<unsigned char>().swap(deferred_plan_payload);
        }
      }
    }

    // recorded under the lock, emitted now (S2).  An invalidation moves no
    //  counts, so nothing can have triggered and no waiter can be woken here.
    emit_pending_sends(sends);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action P - RecvNewPlan (BarrierArrive RecvNewPlan, rule 5).
  //
  // The owner sends the invalidation down the tree being retired and the new
  //  plan down the new tree at the same moment, and the two RACE.  The
  //  resolution is entirely local and needs no global knowledge:
  //
  //   A node that receives a new plan while it is still an UN-INVALIDATED
  //   MEMBER of the retiring plan PARKS it.
  //
  // The condition is the node's OWN membership plus 'my invalidation has not
  //  arrived yet', and it is self-clearing: once the invalidation has passed,
  //  the node looks like it was never in the old plan and the new plan installs
  //  immediately.  Disabling the deferral is the first mutation in the battery
  //  and TLC reports ReachableWhileHolding violated in about 46 seconds.
  //
  void BarrierImpl::handle_remote_new_plan(NodeID parent, uint32_t epoch,
                                           const void *data, size_t datalen)
  {
    PendingSends sends;

    {
      AutoLock<> a(mutex);

      // step 1 - EPOCH NUMBERING.  A plan that is not newer than the one this
      //  node holds is stale: consumed and ignored.
      //
      // THE INSTALL GUARD (BarrierArrive RecvNewPlan, a caught mutation on
      //  MCStrand2): 'newer than what I hold' is NOT enough.  Messages
      //  reorder, so a newplan can arrive after both of its own broadcast's
      //  invalidations have overtaken it - and a plan whose RETIREMENT this
      //  node has already witnessed (inval_epoch >= epoch) is dead on
      //  arrival.  Installing it would re-enter planned mode under a dead
      //  plan with no future signal coming, and forwarding it would strand
      //  every descendant the same way.  One principle, two doors - see the
      //  live guard in handle_remote_invalidate.
      if((my_epoch >= epoch) || (inval_epoch >= epoch)) {
        if((my_epoch < epoch) && (inval_epoch >= epoch)) {
          // genuinely DEAD (install guard), not merely stale: this plan would
          //  have installed but its retirement was already witnessed here
          counters.dead_plans_discarded++;
        }
        log_barrier.info() << "dropping dead barrier newplan: " << me
                           << " epoch=" << epoch << " have=" << my_epoch
                           << " inval=" << inval_epoch;
      } else if(cur_plan.inplan && (inval_epoch < my_epoch)) {
        // step 2 - PARK IT.  At most ONE parked plan per node, so a second one
        //  replaces the first - but only if it is NEWER.
        //
        // R2-09: epochs are monotone at the OWNER, not in delivery order.  A
        //  newplan 3 followed by a newplan 2 used to overwrite the parked slot
        //  with the older plan, and invalidate 1 then installed plan 2; the
        //  invalidation for plan 2 that follows clears it again, leaving this
        //  node and the part of plan 3 below it eager until a DIFFERENT plan is
        //  built.  It matches the drop guard just above, which already refuses
        //  a plan no newer than what this node holds.
        //
        // R5-12: this one is CONVERGENCE, not safety - round 4 put the safety
        //  claim on this guard, and it belongs on the invalidation guards
        //  above.  The install guard just above already drops a newplan no
        //  newer than what this node holds, so an older one arriving late
        //  cannot install; all it can do is overwrite a newer PARK, costing a
        //  plan switch rather than stranding anybody.  Measured: mutating this
        //  guard on MCPlan4Tiny is NOT caught (battery row 'older newplan
        //  displaces a newer parked plan'), while mutating any of the three
        //  invalidation guards violates ReachableWhileHolding.
        if(epoch <= defer_epoch) {
          log_barrier.info() << "keeping newer parked barrier plan: " << me
                             << " parked=" << defer_epoch << " offered=" << epoch;
        } else {
          counters.plans_parked++;
          // The payload is COPIED: the active-message buffer is dead once this
          //  handler returns, and the node has to be able to forward each
          //  child's slice of it later.
          log_barrier.info() << "parking barrier newplan: " << me << " epoch=" << epoch
                             << " (holding epoch " << my_epoch << ", inval "
                             << inval_epoch << ")";
          defer_epoch = epoch;
          defer_parent = parent;
          deferred_plan_payload.clear();
          if(datalen > 0) {
            const unsigned char *p = static_cast<const unsigned char *>(data);
            deferred_plan_payload.assign(p, p + datalen);
          }
        }
      } else {
        // step 3 - install it, and pass it on
        apply_plan_locked(epoch, data, datalen, parent, sends);
      }
    }

    // recorded under the lock, emitted now (S2).  Like the invalidation, a plan
    //  carries no counts, so nothing can trigger here.
    emit_pending_sends(sends);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action AL - alter_arrival_count, rules 8 and 9.
  //
  // ONE critical section covers the whole action (section 12): minting the
  //  causal timestamp, installing the arrival floor that makes this node's
  //  subsequent arrivals bypass the tree, entering eager flush for every
  //  affected open generation, and recording the message.  The timestamp used
  //  to be minted by Barrier::alter_arrival_count and consumed much later, in a
  //  different section - one spec action split in two, which is a defect even
  //  though both halves were locked.
  //
  // THE RESERVED-ARRIVAL CONTRACT (event.h:290-292) is what makes this safe and
  //  the runtime cannot check it: before altering, the application must still
  //  hold at least one unissued arrival from the pre-alteration count.  That
  //  arrival is what keeps the generation open until the alteration lands.  The
  //  runtime's half of the bargain is the arrival floor below - once this node
  //  has altered, EVERY arrival it issues for an affected generation is gated,
  //  including one made on a pre-alteration handle, which is exactly the
  //  reserved arrival.
  //
  Barrier::timestamp_t BarrierImpl::alter_arrival_count(gen_t barrier_gen, int delta,
                                                        Barrier::timestamp_t anc_ts)
  {
    Barrier::timestamp_t ts = 0;
    PendingSends sends;

    // only reachable when this node is the owner and applies the alteration
    //  inline, but the trigger bookkeeping is the same either way
    gen_t trigger_gen = 0;
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    std::vector<RemoteNotification> remote_notifications;
    gen_t oldest_previous = 0;
    void *final_values_copy = 0;
    size_t sizeof_lhs = 0;

    {
      AutoLock<> a(mutex);

      // step 1 - MINT THE TIMESTAMP, inside the section.  The counter is seeded
      //  with (my_node_id << 48) + 1, so a timestamp is globally unique, never
      //  zero, and monotone per node.
      ts = barrier_adjustment_timestamp.fetch_add(1);

      // step 2 - the chain.  'prev_ts' names the alteration this one follows at
      //  this node, and the owner will not apply this one before that one.  It
      //  is what lets a single timestamp on an arrival stand for every
      //  alteration this node issued before it.
      const Barrier::timestamp_t prev_ts = last_alter_ts;
      last_alter_ts = ts;

      // step 3 - THE ARRIVAL FLOOR (the model's myTs[n][g]).  Alterations are
      //  persistent, so this entry covers 'barrier_gen' and every generation
      //  after it; entries above it named earlier alterations, all of which are
      //  behind this one in the chain, so this timestamp supersedes them and
      //  they go.
      ts_floor.erase(ts_floor.upper_bound(barrier_gen), ts_floor.end());
      ts_floor[barrier_gen] = ts;

      // RULE 8 / RULINGS.md P1 - ALTERING IS PARTICIPATING TOO.  'last_arrive_gen'
      //  is the departure hysteresis's second origin (see
      //  consider_departure_locked), and adjust_arrival is the only other place
      //  that writes it - so an alteration, which does not go through
      //  adjust_arrival at all, was invisible to it.  That matters most for a
      //  NEGATIVE alteration, which rule 9 makes an ARRIVAL: a rank whose only
      //  participation is a decrement every generation was judged permanently
      //  idle and departed exactly as it did before the fix, which is the same
      //  storm one case over.  A positive one is participation as well - it
      //  obliges this node to arrive on the handle it just received.
      //
      //  'barrier_gen' and not the watermark, for the same reason as the
      //  arrival site: the generation named is what says how far ahead this
      //  node has got, and the test downstream saturates.
      //
      // AND IT IS A RETURN, like an arrival: this used to move 'last_arrive_gen'
      //  without asking whether the node had left, so a node that comes back by
      //  altering was never charged - nor for an arrival it then makes at the same
      //  generation, which no longer looks new.
      note_participation_locked(barrier_gen);

      // step 4 - RULE 8.3, eager flush for every affected open generation
      enter_flush_from_locked(barrier_gen, sends);

      // step 5 - to the owner, or applied right here if we are the owner
      //  (action RA fused into this section, which S1 permits: a sequence of
      //  whole actions, never a fraction of one)
      if(owner == Network::my_node_id) {
        apply_alter_locked(barrier_gen, delta, ts, prev_ts, anc_ts, sends);
        trigger_gen = check_triggers_locked(local_notifications, poisoned_notifications,
                                            remote_notifications, oldest_previous, sends);
        if(trigger_gen && redop) {
          int rel_gen = oldest_previous + 1 - first_generation;
          assert(rel_gen > 0);
          int count = trigger_gen - oldest_previous;
          final_values_copy = bytedup(final_values_base_locked(rel_gen, count) +
                                          ((rel_gen - 1) * redop->sizeof_lhs),
                                      count * redop->sizeof_lhs);
          sizeof_lhs = redop->sizeof_lhs;
        }
      } else {
        sends.has_alter = true;
        sends.alter.gen = barrier_gen;
        sends.alter.delta = delta;
        sends.alter.ts = ts;
        sends.alter.prev_ts = prev_ts;
        sends.alter.anc_ts = anc_ts;
      }

      log_barrier.info() << "barrier alteration: " << make_barrier(barrier_gen, ts)
                         << " delta=" << delta;
    }

    emit_pending_sends(sends);

    if(trigger_gen != 0) {
      log_barrier.info() << "barrier trigger: event=" << me << "/" << trigger_gen;
      deliver_waiters(local_notifications, poisoned_notifications,
                      TimeLimit::responsive());
      emit_trigger_notifications(trigger_gen, remote_notifications, oldest_previous,
                                 final_values_copy, sizeof_lhs);
    }

    if(final_values_copy) {
      free(final_values_copy);
    }

    return ts;
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action RA - an alteration reaches the owner (rules 8, 9).
  //
  void BarrierImpl::handle_remote_alter(NodeID from, gen_t alter_gen, int delta,
                                        Barrier::timestamp_t ts,
                                        Barrier::timestamp_t prev_ts,
                                        Barrier::timestamp_t anc_ts, TimeLimit work_until)
  {
    gen_t trigger_gen = 0;
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    std::vector<RemoteNotification> remote_notifications;
    gen_t oldest_previous = 0;
    void *final_values_copy = 0;
    size_t sizeof_lhs = 0;
    PendingSends sends;

    {
      AutoLock<> a(mutex);

      // barriers are owned by their creator for their whole life (migration is
      //  gone), so an alteration can only ever arrive here
      if(owner != Network::my_node_id) {
        log_barrier.fatal() << "barrier alteration delivered to a non-owner: " << me
                            << "/" << alter_gen << " from=" << from;
        abort();
      }

      // RULE 8.1 - the sender's arrivals BYPASS THE TREE from 'alter_gen' on,
      //  and an alteration is persistent, so that is true of every generation
      //  after it too.  Its 'local_total' will never move again, so any quota a
      //  future plan gave it would be unreachable and its parent would wait on
      //  rule 1's child-wait forever.  The owner is the only node that learns
      //  this, and 'applied_ts' is keyed by timestamp and so cannot answer
      //  "which nodes" - hence the set.  (Not modelled: MCAlter deliberately
      //  makes its altering node a relay whose parent is the Owner, which has
      //  no child-wait.)
      apply_alter_locked(alter_gen, delta, ts, prev_ts, anc_ts, sends);

      // applying it may have raised the count this generation waits for, or
      //  lowered it, or released a pile of arrivals that were parked behind it
      trigger_gen = check_triggers_locked(local_notifications, poisoned_notifications,
                                          remote_notifications, oldest_previous, sends);
      if(trigger_gen && redop) {
        int rel_gen = oldest_previous + 1 - first_generation;
        assert(rel_gen > 0);
        int count = trigger_gen - oldest_previous;
        final_values_copy = bytedup(final_values_base_locked(rel_gen, count) +
                                        ((rel_gen - 1) * redop->sizeof_lhs),
                                    count * redop->sizeof_lhs);
        sizeof_lhs = redop->sizeof_lhs;
      }
    }

    emit_pending_sends(sends);

    if(trigger_gen != 0) {
      log_barrier.info() << "barrier trigger: event=" << me << "/" << trigger_gen;
      deliver_waiters(local_notifications, poisoned_notifications, work_until);
      emit_trigger_notifications(trigger_gen, remote_notifications, oldest_previous,
                                 final_values_copy, sizeof_lhs);
    }

    if(final_values_copy) {
      free(final_values_copy);
    }
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // ARRIVAL_PROTOCOL action TS - a bypassed arrival reaches the owner (rule
  //  8.1).  It is a report like any other: cumulative, replace-if-higher, and
  //  dropped outright once the generation has triggered - that last test is
  //  what makes freeing a triggered generation's record safe.
  //
  void BarrierImpl::handle_remote_ts_arrival(NodeID from, gen_t arrival_gen, int64_t val,
                                             Barrier::timestamp_t ts,
                                             Barrier::timestamp_t local_ts, bool poisoned,
                                             TimeLimit work_until)
  {
    gen_t trigger_gen = 0;
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    std::vector<RemoteNotification> remote_notifications;
    gen_t oldest_previous = 0;
    void *final_values_copy = 0;
    size_t sizeof_lhs = 0;
    PendingSends sends;

    {
      AutoLock<> a(mutex);

      if(owner != Network::my_node_id) {
        log_barrier.fatal() << "barrier ts arrival delivered to a non-owner: " << me
                            << "/" << arrival_gen << " from=" << from;
        abort();
      }
      counters.ts_arrivals_received++;

      // RULE 8.1 / MEMBERSHIP, THE SECOND SOURCE: a timestamped handle can be
      //  passed to a node that altered nothing, and the bypassed arrival is the
      //  owner's only evidence.  THE LIVE PLAN HAS TO GO TOO: the sender's
      //  quota sits in its parent's, so the parent child-waits for ever.
      if(redop_id == 0) {

        // THE RETIREMENT IS STILL NEEDED FOR EITHER KIND: even one generation off the
        // tree is one where this node's quota cannot be met.  Kept in its own set -
        // at most once per node per barrier lifetime, so it stays bounded.
        const bool first_time = ts_seen_bypassing.insert(from).second;
        if(first_time) {
          // ... BUT NOT BEFORE THE GENERATION IT NAMES (M-30 for a bypassed
          //  arrival; round 11, R11-05).  The plan is wrong from 'arrival_gen'
          //  on and not before it: for every generation below, this node
          //  arrives through the tree and the plan describes it exactly.
          //  Retiring here charged a remote rank's far-future raise an eager
          //  run from now until that generation, which is the cost M-30 removed
          //  on the alteration path.  'farfut' only misses it because it makes
          //  the OWNER the alterer, and an owner sends itself no message.
          const gen_t wm = generation.load();
          if(arrival_gen <= (wm + 1)) {
            // THE IMMEDIATE CASE still needs a live plan: there is something to
            //  retire only if one is installed.
            if(cur_plan.inplan) {
              counters.bypass_retirements++;
              log_barrier.info() << "retiring barrier plan for a bypassing node: " << me
                                 << " node=" << from << " gen=" << arrival_gen
                                 << " altered=" << (local_ts != 0);
              retire_plan_locked(sends);
            }
          } else if(ts_bypass_retire_gens.insert(arrival_gen).second) {
            // ARMED WHETHER OR NOT A PLAN IS LIVE, and the 'cur_plan.inplan'
            //  guard used to sit above both arms.  A member of this set is a
            //  fact about a FUTURE generation's arrival pattern, not about the
            //  plan installed now: with no plan at receipt the old code armed
            //  nothing, and a plan built in the interval - from evidence
            //  gathered while this node was still arriving through the tree -
            //  was then wrong at the generation below with nothing left to
            //  catch it (hostile review of the first version).
            log_barrier.info() << "deferring the bypass retirement to the"
                               << " generation it names: " << me << " node=" << from
                               << " gen=" << arrival_gen << " watermark=" << wm
                               << " pending=" << ts_bypass_retire_gens.size();
          }
        }
      }

      if(arrival_gen <= generation.load()) {
        // NOT a contract check, and it must not be one.  R3-01: a ts arrival
        //  carries a CUMULATIVE count applied replace-if-higher (D4,
        //  apply_ts_arrival_locked), so two arrivals from ONE node at one
        //  generation emit values 1 and 2 - and those two messages can reach
        //  the owner in either order.  They are emitted after the barrier
        //  mutex is released (S2), so two threads on the sender can send them
        //  in either order, and the transport does not order them either.
        //  When the higher value completes the generation, the lower one
        //  lands HERE, on a legal program.  BarrierArrive's DropStale
        //  consumes exactly this message.
        //
        // This was briefly fatal.  It aborted legal workloads routinely -
        //  round 2's own intra-node 'stress' probe went from 12/12 passing to
        //  5/12 aborting - and the scale matrix could not have caught it,
        //  because one arrival per rank per generation never puts two values
        //  on one stream.
        //
        // Nothing is lost by dropping.  An early trigger is still caught
        //  DETERMINISTICALLY on the alteration side: a generation that
        //  triggered early was counted against an 'expected' that lacked some
        //  alteration, so that alteration necessarily lands after the trigger
        //  and apply_alter_locked aborts on it.  Once the generation's record
        //  is freed the owner cannot tell a stale cumulative value from a
        //  genuinely late arrival anyway, so this check could not be made
        //  precise without keeping per-stream counts for triggered
        //  generations.
        counters.late_arrivals_dropped++;
        log_barrier.info() << "dropping barrier ts arrival for triggered generation: "
                           << me << "/" << arrival_gen << " from=" << from
                           << " val=" << val;
      } else {
        Generation *g = get_generation_locked(arrival_gen);
        // decision Q4 - as on the report path, OR-ed in before anything can
        //  discard the message as stale
        // R5-07 - THE OWNER IS THE ONE NODE THAT KNOWS.  A remote rank that has
        //  not yet learned 'redop_id' passes the sender-side test and reports a
        //  poisoned arrival on the scalable path; accepting it here recorded
        //  poison the legacy trigger notification cannot carry, leaving the owner
        //  and its subscribers disagreeing about the same generation with nothing
        //  said.  Same rule as the sender's, applied where the fact is known.
        if(poisoned && (redop_id != 0)) {
          log_barrier.fatal() << "poisoned precondition on a reduction barrier: " << me
                              << "/" << arrival_gen << " from=" << from
                              << " - decision Q4 is implemented on the scalable path"
                              << " only; the reduction path cannot carry poison to the"
                              << " result or to subscribers";
          abort();
        }
        if(poisoned) {
          g->poisoned = true;
        }
        Generation::TsKey gate;
        gate.ts = ts;
        gate.local_ts = local_ts;
        apply_ts_arrival_locked(from, arrival_gen, *g, gate, val);
        check_bypass_slack_locked(arrival_gen, *g, sends);

        trigger_gen = check_triggers_locked(local_notifications, poisoned_notifications,
                                            remote_notifications, oldest_previous, sends);
        if(trigger_gen && redop) {
          int rel_gen = oldest_previous + 1 - first_generation;
          assert(rel_gen > 0);
          int count = trigger_gen - oldest_previous;
          final_values_copy = bytedup(final_values_base_locked(rel_gen, count) +
                                          ((rel_gen - 1) * redop->sizeof_lhs),
                                      count * redop->sizeof_lhs);
          sizeof_lhs = redop->sizeof_lhs;
        }
      }
    }

    emit_pending_sends(sends);

    if(trigger_gen != 0) {
      log_barrier.info() << "barrier trigger: event=" << me << "/" << trigger_gen;
      deliver_waiters(local_notifications, poisoned_notifications, work_until);
      emit_trigger_notifications(trigger_gen, remote_notifications, oldest_previous,
                                 final_values_copy, sizeof_lhs);
    }

    if(final_values_copy) {
      free(final_values_copy);
    }
  }

  bool BarrierImpl::has_triggered(gen_t needed_gen, bool &poisoned)
  {
    // TIER 0 ONLY.  No lock, no allocation, no message, no member write.  This
    //  is the ONE carve-out from ARRIVAL_PROTOCOL section 12
    //  (tla/STATE_AND_LOCKING.md section 4), and it is why the consultation
    //  signal of NOTIFICATION_PROTOCOL rule 8 is explicitly NOT recorded here.
    //
    // The acquire load below synchronises with the release store of the
    //  watermark, and the poison slots were published BEFORE that store
    //  (section 3.5), so anything that could have poisoned a generation at or
    //  below 'wm' is already visible to is_generation_poisoned().
    if(needed_gen <= generation.load_acquire()) {
      poisoned = is_generation_poisoned(needed_gen);
      return true;
    }

    poisoned = false;
    return false;
  }

  // NOTIFICATION_PROTOCOL action C, the explicit-subscribe entry point.  One
  //  critical section; the send is recorded in it and emitted after (S2).
  void BarrierImpl::subscribe(gen_t subscribe_gen)
  {
    PendingSends sends;
    {
      AutoLock<> a(mutex);
      if(subscribe_gen > gen_subscribed.load()) {
        gen_subscribed.store(subscribe_gen);
      }
      // step 4: a node not covered by the owner's published set pulls.  It is
      //  'member' that decides this, NOT a per-generation watermark: membership
      //  on the scalable path is persistent, so a node already in the set needs
      //  nothing at all for a later generation.
      consult_subscribe_locked(sends);
    }

    emit_pending_sends(sends);
  }

  void BarrierImpl::external_wait(gen_t gen_needed, bool &poisoned)
  {
    // R2-10 - every other wait path reports poison; this one used to return a
    //  constant false, so a fault-aware external wait that BLOCKED missed it.
    //  is_generation_poisoned() is the same query has_triggered_faultaware
    //  uses, and it is safe to call without the mutex (is_generation_poisoned).
    poisoned = false;

    if(gen_needed <= generation.load_acquire()) {
      poisoned = is_generation_poisoned(gen_needed);
      return;
    }

    // make sure we're subscribed to a (potentially-remote) trigger
    this->subscribe(gen_needed);

    {
      AutoLock<> a(mutex);

      // wait until the generation has advanced far enough
      while(gen_needed > generation.load()) {
        has_external_waiters = true;
        // must wait on external_waiter_condvar with external_waiter_mutex
        //  but NOT with base mutex - hand-over-hand lock on the way in,
        //  and then release external_waiter mutex before retaking main
        //  mutex
        external_waiter_mutex.lock();
        mutex.unlock();
        external_waiter_condvar.wait();
        external_waiter_mutex.unlock();
        mutex.lock();
      }
      // R2-10 - the generation has now triggered; say whether it was poisoned.
      poisoned = is_generation_poisoned(gen_needed);
    }
  }

  bool BarrierImpl::external_timedwait(gen_t gen_needed, bool &poisoned, long long max_ns)
  {
    poisoned = false; // R2-10, as in external_wait

    if(gen_needed <= generation.load_acquire()) {
      poisoned = is_generation_poisoned(gen_needed);
      return true;
    }

    // make sure we're subscribed to a (potentially-remote) trigger
    this->subscribe(gen_needed);

    long long deadline = Clock::current_time_in_nanoseconds() + max_ns;
    {
      AutoLock<> a(mutex);

      // wait until the generation has advanced far enough
      while(gen_needed > generation.load()) {
        long long now = Clock::current_time_in_nanoseconds();
        if(now >= deadline) {
          return false; // trigger has not occurred
        }
        has_external_waiters = true;
        // we don't actually care what timedwait returns - we'll recheck
        //  the generation ourselves
        // must wait on external_waiter_condvar with external_waiter_mutex
        //  but NOT with base mutex - hand-over-hand lock on the way in,
        //  and then release external_waiter mutex before retaking main
        //  mutex
        external_waiter_mutex.lock();
        mutex.unlock();
        external_waiter_condvar.timedwait(deadline - now);
        external_waiter_mutex.unlock();
        mutex.lock();
      }
      poisoned = is_generation_poisoned(gen_needed); // R2-10
    }
    return true;
  }

  // NOTIFICATION_PROTOCOL action C.  This is a CONSULTATION - one of the three
  //  the departure hysteresis of rule 8 will count (the others are 'subscribe'
  //  and 'external_wait'), and explicitly not 'has_triggered'.
  bool BarrierImpl::add_waiter(gen_t needed_gen,
                               EventWaiter *waiter /*, bool pre_subscribed = false*/)
  {
    bool trigger_now = false;
    bool trigger_poisoned = false;
    PendingSends sends;
    {
      AutoLock<> a(mutex);

      // RULE 8 step 3 - THE CONSULTATION SIGNAL, and it is recorded on BOTH
      //  branches below.  Action C records it even when the generation has
      //  already triggered ("skip to 3"): a node repeatedly asking about
      //  generations it has already seen is still using this barrier, and
      //  retiring it would only cost it a pull the next time it waits.
      note_consultation_locked();

      if(needed_gen > generation.load()) {
        Generation *g;
        std::map<gen_t, Generation *>::iterator it = generations.find(needed_gen);
        if(it != generations.end()) {
          g = it->second;
        } else {
          g = new Generation;
          generations[needed_gen] = g;
          log_barrier.info() << "added tracker for barrier " << make_barrier(needed_gen);
        }
        g->local_waiters.push_back(waiter);

        if(needed_gen > gen_subscribed.load()) {
          gen_subscribed.store(needed_gen);
        }
        // step 4: pull if this node is not covered.  A node already in the
        //  owner's published set is covered for EVERY generation, so needing a
        //  higher one is not on its own a reason to speak.
        consult_subscribe_locked(sends);
      } else {
        // needed generation has already occurred - trigger this waiter once we let go
        // of lock.  Its poison status is whatever we know, which
        // PoisonAccurate says is exactly the truth up to our own watermark.
        trigger_now = true;
        trigger_poisoned = is_generation_poisoned(needed_gen);
      }
    }

    emit_pending_sends(sends);

    if(trigger_now) {
      // the CALLER's budget, never a manufactured one
      //  (tla/STATE_AND_LOCKING.md section 5 R2)
      waiter->event_triggered(trigger_poisoned, TimeLimit::responsive());
    }

    return true;
  }

  bool BarrierImpl::remove_waiter(gen_t needed_gen, EventWaiter *waiter)
  {
    AutoLock<> a(mutex);

    if(needed_gen <= generation.load()) {
      // already triggered, so nothing to remove
      return false;
    }

    // find the right generation - this should not fail
    std::map<gen_t, Generation *>::iterator it = generations.find(needed_gen);
    assert(it != generations.end());
    bool ok = it->second->local_waiters.erase(waiter);
    assert(ok);
    return true;
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL action S - a pull reaches the owner (rules 3 and 5).
  //  One critical section covers the set mutation and the version stamp,
  //  because rule 2 requires the 'set_ver' a recipient gates on to be the one
  //  that describes the set it is gating against.
  //
  void BarrierImpl::handle_remote_subscription(NodeID subscriber,
                                               EventImpl::gen_t subscribe_gen,
                                               EventImpl::gen_t last_known,
                                               const void *data, size_t datalen)
  {
    // take the lock and add the subscribing node - notice if they need to be notified
    // for
    //  any generations that have already triggered
    EventImpl::gen_t trigger_gen = 0;
    EventImpl::gen_t previous_gen = 0;
    void *final_values_copy = 0;
    size_t final_values_size = 0;
    NodeID forward_to_node = (NodeID)-1;
    // the scalable reply (rule 5).  Composed here, sent after the unlock (S2).
    bool send_reply = false;
    EventImpl::gen_t reply_wm = 0;
    uint64_t reply_sv = 0;
    std::vector<gen_t> reply_poison;

    do {
      AutoLock<> a(mutex);

      EventImpl::gen_t active_generation = generation.load();

      // first check - are we even the current owner?
      if(owner != Network::my_node_id) {
        forward_to_node = owner;
        break;
      }

      if(redop_id == 0) {
        // ---- THE SCALABLE PATH ------------------------------------------
        //
        // RULE 3 - THE ADD IS MANDATORY.  Refusing it strands a waiter;
        //  refusing a REMOVAL only costs bandwidth, which is the asymmetry the
        //  whole discretionary-shrink cost test rests on.  A subscribe also
        //  retracts any departure intent this node had collected - the model's
        //  'wantOut' = 'wantOut \ {m.from}'.
        const bool was_in = sub_set.contains(subscriber);
        sub_set.add(subscriber);
        if(!was_in) {
          // RULE 2 - the version moves on EVERY change to the set
          set_ver += 1;
        }
        want_out.remove(subscriber);

        // RULE 5 - the reply is a DELTA keyed on what the subscriber said it
        //  already knew.  A notification cannot do this: it goes to nodes with
        //  different watermarks, and keying it per recipient is precisely the
        //  per-node map this design deleted.
        //
        // THE REPLY MUST CARRY THE WATERMARK, and it is sent even when nothing
        //  has triggered.  That is what covers the trigger-during-subscribe
        //  race, and it is what closes the subscriber's rule-7 pull window.
        // IMPLEMENTATION_PLAN section 5 - SUBSCRIBE FAN-IN.  This is the last
        //  unaggregated O(N) path in the design, so it is the number that says
        //  whether the escape hatch is ever needed.
        counters.subscribe_fan_in++;

        send_reply = true;
        reply_wm = active_generation;
        reply_sv = set_ver;
        const int npg = num_poisoned_generations.load();
        for(int i = 0; i < npg; i++) {
          const gen_t pg = poisoned_generations[i];
          if((pg > last_known) && (pg <= reply_wm)) {
            reply_poison.push_back(pg);
          }
        }
        break;
      }

      // ---- THE LEGACY / REDUCTION PATH, unchanged ------------------------
      // One subscribe message type, two reply shapes, forked HERE at the owner
      //  - which is exactly why a remote node never has to know in advance
      //  whether this is a reduction barrier (D2).

      // make sure the subscription is for this "lifetime" of the barrier
      assert(subscribe_gen > first_generation);

      bool already_subscribed = false;
      {
        std::map<unsigned, EventImpl::gen_t>::iterator it =
            remote_subscribe_gens.find(subscriber);
        if(it != remote_subscribe_gens.end()) {
          // a valid subscription should always be for a generation that hasn't
          //  triggered yet
          assert(it->second > active_generation);
          if(it->second >= subscribe_gen) {
            already_subscribed = true;
          } else {
            it->second = subscribe_gen;
          }
        } else {
          // new subscription - the node may have been subscribed in the past
          // NOTE: remote_subscribe_gens should only hold subscriptions for
          //  generations that haven't triggered, so if we're subscribing to
          //  an old generation, don't add it
          if(subscribe_gen > active_generation) {
            remote_subscribe_gens[subscriber] = subscribe_gen;
          }
        }
      }

      // as long as we're not already subscribed to this generation, check to see if
      //  any trigger notifications are needed
      if(!already_subscribed && (active_generation > first_generation)) {
        // the reply has to carry the reduction values the subscriber has not
        //  seen, so the owner needs a per-node record of what it last told each
        //  node.  This is the map the scalable path replaced with 'lk'.
        LegacyReductionState &ls = legacy_state();
        std::map<unsigned, EventImpl::gen_t>::iterator it =
            ls.remote_trigger_gens.find(subscriber);
        if((it == ls.remote_trigger_gens.end()) || (it->second < active_generation)) {
          previous_gen =
              ((it == ls.remote_trigger_gens.end()) ? first_generation : it->second);
          trigger_gen = active_generation;
          ls.remote_trigger_gens[subscriber] = active_generation;

          int rel_gen = previous_gen + 1 - first_generation;
          assert(rel_gen > 0);
          const int count = trigger_gen - previous_gen;
          final_values_size = count * redop->sizeof_lhs;
          final_values_copy = bytedup(final_values_base_locked(rel_gen, count) +
                                          ((rel_gen - 1) * redop->sizeof_lhs),
                                      final_values_size);
        }
      }
    } while(0);

    if(forward_to_node != (NodeID)-1) {
      BarrierSubscribeMessage::send_request(forward_to_node, me.id, subscribe_gen,
                                            last_known, subscriber);
    }

    if(send_reply) {
      log_barrier.info() << "replying to barrier subscribe: " << me
                         << " dest=" << subscriber << " lk=" << last_known
                         << " wm=" << reply_wm << " sv=" << reply_sv
                         << " pois=" << reply_poison.size();
      BarrierSubscribeReplyMessage::send_request(subscriber, me.id, reply_wm, reply_sv,
                                                 reply_poison);
    }

    // send trigger message outside of lock, if needed
    if(trigger_gen > 0) {
      BarrierTriggerMessage::send_request(subscriber, me.id, trigger_gen, previous_gen,
                                          first_generation, redop_id, final_values_copy,
                                          final_values_size);
    }

    if(final_values_copy) {
      free(final_values_copy);
    }
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL action D, OWNER SIDE - rule 8.
  //
  // One critical section, and it does exactly one thing: remember that this
  //  node would like to be dropped.  Nothing is decided here.  The shrink is
  //  chosen - or declined - inside action T, which is the only place it can be,
  //  because rule 1 requires the shrink to be published to the PRE-SHRINK set
  //  and action T is where that snapshot is taken.
  //
  void BarrierImpl::handle_remote_depart(NodeID from)
  {
    AutoLock<> a(mutex);

    if(owner != Network::my_node_id) {
      // 'owner' is write-once now that migration is gone, so a departure
      //  reaching a non-owner is not a state this protocol can produce.  Drop
      //  it rather than forward: an intent is worth nothing, rule 8 is free to
      //  lose them, and the node's own idle counter will offer another.
      return;
    }
    if(redop_id != 0) {
      // reduction barriers stay on the legacy eager path (D1) and have no
      //  subscriber set to shrink
      return;
    }

    counters.departs_received++;

    if(!sub_set.contains(from)) {
      // a stale intent: the node has already been removed, or never joined.
      //  Recording it would make the next cost test weigh a removal that is not
      //  actually on offer, and 'want_out' is filtered against 'sub_set' again
      //  at action T anyway.
      return;
    }

    want_out.add(from);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL action N - a notification arrives (BarrierNotify
  //  RecvNotify).  ONE critical section, in this order.
  //
  void BarrierImpl::handle_remote_notify(gen_t wm, gen_t prev, gen_t gather_gen,
                                         uint64_t sv, const gen_t *poison,
                                         size_t num_poisoned, bool inset,
                                         TimeLimit work_until)
  {
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    PendingSends sends;

    {
      AutoLock<> a(mutex);
      counters.notifies_received++;

      // STEP 1 - MEMBERSHIP, VERSION GATED, AND APPLIED EVEN ON A GAP.
      //  RULE 2: only a strictly newer version may change what this node
      //  believes, or a stale in-flight notification resurrects membership the
      //  owner has already dropped and the node hangs on its next wait.
      //  RULE 1: this message may be this node's ONLY notice of its own
      //  removal, so the membership half runs before - and independently of -
      //  the delta half below.
      if(sv > my_set_ver) {
        my_set_ver = sv;
        member = (inset ? MEMBER_YES : MEMBER_NO);
        if(member == MEMBER_NO) {
          // rule 8 - the request this node made has been granted, so the latch
          //  that kept it from asking twice has done its job
          depart_outstanding = false;
          // R6-03: this membership is over.  Whatever the application asked of
          //  this barrier belongs to it, not to the next one - a reclaim pull
          //  can put this node back in the set without the application ever
          //  waiting again, and judging that next wait as a rejoin is what
          //  doubled depart_K.
          consulted_since_join = false;
        }
      }

      // STEP 2.5 (ordered BEFORE the wake in step 3b) - THE GATHERING
      //  GENERATION (ARRIVAL_PROTOCOL section 11.5).  The owner declared the
      //  generation after this trigger fully eager so that the next rebuild's
      //  evidence completes by construction.  The declaration rides THIS
      //  message precisely so it can be applied in the same critical section
      //  that wakes this node's waiters: a woken waiter's next arrival then
      //  finds 'flushing' already set and reports WITH a map.  A separate
      //  flush message loses that race on nearly every generation (measured
      //  by the P_STEP probe: gathered=7-of-8 declines, forever).
      if(gather_gen > generation.load()) {
        Generation *ng = get_generation_locked(gather_gen);
        enter_flush_locked(*ng, gather_gen, sends);
      }

      // STEP 2 - the gap test.  A delta is only applicable if this node has
      //  already seen everything below 'prev'.
      const gen_t known = generation.load();
      const bool gap = (prev > known);
      const bool fresh = (!gap) && (wm > known);

      if(gap) {
        // STEP 3a - RULE 4: DISCARD THE DELTA ENTIRELY.  Applying it would
        //  advance the watermark over generations whose poison status this node
        //  cannot know, which is a waiter woken with the wrong poison status.
        //  It is NOT buffered: 'held_triggers' is not coming back, because the
        //  pull path has to exist anyway and is strictly simpler.
        counters.gap_pulls++;
        log_barrier.info() << "discarding barrier notify with gap: " << me
                           << " known=" << known << " (" << prev << " -> " << wm << ")";
      } else if(fresh) {
        // STEP 3b - poison first, then the watermark (section 3.5)
        publish_watermark_locked(wm, poison, num_poisoned, local_notifications,
                                 poisoned_notifications);
      }

      // STEP 4 - RULE 6.  A node removed while it still holds an outstanding
      //  waiter RE-SUBSCRIBES AT ONCE.  This is the correctness rule: the idle
      //  counter advances with the watermark, so a node waiting on a far-future
      //  generation LOOKS IDLE and can be dropped.  Declining to depart while
      //  holding a waiter is only an optimisation and is not sufficient on its
      //  own, because a waiter can be registered after the departure intent was
      //  collected and before the owner applies the shrink.
      const bool resub = (member == MEMBER_NO) && has_waiters_locked();
      if(resub) {
        // rule 8 - being dropped and immediately needing back in is the
        //  clearest churn signal there is, and it is exactly the case rule 6
        //  describes: a node parked on a far-future generation looks idle
        //  while the watermark climbs underneath it
        note_rejoin_locked();
        member = MEMBER_PENDING;
      }

      // STEP 5 - the pull, rule 7 gated
      if(gap || resub) {
        record_pull_locked(sends);
      } else {
        // R11-11: a node that asked to leave and then arrived far ahead may be
        //  holding records that only a watermark can free, and this may be the
        //  last notification it gets.  The test inside is made when a record is
        //  minted, and a node that has gone quiet mints none.
        maybe_reclaim_pull_locked(sends);
      }

      // STEP 6 - RULE 8, THE DEPARTURE HYSTERESIS.  It is evaluated here
      //  because this is where the watermark advances, and the idle counter is
      //  measured in watermark generations rather than in messages or in time.
      consider_departure_locked(sends);
    }

    emit_pending_sends(sends);
    deliver_waiters(local_notifications, poisoned_notifications, work_until);
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // NOTIFICATION_PROTOCOL action RP - the answer to a pull (BarrierNotify
  //  RecvReply).
  //
  void BarrierImpl::handle_remote_subscribe_reply(gen_t wm, uint64_t sv,
                                                  const gen_t *poison,
                                                  size_t num_poisoned,
                                                  TimeLimit work_until)
  {
    EventWaiter::EventWaiterList local_notifications, poisoned_notifications;
    PendingSends sends;

    {
      AutoLock<> a(mutex);

      // STEP 1 - the rule-7 window closes.
      //
      // T4-06: this clears the flag for ANY reply, including one that answers
      //  an EARLIER subscribe while a later one is still in flight.  The window
      //  then reopens early and a second pull can be issued for a generation
      //  the owner is already about to answer.  Harmless - the duplicate is a
      //  pull the protocol already permits (BarrierNotify's Consult allows the
      //  same two), membership is version-gated below so a late reply cannot
      //  resurrect it, and the owner answers both - but it is a redundant
      //  message, not the single outstanding pull rule 7 describes.
      pull_outstanding = false;

      // STEP 2 - RULE 2 again.  The SAME version gate is required here: a stale
      //  reply resurrects membership exactly the way a stale notify does.
      if(sv > my_set_ver) {
        my_set_ver = sv;
        member = MEMBER_YES;
      }

      // STEP 3 - RULE 5: the poison list is a DELTA above the 'lk' this node
      //  sent, so it is MERGED (add_poison_locked is idempotent), never
      //  substituted.  Substituting would drop the poison this node already
      //  knew about below 'lk'.
      if(wm > generation.load()) {
        publish_watermark_locked(wm, poison, num_poisoned, local_notifications,
                                 poisoned_notifications);
      }
      // STEP 4 - if the reply is not fresh, do not merge.  Safe because this
      //  node's poison knowledge is already exactly the truth up to its own
      //  (higher) watermark.

      // STEP 4.5 - the DEFERRED rule-8 judgment (see note_rejoin_locked): the
      //  reply's watermark is the first honest reading of how far the barrier
      //  moved while this node was out, so the churn test for a
      //  voluntary-consult rejoin runs here rather than at the consult.  The
      //  max() guards the rare case of a stale reply arriving after newer
      //  knowledge: judging with the LARGER clock only ever errs toward clean.
      if(rejoin_judge_pending) {
        const gen_t local_wm = generation.load();
        judge_rejoin_locked((wm > local_wm) ? wm : local_wm);
      }

      // STEP 5 - re-issue whatever rule 7 suppressed while this pull was
      //  outstanding.  The model only suppresses while a SUBSCRIBE is in
      //  flight; from the owner's consumption of it to the reply landing here
      //  the model WOULD have pulled, so anything recorded in 'pull_deferred'
      //  is issued now.  A node removed while still holding a waiter also
      //  recovers here, for the same reason it does in action N.
      const bool resub = (member == MEMBER_NO) && has_waiters_locked();
      if(resub) {
        note_rejoin_locked(); // rule 8 - see action N step 4
        member = MEMBER_PENDING;
      }
      if(pull_deferred || resub) {
        pull_deferred = false;
        record_pull_locked(sends);
      } else {
        // R11-11, as in action N: a removal that overtook this reply found the pull
        //  still outstanding and could not ask, so ask now.
        maybe_reclaim_pull_locked(sends);
      }

      // R6-03: MEASURE IDLENESS FROM WHAT THIS REPLY JUST TAUGHT US, NOT
      //  FROM A FROZEN WATERMARK.  'last_consult_wm' was recorded from
      //  generation.load() when the application consulted, and on a rank that
      //  had departed that is its own watermark, frozen however far behind
      //  the owner's.  This reply is exactly where a returning rank catches
      //  up - often by a long way - so without this, step 6 below saw an idle
      //  distance of every generation the rank had missed and departed again
      //  in this same critical section, with the waiter it had just woken
      //  already gone.  Its next wait() was then a rejoin inside the churn
      //  window and depart_K doubled.
      //
      //  ONLY HERE, and not in action N.  Doing it wherever the watermark
      //  advances resets the idle counter on every notification, so a genuinely
      //  idle rank never becomes eligible to leave at all - which is a worse
      //  bug than the one being fixed, and the one the shrink probe caught.
      if(consulted_since_join && (generation.load() > last_consult_wm)) {
        last_consult_wm = generation.load();
      }

      // STEP 6 - RULE 8.  The reply advances the watermark too - often by a
      //  long way, since it is what a node that had fallen behind catches up
      //  on - so the eligibility test belongs here for the same reason it
      //  belongs in action N.
      consider_departure_locked(sends);
    }

    emit_pending_sends(sends);
    deliver_waiters(local_notifications, poisoned_notifications, work_until);
  }

  bool BarrierImpl::get_result(gen_t result_gen, void *value, size_t value_size)
  {
    // generation hasn't triggered yet?
    if(result_gen > generation.load_acquire()) {
      return false;
    }

    // take the lock so we can safely see how many results (if any) are on hand
    AutoLock<> al(mutex);

    // if it has triggered, we should have the data
    int rel_gen = result_gen - first_generation;
    assert(rel_gen > 0);
    assert((size_t)rel_gen <= value_capacity);

    assert(redop != 0);
    assert(value_size == redop->sizeof_lhs);
    assert(value != 0);

    std::memcpy(value, &final_values[(rel_gen - 1) * redop->sizeof_lhs],
                redop->sizeof_lhs);
    return true;
  }

  ActiveMessageHandlerReg<BarrierTriggerMessage> barrier_handler_trigger;
  ActiveMessageHandlerReg<BarrierReportMessage> barrier_report_message_handler;
  ActiveMessageHandlerReg<BarrierFlushMessage> barrier_flush_message_handler;
  ActiveMessageHandlerReg<BarrierInvalidateMessage> barrier_invalidate_message_handler;
  ActiveMessageHandlerReg<BarrierNewPlanMessage> barrier_newplan_message_handler;
  ActiveMessageHandlerReg<BarrierAlterMessage> barrier_alter_message_handler;
  ActiveMessageHandlerReg<BarrierTsArrivalMessage> barrier_ts_arrival_message_handler;
  ActiveMessageHandlerReg<BarrierAdjustMessage> barrier_adjust_message_handler;
  ActiveMessageHandlerReg<BarrierSubscribeMessage> barrier_subscribe_message_handler;
  ActiveMessageHandlerReg<BarrierNotifyMessage> barrier_notify_message_handler;
  ActiveMessageHandlerReg<BarrierSubscribeReplyMessage> barrier_subscribe_reply_handler;
  ActiveMessageHandlerReg<BarrierDepartMessage> barrier_depart_message_handler;
}; // namespace Realm
