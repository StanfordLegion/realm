/*
 * Copyright 2027 Stanford University, NVIDIA Corporation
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

// events/barriers for Realm

#ifndef REALM_EVENT_H
#define REALM_EVENT_H

#include "realm/realm_c.h"
#include "realm/utils.h"
#include "realm/memory.h"

#include <vector>
#include <set>
#include <iostream>

/**
 * \file event.h
 * This file provides a C++ interface to the Realm events.
 */

namespace Realm {

  typedef ::realm_reduction_op_id_t ReductionOpID;

  /**
   * \class Event
   * Event is created by the runtime and is used to synchronize
   * operations.  An event is triggered when the operation it
   * represents is complete and can be used as pre and post conditions
   * for other operations. This class represents a handle to the event
   * itself and can be passed-by-value as well as
   * serialized/deserialized anywhere in the program. Note that events
   * do not need to be explicitly garbage collected.
   */
  class REALM_PUBLIC_API Event {
  public:
    typedef ::realm_id_t id_t;

    id_t id{REALM_NO_EVENT};

    Event() = default;
    constexpr explicit Event(id_t id)
      : id(id)
    {}

    constexpr operator id_t() const { return id; }

    bool operator<(const Event &rhs) const;
    bool operator==(const Event &rhs) const;
    bool operator!=(const Event &rhs) const;

    /**
     * \brief The value should be usued to initialize an event
     * handle. NO_EVENT is always in has triggered state .
     */
    static const Event NO_EVENT;

    /**
     * Check whether an event has a valid ID.
     * \return true if the event has a valid ID, false otherwise
     */
    bool exists(void) const;

    /**
     * Test whether an event has triggered without waiting.
     * \return true if the event has triggered, false otherwise
     */
    bool has_triggered(void) const;

    /**
     * Wait for an event to trigger.
     */
    void wait(void) const;

    /**
     * Used by non-legion threads to wait on an event - always blocking
     */
    void external_wait(void) const;

    /**
     * External wait with a timeout - returns true if event triggers, false
     * if the maximum delay occurs first
     * \param max_ns the maximum number of nanoseconds to wait
     * \return true if the event has triggered, false if the timeout occurred
     */
    bool external_timedwait(long long max_ns) const;

    /**
     * Fault-aware versions of the above (the above versions will cause the
     * caller to fault as well if a poisoned event is queried).
     * \param poisoned set to true if the event is poisoned
     * \return true if the event has triggered, false otherwise
     */
    bool has_triggered_faultaware(bool &poisoned) const;

    /**
     * Fault-aware versions of the wait function.
     * \param poisoned set to true if the event is poisoned
     * \return true if the event has triggered, false otherwise
     */
    void wait_faultaware(bool &poisoned) const;

    /**
     * Fault-aware versions of the external wait function.
     * \param poisoned set to true if the event is poisoned
     * \return true if the event has triggered, false otherwise
     */
    void external_wait_faultaware(bool &poisoned) const;

    /**
     * Fault-aware versions of the external timed wait function.
     * \param poisoned set to true if the event is poisoned
     * \param max_ns the maximum number of nanoseconds to wait
     * \return true if the event has triggered, false if the timeout occurred
     */
    bool external_timedwait_faultaware(bool &poisoned, long long max_ns) const;

    /**
     * Subscribe to an event, ensuring that the triggeredness of the
     * event will be available as soon as possible (and without having to call
     * wait).
     */
    void subscribe(void) const;

    /**
     * Attempt to cancel the operation associated with this event.
     * \param reason_data will be provided to any profilers of the operation
     * \param reason_size the size of the reason data
     */
    void cancel_operation(const void *reason_data, size_t reason_size) const;

    /**
     * Attempt to change the priority of the operation associated with this
     * event.
     * \param new_priority the new priority.
     */
    void set_operation_priority(int new_priority) const;

    ///@{
    /**
     * Create an event that won't trigger until all input events
     * have.
     * \param wait_for the events to wait for
     * \return the event that will trigger when all input events
     * have.
     */
    static Event merge_events(const Event *wait_for, size_t num_events);
    static Event merge_events(Event ev1, Event ev2, Event ev3 = NO_EVENT,
                              Event ev4 = NO_EVENT, Event ev5 = NO_EVENT,
                              Event ev6 = NO_EVENT);
    static Event merge_events(const std::set<Event> &wait_for);
    static Event merge_events(const span<const Event> &wait_for);
    ///@}

    /**
     * Create an event that won't trigger until all input events
     * have, ignoring any poison on the input events.
     * \param wait_for the events to wait for
     * \return the event that will trigger when all input events
     * have.
     */
    static Event merge_events_ignorefaults(const Event *wait_for, size_t num_events);
    static Event merge_events_ignorefaults(const span<const Event> &wait_for);
    static Event merge_events_ignorefaults(const std::set<Event> &wait_for);
    static Event ignorefaults(Event wait_for);

    /**
     * The following call is used to give Realm a bound on when the UserEvent
     * will be triggered.  In addition to being useful for diagnostic purposes
     * (e.g. detecting event cycles), having a "happens_before" allows Realm
     * to judge that the UserEvent trigger is "in flight".
     * \param happens_before the event that must occur before the UserEvent
     * \param happens_after the event that must occur after the UserEvent
     */
    static void advise_event_ordering(Event happens_before, Event happens_after);
    static void advise_event_ordering(const Event *happens_before, size_t num_events,
                                      Event happens_after, bool all_must_trigger = true);
    static void advise_event_ordering(const span<Event> &happens_before,
                                      Event happens_after, bool all_must_trigger = true);
  };

  /**
   * \class UserEvent
   * UserEvents are events that can be scheduled to trigger at a
   * future point in an application and can be waited upon
   * dynamically. This is in contrast to a Realm::Event, which must
   * be a direct consequence of the completion of a specific
   * operation.
   */
  class REALM_PUBLIC_API UserEvent : public Event {
  public:
    UserEvent() = default;
    constexpr UserEvent(id_t id)
      : Event(id)
    {}

    /**
     * Create a new user event.
     * \return the new user event
     */
    static UserEvent create_user_event(void);

    /**
     * Trigger the user event.
     * \param wait_on an event that must trigger before this user event
     * can.
     * \param ignore_faults if true, the user event will be triggered even if
     * the event it is waiting on is poisoned.
     */
    void trigger(Event wait_on = Event::NO_EVENT, bool ignore_faults = false) const;

    /**
     * Attempt to cancell all the operations waiting on this user
     * event.
     */
    void cancel(void) const;

    static const UserEvent NO_USER_EVENT;
  };

  /**
   * \class Barrier
   * A barrier is similar to a user event, except that it has a count
   * of how many threads (or whatever) need to "trigger" before the
   * actual trigger occurs.
   *
   * THE SETTLED SEMANTICS ARE RECORDED IN tla/barrier/RULINGS.md - the
   * performance contract, the lifetime and reuse rules, and every question
   * that has been put to the maintainer and answered. The prose below is the
   * contract for callers; RULINGS.md is the record of what was decided and
   * is the place to look before proposing a change to any of it. Where the
   * two disagree, this file is the one that is wrong.
   */
  class REALM_PUBLIC_API Barrier : public Event {
  public:
    typedef ::realm_barrier_timestamp_t
        timestamp_t; // used to avoid race conditions with arrival adjustments

    // ZERO BY DEFAULT, and that is load-bearing rather than tidiness.  A zero
    //  timestamp means "no alteration branch here"; any other value names an
    //  alteration the owner is expected to have heard of.  Left
    //  uninitialised, a handle built from an id - 'Barrier b; b.id = x;', or
    //  ID::convert<Barrier>() - carries whatever was on the stack, which is
    //  the client inventing a timestamp without knowing it.  It happens to be
    //  0 in an ordinary build and 0xfefe... under
    //  -ftrivial-auto-var-init=pattern, where both an arrival and an
    //  alteration on such a handle wait for an alteration that will never
    //  arrive.
    timestamp_t timestamp{0};

    static const Barrier NO_BARRIER;

    /**
     * Create a barrier expecting `expected_arrivals` arrivals per generation.
     *
     * ON A REDUCTION BARRIER, WHERE THE INITIAL VALUE COMES FROM. A value you
     * supply always wins, and its size must be the reduction's LHS size.
     * Supply none and the reduction's own IDENTITY is used - but only when it
     * can serve as an LHS: `identity` is an RHS value, so for an operator
     * whose LHS and RHS differ it is not a well-typed initial value, and such
     * an operator needs one supplied explicitly. No identity and no supplied
     * value is an error, as is a value on a barrier with no reduction at all.
     * Each of these is refused at creation with a message naming the reason;
     * they were debug-only assertions once, which meant a null pointer or a
     * wrong size was undefined behaviour in a release build.
     *
     * `expected_arrivals` MUST BE POSITIVE, and the count must be positive for
     * every generation of the barrier's life AT THE POINT THAT GENERATION
     * COMES UP (see alter_arrival_count). A barrier that expects no arrivals
     * has no defined meaning: there is nothing for a generation to wait for,
     * and zero is also the value Realm uses internally for "not yet known".
     *
     * A count may dip to zero or below TRANSIENTLY at a generation that is not
     * yet reachable, provided something orders the messages so that nothing can
     * observe it. Cancelling a raise from a later generation is the ordinary
     * case: the decrement may arrive first and leave that later generation
     * briefly non-positive, but it cannot be reached until the raise has landed
     * and the generation holding it has triggered. Where nothing orders the
     * messages - two processes altering the same generation independently - the
     * caller must keep the count positive under every interleaving, because
     * Realm cannot determine the order either.
     *
     * A program that drives any generation's count to zero is ILLEGAL,
     * including the case where every process lowers the count of the
     * generation after its last one until the final process takes it to zero.
     * Nobody arrives at that generation, but it still has no defined meaning.
     *
     * IT MUST ALSO NEVER EXCEED `UINT32_MAX`, UNDER ANY POSSIBLE ORDERING OF
     * ALTERATIONS. Alterations are persistent and arrive asynchronously, so it
     * is not enough for the steady-state count to fit: the positive deltas
     * applying to a generation must keep it under the limit no matter when the
     * negative ones land. The limit is where it is because a plan quota travels
     * the wire as a 32-bit value. Exceeding it is refused rather than
     * accommodated - earlier versions left such a process out of the
     * aggregation tree instead, and every round of that produced another bug in
     * the bookkeeping that excluded it.
     */
    static Barrier create_barrier(unsigned expected_arrivals, ReductionOpID redop_id = 0,
                                  const void *initial_value = 0,
                                  size_t initial_value_size = 0);

    /**
     * Release this barrier, allowing the runtime to recycle it.
     *
     * CALL IT EXACTLY ONCE, ANYWHERE IN THE MACHINE, ON A HANDLE NAMING THE
     * LAST GENERATION ANY PROCESS ARRIVED AT. It is NOT collective - one call
     * from one node ends the barrier's life for everybody - but the generation
     * it names is a GLOBAL property, not a local one: if process A arrives at
     * generations 1-3 while process B arrives at 1-5, a call made by A must
     * still name generation 5. (This paragraph used to say "the last
     * generation YOU arrived at", which is the same thing only when every
     * process stops together.)
     *
     * NAME A GENERATION SOMEBODY ARRIVES AT. The common loop shape is
     * `b = b.advance_barrier()`, which leaves `b` naming one generation PAST
     * the last one used. Destroying that handle names a generation nobody
     * arrives at. Destroy the handle you last arrived on instead.
     *
     * YOU NEED NOT WAIT FOR IT TO TRIGGER. Destruction may be called while the
     * generation it names is still open; the runtime reclaims the barrier once
     * that generation has triggered, which is its problem and not yours.
     *
     * A BARRIER MUST CAUSE AT LEAST ONE GENERATION TO TRIGGER. There is no
     * legal way to destroy a barrier that was created and never used - if an
     * error path may create one and skip it, run a generation anyway. This is
     * an obligation on the PROGRAM and not on the ORDERING: the generation need
     * not have triggered by the time you call this, which is what the paragraph
     * above says. Making every arrival and then destroying straight away is
     * fine.
     *
     * NO_BARRIER MAY NOT BE DESTROYED, and neither may a handle naming
     * generation 0: both fail the lookup of the barrier itself. Note this does
     * not conflict with the zero-count rule on arrive() - a zero-count arrival
     * on NO_BARRIER is a no-op, but destruction is not a zero call. A handle
     * whose `timestamp` is non-zero IS fine to destroy on: the timestamp is
     * Realm's bookkeeping and carries no meaning for you here.
     *
     * YOUR HANDLES KEEP WORKING. A barrier is a generational event structure
     * like any other event in Realm, and destruction does not invalidate
     * anything you hold. It makes the slot eligible to be handed out again;
     * a reused slot starts at the first generation past the last one used, so
     * every handle you already have continues to name a generation in the
     * past. has_triggered() and wait() on those generations stay legal for
     * ever, exactly as they would on a plain Event. Keep barrier handles in
     * precondition sets without ceremony.
     *
     * What you must NOT do is arrive at, or alter, a generation after the one
     * you named: that generation may belong to a different barrier.
     *
     * READING A REDUCTION RESULT IS ALSO SAFE AFTER DESTRUCTION. A slot that
     * ever carried reduction data is never recycled, so get_result() on any
     * generation of it keeps working for the life of the process. There is no
     * deadline to order your reads against.
     *
     * \return an event that triggers when the barrier has been released
     *         EVERYWHERE and the slot is safe to reuse - not merely when the
     *         last generation triggered. Remote nodes may still hold handles
     *         and live subscriptions after that, and this event is what waits
     *         for them. Chain it into your shutdown precondition if you need
     *         destruction to have completed.
     *
     *         It NEVER carries poison, even if generations of this barrier
     *         were poisoned: finishing a destruction is not a failure, and
     *         propagating poison here would taint an unrelated shutdown path.
     *
     * TODAY THIS RETURNS Event::NO_EVENT and nothing is recycled. The
     * semantics above are what a caller may rely on; the implementation is
     * weaker than the specification and will be completed separately. Code
     * written against the specification keeps working when it is.
     */
    Event destroy_barrier(void);

    /**
     * The highest generation a barrier handle can name.
     *
     * Spelled with the same macro the C binding uses
     * (REALM_BARRIER_MAX_PHASES) so the two cannot drift apart, and given its
     * value HERE so it can be asserted about at compile time - see the
     * static_asserts in barrier_impl.cc, which replace a DEBUG_REALM runtime
     * assert on a path a probe had to reach first.
     *
     * `static const` with an in-class initializer rather than `static
     * constexpr`, deliberately. Both are usable in constant expressions, but
     * only this one still REQUIRES the out-of-line definition in
     * barrier_impl.cc - and that definition is what keeps MAX_PHASES an
     * exported symbol. A `constexpr` member is implicitly inline, which took
     * the symbol out of the library and broke linking for anything compiled
     * against the old header; adding the definition back alongside it is
     * deprecated in C++17 and warns. This spelling keeps the symbol, keeps the
     * compile-time value, and warns about nothing.
     *
     * AN EARLIER VERSION OF THIS COMMENT CLAIMED A BUG THAT NEVER EXISTED, and
     * the correction is worth keeping. It said the previous spelling - a
     * namespace-scope `const` defined in barrier_impl.cc - was zero until a
     * dynamic initializer ran, and so was a static-initialization-order hazard
     * that could make every advance_barrier() return NO_BARRIER. That is
     * wrong: the initializer was a constant expression and the object
     * therefore had CONSTANT initialization, sitting in read-only data before
     * any code ran. Round 12 checked the symbol in a build of the very commit
     * that was being blamed. The change here is a tidy-up and an enabler for
     * the assertions; it fixed nothing, and it did not explain the
     * cross-compiled ppc64le test failure it was written in response to.
     */
    static const ::realm_event_gen_t MAX_PHASES = REALM_BARRIER_MAX_PHASES;

    /**
     * Advance a barrier to the next phase, returning a new barrier
     * handle. Attempts to advance beyond the last phase return NO_BARRIER
     * instead.
     *
     * The returned handle carries NO adjustment branch (see
     * alter_arrival_count), whichever handle it was advanced from. An
     * alteration is held open by an arrival at its own generation, and later
     * generations cannot trigger before that one, so they need no branch of
     * their own. (An earlier version of this note said a handle that carries
     * one "keeps its node out of the barrier's arrival tree permanently".
     * NOTHING IS PERMANENT: an arrival branch stops gating a node's arrivals
     * once the generation it names has triggered, and the node is then back on
     * the aggregating path. Carrying a branch longer than it is needed costs
     * latency for as long as it lasts and nothing after that.)
     *
     * Advance whichever handle you have. The result is safe to arrive on
     * except at the two ends: advancing the last phase returns NO_BARRIER, and
     * ADVANCING NO_BARRIER IS AN ERROR rather than a no-op - it names no
     * barrier, so there is no next phase of it. Check the result if your
     * program can reach MAX_PHASES. A handle naming generation 0 is likewise
     * not a phase: generations are numbered from 1, the phase before the first
     * is NO_BARRIER, and a hand-built generation-0 handle is refused by every
     * call that takes one.
     * \return the new barrier handle, or NO_BARRIER past the last phase.
     */
    Barrier advance_barrier(void) const;

    /**
     * Alter the arrival count of a barrier.
     *
     * The change is PERSISTENT: `delta` applies to this generation and to every
     * generation after it, not just to the phase the handle names. Alterations
     * accumulate, so +2 and +3 made on the same handle leave a net change of +5.
     *
     * That is deliberate, and it is why the call exists. If a change lasted
     * only one generation, a negative alteration would be nothing more than an
     * arrival; and every client would have to re-issue its alterations for
     * every future generation, which would stop Realm from carrying an arrival
     * tree across generations at all. If you want a change that lasts one
     * generation, arrive - do not alter.
     *
     * The rules below are what the barrier needs in order to stay correct while an
     * alteration is still travelling to its owner. The runtime cannot check most of
     * them, because it only ever sees the alterations that have reached it.
     *
     * THEY APPLY TO EVERY BARRIER. Realm carries arrivals by more than one
     * route - a reduction barrier sends them straight to the owner, where a
     * plain one aggregates them through a tree - and which route a barrier
     * takes is an implementation choice that may change. None of it is visible
     * here, and none of it relaxes anything below: a reduction barrier is
     * simply a smaller state machine enforcing the same contract. Write to
     * these rules whatever kind of barrier you hold.
     *
     * RAISING: KEEP AN ARRIVAL IN RESERVE, AND MAKE IT ON THIS HANDLE. When
     * you RAISE the count, you must still owe at least one arrival for the
     * generation you are altering, and you must make it after the alteration,
     * on the handle this call returns or on one descended from it. That arrival
     * is what keeps the generation open until the owner has learned of the
     * alteration, so an alteration with nothing left to hold it is a bug
     * however the count works out.
     *
     * IT MUST BE THIS HANDLE, NOT THE ONE YOU ALTERED. The returned handle
     * carries a timestamp Realm generated for this alteration. When an arrival
     * reaches the owner carrying a timestamp the owner has not yet seen an
     * alteration for, the owner knows an alteration is still in flight and
     * holds the arrival back rather than counting it. An arrival made on the
     * pre-alteration handle carries no such timestamp, so the owner cannot tell
     * it from an arrival you issued before altering and may count it against
     * the OLD count. On the node that altered, a local arrival floor happens to
     * catch this - and the floor belongs to the node that ALTERED, so it also
     * catches a plain arrival made on that same node when the owner is
     * somewhere else. What nothing catches is an arrival made on a DIFFERENT
     * node from the one that altered, racing the alteration to the owner.
     *
     * THE ARRIVALS YOU ADD GO ON THIS HANDLE TOO. A `+k` alteration needs
     * `k + 1` arrivals on the returned handle, or on handles descended from it:
     * the one you kept in reserve, and the `k` the alteration added.
     *
     * AN ARRIVAL ON A DESCENDANT COUNTS FOR EVERY ALTERATION IT DESCENDS FROM,
     * so chained raises SHARE their arrivals rather than each needing a fresh
     * set. THE RULE IS `k + 1` ARRIVALS ON THE RETURNED HANDLE OR ON ONE
     * DESCENDED FROM IT, and any split along the chain satisfies it. For
     * `h1 = b.alter(+1); h2 = h1.alter(+1);` three arrivals are needed, not
     * four, and it does not matter how they are divided: three on `h2`, or
     * one on `h1` and two on `h2`, are equally correct, because `h2`
     * descends from both and each arrival on it satisfies both. A handle may
     * be handed to another rank and chained again by either holder.
     * Two raises made on the SAME handle are not chained to each other and do
     * need `k + 1` each. An added
     * arrival made on a plain handle is indistinguishable from one issued
     * before the alteration, so those arrivals can complete the generation at
     * the OLD count while your alteration is still travelling - and the owner
     * then aborts on an alteration for a generation that has already triggered.
     *
     * Later generations may use any handle: they cannot trigger before this
     * one, and this one is held. Ranks with no stake in the alteration keep
     * using their own handles and are unaffected.
     *
     * Do not spread the handle further than it needs to go. Each node that
     * arrives on a handle carrying an alteration costs the barrier one plan
     * rebuild, and both it and the node that ISSUED the alteration stay off the
     * barrier's arrival tree until the generation the handle names has
     * triggered. Handing the handle to ranks that do not need it buys nothing.
     *
     * A HANDLE ORDERS ARRIVALS; IT DOES NOT ASSIGN THEM. Giving another node
     * this handle lets that node make arrivals ordered after your alteration. It
     * does not decide who owes what - your program does. You may hand the
     * obligation over, so the recipient makes the arrival instead of you, or
     * keep it and let the recipient use the handle for an arrival it already
     * owed. Both are legal; what matters is that the `k + 1` arrivals above
     * are ordered after the alteration, and that the arrivals issued across all
     * nodes for a generation add up to its count.
     *
     * A received handle is a reservation like any other, so you may alter
     * against it. To chain an alteration onto someone else's, alter on the
     * handle they gave you - an advanced handle no longer carries their
     * branch.
     *
     * An arrival that another node still owes is NOT yours to count. It is not
     * ordered against your alteration, so it can be made first and complete the
     * generation at the old count.
     *
     * WHO MAY RAISE. You may raise a generation's count only while you still
     * owe it an arrival - one of your own, or one handed to you on a handle. It
     * does not matter how many arrivals you have already made for that
     * generation, or how many alterations you have already issued: what matters
     * is that you have one left to make on the handle this call returns. A node
     * with nothing left to arrive with has nothing to hold the alteration open,
     * and the generation can complete at the old count while the alteration is
     * still travelling.
     *
     * Lowering the count carries no such requirement; see LOWERING below.
     *
     * Two or more alterations may be made on the same handle without ordering them
     * against each other, but each one needs its own reserved arrival. An arrival
     * made on one alteration's handle says nothing about the others.
     *
     * ARRIVE EXACTLY AS MANY TIMES AS THE COUNT SAYS. Making more arrivals than the
     * count calls for is undefined behavior. Realm reports some cases and will keep
     * reporting more over time, but it cannot detect all of them: it counts arrivals
     * without recording which node made them, so a surplus arrival can look exactly
     * like one that was already counted.
     *
     * KEEP THE COUNT POSITIVE. A generation's count must be positive at every
     * point after the PREVIOUS generation has triggered. Before that moment it
     * may dip - see below - because nothing can observe it; from that moment
     * on, the generation is reachable and the count has to make sense. Realm
     * aborts if the count of the next generation to trigger is ever zero or
     * below, and again at the trigger itself.
     *
     * The check is at the trigger and not at every alteration, because the
     * owner applies alterations in RECEIVE order and that order is allowed to
     * dip. A decrement naming a later generation than the raise it cancels can
     * reach the owner first, and the count for that later generation is then
     * briefly non-positive. Nothing can observe it: generations trigger in
     * order, the raise is held open by its reserved arrival at its OWN
     * generation, and the later generation cannot be reached until the earlier
     * one has triggered - which it cannot do until the raise has landed.
     *
     * "AFTER THE PREVIOUS GENERATION HAS TRIGGERED" IS BY THE OWNER'S CLOCK.
     * The owner is what decides when a generation triggered, and every
     * alteration is applied there. Do not try to reason about whether your
     * alteration is seen before or after a trigger: that ordering is the
     * owner's to answer and not yours, and a program written to depend on your
     * answer is wrong even when it works. What you can rely on is the handle -
     * an arrival carrying a timestamp is held until the alteration it names has
     * been applied - and nothing else.
     *
     * NOTHING ORDERS TWO TASKS ON ONE NODE. If a task that arrives must run
     * after a task that alters, that ordering is YOURS to arrange - with a
     * precondition, a completion event, whatever your program already uses.
     * Realm does not derive ordering from scheduling, and the rules below are
     * the whole of what it does derive: a handle's timestamp, and nothing
     * else. Two tasks on one node are as unordered as two nodes.
     *
     * A DEFERRED ARRIVAL IS ORDERED BY ITS HANDLE, NOT BY ITS PRECONDITION.
     * "Make it after the alteration" means make it ON THE RETURNED HANDLE; it
     * does not matter whether the precondition fires before or after the
     * alteration lands, because the gate is the timestamp the handle carries.
     * An arrival that reaches the owner carrying a timestamp it has not yet
     * applied is held back, whenever its precondition happened to fire.
     *
     * POISON FLOWS THROUGH AN ARRIVAL. An arrival whose precondition is
     * poisoned poisons the generation: the arrival still happens, because
     * withholding it would hang the barrier instead of telling anyone the
     * truth. A DECREMENT THAT CANCELS AN ARRIVAL CARRIES NO POISON WITH IT -
     * the cancelled arrival never happened, so there is nothing to carry.
     * A DECREMENT CANNOT BE POISONED AT ALL: alter_arrival_count takes no
     * precondition, in C++ or in C, and that is deliberate. There is
     * likewise no poison-proof arrival; if one is ever needed it can be
     * added without changing any of this.
     *
     * USING A BARRIER THAT IS GONE IS A LOUD ERROR WHERE IT CAN BE SEEN.
     * Arriving at or altering NO_BARRIER, or a generation this node already
     * knows has triggered, aborts - locally that test is exact, so it never
     * fires on a correct program. The owner's receive path deliberately does
     * NOT do this: once a generation's record is freed it cannot tell a stale
     * cumulative value from a genuinely late arrival, so a check there would
     * refuse correct programs. Nothing detects use of a DESTROYED barrier; see
     * destroy_barrier().
     *
     * WHAT ORDERS WHAT. A timestamp orders an operation against the
     * ALTERATIONS whose handles it descends from, and against nothing else. An
     * alteration carrying it is applied after every alteration in that chain;
     * an arrival carrying it is held back until the alteration that produced
     * it has landed. That is the whole guarantee. In particular, TWO ARRIVALS
     * MADE ON THE SAME HANDLE ARE NOT ORDERED AGAINST EACH OTHER: they carry
     * the same timestamp and name the same gate, so they may reach the owner
     * in either order. Two chains that do not refer to each other are PARALLEL, and
     * every interleaving of them is possible - so your program must be correct
     * under all of them, not just the one you had in mind.
     *
     * So the rule above has to hold under every interleaving of the parallel
     * chains that can reach a generation, not merely under the order you
     * issued them in. For alterations naming the SAME generation that means
     * every interleaving of them; across generations the trigger of the
     * earlier one does the ordering for you.
     *
     * CHAIN YOUR DECREMENTS WITHIN A GENERATION. Alterations that name the SAME
     * generation have no such protection: there is no earlier generation whose
     * trigger orders them. A negative alteration must therefore be made on a
     * handle that came from every alteration FOR THAT GENERATION whose arrivals
     * it cancels, so the owner applies them in the order you issued them. Made
     * on an unrelated handle, it can reach the owner first and cancel an
     * arrival that was holding the generation open for a raise still in flight.
     *
     * Across generations you need nothing. A handle's timestamp belongs to one
     * generation, so an advanced handle carries no branch to chain to - and it
     * does not need one. To cancel a raise from a later generation, just issue
     * the decrement on that generation's handle.
     *
     * Nor does it matter which of the two you ISSUE first. One node may lower
     * G+1 before another raises G, with no synchronization between them: the
     * dip is at a generation that cannot be reached until G has triggered, and
     * G cannot trigger until the raise has landed.
     *
     * WITHIN ONE GENERATION, a decrement cannot cancel two alterations that
     * are not ordered against each other, such as a +1 from one node and a +1
     * from another: a handle carries ONE branch, so there is no handle
     * descended from both. Issue one decrement per alteration, each on that
     * alteration's own handle. Across generations this does not arise - the
     * earlier generation's trigger orders them - so a single decrement at G+1
     * may cancel two unordered raises made at G.
     *
     * LOWERING: A NEGATIVE ALTERATION IS ITSELF AN ARRIVAL for the generation
     * it names, and a persistent count change for the ones after it. So it
     * needs no further arrival to hold it, and the handle it returns needs no
     * arrival of its own: it discharges the obligation it cancels. The
     * generation's count may still be positive afterwards - other nodes' own
     * obligations are untouched and have nothing to do with this branch.
     *
     * You do NOT have to owe an arrival in order to lower the count. What a
     * decrement must do is cancel an arrival that will not be issued: one of
     * yours, or one another node has agreed not to make. The books have to
     * balance - the arrivals actually issued for a generation must add up to
     * the count that generation ends with.
     *
     * A decrement may cancel the arrivals a RAISE added, including the one the
     * raise reserved. `h = b.alter(+k); h.alter(-(k+1));` is legal: it raises
     * for k pieces of work, then withdraws all of them and the alterer's own
     * arrival with them. The decrement is chained to the raise, so the owner
     * applies them in that order, and nothing is left owing.
     *
     * PARTIAL CANCELLATION COMPOSES AS THE ARITHMETIC SUGGESTS, and the full
     * cancellation above is one case of it rather than the rule: a chained
     * `+k` followed by `-j` needs `max(k + 1 - j, 0)` arrivals. Withdraw three
     * of five and three are still owed; withdraw all five and the alterer's
     * own reserved arrival with them, as above, and none are.
     *
     * AND THEY MAY BE SPLIT ALONG THE CHAIN, exactly as for a chain of raises.
     * A cancellation changes HOW MANY arrivals are owed and not which handle
     * carries them: each must be the handle an alteration returned or one
     * descended from it, which is what orders it after that alteration, and
     * any split across those handles is legal.
     *
     * YOU MAY CANCEL MORE THAN YOU RAISED. `h = b.alter(+1); h.alter(-3);` is
     * legal, and the arrival obligation floors at zero rather than going
     * negative - such a chain owes no arrival. What bounds it is not this rule
     * but the COUNT: the total expected arrival count of a generation may
     * never go to zero or below, UNDER EVERY ORDERING OF THE MESSAGES THAT THE
     * HANDLE TIMESTAMPS DO NOT ALREADY PIN. That last clause is the whole of
     * it - a handle's timestamp is the only thing that orders one alteration
     * or arrival before another, so every ordering it does not fix is one your
     * program has to survive. It is not enough that the ordering you have in
     * mind keeps the count positive. The chain above on a barrier expecting 8
     * leaves 6 and is fine; the same chain on a barrier expecting 2 is
     * illegal, and Realm aborts when it sees the count of the next generation
     * to trigger go non-positive.
     *
     * SO AN AGREED CANCELLATION MAY NOT WITHDRAW THE ARRIVAL THAT IS HOLDING A
     * RAISE OPEN. Cancelling an arrival another process has agreed not to make
     * is fine for an ORDINARY arrival. It is not fine for the one reserved by
     * an outstanding raise, because that arrival IS the pin: take it away and
     * nothing orders the raise before the generation completes, so an ordering
     * exists in which the generation triggers at the old count and the raise
     * then lands on a generation that has already gone. Measured, not argued -
     * with the raise 0.2 s late the barrier triggers early and then aborts.
     * Let the reserving arrival be made, or cancel the raise itself.
     *
     * THE RULE APPLIES TO YOU TOO WHEN YOU KEEP THE HANDLE. If you raise and
     * then make the added arrivals yourself, make them on the handle you got
     * back. It may appear to work without that - a process that has an
     * alteration outstanding has its later arrivals ordered behind it by
     * machinery you cannot see - but that machinery is not part of this
     * contract and a future implementation need not have it. The ordering
     * Realm derives is the handle's timestamp and nothing else, as stated
     * above, so the handle is the only thing you may rely on.
     *
     * AT THE GENERATION THIS HANDLE NAMES. A raise is persistent, so it adds
     * an arrival here and at every generation after. The `k + 1` rule is about
     * the obligations at THIS generation; the recurring ones later may be made
     * on any handle, and in fact must be - advancing clears the timestamp, so
     * a later generation's arrival cannot carry this branch even if you want
     * it to.
     *
     * BUT A GENERATION STILL NEEDS ONE REAL ARRIVAL. A decrement stands in for
     * an arrival; it cannot be the only one a generation ever gets. Cancelling
     * the last outstanding arrival drives the count to zero, and a count of
     * zero or below is an error whatever produced it.
     *
     * Realm cannot check that, and the failure is not reported where you made
     * it - nor, in general, anywhere useful. If you cancel an arrival that some
     * other node then makes anyway, that node reports nothing: the surplus is
     * either absorbed silently or surfaces at the OWNER, which aborts on an
     * alteration for a generation that has already triggered - an error that
     * names neither the node that over-arrived nor the node that cancelled.
     * Cancelling an arrival you own yourself at least keeps the mistake on a
     * single node, which is the only reason to prefer it.
     *
     * THE HANDLE'S TIMESTAMP IS REALM'S, AND IT BELONGS TO ONE GENERATION.
     * `Barrier::timestamp` is public and you may copy a handle, pass it between
     * nodes, and assign the timestamp Realm gave you onto another handle for
     * the SAME GENERATION OF THE SAME BARRIER - that is how you hand an
     * obligation to another node. The barrier matters as much as the
     * generation: a timestamp moved onto a handle for a different barrier names
     * an alteration that barrier's owner has never seen and never will, so an
     * arrival carrying it is held back for ever.
     *
     * Two things you may not do. Do not invent a timestamp: only a value Realm
     * produced from an alteration means anything, and a made-up one names an
     * alteration that will never arrive, so the owner waits for it for ever. Do
     * not move a timestamp to another generation, earlier or later: a timestamp
     * applies only to the generation it was created for. Carrying one forward
     * keeps its node out of the arrival tree for generations that never needed
     * it; carrying one backward re-opens a gate below the generation that
     * needed it. advance_barrier() and get_previous_phase() clear the timestamp
     * for exactly this reason.
     *
     * A zero timestamp means "no alteration branch here" and is always safe.
     *
     * COMPARISON AND HASHING IGNORE THE TIMESTAMP. `operator==`, `operator<`
     * and `std::hash<Barrier>` look only at the id, so two handles for the same
     * generation that sit on different alteration branches are equal, compare
     * equivalent, and hash alike. Storing handles in a `std::set`, or using one
     * as a map key, therefore keeps an arbitrary one of them and silently
     * discards the other's branch. Keep the handle you were given; do not
     * round-trip it through a container that deduplicates.
     *
     * Breaking any of these rules is a fatal application error. Realm reports what
     * it can, but a report may come long after the mistake, and which error you get
     * can depend on the order messages happened to arrive in. In the worst case the
     * barrier simply triggers too early.
     *
     * What Realm does check, so you know what silence is worth: an alteration
     * that reaches a generation which has already triggered aborts; a count
     * driven to zero or below aborts; and a count-raising alteration that
     * nothing was ever ordered after is reported as a warning where the
     * generation triggers, on a best-effort basis - it can miss, and it says
     * only that the run was lucky, not that it was correct.
     *
     * This call is nonblocking and performs no round trip to the barrier's owner.
     *
     * \param delta the amount to adjust the arrival count by. A delta of 0
     *        changes nothing and returns this handle unchanged, timestamp and
     *        all; it does not create an alteration.
     * \return the new barrier handle, carrying this alteration's causal
     *         timestamp - or this handle unchanged when `delta` is 0.
     */
    Barrier alter_arrival_count(int delta) const;

    /**
     * Get the previous phase of a barrier. As with advance_barrier(), the
     * returned handle carries no adjustment branch: a timestamp belongs to the
     * generation it was created for, and carrying one backwards would re-open
     * a gate below the generation that needed it.
     * THERE IS NO PHASE BEFORE THE FIRST ONE. Generation 1 is the first a
     * caller can arrive at, so asking for the phase before it - or before
     * generation 0 - returns NO_BARRIER rather than a handle. NO_BARRIER
     * reads as already-triggered, which is the only thing the old clamped
     * handle was good for, and it does not compare equal to a live barrier
     * the way a handle naming generation 0 did.
     *
     * \return the previous phase of the barrier, or NO_BARRIER if there is
     *         none
     */
    Barrier get_previous_phase(void) const;

    /**
     * Arrive at a barrier, satisfying `count` of this generation's arrivals.
     *
     * IF `wait_on` IS POISONED, THIS GENERATION IS POISONED. Everyone waiting on
     * it is woken with a poisoned status, so a failure upstream is reported
     * rather than lost. The arrival still counts; refusing to count it would
     * hang the barrier instead of poisoning it.
     *
     * A COUNT OF ZERO DOES NOTHING, SILENTLY, ON ANY HANDLE. It satisfies no
     * arrival, so `wait_on` gates nothing, a poisoned `wait_on` poisons
     * nothing, and any `reduce_value` is discarded. The call returns without
     * contacting the barrier at all. It is a CORRECT call on any handle -
     * including NO_BARRIER and a handle whose generation has already triggered
     * - because it touches no state there is anything to be wrong about: the
     * model is free(NULL). The same holds for alter_arrival_count with a delta
     * of 0, which returns the handle unchanged.
     *
     * No warning is logged. An earlier version logged one, on the reasoning
     * that a zero count is more likely to be a miscomputed count than a
     * deliberate no-op; that reasoning was rejected, because an allocator does
     * not warn you for free(NULL) either.
     *
     * The one arrival that cannot carry poison is an arrival on a REDUCTION
     * barrier, which aborts instead (see below).
     *
     * A barrier can retain a limited number of poisoned generations - 16 by
     * default. Poisoning one more aborts the process with a message naming the
     * limit, because forgetting one would wake a later waiter with the wrong
     * status.
     *
     * THE COUNT IS FOR THE BARRIER'S WHOLE LIFE, not for how many are poisoned
     * at once. Nothing forgets a poisoned generation, so the seventeenth one
     * aborts however far apart they were. This matters more than it sounds:
     * an arrival preconditioned on the barrier's own previous generation
     * passes poison forward, so ONE poisoned producer poisons every generation
     * after it and the job aborts 16 generations later, far from the cause. Raise it by
     * REBUILDING REALM with -DREALM_BARRIER_POISON_LIMIT=N (it is a Realm build option;
     * defining it in your own translation unit has no effect, because the limit is
     * compiled into the library). It must be a positive integer that fits in an `int`.
     * The build rejects a value that is zero, negative or not a number; a value too large
     * for an `int` is NOT caught at configure time and will misbehave at run time.
     *
     * Raising it costs time as well as memory. The storage is allocated once
     * per poisoned barrier at that size and lives as long as the barrier does,
     * and the poison lookup is a linear scan of the recorded generations - so
     * every query asking whether a poisoned barrier has triggered pays O(limit)
     * in the worst case, not just the allocation.
     *
     * On a REDUCTION barrier a poisoned precondition aborts instead: poison is
     * not carried on that path, so the alternative would be a result that
     * silently includes a value from a producer that failed.
     *
     * ONE NODE'S ARRIVALS FOR ONE GENERATION HAVE A CEILING. The limit is on
     * what one node may legitimately contribute to one generation, counting
     * every arrival it makes however many calls that takes. It is an obligation
     * on you rather than a running total Realm keeps: the check is applied to
     * each arrival STREAM as it is summed, so a node that splits its arrivals
     * across several handles can exceed the limit without any single check
     * firing.
     * It is about 1.4e14 (2^47) on a standard build. DO NOT READ THAT AS OUT
     * OF REACH: arrive() takes a COUNT, so one call contributes as much as you
     * ask it to, and roughly 65,000 calls of INT_MAX apiece get there in well
     * under a second. An earlier version of this note described the limit as
     * "39 hours of arrivals at a billion per second", which silently assumed
     * one arrival per call and made a reachable limit sound theoretical.
     * Exceeding it is a
     * fatal error naming the limit.
     *
     * The number is derived, not chosen: the owner sums one count per node into
     * a signed 64-bit total, and a job has at most 2^NODE_FIELD_WIDTH nodes
     * (`ID::NODE_FIELD_WIDTH`, 16 by default, so ~65k ranks), so the ceiling is
     * INT64_MAX >> NODE_FIELD_WIDTH. Building Realm with a wider node-id field
     * to support more ranks lowers this ceiling by the same number of bits.
     *
     * IN PRACTICE A MUCH LOWER LIMIT BINDS FIRST, and it is the one to design
     * against: THE EXPECTED ARRIVAL COUNT OF ANY GENERATION MAY NEVER EXCEED
     * UINT32_MAX. That is a limit on the count the barrier is waiting for, not
     * on the arrivals you make, and it must hold under EVERY ordering of the
     * alterations in flight - a raise that would exceed it is an error even if
     * a decrement already issued would have brought the total back down, since
     * you do not control which the owner applies first. Exceeding it is a fatal
     * error naming the generation and the count. No legal program can then
     * reach the per-node ceiling above, since one node's share of a generation
     * cannot exceed what that generation expects without over-arriving, which
     * is an error already; the ceiling is kept as defence in depth.
     *
     * A COUNT ABOVE INT_MAX IS ONLY ALLOWED WITHOUT A VALUE. Any count is fine
     * on its own - it is sent in pieces. But `reduce_value` is applied once per
     * CALL, not once per arrival, so the pieces cannot each carry it and the
     * call cannot be split. Passing both aborts with a message naming the limit.
     * Split it yourself instead: several arrive() calls, each of at most
     * INT_MAX - and on a reduction barrier each of them carries a value, the
     * extra ones carrying the reduction's IDENTITY, which leaves the result
     * unchanged. Do not make count-only calls on a reduction barrier; see
     * below.
     *
     * \param count the amount to adjust the arrival count by
     * \param wait_on an event that must trigger before the arrival count
     * can be adjusted.
     * ON A REDUCTION BARRIER, EVERY ARRIVAL CARRIES A VALUE. There is no such
     * thing as a count-only arrival there: an arrival that contributes nothing
     * to the reduction still has to say so, by passing the reduction's
     * IDENTITY. A generation that completes without a single value-carrying
     * arrival has no result to produce, and a client that needs to arrive more
     * times than one call allows passes the identity on the extra calls.
     *
     * A DECREMENT IS THE ONE EXCEPTION: it is an arrival without a value.
     * alter_arrival_count carries no value and cannot, so the rule above does
     * not reach it. Lowering the count on a reduction barrier is legal and
     * contributes nothing to the result.
     *
     * Passing a null pointer with a non-zero size is an error, not a value.
     *
     * THE SIZE IS WHAT COUNTS, not the pointer. Realm decides an arrival is a
     * reduction arrival from `reduce_value_size > 0`, so (non-null, 0) is an
     * ordinary arrival and the value is ignored, while (null, >0) reads
     * through a null pointer and is refused, as above. Pass both or neither.
     *
     * Passing a value to a barrier created with no reduction op is a client
     * error. Realm does not reliably diagnose it: the paths that notice work
     * from the size alone, because a value-carrying arrival has to be
     * recognised on nodes that have not yet learned the barrier's reduction
     * op.
     *
     * `reduce_value` NEED ONLY SURVIVE THE CALL. Realm copies it before
     * arrive() returns - on every path, including a deferred arrival whose
     * precondition has not fired and an arrival forwarded to another node -
     * so you may free or reuse the buffer as soon as the call returns. You do
     * NOT have to keep it alive until the arrival takes effect.
     *
     * \param reduce_value if non-null, the value will be used to update the
     * reduction value associated with the barrier.
     * \param reduce_value_size the size of the reduction value
     */
    void arrive(unsigned count = 1, Event wait_on = Event::NO_EVENT,
                const void *reduce_value = 0, size_t reduce_value_size = 0) const;

    /**
     * Get the resulting barrier value.
     * \param value the resulting value
     * \param value_size the size of the resulting value
     * \return true if the value was retrieved, false if this generation has
     *         not triggered yet.
     *
     * This does NOT subscribe to the barrier: on a node that has not already
     * learned of the generation it will keep returning false. Wait on the
     * barrier, or subscribe, before relying on it.
     *
     * ONE SUBSCRIPTION COVERS THAT GENERATION AND EVERY EARLIER ONE - NOT
     * LATER ONES. A process that has subscribed to a generation may poll this
     * - or has_triggered() - for that generation and for any below it, without
     * subscribing again.
     *
     * POLLING A LATER GENERATION DOES NOT WORK AND WILL HANG. Nothing
     * undertakes to tell you about a generation you never asked for: subscribe
     * at generation 1, poll upward, and the runtime may drop you from its
     * notification set while you wait for a generation you never subscribed
     * to. Subscribe again - wait on the later generation, or query it - for
     * each generation you intend to poll.
     *
     * (An earlier version of this paragraph said the opposite in both
     * directions: that one subscription covered every LATER generation and
     * that polling an EARLIER one was what you may not do. It was wrong on
     * both counts. The runtime has always behaved as described above, so a
     * client written against the old text hangs - reported twice before this
     * correction landed.)
     *
     * The runtime may drop a process that has gone quiet from its notification
     * set and re-add it when it next asks for something, and that is invisible
     * to you: it is not a reason for a polling loop to re-subscribe for a
     * generation it already holds a subscription for, and such a loop must not
     * stop working because the runtime has reorganised itself underneath it.
     */
    bool get_result(void *value, size_t value_size) const;
  };

  /**
   * \class CompletionQueue
   * A completion queue funnels the completion of unordered events into a
   * single queue that can be queried (and waited on) by a single servicer
   * task.
   */
  class REALM_PUBLIC_API CompletionQueue {
  public:
    typedef ::realm_id_t id_t;

    id_t id;
    bool operator<(const CompletionQueue &rhs) const;
    bool operator==(const CompletionQueue &rhs) const;
    bool operator!=(const CompletionQueue &rhs) const;

    static const CompletionQueue NO_QUEUE;

    bool exists(void) const;

    /**
     * Create a completion queue that can hold at least 'max_size'
     * triggered events (at the moment, overflow is a fatal error).
     * A 'max_size' of 0 allows for arbitrary queue growth, at the cost
     * of additional overhead.
     * \param max_size the maximum size of the queue
     * \return the completion queue
     */
    static CompletionQueue create_completion_queue(size_t max_size);

    /**
     * Destroy a completion queue.
     * \param wait_on an event to wait on before destroying the
     * queue.
     */
    void destroy(Event wait_on = Event::NO_EVENT);

    ///@{
    /**
     * Add an event to the completion queue (once it triggers).
     * non-faultaware version raises a fatal error if the specified 'event'
     * is poisoned
     * \param event the event to add
     */
    void add_event(Event event);
    void add_event_faultaware(Event event);
    ///@}

    /**
     * Requests up to 'max_events' triggered events to be popped from the
     * queue and stored in the provided 'events' array (if null, the
     * identities of the triggered events are discarded).
     * This call returns the actual number of events popped, which may be
     * zero (this call is nonblocking).
     * When 'add_event_faultaware' is used, any poisoning of the returned
     * events is not signalled explicitly - the caller is expected to
     * check via 'has_triggered_faultaware' itself.
     * \param events the array to store the events in
     * \param max_events the maximum number of events to pop
     * \return the number of events popped
     */
    size_t pop_events(Event *events, size_t max_events);

    /**
     * Get an event that, once triggered, guarantees that (at least) one
     * call to pop_events made since the non-empty event was requested
     * will return a non-zero number of triggered events.
     * Once a call to pop_events has been made (by the caller of
     * get_nonempty_event or anybody else), the guarantee is lost and
     * a new non-empty event must be requested.
     * Note that 'get_nonempty_event().has_triggered()' is unlikely to
     * ever return 'true' if called from a node other than the one that
     * created the completion queue (i.e. the query at least has the
     * round-trip network communication latency to deal with) - if polling
     * on the completion queue is unavoidable, the loop should poll on
     * pop_events directly.
     * \return the non-empty event
     */
    Event get_nonempty_event(void);
  };

}; // namespace Realm

#include "realm/event.inl"

#endif // ifndef REALM_EVENT_H
