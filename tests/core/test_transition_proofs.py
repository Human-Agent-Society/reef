"""SMT obligations for abstract transitions, paired with concrete tests in control, execution and storage.

Integer counts have no upper bound in these models. A transition is atomic. A PR number identifies
a conditional design and its companion tests in verification/README.md. The proof does not require
that PR to be present in this checkout or establish that the implementation refines the model.
"""

import pytest
from z3 import (
    And,
    Array,
    Bool,
    Bools,
    BoolSort,
    If,
    Implies,
    Int,
    Ints,
    IntSort,
    Not,
    Or,
    Reals,
    Solver,
    Store,
    is_implies,
    sat,
    unsat,
)

from reef.core.work.queue import MAX_LOG_LINES
from reef.execution.work_logs import MAX_FLUSH_RETRIES


pytestmark = pytest.mark.property


def prove(assumptions, *claims):
    """Avoid vacuous successes and treat a timeout or unknown as a failed check."""
    solver = Solver()
    solver.set(timeout=5000)
    solver.add(*assumptions)
    assert solver.check() == sat, "empty or undecidable input domain"
    # A satisfiable domain can still make an implication pass by ruling out its premise.
    # Exercise both sides of every conditional before checking the universal obligation.
    for claim in claims:
        if is_implies(claim):
            premise = claim.arg(0)
            assert solver.check(premise) == sat, f"unreachable case: {premise}"
            assert solver.check(Not(premise)) == sat, f"unconditional case: {premise}"
    solver.add(Not(And(*claims)))
    result = solver.check()
    assert result == unsat, solver.model() if result == sat else solver.reason_unknown()


def test_commit_transition_preserves_prefix_and_retry_identity():
    """CommitHistoryScenarioStore.append_checked_commit with no gaps after initial registration.

    Array entries are equivalence classes of payloads under same_commit, excluding recorded_at.
    The probe index is arbitrary. The base history is empty, and a replay or refusal is a no-op.
    """
    log = Array("log", IntSort(), IntSort())
    head, expected, number, value, probe = Ints("head expected number value probe")
    admissible = And(Bool("same_scenario"), number == expected + 1)
    append = And(admissible, expected == head)
    retry = And(admissible, number <= head, log[number] == value)
    after = If(append, Store(log, number, value), log)
    end = If(append, number, head)
    next_log = Store(after, end + 1, Int("later_value"))
    prove(
        [head >= 0, expected >= 0, number > 0],
        Or(end == head, end == head + 1),
        Implies(Or(append, retry), next_log[number] == value),
        Implies(And(probe >= 1, probe <= head), after[probe] == log[probe]),
        Implies(Or(append, retry), And(number <= end, after[number] == value)),
        Implies(Not(append), And(after == log, end == head)),
        Implies(Or(append, retry), And(expected < end, Not(And(admissible, expected == end)))),
    )


def test_admission_is_work_conserving_and_cannot_increase_existing_excess():
    """RolloutAdmission partitions a ready prefix even after an operator lowers the limit."""
    ready, blocked, active, limit, index = Ints("ready blocked active limit index")
    capped, stopped = Bools("capped stopped")
    free = If(stopped, 0, If(capped, If(limit < active, 0, limit - active), ready))
    admitted = If(ready < free, ready, free)
    waiting = blocked + ready - admitted
    prove(
        [ready >= 0, blocked >= 0, active >= 0, limit > 0],
        admitted >= 0,
        waiting >= blocked,
        waiting + admitted == ready + blocked,
        Implies(capped, active + admitted <= If(active > limit, active, limit)),
        Implies(stopped, admitted == 0),
        (waiting == blocked) == Or(ready == 0, And(Not(stopped), Or(Not(capped), limit >= active + ready))),
        Implies(And(Not(stopped), admitted < ready), And(capped, active + admitted >= limit)),
        Implies(And(index >= 0, index < ready), (index < free) == (index < admitted)),
    )


def test_attempt_budget_is_invariant_under_give_back():
    """SQL work queue after one take and its disposition. Counts start at zero."""
    taken, stopped, deferred = Ints("taken stopped deferred")
    returned, capacity = Bools("returned capacity")
    next_stopped = stopped + If(returned, 1, 0)
    next_deferred = deferred + If(capacity, 1, 0)
    prove(
        [deferred >= 0, deferred <= stopped, stopped <= taken, Implies(capacity, returned)],
        next_deferred >= 0,
        next_deferred <= next_stopped,
        next_stopped <= taken + 1,
        next_stopped - next_deferred == stopped - deferred + If(And(returned, Not(capacity)), 1, 0),
        taken + 1 - next_stopped == taken - stopped + If(returned, 0, 1),
    )


def test_rebased_log_preserves_the_prefix_and_reserves_one_marker_slot():
    """rebase_log_lines after stripping an old marker. A full log has next index MAX_LOG_LINES+1."""
    start, size, index = Ints("start size index")
    cap = MAX_LOG_LINES
    space = If(start <= cap, cap - start, 0)
    kept = If(size < space, size, space)
    marker = And(start <= cap, size > space)
    end = start + kept + If(marker, 1, 0)
    prove(
        [start >= 0, start <= cap + 1, size >= 0],
        end >= start,
        end <= cap + 1,
        end == If(start + size <= cap, start + size, cap + 1),
        Implies(marker, And(start + kept == cap, end == cap + 1)),
        Implies(And(index >= 0, index < size), (index < kept) == (start + index < cap)),
        Implies(size <= space, end == start + size),
    )


def test_transient_flush_retries_have_a_decreasing_budget():
    """AttemptLog.flush on repeated transient failures of one nonempty batch, counting forced attempts."""
    retries = Int("retries")
    drop = retries >= MAX_FLUSH_RETRIES
    remaining = MAX_FLUSH_RETRIES + 1 - retries
    next_remaining = If(drop, 0, MAX_FLUSH_RETRIES - retries)
    prove(
        [retries >= 0, retries <= MAX_FLUSH_RETRIES],
        remaining > 0,
        next_remaining >= 0,
        next_remaining < remaining,
        next_remaining == remaining - 1,
        (next_remaining == 0) == drop,
    )


def test_activation_with_known_commit_numbers_is_order_independent():
    """Two successful, known-commit auto-activations of one component, absent a manual restore."""
    current, first, second = Ints("current first second")

    def activate(head, candidate):
        return If(candidate < head, head, candidate)

    left = activate(activate(current, first), second)
    right = activate(activate(current, second), first)
    prove(
        [current >= 0, first > 0, second > 0],
        left == right,
        left >= current,
        left >= first,
        left >= second,
        Or(left == current, left == first, left == second),
        activate(left, first) == left,
        left == activate(current, activate(second, first)),
    )


def test_worker_exit_cannot_steal_a_successor_or_relaunch_after_unload():
    """A slot is empty or holds a positive generation. Only the exiting owner can empty it."""
    owner, exiting, fresh, pending = Ints("owner exiting fresh pending")
    running, loaded = Bools("running loaded")
    ours = owner == exiting
    eligible = And(running, loaded)

    def retire(slot, replacement):
        remaining = If(slot == exiting, 0, slot)
        return If(And(slot == exiting, pending > 0, eligible, remaining == 0), replacement, remaining)

    next_owner = retire(owner, fresh)
    prove(
        [owner >= 0, exiting > 0, fresh > owner, fresh > exiting, pending >= 0],
        Implies(Not(ours), next_owner == owner),
        Implies(And(ours, Not(eligible)), next_owner == 0),
        (next_owner == fresh) == And(ours, pending > 0, running, loaded),
        next_owner != exiting,
        retire(next_owner, fresh + 1) == next_owner,
    )


def test_minimum_scored_count_search_preserves_the_cut_and_terminates():
    """The share test on a positive total is monotone even with ties in rounded division.

    Model its first successful nonempty count as cut. All failures already ruled out the
    unreachable case. Initially the interval goes from zero (one if no scores) to remaining.
    """
    scored, remaining, cut = Ints("scored remaining cut")
    start = If(scored > 0, 0, 1)
    left, right = Ints("left right")
    middle = (left + right) / 2
    low = If(middle < cut, middle + 1, left)
    high = If(middle < cut, right, middle)
    prove(
        [scored >= 0, start <= left, left <= cut, cut <= right, right <= remaining],
        Implies(left == right, left == cut),
        Implies(left < right, And(left <= low, low <= cut, cut <= high, high <= right)),
        Implies(left < right, And(high - low >= 0, high - low < right - left)),
        scored + low > 0,
        high - low <= (right - left) / 2,
    )


def test_earliest_announcement_per_prefix_dominates_every_other_path():
    """One step of ChatStreamRelay.ordered_announcements, for any fixed final prefix length.

    Represent an index set by its selection bits in stream order. For equal numbers of selected
    calls the largest bit string has the earliest index tuple. The empty path starts at 0 and
    -1 denotes an unreachable length. By induction, best and shorter are the largest feasible
    bit strings at this length and one less. Compatibility depends on length, never on the path.
    """
    best, shorter, alternative = Ints("best shorter alternative")
    whole, matches, take = Bools("whole matches take")
    skip_possible = And(Not(whole), best >= 0)
    take_possible = And(matches, shorter >= 0)
    skipped = If(skip_possible, 2 * best, -1)
    taken = If(take_possible, 2 * shorter + 1, -1)
    chosen = If(taken > skipped, taken, skipped)
    # Any legal path must either skip a fragment, or consume a compatible announcement.
    legal = If(take, And(matches, alternative <= shorter), And(Not(whole), alternative <= best))
    extended = 2 * alternative + If(take, 1, 0)
    prove(
        [best >= -1, shorter >= -1, alternative >= 0],
        (chosen >= 0) == Or(skip_possible, take_possible),
        Implies(chosen >= 0, Or(And(skip_possible, chosen == skipped), And(take_possible, chosen == taken))),
        Implies(And(whole, chosen >= 0), chosen % 2 == 1),
        Implies(And(skip_possible, take_possible), (chosen == taken) == (shorter >= best)),
        Implies(legal, chosen >= extended),
        Implies(And(legal, alternative < If(take, shorter, best)), chosen > extended),
    )


def test_best_fit_consumes_capacity_and_oversized_rollouts_are_never_reused():
    """One insertion in pack_rollouts, assuming the sorted free list contains only positive residuals.

    For an existing pack, bisect_left gives a fitting entry. Otherwise a new empty pack is opened.
    A full or oversized pack has no entry, so a later insertion cannot change it.
    """
    limit, remaining, tokens = Ints("limit remaining tokens")
    existing = Bool("existing")
    before = If(existing, limit - remaining, 0)
    after = before + tokens
    residual = If(existing, remaining, limit) - tokens
    reusable = residual > 0
    prove(
        [limit > 0, tokens >= 0, Implies(existing, And(remaining > 0, remaining <= limit, tokens <= remaining))],
        after >= before,
        after + residual == limit,
        Not(reusable) == (after >= limit),
        (after > limit) == And(Not(existing), tokens > limit),
        Implies(reusable, And(residual <= limit, after < limit)),
        Implies(And(existing, tokens > 0), residual < remaining),
    )


def test_dropping_an_incomplete_step_removes_exactly_a_suffix_before_shuffle():
    """One epoch of plan_rollout_steps on packs or individual rollouts.

    complete is the size of the maximal whole-step prefix, described by Euclidean remainder bounds.
    The index refers to the unshuffled units. A later permutation operates only on the prefix.
    """
    total, size, complete, index = Ints("total size complete index")
    dropped = total - complete
    in_tail = index >= complete
    prove(
        [
            size > 0,
            total >= size,
            complete >= 0,
            complete % size == 0,
            complete <= total,
            total < complete + size,
            index >= 0,
            index < total,
        ],
        complete >= size,
        dropped >= 0,
        dropped < size,
        complete / size == total / size,
        (index < total - dropped) == Not(in_tail),
        Implies(in_tail, And(dropped > 0, index - complete < dropped)),
        Implies(Not(in_tail), index + dropped < total),
    )


def test_retirement_preserves_due_stops_and_caps_retries_across_clock_changes():
    """ServingWorker.serve_item and defer. Route reads are stable. Queue times are independent reals."""
    created, checked, now, deadline, backoff = Reals("created checked now deadline backoff")
    listed, refreshed, in_use, policy, tracked, busy = Bools("listed refreshed in_use policy tracked busy")
    eligible = And(listed, Not(refreshed), Not(in_use))
    effective = If(created > checked, created, checked)
    drained = And(policy, tracked, Not(busy))
    wait = And(eligible, effective < deadline, Not(drained))
    stop = And(eligible, Not(wait))
    # Time can change between the stop decision and the give-back, even beyond the deadline.
    latest = If(now > deadline, now, deadline)
    retry = If(now + backoff < latest, now + backoff, latest)
    prove(
        [backoff >= 0],
        Implies(Or(Not(listed), refreshed, in_use), Not(Or(stop, wait))),
        And(Or(stop, wait) == eligible, Not(And(stop, wait))),
        Implies(And(eligible, Or(created >= deadline, checked >= deadline, drained)), stop),
        Implies(And(stop, created < deadline, checked < deadline), And(policy, tracked, Not(busy))),
        Implies(wait, And(now <= retry, retry <= now + backoff)),
        Implies(And(wait, now >= deadline), retry == now),
        Implies(And(wait, now < deadline), retry <= deadline),
        Implies(And(wait, now + backoff >= deadline, now < deadline), retry == deadline),
        Implies(And(wait, now + backoff < deadline), retry == now + backoff),
    )


def test_eviction_preserves_replacements_and_charges_each_generation_at_most_once():
    """One candidate per owner and ID. Sequence 0 denotes absence. A lock holds through removal.

    Positive sequences are unique and immutable. Replaying a stale snapshot must be harmless
    even if another writer has inserted a fresh item since the first eviction.
    """
    scanned, current, fresh, size, count, total = Ints("scanned current fresh size count total")
    replaced = Bool("replaced")

    def evict(sequence, records, charged):
        matched = sequence == scanned
        return If(matched, 0, sequence), records + If(matched, 1, 0), charged + If(matched, size, 0)

    after, records, charged = evict(current, count, total)
    before_replay = If(replaced, fresh, after)
    remaining, replay_count, replay_total = evict(before_replay, records, charged)
    prove(
        [scanned > 0, current >= 0, fresh > scanned, size > 0, count >= 0, total >= 0],
        Implies(current != scanned, And(after == current, records == count, charged == total)),
        Implies(current == scanned, And(after == 0, records == count + 1, charged == total + size)),
        records + If(after > 0, 1, 0) == count + If(current > 0, 1, 0),
        And(remaining == before_replay, replay_count == records, replay_total == charged),
        (replay_total > total) == (current == scanned),
    )


def test_shared_node_is_charged_once_independent_of_eviction_order_or_paging():
    """EvictionSizes.count for one node. A reference is either a record or a child node.

    Disjoint batches of references are released with no intervening writes. A final release also
    passes one release to the parent, so the same transition applies up the ancestor chain.
    """
    refs, first, second, size = Ints("refs first second size")

    def release(remaining, batch):
        return If(And(remaining > 0, remaining == batch), size, 0)

    forward = release(refs, first) + release(refs - first, second)
    reverse = release(refs, second) + release(refs - second, first)
    prove(
        [refs > 0, first >= 0, second >= 0, first + second <= refs, size > 0],
        forward == reverse,
        forward == release(refs, first + second),
        Implies(And(first > 0, second > 0), And(release(refs, first) == 0, release(refs, second) == 0)),
        Implies(first + second < refs, forward == 0),
        Implies(first + second == refs, forward == size),
    )


def test_a_stale_append_conflicts_and_a_marked_outage_requires_recovery():
    """One writer, at most one lost reply, and a distinct next operation.

    Without a marker an activation can leave memory one behind the store. The checked append rejects
    a different operation at that number. With #3583, CommitSequence.append marks a durable
    nontraining operation before calling the store. A failed serialized reload leaves the marker set.
    """
    memory, durable = Ints("memory durable")
    tracked, pending, available, persisted, reply = Bools("tracked pending available persisted reply")
    ready = Or(Not(pending), available)
    current = If(And(ready, pending), durable, memory)
    target = current + 1
    conflict = And(ready, target <= durable)
    accepted = And(ready, Not(conflict), persisted)
    end = If(accepted, target, durable)
    visible = If(And(accepted, reply), target, current)
    uncertain = And(tracked, Not(And(accepted, reply)))

    def valid(local, stored, marked):
        return And(
            local >= 0,
            local <= stored,
            stored <= local + 1,
            Implies(marked, tracked),
            Implies(And(tracked, local < stored), marked),
        )

    domain = valid(memory, durable, pending)
    prove(
        [domain],
        valid(visible, end, uncertain),
        Implies(And(accepted, Not(reply)), And(visible + 1 == end, uncertain == tracked)),
        Implies(accepted, target == durable + 1),
        Implies(conflict, And(visible == memory, end == durable)),
        Implies(And(tracked, ready), target == durable + 1),
        Implies(Not(ready), And(visible == memory, end == durable, uncertain)),
    )
    # A committed activation with a lost reply and no marker leaves the next writer targeting that same slot.
    witness = Solver()
    witness.add(domain, Not(tracked), durable > memory)
    assert witness.check(persisted, target == durable, conflict) == sat


def test_upload_without_a_head_change_requires_only_the_final_publication_fence():
    """Publication fence in #3583. The reader owns a continuous interval. The upload modifies no visible state.

    A writer holds the publication lock from record append through sequence advance.
    A reader may inspect the three fields in any order inside its interval.
    """
    upload, append, move, advance = Reals("upload append move advance")
    start, end, log_read, head_read, number_read = Reals("start end log_read head_read number_read")
    times = [upload < append, append <= move, move <= advance]
    reads = [And(start <= read, read <= end) for read in (log_read, head_read, number_read)]
    exclusion = Or(end < append, start > advance)
    prove(
        [*times, *reads, exclusion],
        (log_read >= append) == (head_read >= move),
        (head_read >= move) == (number_read >= advance),
        (start > advance) == (log_read >= append),
    )
    # A read can finish during staging. Without the fence a mixed read exists.
    witness = Solver()
    witness.add(*times, *reads)
    assert witness.check(start > upload, end < append, exclusion) == sat
    assert witness.check(log_read >= append, number_read < advance) == sat


def test_process_log_drain_partitions_the_selected_prefix_and_decreases_the_snapshot_backlog():
    """Absolute offsets at 6b3e27707. In #3557 ProcessWorker records the launch size before spawning.

    Under the drain lock in #3557, the file may grow between reads but the initial backlog stays fixed.
    Both protocols begin at offset zero. Only a launch-relative seek skips an existing prefix.
    """
    launch, offset, end, size, count, byte = Ints("launch offset end size count byte")
    relative = Bool("relative")
    start = If(relative, launch, 0)
    position = start + offset
    available = size - position
    request = If(available > 65536, 65536, available)
    after = offset + count
    prior = And(start <= byte, byte < position)
    copied = And(position <= byte, byte < position + count)
    prefix = And(start <= byte, byte < start + after)
    remaining = If(after < end, end - after, 0)
    domain = [launch >= 0, launch <= size, offset >= 0, offset < end, start + end <= size, count > 0, count <= request]
    prove(
        domain,
        If(prior, 1, 0) + If(copied, 1, 0) == If(prefix, 1, 0),
        Implies(And(relative, byte < launch), Not(copied)),
        start + after <= size,
        Implies(after > end, And(size > start + end, remaining == 0)),
        And(remaining >= 0, remaining < end - offset),
        Implies(And(size == start + end, remaining == 0), start + after == size),
    )
    witness = Solver()
    witness.add(*domain, Not(relative), offset == 0, launch == 4, size == 8)
    assert witness.check(byte < launch, copied) == sat


def test_trial_sweep_never_overlaps_a_serving_peer_in_the_same_work_directory():
    """The service_trial_sandboxes design in #3566. Model successful flock operations on one lease file.

    Release of an exclusive lock and acquisition of a shared lock are separate actions so another process
    can intervene. A replica enters service only after acquiring its own shared lock and stops before
    releasing it. A startup sweep runs entirely inside an exclusive interval.
    """
    shared, serving = Ints("shared serving")
    exclusive = Bool("exclusive")
    begin, finish, acquire, enter, leave, release = Bools("begin finish acquire enter leave release")
    next_exclusive = Or(begin, And(exclusive, Not(finish)))
    next_shared = shared + If(acquire, 1, 0) - If(release, 1, 0)
    next_serving = serving + If(enter, 1, 0) - If(leave, 1, 0)

    def valid(readers, workers, sweeping):
        return And(workers >= 0, workers <= readers, Implies(sweeping, readers == 0))

    prove([], valid(0, 0, False))
    prove(
        [
            valid(shared, serving, exclusive),
            sum(If(op, 1, 0) for op in (begin, finish, acquire, enter, leave, release)) == 1,
            Implies(begin, And(Not(exclusive), shared == 0)),
            Implies(finish, exclusive),
            Implies(acquire, Not(exclusive)),
            Implies(Or(enter, release), shared > serving),
            Implies(leave, serving > 0),
        ],
        valid(next_shared, next_serving, next_exclusive),
        Implies(Or(acquire, leave), next_shared - next_serving == shared - serving + 1),
        Implies(Or(exclusive, next_exclusive), And(serving == 0, next_serving == 0)),
        Implies(serving > 0, Not(begin)),
    )


def test_retry_of_a_stopped_prefix_does_not_admit_its_missing_suffix():
    """Under #3581 a retained cancelled item or the retry marker suffices until explicit resume."""
    total, queued, cancelled, limit = Ints("total queued cancelled limit")
    resume = Bool("resume")
    missing = total - queued
    remaining_cancelled = If(resume, 0, cancelled)
    mark = If(And(Not(resume), cancelled == 0), missing, 0)
    held = Or(remaining_cancelled > 0, mark > 0)
    offered = If(held, 0, If(missing < limit, missing, limit))
    domain = [queued > 0, total > queued, cancelled >= 0, cancelled <= queued, limit > 0]
    prove(
        domain,
        Implies(Not(resume), offered == 0),
        (offered == missing) == And(resume, limit >= missing),
        Implies(resume, And(offered > 0, offered <= limit, queued + offered <= total)),
    )
    # Previously a cancel between rollouts left no item to hold the suffix.
    witness = Solver()
    witness.add(*domain, Not(resume), cancelled == 0)
    assert witness.check(remaining_cancelled == 0, missing > 0) == sat


def test_a_completed_submission_cannot_execute_twice_under_the_run_lock():
    """One directory and identity, serial claims, durable result before releasing the lock.

    A crash between execution and durable result publication is outside this claim.
    """
    count, original, mtime, stamp, rewritten = Ints("count original mtime stamp rewritten")
    published, adopted, claimed, eligible, dated = Bools("published adopted claimed eligible dated")
    execute = And(claimed, eligible, Not(published))
    runs = count + If(execute, 1, 0)
    result = Or(published, execute)
    prior = If(dated, stamp, mtime)
    after_stamp = If(adopted, prior, stamp)
    after_mtime = If(adopted, rewritten, mtime)
    after_time = If(Or(adopted, dated), after_stamp, after_mtime)
    prove(
        [count >= 0, count <= 1, published == (count == 1), original == prior],
        And(runs >= 0, runs <= 1, result == (runs == 1)),
        Implies(published, runs == count),
        runs + If(And(Bool("later_claim"), Not(result)), 1, 0) <= 1,
        after_time == original,
    )


def test_a_stop_crossing_the_decode_boundary_cannot_retract_visible_text():
    """StopBuffer.feed in #3563 before the first eligible match. Count decoded characters, end exclusive."""
    prior, delta, longest, size, end = Ints("prior delta longest size end")
    decoded = prior + delta
    before = [prior >= 0, delta >= 0, longest >= size, size >= 1, end > decoded, end >= size]
    hold = longest - 1
    published = If(prior < hold, 0, prior - hold)
    buffered = prior - published + delta
    visible = published + If(buffered < hold, 0, buffered - hold)
    prove(
        before,
        visible == If(decoded < hold, 0, decoded - hold),
        And(visible >= 0, visible <= decoded),
        decoded - visible <= longest - 1,
        visible <= end - size,
        And(visible >= published, visible - published <= delta),
        Implies(And(decoded >= longest, size == longest, end == decoded + 1), visible == end - size),
    )
    # Withholding even one fewer character can reveal a future stop.
    witness = Solver()
    witness.add(*before)
    assert witness.check(visible < decoded, visible + 1 > end - size) == sat


def test_responses_frame_numbers_follow_emission_order_independent_of_output_indices():
    """ResponsesCall.event_frames at 6b3e27707 emits one frame immediately and increments event_count.

    In #3338 numbered_frame does the same per emitted frame. A number describes emission order only.
    """
    count, probe, index = Ints("count probe index")
    indices = Array("indices", IntSort(), IntSort())
    numbered = Store(indices, count, index)
    after = count + 1
    prove(
        [count >= 0, probe >= 0, index >= 0],
        Implies(probe < count, numbered[probe] == indices[probe]),
        Implies(probe < after, Store(numbered, after, Int("later_index"))[probe] == numbered[probe]),
        Implies(And(probe >= count, probe < after), And(probe == count, numbered[probe] == index)),
    )
    # Immediate emission can number the second output before the first.
    witness = Solver()
    assert witness.check(count == 1, indices[0] == 1, index == 0, numbered[0] > numbered[1]) == sat


def test_buffering_finished_responses_items_preserves_exactly_the_unpublished_indices():
    """The response.output_item.done branch of ResponsesCall.event_frames in #3338.

    pending represents finished and frontier represents next_output. Received is the history of
    accepted indices. Start empty at zero. After insertion each loop iteration drains one index.
    """
    frontier, incoming, probe = Ints("frontier incoming probe")
    adding = Bool("adding")
    received = Array("received", IntSort(), BoolSort())
    pending = Array("pending", IntSort(), BoolSort())
    seen = If(adding, Store(received, incoming, True), received)
    queued = If(adding, Store(pending, incoming, True), pending)
    release = queued[frontier]
    after = frontier + If(release, 1, 0)
    waiting = If(release, Store(queued, frontier, False), queued)

    def accounted(index):
        return And(
            Implies(index < frontier, received[index]),
            pending[index] == And(received[index], index >= frontier),
        )

    prove(
        [
            frontier >= 0,
            probe >= 0,
            accounted(probe),
            accounted(frontier),
            Implies(adding, And(incoming >= frontier, Not(pending[incoming]))),
        ],
        Implies(probe < after, seen[probe]),
        waiting[probe] == And(seen[probe], probe >= after),
        Implies(And(probe >= frontier, probe < after), And(probe == frontier, queued[probe])),
        Implies(Not(release), Not(seen[frontier])),
        Implies(And(adding, incoming == frontier), And(after == frontier + 1, Not(waiting[incoming]))),
    )


def test_reusing_the_first_copy_bounds_automatic_paths_by_twice_the_number_of_lengths():
    """Oldest-copy selection proposed in #3567. The root has depth one and one distinct request length.

    Equal-length edges retry exactly the same request. The first copy cannot itself be a retry.
    The bound excludes explicit parent declarations and pre-existing chains.
    """
    levels, depth = Ints("levels depth")
    copied, retry = Bools("copied retry")
    # Reserve one slot for a retry after every first copy.
    valid = [levels >= 1, depth >= 1, depth <= 2 * levels - If(copied, 0, 1)]
    next_levels = levels + If(retry, 0, 1)
    prove(
        [*valid, Implies(retry, Not(copied))],
        depth + 1 <= 2 * next_levels - If(retry, 0, 1),
        Implies(retry, depth + 1 <= 2 * levels),
        Implies(depth == 2 * levels, And(Not(retry), next_levels == levels + 1)),
    )
    # Newest-copy selection at 6b3e27707 allows a third node with only one request length.
    witness = Solver()
    witness.add(*valid)
    assert witness.check(copied, retry, levels == 1, depth + 1 > 2 * next_levels) == sat


def test_keyed_evaluation_admission_survives_every_interruption_before_acknowledgement():
    """SQL journal and AutomaticEvaluations.deliver in #3584. Exclude in-memory notifications.

    One eligible publication, a retained key, stable settings and revision, and no deletion.
    Commit atomically creates the pending document. Admission can precede acknowledgement.
    A crash preserves only committed writes. The invariant allows a pending, already admitted start.
    """
    starts = Int("starts")
    published, pending, commit, available, accepted, reply, ack = Bools(
        "published pending commit available accepted reply ack"
    )

    def valid(recorded, waiting, count):
        return And(count >= 0, count <= 1, recorded == Or(waiting, count == 1))

    recorded = Or(published, commit)
    waiting = Or(pending, And(commit, Not(published)))
    admitted = And(waiting, available, accepted)
    count = If(And(admitted, starts == 0), starts + 1, starts)
    remaining = And(waiting, Not(And(admitted, reply, ack)))
    prove([], valid(False, False, 0))
    prove(
        [valid(published, pending, starts)],
        valid(recorded, remaining, count),
        Implies(And(admitted, Not(And(reply, ack))), And(remaining, count == 1)),
        Implies(And(recorded, Not(remaining)), count == 1),
        Implies(And(recorded, available, accepted, reply, ack), And(count == 1, Not(remaining))),
    )
    # Volatile notification loses a start. Unkeyed replay duplicates an accepted start.
    witness = Solver()
    assert witness.check(commit, Not(published), Not(valid(recorded, False, 0))) == sat
    assert witness.check(valid(published, pending, starts), admitted, starts + 1 > 1) == sat


def test_checkout_retirement_cannot_remove_the_tree_under_a_reader():
    """POSIX pin_checkout and retire_checkout in #3585. Successful locks share a marker until unlink.

    A waiter can have opened the old inode before it was unlinked. A subsequent
    checkout can be pinned on a new inode while that waiter owns the old lock.
    Both paths validate their locked inode against the current marker.
    """
    opened, linked = Ints("opened linked")
    lock, check, rename, unlock = Reals("lock check rename unlock")
    acquired, verified, read, release = Reals("acquired verified read release")
    intervals = [
        lock <= check,
        check <= rename,
        rename <= unlock,
        acquired <= verified,
        verified <= read,
        read <= release,
        Implies(opened == linked, Or(unlock < acquired, release < lock)),
    ]
    # The reader checked the tree before retirement and relies on the name through read.
    prove(
        [*intervals, opened == linked, verified < rename],
        read < rename,
        release < lock,
    )
    # Without the recheck a stale exclusive lock can rename a newly pinned checkout.
    witness = Solver()
    witness.add(*intervals, opened != linked)
    assert witness.check(verified < rename, rename < read) == sat
