"""SMT obligations for abstract transitions, paired with concrete tests in control, execution and storage.

Integer counts have no upper bound in these models. A transition is atomic. These are proofs of the
models, not of the Python interpreter, thread interleavings, a database implementation or real time.
"""

import pytest
from z3 import And, Array, Bool, Bools, If, Implies, Int, Ints, IntSort, Not, Or, Solver, Store, sat, unsat

from reef.core.work.queue import MAX_LOG_LINES
from reef.execution.work_logs import MAX_FLUSH_RETRIES


def prove(assumptions, *claims):
    """Avoid vacuous successes and treat a timeout or unknown as a failed check."""
    solver = Solver()
    solver.set(timeout=5000)
    solver.add(*assumptions)
    assert solver.check() == sat, "empty or undecidable input domain"
    solver.add(Not(And(*claims)))
    result = solver.check()
    assert result == unsat, solver.model() if result == sat else solver.reason_unknown()


@pytest.mark.unit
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
    prove(
        [head >= 0, expected >= 0, number > 0],
        Or(end == head, end == head + 1),
        Implies(And(probe >= 1, probe <= head), after[probe] == log[probe]),
        Implies(Or(append, retry), And(number <= end, after[number] == value)),
        Implies(Not(append), And(after == log, end == head)),
        Implies(Or(append, retry), And(expected < end, Not(And(admissible, expected == end)))),
    )


@pytest.mark.unit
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
        Implies(And(Not(stopped), admitted < ready), And(capped, active + admitted >= limit)),
        Implies(And(index >= 0, index < ready), (index < free) == (index < admitted)),
    )


@pytest.mark.unit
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
        taken + 1 - next_stopped == taken - stopped + If(returned, 0, 1),
    )


@pytest.mark.unit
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
        Implies(marker, And(start + kept == cap, end == cap + 1)),
        Implies(And(index >= 0, index < size), (index < kept) == (start + index < cap)),
        Implies(size <= space, end == start + size),
    )


@pytest.mark.unit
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
        (next_remaining == 0) == drop,
    )


@pytest.mark.unit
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
    )


@pytest.mark.unit
def test_worker_exit_cannot_steal_a_successor_or_relaunch_after_unload():
    """A slot is empty or holds a positive generation. Only the exiting owner can empty it."""
    owner, exiting, fresh, pending = Ints("owner exiting fresh pending")
    running, loaded = Bools("running loaded")
    ours = owner == exiting
    eligible = And(running, loaded)
    transfer = And(ours, pending > 0, running)
    remaining = If(ours, 0, owner)
    next_owner = If(And(transfer, eligible, remaining == 0), fresh, remaining)
    prove(
        [owner >= 0, exiting > 0, fresh > owner, fresh > exiting, pending >= 0],
        Implies(Not(ours), next_owner == owner),
        Implies(And(ours, Not(eligible)), next_owner == 0),
        (next_owner == fresh) == And(ours, pending > 0, running, loaded),
        next_owner != exiting,
    )


@pytest.mark.unit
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
    )


@pytest.mark.unit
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
        Implies(legal, chosen >= extended),
        Implies(And(legal, alternative < If(take, shorter, best)), chosen > extended),
    )


@pytest.mark.unit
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
        (after > limit) == And(Not(existing), tokens > limit),
        Implies(reusable, And(residual <= limit, after < limit)),
        Implies(And(existing, tokens > 0), residual < remaining),
    )


@pytest.mark.unit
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
        (index < total - dropped) == Not(in_tail),
        Implies(in_tail, And(dropped > 0, index - complete < dropped)),
        Implies(Not(in_tail), index + dropped < total),
    )
