"""Selections, retries and activation order under varying task and completion order."""

from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.collection_reads import collection_revision
from reef.control.evaluations.activation.activations import EvaluationActivations
from reef.control.evaluations.admission.admission import EvaluationAdmission, ModelNotReadyError
from reef.control.evaluations.admission.tasks import EvaluationTasks, inputs_digest
from reef.control.evaluations.reads.trajectories import iter_attempt_trajectories
from reef.control.evaluations.reruns.retries import (
    RerunSelection,
    RetrySelectionConflictError,
    RolloutAdmission,
    queue_keeps_rollouts,
    selected_retry_rollouts,
)
from reef.core.errors import RequestStatusError
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout, rollout_item_id
from reef.core.work.queue import WorkItem
from reef.storage.data.task_collections import TaskCollection

EVALUATION = "scenario:evaluation"


# Fixes: 1cbb473b2
@pytest.mark.property
@given(st.booleans(), st.booleans(), st.booleans(), st.integers(0, 100))
@example(True, True, False, 1)
@example(False, True, False, 0)
def test_an_active_route_must_keep_its_weight_version_and_its_serving_settings(weighted, stale, changed, top_k):
    """A harness-only activation keeps its route. A new configuration always needs to reach inference first."""
    current = SimpleNamespace(
        name="s",
        components=SimpleNamespace(loaded_component="weights" if weighted else None),
        serving_artifact_id=lambda: "current",
        served_serving_config=lambda: {"top_k": top_k},
        serving_config_refusal=None,
    )
    admission = EvaluationAdmission(
        None,
        SimpleNamespace(access=None),
        None,
        task_sandbox_provider="docker",
        sources=None,
        served_models=None,
        serving_status=SimpleNamespace(current_request=lambda scenario: None),
        requires_prepared_templates=False,
        pin_task_files=False,
    )
    route = ServedArtifact("old" if stale else "current", "http://engine.invalid", "m")
    if changed or (weighted and stale):
        with pytest.raises(ModelNotReadyError) as raised:
            admission.check_model_stays(current, route, {"top_k": top_k + int(changed)})
        assert (raised.value.status, raised.value.code, raised.value.retryable) == (409, "model_not_ready", True)
    else:
        admission.check_model_stays(current, route, {"top_k": top_k})
    admission.check_model_stays(current, ServedArtifact("current", route.url, "m"), {"top_k": top_k})
    # A rejected replacement no longer threatens the already served route.
    current.serving_config_refusal = "unsupported setting"
    admission.check_model_stays(current, route, {"top_k": top_k + 1})


def request(size, width, sandbox):
    return ArtifactEvaluationRequest(
        "a",
        "weights",
        harness={"name": "terminus-2"},
        task_names=tuple(map(str, range(size))),
        rollouts_per_task=width,
        sandbox=sandbox,
    )


def failed(task, repeat, attempts=1):
    return WorkItem(
        EVALUATIONS_QUEUE,
        rollout_item_id(EVALUATION, task, repeat),
        "s",
        EVALUATION_ROLLOUT_KIND,
        {},
        state="failed",
        ended_at=1.0,
        attempt_count=attempts,
        error="failed",
    )


# Fixes: e1e648993, f4b29bb05, d796f5b55
@pytest.mark.property
@settings(deadline=None)
@given(st.integers(1, 6), st.integers(1, 6), st.sampled_from(["docker", "e2b"]), st.data())
def test_missing_retry_is_a_conflict_only_when_a_later_rollout_proves_it_existed(size, width, sandbox, data):
    """One run spans all tasks locally, while E2B can advance independently per task."""
    target = data.draw(st.integers(0, size * width - 1))
    held = data.draw(st.sets(st.integers(0, size * width - 1))) - {target}
    items = [failed(*divmod(i, width)) for i in sorted(held)]
    selected = failed(*divmod(target, width)).id
    was_added = any(i > target and (sandbox == "docker" or i // width == target // width) for i in held)
    req = request(size, width, sandbox)
    for count in (0, data.draw(st.integers(1, 100))):
        with pytest.raises(ValueError) as error:
            selected_retry_rollouts(EVALUATION, req, items, items, {selected: count})
        assert isinstance(error.value, RetrySelectionConflictError) == (was_added and count > 0)
    restored = failed(*divmod(target, width))
    complete = [failed(*divmod(i, width)) for i in sorted(held | {target})]
    assert selected_retry_rollouts(EVALUATION, req, complete, complete, {selected: 1}) == [restored]


# Fixes: e1e648993, f4b29bb05
@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.tuples(st.integers(1, 10), st.integers(-1, 1)), min_size=1, max_size=20))
def test_selected_attempts_replay_once_in_queue_order(attempts):
    req = request(1, len(attempts), "docker")
    items = [failed(0, i, count) for i, (count, _) in enumerate(attempts)]
    chosen = {items[i].id: count + difference for i, (count, difference) in reversed(list(enumerate(attempts)))}
    exact = {item.id: item.attempt_count for item in reversed(items)}
    assert selected_retry_rollouts(EVALUATION, req, items, items, exact) == items
    with pytest.raises(ValueError):
        selected_retry_rollouts(EVALUATION, req, items, items[1:], exact)
    if any(delta > 0 for _, delta in attempts):
        with pytest.raises(ValueError):
            selected_retry_rollouts(EVALUATION, req, items, items, chosen)
    else:
        result = selected_retry_rollouts(EVALUATION, req, items, items, chosen)
        assert result == [items[i] for i, (_, delta) in enumerate(attempts) if delta == 0]
        later = [failed(0, i, count + 1) for i, (count, _) in enumerate(attempts)]
        assert selected_retry_rollouts(EVALUATION, req, later, later, chosen) == []


# Fixes: 99252252f
@pytest.mark.property
@given(st.integers(1, 8), st.integers(1, 6), st.data())
def test_template_free_prefix_can_precede_template_tasks(size, width, data):
    first = data.draw(st.integers(0, size))
    prefix = [failed(*divmod(i, width)) for i in range(first * width)]
    req = request(size, width, "e2b")
    templates = {i: failed(i, 0) for i in range(first, size)}
    assert queue_keeps_rollouts(EVALUATION, req, prefix, templates)
    if len(prefix) > 1:
        hole = data.draw(st.integers(0, len(prefix) - 2))
        assert not queue_keeps_rollouts(EVALUATION, req, prefix[:hole] + prefix[hole + 1 :], templates)
    if prefix and templates:
        assert not queue_keeps_rollouts(EVALUATION, req, prefix[:-1], templates)
    if len(templates) > 2:
        del templates[first + 1]
        assert not queue_keeps_rollouts(EVALUATION, req, prefix, templates)


@pytest.mark.property
@given(
    st.lists(st.booleans(), min_size=1, max_size=8),
    st.integers(1, 5),
    st.integers(0, 10),
    st.one_of(st.none(), st.integers(1, 12)),
    st.booleans(),
    st.booleans(),
)
def test_retry_admission_partitions_every_item_once(ready, repeats, busy, limit, waiting, required):
    rows = tuple(failed(i, j) for i in range(len(ready)) for j in range(repeats))
    templates = {
        i: WorkItem("templates", str(i), "s", "template", {}, state="finished", ended_at=1.0, result={})
        for i, built in enumerate(ready)
        if built
    }
    active = [WorkItem("jobs", str(i), "s", "job", {}) for i in range(busy)]
    admission = RolloutAdmission(
        RerunSelection(rows, (), False),
        [*rows, *active],
        templates,
        requires_templates=required,
        limit=limit,
        waits_for_server=waiting,
    )
    available = [row for i, row in enumerate(rows) if not required or ready[i // repeats]]
    blocked = [row for i, row in enumerate(rows) if required and not ready[i // repeats]]
    slots = 0 if waiting else len(available) if limit is None else max(0, limit - busy)
    assert admission.runnable == tuple(available[:slots])
    assert admission.waiting == (*blocked, *available[slots:])
    assert admission.template_sources == tuple(blocked[::repeats])


# Fixes: a648fe809
@pytest.mark.property
@example([("weights", 2), ("harness", 1), ("weights", 1)])
@given(
    st.lists(
        st.tuples(st.sampled_from(["weights", "harness"]), st.integers(1, 100)), min_size=1, max_size=18, unique=True
    )
)
def test_out_of_order_completions_preserve_the_newest_artifact_per_component(order):
    active, promoted = {}, []
    registry = object()
    catalog = SimpleNamespace(active_commit_number=active.get)
    access = SimpleNamespace(
        registry=registry, locked=lambda _: nullcontext(SimpleNamespace(artifact_catalog=catalog))
    )

    def select(scenario, artifact, component):
        assert scenario == "s"
        number = int(artifact.removeprefix("a"))
        promoted.append((component, number))
        active[component] = number

    serving = SimpleNamespace(registry=registry, activate=select)
    activations = EvaluationActivations(access, serving, Lock())
    expected, transitions = {}, []
    for component, number in order:
        req = ArtifactEvaluationRequest(
            f"a{number}",
            component,
            model="served" if component == "harness" else None,
            harness={"name": "terminus-2"} if component == "weights" else None,
        )
        activations.remember_activation_commit("s", req, number)
        activations.activate("s", req)
        if number > expected.get(component, 0):
            expected[component] = number
            transitions.append((component, number))
        assert promoted == transitions
        assert active == expected


# Fixes: 73321efe8
@pytest.mark.property
@example(1, 1.0, "agent", True)
@example(2, "failed", "agent", True)
@example(3, 0.0, "agent", False)
@given(
    st.integers(1, 7),
    st.one_of(st.just("failed"), st.floats(0, 1)),
    st.sampled_from(["agent", "verifier"]),
    st.booleans(),
)
def test_the_exported_score_belongs_only_to_the_final_agent_attempt(attempts, score, caller, bodies):
    rollout = EvaluationRollout(
        "s", "e1", "a", "weights", 0, "t", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=attempts,
        result={"score": score},
    )
    calls = []
    for i in range(1, attempts + 1):
        # A second independent conversation shares the same rollout result.
        for index, text in enumerate(("go", "summarize")):
            calls.append(
                EvaluationCall(
                    EvaluationCallSummary(
                        0, 0, i, index, "/v1/chat/completions", 200, float(i), 0.5, None, None, "stop", 0
                    ),
                    {"model": "m", "messages": [{"role": "user", "content": text}]},
                    {"choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]},
                )
            )
    documents = list(iter_attempt_trajectories("s", "e1", item, calls, caller, include_records=bodies))
    assert len(documents) == 2 * attempts
    for position, document in enumerate(documents):
        i = position // 2 + 1
        extra = document["extra"]["reef"]
        assert ("records" in extra) is bodies
        assert extra["evaluation"]["conversation"] == position % 2
        assert extra["evaluation"]["attempt"] == i
        eligible = i == attempts and caller == "agent" and score != "failed"
        assert extra["evaluation"]["scored"] is eligible
        assert extra["reward"] == (score if eligible else None)


@pytest.mark.property
@given(st.lists(st.text(min_size=1, max_size=8), min_size=2, max_size=6, unique=True))
def test_collection_revision_scopes_ordered_membership_to_one_owner_and_collection(names):
    group = TaskCollection("suite", ("benchmark",))
    tasks = {"benchmark": tuple(names)}
    expected = collection_revision("team", group, tasks)
    assert collection_revision("other", group, tasks) != expected
    assert collection_revision("team", TaskCollection("other", ("benchmark",)), tasks) != expected
    assert collection_revision("team", group, {"benchmark": tuple(reversed(names))}) != expected
    assert collection_revision("team", group, {**tasks, "empty": ()}) != expected
    assert collection_revision("team", group, dict(tasks)) == expected
    overlapping = TaskCollection("suite", ("benchmark", "overlap"))
    members = {**tasks, "overlap": tuple(names[1:])}
    revision = collection_revision("team", overlapping, members)
    assert revision != collection_revision("team", overlapping, dict(reversed(tuple(members.items()))))
    assert revision != collection_revision("team", overlapping, {**members, "overlap": tuple(names)})


@pytest.mark.property
@given(
    st.dictionaries(
        st.text(min_size=1, max_size=12), st.binary(min_size=1, max_size=16).map(bytes.hex), min_size=2, max_size=8
    ),
    st.booleans(),
    st.integers(1, 8),
)
@example({"abc": "ab", "a": "cd"}, True, 1)
def test_digest_checks_precede_sampling_and_distinguish_unpinned_task_loss(tasks, explicit, limit):
    names = tuple(tasks)
    left, right = ("a", names), ("b", names[1:])
    group = EvaluationCollection("c", "benchmark", (left, right))
    expected = inputs_digest(tasks, group)
    assert inputs_digest(dict(reversed(tuple(tasks.items()))), group) == expected
    assert inputs_digest(tasks, EvaluationCollection("c", "task", (left, right))) != expected
    assert inputs_digest(tasks, EvaluationCollection("c", "benchmark", (left,))) != expected
    assert inputs_digest(tasks, EvaluationCollection("c", "benchmark", (right, left))) != expected
    assert inputs_digest(tasks, EvaluationCollection("c", "benchmark", (left, ("b", names)))) != expected
    admission = SimpleNamespace(held_collection=lambda *args: group)
    settings = SimpleNamespace(
        benchmark=None,
        collection="c",
        expected_inputs_digest=expected,
        expected_collection_revision=None,
        sampled_task_names=lambda eligible, _: eligible[:limit],
    )
    selected, sampled = EvaluationTasks.evaluated_tasks(admission, "s", (), settings, tasks)
    assert selected == names[:limit]
    assert sampled.task_names() == frozenset(selected)
    assert sampled.benchmarks == ((left[0], selected),) + ((("b", selected[1:]),) if len(selected) > 1 else ())

    def conflict(requested, held):
        with pytest.raises(RequestStatusError) as raised:
            EvaluationTasks.evaluated_tasks(admission, "s", requested, settings, held)
        assert (raised.value.status, raised.value.code, raised.value.retryable) == (
            409,
            "evaluation_inputs_changed",
            False,
        )

    for name in tasks:
        conflict((), {**tasks, name: tasks[name] + "00"})
        conflict((), {key: value for key, value in tasks.items() if key != name})
    settings.collection = None
    settings.expected_inputs_digest = inputs_digest(tasks, None)
    requested = names if explicit else ()
    conflict(requested, {})
    settings.expected_inputs_digest = None
    with pytest.raises(ValueError, match="holds no task"):
        EvaluationTasks.evaluated_tasks(admission, "s", requested, settings, {})
    assert EvaluationTasks.evaluated_tasks(admission, "s", requested, settings, tasks) == (selected, None)


@pytest.mark.property
@given(st.integers(2, 9), st.integers(1, 5), st.integers(1, 8))
@example(2, 1, 1)
@example(6, 3, 4)
def test_retry_then_resume_releases_exactly_the_unstarted_task_suffix(size, width, completed):
    from dataclasses import replace

    from reef.control.evaluations.reruns.retries import plan_rerun
    from reef.control.evaluations.settlement.settlement import EvaluationFailure, plan_settlement

    req = request(size, width, "e2b")
    completed = min(size - 1, completed)
    held = [failed(task, i) for task in range(completed) for i in range(width)]
    templates = {i: failed(i, 0) for i in range(completed, size)}
    stored = SimpleNamespace(evaluation_id=EVALUATION, state="failed", stop_reason="cancelled")

    def rerun(operation, items):
        return plan_rerun(
            stored,
            req,
            items,
            templates,
            operation=operation,
            timed_out=False,
            expected_attempts=None,
            pending_start=False,
            has_preparation=False,
        )

    def marked(items, plan):
        return [
            replace(item, metadata={**item.metadata, **{k: v for owner, k, v in plan.marks if owner == item.id}})
            for item in items
        ]

    plan = rerun("retry", held)
    assert {owner for owner, _, _ in plan.marks} == {row.id for row in held}
    assert {value for _, _, value in plan.marks} == {(size - completed) * width, "cancelled"}
    rows = marked(held, plan)
    end = plan_settlement(req, None, None, rows, templates)
    assert isinstance(end, EvaluationFailure) and end.reason == "cancelled"
    resume = rerun("resume", rows)
    assert {(owner, key) for owner, key, _ in resume.marks} == {(owner, key) for owner, key, _ in plan.marks}
    assert resume.marks
    assert all(value is False for _, _, value in resume.marks)
    from reef.control.evaluations.settlement.settlement import PendingRollouts

    resumed = marked(rows, resume)
    pending = plan_settlement(req, None, None, resumed, templates)
    assert isinstance(pending, PendingRollouts)
    assert pending.missing == tuple(range(completed * width, size * width))


@pytest.mark.property
@given(
    st.lists(st.tuples(st.sampled_from(["task", "second", "third"]), st.sampled_from(["eval", "train"])), max_size=12)
)
@example([("task", "train"), ("second", "eval"), ("task", "eval"), ("second", "eval")])
def test_only_first_eval_rows_in_listing_order_feed_task_selection(entries):
    rows = [SimpleNamespace(sample_id=name, digest=str(i), split=split) for i, (name, split) in enumerate(entries)]
    samples = SimpleNamespace(listed_imported_tasks=lambda: rows)
    storage = SimpleNamespace(sample_store=lambda name, store: samples)
    admission = SimpleNamespace(access=SimpleNamespace(registry=SimpleNamespace(storage=storage)))
    current = SimpleNamespace(name="s", store=None)
    held = EvaluationTasks.eval_split(admission, current)
    order = dict.fromkeys(name for name, split in entries if split == "eval")
    assert list(held.items()) == [(name, str(entries.index((name, "eval")))) for name in order]
    if held:
        settings = SimpleNamespace(
            benchmark=None,
            collection=None,
            expected_inputs_digest=inputs_digest(held, None),
            sampled_task_names=lambda names, _: names,
        )
        assert EvaluationTasks.evaluated_tasks(admission, "s", (), settings, held) == (tuple(order), None)
    samples = None
    assert EvaluationTasks.eval_split(admission, current) == {}
