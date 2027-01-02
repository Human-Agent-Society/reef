"""Evaluation rollout worker serving, observers, and timeout tests."""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import (
    AGENT_TIMEOUT_ENV,
    AGENT_TIMEOUT_MULTIPLIER_ENV,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_CONTRACT,
    EVALUATIONS_QUEUE,
    PREPARED_DIGEST_RESULT,
    PREPARED_IMAGES_RESULT,
    SANDBOX_REQUEUE_COUNT_METADATA,
    SANDBOX_STOP_RECORD_METADATA,
    TASK_TEMPLATE_KIND,
    TASK_TEMPLATE_KIND_CONTRACT,
    EvaluationRollout,
    RolloutResult,
    TaskTemplateResult,
    TreeHarnessSpec,
    agent_timeout_multiplier,
    agent_timeout_seconds,
    item_position,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.images import PreparedImage
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service.harnesses import TREE_AGENT_TIMEOUT_S, TreeHarness
from reef.evaluation.service.lease import MovableAttempt, run_while_held, stop_sandboxes
from reef.evaluation.service.policy import check_finish_timeout
from reef.evaluation.service.rollout_preparer import PreparedRollout, RolloutPreparer
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import ServiceWorkers, WorkerStoppedError
from reef.protocol.base import JsonValue, MessageError, ReefError
from reef.protocol.evaluation.scores import FAILED, RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.rollout_worker import (
    PREPARED_ENTRY,
    TASK_DIGEST,
    AnsweringEndpoints,
    DigestEndpoints,
    EnvironmentLab,
    FakeSandboxes,
    FakeSandboxService,
    GatedCutoffWorker,
    HandoffCase,
    HeldLab,
    ImageBuilder,
    NoSandboxLab,
    RecordingAgentLab,
    ServedWorker,
    ServingRefusedWorker,
    SlowCancelBuilder,
    TimedTaskEndpoints,
    TrialEndingSandboxes,
    UnreachableEndpoints,
    add_rollout,
    e2b_rollout,
    held_rollout,
    rollout,
    tree_rollout,
)


def queued_item(queue: WorkQueue, item_id: str) -> WorkItem:
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item is not None, item_id
    return item


@pytest.fixture
def quick_handoffs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short checks of the lease, and short pauses between the stops of moving sandboxes."""
    monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
    monkeypatch.setattr("reef.evaluation.service.lease.HANDOFF_STOP_FIRST_PAUSE_S", 0.01)


@pytest.mark.integration
def test_template_retry_and_rollout_share_only_images_for_the_resolved_task(tmp_path: Path) -> None:
    image = PreparedImage.from_json(PREPARED_ENTRY)
    # The two workers can see different files when a task changes after a build.
    for requires, (built, resolved, images) in product(
        (False, True),
        (
            (TASK_DIGEST, TASK_DIGEST, (image,)),
            ("2" * 64, TASK_DIGEST, (image,)),
            (None, TASK_DIGEST, (image,)),
            (TASK_DIGEST, None, (image,)),
            (TASK_DIGEST, TASK_DIGEST, None),
        ),
    ):
        queue = memory_coordination().work_queue
        value = replace(
            e2b_rollout(),
            agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}},
            requires_prepared_templates=requires,
        )
        item_id = template_item_id(value.evaluation_id, value.task_index)
        queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
        endpoints = DigestEndpoints(tmp_path / "tasks", built)
        builder = ImageBuilder(images)
        worker = TaskTemplateWorker(queue, endpoints, builder, worker_id="t")
        if built == resolved and images:
            # An old builder's JSON and a duplicate binding are retryable. No partial result can leak.
            bad, message = (
                ([PREPARED_ENTRY], "a tuple of PreparedImage values")
                if requires
                else ((image, image), "same directory and source image")
            )
            builder.images = bad
            assert worker.run_once()
            retry = queued_item(queue, item_id)
            assert retry.state == "queued" and message in str(retry.error) and retry.result is None
            builder.images = images
        assert worker.run_once()
        template = queued_item(queue, item_id)
        assert template.state == "finished"
        expected = {} if not images else {PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: built}
        assert template.result == expected
        endpoints.digest = resolved
        add_rollout(queue, value)
        lab = EnvironmentLab()
        assert ServedWorker(queue, endpoints, worker_id="w", lab=lab).run_once()
        assert queued_item(queue, value.item_id()).state == "finished"
        assert queued_item(queue, item_id) == template
        [environment] = lab.environments
        assert environment["import_path"] == "reef.execution.sandbox.e2b.trial:E2BTrialEnvironment"
        kwargs = environment.get("kwargs", {})
        assert isinstance(kwargs, dict)
        assert ("builds_templates" in kwargs) == requires
        if requires:
            assert kwargs["builds_templates"] is False
        if images and built is not None and built == resolved:
            assert kwargs["prepared_images"] == [PREPARED_ENTRY]
            assert kwargs["task_directory"] == str(endpoints.task_directory(value))
        else:
            assert "prepared_images" not in kwargs and "task_directory" not in kwargs


@pytest.mark.integration
def test_queue_round_trips_current_and_legacy_rollouts_and_rejects_malformed_results():
    with pytest.raises(ValueError, match="only a rollout on e2b requires prepared templates"):
        replace(rollout(), requires_prepared_templates=True)
    with pytest.raises(ValueError, match="owner must be a non-empty string"):
        replace(e2b_rollout(), owner="")
    value = replace(e2b_rollout(), owner="workspace-7", requires_prepared_templates=True)
    owned = value
    tree = tree_rollout()
    assert type(tree.tree) is TreeHarnessSpec
    assert TreeHarness.from_spec(tree.tree).to_json() == tree.tree.to_json()
    pinned = replace(tree, task_digest=TASK_DIGEST)
    # The payload as ``EvaluationRollout.to_payload`` wrote it: ``task_digest`` is left out when None.
    old = {
        "scenario": "s",
        "evaluation_id": "e1",
        "artifact_id": "artifact-1",
        "component": "weights",
        "task_index": 2,
        "task_name": "add",
        "repeat": 0,
        "model": {"name": "m", "adapter": "a"},
        "agent": None,
        "sandbox": "e2b",
        "selection": {"weights": "artifact-1"},
        "tree": {
            "adapter": "codex",
            "api": "responses",
            "files": {"AGENTS.md": "Be brief."},
            "env": {"REEF_AGENT_TIMEOUT_SECONDS": "60"},
        },
        "log_probs": False,
        "owner": "w",
        "requires_prepared_templates": True,
    }
    assert tree.to_json() == old and pinned.to_json() == {**old, "task_digest": TASK_DIGEST}
    assert rollout(1).to_json()["agent"] == {"name": "x"} and rollout(1).to_json()["tree"] is None
    model_free = replace(
        rollout(1), artifact_id=None, component=None, model=None, selection={}, agent={"name": "oracle"}
    )
    route = ServedArtifact("served-1", "http://engine.test", "m")
    served_model = replace(rollout(1), artifact_id=None, component=None, selection={}, served=route)
    for value in (rollout(1), tree, pinned, model_free, served_model, owned):
        queue = memory_coordination().work_queue
        add_rollout(queue, value)
        item = queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
        assert item is not None and rollout_of(item) == value
        assert item.payload == value.to_json()
    # A rollout that an older Reef queued has none of the last four keys, its tree has no env, and it names its
    # sandbox environment.
    older = {
        ("environment" if key == "sandbox" else key): item
        for key, item in old.items()
        if key not in ("log_probs", "owner", "requires_prepared_templates")
    }
    older["tree"] = {"adapter": "codex", "api": "responses", "files": {"AGENTS.md": "Be brief."}}
    assert EvaluationRollout.from_json(older) == replace(
        tree, tree=replace(tree.tree, env={}), owner=None, requires_prepared_templates=False
    )
    # The two kinds share the payload: a template item is the task's first rollout.
    template = TASK_TEMPLATE_KIND_CONTRACT.new_work(
        EVALUATIONS_QUEUE, template_item_id("e1", 2), "s", TASK_TEMPLATE_KIND, tree
    )
    assert rollout_of(memory_coordination().work_queue.append(template)) == tree

    # The rollout result as ``run_item`` wrote it: ``{score, rewards, error}``, null too.
    scored = RolloutResult(RolloutScore(0.5), {"reward": 0.5, "steps": 3}, truncated_calls=0)
    failed = RolloutResult(RolloutScore(None), None, "the agent timed out", truncated_calls=0)
    cut_short = RolloutResult(RolloutScore(0.5), {"reward": 0.5}, None, "AgentTimeoutError", 2)
    new_keys = {"trial_exception": None, "truncated_calls": 0}
    assert scored.to_json() == {"score": 0.5, "rewards": {"reward": 0.5, "steps": 3}, "error": None} | new_keys
    assert failed.to_json() == {"score": FAILED, "rewards": None, "error": "the agent timed out"} | new_keys
    assert cut_short.to_json() == {
        "score": 0.5,
        "rewards": {"reward": 0.5},
        "error": None,
        "trial_exception": "AgentTimeoutError",
        "truncated_calls": 2,
    }
    hinted = RolloutResult(RolloutScore(0.5), None, truncated_calls=0, extra_instructions=("Read the lock file.",))
    assert hinted.to_json()["extra_instructions"] == ["Read the lock file."]
    assert RolloutResult.from_json(hinted.to_json()) == hinted
    assert RolloutResult.from_json(scored.to_json()).extra_instructions == ()
    with pytest.raises(MessageError, match="extra_instructions"):
        RolloutResult.from_json({**scored.to_json(), "extra_instructions": [""]})
    for refused in (True, -1, "2"):
        with pytest.raises(MessageError, match="truncated_calls"):
            RolloutResult.from_json({"score": 1.0, "truncated_calls": refused})
    for result in (scored, failed, cut_short, hinted):
        queue = memory_coordination().work_queue
        add_rollout(queue, tree)
        item = queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
        assert item is not None
        queue.finish(EVALUATIONS_QUEUE, item.id, "worker", result.to_json())
        assert RolloutResult.from_json(queued_item(queue, item.id).result) == result
    # A result that an older Reef stored has only its score: how its trial ended is unknown, not "no error".
    older = RolloutResult.from_json({"score": 1.0})
    assert older == RolloutResult(RolloutScore(1.0))
    assert (older.trial_exception, older.truncated_calls) == (None, None)
    with pytest.raises(MessageError, match="truncated_calls"):
        RolloutResult.from_json({"score": 1.0, "trial_exception": "AgentTimeoutError"})

    # The template result: ``{}`` without images, else the images and the digest that the builder made them for.
    images = TaskTemplateResult.from_json({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: None})
    assert TaskTemplateResult().to_json() == {}
    assert images.to_json() == {PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: None}
    for result in (TaskTemplateResult(), images, replace(images, task_digest=TASK_DIGEST)):
        assert TaskTemplateResult.from_json(result.to_json()) == result
    assert EVALUATIONS_CONTRACT.work_kind(TASK_TEMPLATE_KIND) is TASK_TEMPLATE_KIND_CONTRACT
    payload = rollout().to_json()
    for key in ("agent", "tree", "selection"):
        with pytest.raises(MessageError, match=key):
            EvaluationRollout.from_json({name: value for name, value in payload.items() if name != key})
    with pytest.raises(MessageError, match="score"):
        RolloutResult.from_json({"rewards": None})
    with pytest.raises(MessageError, match="rewards must be a JSON object"):
        RolloutResult.from_json({"score": 1.0, "rewards": [1.0]})
    with pytest.raises(MessageError, match=PREPARED_IMAGES_RESULT):
        TaskTemplateResult.from_json({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY, PREPARED_ENTRY]})


@pytest.mark.integration
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({}, "scenario must be a non-empty string"),
        ({"scenario": None}, "scenario must be a non-empty string"),
        ({"task_index": -1}, "task_index must be an integer from 0"),
        ({"agent": None}, "exactly one of agent and tree"),
        ({"model": {"name": "m"}}, "a policy model is an object of name and adapter"),
        ({"tree": {"adapter": "codex", "api": "responses"}}, "tree: files must be a JSON object"),
        ({"log_probs": "yes"}, "log_probs must be true or false"),
        ({"model": None}, "a rollout without a model has no candidate artifact"),
        (
            {"artifact_id": None, "component": None, "selection": {}},
            "a rollout of a candidate names its artifact_id and its component",
        ),
        (
            {"model": None, "artifact_id": None, "component": None, "selection": {}},
            "a rollout without a model runs an agent that calls no model",
        ),
        ({"artifact_id": None}, "a rollout of a candidate names its artifact_id and its component"),
        (
            {"served": {"artifact_id": "a", "url": "http://engine", "model_name": "m"}},
            "served is the ServedArtifact that a rollout of a harness tree or of no candidate calls",
        ),
        ({"task_digest": "abc"}, "task_digest must be a files digest"),
    ],
)
def test_an_invalid_rollout_exhausts_the_worker_retry_budget_without_reaching_the_endpoint(change, message):
    value = rollout()
    payload = {**value.to_json(), **change}
    if not change:
        del payload["scenario"]
    with pytest.raises(MessageError, match=re.escape(message)):
        EvaluationRollout.from_json(payload)

    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 2})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, payload))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    for attempt, state in enumerate(("queued", "failed"), start=1):
        assert worker.run_once()
        item = queued_item(queue, value.item_id())
        assert item.state == state and message in item.error, (attempt, item)
        assert item.result is None and item.payload == payload
    assert not worker.run_once()


@pytest.mark.property
def test_the_id_of_a_rollout_or_template_item_names_its_evaluation_task_and_repeat():
    for evaluation_id in ("e:1", "e", "α:2:3"):
        for task in (0, 3, 99999, 100000):
            assert item_position(template_item_id(evaluation_id, task)) == (evaluation_id, task, 0)
            for repeat in (0, 4, 100000):
                assert item_position(rollout_item_id(evaluation_id, task, repeat)) == (evaluation_id, task, repeat)
    with pytest.raises(ValueError, match="not the ID of an item of the evaluations queue"):
        item_position("serve_artifact:e1:00003")


@pytest.mark.integration
def test_stop_during_claim_or_trial_charges_only_completed_rollouts(tmp_path, quick_handoffs, monkeypatch):
    for during_claim, (policy, timeout) in product(
        (False, True), (("requeue", None), ("finish", None), ("finish", 3600.0))
    ):
        queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 1})
        value = held_rollout(2, "add")
        add_rollout(queue, value)
        lab = HeldLab("add")
        endpoints = AnsweringEndpoints(tmp_path / "tasks")
        if during_claim:
            worker = ServingRefusedWorker(
                queue,
                UnreachableEndpoints(),
                worker_id="w",
                lab=NoSandboxLab(tmp_path / "trials"),
                on_stop=policy,
                finish_timeout_s=timeout,
            )
            take = queue.take

            def take_as_stop_begins(*args, take=take, worker=worker, **kwargs):
                item = take(*args, **kwargs)
                worker.begin_stop()
                return item

            with monkeypatch.context() as patch:
                patch.setattr(queue, "take", take_as_stop_begins)
                assert worker.run_once() is False
            assert not (tmp_path / "trials").exists()
        else:
            worker = ServedWorker(
                queue, endpoints, worker_id="w", lab=lab, slots=2, on_stop=policy, finish_timeout_s=timeout
            )
            assert worker.run_once() and lab.started["add"].wait(10)
            worker.begin_stop()
        timer = worker.cancel_timer
        assert (timer is None) == (timeout is None)
        if policy == "finish":
            lab.released["add"].set()
        assert not worker.run_once()
        worker.stop()
        assert worker.cancel_timer is None and (timer is None or not timer.is_alive())
        item = queued_item(queue, value.item_id())
        assert item.attempt_count == 1
        assert lab.cleaned_up["add"].is_set() == (not during_claim and policy == "requeue")
        if during_claim or policy == "requeue":
            assert (item.state, item.error, item.stopped_attempt_count) == ("queued", "the worker stopped", 1)
            assert item.result is None and queue.has_attempts_left(item)
            lab.released["add"].set()
            assert ServedWorker(queue, endpoints, worker_id="next", lab=lab).run_once()
            item = queued_item(queue, value.item_id())
            assert (item.attempt_count, item.stopped_attempt_count) == (2, 1)
        else:
            assert not worker.rollouts_cancelled.is_set() and item.stopped_attempt_count == 0
        assert (item.state, item.error) == ("finished", None)
        assert item.result == RolloutResult(RolloutScore(1.0), {"reward": 1.0}, truncated_calls=0).to_json()


# Fixes: 3c740c1e7
@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.integers(3, 6), st.integers(2, 5))
@example(3, 2)
def test_a_stopping_worker_keeps_the_rollout_that_finishes_in_time_and_gives_back_the_one_that_runs_at_the_cutoff(
    slots, stops
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
        # Each rollout has one attempt: a stop that counted as an attempt would leave it none.
        queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 1})
        in_time, at_cutoff, fresh = held_rollout(0, "in-time"), held_rollout(1, "at-cutoff"), held_rollout(2, "fresh")
        add_rollout(queue, in_time)
        add_rollout(queue, at_cutoff)
        lab = HeldLab("in-time", "at-cutoff", "fresh")
        endpoints = AnsweringEndpoints(tmp_path / "tasks")
        # The worker has free slots while it stops and still takes no new rollout.
        worker = GatedCutoffWorker(
            queue,
            endpoints,
            worker_id="w",
            lab=lab,
            poll_seconds=0.01,
            slots=slots,
            on_stop="finish",
            finish_timeout_s=0.05,
        )
        workers = ServiceWorkers()
        workers.add(worker)
        workers.start()
        assert lab.started["in-time"].wait(10) and lab.started["at-cutoff"].wait(10)

        workers.begin_stop()
        timer = worker.cancel_timer
        # Every later stop request keeps the cutoff of the first.
        for _ in range(stops - 1):
            workers.begin_stop()
            assert timer is not None and worker.cancel_timer is timer
        add_rollout(queue, fresh)
        assert worker.cutoff_reached.wait(10)
        lab.released["in-time"].set()
        wait_until(lambda: queued_item(queue, in_time.item_id()).state == "finished")
        worker.cutoff_allowed.set()
        workers.stop()

        finished = queued_item(queue, in_time.item_id())
        assert (finished.state, finished.attempt_count, finished.stopped_attempt_count) == ("finished", 1, 0)
        assert finished.result == RolloutResult(RolloutScore(1.0), {"reward": 1.0}, truncated_calls=0).to_json()
        given_back = queued_item(queue, at_cutoff.item_id())
        assert (given_back.state, given_back.error) == ("queued", "the worker stopped")
        assert (given_back.attempt_count, given_back.stopped_attempt_count) == (1, 1)
        assert queue.has_attempts_left(given_back)
        assert lab.cleaned_up["at-cutoff"].is_set() and not lab.cleaned_up["in-time"].is_set()
        assert queued_item(queue, fresh.item_id()).attempt_count == 0
        assert timer is not None
        assert worker.cutoff_count == 1 and worker.cancel_timer is None and not timer.is_alive()
        # Another worker starts the rollout that was given back from its start, and finishes it.
        lab.released["at-cutoff"].set()
        assert ServedWorker(queue, endpoints, worker_id="w2", lab=lab).run_once() is True
        restarted = queued_item(queue, at_cutoff.item_id())
        assert (restarted.state, restarted.attempt_count, restarted.stopped_attempt_count) == ("finished", 2, 1)
        assert restarted.result == finished.result
        assert queued_item(queue, in_time.item_id()) == finished
        assert queued_item(queue, fresh.item_id()).attempt_count == 0
        # The new owner's next admission must be the previously untouched rollout.
        lab.released["fresh"].set()
        replacement = ServedWorker(queue, endpoints, worker_id="w3", lab=lab)
        assert replacement.run_once() and not replacement.run_once()
        final = queued_item(queue, fresh.item_id())
        assert (final.state, final.attempt_count, final.stopped_attempt_count, final.result) == (
            "finished",
            1,
            0,
            finished.result,
        )
        assert queued_item(queue, at_cutoff.item_id()) == restarted


@pytest.mark.integration
def test_cutoff_releases_rollout_and_template_to_independent_successors(tmp_path, monkeypatch):
    monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
    queue = memory_coordination().work_queue
    value = held_rollout(2, "add")
    add_rollout(queue, value)
    template = e2b_rollout()
    template_id = template_item_id(template.evaluation_id, template.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, template_id, "s", TASK_TEMPLATE_KIND, template.to_json()))
    lab = HeldLab("add")
    endpoints = AnsweringEndpoints(tmp_path / "tasks")
    rollouts = ServedWorker(
        queue, endpoints, worker_id="w", lab=lab, poll_seconds=0.01, on_stop="finish", finish_timeout_s=0.05
    )
    # The template worker's stop waits until the rollout worker has cancelled its rollouts.
    builder = SlowCancelBuilder(rollouts.rollouts_cancelled)
    # As in a process of the evaluation service: the template worker is added last, so it stops first.
    workers = ServiceWorkers()
    workers.add(rollouts)
    workers.add(TaskTemplateWorker(queue, endpoints, builder, worker_id="t", poll_seconds=0.01))
    workers.start()
    assert lab.started["add"].wait(10) and builder.started.wait(10)

    workers.stop()

    assert builder.saw_end
    item = queued_item(queue, value.item_id())
    assert (item.state, item.stopped_attempt_count) == ("queued", 1) and lab.cleaned_up["add"].is_set()
    template_item = queued_item(queue, template_id)
    assert (template_item.state, template_item.stopped_attempt_count) == ("queued", 1)
    assert rollouts.cancel_timer is None
    lab.released["add"].set()
    assert TaskTemplateWorker(queue, endpoints, ImageBuilder(None), worker_id="t2").run_once()
    assert ServedWorker(queue, endpoints, worker_id="w2", lab=lab).run_once()
    for item_id in (value.item_id(), template_id):
        finished = queued_item(queue, item_id)
        assert (finished.state, finished.attempt_count, finished.stopped_attempt_count) == ("finished", 2, 1)


@pytest.mark.integration
def test_worker_shutdown_policy_and_timer_limits_agree_for_every_stop_mode():
    invalid = (-1, 0.0, True, "1", math.nan, math.inf, math.nextafter(threading.TIMEOUT_MAX, math.inf), 10**400)
    valid = (math.nextafter(0.0, 1.0), 1, 60.0, threading.TIMEOUT_MAX)
    with closing(memory_coordination()) as coordination:

        def build(mode, seconds):
            return ServedWorker(
                coordination.work_queue, UnreachableEndpoints(), worker_id="w", on_stop=mode, finish_timeout_s=seconds
            )

        for seconds in (None, *valid, *invalid):
            with pytest.raises(ValueError, match="on_stop must be one of requeue, finish, not 'drain'"):
                build("drain", seconds)
        for seconds in (*valid, *invalid):
            with pytest.raises(ValueError, match="finish_timeout_s needs on_stop: finish"):
                build("requeue", seconds)
        for seconds in invalid:
            with pytest.raises(ValueError, match="finish_timeout_s is a number of seconds above 0 and at most"):
                build("finish", seconds)
        build("requeue", None)
        for seconds in (None, *valid):
            build("finish", seconds)


@pytest.mark.property
def test_the_longest_finish_timeout_is_a_wait_that_the_timer_can_keep():
    for seconds in (math.nextafter(0.0, 1.0), 1, threading.TIMEOUT_MAX):
        check_finish_timeout("finish", seconds)
        with pytest.raises(ValueError, match="needs on_stop"):
            check_finish_timeout("requeue", seconds)
        ServedWorker(
            memory_coordination().work_queue,
            UnreachableEndpoints(),
            worker_id="w",
            on_stop="finish",
            finish_timeout_s=seconds,
        )


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.one_of(st.none(), st.integers(1, 96000)),
    st.sampled_from([None, 0.5, 1.0, 2.5]),
    st.sampled_from([None, 0.5, 1200.0, 7200.0]),
)
@example(None, None, None)
@example(None, None, 1800.0)
@example(7200, None, 1800.0)
@example(600, None, 1800.0)
@example(None, None, 0.5)
@example(1200, 2.5, None)
@example(None, 2.5, None)
@example(1200, 0.5, None)
@example(1200, 2.5, 2000.0)
@example(None, 2.5, 2000.0)
@example(1200, 2.5, 7200.0)
@example(3600, None, 1200.0)
@example(90000, 2.5, None)
def test_task_limit_survives_scaling_caps_and_worker_sandbox_setup(
    limit: int | None, multiplier: float | None, cap: float | None
) -> None:
    env = {}
    if multiplier is not None:
        env[AGENT_TIMEOUT_MULTIPLIER_ENV] = str(multiplier)
    if cap is not None:
        env[AGENT_TIMEOUT_ENV] = str(cap)
    scaled = None if limit is None else limit * (multiplier or 1.0)
    effective = min((x for x in (scaled, cap) if x is not None), default=None)
    override = effective if env else None
    with TemporaryDirectory() as root:
        lab = RecordingAgentLab()
        endpoints = TimedTaskEndpoints(Path(root), task_timeout_sec=limit)
        tree = TreeHarness("opencode", "openai-chat", {}, env=env)
        value = replace(rollout(), agent=None, sandbox="e2b", tree=tree)
        worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w", lab=lab)
        with pytest.raises(ReefError, match="recorded"):
            worker.score(value, threading.Event(), 1)
        [(agent, overrides)] = lab.recorded
        assert ("override_timeout_sec" in agent) == (override is not None)
        assert agent.get("override_timeout_sec") == override
        assert cast(Mapping[str, object], agent["kwargs"])["timeout_s"] == (
            TREE_AGENT_TIMEOUT_S if override is None else math.ceil(override)
        )
        environment = cast(Mapping[str, object], overrides["environment"])
        kwargs = cast(Mapping[str, object], environment.get("kwargs", {}))
        if effective is None:
            assert "sandbox_timeout_secs" not in kwargs
        else:
            # Harbor grants ten minutes each for building and verifying and one hour of margin.
            setup = cast(float, agent["override_setup_timeout_sec"])
            timeout = kwargs["sandbox_timeout_secs"]
            assert isinstance(timeout, int) and timeout == min(86400, math.ceil(600 + setup + effective + 600 + 3600))


@pytest.mark.property
def test_agent_and_harness_agree_on_invalid_timeout_settings() -> None:
    for key, parse in (
        (AGENT_TIMEOUT_ENV, agent_timeout_seconds),
        (AGENT_TIMEOUT_MULTIPLIER_ENV, agent_timeout_multiplier),
    ):
        for raw in ("", " ", "0", "-5", "-2", "abc", "nan", "inf", "-inf", "1e999"):
            env = {key: raw}
            with pytest.raises(ValueError, match=key):
                parse(env)
            with pytest.raises(ValueError, match=key):
                TreeHarness("opencode", "openai-chat", {}, env=env)


@pytest.mark.integration
def test_workers_without_a_matching_handoff_only_run_unmarked_trials(quick_handoffs: None, tmp_path: Path) -> None:
    case = HandoffCase(tmp_path)
    case.service.moving.set()

    def end_trial() -> None:
        case.wait_for_sandboxes(1)
        time.sleep(0.1)
        case.finish.set()

    threading.Thread(target=end_trial, daemon=True).start()
    assert case.worker(handoff=False).run_once()
    item = case.item()
    # The trial runs to its end, and its failure counts: nothing moves, and no record is kept.
    assert (case.lab.started, case.lab.cancelled, case.service.stops) == (1, 0, 0)
    assert case.service.sandboxes == {"sandbox-1"} and (item.attempt_count, item.stopped_attempt_count) == (1, 0)
    assert not {SANDBOX_REQUEUE_COUNT_METADATA, SANDBOX_STOP_RECORD_METADATA} & set(item.metadata)

    # A stored stop record forbids a second trial until the matching service clears it.
    for has_handoff in (False, True):
        case = HandoffCase(tmp_path, service="other")
        record: JsonValue = {"service": "service", "sandboxes": ["sandbox-1"]}
        case.queue.write_metadata(EVALUATIONS_QUEUE, case.rollout.item_id(), SANDBOX_STOP_RECORD_METADATA, record)
        assert case.worker(handoff=has_handoff).run_once()
        item = case.item()
        # The attempt counts and the rollout is retried, as on another worker whose handoff can stop the sandboxes. It does
        # not wait for capacity again and again, and no trial runs while the sandboxes can still run.
        assert (item.state, item.attempt_count, item.deferred_attempt_count) == ("queued", 1, 0)
        assert item.error is not None and item.error.startswith("HandoffRecordError")
        assert (item.metadata[SANDBOX_STOP_RECORD_METADATA], case.lab.started, case.service.stops) == (record, 0, 0)
        case.service.name = "service"
        case.service.sandboxes = {"sandbox-1"}
        assert case.worker("matching").run_once()
        cleared = case.item()
        assert (cleared.state, cleared.stopped_attempt_count, cleared.metadata.get(SANDBOX_STOP_RECORD_METADATA)) == (
            "queued",
            1,
            None,
        )
        assert (case.service.stops, case.service.sandboxes, case.lab.started) == (1, set(), 0)


@pytest.mark.integration
def test_move_preserves_attempts_and_preparation_order_across_owners(quick_handoffs: None, tmp_path: Path) -> None:
    for confirmed, close_error in product((True, False), (None, RuntimeError, asyncio.CancelledError)):
        check_move(tmp_path, confirmed, close_error)


def check_move(tmp_path: Path, confirmed: bool, close_error: type[BaseException] | None) -> None:
    case = HandoffCase(tmp_path)
    interactive = case.service.start()
    at_close: list[tuple[int, set[str]]] = []

    class ClosingPreparer(RolloutPreparer):
        @contextmanager
        def prepare(self, rollout: EvaluationRollout, attempt: int) -> Iterator[PreparedRollout]:
            try:
                yield PreparedRollout(rollout)
            finally:
                at_close.append((attempt, set(case.service.sandboxes)))
                if attempt == 1 and close_error:
                    raise close_error("the cleanup failed")

    first = case.worker("first", rollout_preparer=ClosingPreparer())
    if not confirmed:
        case.service.stop_answers = [False]

    def request_move() -> None:
        case.wait_for_sandboxes(2)
        case.service.moving.set()
        if not confirmed:
            wait_until(lambda: case.service.stops > 0, message="the worker did not try to stop the sandbox")
            first.rollouts_cancelled.set()

    mover = threading.Thread(target=request_move, daemon=True)
    mover.start()
    assert first.run_once()
    mover.join(10)
    assert not mover.is_alive()
    item = case.item()
    assert (item.state, item.attempt_count, item.stopped_attempt_count) == ("queued", 1, 1)
    assert case.queue.has_attempts_left(item) and case.lab.cancelled == 1
    remaining = {interactive} if confirmed else {interactive, "sandbox-2"}
    assert at_close == [(1, remaining)] and case.service.sandboxes == remaining
    case.service.moving.clear()
    second = case.worker("second", rollout_preparer=ClosingPreparer())
    if not confirmed:
        assert item.metadata[SANDBOX_STOP_RECORD_METADATA] == {"service": "service", "sandboxes": ["sandbox-2"]}
        assert SANDBOX_REQUEUE_COUNT_METADATA not in item.metadata
        case.service.stop_answers = [False, True]
        assert second.run_once()
        item = case.item()
        assert item.state == "queued" and at_close == [(1, remaining)]
    assert item.metadata.get(SANDBOX_STOP_RECORD_METADATA) is None
    assert (item.metadata[SANDBOX_REQUEUE_COUNT_METADATA], case.lab.started, case.service.sandboxes) == (
        1,
        1,
        {interactive},
    )
    case.finish.set()
    assert second.run_once()
    final = case.item()
    assert (case.lab.started, case.service.handoffs) == (2, [0, 1])
    attempts = 2 if confirmed else 3
    assert (final.attempt_count, final.stopped_attempt_count) == (attempts, attempts - 1)
    assert at_close == [(1, remaining), (attempts, {interactive, "sandbox-3"})]


@pytest.mark.integration
def test_cancel_during_unknown_stop_keeps_record_until_the_next_lease(quick_handoffs: None, tmp_path: Path) -> None:
    # The worker notices the cancel at a renewal, once in each third of the lease.
    case = HandoffCase(tmp_path, lease_seconds=3.0)
    # No stop shows the sandbox gone.
    case.service.stop_answers = [False]

    def move_then_cancel() -> None:
        case.wait_for_sandboxes(1)
        case.service.moving.set()
        wait_until(lambda: case.service.stops >= 2, message="the worker did not try to stop the sandbox")
        case.queue.cancel(EVALUATIONS_QUEUE, case.rollout.item_id(), "the evaluation was cancelled")

    threading.Thread(target=move_then_cancel, daemon=True).start()
    assert case.worker().run_once()
    item = case.item()
    assert (item.state, item.error) == ("failed", "the evaluation was cancelled")
    assert SANDBOX_REQUEUE_COUNT_METADATA not in item.metadata and item.stopped_attempt_count == 0
    # The sandbox can still run, so its record stays for a retry of the rollout.
    assert "sandbox-1" in case.service.sandboxes
    assert item.metadata[SANDBOX_STOP_RECORD_METADATA] == {"service": "service", "sandboxes": ["sandbox-1"]}
    assert not case.worker("replacement").run_once()
    assert case.item() == item
    case.service.moving.clear()
    case.service.stop_answers = [True]
    case.queue.retry(EVALUATIONS_QUEUE, item.id)
    assert case.worker("replacement").run_once()
    retried = case.item()
    assert retried.state == "queued" and retried.metadata.get(SANDBOX_STOP_RECORD_METADATA) is None
    assert not case.service.sandboxes and case.lab.started == 1


@pytest.mark.integration
def test_lease_and_worker_stop_signals_preserve_ownership_at_trial_boundaries(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    queue, held, service = case.queue, case.held(), case.service
    service.moving.set()

    async def runs() -> list[str]:
        ended = asyncio.Event()

        async def trial_until_the_request() -> str:
            await ended.wait()
            return "scored"

        async def trial_for_a_while() -> str:
            await asyncio.sleep(0.1)
            return "scored again"

        lease_lost, stopped = threading.Event(), threading.Event()
        ending = MovableAttempt(TrialEndingSandboxes(service, ended), queue, held)
        first = await run_while_held(trial_until_the_request(), lease_lost, stopped, ending)
        # A sandbox start with an unknown outcome pins the attempt: a request does not move it.
        pinned = MovableAttempt(FakeSandboxes(service, {"sandbox-2"}, pinned=True), queue, held)
        second = await run_while_held(trial_for_a_while(), lease_lost, stopped, pinned)
        return [first, second]

    assert asyncio.run(runs()) == ["scored", "scored again"]
    assert SANDBOX_STOP_RECORD_METADATA not in case.item().metadata and service.stops == 0

    # A stale owner never stops a sandbox, even when a shutdown races with lease loss.
    for lost, stopping, confirmed in product((False, True), repeat=3):
        lease_lost, shutdown = threading.Event(), threading.Event()
        if lost:
            lease_lost.set()
        if stopping:
            shutdown.set()
        service = FakeSandboxService()
        service.sandboxes = {"mine", "other"}
        service.stop_answers = [confirmed, True]
        error = WorkLeaseLostError if lost else WorkerStoppedError if stopping and not confirmed else None
        stop = stop_sandboxes(FakeSandboxes(service, {"mine"}), lease_lost, shutdown)
        if error:
            with pytest.raises(error):
                asyncio.run(stop)
        else:
            asyncio.run(stop)
        assert service.stops == (0 if lost else 1 if stopping or confirmed else 2)
        assert service.sandboxes == ({"mine", "other"} if error else {"other"})


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.sets(st.text("abcd-012", min_size=1, max_size=8), min_size=1, max_size=8))
@example({"sandbox-b", "sandbox-a"})
def test_handoff_records_are_sorted_and_immutable_after_lease_loss(names: set[str]) -> None:
    assert {SANDBOX_REQUEUE_COUNT_METADATA, SANDBOX_STOP_RECORD_METADATA} <= set(EVALUATIONS_CONTRACT.metadata)
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        case = HandoffCase(Path(root))
        sandboxes = FakeSandboxes(case.service, names)
        attempt = MovableAttempt(sandboxes, case.queue, case.held())
        with monkeypatch.context() as storage:
            storage.setattr(case.queue, "write_metadata", Mock(side_effect=OSError("store unavailable")))
            assert not attempt.save_stop_record()
        assert SANDBOX_STOP_RECORD_METADATA not in case.item().metadata
        assert attempt.save_stop_record()
        kept = {"service": "service", "sandboxes": sorted(names)}
        assert case.item().metadata[SANDBOX_STOP_RECORD_METADATA] == kept

        # A cancel ends the lease: the stale claim writes nothing.
        case.queue.cancel(EVALUATIONS_QUEUE, case.rollout.item_id(), "the evaluation was cancelled")
        sandboxes.sandbox_ids = {"sandbox-c"}
        with pytest.raises(WorkLeaseLostError):
            attempt.save_stop_record()
        assert case.item().metadata[SANDBOX_STOP_RECORD_METADATA] == kept
