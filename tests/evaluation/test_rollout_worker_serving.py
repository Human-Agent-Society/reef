"""Evaluation rollout worker serving, observers, and timeout tests."""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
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
    RecordingPreparer,
    ServedWorker,
    ServingRefusedWorker,
    SlowCancelBuilder,
    TimedTaskEndpoints,
    TrialEndingSandboxes,
    UnreachableEndpoints,
    add_rollout,
    e2b_rollout,
    finished_template,
    held_rollout,
    rollout,
    tree_rollout,
    turn,
)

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
from reef.core.work.queue import NewWork
from reef.evaluation.service.calls import PendingCalls, RolloutCalls
from reef.evaluation.service.harnesses import TREE_AGENT_TIMEOUT_S, TreeHarness
from reef.evaluation.service.rollout_preparer import PreparedRollout, RolloutPreparer
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import (
    EvaluationRolloutWorker,
    MovableAttempt,
    check_finish_timeout,
    run_while_held,
    stop_sandboxes,
)
from reef.execution.sandbox.task_environment import environment_config
from reef.execution.workers import ServiceWorkers, WorkerStoppedError
from reef.protocol.base import JsonValue, MessageError, ReefError
from reef.protocol.evaluation.scores import FAILED, RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


@pytest.fixture
def quick_handoffs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short checks of the lease, and short pauses between the stops of moving sandboxes."""
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    monkeypatch.setattr("reef.evaluation.service.worker.HANDOFF_STOP_FIRST_PAUSE_S", 0.01)


@pytest.mark.unit
@pytest.mark.parametrize("requires", [True, False])
def test_the_trial_of_a_rollout_that_requires_prepared_templates_builds_no_template(tmp_path, requires):
    queue = memory_coordination().work_queue
    value = replace(
        e2b_rollout(),
        agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}},
        requires_prepared_templates=requires,
    )
    finished_template(queue, value, None)
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = EnvironmentLab()
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).state == "finished"
    [environment] = lab.environments
    # Only a rollout that requires prepared templates tells Reef's e2b class not to build one.
    assert environment["import_path"] == "reef.execution.sandbox.e2b.trial:E2BTrialEnvironment"
    assert ("builds_templates" in environment.get("kwargs", {})) == requires
    if requires:
        assert environment["kwargs"]["builds_templates"] is False
    # A template item whose builder gave no images gives its trials none.
    assert "prepared_images" not in environment.get("kwargs", {})


@pytest.mark.unit
@pytest.mark.parametrize("requires", [False, True])
def test_a_trial_starts_the_prepared_images_that_its_template_item_made_for_its_task_files(tmp_path, requires):
    queue = memory_coordination().work_queue
    value = replace(
        e2b_rollout(),
        agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}},
        requires_prepared_templates=requires,
    )
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    endpoints = DigestEndpoints(tmp_path / "tasks", TASK_DIGEST)
    assert TaskTemplateWorker(
        queue, endpoints, ImageBuilder((PreparedImage.from_json(PREPARED_ENTRY),)), worker_id="t"
    ).run_once()
    template = queue.read(EVALUATIONS_QUEUE, item_id)
    # The item keeps the images with the task files that they were verified for.
    assert template.state == "finished"
    assert template.result == {PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: TASK_DIGEST}
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = EnvironmentLab()
    assert ServedWorker(queue, endpoints, worker_id="w", lab=lab).run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).state == "finished"
    [environment] = lab.environments
    assert environment["kwargs"]["prepared_images"] == [PREPARED_ENTRY]
    assert environment["kwargs"]["task_directory"] == str(endpoints.task_directory(value))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("result", "resolved"),
    [
        ({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: "2" * 64}, TASK_DIGEST),
        ({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: None}, TASK_DIGEST),
        ({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: TASK_DIGEST}, None),
        # The result of an item that an older Reef finished.
        ({}, TASK_DIGEST),
    ],
    ids=["other-files", "unknown-template-files", "unknown-trial-files", "older-reef"],
)
def test_a_trial_starts_no_prepared_image_of_other_or_unknown_task_files(tmp_path, result, resolved):
    queue = memory_coordination().work_queue
    value = replace(e2b_rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    assert queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND]).id == item_id
    queue.finish(EVALUATIONS_QUEUE, item_id, "builder", result)
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = EnvironmentLab()
    assert ServedWorker(queue, DigestEndpoints(tmp_path / "tasks", resolved), worker_id="w", lab=lab).run_once()
    [environment] = lab.environments
    assert "prepared_images" not in environment.get("kwargs", {})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("images", "error"),
    [
        # A builder written for the JSON objects that an older Reef took.
        ([PREPARED_ENTRY], "a tuple of PreparedImage values"),
        (
            (PreparedImage.from_json(PREPARED_ENTRY), PreparedImage.from_json(PREPARED_ENTRY)),
            "same directory and source image",
        ),
    ],
    ids=["json-objects", "same-environment"],
)
def test_a_template_item_whose_builder_gives_invalid_images_fails_as_retryable(tmp_path, images, error):
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    endpoints = DigestEndpoints(tmp_path / "tasks", TASK_DIGEST)
    assert TaskTemplateWorker(queue, endpoints, ImageBuilder(images), worker_id="t").run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item.state == "queued" and error in str(item.error)


@pytest.mark.unit
def test_only_a_rollout_on_e2b_requires_prepared_templates():
    with pytest.raises(ValueError, match="only a rollout on e2b requires prepared templates"):
        replace(rollout(), requires_prepared_templates=True)
    with pytest.raises(ValueError, match="owner is a non-empty string or None"):
        replace(e2b_rollout(), owner="")
    value = replace(e2b_rollout(), owner="workspace-7", requires_prepared_templates=True)
    item = memory_coordination().work_queue.append(
        NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json())
    )
    assert rollout_of(item) == value


@pytest.mark.unit
def test_the_messages_of_the_evaluations_queue_store_the_json_that_reef_stored_before_them():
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
    for value in (rollout(1), tree, pinned, model_free, served_model):
        assert EvaluationRollout.from_json(value.to_json()) == value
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
    for result in (scored, failed, cut_short):
        assert RolloutResult.from_json(result.to_json()) == result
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scenario": None}, "scenario must be a non-empty string"),
        ({"task_index": -1}, "task_index must be an integer from 0"),
        ({"agent": None}, "exactly one of agent and tree"),
        ({"model": {"name": "m"}}, "a policy model is an object of name and adapter"),
        ({"tree": {"adapter": "codex", "api": "responses"}}, "tree: files must be a JSON object"),
        ({"log_probs": "yes"}, "log_probs must be true or false"),
        ({"model": None}, "a rollout without a model has no candidate artifact"),
        ({"artifact_id": None, "component": None, "selection": {}}, "artifact_id must be a non-empty string"),
        (
            {"model": None, "artifact_id": None, "component": None, "selection": {}},
            "a rollout without a model runs an agent that calls no model",
        ),
        ({"artifact_id": None}, "artifact_id must be a non-empty string"),
        (
            {"served": {"artifact_id": "a", "url": "http://engine", "model_name": "m"}},
            "served is the ServedArtifact that a rollout of a harness tree or of no candidate calls",
        ),
        ({"task_digest": "abc"}, "task_digest must be a files digest"),
    ],
)
def test_a_payload_that_is_not_a_rollout_raises_message_error(change, message):
    with pytest.raises(MessageError, match=re.escape(message)):
        EvaluationRollout.from_json({**rollout().to_json(), **change})


@pytest.mark.unit
def test_a_missing_key_of_a_rollout_or_a_bad_result_raises_message_error_and_not_key_error():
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


@pytest.mark.unit
def test_a_malformed_rollout_payload_is_retried_until_its_attempts_run_out():
    # The workers fail no error for good by its type (``permanent_errors``), and a bad payload is no exception.
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 2})
    payload = {key: value for key, value in rollout().to_json().items() if key != "scenario"}
    queue.append(NewWork(EVALUATIONS_QUEUE, rollout().item_id(), "s", EVALUATION_ROLLOUT_KIND, payload))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert item.state == "queued" and "scenario must be a non-empty string" in item.error
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, rollout().item_id()).state == "failed"


@pytest.mark.unit
def test_the_id_of_a_rollout_or_template_item_names_its_evaluation_task_and_repeat():
    assert item_position(rollout_item_id("e:1", 3, 4)) == ("e:1", 3, 4)
    assert item_position(template_item_id("e:1", 3)) == ("e:1", 3, 0)
    with pytest.raises(ValueError, match="not the ID of an item of the evaluations queue"):
        item_position("serve_artifact:e1:00003")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("on_stop", "finish_timeout_s", "state", "error"),
    [
        ("requeue", None, "queued", "the worker stopped"),
        ("finish", None, "finished", None),
        # A rollout that finishes before the timeout ends the stop, and the stop ends the timer.
        ("finish", 3600.0, "finished", None),
    ],
)
def test_a_stopping_worker_requeues_or_finishes_the_rollouts_that_it_runs(
    tmp_path, monkeypatch, on_stop, finish_timeout_s, state, error
):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    queue = memory_coordination().work_queue
    value = held_rollout(2, "add")
    add_rollout(queue, value)
    lab = HeldLab("add")
    worker = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=lab,
        slots=2,
        on_stop=on_stop,
        finish_timeout_s=finish_timeout_s,
    )
    assert worker.run_once() is True
    assert lab.started["add"].wait(10)
    worker.begin_stop()
    timer = worker.cancel_timer
    assert (timer is None) == (finish_timeout_s is None)
    # The rollout ends only when the lab lets it, so a worker that cancels it stops first.
    threading.Timer(0.3, lab.released["add"].set).start()
    worker.stop()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == (state, error)
    assert lab.cleaned_up["add"].is_set() == (on_stop == "requeue")
    if on_stop == "finish":
        assert item.result == RolloutResult(RolloutScore(1.0), {"reward": 1.0}, truncated_calls=0).to_json()
        assert not worker.rollouts_cancelled.is_set()
    assert worker.cancel_timer is None and (timer is None or not timer.is_alive())


@pytest.mark.unit
def test_a_stopping_worker_keeps_the_rollout_that_finishes_in_time_and_gives_back_the_one_that_runs_at_the_cutoff(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    # Each rollout has one attempt: a stop that counted as an attempt would leave it none.
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 1})
    in_time, at_cutoff, fresh = held_rollout(0, "in-time"), held_rollout(1, "at-cutoff"), held_rollout(2, "fresh")
    add_rollout(queue, in_time)
    add_rollout(queue, at_cutoff)
    lab = HeldLab("in-time", "at-cutoff", "fresh")
    endpoints = AnsweringEndpoints(tmp_path / "tasks")
    # Three slots: the worker has a free slot while it stops, and still takes no new rollout.
    worker = GatedCutoffWorker(
        queue, endpoints, worker_id="w", lab=lab, poll_seconds=0.01, slots=3, on_stop="finish", finish_timeout_s=0.05
    )
    workers = ServiceWorkers()
    workers.add(worker)
    workers.start()
    assert lab.started["in-time"].wait(10) and lab.started["at-cutoff"].wait(10)

    workers.begin_stop()
    timer = worker.cancel_timer
    # Another stop request keeps the cutoff of the first.
    workers.begin_stop()
    assert timer is not None and worker.cancel_timer is timer
    add_rollout(queue, fresh)
    assert worker.cutoff_reached.wait(10)
    lab.released["in-time"].set()
    wait_until(lambda: queue.read(EVALUATIONS_QUEUE, in_time.item_id()).state == "finished")
    worker.cutoff_allowed.set()
    workers.stop()

    finished = queue.read(EVALUATIONS_QUEUE, in_time.item_id())
    assert (finished.state, finished.attempt_count, finished.stopped_attempt_count) == ("finished", 1, 0)
    assert finished.result == RolloutResult(RolloutScore(1.0), {"reward": 1.0}, truncated_calls=0).to_json()
    given_back = queue.read(EVALUATIONS_QUEUE, at_cutoff.item_id())
    assert (given_back.state, given_back.error) == ("queued", "the worker stopped")
    assert (given_back.attempt_count, given_back.stopped_attempt_count) == (1, 1)
    assert queue.has_attempts_left(given_back)
    assert lab.cleaned_up["at-cutoff"].is_set() and not lab.cleaned_up["in-time"].is_set()
    assert queue.read(EVALUATIONS_QUEUE, fresh.item_id()).attempt_count == 0
    assert worker.cutoff_count == 1 and worker.cancel_timer is None and not timer.is_alive()
    # Another worker starts the rollout that was given back from its start, and finishes it.
    lab.released["at-cutoff"].set()
    assert ServedWorker(queue, endpoints, worker_id="w2", lab=lab).run_once() is True
    restarted = queue.read(EVALUATIONS_QUEUE, at_cutoff.item_id())
    assert (restarted.state, restarted.attempt_count, restarted.stopped_attempt_count) == ("finished", 2, 1)


@pytest.mark.unit
def test_a_rollout_that_the_worker_takes_as_its_stop_begins_goes_back_with_no_trial(tmp_path, monkeypatch):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 1})
    value = held_rollout(2, "add")
    add_rollout(queue, value)
    # No candidate is served and the lab runs no trial, which would write under ``trials``.
    lab = NoSandboxLab(tmp_path / "trials")
    worker = ServingRefusedWorker(
        queue, UnreachableEndpoints(), worker_id="w", lab=lab, on_stop="finish", finish_timeout_s=60.0
    )
    take = queue.take

    def take_as_the_stop_begins(*args, **kwargs):
        item = take(*args, **kwargs)
        worker.begin_stop()
        return item

    monkeypatch.setattr(queue, "take", take_as_the_stop_begins)
    assert worker.run_once() is False
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == ("queued", "the worker stopped")
    assert (item.attempt_count, item.stopped_attempt_count) == (1, 1) and queue.has_attempts_left(item)
    assert not (tmp_path / "trials").exists()
    # A stopping worker takes no rollout at all.
    assert worker.run_once() is False
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).attempt_count == 1
    worker.stop()
    assert worker.cancel_timer is None


@pytest.mark.unit
def test_the_cutoff_of_the_rollouts_does_not_wait_for_the_stop_of_the_template_worker(tmp_path, monkeypatch):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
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
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.stopped_attempt_count) == ("queued", 1) and lab.cleaned_up["add"].is_set()
    template_item = queue.read(EVALUATIONS_QUEUE, template_id)
    assert (template_item.state, template_item.stopped_attempt_count) == ("queued", 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("on_stop", "finish_timeout_s", "message"),
    [
        ("drain", None, "on_stop must be one of requeue, finish, not 'drain'"),
        ("requeue", 60.0, "finish_timeout_s needs on_stop: finish"),
        ("finish", 0.0, "finish_timeout_s is a number of seconds above 0"),
        ("finish", math.inf, "finish_timeout_s is a number of seconds above 0"),
        # Longer than a timer can wait, and an int too large for a float.
        ("finish", math.nextafter(threading.TIMEOUT_MAX, math.inf), "at most"),
        ("finish", 10**400, "at most"),
    ],
)
def test_a_worker_refuses_an_unknown_stop_and_a_timeout_that_it_cannot_keep(on_stop, finish_timeout_s, message):
    with pytest.raises(ValueError, match=message):
        ServedWorker(
            memory_coordination().work_queue,
            UnreachableEndpoints(),
            worker_id="w",
            on_stop=on_stop,
            finish_timeout_s=finish_timeout_s,
        )


@pytest.mark.unit
def test_the_longest_finish_timeout_is_a_wait_that_the_timer_can_keep():
    check_finish_timeout("finish", threading.TIMEOUT_MAX)


@pytest.mark.unit
def test_tree_harness_agent_timeout_env_caps_agent_and_sandbox_timeouts(tmp_path: Path) -> None:
    """When ``REEF_AGENT_TIMEOUT_SECONDS`` is unset, ``TreeHarness.agent`` preserves ``TREE_AGENT_TIMEOUT_S`` and sets
    no ``override_timeout_sec``. When set, it overrides unbounded tasks, caps longer task timeouts, preserves shorter
    task timeouts, and bounds the E2B ``sandbox_timeout_secs``."""
    unbounded_task = tmp_path / "unbounded"
    unbounded_task.mkdir()
    (unbounded_task / "task.toml").write_text("", encoding="utf-8")

    long_task = tmp_path / "long"
    long_task.mkdir()
    (long_task / "task.toml").write_text("[agent]\ntimeout_sec = 7200\n", encoding="utf-8")

    short_task = tmp_path / "short"
    short_task.mkdir()
    (short_task / "task.toml").write_text("[agent]\ntimeout_sec = 600\n", encoding="utf-8")

    string_short_task = tmp_path / "string-short"
    string_short_task.mkdir()
    (string_short_task / "task.toml").write_text('[agent]\ntimeout_sec = "600"\n', encoding="utf-8")

    default_tree = TreeHarness("opencode", "openai-chat", {})
    default_agent = default_tree.agent(tmp_path / "default", task_directory=unbounded_task)
    assert "override_timeout_sec" not in default_agent
    assert cast(Mapping[str, object], default_agent["kwargs"])["timeout_s"] == TREE_AGENT_TIMEOUT_S
    default_env = environment_config("e2b", unbounded_task, default_agent)
    assert "sandbox_timeout_secs" not in default_env.get("kwargs", {})

    capped_tree = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: "1800"})
    unbounded_agent = capped_tree.agent(tmp_path / "capped-unbounded", task_directory=unbounded_task)
    assert unbounded_agent["override_timeout_sec"] == 1800.0
    assert cast(Mapping[str, object], unbounded_agent["kwargs"])["timeout_s"] == 1800.0
    bounded_env = environment_config("e2b", unbounded_task, unbounded_agent)
    sandbox_timeout = bounded_env["kwargs"]["sandbox_timeout_secs"]
    assert isinstance(sandbox_timeout, int) and 1800 < sandbox_timeout < 86400

    long_agent = capped_tree.agent(tmp_path / "capped-long", task_directory=long_task)
    assert long_agent["override_timeout_sec"] == 1800.0
    assert cast(Mapping[str, object], long_agent["kwargs"])["timeout_s"] == 1800.0

    short_agent = capped_tree.agent(tmp_path / "capped-short", task_directory=short_task)
    assert short_agent["override_timeout_sec"] == 600.0
    assert cast(Mapping[str, object], short_agent["kwargs"])["timeout_s"] == 600.0

    string_short_agent = capped_tree.agent(tmp_path / "capped-string-short", task_directory=string_short_task)
    assert string_short_agent["override_timeout_sec"] == 600.0
    assert cast(Mapping[str, object], string_short_agent["kwargs"])["timeout_s"] == 600.0

    subsecond_tree = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: "0.5"})
    subsecond_agent = subsecond_tree.agent(tmp_path / "subsecond", task_directory=unbounded_task)
    assert subsecond_agent["override_timeout_sec"] == 0.5
    assert cast(Mapping[str, object], subsecond_agent["kwargs"])["timeout_s"] == 1.0


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["", " ", "0", "-5", "abc", "nan", "inf", "-inf"])
def test_tree_harness_refuses_invalid_agent_timeout_env(raw: str) -> None:
    """``agent_timeout_seconds`` and ``TreeHarness`` reject non-positive, non-finite, or non-numeric values of
    ``REEF_AGENT_TIMEOUT_SECONDS``."""
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_ENV):
        agent_timeout_seconds({AGENT_TIMEOUT_ENV: raw})
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_ENV):
        TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: raw})


@pytest.mark.unit
def test_tree_harness_agent_timeout_multiplier_scales_task_timeout(tmp_path: Path) -> None:
    """``REEF_AGENT_TIMEOUT_MULTIPLIER`` multiplies the task's ``[agent].timeout_sec`` into ``override_timeout_sec``,
    the command timeout and a longer E2B sandbox lifetime; it leaves a task without a limit unbounded, and
    ``REEF_AGENT_TIMEOUT_SECONDS`` caps the scaled limit."""
    unbounded_task = tmp_path / "unbounded"
    unbounded_task.mkdir()
    (unbounded_task / "task.toml").write_text("", encoding="utf-8")
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text("[agent]\ntimeout_sec = 1200\n", encoding="utf-8")

    scaled_tree = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "2.5"})
    scaled = scaled_tree.agent(tmp_path / "scaled", task_directory=task)
    assert scaled["override_timeout_sec"] == 3000.0
    assert cast(Mapping[str, object], scaled["kwargs"])["timeout_s"] == 3000.0
    scaled_lifetime = environment_config("e2b", task, scaled)["kwargs"]["sandbox_timeout_secs"]
    unscaled = {"override_setup_timeout_sec": scaled["override_setup_timeout_sec"]}
    task_lifetime = environment_config("e2b", task, unscaled)["kwargs"]["sandbox_timeout_secs"]
    assert isinstance(scaled_lifetime, int) and isinstance(task_lifetime, int)
    assert scaled_lifetime == task_lifetime + 1800

    unbounded = scaled_tree.agent(tmp_path / "scaled-unbounded", task_directory=unbounded_task)
    assert "override_timeout_sec" not in unbounded
    assert cast(Mapping[str, object], unbounded["kwargs"])["timeout_s"] == TREE_AGENT_TIMEOUT_S

    shorter = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "0.5"})
    assert shorter.agent(tmp_path / "shorter", task_directory=task)["override_timeout_sec"] == 600.0

    capped_tree = TreeHarness(
        "opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "2.5", AGENT_TIMEOUT_ENV: "2000"}
    )
    assert capped_tree.agent(tmp_path / "capped", task_directory=task)["override_timeout_sec"] == 2000.0
    assert (
        capped_tree.agent(tmp_path / "capped-unbounded", task_directory=unbounded_task)["override_timeout_sec"]
        == 2000.0
    )
    loose_cap = TreeHarness(
        "opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "2.5", AGENT_TIMEOUT_ENV: "7200"}
    )
    assert loose_cap.agent(tmp_path / "loose", task_directory=task)["override_timeout_sec"] == 3000.0


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["", " ", "0", "-2", "abc", "nan", "inf"])
def test_tree_harness_refuses_invalid_agent_timeout_multiplier(raw: str) -> None:
    """``agent_timeout_multiplier`` and ``TreeHarness`` reject a ``REEF_AGENT_TIMEOUT_MULTIPLIER`` that is not a
    positive finite number."""
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_MULTIPLIER_ENV):
        agent_timeout_multiplier({AGENT_TIMEOUT_MULTIPLIER_ENV: raw})
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_MULTIPLIER_ENV):
        TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: raw})


@pytest.mark.unit
def test_rollout_worker_applies_agent_timeout_cap_with_task_directory(tmp_path: Path) -> None:
    """``EvaluationRolloutWorker.score`` passes ``task_directory`` into ``TreeHarness.agent`` so
    ``REEF_AGENT_TIMEOUT_SECONDS`` caps the task's timeout and bounds E2B ``sandbox_timeout_secs``."""
    lab = RecordingAgentLab()
    endpoints = TimedTaskEndpoints(tmp_path / "tasks", task_timeout_sec=3600.0)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w", lab=lab)
    capped_rollout = replace(
        rollout(),
        agent=None,
        sandbox="e2b",
        tree=TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: "1200"}),
    )
    with pytest.raises(ReefError, match="recorded"):
        worker.score(capped_rollout, threading.Event(), 1)
    [(recorded_agent, recorded_overrides)] = lab.recorded
    assert recorded_agent["override_timeout_sec"] == 1200.0
    assert cast(Mapping[str, object], recorded_agent["kwargs"])["timeout_s"] == 1200.0
    env_override = cast(Mapping[str, object], recorded_overrides["environment"])
    env_kwargs = cast(Mapping[str, object], env_override["kwargs"])
    task_dir = tmp_path / "tasks" / capped_rollout.task_name
    setup_limit = {"override_setup_timeout_sec": recorded_agent["override_setup_timeout_sec"]}
    uncapped_timeout = environment_config("e2b", task_dir, setup_limit)["kwargs"]["sandbox_timeout_secs"]
    expected_timeout = environment_config("e2b", task_dir, {**setup_limit, "override_timeout_sec": 1200.0})["kwargs"][
        "sandbox_timeout_secs"
    ]
    assert env_kwargs["sandbox_timeout_secs"] == expected_timeout
    assert isinstance(expected_timeout, int) and isinstance(uncapped_timeout, int)
    assert expected_timeout < uncapped_timeout


@pytest.mark.unit
def test_a_worker_without_a_handoff_opens_no_attempt_and_moves_no_sandbox(
    quick_handoffs: None, tmp_path: Path
) -> None:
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


@pytest.mark.unit
def test_a_requested_move_hands_the_attempt_back_unused_and_the_next_attempt_gets_the_count(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    worker = case.worker()
    # A sandbox that no attempt started, such as an interactive session, stays.
    interactive = case.service.start()

    def request_move() -> None:
        case.wait_for_sandboxes(2)
        case.service.moving.set()

    threading.Thread(target=request_move, daemon=True).start()
    assert worker.run_once()
    item = case.item()
    assert item.state == "queued" and case.queue.has_attempts_left(item)
    assert (item.attempt_count, item.stopped_attempt_count, item.metadata[SANDBOX_REQUEUE_COUNT_METADATA]) == (1, 1, 1)
    assert item.metadata.get(SANDBOX_STOP_RECORD_METADATA) is None
    assert (case.lab.cancelled, case.service.sandboxes) == (1, {interactive})

    # The next attempt gets the count. It then ends with no model call, which counts.
    case.service.moving.clear()
    case.finish.set()
    assert worker.run_once()
    item = case.item()
    assert case.service.handoffs == [0, 1] and (item.attempt_count, item.stopped_attempt_count) == (2, 1)


@pytest.mark.unit
def test_the_preparation_of_a_moved_attempt_closes_once_its_sandboxes_are_gone(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    running_at_close: list[tuple[int, set[str]]] = []

    class ClosingPreparer(RolloutPreparer):
        """A test preparer with no state of its own. ``prepare`` gives the queued rollout unchanged. When its block
        closes, for any end, it adds the attempt and the sandboxes that still run to ``running_at_close``."""

        @contextmanager
        def prepare(self, rollout: EvaluationRollout, attempt: int) -> Iterator[PreparedRollout]:
            try:
                yield PreparedRollout(rollout)
            finally:
                running_at_close.append((attempt, set(case.service.sandboxes)))

    def request_move() -> None:
        case.wait_for_sandboxes(1)
        case.service.moving.set()

    worker = case.worker(rollout_preparer=ClosingPreparer())
    threading.Thread(target=request_move, daemon=True).start()
    assert worker.run_once()
    assert running_at_close == [(1, set())] and case.item().stopped_attempt_count == 1
    # The next attempt opens a preparation of its own. Its trial ends without a move, so its sandbox stays.
    case.service.moving.clear()
    case.finish.set()
    assert worker.run_once()
    assert running_at_close == [(1, set()), (2, {"sandbox-2"})]


@pytest.mark.unit
@pytest.mark.parametrize("confirmed", [True, False], ids=["sandboxes-gone", "worker-stops-first"])
@pytest.mark.parametrize("close_error", [RuntimeError("the cleanup failed"), asyncio.CancelledError()])
def test_an_error_of_a_closing_preparation_keeps_the_hand_back_of_a_moved_attempt(
    quick_handoffs: None, tmp_path: Path, confirmed: bool, close_error: BaseException
) -> None:
    case = HandoffCase(tmp_path)
    if not confirmed:
        case.service.stop_answers = [False]
    worker = case.worker(rollout_preparer=RecordingPreparer(close_error=close_error))

    def request_move() -> None:
        case.wait_for_sandboxes(1)
        case.service.moving.set()
        if not confirmed:
            wait_until(lambda: case.service.stops > 0, message="the worker did not try to stop the sandbox")
            worker.rollouts_cancelled.set()

    threading.Thread(target=request_move, daemon=True).start()
    assert worker.run_once()
    item = case.item()
    # The attempt does not count, so the rollout keeps its attempts, and the next owner stops what still runs.
    assert (item.state, item.attempt_count, item.stopped_attempt_count) == ("queued", 1, 1)
    record = item.metadata.get(SANDBOX_STOP_RECORD_METADATA)
    if confirmed:
        assert record is None and item.metadata[SANDBOX_REQUEUE_COUNT_METADATA] == 1
    else:
        assert record == {"service": "service", "sandboxes": ["sandbox-1"]}


@pytest.mark.unit
def test_the_next_owner_stops_the_recorded_sandboxes_before_it_runs_a_trial(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    case.service.stop_answers = [False]
    # The workers share only the queue and the sandbox service, as two processes do.
    preparer = RecordingPreparer()
    first, second = case.worker("first"), case.worker("second", rollout_preparer=preparer)

    def stop_first_worker() -> None:
        case.wait_for_sandboxes(1)
        case.service.moving.set()
        wait_until(lambda: case.service.stops > 0, message="the worker did not try to stop the sandbox")
        first.rollouts_cancelled.set()

    threading.Thread(target=stop_first_worker, daemon=True).start()
    assert first.run_once()
    item = case.item()
    # The stop stayed unknown when the worker stopped: the record stays, and the attempt does not count.
    assert item.state == "queued" and item.stopped_attempt_count == 1
    assert item.metadata[SANDBOX_STOP_RECORD_METADATA] == {"service": "service", "sandboxes": ["sandbox-1"]}
    assert SANDBOX_REQUEUE_COUNT_METADATA not in item.metadata

    case.service.moving.clear()
    with case.service.lock:
        case.service.stop_answers = [False, True]
    assert second.run_once()
    item = case.item()
    assert item.state == "queued" and item.metadata.get(SANDBOX_STOP_RECORD_METADATA) is None
    assert (item.metadata[SANDBOX_REQUEUE_COUNT_METADATA], case.lab.started, case.service.sandboxes) == (1, 1, set())
    assert preparer.events == [], "an attempt that only stops sandboxes opens no preparation"
    case.finish.set()
    assert second.run_once()
    assert (case.lab.started, case.service.handoffs) == (2, [0, 1])


@pytest.mark.unit
def test_a_rollout_cancelled_while_its_stop_is_unknown_is_not_handed_back(
    quick_handoffs: None, tmp_path: Path
) -> None:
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


@pytest.mark.unit
@pytest.mark.parametrize("has_handoff", [False, True])
def test_a_record_that_the_worker_cannot_stop_fails_the_attempt_and_runs_no_trial(
    tmp_path: Path, has_handoff: bool
) -> None:
    # The worker has no handoff, or the handoff of another sandbox service.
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


@pytest.mark.unit
def test_a_trial_that_ends_first_keeps_its_result_and_an_attempt_that_cannot_move_runs_on(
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("event", "error", "stops"),
    # A stale owner leaves the sandboxes to the lease holder; a stopping worker tries once and claims nothing.
    [("lease_lost", WorkLeaseLostError, 0), ("stopped", WorkerStoppedError, 1)],
)
def test_a_stop_whose_outcome_stays_unknown_ends_with_the_lease_or_the_worker(
    event: str, error: type[Exception], stops: int
) -> None:
    service = FakeSandboxService()
    service.stop_answers = [False]
    events = {"lease_lost": threading.Event(), "stopped": threading.Event()}
    events[event].set()
    with pytest.raises(error):
        asyncio.run(stop_sandboxes(FakeSandboxes(service, {"sandbox-1"}), events["lease_lost"], events["stopped"]))
    assert service.stops == stops


@pytest.mark.unit
def test_the_handoff_record_is_a_contract_key_that_only_the_lease_holder_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert {SANDBOX_REQUEUE_COUNT_METADATA, SANDBOX_STOP_RECORD_METADATA} <= set(EVALUATIONS_CONTRACT.metadata)
    case = HandoffCase(tmp_path)
    sandboxes = FakeSandboxes(case.service, {"sandbox-b", "sandbox-a"})
    attempt = MovableAttempt(sandboxes, case.queue, case.held())
    with monkeypatch.context() as storage:
        storage.setattr(case.queue, "write_metadata", Mock(side_effect=OSError("store unavailable")))
        assert not attempt.save_stop_record()
    assert SANDBOX_STOP_RECORD_METADATA not in case.item().metadata
    assert attempt.save_stop_record()
    kept = {"service": "service", "sandboxes": ["sandbox-a", "sandbox-b"]}
    assert case.item().metadata[SANDBOX_STOP_RECORD_METADATA] == kept

    # A cancel ends the lease: the stale claim writes nothing.
    case.queue.cancel(EVALUATIONS_QUEUE, case.rollout.item_id(), "the evaluation was cancelled")
    sandboxes.sandbox_ids = {"sandbox-c"}
    with pytest.raises(WorkLeaseLostError):
        attempt.save_stop_record()
    assert case.item().metadata[SANDBOX_STOP_RECORD_METADATA] == kept


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "response", "cause"),
    [
        (402, {"error": {"message": "no credit"}}, "provider_credit"),
        (401, {"error": {"message": "invalid key"}}, "provider_access"),
        (429, {"error": {"message": "busy"}}, "provider_throttled"),
    ],
)
def test_rollout_calls_name_the_cause_of_a_refusal_that_leaves_no_score(status, response, cause):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    assert calls.refusal_and_cause(trial_failed=True) is None
    calls.call_captured(turn("/v1/chat/completions", status, response))
    calls.close()
    assert calls.refusal_and_cause(trial_failed=False) == (calls.refusal(trial_failed=False), cause)
