"""Artifact evaluation settings, limits, automatic triggers, and queue error tests."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activation.activations import ACTIVATION_ATTEMPTS
from reef.control.evaluations.activation.automatic import NewArtifact, NewArtifacts
from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    ROLLOUTS_LOST_ERROR,
    STOPPED_ERROR,
    evaluation_stop_reason,
)
from reef.control.workers import work_retention
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import CommitPendingError, InternalError, ServiceUnavailableError
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND, rollout_of
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate
from reef.harness.adapters import get_adapter
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.train.harness_backend.facts import HarnessFacts
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    created,
    evaluating_server,
    finished,
    settings_of,
    taken,
    until,
)
from tests.support.polling import async_wait_for_value, async_wait_until, wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


@pytest.mark.integration
def test_a_runtime_that_serves_only_its_current_artifact_or_a_scenario_with_a_harness_is_refused(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    async def run(dispatcher: Dispatcher, root: Path, message: str, *, harness: bool) -> None:
        evaluations = assemble_evaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, root, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "component": "weights"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and message in await response.text(), await response.text()
            if harness:
                # The harness side is evaluated with a model, not with a harness.
                refused = await client.post(
                    "/reef/scenarios/s/evaluations", headers=AUTH, json={**body, "component": "harness"}
                )
                assert refused.status == 400 and "name its model" in await refused.text()

    current = ArtifactRuntime(any_artifact=False)
    asyncio.run(
        run(
            dispatcher_stack.enter_context(
                dispatcher_for(
                    tmp_path / "current",
                    live=served_weights_live(current),
                )
            ),
            tmp_path / "current",
            "serves only its current",
            harness=False,
        )
    )
    # A deployment that declares weights and a harness: the scenario's recipe trains neither.
    asyncio.run(
        run(
            dispatcher_stack.enter_context(
                dispatcher_for(
                    tmp_path / "harness",
                    live=served_weights_live(ArtifactRuntime(), harness=HarnessFacts(get_adapter("pi"))),
                )
            ),
            tmp_path / "harness",
            "artifacts hold no harness",
            harness=True,
        )
    )


@pytest.mark.integration
def test_a_started_evaluation_service_fails_the_evaluations_whose_rollouts_the_queue_lost(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            request = ArtifactEvaluationRequest(artifact_id, "weights", harness={"name": "terminus-2"})
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id="stale", owner="a-stopped-service", request=request, created_at=time.time()
                )
            # A read changes nothing.
            answer = await (await client.get("/reef/scenarios/s/evaluations/stale", headers=AUTH)).json()
            assert answer["state"] == "running"
            restarted = assemble_evaluations(dispatcher)
            restarted.open()
            try:
                answer = await finished(client, "stale")
            finally:
                restarted.close()
            assert (answer["state"], answer["error"]) == ("failed", STOPPED_ERROR)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("restart", [False, True])
def test_reef_evaluates_each_new_artifact_with_the_scenarios_settings_through_the_queue(
    dispatcher_stack, tmp_path: Path, restart
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    new_artifacts = NewArtifacts()

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}), new_artifacts=new_artifacts)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            settings = {"harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            response = await client.post(
                "/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": settings}
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["artifact_evaluation"]["rollouts_per_task"] == 2
            refused = await client.post(
                "/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": {"model": "served"}}
            )
            assert refused.status == 400 and "configure the harness" in await refused.text()

            # A commit that publishes a checkpoint is a new artifact: Reef adds its rollouts to the evaluations
            # queue, and the evaluation workers run them.
            with dispatcher.lifecycle.access.locked("s") as scenario:
                snapshot = next(
                    row["snapshot"]
                    for row in scenario.artifact_catalog.artifact_rows()
                    if row["artifact_id"] == artifact_id
                )
            commit = CommitRecord(
                scenario="s",
                commit_number=1,
                snapshot=snapshot,
                selection=ArtifactSelection({"weights": artifact_id}),
                checkpoint=True,
                algorithm_state={},
                high_water_sequence=0,
                high_water_offset=0,
            )
            with dispatcher.lifecycle.access.locked("s") as scenario:
                number = scenario.commit_number
                commit = replace(commit, commit_number=number + 1)
                scenario.store.append_commit(expected_commit_number=number, commit=commit)
                [notification] = NewArtifact.published(commit)
                # SQL has committed, but the trainer still has to finish or retry this commit. A catalog
                # cached for the previous commit cannot prove that this component was carried over.
                with pytest.raises(ServiceUnavailableError, match="trainer"):
                    evaluations.automatic.deliver(notification)
                document = scenario.store.states.open(PENDING_EVALUATIONS).state_document(notification.key)
                assert document is not None
                scenario.commits.advance_to(commit)
            if restart:
                # A fresh reader has no process-local notification of this durable commit.
                evaluations.close()
                evaluations.new_artifacts = NewArtifacts()
                evaluations.open()
            else:
                new_artifacts.record_committed(commit)
                new_artifacts.record_committed(replace(commit, checkpoint=False))
            queued = await until(client, lambda listing: len(listing) == 1)
            assert queued[0]["request"]["artifact_id"] == artifact_id
            answer = await finished(client, queued[0]["evaluation_id"])
            rollouts = evaluations.reads.rollouts(queued[0]["evaluation_id"], "s")
            assert [rollout_of(item).repeat for item in rollouts] == [0, 1]
            assert answer["state"] == "finished" and answer["mean_score"] == 1.0
            # A crash after admission but before acknowledgement repeats the same keyed start.
            with dispatcher.lifecycle.access.locked("s") as scenario:
                journal = scenario.store.states.open(PENDING_EVALUATIONS)
                journal.write_state_document(key=notification.key, document=document)
            evaluations.automatic.deliver(notification)
            assert journal.state_document(notification.key) is None
            assert len(await until(client, lambda listing: True)) == 1, "replay created a second evaluation"

            # Without settings, a new artifact is not evaluated.
            off = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": None})
            assert (await off.json())["artifact_evaluation"] is None
            assert evaluations.automatic.evaluate_new(NewArtifact("s", artifact_id, None, "r")) is None

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("resume", [False, True])
def test_an_interrupted_automatic_start_keeps_supersession_until_an_operator_takes_over(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    exercise_interrupted_start(dispatcher, tmp_path, monkeypatch, resume=resume)


@pytest.mark.integration
@settings(deadline=None, max_examples=8)
@given(replay=st.booleans(), resume=st.booleans(), started=st.booleans())
def test_an_automatic_evaluation_recovered_for_an_operator_survives_supersession(replay, resume, started):
    with (
        TemporaryDirectory() as folder,
        dispatcher_for(Path(folder), live=served_weights_live(ArtifactRuntime()), keeps_history=False) as dispatcher,
    ):
        evaluations = assemble_evaluations(dispatcher)

        async def setup():
            # Close the result reader before interrupting the rerun so we control which path recovers it.
            app = create_app(dispatcher, tokens=TOKEN, evaluations=evaluations, close_dispatcher=False)
            async with TestClient(TestServer(app)) as client:
                return await created(client, Path(folder), "add")

        artifact_id = asyncio.run(setup())
        evaluations.configure(
            "s", {"artifact_evaluation": {"harness": {"name": "terminus-2"}, "supersede_older": True}}
        )
        with dispatcher.lifecycle.access.locked("s") as current:
            store = current.store.evaluations
            revision = next(
                row["snapshot"].revision
                for row in current.artifact_catalog.artifact_rows()
                if row["artifact_id"] == artifact_id
            )
        new = NewArtifact("s", artifact_id, "weights", revision)
        evaluation_id = evaluations.automatic.evaluate_new(new).evaluation_id
        queue = evaluations.queue
        item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
        if resume:
            evaluations.cancel("s", evaluation_id)
        else:
            queue.fail(EVALUATIONS_QUEUE, item.id, "w", "failed", retryable=False)
            evaluations.results.settle("s", evaluation_id)

        retry = queue.retry

        def interrupt(*args, **kwargs):
            retry(*args, **kwargs)
            raise OSError("lost retry reply")

        operation = "resume" if resume else "retry"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(queue, "retry", interrupt)
            with pytest.raises(OSError, match="lost retry reply"):
                evaluations.run_again("s", evaluation_id, operation, {"operation_id": "once"})
        if started:
            assert queue.take(EVALUATIONS_QUEUE, "next", [EVALUATION_ROLLOUT_KIND]).id == item.id
        retried = queue.read(EVALUATIONS_QUEUE, item.id)
        # A new publication must leave the operator's pending plan and its current attempt alone.
        assert evaluations.automatic.evaluate_new(new).evaluation_id != evaluation_id
        assert store.read(evaluation_id).state == "running"
        assert queue.read(EVALUATIONS_QUEUE, item.id) == retried
        if replay:
            evaluations.run_again("s", evaluation_id, operation, {"operation_id": "once"})
        else:
            evaluations.results.settle("s", evaluation_id)
        assert store.read(evaluation_id).state == "running"
        assert evaluations.automatic.evaluate_new(new).evaluation_id != evaluation_id
        assert store.read(evaluation_id).state == "running"
        assert queue.read(EVALUATIONS_QUEUE, item.id) == retried


@pytest.mark.integration
@settings(deadline=None, max_examples=4)
@given(terminal=st.booleans(), restarted=st.booleans())
def test_unacknowledged_automatic_work_survives_the_retention_window(terminal, restarted):
    with (
        TemporaryDirectory() as folder,
        dispatcher_for(Path(folder), live=served_weights_live(ArtifactRuntime())) as dispatcher,
        pytest.MonkeyPatch.context() as patch,
    ):
        reason, replacement, pending = exercise_interrupted_start(
            dispatcher, Path(folder), patch, resume=False, terminal=terminal, expired=True, restart=restarted
        )
        assert reason == "cancelled"
        assert replacement == ("failed" if terminal else "queued")
        assert pending is None


def published_again(dispatcher: Dispatcher, artifact_id: str) -> NewArtifact:
    """Commit ``artifact_id`` of scenario ``s`` as the checkpoint of one more training step."""
    with dispatcher.lifecycle.access.locked("s") as current:
        snapshot = next(
            row["snapshot"] for row in current.artifact_catalog.artifact_rows() if row["artifact_id"] == artifact_id
        )
        commit = CommitRecord(
            scenario="s",
            commit_number=current.commit_number + 1,
            snapshot=snapshot,
            selection=ArtifactSelection({"weights": artifact_id}),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=0,
            high_water_offset=0,
        )
        current.store.append_commit(expected_commit_number=current.commit_number, commit=commit)
        current.commits.advance_to(commit)
    [new] = NewArtifact.published(commit)
    return new


#: The automatic evaluation settings that a step of the same name stores.
LABEL_POLICIES: dict[str, dict[str, Any] | None] = {
    "policy a": {"harness": {"name": "terminus-2"}, "labels": {"policy-revision": "a"}},
    "policy b": {"harness": {"name": "terminus-2"}, "labels": {"policy-revision": "b"}},
    "no labels": {"harness": {"name": "terminus-2"}},
    "no policy": None,
}


@pytest.mark.integration
@settings(deadline=None, max_examples=25)
@example(steps=["policy a", "publish", "policy b", "interrupt", "no policy", "restart", "deliver", "rerun", "repeat"])
@example(steps=["policy a", "publish", "interrupt", "rerun", "interrupt"])
@example(steps=["policy a", "publish", "policy b", "publish", "no labels", "publish", "no policy", "publish"])
@given(
    steps=st.lists(
        st.sampled_from([*LABEL_POLICIES, "publish", "interrupt", "deliver", "repeat", "restart", "rerun"]),
        max_size=14,
    )
)
def test_an_automatic_evaluation_keeps_the_labels_of_the_policy_that_its_publication_saw(steps):
    with (
        TemporaryDirectory() as folder,
        dispatcher_for(Path(folder), live=served_weights_live(ArtifactRuntime())) as dispatcher,
    ):
        service = assemble_evaluations(dispatcher)

        async def setup() -> str:
            app = create_app(dispatcher, tokens=TOKEN, evaluations=service, close_dispatcher=False)
            async with TestClient(TestServer(app)) as client:
                return await created(client, Path(folder), "add")

        artifact_id = asyncio.run(setup())
        with dispatcher.lifecycle.access.locked("s") as current:
            store = current.store.evaluations
            journal = current.store.states.open(PENDING_EVALUATIONS)
        policy: dict[str, Any] | None = None
        pending: list[tuple[NewArtifact, str, dict[str, str]]] = []
        delivered: list[tuple[NewArtifact, str, dict[str, str]]] = []
        # The labels of each evaluation, by the commit that published its artifact.
        expected: dict[int | None, dict[str, str]] = {}
        # Each publication that is still pending at the end is delivered.
        for step in [*steps, *["deliver"] * steps.count("publish")]:
            if step in LABEL_POLICIES:
                policy = LABEL_POLICIES[step]
                service.configure("s", {"artifact_evaluation": policy})
            elif step == "publish":
                new = published_again(dispatcher, artifact_id)
                document = journal.state_document(new.key)
                assert (document is None) == (policy is None)
                if document is not None and policy is not None:
                    pending.append((new, document, policy.get("labels", {})))
            elif step == "interrupt" and pending:
                # Control stores the evaluation and stops before it queues the first work. Work that a resume queued
                # needs no second append, so its publication is acknowledged.
                new, document, labels = pending[0]
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(service.queue, "append", Mock(side_effect=OSError("queue interrupted")))
                    try:
                        service.automatic.deliver(new)
                    except OSError:
                        assert journal.state_document(new.key) == document
                    else:
                        assert journal.state_document(new.key) is None
                expected[new.commit_number] = labels
            elif step == "deliver" and pending:
                new, _, labels = pending[0]
                service.automatic.deliver(new)
                expected[new.commit_number] = labels
                delivered.append(pending.pop(0))
            elif step == "repeat" and delivered:
                # Control stopped after the start and before it acknowledged the publication.
                new, document, _ = delivered[-1]
                journal.write_state_document(key=new.key, document=document)
                service.automatic.deliver(new)
            elif step == "restart":
                service = assemble_evaluations(dispatcher)
            elif step == "rerun" and store.active():
                evaluation_id = store.active()[0].evaluation_id
                service.cancel("s", evaluation_id)
                service.run_again("s", evaluation_id, "resume")
            oldest_first = sorted(store.newest(), key=lambda row: row.created_at)
            assert [dict(row.labels) for row in oldest_first] == list(expected.values())


def exercise_interrupted_start(
    dispatcher, tmp_path, monkeypatch, *, resume, terminal=False, expired=False, restart=False
):
    evaluations = assemble_evaluations(dispatcher)

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            evaluations.configure(
                "s", {"artifact_evaluation": {"harness": {"name": "terminus-2"}, "supersede_older": True}}
            )
            with dispatcher.lifecycle.access.locked("s") as scenario:
                store = scenario.store.evaluations
                journal = scenario.store.states.open(PENDING_EVALUATIONS)

            evaluations.automatic.deliver(published_again(dispatcher, artifact_id))
            [older] = store.active()
            store.begin(older.evaluation_id)
            second = published_again(dispatcher, artifact_id)
            document = journal.state_document(second.key)
            assert document is not None

            append = evaluations.queue.append

            def fail_append(work):
                if terminal:
                    append(work)
                raise OSError("queue interrupted")

            with monkeypatch.context() as patch:
                patch.setattr(evaluations.queue, "append", fail_append)
                with pytest.raises(OSError, match="queue interrupted"):
                    evaluations.automatic.deliver(second)
            [interrupted, still_running] = store.active()
            assert still_running.evaluation_id == older.evaluation_id
            assert journal.state_document(second.key) == document
            if terminal:
                store.fail(interrupted.evaluation_id, error="worker failed", finished_at=time.time())
            reader = assemble_evaluations(dispatcher) if restart else evaluations
            if expired:
                reader.results.cleanup.work_retention_seconds = 1e-9
            if restart:
                reader.results.fail_stopped()
            reader.automatic.deliver(second)
            outcome = (
                store.read(older.evaluation_id).stop_reason,
                store.read(interrupted.evaluation_id).state,
                journal.state_document(second.key),
            )
            assert outcome[0] == "cancelled"
            assert outcome[2] is None
            if terminal:
                assert not store.active()
                assert store.read(interrupted.evaluation_id).error == "worker failed"
                assert interrupted.evaluation_id not in reader.automatic.automatic_evaluations.get(
                    ("s", "weights"), ()
                )
                return outcome
            [replayed] = store.active()
            assert replayed.evaluation_id == interrupted.evaluation_id
            assert journal.state_document(second.key) is None
            assert replayed.evaluation_id in reader.automatic.automatic_evaluations["s", "weights"]
            store.begin(replayed.evaluation_id)
            if resume:
                evaluations.cancel("s", replayed.evaluation_id)
                evaluations.run_again("s", replayed.evaluation_id, "resume")
                # A crash before acknowledging the publication must not reclaim this run on restart.
                journal.write_state_document(key=second.key, document=document)
            restarted = assemble_evaluations(dispatcher)
            restarted.automatic.deliver(second)
            restarted.automatic.deliver(published_again(dispatcher, artifact_id))
            previous = store.read(replayed.evaluation_id)
            assert previous.state == ("running" if resume else "failed")
            assert len(store.newest()) == 3

            return outcome

    return asyncio.run(run())


def test_an_activation_that_waits_for_a_commit_is_tried_again_until_the_commit_is_done(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    monkeypatch.setattr("reef.control.evaluations.activation.activations.ACTIVATION_RETRY_SECONDS", 0.05)

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        tries: list[str] = []

        def activate(scenario: str, artifact_id: str, component: str | None) -> None:
            tries.append(artifact_id)
            if len(tries) < 3:
                raise CommitPendingError("a training result waits for its commit")

        monkeypatch.setattr(dispatcher.serving, "activate", activate)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            assert (await finished(client, accepted["evaluation_id"]))["state"] == "finished"
            await async_wait_until(lambda: len(tries) >= 3)
            assert tries == [artifact_id] * 3
            # The activation was done at the third try: no later try follows.
            await asyncio.sleep(0.3)
            assert len(tries) == 3

    asyncio.run(run())


def test_an_activation_that_waits_for_a_commit_does_not_hold_up_the_end_of_another_evaluation(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    # The next try is far away: a reader of the results that waited for it would end no evaluation meanwhile.
    monkeypatch.setattr("reef.control.evaluations.activation.activations.ACTIVATION_RETRY_SECONDS", 60.0)

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        tries: list[str] = []

        def activate(scenario: str, artifact_id: str, component: str | None) -> None:
            tries.append(artifact_id)
            raise CommitPendingError("a training result waits for its commit")

        monkeypatch.setattr(dispatcher.serving, "activate", activate)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            # The first evaluation passes and its activation waits. The second one, below the threshold, still ends.
            ended = []
            for score in (1.0, 0.0):
                accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(score).to_json()})
                ended.append(await finished(client, accepted["evaluation_id"]))
            assert [(answer["state"], answer["mean_score"]) for answer in ended] == [
                ("finished", 1.0),
                ("finished", 0.0),
            ]
            assert ended[0]["evaluation_id"] != ended[1]["evaluation_id"]
            assert tries == [artifact_id]

    asyncio.run(run())


def test_a_waiting_activation_does_not_replace_a_later_activation_of_its_component(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results
    calls: list[str] = []
    waiting = {"a1"}

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        calls.append(artifact_id)
        if artifact_id in waiting:
            waiting.remove(artifact_id)
            raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    older = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    later = ArtifactEvaluationRequest("a2", "weights", harness={"name": "terminus-2"})
    results.activations.activate("s", older)
    assert list(results.activations.due_activations) == [("s", "weights", "a1")]
    results.activations.activate("s", later)
    # The later activation supersedes the waiting one: its entry is gone, and a retry of the older
    # request (as the reader would make from a copy taken before) activates nothing.
    assert results.activations.due_activations == {}
    results.activations.activate("s", older, tries=1, order=1)
    assert calls == ["a1", "a2"]


def test_waiting_activations_of_two_components_of_one_artifact_do_not_replace_each_other(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"}))
    results.activations.activate("s", ArtifactEvaluationRequest("a1", "harness", model="served"))
    assert set(results.activations.due_activations) == {("s", "weights", "a1"), ("s", "harness", "a1")}


def test_a_waiting_activation_is_tried_at_most_the_attempt_limit(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results
    calls: list[str] = []

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        calls.append(artifact_id)
        raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    results.activations.activate("s", request)
    while results.activations.due_activations:
        key, waiting = next(iter(results.activations.due_activations.items()))
        results.activations.due_activations.pop(key)
        results.activations.activate(key[0], waiting[0], tries=waiting[1], order=waiting[3])
    assert len(calls) == ACTIVATION_ATTEMPTS


def test_a_failed_waiting_activation_does_not_stop_the_results_reader(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results

    called: list[tuple[str, str, str | None]] = []

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        called.append((scenario, artifact_id, component))
        raise InternalError("the serving store failed")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    monkeypatch.setattr("reef.control.evaluations.activation.activations.ACTIVATION_RETRY_SECONDS", 0.01)
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    results.activations.retry_later("s", request, tries=1, order=1, commit_number=None)
    results.open()
    try:
        wait_until(lambda: bool(called) and not results.activations.due_activations)
        # The reader took the waiting activation, logged its failure, and goes on reading.
        assert called == [("s", "a1", "weights")]
        assert results.activations.due_activations == {}
        assert results.reader.thread is not None and results.reader.thread.is_alive()
    finally:
        results.close()


@pytest.mark.integration
def test_a_scenario_activation_overrides_the_default_rule_and_applies_again_after_a_restart(
    tmp_path: Path,
) -> None:
    live = served_weights_live(ArtifactRuntime())
    (tmp_path / "initial").mkdir()
    # The in-memory repository keeps its registrations in its factory: a restart reuses it.
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(tmp_path, factory=factory, live=live)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            active = await created(client, tmp_path, "add")
            assert await settings_of(client) == {
                "scenario": "s",
                "artifact_evaluation": None,
                "activation": None,
                "effective_activation": {"module": "always", "config": {}},
                "serving_config": {},
                "effective_serving_config": {"weights": {}},
                "serves": True,
                "served": {"weights": {active: 100}},
                "model": None,
                "start": {"kind": "default", "inputs": {}},
                "job_parameters": {"trajectory": {}, "task": {}},
            }
            rule = {"module": "never", "config": {}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": rule})
            assert response.status == 200, await response.text()
            assert await response.json() == {"scenario": "s", "activation": rule}
            settings = await settings_of(client)
            assert settings["activation"] == rule and settings["effective_activation"] == rule
            assert isinstance(dispatcher.lifecycle.registry.get_loaded("s").activation_rule, NeverActivate)
            # A client that still sends the setting of an earlier Reef gets a refusal, and the rule stays.
            body = {"activation": {"module": "always", "config": {"review_kinds": ["skill"]}}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=body)
            assert response.status == 400
            assert "takes no config, got review_kinds" in await response.text()
            assert (await settings_of(client))["activation"] == rule

    asyncio.run(run())
    dispatcher.close()

    restarted = dispatcher_for(tmp_path, factory=factory, live=live)

    async def after_restart() -> None:
        async with TestClient(TestServer(create_app(restarted, tokens=TOKEN))) as client:
            assert (await settings_of(client))["effective_activation"]["module"] == "never"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, NeverActivate)
            # null follows the default rule again.
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": None})
            assert (await response.json())["activation"] is None
            settings = await settings_of(client)
            assert settings["activation"] is None and settings["effective_activation"]["module"] == "always"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, AlwaysActivate)
            missing = await client.get("/reef/scenarios/other/settings", headers=AUTH)
            assert missing.status == 404

    asyncio.run(after_restart())
    restarted.close()


@pytest.mark.integration
def test_repairing_a_stored_evaluated_rule_stops_the_warning_without_replacing_the_active_artifact(
    dispatcher_stack, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluated = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
    original = dispatcher.lifecycle.create_scenario("s")[0].serving_artifact_id()
    settings = dispatcher.storage.read_settings("s")
    dispatcher.storage.write_settings("s", replace(settings, activation=evaluated))
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        broken = dispatcher.lifecycle.registry.reload("s")
    assert "activates no new artifact" in caplog.text
    assert broken.serving_artifact_id() == original
    assert dispatcher.storage.read_settings("s").activation == evaluated
    dispatcher.storage.write_settings("s", settings)
    caplog.clear()
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        repaired = dispatcher.lifecycle.registry.reload("s")
    assert "activates no new artifact" not in caplog.text
    assert repaired.serving_artifact_id() == original
    assert dispatcher.storage.read_settings("s").activation == settings.activation


@pytest.mark.integration
def test_the_evaluated_activation_needs_artifact_evaluation_in_either_order_and_a_plugin_rule_is_refused(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluated = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
    evaluation = {"harness": {"name": "terminus-2"}}

    async def update(client: TestClient, body: dict[str, Any]) -> tuple[int, str]:
        response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=body)
        return response.status, await response.text()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await created(client, tmp_path, "add")
            status, text = await update(client, {"activation": evaluated})
            assert status == 400 and "set artifact_evaluation" in text
            # The request is refused as a whole: a bad artifact_evaluation stores no activation either.
            status, _ = await update(client, {"activation": {"module": "never"}, "artifact_evaluation": {"x": 1}})
            assert status == 400
            assert (await settings_of(client))["activation"] is None

            # Both in one request, or artifact_evaluation first.
            assert (await update(client, {"activation": evaluated, "artifact_evaluation": evaluation}))[0] == 200
            assert (await update(client, {"activation": None, "artifact_evaluation": None}))[0] == 200
            assert (await update(client, {"artifact_evaluation": evaluation}))[0] == 200
            assert (await update(client, {"activation": evaluated}))[0] == 200
            assert isinstance(dispatcher.lifecycle.registry.get_loaded("s").activation_rule, EvaluatedActivation)

            status, text = await update(client, {"artifact_evaluation": None})
            assert status == 400 and "set artifact_evaluation" in text
            settings = await settings_of(client)
            assert settings["artifact_evaluation"]["harness"]["name"] == "terminus-2"
            assert settings["activation"] == settings["effective_activation"] == evaluated

            # A scenario names built-in rules only: the client does not choose which code the service imports.
            plugin = {"module": "tests.support.activation_rule_plugin:ComponentRule", "config": {"component": "w"}}
            for refused in (plugin, "never", {"module": "evaluated", "config": {}}):
                status, _ = await update(client, {"activation": refused})
                assert status == 400, refused
            assert (await settings_of(client))["activation"] == evaluated

    asyncio.run(run())


@pytest.mark.property
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (CANCELLED_ERROR, "cancelled"),
        ("too many rollouts failed: 7 of 10 ended (70%), over the limit of 50%", "failure_stop"),
        ("too many rollouts failed: 2 unstarted rollouts wait for a resume", "failure_stop"),
        ("activation outcome decided: cannot reach activation threshold", "decided_stop"),
        (STOPPED_ERROR, "service_stopped"),
        (ROLLOUTS_LOST_ERROR, "rollouts_lost"),
        ("the candidate did not load", None),
    ],
)
def test_the_stored_reason_says_why_an_evaluation_stopped_and_an_older_one_reads_it_from_its_error(error, reason):
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    # An evaluation that an older Reef failed has no stored reason: the reason comes from its error text.
    older = StoredEvaluation("e1", "service-a", request, "failed", 10.0, 12.0, error=error)
    assert evaluation_stop_reason(older) == reason
    # The stored reason decides, whatever the text says: an edited message does not change what a retry does.
    from reef.storage.scenario.evaluations import EVALUATION_STOP_REASONS

    for stored_reason in EVALUATION_STOP_REASONS:
        assert evaluation_stop_reason(replace(older, stop_reason=stored_reason)) == stored_reason
        reworded = replace(older, error="a new wording", stop_reason=stored_reason)
        assert evaluation_stop_reason(reworded) == stored_reason
    assert evaluation_stop_reason(replace(older, error="a new wording")) is None
    # An evaluation that has not failed has no reason.
    running = StoredEvaluation("e1", "service-a", request, "running", 10.0)
    assert evaluation_stop_reason(running) is None
    for invalid in EVALUATION_STOP_REASONS:
        with pytest.raises(ValueError, match="only when it failed"):
            replace(running, stop_reason=invalid)


@pytest.mark.integration
@pytest.mark.parametrize("override", [None, {"replicas": 4}])
def test_evaluation_candidate_config_survives_withdrawal_without_changing_live_settings(
    dispatcher_stack, tmp_path, monkeypatch, override
):
    runtime = ArtifactRuntime()

    def check(fields):
        if set(fields) - {"replicas"}:
            raise ValueError("unknown engine field")
        return dict(fields)

    monkeypatch.setattr(runtime, "serving_config", check)

    def evaluation_model(artifact, *, serving_config):
        return PolicyModel(f"candidate-{serving_config['replicas']}")

    received = []

    def request_payload(payload, *, serving_config):
        received.append(dict(serving_config))
        return dict(payload)

    monkeypatch.setattr(runtime, "evaluation_model", evaluation_model)
    monkeypatch.setattr(runtime.handler, "request_payload", request_payload)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            dispatcher.settings.change_settings("s", {"serving_config": {"weights": {"replicas": 2}}})
            dispatcher.serving.set_served("s", {})
            routes = dispatcher.coordination.served_models
            assert routes.read_serving_config("s") == {}
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
                "start_id": "snapshot",
            }
            if override is not None:
                body["serving_config"] = override
            path = "/reef/scenarios/s/evaluations"
            response = await client.post(path, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            dispatcher.settings.change_settings("s", {"serving_config": {"weights": {"replicas": 3}}})
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            expected = override or {"replicas": 2}
            assert runtime.serve_configs == [expected] * 2
            assert received == [expected] * 2
            assert answer["policy_evaluation"]["model"]["name"] == f"candidate-{expected['replicas']}"
            assert runtime.evaluations == [("s", accepted["evaluation_id"])] * 2
            assert routes.read_scenario("s") == {}
            assert routes.read_serving_config("s") == {}
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.served_serving_config() == {"replicas": 3}
            changed = {**body, "serving_config": {"replicas": 5}}
            assert (await client.post(path, headers=AUTH, json=changed)).status == 409
            for invalid in [None, [], {"unknown": 3}]:
                bad = {**body, "start_id": "refused", "serving_config": invalid}
                assert (await client.post(path, headers=AUTH, json=bad)).status == 400

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("keyed", [False, True])
def test_dedicated_evaluation_admits_no_rollouts_until_its_one_server_is_ready(
    dispatcher_stack, tmp_path, monkeypatch, keyed
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    entered, ready = threading.Event(), threading.Event()
    serve = runtime.serve_artifact

    def start(*args, **kwargs):
        entered.set()
        assert ready.wait(60)
        return serve(*args, **kwargs)

    monkeypatch.setattr(runtime, "serve_artifact", start)

    async def run():
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "serving_config": {"dedicated_evaluation": True},
                "rollouts_per_task": 4,
                "max_concurrent_rollouts": 2,
            }
            route = "/reef/scenarios/s/evaluations"
            if keyed:
                body["start_id"] = "dedicated"
            try:
                response = await client.post(route, headers=AUTH, json=body)
                assert response.status == 202, await response.text()
                evaluation_id = (await response.json())["evaluation_id"]
                assert await asyncio.to_thread(entered.wait, 30)
                if keyed:
                    replay = await client.post(route, headers=AUTH, json=body)
                    assert (await replay.json())["evaluation_id"] == evaluation_id
                assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)
                pending = await (await client.get(f"{route}/{evaluation_id}", headers=AUTH)).json()
                assert pending["progress"]["running"] == 0
            finally:
                ready.set()
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["mean_score"] == 1.0
            assert runtime.served == [artifact_id]
            assert runtime.handler.artifact_ids == [artifact_id] * 4

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("sandbox", ["docker", "e2b"])
def test_a_dedicated_start_survives_control_restart_and_cannot_admit_after_cancellation(
    dispatcher_stack, tmp_path, monkeypatch, sandbox
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    entered = [threading.Event() for _ in range(3)]
    ready = [threading.Event() for _ in entered]
    serve = runtime.serve_artifact
    attempts = iter(range(len(entered)))

    def start(*args, **kwargs):
        index = next(attempts)
        entered[index].set()
        assert ready[index].wait(60)
        return serve(*args, **kwargs)

    monkeypatch.setattr(runtime, "serve_artifact", start)

    async def run():
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": sandbox,
                "serving_config": {"dedicated_evaluation": True},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
                "start_id": "preparation",
            }
            try:
                evaluation_id = evaluations.start("s", body).evaluation_id
                assert await asyncio.to_thread(entered[0].wait, 30)
                evaluations.cancel("s", evaluation_id)
                assert evaluations.reads.preparation(evaluation_id).cancelled
                # Replay a cancellation interrupted between its terminal write and its progress write.
                evaluations.results.close()
                with dispatcher.lifecycle.access.locked("s") as current:
                    store = current.store.evaluations
                    previous = store.read(evaluation_id)
                    store.reopen(evaluation_id)
                    store.fail(evaluation_id, error=previous.error, finished_at=time.time(), stop_reason="cancelled")
                    assert store.ended_progress([evaluation_id]) == {}
                evaluations.results.settle("s", evaluation_id)
                with dispatcher.lifecycle.access.locked("s") as current:
                    progress = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1]
                    assert (progress["total"], progress["ended"]) == (2, 0)
                evaluations.results.open()
                evaluations.run_again("s", evaluation_id, "resume")
                # The old attempt returns after resume. Its answer cannot release the new attempt.
                ready[0].set()
                assert await asyncio.to_thread(entered[1].wait, 30)
                evaluations.results.close()
                evaluations.results.schedule.due.clear()
                evaluations.results.open()
                evaluations.results.settle("s", evaluation_id)
                assert not queue.items(EVALUATIONS_QUEUE)
                ready[1].set()
                if sandbox == "e2b":
                    template = await taken(queue, kind=TASK_TEMPLATE_KIND)
                    assert not queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)
                    queue.finish(EVALUATIONS_QUEUE, template.id, "w", {})
                first = await taken(queue)
                assert len(queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)) == 1
                # The endpoint is still needed even after its own queue retention window.
                with monkeypatch.context() as patched:
                    patched.setattr(work_retention, "time", SimpleNamespace(time=lambda: time.time() + 1000000))
                    # Only the sweep sees the later time: the serving worker would find its lease expired.
                    sweeping = threading.get_ident()
                    patched.setattr(
                        queue.database,
                        "current_time",
                        lambda: time.time() + (1000000 if threading.get_ident() == sweeping else 0),
                    )
                    dispatcher.lifecycle.sweeper.sweep()
                assert evaluations.reads.preparation(evaluation_id).state == "finished"
                evaluations.cancel("s", evaluation_id)
                evaluations.run_again("s", evaluation_id, "resume")
                assert await asyncio.to_thread(entered[2].wait, 30)
                assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]) is None
                ready[2].set()
                resumed = await taken(queue)
                assert resumed.id == first.id and resumed.attempt_count == first.attempt_count + 1
            finally:
                for event in ready:
                    event.set()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("queue_ahead_seconds", [-3600.0, 0.0, 3600.0])
def test_dedicated_start_failure_ends_the_evaluation_without_failing_any_rollout(
    dispatcher_stack, tmp_path, monkeypatch, queue_ahead_seconds
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    runtime.serve_error = "server refused the weights"
    # The queue's clock can differ from the clock of this process, which gives an evaluation its start and end. It is set
    # before the workers start, so that no lease sees it change.
    monkeypatch.setattr(SQLiteCoordinationDatabase, "current_time", lambda self: time.time() + queue_ahead_seconds)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))

    async def run():
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "serving_config": {"dedicated_evaluation": True},
            }
            evaluation_id = evaluations.start("s", body).evaluation_id
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "failed" and "server refused the weights" in answer["error"]
            assert answer["progress"]["failed"] == 0
            assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE)
            # Restart with a terminal server failure and no progress row for this end.
            evaluations.results.close()
            with dispatcher.lifecycle.access.locked("s") as current:
                store = current.store.evaluations
                store.reopen(evaluation_id)
                failed = store.fail(evaluation_id, error=answer["error"], finished_at=time.time())
                assert store.ended_progress([evaluation_id]) == {}
            evaluations.results.open()

            async def recovered_progress() -> dict[str, tuple[float, dict[str, Any]]] | None:
                with dispatcher.lifecycle.access.locked("s") as current:
                    return current.store.evaluations.ended_progress([evaluation_id]) or None

            recovered = await async_wait_for_value(recovered_progress)
            assert recovered[evaluation_id][0] == failed.finished_at
            assert recovered[evaluation_id][1]["failed"] == 0
            runtime.serve_error = None
            evaluations.run_again("s", evaluation_id, "resume")
            assert (await finished(client, evaluation_id))["state"] == "finished"

    asyncio.run(run())


@pytest.mark.integration
def test_partial_append_many_failure_cancels_already_queued_rollouts(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    real_append_many = queue.append_many

    def fail_after_first(works, *, now=None):
        real_append_many(works[:1], now=now)
        raise RuntimeError("second append failed")

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            monkeypatch.setattr(queue, "append_many", fail_after_first)
            response = await client.post(
                "/reef/scenarios/s/evaluations",
                headers=AUTH,
                json={"artifact_id": artifact_id, "harness": {"name": "terminus-2"}},
            )
            assert response.status == 500
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(items) == 1
            assert items[0].state == "failed" and items[0].cancelled

    asyncio.run(run())
