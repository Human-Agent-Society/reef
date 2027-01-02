"""Artifact evaluation settings, limits, automatic triggers, and queue error tests."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activation.automatic import NewArtifact, NewArtifacts
from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    ROLLOUTS_LOST_ERROR,
    STOPPED_ERROR,
    evaluation_stop_reason,
)
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ServiceUnavailableError
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, rollout_of
from reef.harness.adapters import get_adapter
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.train.harness_backend.facts import HarnessFacts
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    created,
    evaluating_server,
    finished,
    until,
)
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
                assert interrupted.evaluation_id not in reader.automatic.ownership.running.get(("s", "weights"), ())
                return outcome
            [replayed] = store.active()
            assert replayed.evaluation_id == interrupted.evaluation_id
            assert journal.state_document(second.key) is None
            assert replayed.evaluation_id in reader.automatic.ownership.running["s", "weights"]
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
