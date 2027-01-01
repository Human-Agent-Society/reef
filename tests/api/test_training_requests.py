"""Training on requests alone, the one way a scenario without a recipe trains: each request runs as one job with the
samples that it names, a failed one is skipped, and the queue moves on."""

from __future__ import annotations

import asyncio
import threading
from contextlib import closing
from threading import Event

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.component_trainers import advance_job
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import UNCHANGED, changed_rules, harness_jobs
from tests.support.harness_service import catalog, create_harness_scenario, harness_dispatcher
from tests.support.polling import became_true
from tests.support.records import item_records, memory_records
from tests.support.request_training import give_requests
from tests.support.runtime_stubs import (
    STUB_ROOT,
    RecordingComponent,
    StubFacts,
    StubInferenceRuntime,
    StubTrainingComponent,
    live_objects,
)
from tests.support.serving import wait_for_serving
from tests.support.trajectory_uploads import atif

from reef.artifact.sources import DirectorySource
from reef.control.api.app import create_app
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.request_job_data import RequestInputs
from reef.control.trainers.trainer import Trainer
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.atif import source_record_id
from reef.harness.tree.tree import TreePatch
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.samples import CONSUMED_SAMPLE_PREFIX
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def commit_running_job(trainer):
    """Commit the end of the job whose submission ``trainer`` committed, when one runs: a ``RecordingComponent`` job
    ends in ``submit``, so its end is the trainer's next result."""
    while trainer.job_running:
        ended = advance_job(trainer.jobs)
        assert ended is not None, "the running job has its end to commit"
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))


def train_body(receipt, samples=()):
    """An internal queue payload with already resolved members."""
    body = {"text": receipt, "session": "session-1", "artifact_id": "artifact-1"}
    return {**body, "samples": list(samples)} if samples else body


def request(receipt, samples=()):
    """The request ``receipt`` as the scenario gives it to a trainer."""
    return TrainingRequest.from_json(train_body(receipt, samples), request_id=receipt)


def upload(dispatcher, *ids):
    """Store a trajectory for each of ``ids`` in scenario "s"; ``source_record_id`` gives the ID back."""
    store = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
    metadata = {"kind": "trajectory", "scenarios": {"s": "train"}}
    store.data.create(store.owner, [NewItem(item, atif(item), metadata) for item in ids])


def select_set(dispatcher, name, *ids):
    """Put the uploaded trajectories ``ids`` in the set ``name``; the field of a request that names the set."""
    store = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
    store.data.update(store.owner, list(ids), {"trajectory_sets": [name]})
    return {"sets": [{"name": name}]}


def file_request(dispatcher, receipt, *ids, jobs=None):
    """Queue the request ``receipt`` of scenario "s" through the dispatcher: it names the uploaded trajectories
    ``ids``, and its harness job runs with the settings of ``jobs``. Return its ID."""
    selection = select_set(dispatcher, receipt, *ids) if ids else {}
    parameters = {} if jobs is None else {"parameters": jobs.parameters}
    body = {**train_body(receipt), **selection, **parameters}
    return dispatcher.records.accept_request("s", body, request_id=receipt).id


@pytest.fixture
def open_dispatcher(tmp_path):
    """Open ``harness_dispatcher`` over the test's directory; each dispatcher closes at teardown."""
    opened = []

    def open_one(live):
        dispatcher = harness_dispatcher(tmp_path, live)
        opened.append(dispatcher)
        return dispatcher

    yield open_one
    for dispatcher in reversed(opened):
        dispatcher.close()


def request_trainer(component, records) -> Trainer:
    """A trainer of scenario "s" over ``records`` whose jobs read their request, as a harness trainer's do."""
    return Trainer.build(
        "s",
        records,
        job_loop=JobLoop(component, scenario="s"),
        inputs=RequestInputs(request_text=True),
        root=STUB_ROOT,
    )


def asked(workspace):
    """The request a step answers, ``None`` for an automatic step, and the records of the step's traces."""
    request = workspace.request()
    return (None if request is None else request.text, tuple(trace.record for trace in workspace.traces()))


def job_events(dispatcher):
    """The (request text, job event) of every committed row, oldest first."""
    rows = reversed(
        dispatcher.lifecycle.registry.get_or_create("s").snapshot_queries.snapshot_rows(
            dispatcher.lifecycle.registry.get_or_create("s").commit_number
        )
    )
    return [
        (metrics.get("training_request", {}).get("text"), metrics["training_job"]["event"])
        for row in rows
        if "training_job" in (metrics := row.get("metrics") or {})
    ]


def committed_row(dispatcher, text):
    """The metrics of the step that answered the request ``text``, newest first; a job's submission names the
    request too, and is passed over."""
    for row in dispatcher.lifecycle.registry.get_or_create("s").snapshot_queries.snapshot_rows(
        dispatcher.lifecycle.registry.get_or_create("s").commit_number
    ):
        metrics = row.get("metrics") or {}
        if metrics.get("training_job", {}).get("event") == "submitted":
            continue
        if metrics.get("training_request", {}).get("text") == text:
            return metrics
    return None


def committed_skip(dispatcher, text):
    row = committed_row(dispatcher, text)
    return None if row is None else row.get("skipped")


def last_committed(scenario):
    committed = scenario.commits.commit_status.get("last_training_commit")
    return {} if committed is None else committed.get("metrics") or {}


def raising_method(calls, *, with_traces=False):
    """A method that raises on each request whose text starts with ``poison`` and holds its first attempt open until
    released. It records each request text, with the trace records if ``with_traces``."""
    entered, release = Event(), Event()

    def method(workspace, services):
        text, traces = asked(workspace)
        calls.append((text, traces) if with_traces else text)
        if text.startswith("poison"):
            if len(calls) == 1:
                entered.set()
                release.wait(60)
            raise RuntimeError("poison method")

    return method, entered, release


class FirstJobFails(StubTrainingComponent):
    """Fails the job of the first request and saves one checkpoint for every later job."""

    def train(self, job):
        if job.request_id == "one":
            raise RuntimeError("job failed")
        return super().train(job)


class SubmitRaisesForRequestOne(StubTrainingComponent):
    """Raises from ``submit`` for the job of the request ``one``; ``submit_texts`` lists the request ID of each
    submitted job, the failed one too."""

    def __init__(self, checkpoint_root):
        super().__init__(checkpoint_root)
        self.submit_texts = []

    def submit(self, job):
        self.submit_texts.append(job.request_id)
        if job.request_id == "one":
            raise RuntimeError("submit failed")
        super().submit(job)


def test_the_train_route_needs_no_inference_and_a_retry_does_not_train_twice(tmp_path, open_dispatcher):
    called = Event()
    seen = []

    def method(workspace, services):
        seen.append((workspace.request(), workspace.traces()))
        called.set()

    jobs, live = harness_jobs(tmp_path, method)
    dispatcher = open_dispatcher(live)
    create_harness_scenario(dispatcher, "s")

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            for body in (
                {},
                {"text": ""},
                {"text": "x", "session": "s"},
                {"text": "x", "session": 1, "artifact_id": "r"},
                {"text": "x" * 4001, "session": "s", "artifact_id": "r"},
            ):
                response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
                assert response.status == 400, await response.text()
            assert not called.is_set()
            body = {
                "agent_record_id": "request-1",
                "text": "Prefer tests first",
                "session": "session-1",
                "artifact_id": "artifact-1",
                "parameters": jobs.parameters,
            }
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            answer = await response.json()
            assert (answer["request_id"], answer["agent_record_id"], answer["request_type"]) == (
                "request-1",
                "request-1",
                "train",
            )
            assert await asyncio.to_thread(called.wait, 30)
            assert seen[0][0].text == "Prefer tests first"
            assert seen[0][1] == ()
            assert seen[0][0].id == "request-1"
            retry = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert retry.status == 200
            conflict = await client.post(
                "/reef/train", headers={"x-reef-scenario": "s"}, json={**body, "text": "Different"}
            )
            assert conflict.status == 409

    asyncio.run(run())
    dispatcher.close()
    assert len(seen) == 1


@pytest.mark.parametrize("trains", [False, True], ids=["record-only", "harness"])
def test_an_update_refuses_a_training_mode(tmp_path, open_dispatcher, trains):
    """A scenario has no training mode: an update that names one is refused as any unknown key, and changes nothing."""
    live = harness_jobs(tmp_path, lambda workspace, services: None)[1] if trains else LiveObjects()
    dispatcher = open_dispatcher(live)
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    trainer = scenario.trainer

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            url = "/reef/scenarios/s/update"
            for invalid in (
                {},
                {"training_mode": "auto"},
                {"training_mode": "manual"},
                {"training_mode": "hybrid"},
                {"training_mode": []},
                {"training_mode": "auto", "serving_config": {}},
                {"batch_size": 2},
            ):
                response = await client.post(url, json=invalid)
                assert response.status == 400
            response = await client.post(url, json={"training_mode": "auto"})
            assert "expected artifact_evaluation, activation, serving_config or served" in await response.text()
            response = await client.post("/reef/scenarios/missing/update", json={"training_mode": "manual"})
            assert response.status == 400
            assert not dispatcher.scenarios.has("missing")
            assert dispatcher.lifecycle.registry.get_or_create("s").trainer is trainer
            settings = await (await client.get("/reef/scenarios/s/settings")).json()
            assert "training_mode" not in settings

    asyncio.run(run())


def test_a_step_whose_evaluation_raised_keeps_its_candidate_and_says_where_it_failed(tmp_path, open_dispatcher):
    """The candidate reached its evaluation and the scorer raised: the skip row says the step failed during its
    evaluation, and keeps the candidate's change and the method's notes, so the pages show what was tried."""
    from reef.control.api.pages.artifact import failed_words

    def method(workspace, services):
        workspace.write_tree(workspace.tree().apply(TreePatch(changed_rules("marker rules\n"))))
        workspace.write_output("one rules entry", {"entries": 1})

    def score(task, result):
        raise ValueError("the scorer could not read the rollout")

    jobs, live = harness_jobs(tmp_path, method, score=score)
    dispatcher = open_dispatcher(live)
    create_harness_scenario(dispatcher, "s")
    file_request(dispatcher, "broken scorer", jobs=jobs)
    assert became_true(lambda: committed_skip(dispatcher, "broken scorer") == "request failed")
    row = committed_row(dispatcher, "broken scorer")
    assert row["failed_stage"] == "evaluating"
    assert row["error"] == "ValueError: the scorer could not read the rollout"
    assert row["method_notes"] == {"entries": 1}
    assert row["patch"] == changed_rules("marker rules\n")
    assert failed_words(row).startswith("The step failed during its evaluation")


def test_a_failed_request_is_skipped_with_its_error_and_the_queue_moves_on(tmp_path, open_dispatcher):
    calls = []
    method, entered, release = raising_method(calls)
    jobs, live = harness_jobs(tmp_path, method)
    dispatcher = open_dispatcher(live)
    try:
        create_harness_scenario(dispatcher, "s")
        file_request(dispatcher, "poison", jobs=jobs)
        assert entered.wait(30)
        file_request(dispatcher, "poison again", jobs=jobs)
        file_request(dispatcher, "fine", jobs=jobs)
        file_request(dispatcher, "fine again", jobs=jobs)
        release.set()
        assert became_true(lambda: committed_skip(dispatcher, "fine again") == UNCHANGED)
        # Each skip row consumed its failed request without another method call, and no record arrived meanwhile.
        assert calls == ["poison", "poison again", "fine", "fine again"]
        for failed in ("poison", "poison again"):
            assert committed_skip(dispatcher, failed) == "request failed"
            assert committed_row(dispatcher, failed)["error"] == "RuntimeError: poison method"
        assert committed_skip(dispatcher, "fine") == UNCHANGED
        assert "error" not in committed_row(dispatcher, "fine")
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert current.pending_requests() == 0
        assert current.trainer.job_data.requests.failures == {}
        assert became_true(lambda: current.training_requests.get("poison").final)
    finally:
        release.set()


def test_a_restart_does_not_replay_a_failed_request_and_the_next_one_trains_the_samples_that_waited(
    tmp_path, open_dispatcher
):
    calls = []
    method, entered, release = raising_method(calls, with_traces=True)
    jobs, live = harness_jobs(tmp_path, method)
    dispatcher = open_dispatcher(live)
    try:
        create_harness_scenario(dispatcher, "s")
        file_request(dispatcher, "poison", jobs=jobs)
        assert entered.wait(30)
        # A trajectory arrives while the attempt holds.
        upload(dispatcher, "a")
        release.set()
        assert became_true(lambda: committed_skip(dispatcher, "poison") == "request failed")
        # The skip row took no method call.
        assert calls == [("poison", ())]
        current = dispatcher.lifecycle.registry.get_or_create("s")
        skip = next(
            record
            for record in current.store.history()
            if record.metrics is not None and "training_request" in record.metrics
        )
        # The skip row consumed the request and no sample.
        assert skip.consumed_ids == {"poison"}
        assert current.pending_requests() == 0
        assert current.trainer.job_data.requests.failures == {}
    finally:
        release.set()
    dispatcher.close()

    seen = []

    def method_again(workspace, services):
        seen.append(asked(workspace))

    jobs, live = harness_jobs(tmp_path, method_again)
    restarted = open_dispatcher(live)
    # The failed request's job committed twice: its submission and its end.
    assert restarted.lifecycle.registry.get_or_create("s").commit_number == 2
    # Recovery never replays the request that the skip row named; the next request names the
    # trajectory, which waited.
    file_request(restarted, "after", "a", jobs=jobs)
    assert became_true(lambda: committed_skip(restarted, "after") == UNCHANGED)
    assert seen == [("after", ("a",))]
    loaded = restarted.lifecycle.registry.get_or_create("s")
    assert loaded.commit_number == 4
    assert "poison" not in {request.id for request in loaded.training_requests.queued()}
    assert loaded.pending_requests() == 0


def test_a_logless_scenario_ends_a_failed_requests_job_and_runs_the_next_request(tmp_path):
    calls = []
    entered, release = Event(), Event()

    def method(workspace, services):
        text = workspace.request().text
        calls.append(text)
        if text == "poison":
            raise RuntimeError("poison method")
        entered.set()
        release.wait(60)

    jobs, live = harness_jobs(tmp_path, method)
    dispatcher = harness_dispatcher(tmp_path, live, storage=SQLiteScenarioStorage())
    try:
        scenario = create_harness_scenario(dispatcher, "s")
        assert not scenario.store.durable
        file_request(dispatcher, "poison", jobs=jobs)
        # The failed job's end is the last commit: its submission was the first.
        assert became_true(lambda: scenario.commit_number == 2)
        assert dispatcher.lifecycle.registry.get_or_create("s") is scenario
        skipped = last_committed(scenario)
        assert skipped["skipped"] == "request failed"
        assert skipped["training_request"]["id"] == "poison"
        assert skipped["error"] == "RuntimeError: poison method"
        file_request(dispatcher, "fine", jobs=jobs)
        assert entered.wait(30)
        assert calls == ["poison", "fine"]
        release.set()
        assert became_true(lambda: scenario.commit_number == 4)
        assert last_committed(scenario).get("skipped") == UNCHANGED
        assert scenario.pending_requests() == 0
        assert scenario.trainer.job_data.requests.failures == {}
        assert became_true(lambda: scenario.training_requests.get("poison").final)
    finally:
        release.set()
        dispatcher.close()


def test_a_request_trains_the_samples_that_it_names_and_the_others_wait(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    upload(dispatcher, "a", "b", "c")
    # Stored samples start no job, however many there are.
    assert scenario.next_commit() is None
    assert not scenario.trainer.job_data_ready()

    def finished(count):
        return became_true(lambda: [event for _, event in job_events(dispatcher)].count("finished") == count)

    file_request(dispatcher, "one", "a", "c")
    assert finished(1)
    # The client names a trained sample again, beside one that waited.
    file_request(dispatcher, "two", "b", "a")
    assert finished(2)
    # A retry of a request returns its queue item and does not train again.
    body = {**train_body("one"), "sets": [{"name": "one"}]}
    assert dispatcher.records.accept_request("s", body, request_id="one").final
    assert scenario.next_commit() is None
    assert [
        (job.request_id, sorted(source_record_id(sample) for sample in job.data.read().samples))
        for job in component.submitted
    ] == [("one", ["a", "c"]), ("two", ["a", "b"])]
    # The commit that submits a job consumes the request and the samples that its data holds.
    submitted = [record.consumed_ids for record in scenario.store.history() if record.consumed_ids]
    consumed = {next(iter(ids & {"one", "two"})): ids for ids in submitted}
    for request_id, count in (("one", 2), ("two", 2)):
        samples = [item for item in consumed[request_id] if item.startswith(CONSUMED_SAMPLE_PREFIX)]
        assert len(samples) == count


def test_a_job_trainer_runs_each_request_as_a_job_and_a_failed_job_does_not_stop_the_queue(tmp_path, open_dispatcher):
    component, runtime = FirstJobFails(tmp_path / "checkpoints"), StubInferenceRuntime()
    dispatcher = open_dispatcher(live_objects(component, runtime))
    upload(dispatcher, "a", "b")
    file_request(dispatcher, "one", "a")
    assert became_true(lambda: job_events(dispatcher)[:1] == [("one", "submitted")]), job_events(dispatcher)
    file_request(dispatcher, "two", "b")
    expected = [
        ("one", "submitted"),
        (None, "failed"),
        ("two", "submitted"),
        (None, "checkpoint"),
        (None, "finished"),
    ]
    assert became_true(lambda: job_events(dispatcher) == expected), job_events(dispatcher)
    # Each job trains one request with the samples that it names.
    assert [
        (job.request_id, [source_record_id(sample) for sample in job.data.read().samples])
        for job in component.submitted
    ] == [("one", ["a"]), ("two", ["b"])]
    artifacts = dispatcher.lifecycle.registry.get_or_create("s").snapshot_queries.snapshot_rows(
        dispatcher.lifecycle.registry.get_or_create("s").commit_number
    )
    failed = next(
        row["metrics"] for row in artifacts if row.get("metrics", {}).get("training_job", {}).get("event") == "failed"
    )
    assert failed["training_job"]["error"] == "RuntimeError: job failed"
    # Only the second job saved a checkpoint, and its snapshot now serves.
    wait_for_serving(dispatcher, "s")
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    assert runtime.served == "w2"
    assert (
        scenario.served_artifact_id()
        == scenario.repository.materialize(scenario.repository.require_current_artifact()).artifact_id
    )
    assert (
        scenario.repository.materialize(scenario.repository.require_current_artifact()).local_path / "model.txt"
    ).read_text() == "w2"
    assert scenario.pending_requests() == 0


def test_the_job_of_a_request_lists_the_requests_parameters_and_its_times(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    upload(dispatcher, "a")
    body = {
        "agent_record_id": "train-1",
        "text": "Prefer tests first",
        "session": "session-1",
        "artifact_id": "artifact-1",
        "parameters": {"learning_rate": 0.5},
        **select_set(dispatcher, "demo", "a"),
    }

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            from tests.support.polling import async_wait_for_value

            async def finished_job() -> dict[str, object] | None:
                listing = await (await client.get("/reef/scenarios/s/jobs")).json()
                if listing["jobs"] and listing["jobs"][0]["state"] == "finished":
                    return listing["jobs"][0]
                return None

            return await async_wait_for_value(
                finished_job,
                interval_seconds=0.05,
                message="the training job did not finish",
            )

    job = asyncio.run(run())
    # No recipe gives job parameters, so the job's are the request's.
    assert job["parameters"] == {"learning_rate": 0.5}
    assert job["sources"] == [{"kind": "set", "name": "demo", "count": 1}]
    assert job["request"] == {"id": "train-1", "text": "Prefer tests first", "parameters": {"learning_rate": 0.5}}
    assert (job["sample_count"], job["sample_kind"]) == (1, "trajectory")
    assert job["created_at"] <= job["started_at"] <= job["ended_at"]
    assert job["experiment"] is None


class TextImage(StubTrainingComponent):
    """A component whose facts allow images, and whose jobs name an image that trains on text alone."""

    def check_draft(self, draft):
        return frozenset({"text"})


def test_a_request_with_an_image_fails_during_its_write_and_lists_how_far_it_came(
    tmp_path, open_dispatcher, monkeypatch
):
    monkeypatch.setattr("reef.control.trainers.request_job_data.REQUEST_BATCH_SAMPLES", 1)
    component = TextImage(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    upload(dispatcher, *(f"text-{index}" for index in range(20)))
    picture = atif("picture")
    image = {"type": "image", "source": {"media_type": "image/png", "path": "data:image/png;base64,AAAA"}}
    picture["steps"] = [{**picture["steps"][0], "message": [image]}, *picture["steps"][1:]]
    store = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
    store.data.create(store.owner, [NewItem("picture", picture, {"kind": "trajectory", "scenarios": {"s": "train"}})])
    file_request(dispatcher, "with-image", "picture", *(f"text-{index}" for index in range(20)))
    assert became_true(lambda: committed_skip(dispatcher, "with-image") == "request failed"), job_events(dispatcher)
    file_request(dispatcher, "text-only", "text-0", "text-1")
    assert became_true(lambda: (None, "finished") in job_events(dispatcher)), job_events(dispatcher)

    async def listing():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            return (await (await client.get("/reef/scenarios/s/requests")).json())["requests"]

    failed, trained = asyncio.run(listing())
    assert failed["state"] == "failed" and "'picture' hold ['image']" in failed["error"]
    assert failed["data_progress"]["sample_count"] == 21 and failed["data_progress"]["written_samples"] < 21
    assert trained["state"] == "consumed"
    assert (trained["data_progress"]["written_samples"], trained["data_progress"]["sample_count"]) == (2, 2)
    assert trained["data_progress"]["updated_at"] >= trained["created_at"]
    assert [job.request_id for job in component.submitted] == ["text-only"]


def test_each_job_lists_the_artifact_that_it_started_from(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    upload(dispatcher, "a", "b", "c")
    component_name = scenario.trainers[0].component

    def start():
        return scenario.artifact_status()[component_name]["training_start"]

    creation = start()

    def finished(count):
        return became_true(lambda: [event for _, event in job_events(dispatcher)].count("finished") == count)

    file_request(dispatcher, "one", "a")
    assert finished(1)
    checkpoint = start()
    assert checkpoint != creation
    scenario.artifact_changes.train_from(creation, component_name)
    file_request(dispatcher, "two", "b")
    assert finished(2)
    third_start = start()
    file_request(dispatcher, "three", "c")
    assert finished(3)

    # The first job starts at the creation artifact, the second where train-from set it, the third at the second's
    # checkpoint.
    assert [job.train_from_artifact_id for job in component.submitted] == [creation, creation, third_start]

    async def listing():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            return (await (await client.get("/reef/scenarios/s/jobs")).json())["jobs"]

    assert [job["train_from_artifact_id"] for job in asyncio.run(listing())] == [creation, creation, third_start]


def test_a_job_can_name_its_own_start_when_the_scenario_has_none(tmp_path, open_dispatcher, monkeypatch):
    monkeypatch.setattr(StubFacts, "trains_scenario_models", True)
    monkeypatch.setattr(StubFacts, "default_start_inputs", property(lambda self: {}))
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    upload(dispatcher, "a")
    with pytest.raises(ValueError, match="select a training artifact"):
        file_request(dispatcher, "no-start", "a")
    assert not component.submitted
    source = tmp_path / "weights"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"w1")
    staged = tmp_path / "import"
    staged.mkdir()
    imported = dispatcher.artifacts.import_artifact(
        "s",
        DirectorySource(source, source_version="", link=False),
        None,
        source={"uri": source.as_uri(), "version": ""},
        directory=staged,
    )
    body = {**train_body("one"), **select_set(dispatcher, "one", "a"), "train_from": imported.artifact_id}
    dispatcher.records.accept_request("s", body, request_id="one")
    assert became_true(lambda: any(event == "finished" for _, event in job_events(dispatcher))), job_events(dispatcher)
    assert component.submitted[0].train_from_artifact_id == imported.artifact_id
    assert scenario.artifact_status()["weights"]["training_start"] is None
    assert dispatcher.lifecycle.registry.reload("s").trainer.state["start"] is None


def test_a_request_that_names_train_from_starts_its_job_there_and_leaves_the_training_start(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    upload(dispatcher, "a", "b", "c")
    component_name = scenario.trainers[0].component

    def training_start():
        return scenario.artifact_status()[component_name]["training_start"]

    def finished(count):
        return became_true(lambda: [event for _, event in job_events(dispatcher)].count("finished") == count)

    creation = training_start()
    file_request(dispatcher, "one", "a")
    assert finished(1)
    checkpoint = training_start()
    assert checkpoint != creation

    async def file_with_train_from(receipt, sample_receipt, train_from):
        body = {
            **train_body(receipt),
            **select_set(dispatcher, receipt, sample_receipt),
            "train_from": train_from,
        }
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            return response.status, await response.text()

    status, text = asyncio.run(file_with_train_from("missing", "b", "no-such-artifact"))
    assert status == 400 and "train_from names no artifact of the scenario" in text
    status, text = asyncio.run(file_with_train_from("two", "b", creation))
    assert status == 200, text
    assert finished(2)

    # The job starts from what the component imported of the named artifact, not from the first job's checkpoint.
    first, second = component.submitted
    # The training service imported the artifact for the job's check and again for the job: one start.
    [imported] = set(component.imported)
    assert (second.start, second.train_from_artifact_id) == (str(imported), creation)
    assert second.start != JobLoopState.from_dict(scenario.trainer.state).start
    # Its checkpoint names the start: the training start stays, and the new artifact's parent is the named artifact.
    [record] = [record for record in scenario.store.history() if record.train_from is not None]
    assert (record.train_from, record.checkpoint, record.sets_training_start) == (creation, True, False)
    assert training_start() == checkpoint
    newest = dispatcher.artifacts.list_artifacts("s")[0]
    assert newest["parent_artifact_id"] == creation
    # The next request names no start, so its job continues the training start: the first job's checkpoint.
    file_request(dispatcher, "three", "c")
    assert finished(3)
    third = component.submitted[2]
    assert third.train_from_artifact_id == checkpoint and third.start not in (first.start, second.start)
    assert dispatcher.artifacts.list_artifacts("s")[0]["parent_artifact_id"] == checkpoint


def test_a_request_whose_start_the_component_refuses_fails_and_the_next_request_trains(
    tmp_path, open_dispatcher, monkeypatch
):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    upload(dispatcher, "a", "b")
    creation = scenario.artifact_status()[scenario.trainers[0].component]["training_start"]

    def refuse(artifact_dir):
        raise ValueError("these weights do not load")

    monkeypatch.setattr(component, "import_start", refuse)
    refused = {
        **train_body("one"),
        **select_set(dispatcher, "one", "a"),
        "train_from": creation,
    }
    dispatcher.records.accept_request("s", refused, request_id="one")
    file_request(dispatcher, "two", "b")

    # The refused request ends with a skip row and no job; the request after it trains. The failed step reloads
    # the scenario, so the rows are read once the second job ran.
    assert became_true(lambda: [job.request_id for job in component.submitted] == ["two"])
    assert became_true(lambda: dispatcher.lifecycle.registry.get_or_create("s").pending_requests() == 0)
    skipped = committed_row(dispatcher, "one")
    assert skipped["skipped"] == "request failed" and "these weights do not load" in skipped["error"]


def test_a_running_jobs_step_takes_no_commit_lock(tmp_path, open_dispatcher, monkeypatch):
    """A poll of a running job can wait on the training service, so an activation does not wait for the poll. The
    step ends without the commit lock while the running job leaves no room for the next one."""
    component = SubmitRaisesForRequestOne(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    trainer = scenario.trainers[0].trainer
    polled = threading.Event()

    def poll():
        polled.set()

    monkeypatch.setattr(trainer.jobs, "poll_jobs", poll)
    monkeypatch.setattr(trainer, "job_slot_free", lambda: False)
    with scenario.commits.lock:
        step = threading.Thread(target=scenario.next_commit, daemon=True)
        step.start()
        step.join(30)
        assert polled.is_set() and not step.is_alive(), "the step waited for the commit lock"


def test_recovery_replays_pending_requests_but_not_committed_ones(tmp_path):
    training_requests = ScenarioTrainingRequests(memory_coordination().work_queue, "s")
    data, backend = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(None)), RecordingComponent()
    records = item_records(data, "s")
    first = request_trainer(backend, records)
    training_requests.file(request("committed"))
    give_requests(training_requests, first)
    result = advance_job(first.jobs)
    prepared = first.jobs.prepare_commit(result)
    first.jobs.settle_commit(prepared)
    # Simulate a crash after the commit history landed but before compaction.
    training_requests.file(request("pending"))
    first.close()
    data.close()
    data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(None))
    records = item_records(data, "s")
    recovered = request_trainer(backend, records)
    recovered.restore_consumed_records(prepared.consumed_ids)
    give_requests(training_requests, recovered)
    assert advance_job(recovered.jobs) is not None
    assert [batch.request_id for batch in backend.batches] == ["committed", "pending"]
    recovered.close()
    data.close()


def test_two_queued_requests_train_oldest_first_one_per_step():
    with closing(request_trainer(RecordingComponent(), memory_records("s"))) as trainer:
        job_data = trainer.job_data
        trainer.queue_requests([request("first"), request("second")])
        assert len(job_data.requests.queued) == 2 and trainer.job_data_ready()
        assert trainer.jobs.reserve_job().id == "first" and trainer.jobs.reserve_job().id == "first"
        for request_id in ("first", "second"):
            commit = advance_job(trainer.jobs)
            assert trainer.submitted_request_id == request_id
            prepared = trainer.jobs.prepare_commit(commit)
            assert prepared.consumed_ids == frozenset({request_id})
            trainer.jobs.settle_commit(prepared)
            ended = advance_job(trainer.jobs)
            trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))
        assert not trainer.job_data_ready()


def test_a_trainer_skips_a_failed_request_instead_of_submitting_it_again(tmp_path):
    component = SubmitRaisesForRequestOne(tmp_path / "checkpoints")
    training_requests = ScenarioTrainingRequests(memory_coordination().work_queue, "s")
    with closing(request_trainer(component, memory_records("s"))) as trainer:
        samples = trainer.samples.store
        metadata = {"kind": "trajectory", "scenarios": {"s": "train"}}
        samples.data.create(samples.owner, [NewItem("a", atif("a"), metadata)])
        training_requests.file(request("one", ["a"]))
        give_requests(training_requests, trainer)
        with pytest.raises(RuntimeError, match="submit failed"):
            advance_job(trainer.jobs)
        # What the dispatcher does when a request's step raises.
        assert trainer.fail_pending_request("RuntimeError: submit failed")
        result = advance_job(trainer.jobs)
        assert result.metrics["skipped"] == "request failed"
        assert result.metrics["error"] == "RuntimeError: submit failed"
        prepared = trainer.jobs.prepare_commit(result)
        # The skip consumes the request alone, so the next request can name its sample.
        assert prepared.consumed_ids == frozenset({"one"})
        trainer.jobs.settle_commit(prepared)
        training_requests.file(request("two", ["a"]))
        give_requests(training_requests, trainer)
        assert advance_job(trainer.jobs) is not None
        assert component.submit_texts == ["one", "two"]
        assert [source_record_id(sample) for sample in component.submitted[-1].data.read().samples] == ["a"]


def test_each_harness_job_gets_the_samples_that_its_request_names(tmp_path, open_dispatcher):
    calls = []

    def method(workspace, services):
        calls.append(asked(workspace))

    jobs, live = harness_jobs(tmp_path, method)
    dispatcher = open_dispatcher(live)
    create_harness_scenario(dispatcher, "s")

    def job_rows():
        """Each step's count of traces and whether it answered a request, newest first."""
        rows = catalog(dispatcher.lifecycle.registry.get_or_create("s"))
        return [(metrics["traces"], "training_request" in metrics) for row in rows if (metrics := row.get("metrics"))]

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            upload(dispatcher, "fails-1", "fails-2", "fails-3")
            selection = {"parameters": jobs.parameters, **select_set(dispatcher, "fails1", "fails-1")}
            body = {"agent_record_id": "ask-1", **selection, **train_body("do it")}
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            assert await asyncio.to_thread(became_true, lambda: len(job_rows()) == 1)
            assert calls == [("do it", ("fails-1",))]
            assert job_rows() == [(1, True)]
            selection = {"parameters": jobs.parameters, **select_set(dispatcher, "fails2", "fails-2", "fails-3")}
            body = {"agent_record_id": "ask-2", **selection, **train_body("again")}
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            assert await asyncio.to_thread(became_true, lambda: len(job_rows()) == 2)
            # Newest first: the second request step's row, then the first one's.
            assert job_rows() == [(2, True), (1, True)]
            assert calls[1] == ("again", ("fails-2", "fails-3"))

    asyncio.run(run())


class FirstJobWaits(StubTrainingComponent):
    """Holds the job of the request ``one`` until ``release`` is set."""

    def __init__(self, checkpoint_root):
        super().__init__(checkpoint_root)
        self.started, self.release = Event(), Event()

    def train(self, job):
        if job.request_id == "one":
            self.started.set()
            assert self.release.wait(60)
        return super().train(job)


def test_a_client_cancels_a_queued_request_and_the_job_of_a_request(tmp_path, open_dispatcher):
    component = FirstJobWaits(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    upload(dispatcher, "a", "b", "c")
    file_request(dispatcher, "one", "a")
    assert component.started.wait(30)
    file_request(dispatcher, "two", "b")
    file_request(dispatcher, "three", "c")

    async def cancel(request_id):
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post(f"/reef/scenarios/s/requests/{request_id}/cancel")
            return response.status, await response.json() if response.status == 200 else None

    try:
        # A queued request fails, and has no job.
        assert asyncio.run(cancel("two")) == (200, {"scenario": "s", "request_id": "two", "queued": True, "job": None})
        # The job of a request that a commit consumed is cancelled.
        status, body = asyncio.run(cancel("one"))
        assert (status, body["queued"]) == (200, False)
        assert (body["job"]["state"], body["job"]["error"]) == ("failed", "cancelled by request")
        assert asyncio.run(cancel("missing"))[0] == 404
    finally:
        component.release.set()
    assert became_true(lambda: committed_skip(dispatcher, "two") == "request failed"), job_events(dispatcher)
    assert committed_row(dispatcher, "two")["error"] == "cancelled by request"
    # The queue moves on to the next request, and the cancelled one never got a job.
    assert became_true(lambda: ("three", "submitted") in job_events(dispatcher)), job_events(dispatcher)
    assert became_true(lambda: dispatcher.lifecycle.registry.get_or_create("s").pending_requests() == 0)
    assert became_true(
        lambda: [job.request_id for job in component.submitted] == ["one", "three"]
    ), component.submitted
    # A second cancel changes nothing.
    assert asyncio.run(cancel("two")) == (200, {"scenario": "s", "request_id": "two", "queued": False, "job": None})
