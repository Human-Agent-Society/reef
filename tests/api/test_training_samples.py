"""The sample listing, the next automatic job, and requests that name the samples that they train."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.trajectory_uploads import (
    DATA,
    HEADERS,
    TOKEN,
    UploadJobData,
    UploadRecipe,
    dispatcher_for,
    upload_trajectories,
)

from reef.control.api.app import create_app
from reef.control.trainers import pipeline_job_data
from reef.core.work.queue import WorkItem
from reef.core.work.samples import (
    RECORD_SELECTION_KIND,
    RECORD_SELECTION_KIND_CONTRACT,
    SAMPLES_QUEUE,
    RecordSelection,
)
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.coordination.work_queue import WorkQueue
from reef.train.jobs.base import Jobs

AUTH = {"Authorization": HEADERS["Authorization"]}
#: The seconds until the test's own selections are due: no samples worker takes them while the test runs.
IDLE_SECONDS = 3600.0


def add_idle_selection(queue: WorkQueue, name: str, component: str, scenario: str = "s") -> WorkItem:
    """Add the record selection ``name`` of ``component`` that no samples worker takes: it is due in
    ``IDLE_SECONDS``. Wait first until the selections that control asked for are final, so that ``take_idle``
    takes this one."""
    deadline = time.monotonic() + 20
    while any(not item.final and item.available_at < time.time() + 60 for item in queue.items(SAMPLES_QUEUE)):
        assert time.monotonic() < deadline, "control's selections did not end"
        time.sleep(0.01)
    work = RECORD_SELECTION_KIND_CONTRACT.new_work(
        SAMPLES_QUEUE,
        name,
        scenario,
        RECORD_SELECTION_KIND,
        RecordSelection(scenario, component),
        available_at=time.time() + IDLE_SECONDS,
    )
    return queue.append(work)


def take_idle(queue: WorkQueue) -> WorkItem | None:
    """Take the oldest selection of ``add_idle_selection`` as the worker ``w``, as if its time had come."""
    return queue.take(SAMPLES_QUEUE, "w", [RECORD_SELECTION_KIND], now=time.time() + 2 * IDLE_SECONDS)


def ids(listing: dict) -> list[str]:
    return [sample["sample_id"] for sample in listing["samples"]]


def train_body(record_id: str, *samples: str) -> dict:
    body = {"agent_record_id": record_id, "text": "train these", "session": "session-1", "artifact_id": "artifact-1"}
    return {**body, "samples": list(samples)} if samples else body


def test_a_client_lists_the_samples_and_a_request_trains_the_ones_that_it_names(tmp_path):
    recipe = UploadRecipe()
    dispatcher = dispatcher_for(tmp_path, recipe)
    train = {"x-reef-scenario": "s", **AUTH}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            response = await upload_trajectories(client, HEADERS, "t1")
            assert response.status == 201, await response.text()
            listing = await (await client.get("/reef/scenarios/s/samples", headers=AUTH)).json()
            assert [(sample["sample_id"], sample["kind"], sample["component"]) for sample in listing["samples"]] == [
                ("t1", "trajectory", None)
            ]
            assert listing["next"] is None
            next_job = await (await client.get("/reef/scenarios/s/next-job", headers=AUTH)).json()
            assert (next_job["training_mode"], ids(next_job)) == ("auto", ["t1"])

            # The pipeline's own switch, as a mount of the recipe in manual gives the new instance.
            with dispatcher.lifecycle.registry.lock_for("s"):
                dispatcher.lifecycle.registry.get("s").trainer.set_training_mode("manual")
            await upload_trajectories(client, HEADERS, "t2", "t3")
            for body in (
                train_body("r0", "t1"),
                {**train_body("r0"), "sample_ids": ["t1"]},
                {**train_body("r0"), "samples": []},
                train_body("r0"),
                {**train_body("r0"), "samples": ["t1", "t1"]},
            ):
                refused = await client.post("/reef/train", headers=train, json=body)
                assert refused.status == 400, await refused.text()

            for name, selected in (("one", ["t1", "t3"]), ("again", ["t1"])):
                patch = {"ids": selected, "patch": {"trajectory_sets": [name, "one"] if name == "again" else [name]}}
                assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=patch)).status == 200
            for key in ("samples", "sample_ids", "sources"):
                for ids_field in ([], ["t1"]):
                    bad = {**train_body("invalid"), key: ids_field, "sets": [{"name": "one"}]}
                    assert (await client.post("/reef/train", headers=train, json=bad)).status == 400
            # The job trains the set in store order. The other sample waits.
            trained = await client.post(
                "/reef/train", headers=train, json={**train_body("r1"), "sets": [{"name": "one"}]}
            )
            assert trained.status == 200, await trained.text()
            async with asyncio.timeout(20):
                while not recipe.batches:
                    await asyncio.sleep(0.01)
            assert [sample.trajectory["session_id"] for sample in recipe.batches[0].samples] == ["t1", "t3"]
            async with asyncio.timeout(20):
                while True:
                    listing = await (await client.get("/reef/scenarios/s/samples", headers=AUTH)).json()
                    counts = {sample["sample_id"]: sample["train_counts"] for sample in listing["samples"]}
                    if counts["t1"]:
                        break
                    await asyncio.sleep(0.01)
            assert counts == {"t1": {"": 1}, "t2": {}, "t3": {"": 1}}
            # A trained sample can train again.
            again = await client.post(
                "/reef/train", headers=train, json={**train_body("r2"), "sets": [{"name": "again"}]}
            )
            assert again.status == 200, await again.text()
            async with asyncio.timeout(20):
                while len(recipe.batches) < 2:
                    await asyncio.sleep(0.01)
            assert [sample.trajectory["session_id"] for sample in recipe.batches[1].samples] == ["t1"]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_request_trains_the_trajectories_of_the_sets_that_it_names(tmp_path):
    recipe = UploadRecipe(training_mode="manual")
    dispatcher = dispatcher_for(tmp_path, recipe)
    train = {"x-reef-scenario": "s", **AUTH}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            await upload_trajectories(client, HEADERS, "t1", "t2", "t3", "t4")
            named = {"ids": ["t1", "t3"], "patch": {"trajectory_sets": ["day-1"]}}
            assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=named)).status == 200

            unused = [{"name": "day-1", "scenario": "other"}]
            for sets in ([{"name": "day-9"}], unused, [{"name": "day-1"}, {"name": "day-1"}], [{}], [], "day-1"):
                refused = await client.post("/reef/train", headers=train, json={**train_body("r0"), "sets": sets})
                assert refused.status == 400, sets

            # Overlapping sets count a shared member only once in the job.
            more = {"ids": ["t1", "t4"], "patch": {"trajectory_sets": ["day-2"]}}
            assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=more)).status == 200
            both = {"ids": ["t1"], "patch": {"trajectory_sets": ["day-1", "day-2"]}}
            assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=both)).status == 200
            body = {**train_body("r1"), "sets": [{"name": "day-1"}, {"name": "day-2"}]}
            trained = await client.post("/reef/train", headers=train, json=body)
            assert trained.status == 200, await trained.text()
            # A resend keeps the samples of the first send, also after the set changed.
            joined = {"ids": ["t2"], "patch": {"trajectory_sets": ["day-1"]}}
            assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=joined)).status == 200
            again = await client.post("/reef/train", headers=train, json=body)
            assert (again.status, (await again.json())["agent_record_id"]) == (200, "r1")
            other = {**body, "sets": [{"name": "day-2"}]}
            assert (await client.post("/reef/train", headers=train, json=other)).status == 409
            async with asyncio.timeout(20):
                while not recipe.batches:
                    await asyncio.sleep(0.01)
            assert [sample.trajectory["session_id"] for sample in recipe.batches[0].samples] == ["t1", "t3", "t4"]

            # The request listing shows each request with its state; a cancelled one keeps its error.
            waiting = await client.post(
                "/reef/train", headers=train, json={**train_body("r2"), "sets": [{"name": "day-1"}]}
            )
            assert waiting.status == 200, await waiting.text()
            cancelled = await client.post("/reef/scenarios/s/requests/r2/cancel", headers=AUTH, json={})
            assert cancelled.status == 200, await cancelled.text()
            listing = await (await client.get("/reef/scenarios/s/requests", headers=AUTH)).json()
            first, second = listing["requests"]
            assert (first["id"], first["sample_count"], first["state"] in ("queued", "consumed")) == ("r1", 3, True)
            assert first["sources"] == [
                {"kind": "set", "name": "day-1", "count": 2},
                {"kind": "set", "name": "day-2", "count": 2},
            ]
            changed = {**body, "sets": [{"name": "another"}]}
            assert (await client.post("/reef/train", headers=train, json=changed)).status == 409
            assert second["sources"] == [{"kind": "set", "name": "day-1", "count": 3}]
            assert (second["id"], second["state"], second["error"]) == ("r2", "failed", "cancelled by request")
            assert (await client.get("/reef/scenarios/missing/requests", headers=AUTH)).status == 404

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.parametrize("batches", [False, True])
def test_a_repeated_set_trains_several_times_in_one_job(tmp_path, monkeypatch, batches):
    monkeypatch.setattr(Jobs, "builds_job_data_in_batches", batches)
    # One entry for each batch, so the copies of the set span several batches.
    monkeypatch.setattr(pipeline_job_data, "REQUEST_BATCH_SAMPLES", 1)
    recipe = UploadRecipe(training_mode="manual")
    dispatcher = dispatcher_for(tmp_path, recipe)
    train = {"x-reef-scenario": "s", **AUTH}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            await upload_trajectories(client, HEADERS, "t1", "t2", "t3")
            for name, selected in (("short", ["t1", "t2"]), ("long", ["t3"])):
                patch = {"ids": selected, "patch": {"trajectory_sets": [name]}}
                assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=patch)).status == 200
            body = {**train_body("r1"), "sets": [{"name": "short", "repeat": 3}, {"name": "long"}]}
            trained = await client.post("/reef/train", headers=train, json=body)
            assert trained.status == 200, await trained.text()
            async with asyncio.timeout(20):
                while not recipe.batches:
                    await asyncio.sleep(0.01)
            names = [sample.trajectory["session_id"] for sample in recipe.batches[0].samples]
            assert names == ["t1", "t2", "t3", "t1", "t2", "t1", "t2"]
            # A fraction above 1 trains a share of the set one time more.
            half = {**train_body("r2"), "sets": [{"name": "short", "repeat": 1.5}]}
            assert (await client.post("/reef/train", headers=train, json=half)).status == 200
            async with asyncio.timeout(20):
                while len(recipe.batches) < 2:
                    await asyncio.sleep(0.01)
            names = [sample.trajectory["session_id"] for sample in recipe.batches[1].samples]
            assert names[:2] == ["t1", "t2"]
            assert len(names) == 3
            async with asyncio.timeout(20):
                while True:
                    listing = await (await client.get("/reef/scenarios/s/samples", headers=AUTH)).json()
                    counts = {sample["sample_id"]: sample["train_counts"] for sample in listing["samples"]}
                    if counts["t1"] == {"": 2}:
                        break
                    await asyncio.sleep(0.01)
            # One job counts once, however often it trains the trajectory.
            assert counts == {"t1": {"": 2}, "t2": {"": 2}, "t3": {"": 1}}
            requests = await (await client.get("/reef/scenarios/s/requests", headers=AUTH)).json()
            assert requests["requests"][0]["sources"] == [
                {"kind": "set", "name": "short", "repeat": 3, "count": 2},
                {"kind": "set", "name": "long", "count": 1},
            ]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_the_copies_of_a_repeated_set_count_toward_the_limit_of_a_job(tmp_path):
    class LimitedJobData(UploadJobData):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.max_job_samples = 4

    dispatcher = dispatcher_for(tmp_path, UploadRecipe(training_mode="manual", batch_stage=LimitedJobData))
    train = {"x-reef-scenario": "s", **AUTH}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            await upload_trajectories(client, HEADERS, "t1")
            patch = {"ids": ["t1"], "patch": {"trajectory_sets": ["short"]}}
            assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=patch)).status == 200
            for record_id, repeat, status in (("r1", 5, 400), ("r2", 4, 200)):
                body = {**train_body(record_id), "sets": [{"name": "short", "repeat": repeat}]}
                answer = await client.post("/reef/train", headers=train, json=body)
                assert answer.status == status, await answer.text()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_listing_pages_through_the_store(tmp_path):
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            await upload_trajectories(client, HEADERS, "t1", "t2", "t3")
            first = await (await client.get("/reef/scenarios/s/samples?limit=2", headers=AUTH)).json()
            assert ids(first) == ["t1", "t2"] and first["next"] is not None
            rest = await (await client.get(f"/reef/scenarios/s/samples?after={first['next']}", headers=AUTH)).json()
            assert ids(rest) == ["t3"] and rest["next"] is None
            bad = await client.get("/reef/scenarios/s/samples?limit=0", headers=AUTH)
            assert bad.status == 400

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_sample_processing_reads_retained_tasks_and_rejects_cross_scenario_details(dispatcher_stack, tmp_path):
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, UploadRecipe()))

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            scenario = dispatcher.lifecycle.registry.get("s")
            [trainer] = scenario.trainers
            # The tasks remain in the queue, without a worker racing these reads.
            queue = dispatcher.coordination.work_queue
            first = add_idle_selection(queue, "first", trainer.component)
            add_idle_selection(queue, "last", trainer.component)
            add_idle_selection(queue, "foreign", "weights", scenario="other")
            queue.cancel("samples", first.id, "test failure")
            path = "/reef/scenarios/s/sample-processing"
            response = await client.get(path + "?limit=1", headers=AUTH)
            assert response.status == 200, await response.text()
            listing = await response.json()
            assert listing["tasks"][0]["id"] == "last"
            assert listing["counts"]["failed"] == 1
            assert listing["records_waiting"] is None, "no task says what a trainer read"
            assert listing["retention_seconds"] == 604800
            next_page = await (await client.get(path + f"?before={listing['next']}&limit=1", headers=AUTH)).json()
            assert next_page["tasks"][0]["id"] == "first"
            assert next_page["tasks"][0]["samples_created"] is None
            assert (await client.get(path + "/foreign", headers=AUTH)).status == 404
            assert (await client.get(path + "/missing", headers=AUTH)).status == 404
            assert (await client.get(path + "/first", headers=AUTH)).status == 200
            for query in ("limit=0", "before=0", "state=bad", "limit=x"):
                assert (await client.get(path + "?" + query, headers=AUTH)).status == 400
            assert (await client.get(path)).status == 401

            # The backlog is the records after the last one that the trainer read.
            inferences = [
                AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, payload={}) for _ in range(4)
            ]
            records = scenario.store.records
            records.append_many(inferences[:2])
            first_read, last_read = (sequence for sequence, _ in records.replay_page("s"))
            assert take_idle(queue).id == "last"
            result = {"changed": True, "background": False, "record_sequences": [first_read, last_read]}
            queue.finish(SAMPLES_QUEUE, "last", "w", result)
            assert (await (await client.get(path, headers=AUTH)).json())["records_waiting"] == 0
            records.append_many(inferences[2:])
            assert (await (await client.get(path, headers=AUTH)).json())["records_waiting"] == 2

    asyncio.run(run())


def test_sample_processing_folds_tasks_that_changed_nothing_and_shows_triggers_and_progress(tmp_path):
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    queue = dispatcher.coordination.work_queue

    def task(name: str, changed: bool | None) -> None:
        add_idle_selection(queue, name, "probe")
        queue.write_metadata(SAMPLES_QUEUE, name, "trigger:background" if changed is False else "trigger:records", 1.0)
        if changed is None:
            return
        assert take_idle(queue).id == name
        queue.finish(SAMPLES_QUEUE, name, "w", {"changed": changed, "background": False})

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            add_idle_selection(queue, "oldest", "probe")
            assert take_idle(queue).id == "oldest"
            # A result of a release before the counts.
            queue.finish(SAMPLES_QUEUE, "oldest", "w", {"changed": True, "background": False})
            for name, changed in [("a", True), ("b", False), ("c", False), ("d", True), ("e", False)]:
                task(name, changed)
            task("running", None)
            assert take_idle(queue).id == "running"
            queue.write_metadata(
                SAMPLES_QUEUE,
                "running",
                "progress",
                {"attempt": 1, "records_read": 7, "samples_created": 2, "at": 1.0},
            )
            path = "/reef/scenarios/s/sample-processing"

            everything = await (await client.get(path + "?state=finished", headers=AUTH)).json()
            assert [task["id"] for task in everything["tasks"]][:5] == ["e", "d", "c", "b", "a"]
            assert everything["hidden"] == []
            assert everything["tasks"][0]["progress"] is None
            running = await (await client.get(path + "/running", headers=AUTH)).json()
            assert running["progress"]["records_read"] == 7
            assert [trigger["name"] for trigger in running["triggers"]] == ["records"]
            assert (await (await client.get(path + "/oldest", headers=AUTH)).json())["triggers"] == []

            listing = await (await client.get(path + "?state=finished&changed=true&limit=1", headers=AUTH)).json()
            assert [task["id"] for task in listing["tasks"]] == ["d"]
            assert [(run["after"], run["count"]) for run in listing["hidden"]] == [(None, 1)]
            query = f"?state=finished&changed=true&before={listing['next']}&limit=1"
            rest = await (await client.get(path + query, headers=AUTH)).json()
            assert [task["id"] for task in rest["tasks"]] == ["a"]
            assert [(run["after"], run["count"]) for run in rest["hidden"]] == [(None, 2)]
            assert (await client.get(path + "?changed=yes", headers=AUTH)).status == 400

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_sample_processing_reads_the_log_of_each_attempt_of_a_task(tmp_path):
    from reef.core.work.queue import WorkLogLine

    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    queue = dispatcher.coordination.work_queue

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            add_idle_selection(queue, "task", "probe")
            path = "/reef/scenarios/s/sample-processing/task/logs"
            waiting = await (await client.get(path, headers=AUTH)).json()
            assert (waiting["attempt"], waiting["lines"], waiting["running"]) == (None, [], False)

            take_idle(queue)
            lines = [WorkLogLine(n, 1.0, "INFO", "reef.test", f"line {n}") for n in range(3)]
            queue.logs.append(SAMPLES_QUEUE, "task", 1, lines)
            page = await (await client.get(path + "?limit=2", headers=AUTH)).json()
            assert [line["message"] for line in page["lines"]] == ["line 0", "line 1"]
            assert (page["attempt"], page["attempt_count"], page["running"], page["next"]) == (1, 1, True, 1)
            rest = await (await client.get(path + f"?after={page['next']}", headers=AUTH)).json()
            assert [line["number"] for line in rest["lines"]] == [2] and rest["next"] is None

            assert (await client.get(path + "?attempt=2", headers=AUTH)).status == 400

            # A retry has its own log, and the log of the first attempt stays readable.
            queue.fail(SAMPLES_QUEUE, "task", "w", "selection stopped", retryable=False)
            queue.retry(SAMPLES_QUEUE, "task")
            assert take_idle(queue).attempt_count == 2
            queue.logs.append(SAMPLES_QUEUE, "task", 2, [WorkLogLine(0, 2.0, "INFO", "reef.test", "retry began")])
            for query, attempt, running, messages in (
                ("", 2, True, ["retry began"]),
                ("?attempt=1", 1, False, ["line 0", "line 1", "line 2"]),
            ):
                page = await (await client.get(path + query, headers=AUTH)).json()
                assert (page["attempt"], page["attempt_count"], page["running"]) == (attempt, 2, running)
                assert [line["message"] for line in page["lines"]] == messages

            for query in ("attempt=3", "attempt=x", "limit=0", "after=-2"):
                assert (await client.get(path + "?" + query, headers=AUTH)).status == 400
            assert (await client.get("/reef/scenarios/s/sample-processing/missing/logs", headers=AUTH)).status == 404
            assert (await client.get(path)).status == 401

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_scenario_whose_recipe_process_dies_starts_it_again_and_trains_on(tmp_path):
    from tests.support.runtime_stubs import StubInferenceRuntime, live_objects
    from tests.support.trajectory_uploads import UploadComponent

    from reef.control.recipe.channel import RecipeChannel
    from reef.control.recipe.host import SubprocessHost

    recipe = UploadRecipe()
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    live = replace(live_objects(UploadComponent(recipe.batches, recipe.start), runtime), recipe_host=SubprocessHost())
    dispatcher = dispatcher_for(tmp_path, recipe, live=live)

    def recipe_process() -> RecipeChannel:
        channel = dispatcher.lifecycle.registry.get_or_create("s").trainer.pipeline.recipe
        assert isinstance(channel, RecipeChannel)
        return channel

    async def jobs_reach(count: int) -> None:
        async with asyncio.timeout(30):
            while len(recipe.batches) < count:
                await asyncio.sleep(0.05)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
            assert (await upload_trajectories(client, HEADERS, "t1", "t2")).status == 201
            await jobs_reach(1)
            first = recipe_process()
            first.kill()
            # The next use of the recipe fails, the scenario is rebuilt, and its new recipe process replays the
            # records and trains the next uploads.
            assert (await upload_trajectories(client, HEADERS, "t3", "t4")).status == 201
            await jobs_reach(2)
            second = recipe_process()
            assert second is not first and second.alive()
            assert [sample.trajectory["session_id"] for sample in recipe.batches[1].samples] == ["t3", "t4"]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
