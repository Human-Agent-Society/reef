"""The actions of a recipe round (RFC #2370 §5): ``src`` reads the scenario's records, registers some of them as a
trajectory set, trains on it and proposes the artifact; each action keeps its first result under its key."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.records import inference, report
from tests.support.runtime_stubs import RecordedJob, StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for

from reef.artifact.backend import DefaultStart
from reef.control.api.app import create_app
from reef.control.operations.recipe_actions import BUILT_IN_JOBS, BUILT_IN_REPORTS, BUILT_IN_SAMPLES
from reef.control.operations.recipe_rounds import scenario_rounds, scenario_runs
from reef.control.recipe import Recipe
from reef.control.recipe.round_store import fingerprint_of
from reef.control.recipe.round_training import round_request_id
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.plugins import samples as samples_catalog
from reef.storage.data.training_job import TrainingJob
from reef.train.jobs.grid import SiblingDemonstrationJobData

TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUND = "/reef/scenarios/s/rounds/v1"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]}


class SavingComponent(UploadComponent):
    """An upload component whose jobs save one checkpoint, so that each finished job publishes an artifact."""

    def train(self, job: TrainingJob):
        super().train(job)
        return StubTrainingComponent.train(self, job)


def bearer(run_id: str, phase: str) -> dict[str, str]:
    credential = RoundCredential("s", run_id, 0, 1, phase, int(time.time()) + 600)  # type: ignore[arg-type]
    return {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}


def nothing_written(dispatcher, run_id: str, key: str) -> bool:
    """Whether the actions of ``key`` wrote no trajectory set and filed no training request."""
    sets = dispatcher.data_store.stored_sets.read("s", "trajectory_set", source_key=f"recipe-round:s:{run_id}:{key}")
    return sets == () and dispatcher.queue.read(TRAINING_REQUESTS_QUEUE, round_request_id(run_id, key)) is None


def call(record_id: str, question: str):
    return inference(record_id, scenario="s", messages=[{"role": "user", "content": question}], response=REPLY)


@pytest.mark.integration
def test_src_registers_records_as_a_set_trains_it_and_proposes_the_artifact(tmp_path: Path) -> None:
    batches: list[RecordedJob] = []
    component = SavingComponent(batches, DefaultStart())
    component.checkpoint_root = tmp_path / "checkpoints"
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(component, runtime))
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            for record in (call("i1", "2+2"), report("r1", "i1", scenario="s", score=1.0), call("i2", "3+1")):
                dispatcher.records.accept_record(record)
            artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
            target = next(row["component"] for row in artifacts["artifacts"] if row["active"])
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start(
                    "0" * 64, target, {}, actions=("register_set", "train"), objectives=("sft",)
                )
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src, tests = bearer(started.run_id, "src"), bearer(started.run_id, "tests")

            page = await (await client.get(f"{ROUND}/records", headers=src)).json()
            assert [row["agent_record_id"] for row in page["records"]] == ["i1", "r1", "i2"]
            assert next(row for row in page["records"] if row["agent_record_id"] == "r1")["score"] == 1.0
            detail = await client.get(f"{ROUND}/records/i1", headers=src)
            assert (await detail.json())["payload"]["response"] == REPLY

            # A report gives the trajectory of the call that it references; an inference record its own.
            body = {"key": "set-0", "records": ["r1", "i2"]}
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            registered = await made.json()
            assert (registered["records"], registered["trajectory_count"]) == (2, 2)
            assert await (await client.post(f"{ROUND}/sets", headers=src, json=body)).json() == registered
            other = await client.post(f"{ROUND}/sets", headers=src, json={**body, "records": ["i1"]})
            assert other.status == 409 and "another register_set request" in await other.text()

            train = {"key": "train-0", "sets": [{"name": registered["set"]}], "objective": "sft"}
            filed = await client.post(f"{ROUND}/train", headers=src, json=train)
            assert filed.status == 200, await filed.text()
            request_id = (await filed.json())["request_id"]
            assert await (await client.post(f"{ROUND}/train", headers=src, json=train)).json() == {
                "request_id": request_id
            }
            other_train = await client.post(f"{ROUND}/train", headers=src, json={**train, "text": "another"})
            assert other_train.status == 409 and "another train request" in await other_train.text()

            async with asyncio.timeout(20):
                while (progress := await (await client.get(f"{ROUND}/train/train-0", headers=src)).json())[
                    "state"
                ] != "finished":
                    assert progress["state"] in ("queued", "running"), progress
                    await asyncio.sleep(0.05)
            assert progress["request_id"] == request_id and progress["artifact_id"] is not None
            assert len(batches) == 1 and len(batches[0].samples) == 2 and batches[0].request_id == request_id
            assert component.submitted[0].parameters["objective"] == "sft"
            proposed = await client.post(
                f"{ROUND}/propose", headers=src, json={"artifact_id": progress["artifact_id"]}
            )
            assert (await proposed.json())["candidates"] == [progress["artifact_id"]]

            # The tests read the records and the training, and neither register nor train.
            assert (await client.get(f"{ROUND}/train/train-0", headers=tests)).status == 200
            for path, sent in (("sets", {"key": "set-1", "records": ["i1"]}), ("train", {**train, "key": "t-1"})):
                refused = await client.post(f"{ROUND}/{path}", headers=tests, json=sent)
                assert refused.status == 403 and "only src may" in await refused.text()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_an_action_refuses_a_bad_request_and_keeps_no_result(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start(
                    "0" * 64, "weights", {}, actions=("register_set", "train"), objectives=("sft", "opd")
                )
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            for path, body in (
                ("sets", {"key": "k", "records": []}),
                ("sets", {"key": "k", "records": ["a"], "extra": 1}),
                ("sets", {"key": "k", "records": [{"record": "a"}]}),
                ("sets", {"key": "k", "records": [{"record": "a", "group": ""}]}),
                ("sets", {"key": "k", "records": ["a", {"record": "a", "group": "g"}]}),
                ("train", {"key": "k", "sets": [{"name": "no-such-set"}]}),
                ("train", {"key": "k", "objective": "sft", "parameters": {"objective": "opd"}}),
                ("resume", {"new_records": 0}),
                ("resume", {"new_records": 1, "at": 5}),
                ("resume", {"done": "no-such-train"}),
                ("finish", {"reason": ""}),
            ):
                refused = await client.post(f"{ROUND}/{path}", headers=src, json=body)
                assert refused.status == 400, (path, body, await refused.text())
            # No refused action wrote anything.
            assert nothing_written(dispatcher, started.run_id, "k")
            unknown = await client.get(f"{ROUND}/train/k", headers=src)
            assert unknown.status == 400

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_an_action_or_objective_that_the_recipe_does_not_permit_is_refused(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            dispatcher.records.accept_record(call("i1", "2+2"))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("train",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            unlisted = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["i1"]})
            assert unlisted.status == 403 and "permissions.actions" in await unlisted.text()
            objective = await client.post(f"{ROUND}/train", headers=src, json={"key": "k", "objective": "sft"})
            assert objective.status == 403 and "permissions.objectives" in await objective.text()
            assert nothing_written(dispatcher, started.run_id, "k")

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_run_keeps_the_identity_of_a_train_request_after_its_queue_item_is_gone(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("train",))
                rounds = scenario_rounds(dispatcher, "s", started.run_id)
                rounds.open(0, 1, None, None)
                # The key filed a request whose queue item the work retention deleted since.
                train = {"key": "t", "sets": [{"name": "picked"}]}
                request = {
                    "session": "",
                    "artifact_id": "",
                    "sets": [{"name": "picked"}],
                    "parameters": {},
                    "text": f"recipe run {started.run_id}: t",
                }
                rounds.write_filed_request("t", fingerprint_of({"key": "t", **request}))
            src = bearer(started.run_id, "src")
            other = await client.post(f"{ROUND}/train", headers=src, json={**train, "text": "another"})
            assert other.status == 409
            same = await client.post(f"{ROUND}/train", headers=src, json=train)
            assert same.status == 200
            assert (await same.json())["request_id"] == round_request_id(started.run_id, "t")
            # Nothing is filed again.
            assert dispatcher.queue.read(TRAINING_REQUESTS_QUEUE, round_request_id(started.run_id, "t")) is None

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_queued_request_keeps_its_key_when_the_trainer_does_not_wake(tmp_path: Path, monkeypatch) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(
        tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime)
    )
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            dispatcher.records.accept_record(call("i1", "2+2"))
            artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
            target = next(row["component"] for row in artifacts["artifacts"] if row["active"])
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start(
                    "0" * 64, target, {}, actions=("register_set", "train"), objectives=("sft",)
                )
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")

            made = await (
                await client.post(f"{ROUND}/sets", headers=src, json={"key": "s0", "records": ["i1"]})
            ).json()

            def no_wake(current) -> None:
                raise RuntimeError("cannot start a thread")

            monkeypatch.setattr(dispatcher.local_workers, "wake", no_wake)
            train = {"key": "t0", "sets": [{"name": made["set"]}], "objective": "sft"}
            filed = await client.post(f"{ROUND}/train", headers=src, json=train)
            assert filed.status == 200, await filed.text()
            # The request is queued, and a repeat of the call finds it.
            progress = await (await client.get(f"{ROUND}/train/t0", headers=src)).json()
            assert progress["state"] == "queued" and progress["request_id"] == (await filed.json())["request_id"]
            assert (await client.post(f"{ROUND}/train", headers=src, json=train)).status == 200

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_the_built_in_samples_classes_are_those_of_the_plugin_catalog() -> None:
    jobs = {name: declared for name, (declared, _) in BUILT_IN_JOBS.items()}
    for name, declared in {**BUILT_IN_SAMPLES, **BUILT_IN_REPORTS, **jobs}.items():
        assert name in samples_catalog.__all__ and vars(samples_catalog)[name] is declared


@pytest.mark.integration
def test_a_built_in_job_data_class_makes_one_job_of_the_samples_of_a_set(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            # Step 0, one question, two attempts of the version v1: the second is correct. Step 1: its two attempts
            # are of two versions.
            attempts = (("5", 0.0, 0, "v1"), ("4", 1.0, 0, "v1"), ("4", 1.0, 1, "v1"), ("4", 1.0, 1, "v2"))
            for number, (answer, score, step, artifact_id) in enumerate(attempts):
                reply = {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
                messages = [{"role": "user", "content": "2+2?"}]
                called = inference(f"i{number}", scenario="s", messages=messages, response=reply)
                dispatcher.records.accept_record(replace(called, artifact_id=artifact_id))
                metadata = {"step": step, "group": 0, "rollout": number % 2}
                dispatcher.records.accept_record(
                    report(f"r{number}", f"i{number}", scenario="s", score=score, metadata=metadata)
                )
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            samples = {
                "class": "reef.plugins.samples:GridSamples",
                "config": {"groups_per_step": 1, "rollouts_per_group": 2},
                "report": "reef.plugins.samples:GridRolloutReport",
            }
            jobs = {"class": "reef.plugins.samples:SiblingDemonstrationJobData", "config": {}}
            body = {"key": "k", "records": ["r0", "r1"], "samples": samples, "jobs": jobs}
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            result = await made.json()
            assert (result["trajectory_count"], result["skipped"]) == (2, [])
            items = dispatcher.data_store.query("s", kind="trajectory", trajectory_set=result["set"])
            by_name = {item.item_id.rsplit("/", 1)[-1]: dict(item.content)["extra"]["reef"] for item in items}
            # The failed attempt's teacher reads the correct sibling's answer, and trains; the correct one has no
            # other correct sibling, so its teacher reads what the student read, with weight 0.
            assert "4" in by_name["r0.0"]["teacher"]["messages"][-1]["content"]
            assert by_name["r0.0"]["teacher"]["messages"][-1]["content"] != "2+2?"
            assert by_name["r1.0"]["teacher"]["messages"][-1]["content"] == "2+2?"
            weights = {name: metadata["training"]["distill_sample_weight"] for name, metadata in by_name.items()}
            assert weights == {"r0.0": 1.0, "r1.0": 0.0}

            # Steps 0 and 2 in one set: each step is one job's data, so step 2's wrong attempts read no answer of step 0.
            for number, step in ((4, 2), (5, 2)):
                reply = {"choices": [{"message": {"role": "assistant", "content": "5"}, "finish_reason": "stop"}]}
                called = inference(
                    f"i{number}", scenario="s", messages=[{"role": "user", "content": "2+2?"}], response=reply
                )
                dispatcher.records.accept_record(replace(called, artifact_id="v1"))
                metadata = {"step": step, "group": 0, "rollout": number % 2}
                dispatcher.records.accept_record(
                    report(f"r{number}", f"i{number}", scenario="s", score=0.0, metadata=metadata)
                )
            body = {"key": "k-two-steps", "records": ["r0", "r1", "r4", "r5"], "samples": samples, "jobs": jobs}
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            items = dispatcher.data_store.query("s", kind="trajectory", trajectory_set=(await made.json())["set"])
            by_name = {item.item_id.rsplit("/", 1)[-1]: dict(item.content)["extra"]["reef"] for item in items}
            assert by_name["r0.0"]["training"]["distill_sample_weight"] == 1.0
            for name in ("r4.0", "r5.0"):
                assert by_name[name]["teacher"]["messages"][-1]["content"] == "2+2?"
                assert by_name[name]["training"]["distill_sample_weight"] == 0.0

            # The job data class's config is checked whether or not a report trains.
            body = {
                "key": "k-bad-jobs",
                "records": ["r0"],
                "samples": samples,
                "jobs": {**jobs, "config": {"job_samples": 0}},
            }
            refused = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert refused.status == 400 and "jobs.config" in await refused.text(), await refused.text()

            # A step of two versions never trains, as the samples stage discards it; nor does an incomplete step.
            for key, records in (("k-mixed", ["r2", "r3"]), ("k-incomplete", ["r0"])):
                body = {"key": key, "records": records, "samples": samples, "jobs": jobs}
                made = await client.post(f"{ROUND}/sets", headers=src, json=body)
                assert made.status == 200, await made.text()
                result = await made.json()
                assert (result["trajectory_count"], result["skipped"]) == (0, records)

            # A job data class goes with the samples class that it needs.
            for refused in (
                {"key": "k2", "records": ["r0"], "jobs": jobs},
                {
                    "key": "k2",
                    "records": ["r0"],
                    "samples": {
                        "class": "reef.plugins.samples:DemonstrationSamples",
                        "report": "reef.plugins.samples:TeacherContextReport",
                    },
                    "jobs": jobs,
                },
                {"key": "k2", "records": ["r0"], "samples": samples, "jobs": {"class": "reef.plugins.samples:Jobs"}},
            ):
                answer = await client.post(f"{ROUND}/sets", headers=src, json=refused)
                assert answer.status == 400, await answer.text()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_built_in_samples_class_makes_the_samples_of_the_chosen_reports(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            dispatcher.records.accept_record(call("i1", "2+2?"))
            demonstration = {"teacher_context": "The answer is 4."}
            dispatcher.records.accept_record(report("r1", "i1", scenario="s", score=0.0, metadata=demonstration))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            sdft = {
                "class": "reef.plugins.samples:DemonstrationSamples",
                "report": "reef.plugins.samples:TeacherContextReport",
            }
            made = await client.post(
                f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["r1"], "samples": sdft}
            )
            assert made.status == 200, await made.text()
            result = await made.json()
            assert (result["trajectory_count"], result["skipped"]) == (1, [])
            # The sample is the one that the samples class makes: the student's call, with the teacher's request,
            # which adds the demonstration to the student's question.
            (item,) = dispatcher.data_store.query("s", kind="trajectory", trajectory_set=result["set"])
            teacher = item.content["extra"]["reef"]["teacher"]
            assert "The answer is 4." in teacher["messages"][-1]["content"]
            assert "2+2?" in teacher["messages"][-1]["content"]

            for number, (samples, record, reason) in enumerate(
                (
                    ({"class": "tests.support.scored_runs:PassingRuns"}, "r1", "samples.class is one of"),
                    (
                        {"class": "reef.plugins.samples:DemonstrationSamples", "report": "os:path"},
                        "r1",
                        "samples.report",
                    ),
                    ({"class": "reef.plugins.samples:ScoredRolloutSamples"}, "i1", "is no report"),
                    (
                        {"class": "reef.plugins.samples:DemonstrationSamples"},
                        "r1",
                        "of DemonstrationSamples is one of",
                    ),
                    (
                        {
                            "class": "reef.plugins.samples:DemonstrationSamples",
                            "report": "reef.plugins.samples:ScoredRolloutReport",
                        },
                        "r1",
                        "of DemonstrationSamples is one of",
                    ),
                    (
                        {
                            "class": "reef.plugins.samples:SFTSamples",
                            "report": "reef.plugins.samples:TeacherContextReport",
                            "config": {"nope": 1},
                        },
                        "r1",
                        "samples.config",
                    ),
                )
            ):
                body = {"key": f"bad-{number}", "records": [record], "samples": samples}
                refused = await client.post(f"{ROUND}/sets", headers=src, json=body)
                assert refused.status == 400 and reason in await refused.text(), await refused.text()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_set_registration_is_whole_or_absent_and_its_key_keeps_its_request(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            for record_id in ("i1", "i2", "i3"):
                dispatcher.records.accept_record(call(record_id, record_id))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                rounds = scenario_rounds(dispatcher, "s", started.run_id)
                rounds.open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            records = dispatcher.registry.require("s").records
            kept = records.read_for_audit

            # A completed set answers again after retention removed its records.
            done = await (
                await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["i1", "i2"]})
            ).json()
            monkeypatch.setattr(records, "read_for_audit", lambda s, r: None)
            again = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["i1", "i2"]})
            assert again.status == 200 and await again.json() == done == {**done, "trajectory_count": 2, "skipped": []}
            monkeypatch.setattr(records, "read_for_audit", kept)

            # A call stopped after its items, before its set: a later call makes the set without a record.
            sets = dispatcher.data_store.stored_sets
            create = sets.create

            def stopped(*args, **kwargs):
                raise ConnectionError("control stopped")

            monkeypatch.setattr(sets, "create", stopped)
            interrupted = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k2", "records": ["i3"]})
            assert interrupted.status == 500
            monkeypatch.setattr(sets, "create", create)
            with dispatcher.registry.lock_for("s"):
                plan = rounds.set_plan("k2")
            assert plan is not None and dispatcher.data_store.query(
                "s", kind="trajectory", trajectory_set=plan.set_name
            )
            # Another request may not take the key, although its set does not exist yet.
            other = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k2", "records": ["i1"]})
            assert other.status == 409
            monkeypatch.setattr(records, "read_for_audit", lambda s, r: None)
            finished = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k2", "records": ["i3"]})
            assert finished.status == 200 and (await finished.json())["set"] == plan.set_name
            monkeypatch.setattr(records, "read_for_audit", kept)

            # A call stopped after its plan, before its items; retention then removed a record. The retry writes the
            # items of the records that the scenario keeps, and its plan, and its answer, say so.
            data_create = dispatcher.data_store.create
            monkeypatch.setattr(dispatcher.data_store, "create", stopped)
            body = {"key": "k4", "records": ["i1", "i2"]}
            assert (await client.post(f"{ROUND}/sets", headers=src, json=body)).status == 500
            monkeypatch.setattr(dispatcher.data_store, "create", data_create)
            monkeypatch.setattr(records, "read_for_audit", lambda s, r: None if r == "i2" else kept(s, r))
            retried = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert retried.status == 200, await retried.text()
            result = await retried.json()
            assert (result["trajectory_count"], result["skipped"]) == (1, ["i2"])
            assert len(dispatcher.data_store.query("s", kind="trajectory", trajectory_set=result["set"])) == 1
            assert await (await client.post(f"{ROUND}/sets", headers=src, json=body)).json() == result
            monkeypatch.setattr(records, "read_for_audit", kept)

            # A title that the set refuses writes neither a plan nor an item.
            refused = await client.post(
                f"{ROUND}/sets", headers=src, json={"key": "k3", "records": ["i1"], "title": "t" * 17000}
            )
            assert refused.status == 400
            with dispatcher.registry.lock_for("s"):
                assert rounds.set_plan("k3") is None

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_report_whose_samples_the_job_data_class_leaves_out_is_skipped(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()
    make_job_data = SiblingDemonstrationJobData.make_job_data

    def without_r1(self, samples, data_id):
        made = make_job_data(self, samples, data_id)
        return replace(made, samples=tuple(s for s in made.samples if s.source_agent_record_ids[-1] != "r1"))

    monkeypatch.setattr(SiblingDemonstrationJobData, "make_job_data", without_r1)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            for rollout in range(2):
                called = inference(
                    f"i{rollout}", scenario="s", messages=[{"role": "user", "content": "2+2?"}], response=REPLY
                )
                dispatcher.records.accept_record(replace(called, artifact_id="v1"))
                metadata = {"step": 0, "group": 0, "rollout": rollout}
                dispatcher.records.accept_record(
                    report(f"r{rollout}", f"i{rollout}", scenario="s", score=1.0, metadata=metadata)
                )
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            body = {
                "key": "k",
                "records": ["r0", "r1"],
                "samples": {
                    "class": "reef.plugins.samples:GridSamples",
                    "config": {"groups_per_step": 1, "rollouts_per_group": 2},
                    "report": "reef.plugins.samples:GridRolloutReport",
                },
                "jobs": {"class": "reef.plugins.samples:SiblingDemonstrationJobData"},
            }
            made = await client.post(f"{ROUND}/sets", headers=bearer(started.run_id, "src"), json=body)
            assert made.status == 200, await made.text()
            result = await made.json()
            assert (result["trajectory_count"], result["skipped"]) == (1, ["r1"])

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_record_s_group_is_the_group_of_its_trajectories(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            for number in range(3):
                dispatcher.records.accept_record(call(f"i{number}", "2+2?"))
                dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", score=number / 2))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            records = [{"record": "r0", "group": "g0"}, {"record": "r1", "group": "g0"}, "r2"]
            for key, samples in (
                ("plain", None),
                ("scored", {"class": "reef.plugins.samples:ScoredRolloutSamples"}),
            ):
                body = {"key": key, "records": records, **({} if samples is None else {"samples": samples})}
                made = await client.post(f"{ROUND}/sets", headers=src, json=body)
                assert made.status == 200, await made.text()
                items = dispatcher.data_store.query("s", kind="trajectory", trajectory_set=(await made.json())["set"])
                groups = {item.item_id.rsplit("/", 1)[-1]: item.metadata.get("group_id") for item in items}
                assert groups == {"r0.0": "g0", "r1.0": "g0", "r2.0": None}, key
            # Another group is another request.
            other = [{"record": "r0", "group": "g1"}, {"record": "r1", "group": "g0"}, "r2"]
            refused = await client.post(f"{ROUND}/sets", headers=src, json={"key": "plain", "records": other})
            assert refused.status == 409

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_report_that_its_report_type_refuses_is_skipped(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            for number, context in enumerate(("Answer: 4", ["not", "text"])):
                dispatcher.records.accept_record(call(f"i{number}", "2+2?"))
                metadata = {"teacher_context": context}
                dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", metadata=metadata))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            samples = {
                "class": "reef.plugins.samples:DemonstrationSamples",
                "report": "reef.plugins.samples:TeacherContextReport",
            }
            body = {"key": "k", "records": ["r0", "r1"], "samples": samples}
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            result = await made.json()
            assert (result["trajectory_count"], result["skipped"]) == (1, ["r1"])

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_record_or_a_call_that_the_scenario_no_longer_keeps_is_skipped(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            for number in range(2):
                dispatcher.records.accept_record(call(f"i{number}", "2+2?"))
                metadata = {"teacher_context": "Answer: 4"}
                dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", metadata=metadata))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            # Retention removed the call of r1 since the script read r1.
            records = dispatcher.registry.require("s").records
            trajectory = records.trajectory
            monkeypatch.setattr(records, "trajectory", lambda s, end: () if end == "i1" else trajectory(s, end))
            # A record that the scenario does not keep, and a report whose call is gone, give no trajectory.
            made = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["r0", "r1", "gone"]})
            assert made.status == 200, await made.text()
            result = await made.json()
            assert (result["trajectory_count"], result["skipped"]) == (1, ["r1", "gone"])
            samples = {
                "class": "reef.plugins.samples:DemonstrationSamples",
                "report": "reef.plugins.samples:TeacherContextReport",
            }
            body = {"key": "k2", "records": ["r0", "r1", "gone"], "samples": samples}
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            result = await made.json()
            assert (result["trajectory_count"], result["skipped"]) == (1, ["r1", "gone"])

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_set_of_skipped_reports_is_finished_without_its_records(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.round_loop.stop()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            dispatcher.records.accept_record(call("i1", "2+2?"))
            refused = {"teacher_context": ["not", "text"]}
            dispatcher.records.accept_record(report("r1", "i1", scenario="s", metadata=refused))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {}, actions=("register_set",))
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            src = bearer(started.run_id, "src")
            samples = {
                "class": "reef.plugins.samples:DemonstrationSamples",
                "report": "reef.plugins.samples:TeacherContextReport",
            }
            body = {"key": "k", "records": ["r1"], "samples": samples}
            sets = dispatcher.data_store.stored_sets
            create = sets.create

            def stopped(*args, **kwargs):
                raise ConnectionError("control stopped")

            # The plan, of no item, is kept; the set is not made.
            monkeypatch.setattr(sets, "create", stopped)
            assert (await client.post(f"{ROUND}/sets", headers=src, json=body)).status == 500
            monkeypatch.setattr(sets, "create", create)
            records = dispatcher.registry.require("s").records
            monkeypatch.setattr(records, "read_for_audit", lambda s, r: None)
            finished = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert finished.status == 200, await finished.text()
            result = await finished.json()
            assert (result["trajectory_count"], result["skipped"]) == (0, ["r1"])

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
