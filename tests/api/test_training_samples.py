"""The sample listing, and requests that name the samples that they train."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient
from tests.support.runtime_stubs import RecordedJob
from tests.support.trajectory_uploads import DATA, HEADERS, dispatcher_for, served, upload_live, upload_trajectories

from reef.control.trainers import pipeline_job_data
from reef.train.jobs.base import Jobs
from reef.train.jobs.sft import SFTJobData

AUTH = {"Authorization": HEADERS["Authorization"]}


def ids(listing: dict) -> list[str]:
    return [sample["sample_id"] for sample in listing["samples"]]


def train_body(record_id: str, *samples: str) -> dict:
    body = {"agent_record_id": record_id, "text": "train these", "session": "session-1", "artifact_id": "artifact-1"}
    return {**body, "samples": list(samples)} if samples else body


def test_a_client_lists_the_samples_and_a_request_trains_the_ones_that_it_names(tmp_path):
    recorded: list[RecordedJob] = []
    dispatcher = dispatcher_for(tmp_path, live=upload_live(recorded))
    train = {"x-reef-scenario": "s", **AUTH}

    async def check(client: TestClient) -> None:
        await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
        response = await upload_trajectories(client, HEADERS, "t1")
        assert response.status == 201, await response.text()
        listing = await (await client.get("/reef/scenarios/s/samples", headers=AUTH)).json()
        assert [(sample["sample_id"], sample["kind"], sample["component"]) for sample in listing["samples"]] == [
            ("t1", "trajectory", None)
        ]
        assert listing["next"] is None
        for path in ("next-job", "sample-processing"):
            assert (await client.get(f"/reef/scenarios/s/{path}", headers=AUTH)).status == 404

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
        trained = await client.post("/reef/train", headers=train, json={**train_body("r1"), "sets": [{"name": "one"}]})
        assert trained.status == 200, await trained.text()
        async with asyncio.timeout(20):
            while not recorded:
                await asyncio.sleep(0.01)
        assert [sample.trajectory["session_id"] for sample in recorded[0].samples] == ["t1", "t3"]
        async with asyncio.timeout(20):
            while True:
                listing = await (await client.get("/reef/scenarios/s/samples", headers=AUTH)).json()
                counts = {sample["sample_id"]: sample["train_counts"] for sample in listing["samples"]}
                if counts["t1"]:
                    break
                await asyncio.sleep(0.01)
        assert counts == {"t1": {"": 1}, "t2": {}, "t3": {"": 1}}
        # A trained sample can train again.
        again = await client.post("/reef/train", headers=train, json={**train_body("r2"), "sets": [{"name": "again"}]})
        assert again.status == 200, await again.text()
        async with asyncio.timeout(20):
            while len(recorded) < 2:
                await asyncio.sleep(0.01)
        assert [sample.trajectory["session_id"] for sample in recorded[1].samples] == ["t1"]

    served(dispatcher, check)


def test_a_request_trains_the_trajectories_of_the_sets_that_it_names(tmp_path):
    recorded: list[RecordedJob] = []
    dispatcher = dispatcher_for(tmp_path, live=upload_live(recorded))
    train = {"x-reef-scenario": "s", **AUTH}

    async def check(client: TestClient) -> None:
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
            while not recorded:
                await asyncio.sleep(0.01)
        assert [sample.trajectory["session_id"] for sample in recorded[0].samples] == ["t1", "t3", "t4"]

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

    served(dispatcher, check)


@pytest.mark.parametrize("batches", [False, True])
def test_a_repeated_set_trains_several_times_in_one_job(tmp_path, monkeypatch, batches):
    monkeypatch.setattr(Jobs, "builds_job_data_in_batches", batches)
    # One entry for each batch, so the copies of the set span several batches.
    monkeypatch.setattr(pipeline_job_data, "REQUEST_BATCH_SAMPLES", 1)
    recorded: list[RecordedJob] = []
    dispatcher = dispatcher_for(tmp_path, live=upload_live(recorded))
    train = {"x-reef-scenario": "s", **AUTH}

    async def check(client: TestClient) -> None:
        await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
        await upload_trajectories(client, HEADERS, "t1", "t2", "t3")
        for name, selected in (("short", ["t1", "t2"]), ("long", ["t3"])):
            patch = {"ids": selected, "patch": {"trajectory_sets": [name]}}
            assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=patch)).status == 200
        body = {**train_body("r1"), "sets": [{"name": "short", "repeat": 3}, {"name": "long"}]}
        trained = await client.post("/reef/train", headers=train, json=body)
        assert trained.status == 200, await trained.text()
        async with asyncio.timeout(20):
            while not recorded:
                await asyncio.sleep(0.01)
        names = [sample.trajectory["session_id"] for sample in recorded[0].samples]
        assert names == ["t1", "t2", "t3", "t1", "t2", "t1", "t2"]
        # A fraction above 1 trains a share of the set one time more.
        half = {**train_body("r2"), "sets": [{"name": "short", "repeat": 1.5}]}
        assert (await client.post("/reef/train", headers=train, json=half)).status == 200
        async with asyncio.timeout(20):
            while len(recorded) < 2:
                await asyncio.sleep(0.01)
        names = [sample.trajectory["session_id"] for sample in recorded[1].samples]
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

    served(dispatcher, check)


def test_the_copies_of_a_repeated_set_count_toward_the_limit_of_a_job(tmp_path, monkeypatch):
    class LimitedJobData(SFTJobData):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.max_job_samples = 4

    # The jobs class of a weights trainer.
    monkeypatch.setattr("reef.control.scenario.factory.SFTJobData", LimitedJobData)
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    train = {"x-reef-scenario": "s", **AUTH}

    async def check(client: TestClient) -> None:
        await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
        await upload_trajectories(client, HEADERS, "t1")
        patch = {"ids": ["t1"], "patch": {"trajectory_sets": ["short"]}}
        assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=patch)).status == 200
        for record_id, repeat, status in (("r1", 5, 400), ("r2", 4, 200)):
            body = {**train_body(record_id), "sets": [{"name": "short", "repeat": repeat}]}
            answer = await client.post("/reef/train", headers=train, json=body)
            assert answer.status == status, await answer.text()

    served(dispatcher, check)


def test_a_listing_pages_through_the_store(tmp_path):
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
        await upload_trajectories(client, HEADERS, "t1", "t2", "t3")
        first = await (await client.get("/reef/scenarios/s/samples?limit=2", headers=AUTH)).json()
        assert ids(first) == ["t1", "t2"] and first["next"] is not None
        rest = await (await client.get(f"/reef/scenarios/s/samples?after={first['next']}", headers=AUTH)).json()
        assert ids(rest) == ["t3"] and rest["next"] is None
        bad = await client.get("/reef/scenarios/s/samples?limit=0", headers=AUTH)
        assert bad.status == 400

    served(dispatcher, check)
