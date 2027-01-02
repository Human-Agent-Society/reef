"""Trajectory items (RFC #1028) that a scenario uses train without records."""

from __future__ import annotations

import asyncio
import json

from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.protocol.samples import TrajectorySample
from reef.storage.data.queries import ItemFilter
from tests.support.request_training import request_body
from tests.support.runtime_stubs import RecordedJob
from tests.support.trajectory_uploads import (
    DATA,
    HEADERS,
    TOKEN,
    atif,
    dispatcher_for,
    served,
    trajectory_lines,
    upload_live,
    upload_trajectories,
)

AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def wait_for_batches(batches: list[RecordedJob], count: int) -> None:
    async with asyncio.timeout(20):
        while len(batches) < count:
            await asyncio.sleep(0.01)
    assert len(batches) == count


async def create_scenario(client: TestClient) -> None:
    response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
    assert response.status in (200, 201), await response.text()


def sample_ids(dispatcher: Dispatcher) -> list[str]:
    return [
        stored.sample_id
        for stored in dispatcher.storage.sample_store(
            "s", dispatcher.lifecycle.registry.get_or_create("s").store
        ).listing()
    ]


def test_trajectory_items_train_once_also_after_a_restart(tmp_path):
    batches: list[RecordedJob] = []

    async def train(client: TestClient, name: str, *item_ids: str) -> None:
        """Put the uploaded ``item_ids`` in the trajectory set ``name``, and train that set."""
        patch = {"ids": list(item_ids), "patch": {"trajectory_sets": [name]}}
        assert (await client.post(f"{DATA}/metadata", headers=AUTH, json=patch)).status == 200
        response = await client.post("/reef/train", headers=HEADERS, json=request_body(name))
        assert response.status == 200, await response.text()

    async def create_and_train(dispatcher: Dispatcher) -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            response = await upload_trajectories(client, AUTH, "t1", "t2")
            assert response.status == 201, await response.text()
            body = await response.json()
            assert [item["id"] for item in body["items"]] == ["t1", "t2"]
            assert body["items"][0]["metadata"]["scenarios"] == {"s": "train"}
            await train(client, "day-1", "t1", "t2")
            await wait_for_batches(batches, 1)

            # A retry after training changes nothing. The same ID with another trajectory conflicts.
            response = await upload_trajectories(client, AUTH, "t1")
            assert response.status == 201
            conflict = json.dumps({**atif("other"), "session_id": "t1"}).encode()
            response = await upload_trajectories(client, AUTH, lines=conflict)
            assert response.status == 409
            # JSON leaves U+2028 and similar separators unescaped in a string: such a document is still one line.
            separated = {**atif("first\u2028second\u2029third\x85fourth"), "session_id": "t5"}
            lines = json.dumps(separated, ensure_ascii=False).encode() + b"\n"
            response = await upload_trajectories(client, AUTH, scenario=None, lines=lines)
            assert response.status == 201, await response.text()

    async def create_after_restart(dispatcher: Dispatcher) -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            response = await upload_trajectories(client, AUTH, "t3", "t4")
            assert response.status == 201, await response.text()
            await create_scenario(client)
            await train(client, "day-2", "t3", "t4")
            await wait_for_batches(batches, 2)

    # The repository outlives the restart, as the scenario's training start is one of its snapshots.
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(tmp_path, factory=factory, live=upload_live(batches))
    try:
        asyncio.run(create_and_train(dispatcher))
        assert dispatcher.lifecycle.registry.get_or_create("s").records.count("s") == 0
    finally:
        dispatcher.close()
    dispatcher = dispatcher_for(tmp_path, factory=factory, live=upload_live(batches))
    try:
        asyncio.run(create_after_restart(dispatcher))
    finally:
        dispatcher.close()

    first, second = batches
    assert first.samples == (TrajectorySample(atif("t1")), TrajectorySample(atif("t2")))
    assert second.samples == (TrajectorySample(atif("t3")), TrajectorySample(atif("t4")))


def test_a_scenario_uses_a_trajectory_only_through_a_job_class_that_accepts_uploaded_trajectories(tmp_path):
    # A deployment that trains nothing builds no job data.
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient) -> None:
        await create_scenario(client)
        response = await upload_trajectories(client, AUTH, "trajectory-1")
        assert response.status == 400
        assert "does not accept uploaded trajectories" in await response.text()
        assert dispatcher.data.store.query("s", ItemFilter(kind="trajectory")) == ()
        assert sample_ids(dispatcher) == []

    served(dispatcher, check)


def test_an_invalid_upload_is_refused_and_stores_nothing(tmp_path):
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    def line(**fields) -> bytes:
        return json.dumps({**atif("t"), **fields}).encode() + b"\n"

    async def check(client: TestClient) -> None:
        response = await upload_trajectories(client, {}, "t")
        assert response.status == 401
        for lines in (
            b"",
            b"not json\n",
            b"[1]\n",
            line(session_id=""),
            line(steps=[]),
            line(schema_version="v1"),
            line() + line(),
            trajectory_lines(*(f"t{index}" for index in range(1001))),
        ):
            response = await upload_trajectories(client, AUTH, lines=lines)
            assert response.status == 400, (lines[:80], await response.text())
        for metadata in ({"kind": "task"}, {"kind": "trajectory", "scenarios": {"s": "eval"}}):
            response = await client.post(
                f"{DATA}/trajectories",
                headers={**AUTH, "Content-Type": "application/x-ndjson"},
                params={"metadata": json.dumps(metadata)},
                data=trajectory_lines("t"),
            )
            assert response.status == 400, (metadata, await response.text())
        # Trajectories come as JSON Lines alone: not as a JSON body, and not with another content type.
        body = {"items": [{"id": "t", "content": atif("t"), "metadata": {"kind": "trajectory"}}]}
        refused = await client.post(DATA, headers=AUTH, json=body)
        assert refused.status == 400 and "JSON Lines" in await refused.text()
        wrong = await client.post(f"{DATA}/trajectories", headers=AUTH, json=atif("t"))
        assert wrong.status == 415
        assert dispatcher.data.store.query("s", ItemFilter(kind="trajectory")) == ()

    served(dispatcher, check)


def test_non_finite_numbers_and_nul_are_refused_at_the_data_routes(tmp_path):
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def upload(client: TestClient, lines: bytes, metadata: dict | None = None):
        return await client.post(
            f"{DATA}/trajectories",
            headers={**HEADERS, "Content-Type": "application/x-ndjson"},
            params={"metadata": json.dumps(metadata or {"kind": "trajectory", "scenarios": {"s": "train"}})},
            data=lines,
        )

    async def check(client: TestClient) -> None:
        assert (await upload_trajectories(client, AUTH, "plain")).status == 201
        for number in (float("nan"), float("inf"), float("-inf")):
            document = {**atif("bad"), "extra": {"reef": {"reward": number}}}
            response = await upload(client, (json.dumps(document) + "\n").encode())
            assert response.status == 400, (number, await response.text())
            metadata = {"kind": "trajectory", "scenarios": {"s": "train"}, "score": number}
            response = await upload(client, trajectory_lines("bad"), metadata)
            assert response.status == 400, (number, await response.text())
            patch = {"ids": ["plain"], "patch": {"note": number}}
            response = await client.post(f"{DATA}/metadata", headers=HEADERS, json=patch)
            assert response.status == 400, (number, await response.text())
        for metadata in (
            {"kind": "trajectory", "scenarios": {"s": "train"}, "note": "a\0b"},
            {"kind": "trajectory", "scenarios": {"s\0": "train"}},
        ):
            response = await upload(client, trajectory_lines("bad"), metadata)
            assert response.status == 400, (metadata, await response.text())
        response = await upload(client, (json.dumps(atif("t\0")) + "\n").encode())
        assert response.status == 400, await response.text()
        response = await client.post(
            f"{DATA}/metadata", headers=HEADERS, json={"ids": ["plain"], "patch": {"note": "a\0b"}}
        )
        assert response.status == 400, await response.text()
        assert (await client.get(f"{DATA}/a%00b", headers=HEADERS)).status == 400
        listing = await (await client.get(f"{DATA}?content=1", headers=HEADERS)).text()
        assert "\0" not in listing
        assert json.loads(listing, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))
        assert [item["id"] for item in (await (await client.get(DATA, headers=HEADERS)).json())["items"]] == ["plain"]

    served(dispatcher, check)


def test_an_item_that_leaves_a_scenario_leaves_its_samples_and_the_item_stays(tmp_path):
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        # Items that name no scenario, or a scenario that does not exist yet, wait in the data store.
        response = await upload_trajectories(client, AUTH, "t1", "t2", scenario=None)
        assert response.status == 201
        await create_scenario(client)
        assert sample_ids(dispatcher) == []
        response = await client.post(
            f"{DATA}/metadata", headers=AUTH, json={"ids": ["t1", "t2"], "patch": {"scenarios": {"s": "train"}}}
        )
        assert response.status == 200, await response.text()
        assert sample_ids(dispatcher) == ["t1", "t2"]
        response = await client.post(
            f"{DATA}/metadata", headers=AUTH, json={"ids": ["t1"], "patch": {"scenarios": {"s": None}}}
        )
        assert response.status == 200
        assert sample_ids(dispatcher) == ["t2"]
        response = await client.delete(f"{DATA}/t2", headers=AUTH)
        assert response.status == 200
        assert sample_ids(dispatcher) == []
        # The scenario's artifacts are in the data store too, as artifact items.
        response = await client.get(f"{DATA}?kind=trajectory", headers=AUTH)
        assert [item["id"] for item in (await response.json())["items"]] == ["t1"]
        response = await client.get(f"{DATA}/t1", headers=AUTH)
        assert (await response.json())["content"] == atif("t1")
        assert (await client.get(f"{DATA}/t2", headers=AUTH)).status == 404

    served(dispatcher, check)
