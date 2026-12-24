"""The data routes (RFC #1028): each scenario uses only the items of its owner."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import ssl
import tarfile
import threading
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

import certifi
import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.harbor_tasks import task_for
from tests.support.runtime_stubs import StubFacts
from tests.support.trajectory_uploads import (
    TOKEN,
    dispatcher_for,
    served,
    trajectory_lines,
    upload_live,
    upload_trajectories,
)

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.settings import ServiceSettings
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.data_access import DataAccess
from reef.control.operations import data as data_operations
from reef.control.workers.data_sync import DataSyncWorker
from reef.core.http.auth import BearerTokenAuthorizer, Caller, RequestAuthorizer
from reef.core.http.routes import PublicRoute, RouteTarget
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.data import DATA_SYNC_QUEUE
from reef.core.work.queue import WorkItem
from reef.data.http_client import DataClient
from reef.deploy.server.startup import data_credentials
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.service.records import ServiceRecordReader, TrainerRecords
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.items import ItemNotFoundError, StoredItem
from reef.storage.data.queries import ItemFilter
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import GenerationState, TaskStoreError, TaskStoreReads
from reef.storage.scenario import data_service
from reef.storage.scenario.data_service import (
    DataServiceCredentials,
    DataServiceReads,
    ServiceSampleListing,
    ServiceTaskReads,
    ServiceTaskStoreReads,
    StaticDataServiceCredentials,
    read_json,
)
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_a_scenario_created_with_an_owner_uses_that_owners_items_only(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        assert response.status == 201, await response.text()
        assert (await response.json())["owner"] == "acme"
        created = await upload_trajectories(client, AUTH, "t1", scenario="math", base="/reef/namespaces/acme/data")
        assert created.status == 201, await created.text()
        listing = await (await client.get("/reef/scenarios/math/samples", headers=AUTH)).json()
        assert [sample["sample_id"] for sample in listing["samples"]] == ["t1"]
        # Another owner's items cannot name the scenario.
        refused = await upload_trajectories(client, AUTH, "t2", scenario="math", base="/reef/namespaces/globex/data")
        assert refused.status == 400
        assert "has the owner 'acme'" in await refused.text()
        # The owner is set at creation: a scenario that holds data keeps it.
        moved = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "globex"})
        assert moved.status == 400
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "x", "owner": "a/b"})).status == 400

    served(dispatcher, check)


def test_a_query_pages_by_sequence_and_a_task_item_reads_without_content(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path / "tasks"), arcname="task-a")

    async def check(client: TestClient) -> None:
        base = "/reef/namespaces/acme/data"
        await upload_trajectories(client, AUTH, "t1", "t2", "t3", scenario=None, base=base)
        response = await client.post(
            f"{base}/tasks", headers={**AUTH, "Content-Type": "application/gzip"}, data=buffer.getvalue()
        )
        assert response.status == 201, await response.text()
        first = await (await client.get(f"{base}?limit=2", headers=AUTH)).json()
        assert [item["id"] for item in first["items"]] == ["t1", "t2"]
        assert all("content" not in item for item in first["items"])
        # content=1 gives each item's content, as reading the item does.
        with_content = await (await client.get(f"{base}?limit=2&content=1", headers=AUTH)).json()
        t1 = await (await client.get(f"{base}/t1", headers=AUTH)).json()
        assert with_content["items"][0]["content"] == t1["content"] and t1["content"] is not None
        rest = await (await client.get(f"{base}?after={first['next']}", headers=AUTH)).json()
        assert ([item["id"] for item in rest["items"]], rest["next"]) == (["t3", "task-a"], None)
        tasks = await (await client.get(f"{base}?kind=task", headers=AUTH)).json()
        assert [item["id"] for item in tasks["items"]] == ["task-a"]
        task = await (await client.get(f"{base}/task-a", headers=AUTH)).json()
        assert (task["content"], task["metadata"]["kind"]) == (None, "task")
        # The uploads give no set_id, so the trajectories are in the group without a value.
        ungrouped = await (await client.get(f"{base}?kind=trajectory&group_key=set_id", headers=AUTH)).json()
        assert [item["id"] for item in ungrouped["items"]] == ["t1", "t2", "t3"]
        named = await (await client.get(f"{base}?group_key=set_id&group_value=a", headers=AUTH)).json()
        assert named["items"] == []
        for query in (
            "?kind=dataset",
            "?after=x",
            "?limit=0",
            "?content=2",
            "?content=yes",
            "?group_value=a",
            "?group_key=set.id",
        ):
            assert (await client.get(base + query, headers=AUTH)).status == 400, query
        assert (await client.delete(f"{base}/missing", headers=AUTH)).status == 404

    served(dispatcher, check)


def test_a_batch_read_and_a_count_answer_for_one_owner(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        assert response.status == 201, await response.text()
        base = "/reef/namespaces/acme/data"
        await upload_trajectories(client, AUTH, "t1", "t2", scenario="math", base=base)
        await upload_trajectories(client, AUTH, "t3", scenario=None, base=base)
        await upload_trajectories(client, AUTH, "g1", scenario=None, base="/reef/namespaces/globex/data")

        # A batch read gives the found items and the missing IDs, each in the order of the request. An item of
        # another owner is missing.
        read = await client.post(f"{base}/read", headers=AUTH, json={"ids": ["t3", "g1", "t1", "x"]})
        assert read.status == 200, await read.text()
        found = await read.json()
        assert (found["owner"], found["missing"]) == ("acme", ["g1", "x"])
        assert [item["id"] for item in found["items"]] == ["t3", "t1"]
        assert all("content" not in item for item in found["items"])
        with_content = await (
            await client.post(f"{base}/read", headers=AUTH, json={"ids": ["t1"], "content": True})
        ).json()
        t1 = await (await client.get(f"{base}/t1", headers=AUTH)).json()
        assert with_content["items"][0]["content"] == t1["content"] is not None
        unknown = [f"x{index}" for index in range(1000)]
        most = await (await client.post(f"{base}/read", headers=AUTH, json={"ids": unknown})).json()
        assert (most["items"], most["missing"]) == ([], unknown)
        for body in (
            {"ids": []},
            {"ids": [*unknown, "x1000"]},
            {"ids": ["t1", "t2", "t1"]},
            {"ids": ["t1", ""]},
            {"ids": [1]},
            {"ids": "t1"},
            {"ids": ["t1"], "content": 1},
            {"ids": ["t1"], "limit": 1},
        ):
            refused = await client.post(f"{base}/read", headers=AUTH, json=body)
            assert refused.status == 400, body
        assert (
            "repeated: ['t1']"
            in await (await client.post(f"{base}/read", headers=AUTH, json={"ids": ["t1", "t1"]})).text()
        )

        # A count is the length of the listing with the same filter, over all its pages.
        async def count(owner: str, body: dict) -> int:
            counted = await client.post(f"/reef/namespaces/{owner}/data/count", headers=AUTH, json=body)
            assert counted.status == 200, await counted.text()
            answer = await counted.json()
            assert answer["owner"] == owner
            return answer["count"]

        for body, listed in [
            ({"kind": "trajectory"}, ["t1", "t2", "t3"]),
            ({"kind": "trajectory", "scenario": "math"}, ["t1", "t2"]),
            ({"scenario": "math", "split": "train"}, ["t1", "t2"]),
            ({"scenario": "math", "split": "eval"}, []),
            ({"id_prefix": "t", "group_key": "set_id", "group_value": None}, ["t1", "t2", "t3"]),
            ({"kind": "record", "request_type": "report"}, []),
        ]:
            query = "&".join(f"{key}={value}" for key, value in body.items() if value is not None)
            page = await (await client.get(f"{base}?limit=1&{query}", headers=AUTH)).json()
            ids = [item["id"] for item in page["items"]]
            while page["next"] is not None:
                page = await (await client.get(f"{base}?limit=1&after={page['next']}&{query}", headers=AUTH)).json()
                ids += [item["id"] for item in page["items"]]
            assert ids == listed, (body, ids)
            assert await count("acme", body) == len(listed), body
        # The scenario's artifact is an item of the owner too.
        assert await count("acme", {}) == 4
        assert await count("globex", {}) == 1
        # Empty strings are omitted on count just as on GET data, except for group_key and group_value.
        for key in ("kind", "scenario", "split", "request_type", "benchmark", "trajectory_set", "id_prefix"):
            assert await count("acme", {key: ""}) == 4, key
            assert len((await (await client.get(f"{base}?{key}=", headers=AUTH)).json())["items"]) == 4, key
        assert await count("acme", {"group_key": "set_id", "group_value": ""}) == 0
        for body in (
            {"kind": "dataset"},
            {"kind": 1},
            {"split": "train"},
            {"scenario": "math", "split": "test"},
            {"request_type": "report"},
            {"group_key": ""},
            {"group_value": "a"},
            {"limit": 1},
        ):
            refused = await client.post(f"{base}/count", headers=AUTH, json=body)
            assert refused.status == 400, body
        for query in ("?split=train", "?scenario=math&split=test", "?request_type=report"):
            assert (await client.get(base + query, headers=AUTH)).status == 400, query

    served(dispatcher, check)


def test_a_delete_of_several_items_takes_them_out_of_their_scenario_until_a_restore(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def samples(client: TestClient) -> list[str]:
        page = await (await client.get("/reef/scenarios/math/samples", headers=AUTH)).json()
        return sorted(sample["sample_id"] for sample in page["samples"])

    async def check(client: TestClient) -> None:
        response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        assert response.status == 201, await response.text()
        base = "/reef/namespaces/acme/data"
        await upload_trajectories(client, AUTH, "t1", "t2", "t3", scenario="math", base=base)
        refusals = (
            ({"ids": ["t1", "gone"]}, 404),
            ({"ids": []}, 400),
            ({"ids": [1]}, 400),
            ({"ids": ["t1"], "x": 1}, 400),
        )
        for body, status in refusals:
            assert (await client.post(f"{base}/delete", headers=AUTH, json=body)).status == status, body
        assert await samples(client) == ["t1", "t2", "t3"]

        gone = await client.post(f"{base}/delete", headers=AUTH, json={"ids": ["t1", "t2"]})
        assert (gone.status, await gone.json()) == (200, {"owner": "acme", "deleted": 2, "synced": True})
        assert await samples(client) == ["t3"]
        restored = await client.post(
            "/reef/namespaces/acme/deleted-items/restore", headers=AUTH, json={"ids": ["t1", "t2"]}
        )
        assert restored.status == 200, await restored.text()
        assert await samples(client) == ["t1", "t2", "t3"]

    served(dispatcher, check)


def test_a_deleted_item_is_listed_restored_to_its_scenario_and_purged(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def samples(client: TestClient) -> list[str]:
        page = await (await client.get("/reef/scenarios/math/samples", headers=AUTH)).json()
        return [sample["sample_id"] for sample in page["samples"]]

    async def check(client: TestClient) -> None:
        response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        assert response.status == 201, await response.text()
        base, deleted = "/reef/namespaces/acme/data", "/reef/namespaces/acme/deleted-items"
        await upload_trajectories(client, AUTH, "t1", "t2", "t3", scenario="math", base=base)
        for item_id in ("t1", "t2"):
            gone = await client.delete(f"{base}/{item_id}", headers=AUTH)
            assert (await gone.json())["deleted"] is True
        assert (await client.get(f"{base}/t1", headers=AUTH)).status == 404
        assert await samples(client) == ["t3"]

        listing = await (await client.get(f"{deleted}?kind=trajectory&limit=1", headers=AUTH)).json()
        (newest,) = listing["items"]
        assert newest["id"] == "t2" and "content" not in newest
        assert newest["purge_at"] - newest["deleted_at"] == 30 * 24 * 3600
        assert listing["next"] == newest["sequence"]
        rest = await (await client.get(f"{deleted}?before={listing['next']}", headers=AUTH)).json()
        assert ([item["id"] for item in rest["items"]], rest["next"]) == (["t1"], None)
        for query in ("?kind=dataset", "?before=x", "?limit=0"):
            assert (await client.get(deleted + query, headers=AUTH)).status == 400, query

        restored = await client.post(f"{deleted}/restore", headers=AUTH, json={"ids": ["t1"]})
        assert restored.status == 200, await restored.text()
        receipt = await restored.json()
        assert ([item["id"] for item in receipt["items"]], receipt["synced"]) == (["t1"], True)
        assert sorted(await samples(client)) == ["t1", "t3"]
        assert (await client.get(f"{base}/t1", headers=AUTH)).status == 200
        for body, status in (({"ids": ["t1"]}, 404), ({"ids": []}, 400), ({"ids": ["t2"], "x": 1}, 400)):
            assert (await client.post(f"{deleted}/restore", headers=AUTH, json=body)).status == status, body

        purged = await client.delete(f"{deleted}/t2", headers=AUTH)
        assert await purged.json() == {"owner": "acme", "id": "t2", "purged": True}
        assert (await client.delete(f"{deleted}/t2", headers=AUTH)).status == 404
        assert (await (await client.get(deleted, headers=AUTH)).json())["items"] == []

    served(dispatcher, check)


def test_a_collection_names_benchmarks_and_a_scenario_holds_them(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    def archive(*names: str) -> bytes:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for port, name in enumerate(names, start=9000):
                tar.add(write_harbor_task(task_for(name, "record-1", port), tmp_path / name), arcname=name)
        return buffer.getvalue()

    async def check(client: TestClient) -> None:
        base, stored = "/reef/namespaces/acme/data", "/reef/namespaces/acme/collections"
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        for names, benchmarks in ((("add", "sort"), ["full"]), (("sum",), ["extra"])):
            response = await client.post(
                f"{base}/tasks",
                params={"metadata": json.dumps({"benchmarks": benchmarks})},
                headers={**AUTH, "Content-Type": "application/gzip"},
                data=archive(*names),
            )
            assert response.status == 201, await response.text()
        # A task can be in two benchmarks.
        patch = {"ids": ["add"], "patch": {"benchmarks": ["full", "lite"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=patch)).status == 200
        listed = await (await client.get(f"{base}?benchmark=lite", headers=AUTH)).json()
        assert [item["id"] for item in listed["items"]] == ["add"]

        coding = {"benchmarks": ["lite", "full"]}
        saved = await client.put(f"{stored}/coding", headers=AUTH, json=coding)
        assert saved.status == 200, await saved.text()
        assert await saved.json() == {
            "owner": "acme",
            "name": "coding",
            "collections": [],
            "average": "task",
            "synced": True,
            **coding,
        }
        everything = {"benchmarks": ["extra"], "collections": ["coding"], "average": "benchmark"}
        assert (await client.put(f"{stored}/all", headers=AUTH, json=everything)).status == 200
        names = [entry["name"] for entry in (await (await client.get(stored, headers=AUTH)).json())["collections"]]
        assert names == ["all", "coding"]
        read = await (await client.get(f"{stored}/all", headers=AUTH)).json()
        assert read["benchmark_task_counts"] == [
            {"benchmark": "extra", "task_count": 1},
            {"benchmark": "lite", "task_count": 1},
            {"benchmark": "full", "task_count": 2},
        ]
        assert (read["task_count"], read["average"]) == (3, "benchmark")
        for name, body in (
            ("coding", {"collections": ["all"]}),
            ("open", {"collections": ["missing"]}),
            ("named", {"name": "other", "benchmarks": ["lite"]}),
        ):
            assert (await client.put(f"{stored}/{name}", headers=AUTH, json=body)).status == 400, name
        # A collection can be empty: it has no task, so it adds none to a scenario.
        assert (await client.put(f"{stored}/empty", headers=AUTH, json={})).status == 200
        empty = await (await client.get(f"{stored}/empty", headers=AUTH)).json()
        assert (empty["benchmarks"], empty["collections"], empty["task_count"]) == ([], [], 0)
        summary = await (await client.get(stored, params={"counts": "true"}, headers=AUTH)).json()
        assert [(row["name"], row["benchmark_count"], row["task_count"]) for row in summary["collections"]] == [
            ("all", 3, 3),
            ("coding", 2, 2),
            ("empty", 0, 0),
        ]
        assert (await client.delete(f"{stored}/empty", headers=AUTH)).status == 200

        added = await client.post(
            f"{stored}/coding/scenarios", headers=AUTH, json={"scenario": "math", "split": "eval"}
        )
        assert added.status == 200, await added.text()
        receipt = await added.json()
        assert (receipt["task_count"], receipt["synced"]) == (2, True)
        assert receipt["holds"] == [
            {
                "scenario": "math",
                "kind": "benchmark",
                "name": "lite",
                "split": "eval",
                "item_count": 1,
                "via": "coding",
            },
            {
                "scenario": "math",
                "kind": "benchmark",
                "name": "full",
                "split": "eval",
                "item_count": 2,
                "via": "coding",
            },
        ]
        # The scenario holds the collection, so it uses the tasks of its benchmarks, and no task item changed.
        used = await (await client.get(f"{base}?kind=task&scenario=math", headers=AUTH)).json()
        assert {item["id"]: item["metadata"]["scenarios"] for item in used["items"]} == {"add": {}, "sort": {}}
        held = "/reef/namespaces/acme/scenarios/math/benchmarks"
        holds = await (await client.get(held, headers=AUTH)).json()
        assert (holds["kind"], holds["holds"]) == ("benchmark", [])
        held_collections = "/reef/namespaces/acme/scenarios/math/collections"
        holds = await (await client.get(held_collections, headers=AUTH)).json()
        assert holds["holds"] == [
            {"scenario": "math", "kind": "collection", "name": "coding", "split": "eval", "item_count": 2, "via": None}
        ]
        # A task in two held benchmarks is used once through each.
        tasks = (await (await client.get("/reef/scenarios/math/tasks", headers=AUTH)).json())["tasks"]
        assert sorted((task["name"], task["split"], task["benchmark"]) for task in tasks) == [
            ("add", "eval", "full"),
            ("add", "eval", "lite"),
            ("sort", "eval", "full"),
        ]

        # A client holds and releases one benchmark; a task that joins a held benchmark joins the scenario.
        one = await client.put(f"{held}/extra", headers=AUTH, json={"split": "eval"})
        assert one.status == 200, await one.text()
        assert await one.json() == {
            "owner": "acme",
            "scenario": "math",
            "kind": "benchmark",
            "name": "extra",
            "split": "eval",
            "item_count": 1,
            "via": None,
            "synced": True,
        }
        joined = {"ids": ["sort"], "patch": {"benchmarks": ["full", "extra"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=joined)).status == 200
        tasks = (await (await client.get("/reef/scenarios/math/tasks", headers=AUTH)).json())["tasks"]
        assert [(task["name"], task["benchmark"]) for task in tasks][-1] == ("sort", "extra")
        # A release names its split: the benchmark can be held in the other one too.
        assert (await client.delete(f"{held}/extra", headers=AUTH)).status == 400
        assert (await (await client.delete(f"{held}/extra?split=train", headers=AUTH)).json())["released"] is False
        released = await (await client.delete(f"{held}/extra?split=eval", headers=AUTH)).json()
        assert (released["split"], released["released"], released["synced"]) == ("eval", True, True)
        assert (await (await client.delete(f"{held}/extra?split=eval", headers=AUTH)).json())["released"] is False
        tasks = (await (await client.get("/reef/scenarios/math/tasks", headers=AUTH)).json())["tasks"]
        assert {task["benchmark"] for task in tasks} == {"full", "lite"}
        for body in ({"split": "dev"}, {"split": "eval", "more": 1}, {}):
            assert (await client.put(f"{held}/extra", headers=AUTH, json=body)).status == 400, body

        # A scenario holds trajectory sets too: it trains the trajectories of the set, with no mark on them.
        sets = "/reef/namespaces/acme/scenarios/math/trajectory-sets"
        await upload_trajectories(client, AUTH, "t1", "t2", scenario=None, base=base)
        named = {"ids": ["t1"], "patch": {"trajectory_sets": ["day-1"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=named)).status == 200
        one = await client.put(f"{sets}/day-1", headers=AUTH, json={})
        assert one.status == 200, await one.text()
        assert await one.json() == {
            "owner": "acme",
            "scenario": "math",
            "kind": "trajectory_set",
            "name": "day-1",
            "split": "train",
            "item_count": 1,
            "via": None,
            "synced": True,
        }
        # The body can name the one split of the answer.
        again = await client.put(f"{sets}/day-1", headers=AUTH, json={"split": "train"})
        assert again.status == 200 and await again.json() == await one.json()
        for body in ({"split": "eval"}, {"split": None}, {"split": "train", "more": 1}):
            refused = await client.put(f"{sets}/day-1", headers=AUTH, json=body)
            assert refused.status == 400 and "a trajectory set is held for training" in await refused.text()
        listed = await (await client.get(sets, headers=AUTH)).json()
        assert [(hold["name"], hold["item_count"]) for hold in listed["holds"]] == [("day-1", 1)]

        async def trajectories() -> list[tuple[str, str | None]]:
            page = await (await client.get("/reef/scenarios/math/samples", headers=AUTH)).json()
            return [(s["sample_id"], s["held_set"]) for s in page["samples"] if s["kind"] == "trajectory"]

        assert await trajectories() == [("t1", "day-1")]
        # A trajectory that joins the set joins the scenario, and the release of the set ends both uses.
        joined = {"ids": ["t2"], "patch": {"trajectory_sets": ["day-1", "day-2"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=joined)).status == 200
        assert await trajectories() == [("t1", "day-1"), ("t2", "day-1")]
        # The owner's trajectory sets, in name order, and the trajectories of one set.
        listed = await (await client.get(f"{base}/sets/trajectory_set", headers=AUTH)).json()
        assert [(found["name"], found["item_count"]) for found in listed["sets"]] == [("day-1", 2), ("day-2", 1)]
        assert listed["next_name"] is None
        # A page of one set gives the name of its set as the cursor of the next page.
        tied = {"ids": ["t2"], "patch": {"trajectory_sets": ["day-1", "day-2", "day-3"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=tied)).status == 200
        names, page_query = [], ""
        while True:
            page = await (await client.get(f"{base}/sets/trajectory_set?limit=1{page_query}", headers=AUTH)).json()
            names += [found["name"] for found in page["sets"]]
            if page["next_name"] is None:
                break
            page_query = f"&after_name={page['next_name']}"
        assert names == ["day-1", "day-2", "day-3"]
        # The cursor of the earlier order is refused, so an earlier client misses no set.
        for earlier in ("before=5", "before=5&before_name=day-2"):
            assert (await client.get(f"{base}/sets/trajectory_set?{earlier}", headers=AUTH)).status == 400
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=joined)).status == 200
        members = await (await client.get(f"{base}?trajectory_set=day-1", headers=AUTH)).json()
        assert [item["id"] for item in members["items"]] == ["t1", "t2"]
        # The trajectory before t2 in the set, and the items of an ID prefix.
        before = members["items"][1]["sequence"]
        earlier = await (await client.get(f"{base}?trajectory_set=day-1&before={before}&limit=1", headers=AUTH)).json()
        assert ([item["id"] for item in earlier["items"]], earlier["next"]) == (
            ["t1"],
            members["items"][0]["sequence"],
        )
        prefixed = await (await client.get(f"{base}?kind=trajectory&id_prefix=t2", headers=AUTH)).json()
        assert [item["id"] for item in prefixed["items"]] == ["t2"]
        assert (await client.get(f"{base}/sets/trajectory", headers=AUTH)).status == 400
        assert (await (await client.delete(f"{sets}/day-1", headers=AUTH)).json())["released"] is True
        assert await trajectories() == []
        bad_split = {"scenario": "math", "split": "dev"}
        assert (await client.post(f"{stored}/coding/scenarios", headers=AUTH, json=bad_split)).status == 400
        assert (await client.post(f"{stored}/coding/scenarios", headers=AUTH, json={"scenario": "math"})).status == 400

        # A collection that another one names or a scenario holds stays; a deleted collection changes no task.
        assert (await client.delete(f"{stored}/coding", headers=AUTH)).status == 400
        assert (await client.delete(f"{stored}/all", headers=AUTH)).status == 200
        assert (await client.delete(f"{stored}/coding", headers=AUTH)).status == 400
        released = await (await client.delete(f"{held_collections}/coding?split=eval", headers=AUTH)).json()
        assert released["released"] is True
        assert (await client.delete(f"{stored}/coding", headers=AUTH)).status == 200
        for method in ("GET", "DELETE"):
            assert (await client.request(method, f"{stored}/coding", headers=AUTH)).status == 404
        missing = {"scenario": "math", "split": "eval"}
        assert (await client.post(f"{stored}/coding/scenarios", headers=AUTH, json=missing)).status == 404
        assert len((await (await client.get(f"{base}?benchmark=full", headers=AUTH)).json())["items"]) == 2

    served(dispatcher, check)


def test_a_scenario_that_holds_a_collection_follows_a_change_to_the_collection(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for port, name in enumerate(("add", "sort", "sum"), start=9000):
            tar.add(write_harbor_task(task_for(name, "record-1", port), tmp_path / name), arcname=name)

    async def check(client: TestClient) -> None:
        base, stored = "/reef/namespaces/acme/data", "/reef/namespaces/acme/collections"
        held = "/reef/namespaces/acme/scenarios/math/collections"
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        response = await client.post(
            f"{base}/tasks", headers={**AUTH, "Content-Type": "application/gzip"}, data=buffer.getvalue()
        )
        assert response.status == 201, await response.text()
        for item_id, benchmarks in (("add", ["lite"]), ("sort", ["full"]), ("sum", ["extra"])):
            patch = {"ids": [item_id], "patch": {"benchmarks": benchmarks}}
            assert (await client.post(f"{base}/metadata", headers=AUTH, json=patch)).status == 200
        assert (await client.put(f"{stored}/inner", headers=AUTH, json={"benchmarks": ["lite"]})).status == 200
        assert (await client.put(f"{stored}/outer", headers=AUTH, json={"collections": ["inner"]})).status == 200

        async def benchmarks() -> list[tuple[str, str]]:
            tasks = (await (await client.get("/reef/scenarios/math/tasks", headers=AUTH)).json())["tasks"]
            return sorted((task["name"], task["benchmark"]) for task in tasks)

        hold = await client.put(f"{held}/outer", headers=AUTH, json={"split": "eval"})
        assert hold.status == 200, await hold.text()
        assert (await hold.json())["item_count"] == 1
        assert await benchmarks() == [("add", "lite")]
        # A benchmark that joins a collection under the held one joins the scenario, and the save syncs it.
        saved = await client.put(f"{stored}/inner", headers=AUTH, json={"benchmarks": ["lite", "full"]})
        assert (await saved.json())["synced"] is True
        assert await benchmarks() == [("add", "lite"), ("sort", "full")]
        # A benchmark that leaves it leaves the scenario. A call of the collection route again changes nothing.
        await client.put(f"{stored}/inner", headers=AUTH, json={"benchmarks": ["full"]})
        assert await benchmarks() == [("sort", "full")]
        again = await client.post(
            f"{stored}/outer/scenarios", headers=AUTH, json={"scenario": "math", "split": "eval"}
        )
        assert (await again.json())["holds"] == [
            {"scenario": "math", "kind": "benchmark", "name": "full", "split": "eval", "item_count": 1, "via": "outer"}
        ]
        listed = await (await client.get(held, headers=AUTH)).json()
        assert [(hold["name"], hold["split"]) for hold in listed["holds"]] == [("outer", "eval")]

        # A held collection stays, and a scenario cannot hold an unknown collection or one in another split.
        assert (await client.delete(f"{stored}/outer", headers=AUTH)).status == 400
        assert (await client.put(f"{held}/missing", headers=AUTH, json={"split": "eval"})).status == 404
        assert (await client.put(f"{held}/outer", headers=AUTH, json={"split": "dev"})).status == 400
        assert (await client.delete(f"{held}/outer", headers=AUTH)).status == 400
        released = await (await client.delete(f"{held}/outer?split=eval", headers=AUTH)).json()
        assert (released["released"], released["synced"]) == (True, True)
        assert await benchmarks() == []
        assert (await client.delete(f"{stored}/outer", headers=AUTH)).status == 200

        # The collection route holds a collection without a benchmark, and a benchmark that joins it later.
        assert (await client.put(f"{stored}/later", headers=AUTH, json={})).status == 200
        empty = await client.post(
            f"{stored}/later/scenarios", headers=AUTH, json={"scenario": "math", "split": "eval"}
        )
        assert empty.status == 200, await empty.text()
        assert ((await empty.json())["holds"], (await empty.json())["task_count"]) == ([], 0)
        await client.put(f"{stored}/later", headers=AUTH, json={"benchmarks": ["extra"]})
        assert await benchmarks() == [("sum", "extra")]

    served(dispatcher, check)


def test_a_list_change_moves_trajectories_in_and_out_of_a_held_set(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        base, lists = "/reef/namespaces/acme/data", "/reef/namespaces/acme/data/metadata/lists"
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        await upload_trajectories(client, AUTH, "t1", "t2", scenario=None, base=base)
        held = await client.put("/reef/namespaces/acme/scenarios/math/trajectory-sets/day-1", headers=AUTH, json={})
        assert held.status == 200, await held.text()

        async def trajectories() -> list[tuple[str, str | None]]:
            page = await (await client.get("/reef/scenarios/math/samples", headers=AUTH)).json()
            return [(s["sample_id"], s["held_set"]) for s in page["samples"] if s["kind"] == "trajectory"]

        joined = {"ids": ["t1", "t2"], "lists": {"trajectory_sets": {"add": ["day-1"]}, "tags": {"add": ["new"]}}}
        response = await client.post(lists, headers=AUTH, json=joined)
        assert response.status == 200, await response.text()
        receipt = await response.json()
        assert receipt["synced"] is True
        assert [item["metadata"]["tags"] for item in receipt["items"]] == [["new"], ["new"]]
        assert await trajectories() == [("t1", "day-1"), ("t2", "day-1")]
        # A removal from the held set ends the use of t1 and keeps its other lists.
        left = {"ids": ["t1"], "lists": {"trajectory_sets": {"remove": ["day-1"]}}}
        (item,) = (await (await client.post(lists, headers=AUTH, json=left)).json())["items"]
        assert (item["metadata"]["trajectory_sets"], item["metadata"]["tags"]) == ([], ["new"])
        assert await trajectories() == [("t2", "day-1")]
        for body, status in (
            ({"ids": ["t1"], "lists": {"scenarios": {"add": ["math"]}}}, 400),
            ({"ids": ["t1"], "lists": {"tags": {"add": ["a"], "remove": ["a"]}}}, 400),
            ({"ids": ["t1"], "lists": {"tags": {}}}, 400),
            ({"ids": ["t1"], "lists": {}}, 400),
            ({"ids": ["t1"], "patch": {}}, 400),
            ({"ids": [["t1"]], "lists": {"tags": {"add": ["a"]}}}, 400),
            ({"ids": ["t1", "missing"], "lists": {"tags": {"add": ["a"]}}}, 404),
        ):
            assert (await client.post(lists, headers=AUTH, json=body)).status == status, body
        assert (await (await client.get(f"{base}/t1", headers=AUTH)).json())["metadata"]["tags"] == ["new"]

    served(dispatcher, check)


def test_the_holds_of_a_set_name_each_scenario_that_holds_it(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        holds = "/reef/namespaces/acme/holds"
        for scenario in ("math", "code"):
            await client.post("/reef/scenarios", headers=AUTH, json={"name": scenario, "owner": "acme"})
        stored = "/reef/namespaces/acme/collections"
        assert (await client.put(f"{stored}/inner", headers=AUTH, json={"benchmarks": ["lite"]})).status == 200
        assert (await client.put(f"{stored}/outer", headers=AUTH, json={"collections": ["inner"]})).status == 200
        for path in ("math/benchmarks/lite", "code/collections/outer"):
            held = await client.put(f"/reef/namespaces/acme/scenarios/{path}", headers=AUTH, json={"split": "eval"})
            assert held.status == 200, await held.text()

        found = await client.get(holds, params={"kind": "benchmark", "name": "lite"}, headers=AUTH)
        assert found.status == 200, await found.text()
        assert await found.json() == {
            "owner": "acme",
            "kind": "benchmark",
            "name": "lite",
            "holds": [
                {
                    "scenario": "code",
                    "kind": "benchmark",
                    "name": "lite",
                    "split": "eval",
                    "item_count": 0,
                    "via": "outer",
                },
                {
                    "scenario": "math",
                    "kind": "benchmark",
                    "name": "lite",
                    "split": "eval",
                    "item_count": 0,
                    "via": None,
                },
            ],
        }
        outer = await (await client.get(holds, params={"kind": "collection", "name": "outer"}, headers=AUTH)).json()
        assert [(hold["scenario"], hold["via"]) for hold in outer["holds"]] == [("code", None)]
        # An unknown set and another owner give no hold.
        unknown = await (await client.get(holds, params={"kind": "benchmark", "name": "full"}, headers=AUTH)).json()
        assert unknown["holds"] == []
        other = "/reef/namespaces/other/holds"
        isolated = await (await client.get(other, params={"kind": "benchmark", "name": "lite"}, headers=AUTH)).json()
        assert isolated == {"owner": "other", "kind": "benchmark", "name": "lite", "holds": []}
        for params in ({"kind": "benchmark"}, {"name": "lite"}, {"kind": "benchmarks", "name": "lite"}):
            assert (await client.get(holds, params=params, headers=AUTH)).status == 400, params

    served(dispatcher, check)


def test_saving_a_collection_checks_train_task_capability_of_holders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.control import dispatcher_settings
    from reef.control.operations.collections import add_to_scenario
    from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection

    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    stored = "/reef/namespaces/acme/collections"
    held = "/reef/namespaces/acme/scenarios/math/collections"
    original_check_use = dispatcher_settings.DispatcherSettings.check_use

    def refuse_train_tasks(self, scenario: str, trajectory: bool, train_task: bool) -> None:
        if train_task:
            raise ValueError(f"scenario {scenario!r} cannot train imported tasks")
        original_check_use(self, scenario, trajectory, train_task)

    async def check(client: TestClient) -> None:
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        assert (await client.put(f"{stored}/base", headers=AUTH, json={"benchmarks": ["lite", "full"]})).status == 200
        assert (await client.put(f"{held}/base", headers=AUTH, json={"split": "train"})).status == 200
        # Refuse adding a new benchmark when the holding scenario cannot train imported tasks.
        monkeypatch.setattr(dispatcher_settings.DispatcherSettings, "check_use", refuse_train_tasks)
        refused = await client.put(f"{stored}/base", headers=AUTH, json={"benchmarks": ["lite", "full", "extra"]})
        assert refused.status == 400
        assert "cannot train imported tasks" in await refused.text()
        current = await (await client.get(f"{stored}/base", headers=AUTH)).json()
        assert current["benchmarks"] == ["lite", "full"]
        # Partial removal (leaving a non-empty collection) still succeeds.
        partial = await client.put(f"{stored}/base", headers=AUTH, json={"benchmarks": ["lite"]})
        assert partial.status == 200, await partial.text()
        assert (await partial.json())["benchmarks"] == ["lite"]
        # A stale pre-read that still sees "lite" cannot re-add it under the write lock after a concurrent clear.
        assert dispatcher.data.store is not None
        original_read_all = dispatcher.data.store.task_collections.read_all
        stale = (TaskCollection("base", benchmarks=("lite",)),)
        dispatcher.data.store.task_collections.write("acme", TaskCollection("base", benchmarks=()))
        monkeypatch.setattr(dispatcher.data.store.task_collections, "read_all", lambda owner: stale)
        try:
            stale_refused = await client.put(f"{stored}/base", headers=AUTH, json={"benchmarks": ["lite"]})
        finally:
            monkeypatch.setattr(dispatcher.data.store.task_collections, "read_all", original_read_all)
        assert stale_refused.status == 400
        assert "cannot add benchmarks" in await stale_refused.text()
        assert (await (await client.get(f"{stored}/base", headers=AUTH)).json())["benchmarks"] == []
        # Clearing the collection still succeeds.
        removed = await client.put(f"{stored}/base", headers=AUTH, json={"benchmarks": []})
        assert removed.status == 200, await removed.text()
        # A stale empty expansion cannot add a child whose benchmarks grew before the write lock.
        assert (await client.put(f"{stored}/child", headers=AUTH, json={"benchmarks": []})).status == 200
        stale_empty = (TaskCollection("base"), TaskCollection("child"))
        dispatcher.data.store.task_collections.write("acme", TaskCollection("child", benchmarks=("lite",)))
        monkeypatch.setattr(dispatcher.data.store.task_collections, "read_all", lambda owner: stale_empty)
        try:
            empty_refused = await client.put(f"{stored}/base", headers=AUTH, json={"collections": ["child"]})
        finally:
            monkeypatch.setattr(dispatcher.data.store.task_collections, "read_all", original_read_all)
        assert empty_refused.status == 400
        assert "cannot add benchmarks" in await empty_refused.text()
        assert (await (await client.get(f"{stored}/base", headers=AUTH)).json())["collections"] == []
        # Eval-only holds still allow adding benchmarks.
        assert (await client.delete(f"{held}/base?split=train", headers=AUTH)).status == 200
        assert (await client.put(f"{held}/base", headers=AUTH, json={"split": "eval"})).status == 200
        allowed = await client.put(f"{stored}/base", headers=AUTH, json={"benchmarks": ["full"]})
        assert allowed.status == 200, await allowed.text()

        # A concurrent release and delete after hold() commits must not fail add_to_scenario with not-found.
        assert dispatcher.data.store is not None
        original_read_all = dispatcher.data.store.task_collections.read_all

        def raise_missing(owner: str):
            raise CollectionNotFoundError("deleted after hold")

        monkeypatch.setattr(dispatcher.data.store.task_collections, "read_all", raise_missing)
        try:
            result = add_to_scenario(dispatcher.data, "acme", "base", {"scenario": "math", "split": "eval"})
        finally:
            monkeypatch.setattr(dispatcher.data.store.task_collections, "read_all", original_read_all)
        assert result["holds"] == [] and result["synced"] is True

    served(dispatcher, check)


def test_a_list_removal_syncs_the_holders_of_the_set_that_another_writer_added_after_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    read_items, sync = data_operations.touched_items, data_operations.sync_touched
    synced: list[set[str]] = []

    def read_before_the_add(store: DataStore, owner: str, ids: Sequence[object]) -> list[StoredItem]:
        # The read of the removal sees t1 as it was before another request added it to day-1.
        return [
            replace(item, metadata={**item.metadata, "trajectory_sets": []}) for item in read_items(store, owner, ids)
        ]

    def recorded_sync(data: DataAccess, owner: str, scenarios: Iterable[str], *, wait: bool = True) -> bool:
        synced.append(set(scenarios))
        return sync(data, owner, synced[-1], wait=wait)

    async def check(client: TestClient) -> None:
        base, lists = "/reef/namespaces/acme/data", "/reef/namespaces/acme/data/metadata/lists"
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        await upload_trajectories(client, AUTH, "t1", scenario=None, base=base)
        await client.put("/reef/namespaces/acme/scenarios/math/trajectory-sets/day-1", headers=AUTH, json={})
        added = {"ids": ["t1"], "lists": {"trajectory_sets": {"add": ["day-1"]}}}
        assert (await client.post(lists, headers=AUTH, json=added)).status == 200
        monkeypatch.setattr(data_operations, "touched_items", read_before_the_add)
        monkeypatch.setattr(data_operations, "sync_touched", recorded_sync)
        removed = {"ids": ["t1"], "lists": {"trajectory_sets": {"remove": ["day-1"]}}}
        response = await client.post(lists, headers=AUTH, json=removed)
        assert response.status == 200, await response.text()
        assert (await response.json())["items"][0]["metadata"]["trajectory_sets"] == []
        assert synced == [{"math"}]

    served(dispatcher, check)


def test_a_metadata_change_syncs_only_the_scenarios_whose_uses_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    request_sync = data_operations.request_data_sync
    run_sync = DataSyncWorker.run_item
    requested: list[str] = []
    queued: list[WorkItem] = []
    gate = threading.Event()
    gate.set()

    def recorded_request(queue: WorkQueue, owner: str, scenario: str) -> WorkItem:
        requested.append(scenario)
        item = request_sync(queue, owner, scenario)
        queued.append(item)
        return item

    def gated_run_item(self: DataSyncWorker, item: WorkItem, lease_lost: threading.Event):
        gate.wait(timeout=10.0)
        return run_sync(self, item, lease_lost)

    async def check(client: TestClient) -> None:
        base = "/reef/namespaces/acme/data"
        holds = "/reef/namespaces/acme/scenarios/{}/trajectory-sets/{}"
        for scenario, held in (("math", "day-1"), ("review", "day-2")):
            await client.post("/reef/scenarios", headers=AUTH, json={"name": scenario, "owner": "acme"})
            assert (await client.put(holds.format(scenario, held), headers=AUTH, json={})).status == 200
        await upload_trajectories(client, AUTH, "t1", scenario=None, base=base)
        joined = {"ids": ["t1"], "lists": {"trajectory_sets": {"add": ["day-1"]}}}
        assert (await client.post(f"{base}/metadata/lists", headers=AUTH, json=joined)).status == 200
        monkeypatch.setattr(data_operations, "request_data_sync", recorded_request)

        async def syncs_of(route: str, body: dict[str, object]) -> list[str]:
            requested.clear()
            response = await client.post(f"{base}/{route}", headers=AUTH, json=body)
            assert response.status == 200, await response.text()
            assert (await response.json())["synced"] is True
            return sorted(requested)

        # A patch that touches no scenario or set, and a list change of a list that is no set, sync nothing.
        assert await syncs_of("metadata", {"ids": ["t1"], "patch": {"tags": ["new"]}}) == []
        tagged = {"ids": ["t1"], "lists": {"tags": {"add": ["new"]}}}
        assert await syncs_of("metadata/lists", tagged) == []
        assert await syncs_of("metadata/lists", tagged) == []
        # A list change of a set syncs only the holders of the sets that it names, also when it changes no item.
        add_day_2 = {**joined, "lists": {"trajectory_sets": {"add": ["day-2"]}}}
        assert await syncs_of("metadata/lists", add_day_2) == ["review"]
        assert await syncs_of("metadata/lists", add_day_2) == ["review"]
        # A patch naming scenarios syncs those scenarios, not unrelated holders of the item, also on repeat.
        assigned = {"ids": ["t1"], "patch": {"scenarios": {"math": "train"}}}
        assert await syncs_of("metadata", assigned) == ["math"]
        assert await syncs_of("metadata", assigned) == ["math"]
        # A merge patch naming sets syncs the holders of the named sets.
        both = {"ids": ["t1"], "patch": {"trajectory_sets": ["day-1", "day-2"]}}
        assert await syncs_of("metadata", both) == ["math", "review"]

        # Without a wait, the response returns before the sync ends, and the sync is still requested.
        monkeypatch.setattr(DataSyncWorker, "run_item", gated_run_item)
        queued.clear()
        gate.clear()
        try:
            requested.clear()
            unassigned = {"ids": ["t1"], "patch": {"scenarios": {"math": None}}, "wait": False}
            response = await client.post(f"{base}/metadata", headers=AUTH, json=unassigned)
            assert response.status == 200, await response.text()
            assert (await response.json())["synced"] is False
            assert requested == ["math"]
            requested.clear()
            left = {"ids": ["t1"], "lists": {"trajectory_sets": {"remove": ["day-1"]}}, "wait": False}
            response = await client.post(f"{base}/metadata/lists", headers=AUTH, json=left)
            assert response.status == 200, await response.text()
            assert (await response.json())["synced"] is False
            assert requested == ["math"]
        finally:
            gate.set()
        assert queued
        deadline = asyncio.get_running_loop().time() + 5.0
        while True:
            pending = [
                item
                for item in queued
                if (current := dispatcher.coordination.work_queue.read(DATA_SYNC_QUEUE, item.id)) is not None
                and not current.final
            ]
            if not pending:
                break
            assert asyncio.get_running_loop().time() < deadline, pending
            await asyncio.sleep(0.05)
        # An empty scenario name is refused before committing any other metadata field.
        bad_scenario = {"ids": ["t1"], "patch": {"scenarios": {"": None}, "tags": ["unwritten"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=bad_scenario)).status == 400
        assert (await (await client.get(f"{base}/t1", headers=AUTH)).json())["metadata"]["tags"] == ["new"]
        for route, body in (("metadata", {**both, "wait": "no"}), ("metadata/lists", {**tagged, "wait": None})):
            assert (await client.post(f"{base}/{route}", headers=AUTH, json=body)).status == 400, body

    served(dispatcher, check)


def test_a_metadata_patch_syncs_named_targets_after_a_concurrent_removal_or_sync_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    read_items, request_sync = data_operations.touched_items, data_operations.request_data_sync
    requested: list[str] = []
    fail_once: list[bool] = []

    def recorded_request(queue: WorkQueue, owner: str, scenario: str) -> WorkItem:
        if fail_once:
            fail_once.pop()
            raise RuntimeError("queue unavailable")
        requested.append(scenario)
        return request_sync(queue, owner, scenario)

    def read_with_stale_assignment(store: DataStore, owner: str, ids: Sequence[object]) -> list[StoredItem]:
        # Pretend the pre-read still saw math/train and day-1 after another writer removed them.
        return [
            replace(
                item,
                metadata={
                    **item.metadata,
                    "scenarios": {**item.metadata.get("scenarios", {}), "math": "train"},
                    "trajectory_sets": ["day-1"],
                },
            )
            for item in read_items(store, owner, ids)
        ]

    async def check(client: TestClient) -> None:
        base = "/reef/namespaces/acme/data"
        holds = "/reef/namespaces/acme/scenarios/{}/trajectory-sets/{}"
        for scenario, held in (("math", "day-1"), ("review", "day-2")):
            await client.post("/reef/scenarios", headers=AUTH, json={"name": scenario, "owner": "acme"})
            assert (await client.put(holds.format(scenario, held), headers=AUTH, json={})).status == 200
        await upload_trajectories(client, AUTH, "t1", scenario=None, base=base)
        monkeypatch.setattr(data_operations, "request_data_sync", recorded_request)

        # Concurrent removal between pre-read and write: restoring math/train and day-1 still syncs math.
        monkeypatch.setattr(data_operations, "touched_items", read_with_stale_assignment)
        for patch in ({"scenarios": {"math": "train"}}, {"trajectory_sets": ["day-1"]}):
            requested.clear()
            response = await client.post(f"{base}/metadata", headers=AUTH, json={"ids": ["t1"], "patch": patch})
            assert response.status == 200, await response.text()
            assert (await response.json())["synced"] is True
            assert requested == ["math"]

        # Failed sync enqueue after store.update commits: retrying the same request still syncs.
        monkeypatch.setattr(data_operations, "touched_items", read_items)
        for patch, target in (
            ({"scenarios": {"review": "train"}}, "review"),
            ({"trajectory_sets": ["day-2"]}, "review"),
        ):
            fail_once.append(True)
            requested.clear()
            first = await client.post(f"{base}/metadata", headers=AUTH, json={"ids": ["t1"], "patch": patch})
            assert first.status == 500
            retry = await client.post(f"{base}/metadata", headers=AUTH, json={"ids": ["t1"], "patch": patch})
            assert retry.status == 200, await retry.text()
            assert (await retry.json())["synced"] is True
            assert requested == [target]

    served(dispatcher, check)


def test_a_stored_set_is_made_found_by_its_source_and_updated(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        base = "/reef/namespaces/acme/data"
        sets = f"{base}/sets/trajectory_set"
        body = {
            "source_key": "evaluation:e1",
            "attributes": {"title": "E1 rollouts", "source": {"kind": "evaluation"}},
        }
        made = await client.post(sets, headers=AUTH, json=body)
        assert made.status == 201, await made.text()
        stored_etag = made.headers["ETag"]
        stored_instance, stored_rev = stored_etag.strip('"').split(":")
        assert stored_etag == f'"{stored_instance}:1"' and stored_rev == "1"
        stored = await made.json()
        assert stored["instance_id"] == stored_instance
        assert stored["owner"] == "acme" and stored["kind"] == "trajectory_set" and len(stored["name"]) == 36
        assert stored["source_key"] == "evaluation:e1" and stored["attributes"] == body["attributes"]
        assert stored["revision"] == 1
        # A second create of the source answers the set that exists, and writes nothing.
        again = await client.post(sets, headers=AUTH, json={"source_key": "evaluation:e1"})
        assert again.status == 200 and again.headers["ETag"] == stored_etag and await again.json() == stored
        # The listing shows the stored set without an item, and its filters find it by source key or by name.
        listed_stored = {
            **{key: stored[key] for key in stored if key != "owner"},
            "item_count": 0,
            "first_sequence": None,
            "last_sequence": None,
            "metadata": None,
        }
        found = await (await client.get(f"{sets}?source_key=evaluation:e1", headers=AUTH)).json()
        assert found == {"owner": "acme", "sets": [listed_stored], "next_name": None}
        assert (await (await client.get(f"{sets}?source_key=evaluation:e2", headers=AUTH)).json())["sets"] == []
        fetched = await client.get(f"{sets}/{stored['name']}", headers=AUTH)
        assert fetched.status == 200 and fetched.headers["ETag"] == stored_etag and await fetched.json() == stored
        named = await (await client.get(f"{sets}?name=none&name={stored['name']}", headers=AUTH)).json()
        assert named == found
        assert await (await client.get(sets, headers=AUTH)).json() == found
        many = "&".join(f"name=n{index}" for index in range(1001))
        assert (await client.get(f"{sets}?{many}", headers=AUTH)).status == 400

        # An item joins the set by its name. A set that only its items name is in the listing too.
        await upload_trajectories(client, AUTH, "t1", "t2", scenario=None, base=base)
        joined = {"ids": ["t1"], "patch": {"trajectory_sets": [stored["name"]]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=joined)).status == 200
        plain = {"ids": ["t2"], "patch": {"trajectory_sets": ["day/1"]}}
        assert (await client.post(f"{base}/metadata", headers=AUTH, json=plain)).status == 200
        listing = await (await client.get(sets, headers=AUTH)).json()
        assert listing.keys() == found.keys()
        listed = listing["sets"]
        assert [(each["kind"], each["name"], each["item_count"], each["source_key"]) for each in listed] == sorted(
            [("trajectory_set", "day/1", 1, None), ("trajectory_set", stored["name"], 1, "evaluation:e1")]
        )
        by_name = {each["name"]: each for each in listed}
        assert by_name["day/1"]["attributes"] is None and by_name["day/1"]["created_at"] is None
        assert by_name["day/1"]["revision"] is None
        assert by_name[stored["name"]]["attributes"] == body["attributes"]
        assert by_name[stored["name"]]["created_at"] == stored["created_at"]
        assert by_name[stored["name"]]["revision"] == 1
        named = await (await client.get(f"{sets}?name=day/1", headers=AUTH)).json()
        assert [(each["name"], each["item_count"]) for each in named["sets"]] == [("day/1", 1)]

        # A set that only its items name has no stored set until a create gives it one, under its own name.
        assert (await client.get(f"{sets}/day/1", headers=AUTH)).status == 404
        # Deleting an implicit set with items fails with 409 without If-Match and 412 with If-Match.
        implicit_conflict = await client.delete(f"{sets}/day/1", headers=AUTH)
        assert implicit_conflict.status == 409
        assert (await implicit_conflict.json())["error"]["code"] == "set_in_use"
        implicit_stale = await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": '"abc:1"'})
        assert implicit_stale.status == 412
        assert (await implicit_stale.json())["error"]["code"] == "precondition_failed"

        named = await client.post(sets, headers=AUTH, json={"name": "day/1"})
        day_etag_1 = named.headers["ETag"]
        day_instance = day_etag_1.strip('"').split(":")[0]
        assert named.status == 201 and day_etag_1 == f'"{day_instance}:1"' and (await named.json())["name"] == "day/1"
        day_etag_2 = f'"{day_instance}:2"'
        day_etag_3 = f'"{day_instance}:3"'
        changed = await client.put(f"{sets}/day/1", headers=AUTH, json={"attributes": {"title": "Day 1"}})
        assert changed.status == 200 and changed.headers["ETag"] == day_etag_2
        changed_body = await changed.json()
        assert changed_body["attributes"] == {"title": "Day 1"} and changed_body["revision"] == 2
        fetched_day = await client.get(f"{sets}/day/1", headers=AUTH)
        assert fetched_day.status == 200 and fetched_day.headers["ETag"] == day_etag_2
        assert (await fetched_day.json())["attributes"] == {"title": "Day 1"}

        # Matching If-Match advances revision; stale If-Match answers 412 precondition_failed.
        matched = await client.put(
            f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_2}, json={"attributes": {"title": "Day 1 v3"}}
        )
        assert matched.status == 200 and matched.headers["ETag"] == day_etag_3
        assert (await matched.json())["revision"] == 3
        stale = await client.put(
            f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_2}, json={"attributes": {"title": "Stale"}}
        )
        assert stale.status == 412
        stale_error = (await stale.json())["error"]
        assert stale_error["code"] == "precondition_failed" and stale_error["retryable"] is False

        # Malformed If-Match headers answer 400 on both PUT and DELETE.
        for bad_etag in (
            'W/"abc:3"',
            "abc:3",
            '"3"',
            '"abc:0"',
            '"abc:-1"',
            '"abc:01"',
            '"bad/id:3"',
            '"abc:1:2"',
            "*",
            '"abc:3", "abc:4"',
            "",
        ):
            bad_put = await client.put(
                f"{sets}/day/1", headers={**AUTH, "If-Match": bad_etag}, json={"attributes": {}}
            )
            assert bad_put.status == 400, bad_etag
            bad_delete = await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": bad_etag})
            assert bad_delete.status == 400, bad_etag
        dup_headers = [("Authorization", AUTH["Authorization"]), ("If-Match", day_etag_3), ("If-Match", day_etag_3)]
        assert (await client.delete(f"{sets}/day/1", headers=dup_headers)).status == 400
        assert (await client.put(f"{sets}/day/1", headers=dup_headers, json={"attributes": {}})).status == 400

        absent_put = await client.put(f"{sets}/unknown", headers=AUTH, json={"attributes": {}})
        assert absent_put.status == 404 and (await absent_put.json())["error"]["code"] == "set_not_found"
        absent_put_conditional = await client.put(
            f"{sets}/unknown", headers={**AUTH, "If-Match": '"abc:1"'}, json={"attributes": {}}
        )
        assert absent_put_conditional.status == 412
        absent_put_error = (await absent_put_conditional.json())["error"]
        assert absent_put_error["code"] == "precondition_failed" and absent_put_error["retryable"] is False
        assert (await client.put(f"{sets}/day/1", headers=AUTH, json={"title": "x"})).status == 400
        assert (await client.post(sets, headers=AUTH, json={"title": "x"})).status == 400
        assert (await client.post(sets, headers=AUTH, json={"attributes": {"title": ""}})).status == 400
        both = {"name": "day/1", "source_key": "evaluation:e1"}
        assert (await client.post(sets, headers=AUTH, json=both)).status == 400
        assert (await client.post(f"{base}/sets/group", headers=AUTH, json={})).status == 400
        assert (await client.post(sets, json={})).status == 401

        # Guarded DELETE: 404 when absent without If-Match, 412 when absent with If-Match or stale validator,
        # 409 while non-empty, 200 once empty.
        assert (await client.delete(f"{sets}/missing", headers=AUTH)).status == 404
        absent_conditional = await client.delete(f"{sets}/missing", headers={**AUTH, "If-Match": '"abc:1"'})
        assert absent_conditional.status == 412
        absent_error = (await absent_conditional.json())["error"]
        assert absent_error["code"] == "precondition_failed" and absent_error["retryable"] is False
        assert (await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_2})).status == 412
        non_empty = await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_3})
        assert non_empty.status == 409
        non_empty_error = (await non_empty.json())["error"]
        assert non_empty_error["code"] == "set_in_use" and non_empty_error["retryable"] is False
        assert (await client.delete(f"{base}/t2", headers=AUTH)).status == 200
        soft_deleted_block = await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_3})
        assert soft_deleted_block.status == 409
        soft_deleted_error = (await soft_deleted_block.json())["error"]
        assert soft_deleted_error["code"] == "set_in_use" and soft_deleted_error["retryable"] is False
        assert "restorable deleted item" in soft_deleted_error["message"]
        assert (await client.delete("/reef/namespaces/acme/deleted-items/t2", headers=AUTH)).status == 200
        deleted = await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_3})
        assert deleted.status == 200
        assert await deleted.json() == {"owner": "acme", "kind": "trajectory_set", "name": "day/1", "deleted": True}
        assert (await client.get(f"{sets}/day/1", headers=AUTH)).status == 404

        # Recreating the deleted name issues a new ETag; the prior incarnation's ETag gets 412 on PUT and DELETE.
        recreated = await client.post(sets, headers=AUTH, json={"name": "day/1", "attributes": {"title": "Fresh"}})
        assert recreated.status == 201 and recreated.headers["ETag"] != day_etag_1
        stale_put = await client.put(
            f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_1}, json={"attributes": {"title": "Clobber"}}
        )
        assert stale_put.status == 412 and (await stale_put.json())["error"]["code"] == "precondition_failed"
        stale_del = await client.delete(f"{sets}/day/1", headers={**AUTH, "If-Match": day_etag_1})
        assert stale_del.status == 412 and (await stale_del.json())["error"]["code"] == "precondition_failed"
        assert (await (await client.get(f"{sets}/day/1", headers=AUTH)).json())["attributes"] == {"title": "Fresh"}

        # Recipe round completion marker cannot be deleted; ordinary source_key sets can.
        marker = await client.post(sets, headers=AUTH, json={"name": "marker", "source_key": "recipe-round:s:run1:k1"})
        assert marker.status == 201
        marker_blocked = await client.delete(f"{sets}/marker", headers=AUTH)
        assert marker_blocked.status == 409 and (await marker_blocked.json())["error"]["code"] == "set_in_use"
        custom = await client.post(sets, headers=AUTH, json={"name": "custom", "source_key": "custom:1"})
        assert custom.status == 201
        assert (await client.delete(f"{sets}/custom", headers=AUTH)).status == 200

        # Guarded benchmark DELETE with direct hold, collection hold, collection reference, and unconditional delete.
        benchmarks = f"{base}/sets/benchmark"
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        assert (await client.post(benchmarks, headers=AUTH, json={"name": "b1"})).status == 201
        direct_hold = "/reef/namespaces/acme/scenarios/math/benchmarks/b1"
        assert (await client.put(direct_hold, headers=AUTH, json={"split": "eval"})).status == 200
        collections = "/reef/namespaces/acme/collections"
        assert (await client.put(f"{collections}/c1", headers=AUTH, json={"benchmarks": ["b1"]})).status == 200
        held = "/reef/namespaces/acme/scenarios/math/collections/c1"
        assert (await client.put(held, headers=AUTH, json={"split": "eval"})).status == 200
        blocked = await client.delete(f"{benchmarks}/b1", headers=AUTH)
        assert blocked.status == 409
        blocked_message = (await blocked.json())["error"]["message"]
        assert "held by scenario(s) math" in blocked_message
        assert "math (via c1)" in blocked_message
        assert (await client.delete(f"{direct_hold}?split=eval", headers=AUTH)).status == 200
        assert (await client.delete(f"{held}?split=eval", headers=AUTH)).status == 200
        assert (await client.delete(f"{benchmarks}/b1", headers=AUTH)).status == 409
        assert (await client.put(f"{collections}/c1", headers=AUTH, json={"benchmarks": []})).status == 200
        unconditional = await client.delete(f"{benchmarks}/b1", headers=AUTH)
        assert unconditional.status == 200
        assert await unconditional.json() == {"owner": "acme", "kind": "benchmark", "name": "b1", "deleted": True}

    served(dispatcher, check)


def test_an_item_write_and_a_hold_answer_412_for_a_set_instance_that_is_not_current(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path / "tasks"), arcname="task-a")

    async def check(client: TestClient) -> None:
        base = "/reef/namespaces/acme/data"
        await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "owner": "acme"})
        made = await client.post(f"{base}/sets/trajectory_set", headers=AUTH, json={"name": "day-1"})
        day = (await made.json())["instance_id"]
        assert made.headers["ETag"] == f'"{day}:1"'
        listed = await (await client.get(f"{base}/sets/trajectory_set", headers=AUTH)).json()
        assert [each["instance_id"] for each in listed["sets"]] == [day]

        async def upload(item_id: str, sets: list[str], set_instances: object) -> web.Response:
            metadata = {"kind": "trajectory", "trajectory_sets": sets}
            return await client.post(
                f"{base}/trajectories",
                headers={**AUTH, "Content-Type": "application/x-ndjson"},
                params={"metadata": json.dumps(metadata), "set_instances": json.dumps(set_instances)},
                data=trajectory_lines(item_id),
            )

        stored = await upload("t1", ["day-1"], {"trajectory_set": {"day-1": day}})
        assert stored.status == 201, await stored.text()
        for sets, set_instances in (
            (["day-1"], {"trajectory_set": {"day-1": "other"}}),
            (["day-2"], {"trajectory_set": {"day-2": day}}),
        ):
            refused = await upload("t2", sets, set_instances)
            assert refused.status == 412, await refused.text()
            error = (await refused.json())["error"]
            assert error["code"] == "precondition_failed" and error["retryable"] is False
        for sets, set_instances in (
            (["day-1"], {"trajectory_set": {"day-2": day}}),
            (["day-1"], {"group": {}}),
            (["day-1"], None),
        ):
            assert (await upload("t2", sets, set_instances)).status == 400
        listing = await (await client.get(base, params={"kind": "trajectory"}, headers=AUTH)).json()
        assert [item["id"] for item in listing["items"]] == ["t1"]
        # A record or an artifact is in no set, so a create of them names no set instance.
        record = {**record_item_body("r1", "q", {}), "set_instances": {"trajectory_set": {"day-1": day}}}
        refused = await client.post(base, headers=AUTH, json=record)
        assert refused.status == 400 and "no item of the write is in" in await refused.text()

        lite = (await (await client.post(f"{base}/sets/benchmark", headers=AUTH, json={"name": "lite"})).json())[
            "instance_id"
        ]
        # A malformed list of benchmarks is refused as without set_instances.
        for benchmarks, instance_id, status in ((None, lite, 400), (["lite"], "other", 412), (["lite"], lite, 201)):
            uploaded = await client.post(
                f"{base}/tasks",
                headers={**AUTH, "Content-Type": "application/gzip"},
                params={
                    "metadata": json.dumps({"kind": "task", "benchmarks": benchmarks}),
                    "set_instances": json.dumps({"benchmark": {"lite": instance_id}}),
                },
                data=buffer.getvalue(),
            )
            assert uploaded.status == status, await uploaded.text()
        holds = "/reef/namespaces/acme/scenarios/math"
        held = await client.put(
            f"{holds}/benchmarks/lite", headers=AUTH, json={"split": "eval", "set_instance_id": lite}
        )
        assert held.status == 200, await held.text()
        for path, body, status in (
            ("benchmarks/lite", {"split": "train", "set_instance_id": "other"}, 412),
            ("benchmarks/full", {"split": "eval", "set_instance_id": lite}, 412),
            ("trajectory-sets/day-1", {"set_instance_id": "other"}, 412),
            ("benchmarks/lite", {"split": "train", "set_instance_id": "a b"}, 400),
            ("collections/all", {"split": "eval", "set_instance_id": lite}, 400),
            ("benchmarks/lite", {"split": "train", "set_instance_id": None}, 400),
        ):
            answer = await client.put(f"{holds}/{path}", headers=AUTH, json=body)
            assert answer.status == status, (path, body, await answer.text())
        found = await (await client.get(f"{holds}/benchmarks", headers=AUTH)).json()
        assert [(hold["name"], hold["split"], hold["item_count"]) for hold in found["holds"]] == [("lite", "eval", 1)]
        held = await client.put(f"{holds}/trajectory-sets/day-1", headers=AUTH, json={"set_instance_id": day})
        assert held.status == 200, await held.text()

    served(dispatcher, check)


def test_a_deployment_without_a_data_store_serves_no_data_route(tmp_path: Path) -> None:
    (tmp_path / "initial").mkdir()
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
    ).start()

    async def check(client: TestClient) -> None:
        response = await client.get("/reef/namespaces/acme/data", headers=AUTH)
        assert response.status == 503
        assert "no data store" in await response.text()

    served(dispatcher, check)


def test_a_client_record_item_needs_the_content_and_id_of_a_record(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    content = {
        "agent_record_id": "r1",
        "request_type": "report",
        "payload": {"score": 1.0},
        "created_at": 1.0,
        "references": [],
        "artifact_id": None,
    }
    metadata = {"kind": "record", "origin": {"scenario": "old", "artifact_id": None}}

    async def check(client: TestClient) -> None:
        good = {"items": [{"id": "old/r1", "content": content, "metadata": metadata}]}
        assert (await client.post("/reef/namespaces/acme/data", headers=AUTH, json=good)).status == 201
        for item_id, body in [("r1", content), ("old/r2", {**content, "agent_record_id": "r2", "payload": []})]:
            bad = {"items": [{"id": item_id, "content": body, "metadata": metadata}]}
            response = await client.post("/reef/namespaces/acme/data", headers=AUTH, json=bad)
            assert response.status == 400, item_id

    served(dispatcher, check)


IMAGE_PART = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def record_item_body(record_id: str, content: object, scenarios: dict[str, str]) -> dict[str, object]:
    """A client record item of an inference whose user message holds ``content``."""
    payload = {"messages": [{"role": "user", "content": content}], "response": {"content": "a"}}
    record = {
        "agent_record_id": record_id,
        "request_type": "inference",
        "payload": payload,
        "created_at": 1.0,
        "references": [],
        "artifact_id": None,
    }
    metadata = {"kind": "record", "scenarios": scenarios, "origin": {"scenario": "old", "artifact_id": None}}
    return {"items": [{"id": f"old/{record_id}", "content": record, "metadata": metadata}]}


def test_a_deployment_that_trains_weights_refuses_each_new_item_that_holds_an_image(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    data = "/reef/namespaces/acme/data"
    image_step = {"step_id": 1, "source": "user", "message": [{"type": "image", "source": {"path": "a.png"}}]}
    trajectory = {
        "schema_version": "ATIF-v1.4",
        "session_id": "t",
        "agent": {"name": "a"},
        "steps": [image_step, {"step_id": 2, "source": "agent", "message": "a"}],
    }

    async def check(client: TestClient) -> None:
        # Also an item that names no scenario.
        for record_id, scenarios in [("r1", {"s": "train"}), ("r2", {})]:
            refused = await client.post(data, headers=AUTH, json=record_item_body(record_id, [IMAGE_PART], scenarios))
            assert refused.status == 400
            assert f"item 'old/{record_id}' holds an image" in await refused.text()
        refused = await upload_trajectories(client, AUTH, lines=(json.dumps(trajectory) + "\n").encode(), base=data)
        assert refused.status == 400
        assert "item 't' holds an image" in await refused.text()
        assert dispatcher.data.store.query("acme", ItemFilter()) == ()
        assert (await client.post(data, headers=AUTH, json=record_item_body("r3", "q", {}))).status == 201

    served(dispatcher, check)


def test_a_backend_that_trains_on_images_takes_a_trajectory_with_its_images(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(StubFacts, "modalities", frozenset({"text", "image"}))
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    data = "/reef/namespaces/acme/data"

    def document(name: str, path: str) -> bytes:
        image = {"type": "image", "source": {"media_type": "image/png", "path": path}}
        steps = [
            {"step_id": 1, "source": "user", "message": [image]},
            {"step_id": 2, "source": "agent", "message": "a"},
        ]
        trajectory = {"schema_version": "ATIF-v1.4", "session_id": name, "agent": {"name": "a"}, "steps": steps}
        return (json.dumps(trajectory) + "\n").encode()

    async def check(client: TestClient) -> None:
        inline = document("t", "data:image/png;base64,AAAA")
        stored = await upload_trajectories(client, AUTH, lines=inline, base=data)
        assert stored.status == 201, await stored.text()
        for path in ("https://example.com/a.png", "a.png"):
            refused = await upload_trajectories(client, AUTH, lines=document("u", path), base=data)
            assert refused.status == 400
            assert "item 'u' holds an image that cannot train" in await refused.text()
        # A record keeps no image, because training reads its text only.
        refused = await client.post(data, headers=AUTH, json=record_item_body("r1", [IMAGE_PART], {}))
        assert refused.status == 400 and "does not train on images of records" in await refused.text()

    served(dispatcher, check)


def test_a_deployment_that_trains_no_weights_stores_an_item_with_an_image(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient) -> None:
        body = record_item_body("r1", [IMAGE_PART], {})
        stored = await client.post("/reef/namespaces/acme/data", headers=AUTH, json=body)
        assert stored.status == 201, await stored.text()

    served(dispatcher, check)


def test_a_task_store_reads_its_generations_tasks_and_documents_without_loading_the_scenario(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "math"})).status == 201
        session = dispatcher.storage.open("math")
        store = session.tasks.open("weights/generated-tasks")
        store.begin_generation(generation=0, source_record_ids=("r1",))
        directories = tuple(
            write_harbor_task(task_for(name, "r1", port), tmp_path / "candidates")
            for name, port in (("task-a", 9000), ("task-b", 9001))
        )
        store.write_candidates(generation=0, directories=directories)
        published = store.publish_task(generation=0, index=0, split="train")
        store.reject_task(generation=0, index=1, reason="the checks failed")
        complete = store.complete_generation(generation=0)
        store.begin_generation(generation=1, source_record_ids=())
        store.write_document(key="rollout/task-a", document='{"rewards": [1.0]}')
        store.write_document(key="delivered/0", document="{}")
        store.write_state_document(key="generator/cursor", document="7")
        session.close()
        base = "/reef/scenarios/math/task-store"
        name = {"name": "weights/generated-tasks"}

        read = await (await client.get(base, headers=AUTH, params=name)).json()
        assert read == {
            "scenario": "math",
            "store": "weights/generated-tasks",
            "generations": [
                complete.to_json(),
                {"generation": 1, "source_record_ids": [], "candidates": None, "is_complete": False},
            ],
            "tasks": [published.to_json()],
        }
        assert GenerationState.from_json(read["generations"][0]) == complete
        documents = await (
            await client.get(f"{base}/documents", headers=AUTH, params={**name, "prefix": "rollout/"})
        ).json()
        assert documents["documents"] == {"rollout/task-a": '{"rewards": [1.0]}'}
        state = await (await client.get(f"{base}/state-documents", headers=AUTH, params=name)).json()
        assert state["documents"] == {"generator/cursor": "7"}
        # A store that holds nothing yet is empty; a store needs a name, and the scenario must exist.
        empty = await (await client.get(base, headers=AUTH, params={"name": "other"})).json()
        assert (empty["generations"], empty["tasks"]) == ([], [])
        assert (await client.get(base, headers=AUTH)).status == 400
        assert (await client.get("/reef/scenarios/nowhere/task-store", headers=AUTH, params=name)).status == 404

    served(dispatcher, check)


def test_the_data_service_client_reads_a_task_store_as_the_store_does(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "math"})).status == 201
        session = dispatcher.storage.open("math")
        store = session.tasks.open("generated-tasks")
        store.begin_generation(generation=0, source_record_ids=("r1",))
        store.write_candidates(
            generation=0, directories=(write_harbor_task(task_for("task-a", "r1", 9000), tmp_path / "candidates"),)
        )
        store.publish_task(generation=0, index=0, split="train")
        store.complete_generation(generation=0)
        store.write_document(key="rollout/task-a", document="{}")
        store.write_state_document(key="generator/cursor", document="7")
        store.write_state_document(key="cursor", document="8")
        url = str(client.make_url("")).rstrip("/")
        reads = ServiceTaskReads(url, StaticDataServiceCredentials(TOKEN), "math").open("generated-tasks")

        def read_all(source: TaskStoreReads) -> tuple:
            return (
                source.generations(),
                source.generation(0),
                source.generation(1),
                source.tasks(split="train"),
                source.tasks(split="eval"),
                dict(source.documents()),
                source.state_document("generator/cursor"),
                source.state_document("missing"),
                source.state_document_keys(prefix="generator/"),
                source.state_documents(prefix="generator/"),
                source.state_documents(nested=False),
                source.latest_state_documents(prefix="", count=1),
            )

        # The client blocks, so it runs off the server's event loop.
        assert await asyncio.to_thread(read_all, reads) == read_all(store)
        # The sample listing of the data service lists what the sample store lists, one kind at a time.
        uploaded = await upload_trajectories(client, AUTH, "t1", scenario="math", base="/reef/namespaces/math/data")
        assert uploaded.status == 201, await uploaded.text()
        listing = DataServiceReads(url, StaticDataServiceCredentials(TOKEN)).sample_listing("math")
        local = dispatcher.storage.sample_store("math", session)
        assert local is not None
        for kind in ("trajectory", "task", None):
            listed = await asyncio.to_thread(listing.listing, after_sequence=0, limit=10, kind=kind)
            assert listed == local.listing(after_sequence=0, limit=10, kind=kind)
        assert [sample.sample_id for sample in listed] == ["t1"]
        refused = await client.get("/reef/scenarios/math/samples", headers=AUTH, params={"kind": "report"})
        assert refused.status == 400
        # The records that a stage reads again come from the data service as the trainer reads them.
        records = dispatcher.storage.open("math").records
        written = [
            records.append(
                AgentRecord.create(scenario="math", request_type=RequestType.REPORT, payload={"score": float(index)})
            )
            for index in range(3)
        ]
        ids = [record.agent_record_id for record in written]
        reader = ServiceRecordReader(url, StaticDataServiceCredentials(TOKEN), "math")
        local = TrainerRecords(records, dispatcher.storage.sample_store("math", session))
        assert await asyncio.to_thread(reader.read_many, [*ids, "missing"]) == local.read_many([*ids, "missing"])
        too_many = [("record_id", f"r{index}") for index in range(101)]
        assert (await client.get("/reef/scenarios/math/record-reads", headers=AUTH, params=too_many)).status == 400
        session.close()
        wrong = ServiceTaskReads(url, StaticDataServiceCredentials("wrong-token"), "math").open("generated-tasks")
        with pytest.raises(TaskStoreError, match="401"):
            await asyncio.to_thread(wrong.generations)

    served(dispatcher, check)


class UserAuthorizer(RequestAuthorizer):
    """The authorizer of ``docs/user-guide/production.rst``: a user key reads one scenario, and ``service_tokens``
    open every route."""

    def __init__(self, user_scenarios: dict[str, str], service_tokens: tuple[str, ...]) -> None:
        self.user_scenarios = user_scenarios
        self.services = BearerTokenAuthorizer(service_tokens)

    async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
        user_key = request.headers.get("x-user-key")
        # Without this check, an empty key in user_scenarios would accept an empty header.
        scenario = self.user_scenarios.get(user_key) if user_key else None
        if scenario is not None and route is not None and route.access == "read" and target.scenario == scenario:
            return Caller(principal=f"user:{scenario}")
        return await self.services.authorize(request, route, target)


@pytest.mark.parametrize("accepts_service_tokens", [True, False])
def test_the_reads_of_other_services_need_an_authorizer_that_accepts_their_credential(
    tmp_path: Path, accepts_service_tokens: bool
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    dispatcher.lifecycle.registry.get_or_create("math")
    dispatcher.lifecycle.registry.get_or_create("other")
    credentials = data_credentials(ServiceSettings(tokens=(TOKEN,)), {})
    authorizer = UserAuthorizer({"key-1": "math", "": "math"}, (TOKEN,) if accepts_service_tokens else ())

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, authorizer=authorizer))) as client:
            user = {"x-user-key": "key-1"}
            assert (await client.get("/reef/scenarios/math/samples", headers=user)).status == 200
            assert (await client.get("/reef/scenarios/other/samples", headers=user)).status == 401
            for keyless in ({}, {"x-user-key": ""}):
                assert (await client.get("/reef/scenarios/math/samples", headers=keyless)).status == 401
            assert (await client.post("/reef/scenarios", headers=user, json={"name": "new"})).status == 401
            # The check of the guide reads each route that the other services read.
            for route in (
                "task-store?name=generated-tasks",
                "task-store/documents?name=generated-tasks",
                "task-store/state-documents?name=generated-tasks&prefix=",
                "samples",
                "record-reads?record_id=none",
            ):
                checked = await client.get(f"/reef/scenarios/math/{route}", headers=AUTH)
                assert checked.status == (200 if accepts_service_tokens else 401), route
            reads = DataServiceReads(str(client.make_url("")).rstrip("/"), credentials).task_reads("math")
            opened = reads.open("generated-tasks")
            if accepts_service_tokens:
                assert await asyncio.to_thread(opened.generations) == ()
            else:
                with pytest.raises(TaskStoreError, match="401"):
                    await asyncio.to_thread(opened.generations)

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_deployment_that_names_the_data_service_gives_the_stages_its_reads(tmp_path: Path) -> None:
    live = replace(
        upload_live(),
        data_service=DataServiceReads(
            url="https://data.internal:8000/", credentials=StaticDataServiceCredentials("data-token")
        ),
    )
    dispatcher = dispatcher_for(tmp_path, live=live)

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "math"})).status == 201
        with dispatcher.lifecycle.access.locked("math") as scenario:
            reads = scenario.trainer.pipeline.context.task_reads
        assert isinstance(reads, ServiceTaskReads)
        opened = reads.open("generated-tasks")
        assert (opened.url, opened.credentials.credential("math"), opened.scenario) == (
            "https://data.internal:8000",
            "data-token",
            "math",
        )
        assert isinstance(scenario.trainer.pipeline.context.records, ServiceRecordReader)

    served(dispatcher, check)


class ScenarioCredentials(DataServiceCredentials):
    """Gives ``TOKEN`` for the scenarios that ``config["scenarios"]`` names, and refuses every other scenario, as a
    source of credentials for one scenario each does."""

    def __init__(self, scenarios: list[str]) -> None:
        self.scenarios = scenarios
        self.asked: list[str] = []

    @classmethod
    def from_config(cls, config, *, environ):
        return cls(list(config["scenarios"]))

    def credential(self, scenario: str) -> str | None:
        self.asked.append(scenario)
        if scenario not in self.scenarios:
            raise TaskStoreError(f"no credential for {scenario}")
        return TOKEN


def test_each_read_sends_the_credential_that_the_deployment_gives_for_its_scenario(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    settings = ServiceSettings(
        data_url="https://data.internal",
        data_credentials={"module": f"{__name__}:ScenarioCredentials", "config": {"scenarios": ["math"]}},
    )
    credentials = data_credentials(settings, {})
    assert isinstance(credentials, ScenarioCredentials) and credentials.scenarios == ["math"]
    assert data_credentials(ServiceSettings(tokens=("t1",)), {}).credential("math") == "t1"

    async def check(client: TestClient) -> None:
        for name in ("math", "other"):
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status == 201
        url = str(client.make_url("")).rstrip("/")
        reads = DataServiceReads(url, credentials)
        assert await asyncio.to_thread(reads.task_reads("math").open("generated-tasks").generations) == ()
        with pytest.raises(TaskStoreError, match="no credential for other"):
            await asyncio.to_thread(reads.sample_listing("other").listing)
        assert credentials.asked == ["math", "other"]

    served(dispatcher, check)


@pytest.mark.parametrize(
    ("url", "error"),
    [
        ("http://data.internal", "requires HTTPS outside loopback"),
        ("http://10.0.0.5:8000", "requires HTTPS outside loopback"),
        ("https://user:secret@data.internal", "unambiguous"),
        ("https://data.internal/?debug=1", "unambiguous"),
        ("ftp://data.internal", "unambiguous"),
        ("", "non-empty"),
    ],
)
def test_a_data_service_url_that_could_expose_the_token_is_refused(url: str, error: str) -> None:
    credentials = StaticDataServiceCredentials(TOKEN)
    with pytest.raises(ValueError, match=error):
        DataServiceReads(url, credentials)
    with pytest.raises(ValueError, match=error):
        ServiceTaskReads(url, credentials, "math")
    with pytest.raises(ValueError, match=error):
        ServiceTaskStoreReads(url, credentials, "math", "generated-tasks")
    with pytest.raises(ValueError, match=error):
        ServiceSampleListing(url, credentials, "math")
    with pytest.raises(ValueError, match=error):
        DataClient(url, token=TOKEN)


@pytest.mark.parametrize(
    ("url", "kept"),
    [
        ("https://data.internal:8000/", "https://data.internal:8000"),
        (" https://data.internal/reef-data/ ", "https://data.internal/reef-data"),
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("http://[::1]:8000", "http://[::1]:8000"),
    ],
)
def test_a_data_service_url_over_https_or_loopback_is_kept(url: str, kept: str) -> None:
    assert DataServiceReads(url, StaticDataServiceCredentials(TOKEN)).url == kept


def test_a_data_service_read_ignores_proxies_and_trusts_the_configured_certificates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token goes to the data service, not to a proxy of the environment. A private certificate authority in
    ``SSL_CERT_FILE`` still signs the service's certificate."""
    bundle = Path(certifi.where()).read_text()
    first = bundle[bundle.index("-----BEGIN CERTIFICATE-----") : bundle.index("-----END CERTIFICATE-----") + 25]
    authority = tmp_path / "authority.pem"
    authority.write_text(first + "\n")
    monkeypatch.setenv("SSL_CERT_FILE", str(authority))
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    requests = []

    class Client:
        def __init__(self, **options: object) -> None:
            requests.append(options)

        def get(self, url: str, **_: object) -> httpx.Response:
            return httpx.Response(200, json={"tasks": []}, request=httpx.Request("GET", url))

        def close(self) -> None:
            pass

    # The reads share one client per process: make a new one under the environment above.
    monkeypatch.setattr(data_service, "HTTP_CLIENT_HOLDER", [])
    monkeypatch.setattr(httpx, "Client", Client)
    read_json("https://data.example", TOKEN, "/reef/v1/tasks", {})
    read_json("https://data.example", TOKEN, "/reef/v1/tasks", {})
    [options] = requests
    assert options["trust_env"] is False
    certificates = options["verify"]
    assert isinstance(certificates, ssl.SSLContext)
    assert len(certificates.get_ca_certs()) == 1


@pytest.mark.unit
def test_collections_use_aggregate_counts_and_batched_export_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import closing
    from types import SimpleNamespace

    from reef.control.operations import data_transfer
    from reef.control.operations.collections import add_to_scenario, list_collections, read_collection, save_collection
    from reef.control.operations.data import delete_item, delete_items, sync_touched
    from reef.control.operations.data_transfer import run_export
    from reef.core.work.data import DataExportRequest
    from reef.protocol.records import AgentRecord, RequestType
    from reef.storage.data.items import NewItem
    from reef.storage.data.local_tasks import LocalTaskFileStore
    from reef.storage.scenario.record_items import record_item
    from reef.storage.sql.data.store import SQLiteDataStore

    t1_dir = tmp_path / "t1"
    t1_dir.mkdir()
    (t1_dir / "task.toml").write_text("[metadata]\n")
    (t1_dir / "instruction.md").write_text("hi\n")
    t2_dir = tmp_path / "t2"
    t2_dir.mkdir()
    (t2_dir / "task.toml").write_text("[metadata]\n")
    (t2_dir / "instruction.md").write_text("hi\n")

    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, closing(SQLiteDataStore(tmp_path, files)) as store:
        store.create("acme", [NewItem("t1", t1_dir, {"kind": "task", "benchmarks": ["b1", "b2"]})])
        store.create("acme", [NewItem("t2", t2_dir, {"kind": "task", "benchmarks": ["b2"]})])
        rec1 = record_item(
            AgentRecord.create(
                scenario="s", request_type=RequestType.REPORT, payload={"k": 1}, agent_record_id="rec-1"
            )
        )
        rec2 = record_item(
            AgentRecord.create(
                scenario="s", request_type=RequestType.REPORT, payload={"k": 2}, agent_record_id="rec-2"
            )
        )
        store.create("acme", [rec1, rec2])

        class FakeQueue:
            """A work queue whose items are final as soon as ``request`` makes them. ``states`` has the final state of
            each item by ID, and ``read_items_calls`` the arguments of each ``read_items`` call, in order. The test
            gives it to ``sync_touched`` and checks that the polls are batched and read no payload."""

            def __init__(self) -> None:
                self.read_items_calls: list[tuple[str, list[str], bool]] = []
                self.seq = 0
                self.states: dict[str, bool] = {}

            def request(self, queue_name, scenario, kind, item_id, payload, **kwargs):
                self.seq += 1
                self.states[item_id] = True
                return SimpleNamespace(id=item_id)

            def read(self, queue_name, item_id):
                raise AssertionError("sync_touched must use batched read_items()")

            def read_items(self, queue_name, item_ids, *, payload=True):
                self.read_items_calls.append((queue_name, list(item_ids), payload))
                return tuple(SimpleNamespace(id=item_id, final=self.states[item_id]) for item_id in item_ids)

        queue = FakeQueue()
        scenarios = SimpleNamespace(scenario_owner=lambda scenario: "acme", check_use=lambda *args: None)
        data = SimpleNamespace(require_store=lambda: store, queue=queue, scenarios=scenarios)

        monkeypatch.setattr(
            store,
            "benchmark_item_ids",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected benchmark_item_ids call")),
        )
        monkeypatch.setattr(
            store.holds,
            "of_scenario",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected of_scenario call")),
        )

        save_collection(data, "acme", "col", {"benchmarks": ["b1", "b2"], "collections": [], "average": "task"})
        assert add_to_scenario(data, "acme", "col", {"scenario": "s1", "split": "train"})["task_count"] == 2
        save_collection(data, "acme", "col", {"benchmarks": ["b1", "b2"], "collections": [], "average": "task"})
        listed = list_collections(data, "acme", counts=True)["collections"]
        assert (listed[0]["benchmark_count"], listed[0]["task_count"]) == (2, 2)
        read_out = read_collection(data, "acme", "col")
        assert read_out["task_count"] == 2
        assert read_out["benchmark_task_counts"] == [
            {"benchmark": "b1", "task_count": 1},
            {"benchmark": "b2", "task_count": 2},
        ]
        assert queue.read_items_calls and all(payload is False for _, _, payload in queue.read_items_calls)
        assert sync_touched(data, "acme", ["s1", "s2"]) is True

        read_many_calls: list[list[str]] = []
        original_read_many = store.read_many

        def spy_read_many(owner, item_ids, *, content=True):
            read_many_calls.append(list(item_ids))
            return original_read_many(owner, item_ids, content=content)

        monkeypatch.setattr(store, "read_many", spy_read_many)
        monkeypatch.setattr(
            store, "read", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected store.read call"))
        )
        written: list[bytes] = []

        class FakeWriters:
            """An archive writer: ``write`` adds the bytes of ``source`` to ``written``, and writes nothing to ``uri``."""

            def write(self, uri, source):
                written.append(Path(source).read_bytes())

        export_req = DataExportRequest(owner="acme", uri="file:///out.tar.gz", ids=("s/rec-2", "s/rec-1"))
        result = run_export(data, FakeWriters(), export_req)
        assert result.items == 2
        assert read_many_calls == [["s/rec-2", "s/rec-1"]]
        assert written
        # The export reads ``EXPORT_READ_ITEMS`` items at a time. When it reads the next ones, it holds only the item
        # that it wrote last of the earlier ones.
        read_many_calls.clear()
        earlier: list[weakref.ref[StoredItem]] = []
        held: list[int] = []

        def lifetime_read_many(owner, item_ids, *, content=True):
            gc.collect()
            held.append(sum(reference() is not None for reference in earlier))
            found = spy_read_many(owner, item_ids, content=content)
            earlier.extend(weakref.ref(item) for item in found)
            return found

        monkeypatch.setattr(store, "read_many", lifetime_read_many)
        monkeypatch.setattr(data_transfer, "EXPORT_READ_ITEMS", 2)
        three = DataExportRequest(owner="acme", uri="file:///out.tar.gz", ids=("s/rec-2", "s/rec-1", "s/rec-2"))
        assert run_export(data, FakeWriters(), three).items == 3
        assert read_many_calls == [["s/rec-2", "s/rec-1"], ["s/rec-2"]]
        assert held == [0, 1]

        # A delete that another write overlapped answers not found, after it syncs the scenario that uses the item.
        monkeypatch.setattr(store, "delete", lambda owner, item_id: False)
        requested = queue.seq
        with pytest.raises(ItemNotFoundError, match="another write deleted or replaced item 's/rec-1'"):
            delete_item(data, "acme", "s/rec-1")
        assert queue.seq == requested + 1

        def overlapped_delete_many(owner, item_ids):
            raise ItemNotFoundError("another write deleted or replaced item 's/rec-2'")

        # So does a bulk delete, which deletes nothing then.
        monkeypatch.setattr(store, "delete_many", overlapped_delete_many)
        with pytest.raises(ItemNotFoundError, match="replaced item 's/rec-2'"):
            delete_items(data, "acme", {"ids": ["s/rec-1", "s/rec-2"]})
        assert queue.seq == requested + 2
