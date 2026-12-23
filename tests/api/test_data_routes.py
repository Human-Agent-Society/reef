"""The data routes (RFC #1028): each scenario uses only the items of its owner."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient
from tests.support.runtime_stubs import StubInferenceRuntime, live_objects
from tests.support.task_service_stubs import task_for
from tests.support.trajectory_uploads import (
    TOKEN,
    UploadComponent,
    UploadRecipe,
    dispatcher_for,
    served,
    upload_trajectories,
)

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.settings import ServiceSettings
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.base import Recipe
from reef.core.tasks.harbor import write_harbor_task
from reef.deploy.server.startup import data_credentials
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.service.records import ServiceRecordReader, TrainerRecords
from reef.storage.data.tasks import GenerationState, TaskStoreError, TaskStoreReads
from reef.storage.scenario.data_service import (
    DataServiceCredentials,
    DataServiceReads,
    ServiceTaskReads,
    StaticDataServiceCredentials,
)
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_a_scenario_created_with_an_owner_uses_that_owners_items_only(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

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
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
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


def test_a_deleted_item_is_listed_restored_to_its_scenario_and_purged(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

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
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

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
        assert (await client.put(f"{sets}/day-1", headers=AUTH, json={"split": "eval"})).status == 400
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
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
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


def test_the_holds_of_a_set_name_each_scenario_that_holds_it(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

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

    recipe = UploadRecipe()
    dispatcher = dispatcher_for(tmp_path, recipe)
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


def test_a_stored_set_is_made_found_by_its_source_and_updated(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

    async def check(client: TestClient) -> None:
        base = "/reef/namespaces/acme/data"
        sets = f"{base}/sets/trajectory_set"
        body = {
            "source_key": "evaluation:e1",
            "attributes": {"title": "E1 rollouts", "source": {"kind": "evaluation"}},
        }
        made = await client.post(sets, headers=AUTH, json=body)
        assert made.status == 201, await made.text()
        stored = await made.json()
        assert stored["owner"] == "acme" and stored["kind"] == "trajectory_set" and len(stored["name"]) == 36
        assert stored["source_key"] == "evaluation:e1" and stored["attributes"] == body["attributes"]
        # A second create of the source answers the set that exists, and writes nothing.
        again = await client.post(sets, headers=AUTH, json={"source_key": "evaluation:e1"})
        assert again.status == 200 and await again.json() == stored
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
        assert await (await client.get(f"{sets}/{stored['name']}", headers=AUTH)).json() == stored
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
        listed = (await (await client.get(sets, headers=AUTH)).json())["sets"]
        assert [(each["name"], each["item_count"], each["source_key"]) for each in listed] == sorted(
            [("day/1", 1, None), (stored["name"], 1, "evaluation:e1")]
        )
        by_name = {each["name"]: each for each in listed}
        assert by_name["day/1"]["attributes"] is None and by_name["day/1"]["created_at"] is None
        assert by_name[stored["name"]]["attributes"] == body["attributes"]
        assert by_name[stored["name"]]["created_at"] == stored["created_at"]
        named = await (await client.get(f"{sets}?name=day/1", headers=AUTH)).json()
        assert [(each["name"], each["item_count"]) for each in named["sets"]] == [("day/1", 1)]

        # A set that only its items name has no stored set until a create gives it one, under its own name.
        assert (await client.get(f"{sets}/day/1", headers=AUTH)).status == 404
        named = await client.post(sets, headers=AUTH, json={"name": "day/1"})
        assert named.status == 201 and (await named.json())["name"] == "day/1"
        changed = await client.put(f"{sets}/day/1", headers=AUTH, json={"attributes": {"title": "Day 1"}})
        assert changed.status == 200 and (await changed.json())["attributes"] == {"title": "Day 1"}
        assert (await (await client.get(f"{sets}/day/1", headers=AUTH)).json())["attributes"] == {"title": "Day 1"}

        assert (await client.put(f"{sets}/unknown", headers=AUTH, json={"attributes": {}})).status == 404
        assert (await client.put(f"{sets}/day/1", headers=AUTH, json={"title": "x"})).status == 400
        assert (await client.post(sets, headers=AUTH, json={"title": "x"})).status == 400
        assert (await client.post(sets, headers=AUTH, json={"attributes": {"title": ""}})).status == 400
        both = {"name": "day/1", "source_key": "evaluation:e1"}
        assert (await client.post(sets, headers=AUTH, json=both)).status == 400
        assert (await client.post(f"{base}/sets/group", headers=AUTH, json={})).status == 400
        assert (await client.post(sets, json={})).status == 401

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
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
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


def test_a_weight_recipe_refuses_each_new_item_that_holds_an_image(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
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
        assert dispatcher.data.store.query("acme") == ()
        assert (await client.post(data, headers=AUTH, json=record_item_body("r3", "q", {}))).status == 201

    served(dispatcher, check)


def test_a_recipe_that_trains_no_weights_stores_an_item_with_an_image(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())

    async def check(client: TestClient) -> None:
        body = record_item_body("r1", [IMAGE_PART], {})
        stored = await client.post("/reef/namespaces/acme/data", headers=AUTH, json=body)
        assert stored.status == 201, await stored.text()

    served(dispatcher, check)


def test_a_task_store_reads_its_generations_tasks_and_documents_without_loading_the_scenario(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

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
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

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


def test_a_deployment_that_names_the_data_service_gives_the_stages_its_reads(tmp_path: Path) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    recipe = UploadRecipe()
    live = replace(
        live_objects(UploadComponent(recipe.batches, recipe.start), runtime),
        data_service=DataServiceReads(
            url="http://data.internal:8000/", credentials=StaticDataServiceCredentials("data-token")
        ),
    )
    dispatcher = dispatcher_for(tmp_path, recipe, live=live)

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "math"})).status == 201
        with dispatcher.lifecycle.access.locked("math") as scenario:
            reads = scenario.trainer.pipeline.context.task_reads
        assert isinstance(reads, ServiceTaskReads)
        opened = reads.open("generated-tasks")
        assert (opened.url, opened.credentials.credential("math"), opened.scenario) == (
            "http://data.internal:8000",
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
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    settings = ServiceSettings(
        data_url="http://data.internal",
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


def test_a_recipe_in_its_own_process_reads_its_task_store_through_the_data_service(tmp_path: Path) -> None:
    from tests.support.recipe_files import generated_task_recipe

    from reef.control.recipe.classic import ClassicRecipe
    from reef.control.recipe.host import SubprocessHost
    from reef.samples.context import PipelineContext

    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    stages = generated_task_recipe({"pipeline": {"samples": {"config": {"rounds": 0}}}}).stages()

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
        url = str(client.make_url("")).rstrip("/")
        asked: list[str] = []

        class CountedCredentials(StaticDataServiceCredentials):
            def credential(self, scenario: str) -> str | None:
                asked.append(scenario)
                return super().credential(scenario)

        reads = DataServiceReads(url, CountedCredentials(TOKEN))
        context = PipelineContext("math")
        local = ClassicRecipe.from_stages(stages, replace(context, task_reads=session.tasks))
        # The recipe process asks control for each credential, and reads the store through the data service. The
        # client blocks, so it runs off the server's event loop.
        channel = await asyncio.to_thread(SubprocessHost().start, stages, context, reads)
        try:
            remote_status = await asyncio.to_thread(channel.status)
        finally:
            await asyncio.to_thread(channel.close)
        assert remote_status["task_store"] == local.status()["task_store"] != {}
        assert asked and set(asked) == {"math"}

    served(dispatcher, check)
