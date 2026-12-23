"""Task items (RFC #1028) join the imported tasks of each scenario that their metadata names, in its split."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_jobs import IdleMethod, configured_live, evolution_config, harness_recipe
from tests.support.harness_service import harness_dispatcher, mode_mount
from tests.support.task_service_stubs import task_for
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import create_app
from reef.control.operations.tasks import unpack_task_archive
from reef.control.recipe.base import Recipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.stages import PipelineSettings
from reef.core.plugins import PluginReference
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.training.job_data import JobData
from reef.samples.base import NoSamples
from reef.storage.data.item_kinds import task_partition
from reef.storage.data.queries import ItemFilter
from reef.train.jobs.base import Jobs

TOKEN = "task-upload-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
GZIP = {**AUTH, "Content-Type": "application/gzip"}


class TaskReadingJobData(Jobs):
    accepts_imported_tasks = True

    @classmethod
    def from_config(cls, config, *, context, samples, environ):
        return cls(context, None, None)

    def make_job_data(self, samples, data_id):
        return JobData(data_id, samples)


class RecordOnlyJobData(TaskReadingJobData):
    accepts_imported_tasks = False


def task_recipe(jobs: type[Jobs] = TaskReadingJobData) -> Recipe:
    """A recipe that trains nothing, whose jobs class is ``jobs``."""
    return Recipe(
        pipeline_stages=PipelineSettings(samples=PluginReference(NoSamples, {}), jobs=PluginReference(jobs, {}))
    )


def tasks_url(split: str | None = "train", scenario: str = "s", **metadata: object) -> str:
    """The task create route of owner ``s``, with the metadata that uses the tasks in ``split`` of ``scenario``."""
    if split is not None:
        metadata = {"scenarios": {scenario: split}, **metadata}
    return f"/reef/namespaces/s/data/tasks?{urlencode({'metadata': json.dumps(metadata)})}"


async def create_scenario(client: TestClient) -> None:
    response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
    assert response.status in (200, 201), await response.text()


def archive(root: Path, *names: str, port: int = 9000) -> bytes:
    """A tar.gz of one Harbor task directory for each name."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for offset, name in enumerate(names):
            tar.add(write_harbor_task(task_for(name, "record-1", port + offset), root / str(port)), arcname=name)
    return buffer.getvalue()


def stored_task(dispatcher, root: Path, name: str, port: int = 9000) -> str:
    """Write one Harbor task directory into the partition of owner ``s`` in the task file store, as a client that
    writes the store itself does; return its files digest."""
    directory = write_harbor_task(task_for(name, "record-1", port), root / f"stored-{port}")
    return dispatcher.data.store.task_files.write(task_partition("s"), directory)


def raw_archive(*entries: tarfile.TarInfo) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for entry in entries:
            tar.addfile(entry, io.BytesIO(b"x" * entry.size) if entry.isfile() else None)
    return buffer.getvalue()


def entry(name: str, kind: bytes = tarfile.REGTYPE, size: int = 1, link: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.size, info.linkname = kind, size if kind == tarfile.REGTYPE else 0, link
    return info


def test_task_items_join_the_split_and_a_retry_changes_nothing(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, task_recipe())

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            body = archive(tmp_path, "task-b", "task-a")
            response = await client.post(tasks_url("train"), headers=GZIP, data=body)
            assert response.status == 201, await response.text()
            receipt = await response.json()
            assert [item["id"] for item in receipt["items"]] == ["task-a", "task-b"]
            assert receipt["items"][0]["metadata"] == {"kind": "task", "owner": "s", "scenarios": {"s": "train"}}
            again = await client.post(tasks_url("train"), headers=GZIP, data=body)
            assert await again.json() == receipt

            held_out = archive(tmp_path, "task-c", port=9100)
            assert (await client.post(tasks_url("eval"), headers=GZIP, data=held_out)).status == 201
            # The same name with other files conflicts. A split moves with a metadata update.
            other = archive(tmp_path, "task-a", port=9200)
            assert (await client.post(tasks_url("train"), headers=GZIP, data=other)).status == 409
            moved = await client.post(
                "/reef/namespaces/s/data/metadata",
                headers=AUTH,
                json={"ids": ["task-b"], "patch": {"scenarios": {"s": "eval"}}},
            )
            assert moved.status == 200, await moved.text()

            listing = await (await client.get("/reef/scenarios/s/tasks", headers=AUTH)).json()
            assert [(task["name"], task["split"], task["trained"]) for task in listing["tasks"]] == [
                ("task-a", "train", False),
                ("task-c", "eval", False),
                ("task-b", "eval", False),
            ]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_task_items_files_are_replaced_in_place_and_a_bad_replace_changes_nothing(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, task_recipe())

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            assert (await client.post(tasks_url("eval"), headers=GZIP, data=archive(tmp_path, "task-a"))).status == 201
            created = dispatcher.data.store.read("s", "task-a")
            url = "/reef/namespaces/s/data/tasks/task-a"

            response = await client.put(url, headers=GZIP, data=archive(tmp_path, "task-a", port=9200))
            assert response.status == 200, await response.text()
            receipt = await response.json()
            replaced = dispatcher.data.store.read("s", "task-a")
            assert receipt["item"]["id"] == "task-a" and receipt["item"]["digest"] == replaced.digest
            assert replaced.digest != created.digest and replaced.metadata == created.metadata
            assert dispatcher.data.store.task_path(replaced) != dispatcher.data.store.task_path(created)

            # Another name, several tasks, an unknown item or another content type change nothing.
            for target, body, status in (
                (url, archive(tmp_path, "task-b"), 400),
                (url, archive(tmp_path, "task-a", "task-b", port=9300), 400),
                ("/reef/namespaces/s/data/tasks/missing", archive(tmp_path, "missing"), 404),
            ):
                assert (await client.put(target, headers=GZIP, data=body)).status == status
            assert (await client.put(url, headers=AUTH, data=b"{}")).status == 415
            assert dispatcher.data.store.read("s", "task-a").digest == replaced.digest

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_train_use_needs_a_mounted_recipe_that_reads_imported_tasks_or_no_mounted_recipe(tmp_path: Path) -> None:
    _, live = harness_recipe(tmp_path, IdleMethod())
    dispatcher = harness_dispatcher(tmp_path, task_recipe(RecordOnlyJobData), live)
    benchmarks = "/reef/namespaces/s/scenarios/s/benchmarks"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            stored = await client.post(
                tasks_url(None, benchmarks=["practice"]), headers=GZIP, data=archive(tmp_path, "p")
            )
            assert stored.status == 201, await stored.text()

            # The harness scenario mounts no recipe: the scripts of a recipe run use the tasks, and nothing trains.
            held = await client.put(f"{benchmarks}/practice", headers=AUTH, json={"split": "train"})
            assert held.status == 200, await held.text()
            direct = await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "t"))
            assert direct.status == 201, await direct.text()
            samples = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
            assert [task.sample_id for task in samples.imported_tasks(split="train")] == ["p", "t"]
            current = dispatcher.lifecycle.registry.require("s")
            assert not any(each.trainer.trains for each in current.trainers)
            assert dispatcher.coordination.work_queue.items(JOBS_QUEUE, scenario="s") == ()

            dispatcher.settings.set_recipe("s", mode_mount("manual"))
            for refused in (
                await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "u")),
                await client.put(f"{benchmarks}/practice", headers=AUTH, json={"split": "train"}),
            ):
                assert refused.status == 400
                assert "does not train on imported tasks" in await refused.text()
            assert dispatcher.data.store.read("s", "u") is None
            # Artifact evaluations run the eval split, so it takes tasks whatever the recipe trains on.
            evaluated = await client.post(tasks_url("eval"), headers=GZIP, data=archive(tmp_path, "u"))
            assert evaluated.status == 201

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


OFFLINE_STAGE = {"pipeline": {"jobs": {"module": "reef.train.jobs.traces:TrainTaskJobData"}}}


@pytest.mark.parametrize(
    ("pipeline", "published"),
    [(OFFLINE_STAGE, ["task-a"]), ({}, [])],
    ids=["offline-runs", "traces-only"],
)
def test_a_harness_scenario_takes_a_train_upload_when_its_stage_trains_imported_tasks(
    tmp_path: Path, pipeline: dict, published: list[str]
) -> None:
    """Only the offline stage trains imported tasks, so only it takes a train upload when the scenario mounts the
    recipe, even when the evaluation reads the imported eval split. An eval upload is open to every recipe, because an evaluation runs it.
    """
    evaluation = {"tasks": [], "imported_tasks": True}
    config = {**evolution_config(evaluation=evaluation, state_dir=str(tmp_path / "state")), **pipeline}
    # In manual mode no train task starts a step while the test runs.
    recipe = load_recipe(HarnessEvolutionRecipe, config, {})
    dispatcher = harness_dispatcher(tmp_path, replace(recipe, training_mode="manual"), configured_live(recipe))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            dispatcher.settings.set_recipe("s", mode_mount("manual"))
            response = await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "task-a"))
            assert response.status == (201 if published else 400), await response.text()
            held_out = archive(tmp_path, "held-out", port=9100)
            assert (await client.post(tasks_url("eval"), headers=GZIP, data=held_out)).status == 201
            samples = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
            assert [task.sample_id for task in samples.imported_tasks(split="train")] == published
            assert [task.sample_id for task in samples.imported_tasks(split="eval")] == ["held-out"]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_an_invalid_task_create_is_refused_and_stores_nothing(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, task_recipe())
    good = archive(tmp_path, "task-a")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            unauthorized = await client.post(tasks_url(), data=good)
            assert unauthorized.status == 401
            wrong_type = await client.post(tasks_url(), headers=AUTH, data=good)
            assert wrong_type.status == 415
            for url in (
                "/reef/namespaces/s/data/tasks?metadata=not-json",
                tasks_url(None, kind="trajectory"),
                tasks_url("test"),
            ):
                response = await client.post(url, headers=GZIP, data=good)
                assert response.status == 400, url
            for body, reason in [
                (b"not an archive", "not a gzip-compressed tar archive"),
                (raw_archive(entry("../escape")), "not a relative path"),
                (raw_archive(entry("/abs/file")), "not a relative path"),
                (raw_archive(entry("README.md")), "outside a task directory"),
                (raw_archive(entry("Task_A", tarfile.DIRTYPE)), "is not a task name"),
                (
                    raw_archive(entry("task", tarfile.DIRTYPE), entry("task/link", tarfile.SYMTYPE, link="/etc")),
                    "not a file",
                ),
                (raw_archive(entry("task", tarfile.DIRTYPE), entry("task/notes.txt")), "is not a Harbor task"),
            ]:
                response = await client.post(tasks_url(), headers=GZIP, data=body)
                assert response.status == 400, reason
                assert reason in await response.text()
            assert dispatcher.data.store.query("s", ItemFilter(kind="task")) == ()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_body_over_the_archive_setting_is_refused_and_a_task_over_a_file_limit_is_not_unpacked(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, task_recipe())
    monkeypatch.setattr("reef.storage.data.local_tasks.MAX_TASK_DIRECTORY_ENTRIES", 2)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, max_task_archive_bytes=64))) as client:
            response = await client.post(tasks_url(), headers=GZIP, data=archive(tmp_path, "task-a"))
            assert response.status == 413
            replace = await client.put("/reef/namespaces/s/data/tasks/task-a", headers=GZIP, data=b"x" * 65)
            assert replace.status == 413
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            body = raw_archive(*(entry(f"task/{name}") for name in ("a", "b", "c")))
            response = await client.post(tasks_url(), headers=GZIP, data=body)
            assert response.status == 400
            assert "task 'task' breaks a limit: The task directory has 3 entries. The limit is 2." in (
                await response.text()
            )
            assert dispatcher.data.store.query("s", ItemFilter(kind="task")) == ()
            # A small gzip body can unpack to far more bytes than the data service takes on its disk.
            monkeypatch.setattr("reef.control.operations.tasks.MAX_ARCHIVE_UNPACKED_BYTES", 8)
            response = await client.post(tasks_url(), headers=GZIP, data=archive(tmp_path, "task-a"))
            assert response.status == 400
            assert "the archive unpacks to more than 8 bytes" in await response.text()
            assert dispatcher.data.store.query("s", ItemFilter(kind="task")) == ()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_an_archive_is_refused_before_more_than_its_limit_unpacks(tmp_path: Path) -> None:
    def packed(name: str, *members: tuple[tarfile.TarInfo, bytes]) -> Path:
        path = tmp_path / f"{name}.tar.gz"
        with tarfile.open(path, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
            for info, content in members:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        return path

    limit = 64 * 1024
    commented = entry("task/a")
    commented.pax_headers = {"comment": "x" * limit}
    sparse = tarfile.TarInfo("task/sparse")
    sparse.pax_headers = {"GNU.sparse.map": "0,1", "GNU.sparse.size": str(limit + 1)}
    for name, member in (
        ("file", (entry("task/a"), b"x" * limit)),
        # tarfile reads a header record into memory whole.
        ("header", (commented, b"x")),
        ("sparse", (sparse, b"x")),
    ):
        archive_path = packed(name, member)
        target = tmp_path / name
        target.mkdir()
        with pytest.raises(ValueError, match=f"unpacks to more than {limit} bytes"):
            unpack_task_archive(archive_path, target, max_unpacked_bytes=limit)
        assert list(target.iterdir()) == []
    many = packed("many", *((entry(f"task/{index}"), b"") for index in range(200)))
    with pytest.raises(ValueError, match="unpacks to more than"):
        unpack_task_archive(many, tmp_path / "many", max_unpacked_bytes=limit)
    # Bytes that end early are refused as no archive.
    cut = tmp_path / "cut.tar.gz"
    cut.write_bytes(many.read_bytes()[:-200])
    with pytest.raises(ValueError, match="not a gzip-compressed tar"):
        unpack_task_archive(cut, tmp_path / "cut")
    assert [path.name for path in unpack_task_archive(many, tmp_path / "whole")] == ["task"]


def test_task_items_are_created_by_reference_to_the_files_in_the_task_file_store(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, task_recipe())
    digests = {
        name: stored_task(dispatcher, tmp_path, name, port) for name, port in (("task-b", 9000), ("task-a", 9001))
    }
    url = "/reef/namespaces/s/data/tasks"
    body = {
        "tasks": [{"name": name, "digest": digest} for name, digest in digests.items()],
        "metadata": {"scenarios": {"s": "train"}},
    }

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            response = await client.post(url, headers=AUTH, json=body)
            assert response.status == 201, await response.text()
            receipt = await response.json()
            assert [(item["id"], item["digest"]) for item in receipt["items"]] == [
                ("task-a", digests["task-a"]),
                ("task-b", digests["task-b"]),
            ]
            assert receipt["items"][0]["metadata"] == {"kind": "task", "owner": "s", "scenarios": {"s": "train"}}
            assert receipt["synced"] is True
            assert await (await client.post(url, headers=AUTH, json=body)).json() == receipt
            listing = await (await client.get("/reef/scenarios/s/tasks", headers=AUTH)).json()
            assert [(task["name"], task["split"]) for task in listing["tasks"]] == [
                ("task-a", "train"),
                ("task-b", "train"),
            ]
            # The same files as an archive give the same item.
            archived = await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "task-b"))
            assert archived.status == 201 and (await archived.json())["items"] == receipt["items"][1:]

            # A task that the store does not hold, under that name or at all, stores nothing.
            other = stored_task(dispatcher, tmp_path, "task-c", 9002)
            for name, digest in (("task-d", other), ("task-d", "0" * 64)):
                tasks = [{"name": "task-c", "digest": other}, {"name": name, "digest": digest}]
                refused = await client.post(url, headers=AUTH, json={"tasks": tasks})
                assert refused.status == 404, await refused.text()
            for refused_body, reason in (
                ({"tasks": []}, "1 to 1000 tasks"),
                ({"tasks": [{"name": "task-c"}]}, "only 'name' and 'digest'"),
                ({"tasks": [{"name": "Task_C", "digest": other}]}, "is not a task name"),
                ({"tasks": [{"name": "task-c", "digest": "abc"}]}, "64 lowercase hexadecimal"),
                ({"tasks": [{"name": "task-c", "digest": other}], "split": "train"}, "optionally 'metadata'"),
                ({"tasks": [{"name": "task-c", "digest": other}], "metadata": {"kind": "trajectory"}}, "kind is task"),
                ({"tasks": [{"name": "task-c", "digest": other}], "metadata": {"scenarios": {"s": "test"}}}, "test"),
            ):
                refused = await client.post(url, headers=AUTH, json=refused_body)
                assert refused.status == 400 and reason in await refused.text(), reason
            assert dispatcher.data.store.read("s", "task-c") is None
            assert (await client.post(url, headers=AUTH, data=b"tasks")).status == 415

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_task_items_files_are_replaced_by_reference_to_the_files_in_the_task_file_store(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, task_recipe())
    created, replaced, other = (
        stored_task(dispatcher, tmp_path, name, port)
        for name, port in (("task-a", 9000), ("task-a", 9001), ("task-b", 9002))
    )
    url = "/reef/namespaces/s/data/tasks/task-a"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await create_scenario(client)
            body = {"tasks": [{"name": "task-a", "digest": created}], "metadata": {"scenarios": {"s": "eval"}}}
            assert (await client.post("/reef/namespaces/s/data/tasks", headers=AUTH, json=body)).status == 201
            response = await client.put(url, headers=AUTH, json={"digest": replaced})
            assert response.status == 200, await response.text()
            receipt = await response.json()
            assert (receipt["item"]["id"], receipt["item"]["digest"], receipt["synced"]) == ("task-a", replaced, True)
            listing = await (await client.get("/reef/scenarios/s/tasks", headers=AUTH)).json()
            assert [task["files_digest"] for task in listing["tasks"]] == [replaced]

            for target, refused_body, status in (
                (url, {"digest": other}, 404),
                (url, {"digest": "0" * 64}, 404),
                ("/reef/namespaces/s/data/tasks/missing", {"digest": replaced}, 404),
                (url, {"digest": replaced, "name": "task-a"}, 400),
                (url, {"digest": "abc"}, 400),
            ):
                refused = await client.put(target, headers=AUTH, json=refused_body)
                assert refused.status == status, await refused.text()
            assert dispatcher.data.store.read("s", "task-a").digest == replaced

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
