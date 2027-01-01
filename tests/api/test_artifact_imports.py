"""Artifact import tests: an import publishes beside the chain and changes nothing else (RFC #980)."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactPublicationError, ArtifactSourceError, training_starts_of
from reef.artifact.base_root import BASE_FILE, BaseRoot, read_base_root
from reef.artifact.files import directory_checksum
from reef.artifact.memory import InMemoryContents
from reef.artifact.sources import (
    REFERENCE_FILE,
    ArtifactSourceReader,
    ArtifactSources,
    DirectorySource,
    SourceFiles,
    read_reference,
)
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.scenario.artifact_changes import ArtifactChanges
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer import Trainer
from reef.core.errors import CommitPendingError, ResourceConflictError, ScenarioNotFoundError
from reef.core.snapshot import ItemIdentity
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import SnapshotStart
from tests.support.artifact_versions import ImportingComponent, dispatcher, inference, train
from tests.support.coordination import memory_coordination
from tests.support.hugging_face_hub import COMMIT, MemoryHub
from tests.support.runtime_stubs import StubFacts, live_objects
from tests.support.serving import wait_for_serving


def weights(directory: Path, content: bytes = b"w9") -> Path:
    """A full-weight artifact: the layout of ``StubTrainingComponent``'s artifacts."""
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(content)
    return directory


def source(directory: Path) -> dict[str, str]:
    """The source of an import read from ``directory`` by the ``file`` reader."""
    return {"uri": directory.as_uri(), "version": ""}


def opened(directory: Path) -> SourceFiles:
    """The files of ``directory`` as the ``file`` reader opens them."""
    return DirectorySource(directory, source_version="", link=False)


def store(tmp_path: Path) -> Path:
    """A new empty directory for an import to store into."""
    stores = tmp_path / "stores"
    stores.mkdir(exist_ok=True)
    directory = stores / str(len(list(stores.iterdir())))
    directory.mkdir()
    return directory


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.lists(st.integers(0, 4), min_size=1, max_size=4))
@example([1])
@example([1, 0, 2])
def test_training_ancestry_follows_selected_parents_after_import(parents: list[int]) -> None:
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(root)
        monkeypatch.setattr(StubFacts, "trains_scenario_models", True)
        monkeypatch.setattr(StubFacts, "default_start_inputs", property(lambda self: {}))
        value, runtime, _ = dispatcher(tmp_path)
        with value:
            scenario, created = value.lifecycle.create_scenario("math")
            assert created and not scenario.serves
            assert scenario.active_artifact_ids() == {}
            assert value.settings.scenario_settings("math")["served"] == {"weights": {}}
            assert value.artifacts.list_artifacts("math") == ()
            assert scenario.artifact_status() == {"weights": {"active": None, "training_start": None}}
            assert scenario.trainer.state["start"] is None
            assert not scenario.trainer.job_slot_free()
            files = weights(tmp_path / "weights")
            imported = value.artifacts.import_artifact(
                "math",
                opened(files),
                None,
                source=source(files),
                directory=store(tmp_path),
                item=ItemIdentity("qwen-base"),
                item_owner="math",
            )
            target = imported.artifact_id
            assert [row["artifact_id"] for row in value.artifacts.list_artifacts("math")] == [target]
            value.serving.set_served("math", {target: 100})
            scenario = value.lifecycle.registry.reload("math")
            assert scenario.artifact_status()["weights"] == {"active": target, "training_start": None}
            with pytest.raises(ValueError, match="no weights to restore"):
                value.serving.restore("math", 0)
            assert not runtime.submitted
            value.artifacts.train_from("math", target)
            scenario = value.lifecycle.registry.reload("math")
            assert scenario.artifact_status()["weights"] == {"active": target, "training_start": target}
            assert scenario.trainer.state["start"] and scenario.trainer.job_slot_free()
            train(value, 1)
            assert len(runtime.submitted) == 1

            # Starts can branch from the import or any earlier checkpoint.
            first = value.artifacts.list_artifacts("math")[0]["artifact_id"]
            ancestors: dict[str, tuple[str, ...]] = {target: (), first: (target,)}
            for index, choice in enumerate(parents, start=2):
                parent = list(ancestors)[choice % len(ancestors)]
                value.artifacts.train_from("math", parent)
                train(value, index)
                child = value.artifacts.list_artifacts("math")[0]["artifact_id"]
                assert child not in ancestors
                ancestors[child] = (parent, *ancestors[parent])
            scenario = value.lifecycle.registry.reload("math")
            for artifact_id, starts in ancestors.items():
                assert training_starts_of(scenario.resolve_artifact(artifact_id)[1]) == starts


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.from_regex("other-[a-z]{1,10}", fullmatch=True))
@example("qwen")
def test_a_mismatched_base_cannot_displace_a_persisted_default(other: str) -> None:
    with TemporaryDirectory() as root:
        tmp_path = Path(root)
        value, _, _ = dispatcher(tmp_path)
        with value:
            scenario = value.lifecycle.registry.get_or_create("math")
            for name, model in (("same", "stub"), ("other", other)):
                (tmp_path / name).mkdir()
                (tmp_path / name / BASE_FILE).write_text(BaseRoot({"model": model}).to_text())
            imported = value.artifacts.import_artifact(
                "math", opened(tmp_path / "same"), None, source=source(tmp_path / "same"), directory=store(tmp_path)
            )
            row = value.artifacts.list_artifacts("math")[0]
            assert (row["operation"], row["artifact_id"]) == ("import", imported.artifact_id)
            _, stored_artifact = scenario.resolve_artifact(imported.artifact_id)
            assert read_base_root(stored_artifact.materialize().local_path) == BaseRoot({"model": "stub"})
            with pytest.raises(ValueError, match=f"model: '{other}', not 'stub'"):
                value.artifacts.import_artifact(
                    "math",
                    opened(tmp_path / "other"),
                    None,
                    source=source(tmp_path / "other"),
                    directory=store(tmp_path),
                )
            assert len(value.artifacts.list_artifacts("math")) == 2

            before = scenario.serving_artifact_id()
            reloaded = value.lifecycle.registry.reload("math")
            assert reloaded.serving_artifact_id() == before
            assert value.artifacts.list_artifacts("math")[0] == row


@pytest.mark.integration
def test_import_refusals_then_duplicate_bytes_preserve_the_chain_across_restart(tmp_path) -> None:
    value, runtime, backend_factory = dispatcher(tmp_path)
    train(value, 1)
    wait_for_serving(value)
    scenario = value.lifecycle.registry.get_or_create("math")
    served = scenario.repository.require_current_artifact()
    checkpoint = scenario.repository.checkpoint_artifact
    trainer_state = dict(scenario.trainer.state)
    status = value.training_status.build()["scenarios"]["math"]["artifacts"]
    served_before = len(runtime.activated)
    runtime.restore_order.clear()
    steps = len(scenario.store.history())
    rows = value.artifacts.list_artifacts("math")
    missing_config = weights(tmp_path / "bad")
    (missing_config / "config.json").unlink()
    with pytest.MonkeyPatch.context() as monkeypatch:
        with pytest.raises(ValueError, match=r"config\.json and weight files"):
            value.artifacts.import_artifact(
                "math", opened(missing_config), None, source=source(missing_config), directory=store(tmp_path)
            )
        with pytest.raises(ValueError, match="has no component 'other'"):
            value.artifacts.import_artifact(
                "math",
                opened(weights(tmp_path / "good")),
                "other",
                source=source(tmp_path / "good"),
                directory=store(tmp_path),
            )
        monkeypatch.setattr(Trainer, "has_pending_commit", property(lambda self: True))
        stored_names: list[str] = []
        store_files = InMemoryContents.store

        def _store(contents: InMemoryContents, name: str, directory: Path) -> None:
            stored_names.append(name)
            store_files(contents, name, directory)

        monkeypatch.setattr(InMemoryContents, "store", _store)
        with pytest.raises(CommitPendingError, match="cannot import an artifact"):
            value.artifacts.import_artifact(
                "math", opened(tmp_path / "good"), None, source=source(tmp_path / "good"), directory=store(tmp_path)
            )
        assert len(scenario.store.history()) == steps
        assert value.artifacts.list_artifacts("math") == rows
        # The import found the pending commit before it wrote to the artifact store.
        assert stored_names == []
        assert scenario.repository.backend.contents.by_name == {}
    imported = value.artifacts.import_artifact(
        "math", opened(weights(tmp_path / "w9")), None, source=source(tmp_path / "w9"), directory=store(tmp_path)
    )

    # Nothing serves, trains from or moves to the artifact: the active selection, the chain tip and the start stay.
    assert scenario.repository.require_current_artifact() == served
    assert scenario.repository.checkpoint_artifact == checkpoint
    assert scenario.trainer.state == trainer_state
    assert value.training_status.build()["scenarios"]["math"]["artifacts"] == status
    assert runtime.activated[served_before:] == [] and runtime.restore_order == []
    record = scenario.store.history()[-1]
    assert (record.operation, record.checkpoint, record.component, record.metrics) == (
        "import",
        True,
        None,
        {"source": source(tmp_path / "w9")},
    )
    assert record.selection.artifact_ids == {"weights": imported.artifact_id}
    assert record.snapshot.parent_revision == checkpoint.revision
    row = value.artifacts.list_artifacts("math")[0]
    assert (row["operation"], row["artifact_id"]) == ("import", imported.artifact_id)
    assert "release_id" not in row and "content_id" not in row
    assert imported.artifact_id != record.snapshot.revision
    _, stored_artifact = scenario.resolve_artifact(imported.artifact_id)
    assert directory_checksum(stored_artifact.materialize().local_path) == directory_checksum(tmp_path / "w9")
    assert (row["source"], row["active"], row["activated"]) == (source(tmp_path / "w9"), False, False)

    # Importing the same bytes again creates another artifact identity.
    again = value.artifacts.import_artifact(
        "math", opened(weights(tmp_path / "again")), None, source=source(tmp_path / "again"), directory=store(tmp_path)
    )
    assert again.artifact_id != imported.artifact_id
    _, another_artifact = scenario.resolve_artifact(again.artifact_id)
    assert directory_checksum(another_artifact.materialize().local_path) == directory_checksum(
        stored_artifact.materialize().local_path
    )

    # The artifact is then an ordinary row: it serves and trains as any other.
    activated = value.serving.activate("math", imported.artifact_id)
    assert scenario.serving_artifact_id() == imported.artifact_id == activated.artifact_id
    value.artifacts.train_from("math", imported.artifact_id)
    # The training start names the imported artifact's snapshot; the training service imports it for a job.
    start = JobLoopState.from_dict(scenario.trainer.state).start
    assert start and SnapshotStart.from_text(start) is not None
    value.close()

    # A restart keeps the chain tip at the last training step and lists the imports.
    component = ImportingComponent(tmp_path / "restarted-export")
    restarted = assemble_dispatcher(
        backend_factory,
        live=live_objects(component, component.inference),
        local_artifact_dir=tmp_path / "restarted-staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario = restarted.lifecycle.registry.get_or_create("math")
        assert scenario is not None
        assert scenario.repository.checkpoint_artifact == checkpoint
        assert scenario.serving_artifact_id() == imported.artifact_id
        assert [row["operation"] for row in restarted.artifacts.list_artifacts("math")] == [
            "import",
            "import",
            "training",
            "creation",
        ]
        # Control names the training start and imports nothing; inference loads the selected import.
        wait_for_serving(restarted)
        assert component.restore_order == ["inference"]
        request = restarted.coordination.serving_requests.current_request("math")
        assert request is not None
        assert request.payload["artifact_id"] == imported.artifact_id
    finally:
        restarted.close()


class HeldStore:
    """Holds each store of content (``InMemoryContents.store``) after it copied the files, until ``release`` is set.

    ``started`` is released once for each store that waits, and ``names`` lists the contents."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started = threading.Semaphore(0)
        self.release = threading.Event()
        self.names: list[str] = []
        store_files = InMemoryContents.store

        def _store(contents: InMemoryContents, name: str, directory: Path) -> None:
            store_files(contents, name, directory)
            self.names.append(name)
            self.started.release()
            assert self.release.wait(30)

        monkeypatch.setattr(InMemoryContents, "store", _store)


@pytest.mark.integration
def test_concurrent_item_imports_leave_reads_free_and_replay_without_writing(tmp_path, monkeypatch) -> None:
    value, _, _ = dispatcher(tmp_path)
    scenario = value.lifecycle.registry.get_or_create("math")
    files = weights(tmp_path / "files")
    item = ItemIdentity("item-1", "artifact:of-the-item")
    held = HeldStore(monkeypatch)
    lists = ArtifactChanges.lists
    was_locked: list[bool] = []

    def is_locked() -> bool:
        with value.lifecycle.registry.lock_for("math", blocking=False) as acquired:
            return not acquired

    def recorded(changes: ArtifactChanges, component: str, artifact_id: str) -> bool:
        # The lock is reentrant, so another thread asks for it.
        with ThreadPoolExecutor(1) as pool:
            was_locked.append(pool.submit(is_locked).result())
        return lists(changes, component, artifact_id)

    monkeypatch.setattr(ArtifactChanges, "lists", recorded)
    try:
        with ThreadPoolExecutor(3) as pool:
            running = [
                pool.submit(
                    value.artifacts.import_artifact,
                    "math",
                    opened(files),
                    None,
                    source=source(files),
                    directory=store(tmp_path),
                    item=item,
                    item_owner="math",
                )
                for _ in range(2)
            ]
            try:
                assert held.started.acquire(timeout=30) and held.started.acquire(timeout=30)
                others = pool.submit(
                    lambda: (
                        value.records.accept_record(inference(1, scenario.serving_artifact_id())),
                        scenario.artifact_status(),
                        [row["operation"] for row in value.artifacts.list_artifacts("math")],
                    )
                )
                assert others.result(timeout=10)[-1] == ["creation"]
            finally:
                held.release.set()
            imported, other = (call.result(timeout=30) for call in running)
            assert imported.artifact_id == other.artifact_id == item.artifact_id
        # Each writer checks the item before and after storage. Replaying checks it only once.
        imported = value.artifacts.import_artifact(
            "math",
            opened(files),
            None,
            source=source(files),
            directory=store(tmp_path),
            item=item,
            item_owner="math",
        )
        assert imported.artifact_id == item.artifact_id
        assert was_locked == [True] * 5
        assert len(held.names) == 2
        assert [record.operation for record in scenario.store.history()].count("import") == 1
        assert scenario.repository.backend.contents.by_name == {}
        assert value.artifacts.list_artifacts("math")[0]["artifact_id"] == imported.artifact_id
        assert directory_checksum(
            scenario.resolve_artifact(imported.artifact_id)[1].materialize().local_path
        ) == directory_checksum(files)
    finally:
        value.close()


@pytest.mark.integration
@pytest.mark.parametrize("error", [ArtifactPublicationError, OSError])
def test_store_retries_leave_only_the_successful_publication_after_reload(
    tmp_path, caplog, error: type[Exception]
) -> None:
    value, _, _ = dispatcher(tmp_path)
    scenario = value.lifecycle.registry.get_or_create("math")
    files = weights(tmp_path / "files")
    store_files = InMemoryContents.store

    def _answer_lost(contents: InMemoryContents, name: str, directory: Path) -> None:
        store_files(contents, name, directory)
        raise error("the answer of the push was lost")

    def _full(contents: InMemoryContents, name: str, directory: Path) -> None:
        raise ArtifactPublicationError("the disk is full")

    def _no_answer(scenario: str) -> bool:
        raise ArtifactSourceError("the repository does not answer")

    def _no_marker(contents: InMemoryContents, name: str) -> None:
        raise PermissionError("the cache directory is read-only")

    with value:
        before = value.artifacts.list_artifacts("math")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(InMemoryContents, "store", _full)
            patch.setattr(value.lifecycle.registry.factory.backend_factory, "has_archived_registration", _no_answer)
            with pytest.raises(ArtifactPublicationError, match="the disk is full"):
                value.artifacts.import_artifact(
                    "math", opened(files), None, source=source(files), directory=store(tmp_path)
                )
        assert value.artifacts.list_artifacts("math") == before
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(InMemoryContents, "store", _answer_lost)
            with pytest.raises(error, match="answer of the push was lost"):
                value.artifacts.import_artifact(
                    "math", opened(files), None, source=source(files), directory=store(tmp_path)
                )
        assert scenario.repository.backend.contents.by_name == {}
        assert value.artifacts.list_artifacts("math") == before
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(InMemoryContents, "discard", _no_marker)
            imported = value.artifacts.import_artifact(
                "math", opened(files), None, source=source(files), directory=store(tmp_path)
            )
        assert value.artifacts.list_artifacts("math")[0]["artifact_id"] == imported.artifact_id
        assert "could not discard the stored content" in caplog.text
        reloaded = value.lifecycle.registry.reload("math")
        assert value.artifacts.list_artifacts("math")[1:] == before
        stored = reloaded.resolve_artifact(imported.artifact_id)[1]
        assert directory_checksum(stored.materialize().local_path) == directory_checksum(files)


@pytest.mark.integration
def test_an_ownership_change_stops_both_an_inflight_import_and_its_retry_before_deletion(
    tmp_path, monkeypatch
) -> None:
    value, _, _ = dispatcher(tmp_path)
    scenario = value.lifecycle.registry.get_or_create("math")
    files = weights(tmp_path / "files")
    held = HeldStore(monkeypatch)
    try:
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(
                value.artifacts.import_artifact,
                "math",
                opened(files),
                None,
                source=source(files),
                directory=store(tmp_path),
                item=ItemIdentity("item-1", "artifact:of-the-item"),
                item_owner="math",
            )
            try:
                assert held.started.acquire(timeout=30)
                # The item is one of the default owner, the scenario's own name.
                value.settings.set_scenario_owner("math", "acme")
            finally:
                held.release.set()
            with pytest.raises(ResourceConflictError, match="changed its owner"):
                running.result(timeout=30)
        assert [row["operation"] for row in value.artifacts.list_artifacts("math")] == ["creation"]
        assert scenario.repository.backend.contents.by_name == {}
        with pytest.raises(ResourceConflictError, match="changed its owner"):
            value.artifacts.import_artifact(
                "math",
                opened(files),
                None,
                source=source(files),
                directory=store(tmp_path),
                item=ItemIdentity("item-1", "artifact:of-the-item"),
                item_owner="math",
            )
        assert [row["operation"] for row in value.artifacts.list_artifacts("math")] == ["creation"]
        # The owner changed before the store, so the former owner's files were not written.
        assert len(held.names) == 1
        assert scenario.repository.backend.contents.by_name == {}
        # The component lists the ID of the item, so the import reads no file, and still stops.
        listed = value.artifacts.list_artifacts("math")[0]["artifact_id"]
        with pytest.raises(ResourceConflictError, match="changed its owner"):
            value.artifacts.import_artifact(
                "math",
                opened(files),
                None,
                source=source(files),
                directory=store(tmp_path),
                item=ItemIdentity("item-1", listed),
                item_owner="math",
            )
        with pytest.raises(ValueError, match="names the owner of the item"):
            value.artifacts.import_artifact(
                "math",
                opened(files),
                None,
                source=source(files),
                directory=store(tmp_path),
                item=ItemIdentity("item-1", "artifact:of-the-item"),
            )
        assert len(held.names) == 1

        held.release.clear()
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(
                value.artifacts.import_artifact,
                "math",
                opened(files),
                None,
                source=source(files),
                directory=store(tmp_path),
            )
            try:
                assert held.started.acquire(timeout=30)
                value.lifecycle.delete_scenario("math")
            finally:
                held.release.set()
            with pytest.raises(ScenarioNotFoundError):
                running.result(timeout=30)
        assert scenario.repository.backend.contents.by_name == {}
    finally:
        value.close()


class CountingReader(ArtifactSourceReader):
    """Opens ``mem://`` URIs as the full-weight artifact in ``directory`` and keeps each URI it opened."""

    def __init__(self, directory: Path) -> None:
        self.directory = weights(directory)
        self.read: list[str] = []

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("mem",)

    def open(self, uri: str) -> SourceFiles:
        self.read.append(uri)
        return DirectorySource(self.directory, source_version="v1", link=False)


@pytest.mark.integration
def test_an_invalid_source_never_reaches_the_reader_and_a_retry_records_its_version(tmp_path) -> None:
    value, _, _ = dispatcher(tmp_path)
    value.lifecycle.registry.get_or_create("math")
    reader = CountingReader(tmp_path / "mem")
    imports = ArtifactImports(ArtifactSources((reader,)), tmp_path / "imports")
    try:
        with pytest.raises(ValueError, match="has no component 'wieghts'"):
            imports.import_source(value, "math", "wieghts", "mem://model")
        with pytest.raises(ScenarioNotFoundError):
            imports.import_source(value, "other", None, "mem://model")
        assert reader.read == []
        # A new scenario from an item checks the component before it reads the item or its source: the item
        # does not exist, and the component error still comes first.
        with pytest.raises(ValueError, match="has no component 'wieghts'"):
            imports.item_start(value, "acme", "wieghts", "missing")
        assert reader.read == []
        assert imports.import_source(value, "math", None, "mem://model")["scenario"] == "math"
        assert reader.read == ["mem://model"]
        value.lifecycle.registry.reload("math")
        assert value.artifacts.list_artifacts("math")[0]["source"] == {"uri": "mem://model", "version": "v1"}
        assert reader.read == ["mem://model"]
    finally:
        value.close()


@pytest.mark.integration
def test_only_successful_local_and_pinned_imports_appear_in_the_http_catalog(tmp_path, monkeypatch) -> None:
    hub = MemoryHub(tmp_path / "cache", "org/model", {"config.json": b"{}", "model.safetensors": b"w9-weights"})
    monkeypatch.setattr("reef.artifact.sources.HfApi", lambda: hub)

    async def run() -> None:
        value, _, _ = dispatcher(tmp_path)
        value.lifecycle.registry.get_or_create("math")
        imports = ArtifactImports(ArtifactSources.from_setting(()), tmp_path / "imports")
        client = TestClient(TestServer(create_app(value, artifact_imports=imports)))
        await client.start_server()
        try:
            uri = weights(tmp_path / "source").as_uri()
            imported = await client.post("/reef/scenarios/math/artifacts", json={"source": uri})
            assert imported.status == 201
            receipt = await imported.json()
            assert receipt == {
                "scenario": "math",
                "component": receipt["component"],
                "artifact_id": receipt["artifact_id"],
            }
            listed = (await (await client.get("/reef/scenarios/math/artifacts")).json())["artifacts"]
            assert (listed[0]["operation"], listed[0]["source"]) == ("import", {"uri": uri, "version": ""})
            named = await client.post(
                f"/reef/scenarios/math/artifacts?component={receipt['component']}", json={"source": uri}
            )
            assert named.status == 201
            local_ids = [(await named.json())["artifact_id"], receipt["artifact_id"]]
            assert len(set(local_ids)) == 2
            # Each import's temporary directory is gone once it answers.
            assert list((tmp_path / "imports").iterdir()) == []

            missing_config = weights(tmp_path / "bad")
            (missing_config / "config.json").unlink()
            for body, message in (
                (b"not json", "Expecting value"),
                (b'{"uri": "file:///x"}', "an import is the object"),
                (b'{"source": "ftp://host/w"}', "no URI of a known scheme"),
                (b'{"source": "hf://model"}', "org/model syntax"),
                (b'{"source": "file:///missing"}', "absolute directory"),
                (f'{{"source": "{missing_config.as_uri()}"}}'.encode(), "config.json and weight files"),
            ):
                refused = await client.post("/reef/scenarios/math/artifacts", data=body)
                assert refused.status == 400 and message in await refused.text()
            # An unknown scenario is refused before the source is read.
            unknown = await client.post("/reef/scenarios/other/artifacts", json={"source": "file:///missing"})
            assert unknown.status == 404
            uri = f"hf://org/model@{COMMIT}"
            imported = await client.post("/reef/scenarios/math/artifacts", json={"source": uri})
            assert imported.status == 201
            receipt = await imported.json()
            # The layout check read no weights.
            assert "model.safetensors" not in hub.downloads
            listed = (await (await client.get("/reef/scenarios/math/artifacts")).json())["artifacts"]
            assert listed[0]["source"] == {"uri": uri, "version": COMMIT}
            # Reef stores the reference only.
            _, artifact = value.lifecycle.registry.get_or_create("math").resolve_artifact(receipt["artifact_id"])
            stored = artifact.materialize().local_path
            assert read_reference(stored) is not None and (stored / REFERENCE_FILE).is_file()
            assert not (stored / "model.safetensors").exists()

            # The revision must have the layout of the component's snapshots, and resolve.
            del hub.files["config.json"]
            refused = await client.post("/reef/scenarios/math/artifacts", json={"source": uri})
            assert refused.status == 400 and "config.json and weight files" in await refused.text()
            missing = await client.post("/reef/scenarios/math/artifacts", json={"source": f"hf://org/other@{COMMIT}"})
            assert missing.status == 400 and "names no revision" in await missing.text()
            final = (await (await client.get("/reef/scenarios/math/artifacts")).json())["artifacts"]
            assert [row["artifact_id"] for row in final if row["operation"] == "import"] == [
                receipt["artifact_id"],
                *local_ids,
            ]
            assert list((tmp_path / "imports").iterdir()) == []
            assert "model.safetensors" not in hub.downloads
        finally:
            await client.close()
            value.close()

    asyncio.run(run())


# Fixes: d9b9188db
@settings(max_examples=8, deadline=None)
@given(st.from_regex("component-[a-z]{1,6}", fullmatch=True), st.from_regex("item-[0-9]{1,5}", fullmatch=True))
def test_invalid_components_fail_before_any_item_or_source_read(component, item):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        value, _, _ = dispatcher(root)
        try:
            reader = CountingReader(root / "mem")
            imports = ArtifactImports(ArtifactSources((reader,)), root / "imports")
            with pytest.raises(ValueError, match=f"has no component '{component}'"):
                imports.item_start(value, "acme", component, item)
            assert not reader.read
            assert not value.scenarios.has("acme")
        finally:
            value.close()
