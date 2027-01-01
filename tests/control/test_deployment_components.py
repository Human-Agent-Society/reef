"""A deployment of one or two components: weights that hold a settings file, and a harness tree. Its scenarios run no
recipe."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactValidator
from reef.artifact.backend import DefaultStart
from reef.artifact.components import ComponentSpec, TextFileTree
from reef.artifact.composite import compose_snapshot
from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_manifest
from reef.control.scenario.live_objects import LiveObjects, ServedEndpoint, check_root_start, harness_served_model
from reef.core.snapshot import RootSource
from reef.evaluation.activation import NeverActivate
from reef.harness.adapters import get_adapter
from reef.harness.sync import HarnessFiles
from reef.inference.contracts import InferenceHandler
from reef.storage.data.items import NewItem
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot
from reef.train.types.results import TrainingCommit
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import wait_for_serving
from tests.support.trajectory_uploads import atif

LOCAL_TRAINING = "tests.support.training_deployment:LocalDeployment"
#: The settings file of the weights component.
CONFIG_FILE = "config.json"
#: The default start of the weights component: the settings file with request defaults.
CONFIG_START = DefaultStart(files={CONFIG_FILE: json.dumps({"request_defaults": {"temperature": 0.2}})})
#: The harness component of the deployment: the pi adapter's file tree.
TREE_SPEC = ComponentSpec(files=HarnessFiles(get_adapter("pi")), kind="harness")


def tree_facts(seed: Mapping[str, str] | None = None, validator: ArtifactValidator | None = None) -> DeclaredFacts:
    """The facts of a harness backend that runs no job: the tree ``TREE_SPEC``, which starts from ``seed`` (no
    file by default). ``validator`` admits each tree; the default admits any."""
    spec = TREE_SPEC if validator is None else replace(TREE_SPEC, validator=validator)
    return DeclaredFacts(spec, DefaultStart(files=seed or {}), name="harness")


def config_facts(start: DefaultStart = CONFIG_START) -> DeclaredFacts:
    """The facts of a training backend that runs no job: weights that start from ``start``, by default the
    settings file ``CONFIG_FILE``."""
    return DeclaredFacts(ComponentSpec(), start, name="weights")


def composite_live(seed: Mapping[str, str] | None = None, **live: Any) -> LiveObjects:
    """The live objects of a deployment that declares weights (``config_facts``), which a stub runtime serves,
    and a harness tree that starts from ``seed`` (``tree_facts``). ``live`` replaces or adds the other fields."""
    fields: dict[str, Any] = {
        "runtime": StubInferenceRuntime(),
        "training": config_facts(),
        "harness": tree_facts(seed),
        **live,
    }
    return LiveObjects(**fields)


def serve(
    tmp_path: Path,
    *,
    live: LiveObjects,
    hold_local_cycles: bool = False,
) -> Dispatcher:
    """A dispatcher over the objects of ``live``, with a data store of its own."""
    storage = SQLiteScenarioStorage(tmp_path / "records")
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        coordination=memory_coordination(),
        hold_local_cycles=hold_local_cycles,
    ).start()


class RootFiles(StubTrainingComponent):
    """A training component that starts only from a root that holds the file ``required``, as Tinker's needs its
    manifest; ``checked`` lists the file names of each root that it was asked about."""

    def __init__(self, name: str, required: str) -> None:
        super().__init__(name=name)
        self.required = required
        self.checked: list[list[str]] = []

    stub_start_files = None

    def root_start(self, root: ScenarioRoot) -> str:
        names = sorted(path.name for path in root.local_directory().iterdir())
        self.checked.append(names)
        if self.required not in names:
            raise ValueError(f"artifact is missing {self.required}")
        return self.base_start


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.binary(max_size=128), st.text("abcde", min_size=1, max_size=8))
@example(b"\0" * 16, "x")
def test_composing_a_snapshot_preserves_links_and_checks_each_backend_in_isolation(data, text):
    with TemporaryDirectory() as root:
        directory = Path(root)
        weights, harness = RootFiles("stub", "manifest.json"), RootFiles("harness", "rules.md")
        live = LiveObjects(runtime=StubInferenceRuntime(), training=weights, harness=harness)
        source = RootSource("item", item="item-1", uri="file:///item", version="")
        flat, tree = directory / "flat", directory / "tree"
        flat.mkdir()
        manifest = flat / "manifest.json"
        manifest.write_text(text)
        check_root_start(replace(live, harness=None), ScenarioRoot(Artifact.local(flat), source))
        assert weights.checked == [["manifest.json"]]
        components = {"weights": Artifact.local(flat), "harness": Artifact.local(tree)}
        binary = flat / "adapter.bin"
        binary.write_bytes(data)
        empty = compose_snapshot(components, directory=directory / "empty")
        linked = directory / "empty/weights/adapter.bin"
        assert linked.read_bytes() == data and linked.samefile(binary) and linked.stat().st_nlink == 2
        assert (directory / "empty/harness").is_dir() and TextFileTree().read_files(empty.component("harness")) is None
        binary.unlink()
        tree.mkdir()
        (tree / "notes.txt").write_text(text)

        def check(name):
            check_root_start(live, ScenarioRoot(compose_snapshot(components, directory=directory / name), source))

        with pytest.raises(ValueError, match=r"artifact is missing rules\.md"):
            check("no-tree")
        (tree / "notes.txt").rename(tree / "rules.md")
        manifest.rename(flat / "notes.txt")
        with pytest.raises(ValueError, match=r"artifact is missing manifest\.json"):
            check("no-weights")
        (flat / "notes.txt").rename(manifest)
        check("good")
        assert weights.checked[-1] == ["manifest.json"] and harness.checked[-1] == ["rules.md"]
        assert linked.read_bytes() == data and TextFileTree().read_files(empty.component("harness")) is None


class EchoHandler(InferenceHandler):
    """Answer every chat completion with one word, so a test can tell served from recorded."""

    async def inference(self, artifact, path, payload):
        return {
            "id": "chat-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        }

    async def inference_stream(self, artifact, path, payload):
        raise NotImplementedError


@pytest.mark.integration
def test_new_flat_heads_replace_the_served_and_rendered_tree_without_a_durable_log(tmp_path: Path) -> None:
    """The harness head of a flat scenario is the served artifact, found on the chain when the log keeps no rows."""
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(harness=tree_facts({"rules.md": "seed"})),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None and not scenario.store.durable
        previous = None
        for text in ("evolved", "newer"):
            tree = tmp_path / text
            tree.mkdir()
            (tree / "rules.md").write_text(text)
            scenario.training_commits.commit(TrainingCommit(state={}, artifact=Artifact.local(tree)))
            source = harness_manifest(dispatcher, "agent", form="source")
            assert source["files"] == {"rules.md": text}
            current = source["artifact_id"]
            assert current != previous and current != scenario.repository.require_current_artifact().revision
            previous = current
            assert scenario.artifact_selection().components["harness"] == current
            assert [row["artifact_id"] for row in scenario.artifact_catalog.artifacts() if row["active"]] == [current]
            assert harness_manifest(dispatcher, "agent")["files"]["plugin/rules.md"].startswith(text)
            assert (
                harness_manifest(dispatcher, "agent", artifact_id=current, form="source")["files"] == source["files"]
            )
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_only_inference_is_recorded_and_evaluation_cannot_revive_a_deleting_scenario(tmp_path, monkeypatch):
    started, rollout_done = threading.Event(), threading.Event()
    path = "/reef/scenarios/agent/evaluation/v1/chat/completions"
    with closing(serve(tmp_path, live=composite_live({"AGENTS.md": "seed"}))) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        wait_for_serving(dispatcher, "agent")

        async def run() -> None:
            async with TestClient(TestServer(create_app(dispatcher, inference_handler=EchoHandler()))) as client:
                response = await client.post(path, json={"messages": []})
                assert response.status == 200, await response.text()
                assert "x-reef-agent-record-id" not in response.headers
                assert (await response.json())["choices"][0]["message"]["content"] == "ok"
                missing = await client.post("/reef/scenarios/agent/evaluation/v1/nothing", json={})
                assert missing.status == 404
                # An evaluation call never creates a scenario: only a loaded one has rollouts.
                unknown = await client.post(
                    "/reef/scenarios/other/evaluation/v1/chat/completions", json={"messages": []}
                )
                assert unknown.status == 404
                assert scenario.records.count("agent") == 0
                # The same call on the inference route is recorded.
                served = await client.post(
                    "/v1/chat/completions", headers={"x-reef-scenario": "agent"}, json={"messages": []}
                )
                assert served.status == 200, await served.text()
                assert "x-reef-agent-record-id" in served.headers
                assert scenario.records.count("agent") == 1
                close = scenario.trainer.close

                def close_after_rollout():
                    started.set()
                    rollout_done.wait(20)
                    close()

                monkeypatch.setattr(scenario.trainer, "close", close_after_rollout)
                deleting = asyncio.create_task(asyncio.to_thread(dispatcher.lifecycle.delete_scenario, "agent"))
                try:
                    assert await asyncio.to_thread(started.wait, 10)
                    during = await asyncio.wait_for(client.post(path, json={"messages": []}), timeout=5)
                    assert during.status == 404 and not deleting.done()
                finally:
                    rollout_done.set()
                    deleted = await asyncio.wait_for(deleting, timeout=10)
                assert deleted["scenario"] == "agent"
                after = await client.post(path, json={"messages": []})
                assert after.status == 404

        asyncio.run(run())
        assert dispatcher.lifecycle.registry.get_or_create("agent", allow_implicit_creation=False) is None
        assert dispatcher.lifecycle.registry.get_or_create("other", allow_implicit_creation=False) is None


@pytest.mark.integration
@pytest.mark.parametrize("composite", [True, False])
def test_dispatcher_builds_the_harness_endpoint_only_for_a_composite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, composite: bool
) -> None:
    """A deployment of several components (a training backend and a harness section) sends its evaluation calls back
    to the service and holds its local cycles until it answers. A deployment of one component keeps calling its
    runtime's endpoint directly: it gets no served endpoint and runs at once."""
    from reef.config.settings import ServiceSettings
    from reef.deploy.server import startup as assembly

    monkeypatch.setattr(
        assembly,
        "deployment_objects",
        lambda *args, **kwargs: LiveObjects(runtime=StubInferenceRuntime(), training=config_facts()),
    )
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path),
        artifact_cache_dir=str(tmp_path / "cache"),
        port=8900,
        training_backend=LOCAL_TRAINING,
        harness_settings={"adapter": "pi"} if composite else None,
    )
    with closing(
        assembly.build_dispatcher(
            settings, hold_local_cycles=True, evaluation_token="rollout", components=frozenset({"control"})
        )
    ) as dispatcher:
        live = dispatcher.live
        assert dispatcher.lifecycle.local_workers.cycles_run() is not composite
        if composite:
            served = harness_served_model(live, "agent", "harness")
            assert harness_served_model(live, "agent", "weights") is None
            assert served is not None and (served.base_url, served.api_key) == (
                "http://127.0.0.1:8900/reef/scenarios/agent/components/harness/evaluation",
                "rollout",
            )
            assert live.served_endpoint == ServedEndpoint("http://127.0.0.1:8900", token="rollout")
        else:
            assert live.served_endpoint is None
        dispatcher.open_local_cycles()
        assert dispatcher.lifecycle.local_workers.cycles_run()


class WeightJobs(StubTrainingComponent):
    """Weight jobs whose scenarios start from the settings file (``CONFIG_START``)."""

    def stub_default_start(self) -> DefaultStart:
        return CONFIG_START


@pytest.mark.integration
def test_training_preserves_the_harness_across_weights_updates_and_repeated_requests(tmp_path: Path) -> None:
    """A deployment that trains weights and declares a harness, whose scenario runs no recipe: a request's job makes
    a weights artifact, and the snapshot that publishes it carries the tree."""
    weights = WeightJobs(tmp_path / "steps", name="weights", shares_scenarios=True, artifact_format=None)
    live = composite_live({"AGENTS.md": "seed"}, training=weights)
    with closing(serve(tmp_path, live=live)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        wait_for_serving(dispatcher, "agent")
        assert scenario is not None
        assert ("weights", True) in [(each.component, each.trainer.trains) for each in scenario.trainers]
        artifact = Artifact(scenario.repository.require_current_artifact(), scenario.repository)
        local = artifact.component("weights").materialize().local_path
        assert local is not None
        assert json.loads((local / CONFIG_FILE).read_text()) == {"request_defaults": {"temperature": 0.2}}
        before = scenario.artifact_status()

        samples = dispatcher.storage.sample_store("agent", scenario.store)
        metadata = {"kind": "trajectory", "scenarios": {"agent": "train"}, "trajectory_sets": ["pick"]}
        assert samples is not None
        samples.data.create(samples.owner, [NewItem("t1", atif("t1"), metadata)])
        body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
        for count, request_id in enumerate(("one", "two"), 1):
            dispatcher.records.accept_request("agent", body, request_id=request_id)

            def finished(expected: int = count) -> bool:
                return dispatcher.training_status.build()["scenarios"]["agent"]["finished_jobs"] == expected

            wait_until(finished)
            current = scenario.artifact_status()
            assert current["harness"] == before["harness"]
            assert current["weights"]["active"] != before["weights"]["active"]
            before = current

        manifest = harness_manifest(dispatcher, "agent", form="source")
        assert manifest["files"] == {"AGENTS.md": "seed"}
        assert set(manifest["components"]) == {"harness", "weights"}
        assert manifest["components"]["harness"] == before["harness"]["active"]


class CountedChecks(ArtifactValidator):
    """Refuse a tree of which one file says unvetted, and count the trees that it judged."""

    def __init__(self) -> None:
        self.count = 0

    def validate(self, artifact: Artifact) -> None:
        self.count += 1
        root = artifact.materialize().local_path
        assert root is not None
        if any("unvetted" in path.read_text(encoding="utf-8") for path in Path(root).rglob("*.txt")):
            raise ValueError("validator refused the artifact")


@pytest.mark.integration
def test_validation_runs_once_per_new_tree_and_never_again_on_reactivation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The facts of the harness backend declare the check of the harness component. It admits each commit of that
    component before the commit is stored, and a tree that it refuses is not published. An activation runs no check,
    of an earlier version or of a held one: the commit of the version admitted each component."""
    checks = CountedChecks()
    live = composite_live(training=config_facts(DefaultStart()), harness=tree_facts({}, validator=checks))

    def tree(name: str, text: str) -> Artifact:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "notes.txt").write_text(text, encoding="utf-8")
        return Artifact.local(directory)

    with closing(serve(tmp_path / "service", live=live)) as dispatcher:
        scenario, _ = dispatcher.lifecycle.create_scenario("agent")
        current = scenario.repository.require_current_artifact

        def commit(artifact: Artifact, **fields: Any) -> None:
            scenario.training_commits.commit(
                TrainingCommit(state={}, artifact=artifact, **fields), component="harness"
            )

        seed = current()
        with pytest.raises(ValueError, match="validator refused the artifact"):
            commit(tree("refused", "unvetted"))
        assert current() == seed
        # An import is checked too, and a refused one adds no artifact.
        listed = dispatcher.artifacts.list_artifacts("agent")
        with pytest.raises(ValueError, match="validator refused the artifact"):
            dispatcher.artifacts.publish_import(
                "agent", tree("imported", "unvetted"), "harness", source={"uri": "file:x", "version": ""}
            )
        assert dispatcher.artifacts.list_artifacts("agent") == listed
        checks.count = 0
        commit(tree("first", "one"))
        assert checks.count == 1
        first = scenario.repository.materialize(current()).component("harness").artifact_id
        commit(tree("second", "two"))
        assert checks.count == 2
        checks.count = 0
        dispatcher.serving.activate("agent", first, "harness")
        assert scenario.repository.materialize(current()).component("harness").artifact_id == first
        assert checks.count == 0
        head = current()
        # A held commit waits for a person to activate it.
        scenario.set_activation_rule(NeverActivate())
        commit(tree("third", "three"))
        assert current() == head
        assert checks.count == 1
        held = scenario.repository.materialize(scenario.store.history()[-1].snapshot).component("harness").artifact_id
        assert dispatcher.serving.activate("agent", held, "harness").artifact_id == held
        assert checks.count == 1

        assert dispatcher.serving.activate("agent", first, "harness").artifact_id == first
        assert checks.count == 1
        assert harness_manifest(dispatcher, "agent", form="source")["files"] == {"notes.txt": "one"}

        # The activation committed but its reply was lost. Recovering the selection cannot run
        # a fresh validation of a tree the service already admitted.
        registry = dispatcher.lifecycle.registry
        with registry.lock_for("agent"):
            append = scenario.commits.append

            def lost(record):
                append(record)
                raise ConnectionError("reply lost")

            with monkeypatch.context() as patch:
                patch.setattr(scenario.commits, "append", lost)
                with pytest.raises(ConnectionError, match="reply lost"):
                    dispatcher.serving.activate("agent", held, "harness")
            recovered = registry.get_settled("agent")
            assert recovered is not None and recovered is not scenario
            assert recovered.active_artifact_ids()["harness"] == held
            assert checks.count == 1
