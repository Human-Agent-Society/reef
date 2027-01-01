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
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import wait_for_serving
from tests.support.trajectory_uploads import atif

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
from reef.core.training_jobs import SavedCheckpoint
from reef.deploy.server.startup_objects import with_harness_components
from reef.evaluation.activation import NeverActivate
from reef.execution.workers import ServiceSet
from reef.harness.adapters import get_adapter
from reef.harness.sync import HarnessFiles
from reef.inference.contracts import InferenceHandler
from reef.storage.data.items import NewItem
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.settings import HarnessDeploymentSettings
from reef.train.types.results import TrainingCommit


class FileJobs(StubTrainingComponent):
    """A training component named ``label`` whose ``n``-th job saves one text file, ``<label>.txt`` =
    ``<label> step <n>``. Its facts declare ``spec``."""

    def __init__(self, label: str, artifact_dir: Path, *, spec: ComponentSpec | None = None) -> None:
        super().__init__(artifact_dir, name=label, shares_scenarios=True, artifact_format=None, spec=spec)
        self.label = label

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        step = len(self.submitted)
        path = self.checkpoint_root / self.label / str(step)
        path.mkdir(parents=True)
        (path / f"{self.label}.txt").write_text(f"{self.label} step {step}", encoding="utf-8")
        return (SavedCheckpoint(0, str(path), str(path)),)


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


def file_jobs_live(tmp_path: Path) -> LiveObjects:
    """The live objects of ``composite_live`` whose harness training component is a ``FileJobs`` named
    ``harness``, which saves under ``tmp_path / "steps"``."""
    return composite_live(harness=FileJobs("harness", tmp_path / "steps", spec=TREE_SPEC))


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


@pytest.mark.integration
def test_each_component_of_an_item_root_is_checked_by_its_own_backend(tmp_path: Path) -> None:
    def root(name: str, weights_file: str, harness_file: str) -> ScenarioRoot:
        for component, file_name in (("weights", weights_file), ("harness", harness_file)):
            (tmp_path / name / component).mkdir(parents=True)
            (tmp_path / name / component / file_name).write_text("x", encoding="utf-8")
        components = {component: Artifact.local(tmp_path / name / component) for component in ("weights", "harness")}
        return ScenarioRoot(
            compose_snapshot(components, directory=tmp_path / name / "root"),
            RootSource("item", item="item-1", uri="file:///item", version=""),
        )

    weights, harness = RootFiles("stub", "manifest.json"), RootFiles("harness", "rules.md")
    live = LiveObjects(runtime=StubInferenceRuntime(), training=weights, harness=harness)
    # The facts of the weight backend check the weights alone: the harness tree holds no manifest of theirs.
    check_root_start(live, root("good", "manifest.json", "rules.md"))
    assert weights.checked == [["manifest.json"]]
    assert harness.checked == [["rules.md"]]
    with pytest.raises(ValueError, match=r"artifact is missing manifest\.json"):
        check_root_start(live, root("no-weights", "notes.txt", "rules.md"))
    with pytest.raises(ValueError, match=r"artifact is missing rules\.md"):
        check_root_start(live, root("no-tree", "manifest.json", "notes.txt"))
    # A deployment that declares the weights alone starts from a flat root, which the weight backend checks whole.
    weights_only = replace(live, harness=None)
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "manifest.json").write_text("x", encoding="utf-8")
    check_root_start(
        weights_only,
        ScenarioRoot(Artifact.local(flat), RootSource("item", item="item-1", uri="file:///item", version="")),
    )
    assert weights.checked[-1] == ["manifest.json"]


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
def test_a_flat_scenario_without_a_durable_log_still_serves_its_head(tmp_path: Path) -> None:
    """The harness head of a flat scenario is the served artifact, found on the chain when the log keeps no rows."""
    tree = tmp_path / "seed"
    tree.mkdir()
    (tree / "rules.md").write_text("seed")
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
        evolved = tmp_path / "evolved"
        evolved.mkdir()
        (evolved / "rules.md").write_text("evolved")
        scenario.training_commits.commit(TrainingCommit(state={}, artifact=Artifact.local(evolved)))
        head = scenario.repository.require_current_artifact().revision
        source = harness_manifest(dispatcher, "agent", form="source")
        assert source["files"] == {"rules.md": "evolved"}
        artifact_id = source["artifact_id"]
        assert artifact_id != head
        assert scenario.artifact_selection().components["harness"] == artifact_id
        assert any(
            row["artifact_id"] == artifact_id and row["active"] for row in scenario.artifact_catalog.artifacts()
        )
        assert (
            harness_manifest(dispatcher, "agent", artifact_id=artifact_id, form="source")["files"] == source["files"]
        )
        # The default form renders the source tree for the adapter.
        assert harness_manifest(dispatcher, "agent")["files"]["plugin/rules.md"].startswith("evolved")
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_evaluation_route_serves_a_loaded_scenario_and_records_nothing(tmp_path: Path) -> None:
    with closing(serve(tmp_path, live=composite_live({"AGENTS.md": "seed"}))) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        wait_for_serving(dispatcher, "agent")

        async def run() -> None:
            async with TestClient(TestServer(create_app(dispatcher, inference_handler=EchoHandler()))) as client:
                response = await client.post(
                    "/reef/scenarios/agent/evaluation/v1/chat/completions", json={"messages": []}
                )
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

        asyncio.run(run())
        assert scenario.records.count("agent") == 1
        assert dispatcher.lifecycle.registry.get_or_create("other", allow_implicit_creation=False) is None


@pytest.mark.integration
@pytest.mark.parametrize("composite", [True, False])
def test_only_a_deployment_of_several_components_evaluates_through_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, composite: bool
) -> None:
    """A deployment of several components (a training backend and a harness section) sends its evaluation calls back
    to the service and holds its local cycles until it answers. A deployment of one component keeps calling its
    runtime's endpoint directly: it gets no served endpoint and runs at once."""
    from reef.config.settings import ServiceSettings
    from reef.deploy.server import startup as assembly

    built: dict[str, Any] = {}

    def dispatcher(*args: Any, **kwargs: Any) -> SimpleNamespace:
        built.update(live=kwargs["live"], hold=kwargs["hold_local_cycles"])
        fake = SimpleNamespace(services=ServiceSet.of(kwargs["components"]), close=lambda: None)
        fake.start = lambda: fake
        return fake

    monkeypatch.setattr(assembly, "deployment_objects", lambda *args, **kwargs: LiveObjects())
    monkeypatch.setattr(assembly, "harness_components", lambda live, *args, **kwargs: live)
    monkeypatch.setattr(assembly, "assemble_dispatcher", dispatcher)
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path),
        port=8900,
        training_backend=LOCAL_TRAINING,
        harness_settings={"adapter": "pi"} if composite else None,
    )
    assembly.build_dispatcher(
        settings, hold_local_cycles=True, evaluation_token="rollout", components=frozenset({"control"})
    )
    if composite:
        assert built["hold"] is True
        assert built["live"].served_endpoint == ServedEndpoint("http://127.0.0.1:8900", token="rollout")
    else:
        assert built["hold"] is False and built["live"].served_endpoint is None


@pytest.mark.integration
def test_a_deployment_of_weights_and_a_harness_names_its_harness_component_in_its_served_endpoint() -> None:
    live = LiveObjects(
        runtime=StubInferenceRuntime(),
        training=config_facts(),
        served_endpoint=ServedEndpoint("http://127.0.0.1:8900", token="t"),
    )
    # The service builds the deployment's harness models with the name of the harness component.
    built = with_harness_components(live, HarnessDeploymentSettings(), {}, runs_training=False)
    served = harness_served_model(built, "agent", "harness")
    assert harness_served_model(built, "agent", "weights") is None
    # The evaluation calls of the harness go to the service's route that names the component.
    assert served is not None
    assert (served.base_url, served.api_key) == (
        "http://127.0.0.1:8900/reef/scenarios/agent/components/harness/evaluation",
        "t",
    )


@pytest.mark.integration
def test_composed_snapshot_links_carried_files_and_tolerates_an_empty_component(tmp_path: Path) -> None:
    weights = tmp_path / "w"
    weights.mkdir()
    (weights / "adapter.bin").write_bytes(b"\x00" * 16)
    harness = Artifact.local(tmp_path / "missing")
    composed = compose_snapshot({"weights": Artifact.local(weights), "harness": harness}, directory=tmp_path / "r")
    linked = tmp_path / "r" / "weights" / "adapter.bin"
    assert linked.read_bytes() == b"\x00" * 16
    assert linked.stat().st_nlink == 2
    assert (tmp_path / "r" / "harness").is_dir()
    assert TextFileTree().read_files(composed.component("harness")) is None


@pytest.mark.integration
def test_an_evaluation_call_during_a_delete_neither_holds_it_up_nor_brings_the_scenario_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delete closes the scenario's trainer, which can wait for the evaluation rollout in flight; the rollout's
    call must not wait for the scenario the delete holds, and must not create the scenario again once the delete
    ends."""
    closing, rollout_done = threading.Event(), threading.Event()
    dispatcher = serve(tmp_path, live=composite_live({"AGENTS.md": "seed"}))
    path = "/reef/scenarios/agent/evaluation/v1/chat/completions"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, inference_handler=EchoHandler()))) as client:
            trainer = dispatcher.lifecycle.registry.get_or_create("agent").trainer
            close = trainer.close

            def close_after_rollout() -> None:
                closing.set()
                rollout_done.wait(10)
                close()

            monkeypatch.setattr(trainer, "close", close_after_rollout)
            deleting = asyncio.create_task(asyncio.to_thread(dispatcher.lifecycle.delete_scenario, "agent"))
            assert await asyncio.to_thread(closing.wait, 10)
            try:
                # The rollout's call answers while the delete still waits for it: the scenario is gone.
                during = await asyncio.wait_for(client.post(path, json={"messages": []}), timeout=5)
                assert during.status == 404, await during.text()
            finally:
                rollout_done.set()
            deleted = await asyncio.wait_for(deleting, timeout=10)
            assert deleted["scenario"] == "agent"
            after = await client.post(path, json={"messages": []})
            assert after.status == 404, await after.text()

    try:
        asyncio.run(run())
        assert dispatcher.lifecycle.registry.get_or_create("agent", allow_implicit_creation=False) is None
    finally:
        rollout_done.set()
        dispatcher.close()


class WeightJobs(FileJobs):
    """Weight jobs whose scenarios start from the settings file (``CONFIG_START``)."""

    def stub_default_start(self) -> DefaultStart:
        return CONFIG_START


@pytest.mark.integration
def test_a_request_trains_the_weights_and_carries_the_harness_tree(tmp_path: Path) -> None:
    """A deployment that trains weights and declares a harness, whose scenario runs no recipe: a request's job makes
    a weights artifact, and the snapshot that publishes it carries the tree."""
    weights = WeightJobs("weights", tmp_path / "steps")
    live = composite_live({"AGENTS.md": "seed"}, training=weights)
    with closing(serve(tmp_path, live=live)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        wait_for_serving(dispatcher, "agent")
        assert ("weights", True) in [(each.component, each.trainer.trains) for each in scenario.trainers]
        artifact = Artifact(scenario.repository.require_current_artifact(), scenario.repository)
        local = artifact.component("weights").materialize().local_path
        assert json.loads((local / CONFIG_FILE).read_text()) == {"request_defaults": {"temperature": 0.2}}
        before = scenario.artifact_status()

        samples = dispatcher.storage.sample_store("agent", scenario.store)
        metadata = {"kind": "trajectory", "scenarios": {"agent": "train"}, "trajectory_sets": ["pick"]}
        samples.data.create(samples.owner, [NewItem("t1", atif("t1"), metadata)])
        body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
        dispatcher.records.accept_request("agent", body, request_id="one")
        wait_until(lambda: dispatcher.training_status.build()["scenarios"]["agent"]["finished_jobs"] == 1)
        after = scenario.artifact_status()
        assert after["weights"]["active"] != before["weights"]["active"]
        assert after["harness"] == before["harness"]
        manifest = harness_manifest(dispatcher, "agent", form="source")
        assert manifest["files"] == {"AGENTS.md": "seed"}
        assert set(manifest["components"]) == {"harness", "weights"}
        assert manifest["components"]["harness"] == after["harness"]["active"]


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
def test_the_check_of_a_component_judges_each_tree_of_a_commit_once_and_no_carried_component(tmp_path: Path) -> None:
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
        commit(tree("first", "one"))
        first = scenario.repository.materialize(current()).component("harness").artifact_id
        commit(tree("second", "two"))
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
