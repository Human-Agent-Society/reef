"""A split deployment: control and the training service share the store, and no directory.

Each test runs control as a dispatcher without the training service, and the training service as the two workers
that it runs for a component. Everything of the training service is under ``tmp_path / "training"``: the state of
its components, its checkpoints and its clone of the artifact repository. Everything of control is under
``tmp_path / "control"``. The artifact repository is a real Git LFS repository beside them.

What the tests prove, and what they do not:

- ``weight_bytes_in`` reads every file under control's directory and looks for the bytes of the weight files. It
  finds bytes that any thread or subprocess of control wrote there, in a checkout, an LFS object or a copy. It does
  not find a file that control only read from the training service's directory.
- Control's ``harness.state_dir`` is another directory than the training service's, and the tests check that
  control wrote nothing there and still serves the step's records and progress: it has them from the store.
- The tests do not prove that control opens no path of the training service. Both run in one process here, so no
  check of file access can tell them apart.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from tests.support.harness_jobs import changed_rules, harness_recipe
from tests.support.harness_service import report_records
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import became_true, wait_until
from tests.support.records import report, token_inference
from tests.support.runtime_stubs import VERSION_FILE, StubFacts, StubInferenceRuntime, StubTrainingComponent
from tests.support.samples import data_storage

from reef.artifact.artifact import Artifact, ArtifactValidator
from reef.artifact.backend import ArtifactBackend
from reef.artifact.components import ComponentSpec
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.sources import REFERENCE_FILE, DirectorySource, HuggingFaceRevision
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_import, harness_manifest, harness_step_records, step_progress
from reef.control.operations.scenario_files import artifact_directory
from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects, deployment_checks
from reef.control.scenario.registration import ItemStart
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.snapshot import ItemIdentity
from reef.core.training_jobs import SavedCheckpoint
from reef.core.work.samples import MAKE_SAMPLES_KIND, SAMPLES_QUEUE
from reef.core.work.scenario import DELETES_QUEUE
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE
from reef.execution.workers import SERVICE_NAMES
from reef.harness.tree.tree import TreePatch
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.coordination.store import open_coordination
from reef.train.component import TrainingComponent
from reef.train.service.job_queue import scenario_jobs
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker, discard_ended_content

#: The bytes that every weight file of these tests holds, which no other file holds.
SENTINEL = b"reef-weight-bytes-that-control-must-not-hold:" + bytes(range(256)) * 64
MODEL = "model.safetensors"
#: The bound of one wait, for a host that runs many tests at once. No test waits a fixed time.
WAIT_SECONDS = 180.0


class SentinelWeights(StubTrainingComponent):
    """A training component whose every checkpoint holds a weight file with ``SENTINEL``, the job's number and
    ``marker``. A job trains only while ``may_train`` is set, which it is unless a test clears it."""

    def __init__(self, checkpoint_root: Path) -> None:
        super().__init__(checkpoint_root)
        self.may_train = Event()
        self.may_train.set()
        self.marker = b""

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        if not self.may_train.wait(WAIT_SECONDS):
            raise RuntimeError("the test did not let the weights train")
        (checkpoint,) = super().train(job)
        (Path(checkpoint.path) / MODEL).write_bytes(SENTINEL + str(len(self.submitted)).encode() + self.marker)
        return (checkpoint,)


#: The bytes in a weight file, or in a reference, that ``SentinelCheck`` refuses.
REFUSED = b"refused-weights"


class SentinelCheck(ArtifactValidator):
    """Refuse weights any file of which holds ``REFUSED``. It reads every file of the artifact that it gets, and
    ``directories`` lists the local directory of each one."""

    def __init__(self) -> None:
        self.directories: list[Path] = []

    def validate(self, artifact: Artifact) -> None:
        directory = artifact.local_path
        assert directory is not None, "a check gets the files of an artifact in a local directory"
        self.directories.append(directory)
        if any(REFUSED in path.read_bytes() for path in directory.rglob("*") if path.is_file()):
            raise ValueError("the check refused the weights")


class PinnedWeights(DirectorySource):
    """A directory of weights whose source keeps it fixed, as a Hugging Face commit does: the import stores the
    reference to ``repository``, not the weights."""

    def __init__(self, directory: Path, repository: str) -> None:
        super().__init__(directory, source_version="0" * 40, link=False)
        self.repository = repository

    @property
    def reference(self):
        return {REFERENCE_FILE: json.dumps(HuggingFaceRevision(self.repository, "0" * 40).to_dict()).encode()}


def weight_bytes_in(directory: Path) -> list[str]:
    """The files under ``directory`` that hold ``SENTINEL``, as paths under it."""
    marker = SENTINEL[:64]
    found = []
    for folder, _, names in os.walk(directory):
        for name in names:
            path = Path(folder) / name
            try:
                holds = not path.is_symlink() and marker in path.read_bytes()
            except FileNotFoundError:
                # A service removes its temporary files while this reads the directory.
                continue
            if holds:
                found.append(str(path.relative_to(directory)))
    return sorted(found)


def git_backends(root: Path) -> ArtifactBackend:
    """The artifact store of one service: its own work and cache directories under ``root``, over the repository
    that both services reach."""
    return GitLFSRepositoryBackend.factory(
        root.parent / "artifacts.git", work_dir=root / "artifact-work", cache_dir=root / "artifact-cache"
    )


def stored_content_refs(tmp_path: Path) -> list[str]:
    """The refs of the stored content that the artifact repository holds, of every scenario."""
    return subprocess.run(
        [
            "git",
            "--git-dir",
            str(tmp_path / "artifacts.git"),
            "for-each-ref",
            "--format=%(refname)",
            "refs/reef/contents",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()


@contextmanager
def split(
    tmp_path: Path,
    recipe: Recipe,
    live: LiveObjects,
    components: tuple[TrainingComponent, ...],
    *,
    inference_apart: bool = False,
    data_apart: bool = False,
    harness_apart: bool = False,
    samples_apart: bool = False,
    services: dict[str, Dispatcher] | None = None,
) -> Iterator[Dispatcher]:
    """Control over ``recipe`` with the facts of ``live`` and no training component, while the training service
    runs ``components`` from the same queue. The control process also runs the other services. With
    ``inference_apart``, ``data_apart``, ``harness_apart`` or ``samples_apart``, that service is a dispatcher of its
    own, with its own directory ``tmp_path / <service>``; with ``inference_apart`` it has its own runtime, so the weights that it
    loads are not under control's. ``services`` gets each dispatcher that runs apart, by its service name."""
    storage = data_storage(tmp_path / "records")
    # The work queues live beside the records, so each service opens the coordination store itself.
    coordination = open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None)
    names = {
        name
        for name, apart in (
            ("inference", inference_apart),
            ("data", data_apart),
            ("harness", harness_apart),
            ("samples", samples_apart),
        )
        if apart
    }
    control = assemble_dispatcher(
        git_backends(tmp_path / "control"),
        live=replace(live, training=live.training_facts, harness=live.harness_facts, data_store=storage.data),
        local_artifact_dir=tmp_path / "control" / "staged",
        scenario_storage=storage,
        record_storage=storage.inner,
        coordination=coordination,
        components=frozenset(SERVICE_NAMES) - {"training"} - names,
        recipes=FixedRecipe(recipe),
    ).start()
    apart: dict[str, Dispatcher] = {} if services is None else services
    for name in sorted(names):
        service_storage = data_storage(tmp_path / "records")
        apart[name] = assemble_dispatcher(
            git_backends(tmp_path / name),
            live=replace(
                live, training=live.training_facts, harness=live.harness_facts, data_store=service_storage.data
            ),
            local_artifact_dir=tmp_path / name / "staged",
            scenario_storage=service_storage,
            record_storage=service_storage.inner,
            coordination=open_coordination(
                "sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None
            ),
            components=frozenset({name}),
            recipes=FixedRecipe(recipe),
        ).start()
    training_backends = git_backends(tmp_path / "training")
    workers: list[TrainingJobWorker | TrainingCheckWorker] = []
    for component in components:
        workers.append(
            TrainingJobWorker(
                component,
                coordination.work_queue,
                control.job_directory_store,
                training_backends,
                checks=deployment_checks(live),
                worker_id=f"split-training-jobs-{component.facts.name}",
                local_artifact_dir=tmp_path / "training" / "staged",
                poll_seconds=0.02,
            )
        )
        workers.append(
            TrainingCheckWorker(
                component,
                coordination.work_queue,
                control.job_directory_store,
                training_backends,
                worker_id=f"split-training-checks-{component.facts.name}",
                local_artifact_dir=tmp_path / "training" / "staged",
                poll_seconds=0.02,
            )
        )
    for worker in workers:
        worker.start()
    try:
        yield control
    finally:
        for worker in reversed(workers):
            worker.stop()
        for service in apart.values():
            service.close()
        control.close()


def changing_rules(workspace, services) -> None:
    """A harness method that rewrites the rules of the tree, and records a note."""
    workspace.write_tree(workspace.tree().apply(TreePatch(changed_rules("marker rules\n"))))
    workspace.write_output("added a rule", {"rules": 1})


@pytest.fixture
def real_lfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Git and Git LFS without the user's configuration."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


@pytest.mark.integration
@pytest.mark.parametrize("samples_apart", [False, True])
def test_a_weight_scenario_trains_serves_and_is_deleted_with_no_weight_byte_in_control(
    tmp_path: Path, real_lfs: None, samples_apart: bool
) -> None:
    component = SentinelWeights(tmp_path / "training" / "checkpoints")
    live = LiveObjects(runtime=StubInferenceRuntime(), training=component.facts)
    # The inference service of this process is the reader of the weights; control's own steps are checked before
    # anything serves, with the services that load weights left out.
    with split(
        tmp_path, TestPolicyRecipe(max_artifact_lag=4), live, (component,), samples_apart=samples_apart
    ) as control:
        scenario = control.lifecycle.registry.get_or_create("math")
        root = scenario.serving_artifact_id()
        control.records.accept_record(token_inference("i1", artifact_id=root))
        control.records.accept_record(report("r1", "i1"))
        wait_until(
            lambda: scenario.trainer.state["finished_jobs"] == 1,
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the job did not train to a commit",
        )
        # Control formed the report's set; the samples service apart made its sample, and control queued nothing
        # for a samples service in its own process.
        made = [
            item.state
            for item in control.coordination.work_queue.items(SAMPLES_QUEUE, scenario="math", kind=MAKE_SAMPLES_KIND)
        ]
        assert made == (["finished"] if samples_apart else [])

        # The checkpoint was committed by name, from a directory that only the training service has.
        (job,) = scenario_jobs(control.coordination.work_queue, "math")
        assert job["state"] == "finished"
        (checkpoint,) = job["checkpoints"]
        assert checkpoint["content"] and checkpoint["path"].startswith(str(tmp_path / "training"))
        status = control.training_status.build()["scenarios"]["math"]
        assert status["last_training_commit"]["metrics"]["training_job"]["event"] == "finished"
        trained = scenario.artifact_status()["weights"]["active"]
        assert trained != root
        control.serving.activate("math", root)
        control.serving.activate("math", trained)
        control.artifacts.train_from("math", root)
        _, snapshot = scenario.resolve_artifact(trained)
        # The serving runtime of this process made the weights local, as the reader of the weights; a snapshot
        # that the committer resolved has no file.
        assert snapshot.local_path is None
        assert (snapshot.materialize().local_path / VERSION_FILE).read_text() == "w1"

        assert control.lifecycle.delete_scenario("math")["scenario"] == "math"
        control.lifecycle.sweeper.sweep()
        wait_until(
            lambda: all(item.final for item in control.coordination.work_queue.items(CHECKS_QUEUE)),
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the training service did not answer the archive request",
        )
    assert not list((tmp_path / "control").rglob("checkpoints"))
    assert stored_content_refs(tmp_path) == []


@pytest.mark.integration
def test_a_check_that_reads_the_weights_runs_where_they_are_and_brings_no_weight_byte_to_control(
    tmp_path: Path, real_lfs: None
) -> None:
    """The weights' check reads their files. The training service runs it on each checkpoint before it stores it,
    and control runs it on the reference that an import stores. An activation and a restore run no check. A
    train-from and a new trainer's root make local only the files that the facts' start checks read
    (``TrainingBackendFacts.start_files``). The inference service runs apart, so every weight byte under control's
    directory would be one that control fetched; after each operation, none is there. A refusal still refuses: a
    refused checkpoint fails its job, and a refused import raises the check's ``ValueError``, as before."""
    component = SentinelWeights(tmp_path / "training" / "checkpoints")
    # The facts of the training backend declare the weights that ``check`` admits.
    check = SentinelCheck()
    live = LiveObjects(runtime=StubInferenceRuntime(), training=StubFacts(component, ComponentSpec(validator=check)))
    recipe = TestPolicyRecipe(max_artifact_lag=4)
    control_directory = tmp_path / "control"
    done: list[str] = []

    def checked(operation: str) -> None:
        assert weight_bytes_in(control_directory) == [], f"after {operation} (before it: {done})"
        done.append(operation)

    with split(tmp_path, recipe, live, (component,), inference_apart=True) as control:
        scenario = control.lifecycle.registry.get_or_create("math")
        root = scenario.serving_artifact_id()
        control.records.accept_record(token_inference("i1", artifact_id=root))
        control.records.accept_record(report("r1", "i1"))
        wait_until(
            lambda: scenario.trainer.state["finished_jobs"] == 1,
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the job did not train to a commit",
        )
        trained = scenario.artifact_status()["weights"]["active"]
        assert trained != root
        after_training = scenario.commit_number
        # The check read the checkpoint in the training service's own directory.
        assert [path.is_relative_to(tmp_path / "training") for path in check.directories] == [True]
        checked("a training commit")

        component.marker = REFUSED
        control.records.accept_record(token_inference("i2", artifact_id=trained))
        control.records.accept_record(report("r2", "i2"))
        wait_until(
            lambda: scenario.trainer.state["finished_jobs"] == 2,
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the refused job did not end",
        )
        refused = [job for job in scenario_jobs(control.coordination.work_queue, "math") if job["state"] == "failed"]
        assert len(refused) == 1 and "the check refused the weights" in refused[0]["error"]
        assert refused[0]["checkpoints"] == []
        assert scenario.trainer.state["last_job"]["event"] == "failed"
        assert scenario.artifact_status()["weights"]["active"] == trained
        checked("a refused training commit")

        given = tmp_path / "given"
        given.mkdir()
        (given / "config.json").write_text("{}")
        (given / MODEL).write_bytes(SENTINEL + b"given")
        for work in ("import-work", "refused-import-work"):
            (control_directory / work).mkdir()
        imported = control.artifacts.import_artifact(
            "math",
            PinnedWeights(given, "org/weights"),
            None,
            source={"uri": f"hf://org/weights@{'0' * 40}", "version": "0" * 40},
            directory=control_directory / "import-work",
        )
        # Control checked what it stored: the reference, in its own import directory.
        assert check.directories[-1] == control_directory / "import-work"
        checked("an import")
        with pytest.raises(ValueError, match="the check refused the weights"):
            control.artifacts.import_artifact(
                "math",
                PinnedWeights(given, "org/refused-weights"),
                None,
                source={"uri": f"hf://org/refused-weights@{'0' * 40}", "version": "0" * 40},
                directory=control_directory / "refused-import-work",
            )
        checked("a refused import")

        checks = len(check.directories)
        control.serving.activate("math", imported.artifact_id)
        checked("activate the import")
        control.serving.activate("math", root)
        checked("activate the root")
        assert control.serving.restore("math", after_training) == {"weights": trained}
        checked("restore")
        # A selection checks nothing: each artifact was admitted when it was stored.
        assert len(check.directories) == checks
        # The facts' start check of a train-from reads only the files that the facts name, and the stub's none.
        control.artifacts.train_from("math", trained)
        checked("train from an earlier commit")

        # A scenario whose root is an artifact item: its new trainer's start check reads only those files too. The
        # stub trains one scenario per process, so the first goes first.
        control.lifecycle.delete_scenario("math")
        item = ItemStart(
            ItemIdentity("weights-item"),
            f"hf://org/weights@{'0' * 40}",
            PinnedWeights(given, "org/weights"),
        )
        other, created = control.lifecycle.create_scenario("item", item)
        assert created and other.trainer.state["finished_jobs"] == 0
        checked("create a scenario from an item root")
    assert not list(control_directory.rglob("checkpoints"))


@pytest.mark.integration
def test_a_harness_scenario_trains_shows_its_step_and_is_deleted_with_no_directory_that_control_shares(
    tmp_path: Path, real_lfs: None
) -> None:
    # The two services read one configuration, and each resolves ``harness.state_dir`` on its own disk.
    for service in ("control", "training"):
        (tmp_path / service).mkdir()
    recipe, control_live = harness_recipe(tmp_path / "control", changing_rules)
    _, training_live = harness_recipe(tmp_path / "training", changing_rules)
    component = training_live.harness_component
    assert component is not None
    control_state = tmp_path / "control" / "harness"
    training_state = tmp_path / "training" / "harness"
    before = sorted(path.name for path in control_state.iterdir()) if control_state.is_dir() else []
    with split(tmp_path, recipe, control_live, (component,)) as control:
        scenario = control.lifecycle.registry.get_or_create("demo")
        for record in report_records("demo", "1"):
            control.records.accept_record(record)
        wait_until(
            lambda: scenario.trainer.state["finished_jobs"] == 1,
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the step did not train to a commit",
        )

        (job,) = scenario_jobs(control.coordination.work_queue, "demo")
        assert job["state"] == "finished" and len(job["checkpoints"]) == 1
        # The pages of control read the step's record files from the artifact store.
        inventory = harness_step_records(control, "demo", 1, None)
        assert inventory["status"] == "retained"
        assert {"calls.json", "output/notes.json"} <= {entry["path"] for entry in inventory["files"]}
        assert '"rules": 1' in harness_step_records(control, "demo", 1, "output/notes.json")["text"]
        assert step_progress(scenario) is None
        assert harness_manifest(control, "demo")["files"]

        assert (training_state / "demo").is_dir()
        # The step's records are stored content, which lives as long as the scenario: the checkpoint's is gone.
        # They are one content for each job, and a harness step is one job.
        assert len(stored_content_refs(tmp_path)) == 1
        control.lifecycle.delete_scenario("demo")
        control.lifecycle.sweeper.sweep()
        wait_until(
            lambda: not (training_state / "demo").exists(),
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the training service did not archive its state",
        )
    # The training service moved its own directory aside, and control wrote nothing where it has no state.
    assert [path.name for path in (training_state / "archived").iterdir()] == ["demo"]
    assert sorted(path.name for path in control_state.iterdir()) == before
    # Nothing that a job of the scenario stored outlives the scenario.
    assert stored_content_refs(tmp_path) == []


def scenario_files(directory: Path, scenario: str) -> list[str]:
    """The paths under ``directory``, outside each ``archived`` directory, whose name holds ``scenario``, its
    encoded form in the artifact store's work directory, or a commit of its archived chain (a cache entry)."""
    encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
    commits = subprocess.run(
        [
            "git",
            "--git-dir",
            str(directory.parent / "artifacts.git"),
            "rev-list",
            f"--glob=refs/reef/archived/{encoded}/*",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    names = {scenario, encoded, *commits}
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if "archived" not in path.relative_to(directory).parts and any(name in path.name for name in names)
    )


#: The directory of each service of ``split``, and the records of the shared storage.
SERVICE_DIRECTORIES = ("control", "training", "data", "inference", "harness", "records")


@pytest.mark.integration
def test_a_deleted_scenario_leaves_nothing_in_any_service_after_the_sweep(tmp_path: Path, real_lfs: None) -> None:
    """Control, the data service and the training service run apart. A delete only marks the scenario; control's
    sweep then removes the rest, each service what it owns, and nothing of the scenario stays in a service's
    directory, the artifact store or the queues."""
    for service in ("control", "training"):
        (tmp_path / service).mkdir()
    recipe, control_live = harness_recipe(tmp_path / "control", changing_rules)
    _, training_live = harness_recipe(tmp_path / "training", changing_rules)
    component = training_live.harness_component
    assert component is not None
    services: dict[str, Dispatcher] = {}
    with split(
        tmp_path,
        recipe,
        control_live,
        (component,),
        data_apart=True,
        inference_apart=True,
        harness_apart=True,
        samples_apart=True,
        services=services,
    ) as control:
        scenario = control.lifecycle.registry.get_or_create("demo")
        for record in report_records("demo", "1"):
            control.records.accept_record(record)
        wait_until(
            lambda: scenario.trainer.state["finished_jobs"] == 1,
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the step did not train to a commit",
        )
        # The harness service serves the trained tree to a harness client, from its own clone and cache.
        assert harness_manifest(services["harness"], "demo")["files"]
        assert stored_content_refs(tmp_path) and scenario_files(tmp_path / "training", "demo")
        assert scenario_files(tmp_path / "harness", "demo")

        control.lifecycle.delete_scenario("demo")
        # The mark alone: the scenario is gone for every caller before any cleanup.
        assert not control.scenarios.has("demo")
        control.lifecycle.sweeper.sweep()
        # Each service ends the items of its cleanup: the training service's archive, the samples worker's drop.
        queues = (JOBS_QUEUE, CHECKS_QUEUE, SAMPLES_QUEUE, DELETES_QUEUE)
        # The training service queues its archive only when it reads the cleanup item, so wait for the archive too:
        # before it exists, every item that does exist can already be final.
        wait_until(
            lambda: (
                "archive"
                in {
                    item.payload.get("check")
                    for item in control.coordination.work_queue.items(CHECKS_QUEUE, scenario="demo")
                }
                and all(
                    item.final
                    for queue in queues
                    for item in control.coordination.work_queue.items(queue, scenario="demo")
                )
            ),
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the services did not end the items of the deleted scenario",
        )
        assert any(
            "trigger:delete" in item.metadata
            for item in control.coordination.work_queue.items(SAMPLES_QUEUE, scenario="demo")
        )
        ((cleanup_state, cleanup_result),) = [
            (item.state, item.result) for item in control.coordination.work_queue.items(DELETES_QUEUE, scenario="demo")
        ]
        assert cleanup_state == "finished" and cleanup_result["deleted"] is True
        # Each service without control drops the scenario when it reads the cleanup item.
        if not became_true(
            lambda: all(not scenario_files(tmp_path / service, "demo") for service in SERVICE_DIRECTORIES),
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
        ):
            found = {service: scenario_files(tmp_path / service, "demo") for service in SERVICE_DIRECTORIES}
            raise AssertionError(f"a service kept a file of the deleted scenario: {found}")
        assert not services["harness"].scenarios.has("demo")
        assert services["harness"].lifecycle.registry.get_or_create("demo", allow_implicit_creation=False) is None
    assert stored_content_refs(tmp_path) == []
    for service in SERVICE_DIRECTORIES:
        assert scenario_files(tmp_path / service, "demo") == [], service
    assert not [path for path in (tmp_path / "records").iterdir() if path.suffix == ".sqlite3" and "demo" in path.name]


@pytest.mark.integration
def test_no_operation_of_control_on_a_composite_brings_a_weight_byte_to_control(
    tmp_path: Path, real_lfs: None
) -> None:
    """The inference service runs apart here, with its own directory, so every weight byte under control's
    directory would be one that control fetched. After each operation, none is there."""
    for service in ("control", "training"):
        (tmp_path / service).mkdir()
    harness, control_live = harness_recipe(tmp_path / "control", changing_rules)
    _, training_live = harness_recipe(tmp_path / "training", changing_rules)
    evolving = training_live.harness_component
    assert evolving is not None
    weights = SentinelWeights(tmp_path / "training" / "checkpoints")
    recipe = CompositeRecipe(components={"weights": TestPolicyRecipe(max_artifact_lag=8), "harness": harness})
    runtime = StubInferenceRuntime()
    # The stub answers each call from the artifact that the call names, so it serves an artifact beside the active.
    runtime.answers_each_artifact = True
    live = replace(control_live, runtime=runtime, training=weights.facts)
    control_directory = tmp_path / "control"
    done: list[str] = []

    def checked(operation: str) -> None:
        assert weight_bytes_in(control_directory) == [], f"after {operation} (before it: {done})"
        done.append(operation)

    with split(tmp_path, recipe, live, (weights, evolving), inference_apart=True) as control:
        scenario = control.lifecycle.registry.get_or_create("agent")
        root = dict(scenario.artifact_selection().components)

        def trained(component: str) -> bool:
            return scenario.trainer_for(component).state["finished_jobs"] >= 1

        def quiet() -> bool:
            """No sample is being made, no job or check waits or runs, and no trainer has anything to train."""
            queues = (SAMPLES_QUEUE, CHECKS_QUEUE, JOBS_QUEUE)
            items = [
                item for queue in queues for item in control.coordination.work_queue.items(queue, scenario="agent")
            ]
            trainers = [component_trainer.trainer for component_trainer in scenario.trainers]
            return all(item.final for item in items) and not any(
                trainer.holds_untrained_records() or trainer.needs_polling() or trainer.has_pending_commit
                for trainer in trainers
            )

        def state() -> object:
            return control.training_status.build(), scenario_jobs(control.coordination.work_queue, "agent")

        # One record trains both components, and the harness trains first: the weights job waits, so that each
        # operation below sees both components trained in one order. A harness trace never goes stale, so the
        # other order would train the harness too.
        weights.may_train.clear()
        control.records.accept_record(token_inference("i1", scenario="agent", artifact_id=root["weights"]))
        control.records.accept_record(report("r1", "i1", scenario="agent"))
        if not became_true(lambda: trained("harness"), timeout_seconds=WAIT_SECONDS, interval_seconds=0.02):
            raise AssertionError(f"the harness did not train: {state()}")
        weights.may_train.set()
        if not became_true(
            lambda: trained("weights") and quiet(), timeout_seconds=WAIT_SECONDS, interval_seconds=0.02
        ):
            raise AssertionError(f"the weights did not train: {state()}")
        # The training service does hold the weights, so the check can find them.
        assert weight_bytes_in(tmp_path / "training") and weight_bytes_in(tmp_path / "artifacts.git")
        # The inference service is the reader of the weights: it made them local, in its own directory.
        wait_until(
            lambda: weight_bytes_in(tmp_path / "inference") != [],
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the inference service loaded no weights",
        )
        checked("two training commits")
        jobs = scenario_jobs(control.coordination.work_queue, "agent")
        assert sorted(len(job["checkpoints"]) for job in jobs) == [1, 1]
        status = scenario.artifact_status()
        active = {name: status[name]["active"] for name in ("weights", "harness")}
        assert active["weights"] != root["weights"] and active["harness"] != root["harness"]
        after_training = scenario.commit_number

        manifest = harness_manifest(control, "agent")
        assert any("marker rules" in text for text in manifest["files"].values())
        checked("harness manifest")
        assert harness_step_records(control, "agent", 1, None)["status"] == "retained"
        checked("step records")
        assert (artifact_directory(control, "agent", active["harness"], "harness") / "rules.md").is_file()
        checked("artifact files of the harness")
        # An evaluation's rollout reads its candidate: the harness component alone.
        _, candidate = control.lifecycle.candidates.candidate("agent", active["harness"], "harness")
        assert candidate.local_path is not None and not list(candidate.local_path.rglob(MODEL))
        checked("an evaluation candidate")

        synced = harness_import(
            control,
            "agent",
            {path: text.replace("marker rules", "synced rules") for path, text in manifest["files"].items()},
            manifest["artifact_id"],
        )
        assert synced.changed
        checked("harness sync")
        given = tmp_path / "given"
        given.mkdir()
        (given / "rules.md").write_text("imported rules\n")
        imported = control.artifacts.import_artifact(
            "agent",
            DirectorySource(given, source_version="v1", link=False),
            "harness",
            source={"uri": "file:///given/", "version": "v1"},
            directory=tmp_path / "control" / "import-work",
        )
        checked("harness import")

        control.serving.activate("agent", root["weights"], "weights")
        checked("activate older weights")
        control.serving.activate("agent", imported.artifact_id, "harness")
        checked("activate the imported harness")
        assert control.serving.restore("agent", after_training) == active
        checked("restore")
        control.serving.set_served("agent", {active["weights"]: 50, root["weights"]: 50}, "weights")
        checked("serve two weights")
        control.artifacts.train_from("agent", root["weights"], "weights")
        control.artifacts.train_from("agent", active["weights"], "weights")
        control.artifacts.train_from("agent", active["harness"], "harness")
        checked("train from")
        EndedWorkSweeper(control.coordination.work_queue, control.backend_factory, retention_seconds=1e-6).sweep()
        checked("sweep")

        # A scenario that is deleted while a job runs or waits in the queue, also a job that its trainer submitted
        # and has not committed yet: the job is cancelled, and nothing that it stored stays.
        control.records.accept_record(token_inference("i2", scenario="agent", artifact_id=root["weights"]))
        control.records.accept_record(report("r2", "i2", scenario="agent"))
        if not became_true(
            lambda: len(control.coordination.work_queue.items(JOBS_QUEUE, scenario="agent")) > 0,
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
        ):
            raise AssertionError(f"no further job was queued: {state()}")
        control.lifecycle.delete_scenario("agent")
        control.lifecycle.sweeper.sweep()
        checked("delete during a job")
        wait_until(
            lambda: all(
                item.final
                for queue in (JOBS_QUEUE, CHECKS_QUEUE)
                for item in control.coordination.work_queue.items(queue)
            ),
            timeout_seconds=WAIT_SECONDS,
            interval_seconds=0.02,
            message="the training services did not end the jobs and the archive requests",
        )
        # A worker can store a checkpoint after the delete discarded the scenario's content. Its item names it,
        # and the sweep of the ended items discards it.
        discard_ended_content(
            control.coordination.work_queue, control.backend_factory, ended_before=time.time() + 1, give_up_before=0.0
        )
        checked("the sweep after the delete")
    assert stored_content_refs(tmp_path) == []


@pytest.mark.integration
def test_a_service_that_was_down_past_the_work_retention_drops_a_deleted_scenario_when_it_starts(
    tmp_path: Path, real_lfs: None
) -> None:
    """The cleanup item of a delete goes after the work retention. A service that was down meanwhile still drops
    its clone and cached snapshots of the scenario when it starts: it checks the mark of what it keeps."""
    recipe = Recipe()
    storage = data_storage(tmp_path / "records")
    control = assemble_dispatcher(
        git_backends(tmp_path / "control"),
        live=LiveObjects(data_store=storage.data),
        scenario_storage=storage,
        record_storage=storage.inner,
        coordination=open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None),
        recipes=FixedRecipe(recipe),
    ).start()
    try:
        assert control.lifecycle.registry.get_or_create("demo") is not None
        # The data service made the scenario local in an earlier run, then stopped.
        earlier = git_backends(tmp_path / "data")
        backend = earlier("demo")
        backend.materialize(backend.current())
        assert scenario_files(tmp_path / "data", "demo")
        control.lifecycle.delete_scenario("demo")
        control.lifecycle.sweeper.sweep()
        control.coordination.work_queue.maintenance.delete_final(finished_before=time.time() + 1)
        assert control.coordination.work_queue.items(DELETES_QUEUE) == ()

        service_storage = data_storage(tmp_path / "records")
        service = assemble_dispatcher(
            git_backends(tmp_path / "data"),
            live=LiveObjects(data_store=service_storage.data),
            scenario_storage=service_storage,
            record_storage=service_storage.inner,
            coordination=open_coordination(
                "sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None
            ),
            components=frozenset({"data"}),
            recipes=FixedRecipe(recipe),
        ).start()
        try:
            if not became_true(
                lambda: not scenario_files(tmp_path / "data", "demo"),
                timeout_seconds=WAIT_SECONDS,
                interval_seconds=0.02,
            ):
                raise AssertionError(
                    f"the service kept its copies of the deleted scenario: {scenario_files(tmp_path / 'data', 'demo')}"
                )
        finally:
            service.close()
    finally:
        control.close()
