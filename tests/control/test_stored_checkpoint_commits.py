"""Control commits a checkpoint by the name of its stored content: it reads no directory of the training service,
and it holds none of the checkpoint's bytes."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from tests.support.component_trainers import (
    HARNESS,
    WEIGHTS,
    ComponentJobs,
    _dispatcher,
    two_trainer_live,
    two_trainer_recipe,
)

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, ArtifactValidator
from reef.artifact.backend import ArtifactBackend
from reef.artifact.components import ArtifactLayout, ComponentSpec, TextFileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.git_lfs_workspace import GitWorkspace, RefUpdate
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import DirectorySource
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.core.errors import ScenarioNotFoundError
from reef.train.types.results import TrainingCommit

MODEL = "model.safetensors"


class RefuseUnvetted(ArtifactValidator):
    """Refuse an artifact any file of which says unvetted. It reads the files, so the artifact is made local."""

    def validate(self, artifact: Artifact) -> None:
        root = artifact.materialize().local_path
        assert root is not None
        if any("unvetted" in path.read_text(errors="ignore") for path in root.rglob("*") if path.is_file()):
            raise ValueError("validator refused the artifact")


class AnyTree(ArtifactLayout):
    """A layout that accepts every directory as an artifact of its component."""

    def check(self, files: ArtifactFiles) -> None:
        return


#: The harness component of a deployment whose harness takes an import, and whose every artifact
#: ``RefuseUnvetted`` checks.
CHECKED_HARNESS = ComponentSpec(files=TextFileTree(), validator=RefuseUnvetted(), layout=AnyTree())


@contextmanager
def control_process(
    tmp_path: Path,
    backends: ArtifactBackend | None = None,
    harness_spec: ComponentSpec | None = None,
    live: LiveObjects | None = None,
    recipe: Recipe | None = None,
) -> Iterator[Dispatcher]:
    """The dispatcher of a control process with no training service, which runs no local cycle, so the test commits
    each result itself. Its scenarios run ``recipe``, or none. The deployment's harness component is
    ``harness_spec``, by default a tree of text files; ``live`` replaces the deployment's live objects."""
    dispatcher, _ = _dispatcher(
        tmp_path / "control-state",
        recipe=recipe,
        runs_recipe=recipe is not None,
        backend_factory=backends,
        harness_spec=harness_spec,
        live=live,
        hold_local_cycles=True,
        components=frozenset({"control"}),
    )
    try:
        yield dispatcher
    finally:
        dispatcher.close()


@contextmanager
def control(
    tmp_path: Path,
    backends: ArtifactBackend | None = None,
    harness_spec: ComponentSpec | None = None,
    live: LiveObjects | None = None,
    recipe: Recipe | None = None,
) -> Iterator[Scenario]:
    """The scenario ``agent`` of a ``control_process``."""
    with control_process(tmp_path, backends, harness_spec, live, recipe) as dispatcher:
        yield dispatcher.lifecycle.registry.get_or_create("agent")


def stored_commit(scenario: Scenario, content: str, component: str) -> TrainingCommit:
    """The commit of a checkpoint of ``component``'s trainer whose files are the stored content ``content``."""
    state = dict(scenario.trainer_for(component).state)
    return TrainingCommit(state=state, artifact=Artifact.stored(content), component=component)


def checkpoint(directory: Path, files: dict[str, bytes]) -> Path:
    directory.mkdir(parents=True)
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return directory


def git_backends(tmp_path: Path, name: str) -> ArtifactBackend:
    """The artifact store of one service: its own work and cache directories over the shared repository."""
    return GitLFSRepositoryBackend.factory(
        tmp_path / "artifacts.git", work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
    )


@pytest.mark.integration
def test_control_commits_stored_weights_and_holds_no_byte_of_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scenario without a recipe over a shared Git LFS store: control commits a stored checkpoint and selects
    artifacts by their metadata, and the weights never reach its directories."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    training = git_backends(tmp_path, "training")("agent")
    model = os.urandom(4096)
    live = two_trainer_live({WEIGHTS: ComponentJobs(WEIGHTS, tmp_path / "candidates")})
    with control(tmp_path, git_backends(tmp_path, "control"), live=live) as scenario:
        root = scenario.artifact_selection().components
        parent = scenario.repository.require_current_artifact().revision
        directory = checkpoint(tmp_path / "job-1", {MODEL: model, "adapter_config.json": b'{"r": 8}'})
        training.contents.store("job-1:1", directory)
        # Control has no volume of the training service: the directory is gone before it commits.
        shutil.rmtree(directory)
        result = stored_commit(scenario, "job-1:1", WEIGHTS)
        scenario.training_commits.commit(result)
        weights = result.artifact.artifact_id
        committed = scenario.store.history()[-1]
        assert committed.snapshot.parent_revision == parent
        assert scenario.artifact_selection().components == {WEIGHTS: weights}
        # A commit discards the content that it took.
        with pytest.raises(ArtifactNotFoundError):
            training.contents.materialize("job-1:1")

        after_training = scenario.commit_number
        scenario.artifact_changes.activate(root[WEIGHTS], WEIGHTS)
        assert scenario.artifact_selection().components == root
        assert scenario.artifact_changes.restore(after_training) == {WEIGHTS: weights}

        # The control process never held the weights: no file of them, and no LFS object.
        assert not list((tmp_path / "control").rglob(MODEL))
        assert not [path for path in (tmp_path / "control").rglob("lfs/objects/*/*/*") if path.is_file()]
        # The reader of the weights, such as the inference service, makes them local from the store.
        view = git_backends(tmp_path, "inference")("agent").resolve_artifact(weights)
        assert view.local_path is not None and (view.local_path / MODEL).read_bytes() == model


@pytest.mark.integration
def test_control_commits_selects_syncs_and_imports_by_name_and_holds_no_byte_of_the_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One composite scenario over a shared Git LFS store. Control commits stored checkpoints, selects artifacts by
    their metadata, and composes the snapshots of a sync and of an import. It reads the harness tree alone: the
    weights never reach its directories. Each Git command costs CPU, so the steps share one repository."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    training = git_backends(tmp_path, "training")("agent")
    model = os.urandom(4096)
    with control_process(
        tmp_path, git_backends(tmp_path, "control"), harness_spec=CHECKED_HARNESS, recipe=two_trainer_recipe()
    ) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        root = scenario.artifact_selection().components
        parent = scenario.repository.require_current_artifact().revision
        results = {}
        for content, component, files in (
            ("job-1:1", WEIGHTS, {MODEL: model, "adapter_config.json": b'{"r": 8}'}),
            ("job-2:0", HARNESS, {"AGENTS.md": b"evolved"}),
        ):
            directory = checkpoint(tmp_path / content.partition(":")[0], files)
            training.contents.store(content, directory)
            # Control has no volume of the training service: the directory is gone before it commits.
            shutil.rmtree(directory)
            result = stored_commit(scenario, content, component)
            scenario.training_commits.commit(result, component=component)
            committed = scenario.store.history()[-1]
            assert committed.snapshot.parent_revision == parent
            parent = committed.snapshot.revision
            results[content] = result.artifact.artifact_id
            # A commit discards the content that it took.
            with pytest.raises(ArtifactNotFoundError):
                training.contents.materialize(content)
        weights, evolved = results.values()
        # The harness step carries the weights by their artifact ID: control composes the snapshot by name.
        assert committed.components == {WEIGHTS: weights, HARNESS: evolved}
        after_training = scenario.commit_number

        # Each of these selects other artifacts than the newest snapshot binds together.
        scenario.artifact_changes.activate(root[WEIGHTS], WEIGHTS)
        assert scenario.artifact_selection().components == {WEIGHTS: root[WEIGHTS], HARNESS: evolved}
        scenario.artifact_changes.activate(root[HARNESS], HARNESS)
        assert scenario.artifact_changes.restore(after_training) == {WEIGHTS: weights, HARNESS: evolved}
        scenario.artifact_changes.train_from(root[HARNESS], HARNESS)

        def harness_files(artifact_id: str) -> dict[str, str]:
            """The files of the harness ``artifact_id``, as the service reads them to merge a person's files."""
            return dict(scenario.components.read_files(scenario.resolve_artifact(artifact_id, HARNESS)[1]))

        assert harness_files(evolved) == {"AGENTS.md": "evolved"}
        synced = scenario.artifact_changes.sync_artifact(
            Artifact.local(checkpoint(tmp_path / "synced", {"AGENTS.md": b"synced"})),
            component=HARNESS,
            expected_selection=scenario.artifact_selection(),
            metrics={},
        )
        assert harness_files(synced.artifact_id) == {"AGENTS.md": "synced"}
        assert scenario.artifact_selection().components == {WEIGHTS: weights, HARNESS: synced.artifact_id}
        imported = dispatcher.artifacts.import_artifact(
            scenario.name,
            DirectorySource(
                checkpoint(tmp_path / "given", {"AGENTS.md": b"imported"}), source_version="v1", link=False
            ),
            HARNESS,
            source={"uri": "file:///given/", "version": "v1"},
            directory=tmp_path / "import-work",
        )
        assert harness_files(imported.artifact_id) == {"AGENTS.md": "imported"}

        # The control process never held the weights: no file of them, and no LFS object.
        assert not list((tmp_path / "control").rglob(MODEL))
        assert not [path for path in (tmp_path / "control").rglob("lfs/objects/*/*/*") if path.is_file()]

        # The reader of the weights, such as the inference service, makes them alone local from the store.
        inference = git_backends(tmp_path, "inference")("agent")
        weights_view = inference.resolve_artifact(weights)
        assert weights_view.local_path is not None
        assert (weights_view.local_path / MODEL).read_bytes() == model
        assert not list((tmp_path / "inference").rglob("harness.txt"))
        # Each later snapshot carries the weights: another service reads both components from the store.
        for artifact_id, text in (
            (evolved, "evolved"),
            (synced.artifact_id, "synced"),
            (imported.artifact_id, "imported"),
        ):
            served = inference.materialize(scenario.artifact_snapshot(artifact_id, HARNESS)[1]).local_path
            assert served is not None
            assert (served / WEIGHTS / MODEL).read_bytes() == model
            assert (served / WEIGHTS / "adapter_config.json").read_text() == '{"r": 8}'
            assert (served / HARNESS / "AGENTS.md").read_text() == text


@pytest.mark.integration
@pytest.mark.parametrize("deleted", ["before the push", "after the push"])
def test_a_delete_during_the_upload_of_an_import_leaves_no_content_and_no_clone(
    deleted: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delete removes the clone that the import stores its files with. A push from it fails then, and the import
    opens the store again to discard what an earlier push stored."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    with control_process(
        tmp_path, backends=git_backends(tmp_path, "control"), harness_spec=CHECKED_HARNESS
    ) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("agent")
        push = GitWorkspace.push
        stored: list[str] = []

        def _push(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
            if stored:
                push(workspace, *updates, atomic=atomic)
                return
            stored.append(updates[0].name)
            if deleted == "after the push":
                push(workspace, *updates, atomic=atomic)
                assert workspace.ls_remote(*stored)
            dispatcher.lifecycle.delete_scenario("agent")
            if deleted == "before the push":
                push(workspace, *updates, atomic=atomic)

        monkeypatch.setattr(GitWorkspace, "push", _push)
        with pytest.raises(ScenarioNotFoundError):
            dispatcher.artifacts.import_artifact(
                "agent",
                DirectorySource(
                    checkpoint(tmp_path / "given", {"AGENTS.md": b"imported"}), source_version="v1", link=False
                ),
                HARNESS,
                source={"uri": "file:///given/", "version": "v1"},
                directory=tmp_path / "import-work",
            )
        refs = subprocess.run(
            ["git", "for-each-ref", "--format=%(refname)"], cwd=remote, check=True, capture_output=True, text=True
        ).stdout
        assert stored[0].startswith("refs/reef/contents/") and "refs/reef/contents/" not in refs
        assert not [path for path in (tmp_path / "control" / "work").iterdir() if not path.name.startswith(".")]


@pytest.mark.unit
def test_a_commit_that_fails_after_the_snapshot_is_stored_commits_once_also_after_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    backend = backends("agent")
    backend.contents.store("job-1:1", checkpoint(tmp_path / "one", {"weights.txt": b"w1"}))
    backend.contents.store("job-2:1", checkpoint(tmp_path / "two", {"weights.txt": b"w2"}))

    def crash(**arguments):
        raise OSError("control stopped before the record")

    # A deployment that trains weights alone: its snapshots are flat.
    weights_only = two_trainer_live({WEIGHTS: ComponentJobs(WEIGHTS, tmp_path / "candidates")})
    with control(tmp_path, backends, live=weights_only) as scenario:
        commits = scenario.commit_number
        append_commit = scenario.store.append_commit
        # The backend stored the snapshot, and the record did not land.
        result = stored_commit(scenario, "job-1:1", WEIGHTS)
        monkeypatch.setattr(scenario.store, "append_commit", crash)
        with pytest.raises(OSError, match="before the record"):
            scenario.training_commits.commit(result)
        assert scenario.commit_number == commits
        stored = backend.artifact_snapshot(result.artifact.artifact_id)
        # The content stays until a record names its snapshot, so the same result commits that snapshot.
        assert backend.contents.materialize("job-1:1").is_dir()
        monkeypatch.setattr(scenario.store, "append_commit", append_commit)
        scenario.training_commits.commit(result)
        assert scenario.store.history()[-1].snapshot == stored
        with pytest.raises(ArtifactNotFoundError):
            backend.contents.materialize("job-1:1")

        # A restart loses the pending result: the trainer polls the job again and commits the content anew.
        monkeypatch.setattr(scenario.store, "append_commit", crash)
        with pytest.raises(OSError, match="before the record"):
            scenario.training_commits.commit(stored_commit(scenario, "job-2:1", WEIGHTS))
        monkeypatch.undo()
    with control(tmp_path, backends, live=weights_only) as restarted:
        assert restarted.commit_number == commits + 1
        restarted.training_commits.commit(stored_commit(restarted, "job-2:1", WEIGHTS))
        assert restarted.commit_number == commits + 2
        committed = restarted.repository.materialize(restarted.store.history()[-1].snapshot)
        assert (committed.local_path / "weights.txt").read_text() == "w2"
        with pytest.raises(ArtifactNotFoundError):
            backend.contents.materialize("job-2:1")


@pytest.mark.unit
def test_control_commits_stored_content_by_name_and_reads_none_of_it_to_check_it(tmp_path: Path) -> None:
    """The training service checks a checkpoint before it stores it (``TrainingJobWorker``), so control runs no check
    on stored content and makes none of it local: content that the component's check would refuse commits here."""
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    backend = backends("agent")
    backend.contents.store("job-1:0", checkpoint(tmp_path / "trained", {"weights.txt": b"unvetted"}))
    checked = ComponentJobs(WEIGHTS, tmp_path / "candidates", spec=ComponentSpec(validator=RefuseUnvetted()))
    with control(tmp_path, backends, live=two_trainer_live({WEIGHTS: checked})) as scenario:
        commits = scenario.commit_number
        scenario.training_commits.commit(stored_commit(scenario, "job-1:0", WEIGHTS))
        assert scenario.commit_number == commits + 1
        assert not scenario.repository.materialized_stored
        committed = scenario.repository.materialize(scenario.store.history()[-1].snapshot)
        assert (committed.local_path / "weights.txt").read_text() == "unvetted"
        # A commit of content that the store does not hold fails, and the scenario stays.
        with pytest.raises(ArtifactNotFoundError):
            scenario.training_commits.commit(stored_commit(scenario, "missing:0", WEIGHTS))
        assert scenario.commit_number == commits + 1
