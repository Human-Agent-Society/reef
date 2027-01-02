"""The content of an import or a synced step that a control process left when it ended."""

from __future__ import annotations

import uuid
from contextlib import closing
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactPublicationError
from reef.artifact.memory import InMemoryContents, InMemoryRepositoryBackend
from reef.artifact.sources import DirectorySource
from reef.artifact.temporary_contents import TEMPORARY_CONTENTS
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.artifact_changes import ArtifactChanges
from reef.storage.sql.scenario.state_documents import SQLStateStore
from tests.support.component_trainers import HARNESS, IMPORTING_HARNESS, _dispatcher

#: The step of an import at which its control process ends: before the store of the files, after it, after the commit,
#: and after the discard of the content. None lets the import finish.
ENDS = ("store", "commit", "discard", "forget", None)


class ProcessEndedError(BaseException):
    """Stands for the end of the process: no later step of it has an effect."""


def import_until(dispatcher: Dispatcher, root: Path, number: int, end: str | None, reloads: bool) -> None:
    """Import an artifact into ``agent`` in a control process that ends at the step ``end``."""
    registry = dispatcher.lifecycle.registry
    registry.get_or_create("agent")
    ended = False

    def load_again() -> None:
        if reloads:
            registry.remove("agent").close()
            registry.require("agent")

    def ends_at(patch: pytest.MonkeyPatch, owner: type, method: str, moment: str) -> None:
        original = getattr(owner, method)

        def run(*args, **kwargs):
            nonlocal ended
            if moment == "store":
                load_again()
            ended = ended or moment == end
            if ended:
                raise ProcessEndedError
            return original(*args, **kwargs)

        patch.setattr(owner, method, run)

    files = root / f"upload-{number}"
    files.mkdir()
    (files / f"{HARNESS}.txt").write_text(f"text {number}")
    with pytest.MonkeyPatch.context() as patch:
        ends_at(patch, InMemoryContents, "store", "store")
        ends_at(patch, ArtifactChanges, "commit_import", "commit")
        ends_at(patch, InMemoryContents, "discard", "discard")
        ends_at(patch, ArtifactChanges, "forget_import", "forget")
        try:
            dispatcher.artifacts.import_artifact(
                "agent",
                DirectorySource(files, source_version="", link=False),
                HARNESS,
                directory=root / f"unpacked-{number}",
                source={"uri": f"u{number}", "version": "1"},
            )
        except ProcessEndedError:
            assert end is not None
        else:
            assert end is None


@pytest.mark.integration
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    runs=st.lists(st.tuples(st.sampled_from(ENDS), st.booleans()), min_size=1, max_size=3),
    failing=st.booleans(),
)
@example(runs=[("commit", False)], failing=False)
@example(runs=[("commit", True), ("discard", True)], failing=True)
@example(runs=[(end, False) for end in ENDS], failing=False)
def test_the_next_control_process_discards_what_an_ended_import_left(tmp_path: Path, runs, failing: bool) -> None:
    """Each run is a control process that imports an artifact: where it ends, and whether it loads the scenario again
    while it stores the files. With ``failing``, the artifact store refuses the first discard of the last process."""
    root = tmp_path / uuid.uuid4().hex
    backends = InMemoryRepositoryBackend.factory()
    listed = 0

    def control(name: str):
        dispatcher, _ = _dispatcher(
            root / name,
            records_dir=root / "records",
            backend_factory=backends,
            hold_local_cycles=True,
            harness_spec=IMPORTING_HARNESS,
            components=frozenset({"control"}),
        )
        return closing(dispatcher)

    for number, (end, reloads) in enumerate(runs):
        with control(f"run-{number}") as dispatcher:
            import_until(dispatcher, root, number, end, reloads)
        listed += end in ("discard", "forget", None)

    left = runs[-1][0] is not None
    if failing:
        refusals = []

        def refused(self, name: str) -> None:
            refusals.append(name)
            raise ArtifactPublicationError("the artifact store is away")

        # Before the process starts, because its preload can load the scenario first.
        with pytest.MonkeyPatch.context() as away:
            away.setattr(InMemoryContents, "discard", refused)
            with control("refused") as dispatcher:
                dispatcher.lifecycle.registry.require("agent")
        assert bool(refusals) == left

    with control("last") as dispatcher:
        registry = dispatcher.lifecycle.registry
        scenario = registry.require("agent")
        assert scenario.repository.backend.contents.by_name == {}
        assert scenario.store.states.open(TEMPORARY_CONTENTS).state_documents() == {}
        imports = [row for row in scenario.artifact_catalog.artifacts() if row["operation"] == "import"]
        assert len(imports) == listed


@pytest.mark.integration
def test_an_instance_that_lost_the_lease_keeps_what_another_one_noted(tmp_path: Path) -> None:
    """It can go on with a load that it began before, while the next instance stores an import."""
    shared = {"records_dir": tmp_path / "records", "backend_factory": InMemoryRepositoryBackend.factory()}
    dispatcher, _ = _dispatcher(tmp_path, hold_local_cycles=True, components=frozenset({"control"}), **shared)
    with closing(dispatcher), pytest.MonkeyPatch.context() as patch:
        registry = dispatcher.lifecycle.registry
        scenario = registry.get_or_create("agent")
        backend = scenario.repository.backend
        files = tmp_path / "files"
        files.mkdir()
        backend.contents.store("staged:next", files)
        scenario.store.states.open(TEMPORARY_CONTENTS).write_state_document(key="staged:next", document="next")
        publisher = type(registry.factory.control_writer)
        read = SQLStateStore.state_documents
        holds = publisher.holds_lease
        lost = False

        def state_documents(self, **filters):
            nonlocal lost
            lost = True
            return read(self, **filters)

        patch.setattr(SQLStateStore, "state_documents", state_documents)
        patch.setattr(publisher, "holds_lease", lambda self: not lost and holds(self))
        registry.remove("agent").close()
        registry.require("agent")
        assert lost
        assert set(backend.contents.by_name) == {"staged:next"}
        patch.undo()
        registry.remove("agent").close()
        registry.require("agent")
        assert backend.contents.by_name == {}
