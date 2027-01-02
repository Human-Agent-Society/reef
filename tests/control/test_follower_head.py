"""Only control moves the head of a scenario's artifact repository."""

from __future__ import annotations

import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.train.types.results import TrainingCommit
from tests.support.component_trainers import WEIGHTS, _dispatcher


@pytest.mark.integration
@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(moments=st.lists(st.sets(st.sampled_from(["before", "after"])), min_size=1, max_size=3))
@example(moments=[{"before"}])
@example(moments=[set(), {"before", "after"}])
def test_a_follower_serves_a_commit_whose_head_control_has_not_moved(tmp_path: Path, moments) -> None:
    """Control makes one commit for each of ``moments``, which say whether the follower loads the scenario before or
    after control moves the head to that commit."""
    root = tmp_path / uuid.uuid4().hex
    shared = {
        "records_dir": root / "records",
        "backend_factory": InMemoryRepositoryBackend.factory(),
        "hold_local_cycles": True,
    }
    control, _ = _dispatcher(root / "control", components=frozenset({"control"}), **shared)
    follower, _ = _dispatcher(root / "evaluation", components=frozenset({"evaluation"}), **shared)
    with closing(control), closing(follower):
        scenario = control.lifecycle.registry.get_or_create("agent")
        backend = scenario.repository.backend
        move_head = backend.commit_snapshot
        moved_by = []
        mover = "control"

        def load(number: int) -> None:
            nonlocal mover
            mover = "follower"
            registry = follower.lifecycle.registry
            if (loaded := registry.remove("agent")) is not None:
                loaded.close()
            seen = registry.require("agent")
            mover = "control"
            newest = seen.repository.require_checkpoint_artifact()
            assert (seen.commit_number, newest) == (number, seen.store.history()[-1].snapshot)
            assert seen.repository.materialize(newest).local_path.is_dir()

        def commit_snapshot(ref, *, expected_parent) -> None:
            moved_by.append(mover)
            if mover == "control" and "before" in moments[number - 1]:
                load(number)
            move_head(ref, expected_parent=expected_parent)

        with patch.object(backend, "commit_snapshot", commit_snapshot):
            for number, moment in enumerate(moments, start=1):
                content = f"candidate:{number}"
                files = root / f"files-{number}"
                files.mkdir()
                (files / "model.safetensors").write_text(content)
                backend.contents.store(content, files)
                state = dict(scenario.trainer_for(WEIGHTS).state)
                scenario.training_commits.commit(
                    TrainingCommit(state=state, artifact=Artifact.stored(content), component=WEIGHTS)
                )
                if "after" in moment:
                    load(number)
        assert moved_by == ["control"] * len(moments)
        assert backend.current() == scenario.repository.require_checkpoint_artifact()
