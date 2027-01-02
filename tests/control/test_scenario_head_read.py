"""A service that loads a scenario while control moves the head of its artifact repository."""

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
@given(
    commits=st.dictionaries(st.tuples(st.integers(1, 3), st.sampled_from(["before", "after"])), st.integers(1, 2)),
    loads=st.booleans(),
)
@example(commits={(1, "before"): 1}, loads=True)
@example(commits={(1, "before"): 1}, loads=False)
@example(commits={(1, "after"): 1}, loads=True)
@example(commits={(1, "after"): 1}, loads=False)
def test_a_load_during_control_commits_keeps_the_root(tmp_path: Path, commits, loads: bool) -> None:
    """``commits`` says how many checkpoints control commits before or after the follower's n-th read of the head.
    The follower loads the scenario, or reads its artifacts without a load."""
    root = tmp_path / uuid.uuid4().hex
    backends = InMemoryRepositoryBackend.factory()
    shared = {"records_dir": root / "records", "backend_factory": backends, "hold_local_cycles": True}
    control, _ = _dispatcher(root / "control", components=frozenset({"control"}), **shared)
    follower, _ = _dispatcher(root / "evaluation", components=frozenset({"evaluation"}), **shared)
    with closing(control), closing(follower):
        scenario = control.lifecycle.registry.get_or_create("agent")
        backend = scenario.repository.backend
        first = scenario.repository.start_artifact
        root_artifact = scenario.artifact_selection().components[WEIGHTS]
        read_head = backend.current
        reads = 0
        busy = False

        def commit(count: int) -> None:
            for _ in range(count):
                content = f"candidate:{uuid.uuid4().hex}"
                files = root / uuid.uuid4().hex
                files.mkdir()
                (files / "model.safetensors").write_text(content)
                backend.contents.store(content, files)
                state = dict(scenario.trainer_for(WEIGHTS).state)
                scenario.training_commits.commit(
                    TrainingCommit(state=state, artifact=Artifact.stored(content), component=WEIGHTS)
                )

        def current():
            nonlocal reads, busy
            if busy:
                return read_head()
            reads += 1
            number, busy = reads, True
            commit(commits.get((number, "before"), 0))
            head = read_head()
            commit(commits.get((number, "after"), 0))
            busy = False
            return head

        with patch.object(backend, "current", current):
            if loads:
                seen = follower.lifecycle.registry.require("agent")
                start = seen.repository.start_artifact
                assert seen.artifact_snapshot(root_artifact, WEIGHTS) == (WEIGHTS, first)
            else:
                with follower.lifecycle.access.artifacts("agent") as artifacts:
                    start = artifacts.repository.start_artifact
        assert start == first
        assert reads
