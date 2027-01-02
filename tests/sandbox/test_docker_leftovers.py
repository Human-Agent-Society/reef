"""Removing the Docker sandboxes of killed trials, with a stand-in ``docker`` that keeps its projects in a file."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.docker_leftovers import PROJECT_LABEL, remove_leftover_trials, trial_projects

DOCKER = f"""#!{sys.executable}
import sys
from pathlib import Path
state, arguments = Path(__file__).with_name("projects"), sys.argv[1:]
projects = state.read_text().split()
if arguments[0] == "ps" or arguments[:2] == ["network", "ls"]:
    assert "label={PROJECT_LABEL}" in arguments
    print("\\n".join(projects))
elif arguments[:2] == ["compose", "--project-name"] and arguments[3] == "down":
    if arguments[2].startswith("stuck"):
        sys.exit("permission denied")
    state.write_text("\\n".join(name for name in projects if name != arguments[2]))
else:
    sys.exit(f"unexpected {{arguments}}")
"""


def stand_in(directory: Path, projects: list[str]) -> Path:
    (directory / "docker").write_text(DOCKER)
    (directory / "docker").chmod(0o755)
    (directory / "projects").write_text("\n".join(projects))
    return directory / "projects"


NAMES = st.lists(st.from_regex(r"[a-c][a-c0-9_.-]{0,4}__[A-Ca-c]{3}", fullmatch=True), max_size=4, unique_by=str.lower)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(NAMES, NAMES)
@example(["add__aBc"], ["add__aBd", "add__aBc2"])
def test_only_the_projects_of_the_named_trials_are_removed(ours, others):
    """A trial of another job can have any other name, also one that starts with the name of ours."""

    def project(trial: str) -> str:
        return f"{trial.lower().replace('.', '-')}__env"

    kept = {project(name) for name in others} - {project(name) for name in ours}
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
        left = stand_in(Path(directory), [*map(project, ours), *kept, "web"])
        assert set(remove_leftover_trials(ours)) == {project(name) for name in ours}
        assert set(left.read_text().split()) == {*kept, "web"}


@pytest.mark.integration
def test_a_separate_verifier_environment_belongs_to_its_trial():
    projects = ["t1__n4gewwz__env", "t1__n4gewwz__verifier__main", "t1__n4gewwzz__env"]
    assert trial_projects(projects, ["t1__n4gewWZ"]) == projects[:2]
    assert trial_projects(projects, []) == []


@pytest.mark.integration
def test_a_sandbox_that_stays_does_not_keep_the_others_and_a_missing_docker_is_logged(tmp_path, monkeypatch, caplog):
    left = stand_in(tmp_path, ["stuck__a__env", "task__b__env"])
    monkeypatch.setenv("PATH", str(tmp_path))
    assert remove_leftover_trials(["stuck__a", "task__b"]) == ["task__b__env"]
    assert left.read_text() == "stuck__a__env" and "could not remove the sandbox stuck__a__env" in caplog.text
    (tmp_path / "docker").unlink()
    assert remove_leftover_trials(["stuck__a"]) == []
    assert "could not look for the sandboxes of killed trials" in caplog.text
