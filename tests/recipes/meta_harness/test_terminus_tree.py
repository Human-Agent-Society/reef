"""The terminus runner's tree mapping: tree kinds to Harbor's native inputs.

Stdlib only, like the module under test: these run wherever the suite runs,
with no Harbor and no Docker, so the mapping a gated tree change depends on is
checked without the benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from reef_terminus import TerminusTreeError, instruction_paths, load_tree, runner, skill_roots, terminus_kwargs
from reef_terminus.trajectory import TrialReader
from reef_terminus.tree import ENVIRONMENT_ENV

from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

#: The model comes from Reef's binding: a tree cannot set model_name.
BINDING = ModelBinding(base_url="http://127.0.0.1:9", model="openai/gpt-4o", api_key="k")


def _render(tmp_path: Path, source: dict[str, str], binding: ModelBinding | None = None) -> dict[str, str]:
    """``source`` rendered for terminus, with ``binding``'s overlays when given, and written under ``tmp_path``."""
    descriptor = get_adapter("terminus")
    overlays = () if binding is None else binding.config_overlays(descriptor)
    files = render_tree(HarnessTree(source), descriptor, overlays)
    for path, text in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return files


@pytest.mark.property
def test_only_nonblank_rules_change_stock_terminus_instruction_paths(tmp_path) -> None:
    for content in (None, "", "  \n", "Be brief.\n", "  Read files.  "):
        tree = {"terminus/AGENTS.md": content} if content is not None else {}
        assert terminus_kwargs(tree) == {}
        assert skill_roots(str(tmp_path), tree) == []
        expected = [tmp_path / "terminus/AGENTS.md"] if content and content.strip() else []
        assert instruction_paths(str(tmp_path), tree) == expected


@pytest.mark.property
def test_a_config_that_is_not_an_object_is_a_tree_defect() -> None:
    for value in (None, True, "a", 7, [1, 2]):
        with pytest.raises(TerminusTreeError, match="must be an object"):
            terminus_kwargs({"terminus/config.json": json.dumps(value)})
    with pytest.raises(TerminusTreeError, match="not valid JSON"):
        terminus_kwargs({"terminus/config.json": "{"})


@pytest.mark.integration
def test_the_agent_spec_follows_the_persisted_tree_after_a_turn_limit_update(tmp_path: Path) -> None:
    files = _render(
        tmp_path,
        {"config/primary.json": json.dumps({"max_turns": 12}), "skills/notes/SKILL.md": "# Notes\n\nTake notes."},
        BINDING,
    )
    spec = runner.agent_spec(str(tmp_path), files)
    # Harbor's terminus-2, not a Reef subclass: no Reef code runs in the agent.
    assert spec["name"] == "terminus-2"
    assert spec["model_name"] == "openai/gpt-4o"
    assert spec["kwargs"] == {
        "max_turns": 12,
        "api_base": "http://127.0.0.1:9/v1",
        "llm_kwargs": {"api_key": "k", "custom_llm_provider": "litellm_proxy"},
    }
    assert spec["skills"] == [str(tmp_path / "terminus/skills")]

    assert runner.agent_spec(str(tmp_path), load_tree(tmp_path)) == spec
    path = tmp_path / "terminus/config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_turns": 27}))
    assert runner.agent_spec(str(tmp_path), load_tree(tmp_path)) == {
        **spec,
        "kwargs": {**spec["kwargs"], "max_turns": 27},
    }
    assert runner.agent_spec(str(tmp_path), files) == spec


@pytest.mark.integration
def test_a_tree_without_a_model_name_cannot_run(tmp_path) -> None:
    _render(tmp_path, {"rules.md": "Be brief."})
    for tree in ({}, load_tree(tmp_path)):
        with pytest.raises(TerminusTreeError, match="carries no model_name"):
            runner.agent_spec(str(tmp_path), tree)


@pytest.mark.integration
def test_removing_a_refused_extension_restores_the_stock_agent_without_loading_it(monkeypatch) -> None:
    from reef.execution.sandbox.process import ISOLATION_ENV

    monkeypatch.delenv(ISOLATION_ENV, raising=False)
    tree = {
        "terminus/config.json": '{"model_name":"stub"}',
        "terminus/context/agent.py": "raise RuntimeError('must not run')\nclass Agent: pass\n",
    }
    with pytest.raises(TerminusTreeError, match="must run inside Reef's sandbox"):
        runner.agent_spec("/root", tree)

    del tree["terminus/context/agent.py"]
    spec = runner.agent_spec("/root", tree)
    assert (spec["name"], spec["model_name"]) == ("terminus-2", "stub")


@pytest.mark.integration
@pytest.mark.parametrize("task", [".", "..", "", ".hidden", "we*ird?"])
def test_a_task_that_cannot_name_a_trial_file_is_refused(tmp_path: Path, task: str) -> None:
    # The task arrives in the run prompt, and a collected task can come from
    # recorded traffic, so it never becomes a path component unchecked.
    with pytest.raises(TerminusTreeError):
        runner.write_trial(runner.trial_record(task, {"acc": 1.0}, tmp_path), tmp_path / "sessions")
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("task", "name"),
    [
        ("hello-world", "hello-world"),
        # The task can be a task directory, so a path is no attack: only its last segment becomes a name.
        ("/data/tb/hello-world", "hello-world"),
        ("data\\tb\\hello-world", "hello-world"),
        ("../../pwned", "pwned"),
        ("/etc/passwd", "passwd"),
    ],
)
def test_the_trial_file_always_lands_inside_the_session_directory(tmp_path: Path, task: str, name: str) -> None:
    sessions = tmp_path / "sessions"
    written = runner.write_trial(runner.trial_record(task, {"acc": 1.0}, tmp_path), sessions)
    assert written.resolve() == sessions.resolve() / f"{name}.json"
    (event,) = TrialReader()(sessions)
    assert event["task"] == task and event["reward"] == 1.0


MISSING_REWARD = "No reward file found at /t/verifier/reward.txt or /t/verifier/reward.json"


@pytest.mark.integration
@pytest.mark.parametrize("environment", ["docker", "e2b"])
@pytest.mark.parametrize("failure", [MISSING_REWARD, "docker compose build failed"])
@pytest.mark.parametrize("output", [False, True])
def test_only_a_missing_reward_and_missing_output_on_local_docker_point_to_a_mount_problem(
    tmp_path: Path, monkeypatch, environment: str, failure: str, output: bool
) -> None:
    class Lab:
        def __init__(self, trials_dir: Path) -> None:
            self.trials_dir = trials_dir

        async def run(self, task: str, agent: dict, **options: object) -> SimpleNamespace:
            verifier = self.trials_dir / f"{task}__a1" / "verifier"
            verifier.mkdir(parents=True)
            if output:
                (verifier / "test-stdout.txt").write_text("1 failed\n")
            return SimpleNamespace(rewards=None, tags={"error": failure}, uri=None)

    monkeypatch.setitem(sys.modules, "reef_eval", SimpleNamespace(Lab=Lab))
    _render(tmp_path / "root", {}, BINDING)
    monkeypatch.setenv(runner.TREE_DIR_ENV, str(tmp_path / "root"))
    monkeypatch.setenv(runner.SESSION_DIR_ENV, str(tmp_path / "sessions"))
    monkeypatch.setenv(runner.TRIALS_DIR_ENV, str(tmp_path / "trials"))
    monkeypatch.setenv(ENVIRONMENT_ENV, environment)

    assert runner.run("hello-world") == 1
    (event,) = TrialReader()(tmp_path / "sessions")
    assert event["failed"] and event["reward"] is None
    if environment == "docker" and failure == MISSING_REWARD and not output:
        assert event["error"].startswith(failure) and "the Docker VM does not share that path" in event["error"]
    else:
        assert event["error"] == failure


@pytest.mark.integration
@pytest.mark.parametrize("names_its_trial", [True, False])
def test_a_run_records_only_its_own_trials_steps_in_a_reused_trials_dir(
    tmp_path: Path, monkeypatch, names_its_trial: bool
) -> None:
    """An earlier trial of the same task stays in a reused trials directory: the record holds this run's steps alone,
    from the trial Harbor's URI names, or, with no URI, the one trial directory the run made."""

    def dump(trial: Path, message: str, name: str = "trajectory.json") -> None:
        (trial / "agent").mkdir(parents=True, exist_ok=True)
        steps = [{"source": "agent", "message": message}]
        (trial / "agent" / name).write_text(json.dumps({"schema_version": "ATIF-v1.4", "steps": steps}))

    trials = tmp_path / "trials"
    dump(trials / "hello-world__old", "from the earlier trial")

    class Lab:
        def __init__(self, trials_dir: Path) -> None:
            self.trials_dir = trials_dir

        async def run(self, task: str, agent: dict, **options: object) -> SimpleNamespace:
            trial = self.trials_dir / f"{task}__new"
            # A torn continuation must not lose the reward or prevent later steps loading in numeric order.
            dump(trial, "last", "trajectory.cont-10.json")
            dump(trial, "first")
            (trial / "agent" / "trajectory.cont-1.json").write_text("{ truncated")
            dump(trial, "second", "trajectory.cont-2.json")
            dump(trial, "middle", "trajectory.cont-9.json")
            dump(trial, "final", "trajectory.cont-101.json")
            if names_its_trial:
                # A second new trial makes the directory alone ambiguous, so only the URI can identify ours.
                dump(self.trials_dir / f"{task}__other", "from another run")
            uri = trial.resolve().as_uri() if names_its_trial else None
            return SimpleNamespace(rewards={"accuracy": 1.0}, tags={}, uri=uri)

    monkeypatch.setitem(sys.modules, "reef_eval", SimpleNamespace(Lab=Lab))
    _render(tmp_path / "root", {}, BINDING)
    monkeypatch.setenv(runner.TREE_DIR_ENV, str(tmp_path / "root"))
    monkeypatch.setenv(runner.SESSION_DIR_ENV, str(tmp_path / "sessions"))
    monkeypatch.setenv(runner.TRIALS_DIR_ENV, str(trials))
    monkeypatch.setenv(ENVIRONMENT_ENV, "docker")

    assert runner.run("hello-world") == 0
    events = TrialReader()(tmp_path / "sessions")
    assert [event["type"] for event in events] == ["verifier"] + ["step"] * 5
    assert events[0]["reward"] == 1.0 and events[0]["task"] == "hello-world"
    assert [step["message"] for step in events[1:]] == ["first", "second", "middle", "last", "final"]


@pytest.mark.integration
def test_run_outputs_stay_invisible_after_commands_change_and_the_rules_are_deleted(tmp_path: Path) -> None:
    # terminus-commands is a sibling of terminus, and the run root also
    # holds the task workspace and, once running, sessions and trials.
    files = _render(tmp_path, {"rules.md": "Be brief.", "commands/summarize.md": "Summarize."})
    for noise in ("workspace/answer.txt", "terminus/sessions/x.json", "terminus/trials/t/trajectory.json"):
        target = tmp_path / noise
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}", encoding="utf-8")

    loaded = load_tree(tmp_path)
    assert loaded == files
    assert skill_roots(tmp_path, loaded) == [tmp_path / "terminus-commands"]

    path = "terminus-commands/summarize/SKILL.md"
    (tmp_path / path).write_text("updated command")
    (tmp_path / "terminus/AGENTS.md").unlink()
    assert load_tree(tmp_path) == {path: "updated command", "terminus/config.json": files["terminus/config.json"]}
    assert loaded == files


@pytest.mark.property
def test_load_tree_refuses_a_root_that_is_not_a_directory(tmp_path: Path) -> None:
    file = tmp_path / "file"
    file.write_text("{}")
    for root in (tmp_path / "missing", file, file / "nested"):
        with pytest.raises(TerminusTreeError, match="is not a directory"):
            load_tree(root)
