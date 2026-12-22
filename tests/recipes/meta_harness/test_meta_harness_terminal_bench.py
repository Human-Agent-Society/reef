"""The Terminal-Bench campaign uses real Reef commits, without paid runs."""

from __future__ import annotations

import copy
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from tests.support.git_lfs import fake_git_lfs
from tests.support.harness_jobs import objects_of, rebuilt_recipe

from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import TaskResult
from reef.harness.tree.tree import HarnessTree
from reef.train.harness_backend.methods.meta_harness.algorithm import MetaHarness

__all__ = ["fake_git_lfs"]

EXAMPLE = Path(__file__).resolve().parents[3] / "recipes/meta_harness/examples/terminal_bench"


def purge_modules():
    for name in list(sys.modules):
        if name in {"harness", "run"} or name.startswith("harness."):
            sys.modules.pop(name)


@pytest.fixture
def driver(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    for key, value in {
        "REEF_WORK": str(tmp_path),
        "REEF_MODEL": "openai/target",
        "REEF_UPSTREAM_URL": "http://127.0.0.1:9",
        "REEF_UPSTREAM_API_KEY": "target-test-key",
        "REEF_PROPOSER_URL": "http://127.0.0.1:9",
        "REEF_PROPOSER_MODEL": "proposer",
        "REEF_PROPOSER_API_KEY": "proposer-test-key",
        "REEF_META_HARNESS_WORKERS": "1",
        "REEF_TERMINUS_ENVIRONMENT": "e2b",
        "E2B_API_KEY": "e2b-test-key",
    }.items():
        monkeypatch.setenv(key, value)
    purge_modules()
    yield importlib.import_module("run")
    purge_modules()


def task_run(task, score=1, **kwargs):
    return TaskResult(
        exit_code=kwargs.get("exit_code", 0),
        stdout="",
        stderr="",
        trajectory=({"type": "verifier", "task": task, "reward": score, "failed": False},),
        residue=kwargs.get("residue", ()),
    )


@pytest.mark.parametrize("score", [0, 1])
def test_binary_verifier_scores(driver, score):
    assert driver.benchmark.evaluate("task", task_run("task", score)) == score


@pytest.mark.parametrize("score", [float("nan"), float("inf"), "1", True, 0.5])
def test_invalid_verifier_rewards_refuse(driver, score):
    with pytest.raises(ValueError, match="reward"):
        driver.benchmark.evaluate("task", task_run("task", score))


def test_missing_failed_and_mismatched_verifier(driver):
    assert driver.benchmark.evaluate("task", task_run("task", None)) == 0
    assert driver.benchmark.evaluate("task", task_run("task", 1, exit_code=1)) == 0
    with pytest.raises(ValueError, match="verifier"):
        driver.benchmark.evaluate("another", task_run("task"))


def test_task_pin_and_drift_checks(driver, tmp_path, monkeypatch):
    root = tmp_path / "tasks"
    root.mkdir()
    for name in driver.benchmark.MANIFEST["tasks"]:
        task = root / name
        task.mkdir()
        (task / "task.toml").write_text('version = "1.0"\n')
    task = root / "extract-elf"  # A task outside the historical hard subset.
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "tasks"],
        check=True,
        capture_output=True,
    )
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    with pytest.raises(ValueError, match="revision"):
        driver.benchmark.task_paths(root, [task.name])
    monkeypatch.setitem(driver.benchmark.MANIFEST, "revision", revision)
    assert driver.benchmark.task_paths(root) == tuple(str(root / name) for name in driver.benchmark.MANIFEST["tasks"])
    assert driver.benchmark.task_paths(root, [task.name]) == (str(task.resolve()),)
    for names in [[], [task.name, task.name], ["../escape"]]:
        with pytest.raises(ValueError, match="unique names"):
            driver.benchmark.task_paths(root, names)
    (task / "extra.txt").write_text("untracked drift")
    with pytest.raises(ValueError, match="clean"):
        driver.benchmark.task_paths(root, [task.name])


def test_configuration_fills_the_tasks_and_isolates_campaigns(driver, monkeypatch):
    full = driver.configuration(tuple(driver.benchmark.MANIFEST["tasks"]), None)
    tasks = full["evolution"]["evaluation"]["tasks"]
    assert len(tasks) == len(set(tasks)) == 89
    assert full["implementation"] == "reef.plugins.recipe_host:HarnessEvolutionRecipe"
    assert full["evolution"]["evaluation"]["repeats"] == 2
    short = driver.configuration(("task",), 1)
    assert short["evolution"]["evaluation"]["repeats"] == 1
    original = driver.campaign_id(short)
    assert original != driver.campaign_id(full)
    monkeypatch.setenv("REEF_MODEL", "another-model")
    assert original != driver.campaign_id(short)


class Proposals(ModelBinding):
    """The proposer model: it answers every prompt with the seed's agent improved, the seed as the parent."""

    def __init__(self, seed: HarnessTree):
        super().__init__(base_url="http://127.0.0.1:9", model="proposer")
        improved = {**seed.files, "extensions/agent.py": seed.files["extensions/agent.py"] + "\n# improved\n"}
        object.__setattr__(self, "reply", json.dumps({"parent_id": seed.checksum(), "files": improved}))
        object.__setattr__(self, "prompts", [])

    def chat(self, messages, **params):
        self.prompts.append(messages[-1]["content"])
        return self.reply


@pytest.fixture
def campaign(driver, monkeypatch, tmp_path, fake_git_lfs):
    # The campaign's commits, not Git LFS, are under test here; tests/artifact covers real LFS.
    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: BwrapExecutor)
    monkeypatch.setattr(BwrapExecutor, "preflight", lambda self: None)
    launches = []

    def launch(descriptor, files, task, **kwargs):
        launches.append(kwargs)
        assert isinstance(kwargs["executor"], BwrapExecutor)
        assert kwargs["timeout"] == 9000
        return task_run(task, int("# improved" in files.get("terminus/context/agent.py", "")))

    monkeypatch.setattr("reef.evaluation.harness.runner.run_task", launch)
    config = driver.configuration(("task",), 1)
    recipe, live = driver.load_recipe(config, tmp_path)
    chat = Proposals(HarnessTree.read(driver.SEED))
    recipe, live = rebuilt_recipe(recipe, live, models={"proposer": chat})
    return recipe, live, chat, launches, tmp_path


def test_the_example_names_the_built_in_method_the_mode_and_the_selection(driver, campaign):
    recipe, live, _, _, _ = campaign
    config = driver.configuration(("task",), 1)
    # The file names the method by its built-in name, one job per training request, and compare on the means.
    assert config["data"]["training_mode"] == "manual" and config["evolution"]["method"]["module"] == "meta_harness"
    assert type(recipe) is HarnessEvolutionRecipe and recipe.training_mode == "manual"
    assert (recipe.evaluation_settings.policy, recipe.evaluation_settings.statistic) == ("compare", "mean")
    assert recipe.publication_policy() is None
    method = objects_of(live).method
    assert type(method) is MetaHarness and method.settings.components == ("extension",)


def test_the_campaign_starts_from_the_seed_tree(driver, campaign):
    recipe, live, _, _, directory = campaign
    dispatcher = driver.open_campaign(recipe, live, directory)
    try:
        assert driver.served_tree(dispatcher.lifecycle.registry.get_or_create(driver.SCENARIO)) == recipe.seed
    finally:
        dispatcher.close()


def test_search_commits_and_restart_resumes_from_the_commit_without_more_runs(driver, campaign):
    recipe, live, chat, launches, directory = campaign
    dispatcher = driver.open_campaign(recipe, live, directory)
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create(driver.SCENARIO)
        summary = driver.search(dispatcher, scenario, recipe, directory, 1)
        assert summary["generated_candidates"] == 1
        assert summary["evaluation_runs"] == 2
        assert len(launches) == 2  # One paired evaluation: the seed and the candidate.
        # The step's training request is the proposer's instruction.
        assert len(chat.prompts) == 1 and driver.STEP_REQUEST in chat.prompts[0]
        assert "target-test-key" not in chat.prompts[0]
        served = driver.served_tree(scenario).checksum()
        assert summary["served_id"] == served != recipe.seed.checksum()
        assert [(candidate["outcome"], candidate["scores"]) for candidate in summary["candidates"]] == [
            ("undecided", [0.0]),
            ("served", [1.0]),
        ]
    finally:
        dispatcher.close()
    # The summary is disposable: a restart rebuilds it from the latest durable commit.
    (directory / "summary.json").write_text("stale")
    # A restarted process builds its recipe again, and with it its own harness component.
    restarted = driver.open_campaign(*rebuilt_recipe(recipe, live), directory)
    try:
        scenario = restarted.lifecycle.registry.get_or_create(driver.SCENARIO)
        assert driver.search(restarted, scenario, recipe, directory, 1) == summary
        assert json.loads((directory / "summary.json").read_text())["served_id"] == summary["served_id"]
        assert len(launches) == 2 and len(chat.prompts) == 1
    finally:
        restarted.close()


def test_commit_failure_writes_no_summary_and_restart_commits_the_queued_job(driver, campaign, monkeypatch):
    recipe, live, chat, launches, directory = campaign
    dispatcher = driver.open_campaign(recipe, live, directory)
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create(driver.SCENARIO)
        before = copy.deepcopy(scenario.trainer.state)

        def fail(record):
            raise OSError("commit failed")

        with monkeypatch.context() as patch:
            patch.setattr(scenario.store.commit_history, "append", fail)
            with pytest.raises(OSError, match="commit failed"):
                driver.search(dispatcher, scenario, recipe, directory, 1)
        assert scenario.trainer.state == before
        assert not (directory / "summary.json").exists()
    finally:
        dispatcher.close()
    # A restarted process builds its recipe again, and with it its own harness component.
    restarted = driver.open_campaign(*rebuilt_recipe(recipe, live), directory)
    try:
        scenario = restarted.lifecycle.registry.get_or_create(driver.SCENARIO)
        summary = driver.search(restarted, scenario, recipe, directory, 1)
        # The commit of the job's submission failed, but the jobs queue on disk kept the job: the restart queues the
        # step's request again, which finds the queued one, submits the same job again, and commits the step that it
        # ran once, without another proposal or launch.
        assert (summary["generated_candidates"], summary["evaluation_runs"]) == (1, 2)
        assert summary["served_id"] != recipe.seed.checksum()
        assert len(launches) == 2 and len(chat.prompts) == 1
    finally:
        restarted.close()
