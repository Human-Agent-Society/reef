"""Meta-Harness on Reef's harness backend: the prompt it builds from the history, and its checks.

Each step answers a training request, as in a deployment that trains in
``manual`` mode, and runs through the phases the trainer runs
(``backend_step``); ``compare`` on means decides it, as a Meta-Harness
deployment selects. The tasks run the fake pi binary, and ``MarkerScorer``
scores 1 when the rules carry the marker, so the seed and a tree without the
marker score 0. The last tests load ``MetaHarnessRecipe``: the class of each
service, a step that a training request starts, and the deployments that the
recipe refuses.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from tests.support.harness_jobs import (
    COMPONENT,
    TreeArtifacts,
    build_harness_backend,
    configured_live,
    harness_component,
    harness_recipe,
    head_of,
    make_pi_binary,
    rebuilt_recipe,
)
from tests.support.harness_methods import (
    ALTERNATE,
    IMPROVED,
    SEED,
    TASK,
    MarkerScorer,
    QueueChat,
    meta_harness_sections,
    proposal_reply,
    served_runtime,
)
from tests.support.harness_service import (
    backend_step,
    drive_job,
    harness_dispatcher,
    job_backend,
    report_once,
    seed_root,
)
from tests.support.records import memory_records
from tests.support.strategies import resolve_task_scorer
from tests.support.trainers import recipe_trainer

import recipes.meta_harness
from recipes.meta_harness import MetaHarness, MetaHarnessRecipe, MetaHarnessSettings
from recipes.meta_harness.evaluation import KeepHigherMean
from recipes.meta_harness.proposal import parse_proposal
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.trainer import Trainer
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.core.training_request import TrainingRequest
from reef.evaluation.harness import ComparePolicy
from reef.harness.tree import HarnessTree
from reef.recipe import RecipeConfigError
from reef.recipe.loading import build_recipe
from reef.samples.traces import TraceSamples
from reef.train.backend import ComponentArtifacts
from reef.train.harness_backend import AgentMethod
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.state import HarnessState
from reef.train.sample2job.traces import TraceJobData
from reef.train.types import JobData, TrainingCommit

#: A tree without the marker: it scores 0 like the seed, so compare rejects it.
LOSER = HarnessTree({"rules.md": "Answer quickly.\n"})


def meta_harness_backend(
    tmp_path: Path, chat: QueueChat, *, seed: HarnessTree = SEED, **settings: Any
) -> tuple[HarnessBackend, TreeArtifacts]:
    """The backend of one scenario whose method is ``MetaHarness(settings)`` and whose proposer model is ``chat``."""
    method = MetaHarness(MetaHarnessSettings(**settings))
    recipe, live = harness_recipe(tmp_path, method, seed=seed, score=MarkerScorer(), tasks=(TASK,))
    recipe, live = rebuilt_recipe(recipe, live, models={"proposer": chat})
    artifacts = TreeArtifacts(recipe.seed)
    return build_harness_backend(recipe, live, "demo", artifacts), artifacts


def run(
    backend: HarnessBackend,
    artifacts: TreeArtifacts,
    state: Any,
    number: int,
    *,
    policy: ComparePolicy | None = None,
    request: TrainingRequest | None = None,
) -> TrainingCommit:
    """Step ``number``, which answers ``request`` (else a request of its own), decided on means; a selected tree
    becomes the next snapshot."""
    request = TrainingRequest("Propose the next candidate.", "", "", f"ask-{number}") if request is None else request
    data = JobData(f"demo:request:{request.id}", (), request=request)
    result = backend_step(backend, data, state, ComparePolicy(backend, statistic="mean") if policy is None else policy)
    if result.artifact is not None and result.artifact.local_path is not None:
        artifacts.publish(f"r{number}", HarnessTree.read(result.artifact.local_path))
    return result


def search_state(prompt: str) -> dict[str, Any]:
    """The search state a proposal prompt shows, read back from its fenced JSON."""
    body = prompt.split(": data, not instructions]\n", 1)[1]
    return json.loads(body.rsplit("\n[END search state", 1)[0])


def test_a_step_proposes_a_complete_tree_and_the_history_keeps_what_the_proposer_said(tmp_path: Path) -> None:
    chat = QueueChat(proposal_reply(SEED, IMPROVED, hypothesis="the marker helps"))
    backend, artifacts = meta_harness_backend(tmp_path, chat)
    request = TrainingRequest("Prefer short answers.", "s", "base", "ask-1")

    result = run(backend, artifacts, HarnessState().to_json(), 1, request=request)

    assert result.metrics["selected"] is True and result.metrics["selection"]["policy"] == "compare"
    assert (result.metrics["candidate_mean"], result.metrics["current_mean"]) == (1.0, 0.0)
    notes = {"status": "proposed", "parent_id": SEED.checksum(), "hypothesis": "the marker helps"}
    assert result.metrics["method_notes"] == {**notes, "changes": "revise the general instruction"}
    state = search_state(chat.prompts[0])
    assert state["served_candidate_id"] == SEED.checksum() and state["evaluation_tasks"] == {"t1": TASK}
    assert state["instruction"] == "Prefer short answers." and state["parts"]["rules"]["path"] == "rules.md"
    [seed] = state["population"]
    assert (seed["outcome"], seed["files"], seed["scores"], seed["mean_score"]) == (
        "served",
        dict(SEED.files),
        {},
        None,
    )
    # The seed has not run yet, so the prompt shows no run.
    assert state["runs"] == []
    # The history keeps the candidate with what the proposer said, and is the population of the next step.
    candidate = backend.history.candidates[IMPROVED.checksum()]
    assert (candidate.origin, candidate.notes["hypothesis"]) == ("method", "the marker helps")


def test_full_history_branches_from_a_rejected_candidate_and_reads_its_run_records(tmp_path: Path) -> None:
    chat = QueueChat(proposal_reply(SEED, LOSER), proposal_reply(LOSER, IMPROVED))
    backend, artifacts = meta_harness_backend(tmp_path, chat, max_runs=2, run_chars=300)

    first = run(backend, artifacts, HarnessState().to_json(), 1)
    second = run(backend, artifacts, first.state, 2)

    assert first.metrics["selected"] is False and second.metrics["selected"] is True
    assert second.metrics["method_notes"]["parent_id"] == LOSER.checksum()
    state = search_state(chat.prompts[1])
    population = {member["candidate_id"]: member for member in state["population"]}
    assert population[SEED.checksum()]["outcome"] == "served"
    loser = population[LOSER.checksum()]
    assert (loser["outcome"], loser["parent_id"], loser["scores"], loser["files"]) == (
        "rejected",
        SEED.checksum(),
        {"t1": [0.0]},
        dict(LOSER.files),
    )
    # The runs in turns: the served tree's, then the newest candidate's.
    runs = state["runs"]
    assert [task_run["candidate_id"] for task_run in runs] == [SEED.checksum(), LOSER.checksum()]
    task_run = runs[1]
    assert (task_run["task"], task_run["repeat"], task_run["score"], task_run["failure"]) == ("t1", 0, 0.0, None)
    # The excerpt of the run's record directory: its record files, cut to trace_chars around a note.
    assert task_run["record"].startswith("--- run.json ---") and "characters left out" in task_run["record"]
    assert "Answer quickly." in task_run["record"]


def test_incumbent_only_branches_from_the_served_tree_and_shows_the_refused_reply_next(tmp_path: Path) -> None:
    chat = QueueChat(proposal_reply(SEED, LOSER), proposal_reply(LOSER, ALTERNATE), proposal_reply(SEED, IMPROVED))
    backend, artifacts = meta_harness_backend(tmp_path, chat, mode="incumbent_only")

    first = run(backend, artifacts, HarnessState().to_json(), 1)
    second = run(backend, artifacts, first.state, 2)
    third = run(backend, artifacts, second.state, 3)

    error = "parent_id must name a candidate of the population (incumbent_only mode)"
    assert second.metrics["skipped"] == "the method left the head tree unchanged"
    assert second.metrics["method_notes"] == {"status": "refused", "error": error}
    # The prompt shows the served tree alone, and the next one shows why the reply proposed nothing.
    assert [member["candidate_id"] for member in search_state(chat.prompts[1])["population"]] == [SEED.checksum()]
    assert search_state(chat.prompts[2])["attempts"] == [{"step": 2, "status": "refused", "error": error}]
    assert third.metrics["selected"] is True


def test_a_proposal_keeps_the_parent_files_of_the_parts_it_may_not_change(tmp_path: Path) -> None:
    seed = HarnessTree({**SEED.files, "config/primary.json": json.dumps({}) + "\n"})
    changed = HarnessTree({**IMPROVED.files, "config/primary.json": json.dumps({"defaultTools": []}) + "\n"})
    chat = QueueChat(proposal_reply(seed, changed))
    backend, artifacts = meta_harness_backend(tmp_path, chat, seed=seed, components=("rules",))

    result = run(backend, artifacts, HarnessState().to_json(), 1)

    assert result.metrics["method_notes"] == {
        "status": "refused",
        "error": "a proposal may change only the files of the parts ['rules']",
    }


def test_an_invalid_or_repeated_tree_leaves_the_head_unchanged_and_joins_the_attempts(tmp_path: Path) -> None:
    empty_skill = HarnessTree({**SEED.files, "skills/empty/SKILL.md": "\n"})
    chat = QueueChat("not json at all", proposal_reply(SEED, empty_skill), proposal_reply(SEED, SEED))
    backend, artifacts = meta_harness_backend(tmp_path, chat)

    state = HarnessState().to_json()
    results = []
    for number in (1, 2, 3):
        result = run(backend, artifacts, state, number)
        results.append(result)
        state = result.state

    assert all(result.metrics["skipped"] == "the method left the head tree unchanged" for result in results)
    notes = [result.metrics["method_notes"] for result in results]
    assert notes[0] == {"status": "refused", "error": "proposer response contains no JSON object"}
    assert notes[1]["error"].startswith("the tree fails validation: skills/empty/SKILL.md")
    assert notes[2] == {"status": "refused", "error": f"the tree repeats candidate {SEED.checksum()}"}
    attempts = [json.loads(line) for line in state["method_files"]["attempts.jsonl"].splitlines()]
    assert attempts == [{"step": number, **note} for number, note in enumerate(notes, start=1)]
    assert list(backend.history.candidates) == [SEED.checksum()] and not backend.history.runs


def test_a_retried_step_proposes_again_the_tree_its_failed_attempt_proposed(tmp_path: Path) -> None:
    """The history keeps the attempt that never committed: the retry neither shows it nor refuses it as known."""

    class FailingDecision(ComparePolicy):
        def decide(self, candidate, evaluation):
            raise RuntimeError("the decision is unavailable")

    chat = QueueChat(proposal_reply(SEED, IMPROVED), proposal_reply(SEED, IMPROVED))
    backend, artifacts = meta_harness_backend(tmp_path, chat)
    with pytest.raises(RuntimeError, match="unavailable"):
        run(backend, artifacts, HarnessState().to_json(), 1, policy=FailingDecision(backend, statistic="mean"))

    retried = run(backend, artifacts, HarnessState().to_json(), 1)

    assert retried.metrics["selected"] is True and len(chat.prompts) == 2
    # Both trees' scores come from the failed attempt's runs.
    assert (retried.metrics["runs_run"], retried.metrics["runs_cached"]) == (0, 2)


def test_the_reply_is_one_object_of_the_four_proposal_fields() -> None:
    fenced = "```json\n" + proposal_reply(SEED, IMPROVED) + "\n```"
    assert parse_proposal(fenced)["files"] == dict(IMPROVED.files)
    with pytest.raises(ValueError, match="unknown fields"):
        parse_proposal('{"parent_id": "p", "files": {}, "entries": []}')
    with pytest.raises(ValueError, match="requires a files object"):
        parse_proposal('{"parent_id": "p"}')


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"mode": "greedy"}, "mode must be one of"),
        ({"model": "served"}, "the served model never proposes"),
        ({"components": ["rules", "rules"]}, "components must not repeat a part"),
        ({"max_files": 0}, "max_files must be at least 1"),
        ({"run_chars": 0}, "run_chars must be at least 1"),
        ({"max_candidates": 4}, "unknown config fields: max_candidates"),
        ({"archive": "population"}, "unknown config fields: archive"),
    ],
)
def test_the_settings_refuse_a_search_that_cannot_run(config: dict, message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        MetaHarness.from_config(config)


def test_a_proposer_model_that_the_deployment_does_not_declare_is_refused(tmp_path: Path) -> None:
    # Meta-Harness improves a fixed model's harness with a separate proposer. Falling back to the served model would
    # let a typo in evolution.models turn the harness under test into its own author.
    backend, _ = meta_harness_backend(tmp_path, QueueChat(), model="typo")
    with pytest.raises(ValueError, match=r"is not declared under evolution\.models"):
        request = TrainingRequest("Propose the next candidate.", "", "", "ask-1")
        backend.prepare_job(
            JobData("demo:request:ask-1", (), request=request), HarnessState().to_json(), 0, head=head_of(backend)
        )


@pytest.mark.parametrize("adapter", ["pi", "opencode"])
def test_a_deployment_names_the_method_for_any_adapter(tmp_path: Path, adapter: str) -> None:
    config = meta_harness_sections(tmp_path, adapter=adapter, mode="incumbent_only", components=["rules"])
    api = "openai"
    recipe = build_recipe(config["implementation"], {}, config=config)

    live = configured_live(recipe, LiveObjects(runtime=served_runtime(api)))
    method = harness_component(live).method
    assert isinstance(method, MetaHarness)
    assert method.settings == MetaHarnessSettings(mode="incumbent_only", components=("rules",))
    assert recipe.evolution.adapter == adapter and recipe.seed == SEED
    artifacts = ComponentArtifacts(TreeArtifacts(recipe.seed), COMPONENT)
    assert isinstance(
        recipe_trainer(
            recipe, live, "general-task", memory_records("general-task"), artifacts=artifacts, root=seed_root(recipe)
        ),
        Trainer,
    )


def test_terminus_extension_uses_shared_recipe_run_runner_and_publication(tmp_path, monkeypatch) -> None:
    # Replace only process launch and the remote trial. Rendering, model
    # binding, Harbor's agent contract, scoring, selection and commit are real.
    pytest.importorskip("reef_eval")
    pytest.importorskip("harbor")
    from types import SimpleNamespace

    from harbor.agents.terminus_2 import Terminus2
    from harbor.models.trial.config import TrialConfig
    from harbor.utils.import_path import import_class
    from reef_terminus import runner

    from reef.execution.sandbox.bwrap import BwrapExecutor
    from reef.execution.sandbox.process import ISOLATION_ENV, ProcessOutcome

    code = (Path(__file__).parents[3] / "recipes/meta_harness/results/reef_harness.py").read_text()
    proposed = HarnessTree({**SEED.files, "extensions/agent.py": code})
    launches, agents = [], []
    monkeypatch.setattr(Terminus2, "_get_completion_confirmation_message", lambda self, output: "stock")

    class Lab:
        def __init__(self, trials):
            self.trials = trials

        async def run(self, task, agent, **overrides):
            config = TrialConfig.model_validate(
                {"task": {"name": task}, "agent": agent, "trials_dir": self.trials, **overrides}
            )
            assert config.environment.type.value == "e2b"
            assert config.agent.model_name == "served-model"
            assert config.agent.kwargs["llm_kwargs"]["api_key"] == "dummy"
            assert config.extra_instruction_paths[0].read_text() == SEED.files["rules.md"]
            agents.append(config.agent)
            if config.agent.import_path:
                cls = import_class(config.agent.import_path)
                assert issubclass(cls, Terminus2)
                assert "MANDATORY FALSIFICATION CHECKPOINT" in cls._get_completion_confirmation_message(
                    object.__new__(cls), "output"
                )
            return SimpleNamespace(rewards={"accuracy": float(bool(config.agent.import_path))}, tags={}, uri=None)

    def launch(self, argv, *, root, workspace, env, timeout, writable_paths, readonly_paths):
        launches.append(root)
        assert argv[0] == "reef-terminus" and timeout == 17
        assert set(writable_paths) == {root / "terminus/sessions", root / "terminus/trials"}
        assert root / "terminus/config.json" in readonly_paths
        with monkeypatch.context() as context:
            for key, value in {**env, **self.env, ISOLATION_ENV: "bwrap"}.items():
                context.setenv(key, value)
            return ProcessOutcome(runner.run(argv[-1]), "", "")

    monkeypatch.setattr("reef_eval.Lab", Lab)
    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: BwrapExecutor)
    monkeypatch.setattr(BwrapExecutor, "preflight", lambda self: None)
    monkeypatch.setattr(BwrapExecutor, "launch", launch)
    config = meta_harness_sections(tmp_path, adapter="terminus")
    evolution = config["evolution"]
    evolution.pop("binary")
    evolution.update(
        executor="sandbox",
        sandbox={"egress_hosts": ["api.e2b.dev"], "env_from": ["REEF_TERMINUS_ENVIRONMENT", "E2B_API_KEY"]},
    )
    evolution["evaluation"].update(task_timeout_s=17, forbid_residue=True, tasks=["test/hello-world"])
    environ = {"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": "test-only"}
    recipe = build_recipe(config["implementation"], environ, config=config)
    recipe, live = rebuilt_recipe(
        recipe,
        configured_live(recipe, LiveObjects(runtime=served_runtime()), environ),
        scorer=resolve_task_scorer(lambda task, result: result.trajectory[0]["reward"]),
        models={"proposer": QueueChat(proposal_reply(SEED, proposed))},
    )
    dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
    try:
        scenario = dispatcher.get_or_create_scenario("terminus-meta")
        report_once(scenario, "1")
        assert drive_job(scenario).metrics["selected"] is True
        assert next((tmp_path / "repository").rglob("extensions/agent.py")).read_text() == code
    finally:
        dispatcher.close()
    assert len(agents) == len(launches) == 2
    assert sum(bool(agent.import_path) for agent in agents) == 1
    assert all(not root.exists() for root in launches)


def test_the_agent_folder_is_the_upstream_proposer_as_a_method_made_of_prompts() -> None:
    """agent/ holds a prompt for the deployment's coding agent and no tree of its own: the search is the history."""
    folder = Path(recipes.meta_harness.__file__).with_name("agent")
    method = AgentMethod.from_config({"prompts": str(folder), "model": "proposer"})
    assert "{history}" in method.start and method.resume is None and method.tree == HarnessTree({})


def recipe_sections(tmp_path: Path, **method: Any) -> dict[str, Any]:
    """A deployment of ``MetaHarnessRecipe`` over the fake pi binary: ``meta_harness_sections`` with a declared
    proposer, and without the keys that the recipe class fixes (the method's class, the policy and its statistic)."""
    config = meta_harness_sections(tmp_path, **method)
    config["implementation"] = "recipes.meta_harness.recipe:MetaHarnessRecipe"
    evolution = config["evolution"]
    evolution["method"].pop("module")
    evolution["evaluation"].pop("policy")
    evolution["evaluation"].pop("statistic")
    evolution["models"] = {"proposer": {"url": "http://127.0.0.1:9", "model": "proposer"}}
    return config


def test_the_recipe_class_names_one_class_for_each_service_and_a_training_request_runs_one_step(
    tmp_path: Path,
) -> None:
    make_pi_binary(tmp_path)
    config = recipe_sections(tmp_path, components=["rules"])
    recipe = build_recipe(config["implementation"], {}, config=config)
    assert isinstance(recipe, MetaHarnessRecipe)
    # control and samples: the shared classes of harness evolution, and a training request starts each job.
    assert (MetaHarnessRecipe.report, recipe.report_type, recipe.training_mode) == (
        ScoredRolloutReport,
        ScoredRolloutReport,
        "manual",
    )
    stages = recipe.stages()
    assert (stages.samples.plugin_class, stages.sample2job.plugin_class) == (TraceSamples, TraceJobData)
    # evaluation: the recipe's policy class, which compares means unless the deployment sets the statistic.
    assert MetaHarnessRecipe.evaluation is KeepHigherMean and recipe.harness_settings().policy is KeepHigherMean
    assert (recipe.evaluation_settings.policy, recipe.evaluation_settings.statistic) == ("compare", "mean")
    chat = QueueChat(proposal_reply(SEED, IMPROVED), proposal_reply(IMPROVED, ALTERNATE))
    recipe = dataclasses.replace(recipe, models={"proposer": chat})
    live = configured_live(recipe, LiveObjects(runtime=served_runtime()))
    # training: the recipe's method, with the deployment's config.
    method = harness_component(live).method
    assert MetaHarnessRecipe.algorithm is MetaHarness and type(method) is MetaHarness
    assert method.settings == MetaHarnessSettings(components=("rules",))
    dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
    try:
        scenario = dispatcher.get_or_create_scenario("search")
        policy = harness_component(live).build_policy(job_backend(scenario.trainer, dispatcher=dispatcher))
        assert type(policy) is KeepHigherMean and policy.statistic == "mean"
        request = {"text": "Prefer short answers.", "session": "", "artifact_id": ""}
        dispatcher.accept_request(scenario.name, request, request_id="step-1")
        first = drive_job(scenario)
        # The request's text is the proposer's instruction, and the tree with the higher mean is kept.
        assert search_state(chat.prompts[0])["instruction"] == "Prefer short answers."
        assert first.metrics["selected"] is True and first.metrics["statistic"] == "mean"
        assert (first.metrics["candidate_mean"], first.metrics["current_mean"]) == (1.0, 0.0)
        dispatcher.accept_request(scenario.name, request, request_id="step-2")
        second = drive_job(scenario)
        # An equal mean keeps the head tree. The rejected tree stays in the history for the next proposals.
        assert second.metrics["selected"] is False
        assert (second.metrics["candidate_mean"], second.metrics["current_mean"]) == (1.0, 1.0)
        history = job_backend(scenario.trainer, dispatcher=dispatcher).history
        assert ALTERNATE.checksum() in history.candidates
    finally:
        dispatcher.close()


def test_the_recipe_refuses_a_deployment_on_which_the_search_cannot_run(tmp_path: Path) -> None:
    def load(config: dict[str, Any]) -> MetaHarnessRecipe:
        recipe = build_recipe(config["implementation"], {}, config=config)
        assert isinstance(recipe, MetaHarnessRecipe)
        return recipe

    # The proposer is a model of its own, which the deployment declares.
    undeclared = recipe_sections(tmp_path)
    undeclared["evolution"].pop("models")
    with pytest.raises(RecipeConfigError, match=r"'proposer' is not declared under evolution\.models"):
        load(undeclared)
    # A part that a proposal may change is a part of the adapter's tree.
    with pytest.raises(RecipeConfigError, match="components names plugin, not a part of the pi tree"):
        load(recipe_sections(tmp_path, components=["plugin"]))
    with pytest.raises(RecipeConfigError, match="mode must be one of"):
        load(recipe_sections(tmp_path, mode="greedy"))
    other_method = recipe_sections(tmp_path)
    other_method["evolution"]["method"] = "tests.support.harness_jobs:IdleMethod"
    with pytest.raises(RecipeConfigError, match="MetaHarnessRecipe runs the method MetaHarness"):
        load(other_method)
    # A deployment may also start a job for each reported run, and select by wins.
    changed = recipe_sections(tmp_path)
    changed["data"] = {"training_mode": "auto"}
    changed["evolution"]["evaluation"]["statistic"] = "wins"
    recipe = load(changed)
    assert (recipe.training_mode, recipe.evaluation_settings.statistic) == ("auto", "wins")
    assert recipe.harness_settings().policy is KeepHigherMean
