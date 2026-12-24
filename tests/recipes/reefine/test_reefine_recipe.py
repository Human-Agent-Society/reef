"""Reefine configuration: the class of each service, its defaults, and the agent that each scenario's backend
binds for the method."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from reef_terminus.runner import trial_record
from tests.support.harness_jobs import configured_component, configured_objects, objects_of

from recipes.beta.reefine import ReefineRecipe
from recipes.beta.reefine.recipe import SEED_DIRECTORY
from recipes.beta.reefine.scorer import HEALTH_TASK_DIRECTORY, AnswerScorer
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import build_recipe, load_recipe
from reef.control.recipe.registry import recipe_class_for
from reef.control.scenario.live_objects import LiveObjects
from reef.core.config import config_arguments
from reef.core.plugins import PluginConfigError
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.evaluation.harness.policy import ComparePolicy, FloorPolicy
from reef.evaluation.harness.scoring import VerifierFailedError
from reef.execution.sandbox.process import LocalExecutor
from reef.harness.runs.run import TaskResult
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.samples.reports import ReportSamples
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod
from reef.train.jobs.traces import TraceJobData

HEALTH = "[health] Run `echo reef-ok` and reply with its output."


def evolution(**section: object) -> dict[str, object]:
    """A recipe's ``evolution`` section: the health task as its one evaluation task, then ``section``."""
    return {"evaluation": {"tasks": [HEALTH]}, **section}


def config(harness: dict[str, object] | None = None, **section: object) -> dict[str, object]:
    """A recipe config whose ``evolution`` section is ``evolution(**section)``, with the deployment's ``harness``
    section ``harness`` under ``harness``, as the server gives it to the recipe's config."""
    return {"evolution": evolution(**section), **({} if harness is None else {"harness": harness})}


def test_the_recipe_class_names_one_class_for_each_service() -> None:
    """The five declarations, and what the loader makes of them without a key of the deployment."""
    declared = (
        ReefineRecipe.report,
        ReefineRecipe.samples,
        ReefineRecipe.jobs,
        ReefineRecipe.algorithm,
        ReefineRecipe.evaluation,
    )
    assert declared == (ScoredRolloutReport, ReportSamples, TraceJobData, "reefine", FloorPolicy)
    # The four classes of a recipe are written in the class itself, also one that keeps the base class's value.
    # The data of a job is the default of the base class, so the recipe does not name it.
    assert {"report", "samples", "algorithm", "evaluation"} <= set(vars(ReefineRecipe))
    assert "jobs" not in vars(ReefineRecipe)
    # The method and the policy come from the attributes; section_defaults holds what no attribute names.
    assert ReefineRecipe.section_defaults["evolution"] == {
        "method": {"module": "reefine"},
        "evaluation": {"policy": "floor", "scorer": "recipes.beta.reefine.scorer:AnswerScorer"},
        "seed": str(SEED_DIRECTORY),
    }
    built = load_recipe(ReefineRecipe, config(), {})
    assert isinstance(built, ReefineRecipe) and built.report_type is ScoredRolloutReport
    stages = built.stages()
    assert (stages.samples.plugin_class, stages.jobs.plugin_class) == (ReportSamples, TraceJobData)
    assert isinstance(configured_objects(built).method, ReefineMethod)
    assert built.publication_policy() is FloorPolicy
    # The policy is a default: a deployment that sets compare gets Reef's compare policy, with Reefine's scorer.
    compared = load_recipe(ReefineRecipe, {"evolution": {"evaluation": {"tasks": [HEALTH], "policy": "compare"}}}, {})
    assert isinstance(compared, ReefineRecipe)
    assert compared.evaluation_settings.policy == ComparePolicy.policy_name
    assert compared.publication_policy() is None
    assert isinstance(configured_objects(compared).scorer, AnswerScorer)
    # The method is the recipe's own: a deployment gives its config, and names no other method.
    other = evolution(method="tests.support.harness_jobs:IdleMethod")
    with pytest.raises(RecipeConfigError, match="ReefineRecipe runs the method ReefineMethod"):
        load_recipe(ReefineRecipe, {"evolution": other}, {})
    named = evolution(method={"module": "reef.train.harness_backend.methods.reefine.algorithm:ReefineMethod"})
    assert isinstance(load_recipe(ReefineRecipe, {"evolution": named}, {}), ReefineRecipe)


def test_dotted_recipe_defaults_and_config_are_independent() -> None:
    section = config()
    original = copy.deepcopy(section)
    built = build_recipe("recipes.beta.reefine.recipe:ReefineRecipe", {}, section)
    assert recipe_class_for("recipes.beta.reefine.recipe:ReefineRecipe") is ReefineRecipe
    # The package exports the class too.
    assert recipe_class_for("recipes.beta.reefine:ReefineRecipe") is ReefineRecipe
    assert isinstance(built, ReefineRecipe)
    assert built.name == "reefine" and built.training_mode == "manual"
    component = configured_component(built)
    assert isinstance(objects_of(component).method, ReefineMethod) and component.agent is None
    assert objects_of(component).method.trial_timeout_s == 300.0
    assert component.multimodal is None
    # By default a person activates a tree that changes an extension.
    rule = built.activation_rule()
    assert isinstance(rule, AlwaysActivate) and rule.review_kinds == {"extension"}
    # The floor: the candidate alone must pass every evaluation task; the current snapshot is not run.
    assert (built.evaluation_settings.policy, built.evaluation_settings.floor_score) == ("floor", 1.0)
    assert isinstance(objects_of(component).scorer, AnswerScorer)
    # Without evolution.seed the first tree is the packaged one: the starter skill.
    assert built.seed == HarnessTree.read(SEED_DIRECTORY)
    assert list(built.seed.files) == ["skills/answer-style/SKILL.md"]
    assert section == original
    assert "training_mode" in {argument.name for argument in config_arguments(ReefineRecipe)}


def test_evolution_overrides_and_training_fields_remain_available(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "rules.md").write_text("Answer in one line.\n")
    built = load_recipe(
        ReefineRecipe,
        {
            "data": {"training_mode": "manual"},
            "pipeline": {"jobs": {"config": {"batch_size": 3}}},
            "evolution": {
                "evaluation": {"tasks": ["[fib] Compute fib(90)."], "policy": "compare"},
                "seed": str(seed),
            },
            "activation": {"module": "never"},
        },
        {},
    )
    assert isinstance(built, ReefineRecipe)
    assert built.training_mode == "manual" and built.stages().jobs.config == {"batch_size": 3}
    assert built.seed == HarnessTree({"rules.md": "Answer in one line.\n"})
    assert isinstance(built.activation_rule(), NeverActivate)
    assert built.evaluation_settings.policy == "compare" and isinstance(configured_objects(built).scorer, AnswerScorer)


@pytest.mark.parametrize(
    "section",
    [
        None,
        [],
        {"evaluation": {"tasks": []}},
        {"evaluation": "floor"},
        {"evaluation": {"tasks": ["task"]}, "seed": 3},
        {"evaluation": {"tasks": ["task"]}, "seed": "/no/such/seed"},
        # The agent is the deployment's harness.agent, not a recipe setting.
        {"evaluation": {"tasks": ["task"]}, "agent": {}},
        # The key's old name is an unknown field.
        {"evaluation": {"tasks": ["task"]}, "proposer_agent": None},
    ],
)
def test_invalid_evolution_config_is_rejected(section: object) -> None:
    with pytest.raises(RecipeConfigError):
        load_recipe(ReefineRecipe, {"evolution": section}, {})


def test_a_seed_that_fails_validation_is_refused_at_startup(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("not a harness file")
    with pytest.raises(RecipeConfigError, match=r"evolution\.seed fails validation: notes\.txt"):
        load_recipe(ReefineRecipe, {"evolution": evolution(seed=str(tmp_path))}, {})


def test_on_terminus_the_health_task_runs_as_the_shipped_task_directory(tmp_path: Path) -> None:
    """reef-terminus runs a Harbor task directory, not a prompt: the profile's health prompt becomes the same check
    as the directory beside the recipe, and the bundled scorer reads that directory's verifier reward."""
    section = {"evaluation": {"tasks": [HEALTH, "/tasks/own-task"]}}
    built = load_recipe(ReefineRecipe, {"evolution": section, "harness": {"adapter": "terminus"}}, {})
    assert isinstance(built, ReefineRecipe)
    assert built.evaluation_settings.tasks == (HEALTH_TASK_DIRECTORY, "/tasks/own-task")
    health = Path(HEALTH_TASK_DIRECTORY)
    for name in ("instruction.md", "task.toml", "tests/test.sh", "environment/Dockerfile"):
        assert (health / name).is_file(), name
    assert "reef-ok" in (health / "tests/test.sh").read_text()
    # A prompt adapter keeps the prompt.
    pi = load_recipe(ReefineRecipe, {"evolution": section, "harness": {"adapter": "pi"}}, {})
    assert isinstance(pi, ReefineRecipe) and pi.evaluation_settings.tasks[0] == HEALTH

    def ran(rewards: dict[str, float], error: str = "") -> TaskResult:
        row = trial_record(HEALTH_TASK_DIRECTORY, rewards, tmp_path, error)
        events = ({"type": "verifier", **{key: value for key, value in row.items() if key != "steps"}},)
        return TaskResult(exit_code=0, stdout="", stderr="", trajectory=events, residue=())

    scorer = AnswerScorer()
    assert scorer.score(HEALTH_TASK_DIRECTORY, ran({"reward": 1.0})) == 1.0
    assert scorer.score(HEALTH_TASK_DIRECTORY, ran({"reward": 0.0})) == 0.0
    # A verifier that wrote no reward gives no score of 0: the run fails.
    with pytest.raises(VerifierFailedError, match="wrote no reward: the container never built"):
        scorer.score(HEALTH_TASK_DIRECTORY, ran({}, "the container never built"))
    # The reply's last line is not the score of a task directory: a Harbor run has no assistant reply.
    assert scorer.score("[health] x", ran({"reward": 1.0})) == 0.0


def test_an_unknown_adapter_is_a_config_error() -> None:
    with pytest.raises(RecipeConfigError, match="acme"):
        load_recipe(ReefineRecipe, config({"adapter": "acme"}), {})


def test_the_agent_is_the_deployments_and_runs_on_pi_on_the_harness_binary(caplog, tmp_path: Path) -> None:
    """The agent is the deployment's ``harness.agent``: without it the method answers in text, so no agent is
    built or warned about; with it on pi, the agent runs on the harness's own binary."""
    unisolated = {"harness_agent": {"provider": "none"}}
    with caplog.at_level("WARNING"):
        built = load_recipe(ReefineRecipe, config({"adapter": "dsh"}), {})
        off_pi = configured_component(built, harness={"adapter": "dsh"}, sandbox=unisolated)
    assert off_pi.agent is None
    assert "provider is none" not in caplog.text
    harness = {"adapter": "pi", "binary": str(tmp_path / "pi"), "agent": {}}
    with caplog.at_level("WARNING"):
        pi = configured_component(load_recipe(ReefineRecipe, config(harness), {}), harness=harness, sandbox=unisolated)
    assert pi.agent is not None and isinstance(pi.agent.executor, LocalExecutor)
    assert pi.agent.binary == str(tmp_path / "pi")
    assert "provider is none" in caplog.text


@pytest.mark.parametrize("adapter", ["pi", "claude", "codex", "opencode", "hermes", "dsh", "terminus"])
def test_the_packaged_seed_is_the_first_tree_on_every_adapter(adapter: str) -> None:
    """The recipe validates its seed for the adapter at startup: the starter skill renders everywhere."""
    built = load_recipe(ReefineRecipe, config({"adapter": adapter}), {})
    assert isinstance(built, ReefineRecipe) and built.adapter == adapter
    assert built.seed == HarnessTree.read(SEED_DIRECTORY)


def test_each_scenarios_backend_binds_the_agent_and_the_method_holds_its_own_config(tmp_path: Path) -> None:
    """The recipe gives the method Reefine's keys as its config; the component binds the agent to pi once per
    scenario, with the deployment's binary, and gives it the deployment's multimodal gateway, for the method to read
    from its job's services."""
    binary = tmp_path / "pi"
    method_config = {"trial_timeout_s": 30}
    harness = {
        "binary": str(binary),
        "state_dir": str(tmp_path / "state"),
        "agent": {"timeout_s": 120},
        "multimodal": {"preset": "openrouter"},
    }
    upstream = InferenceProxyRuntime(base_url="https://openrouter.ai/api", api_key="sk-upstream", model_path="m")
    built = load_recipe(ReefineRecipe, config(harness, method={"config": method_config}), {})
    assert isinstance(built, ReefineRecipe)
    # The deployment's method config goes over the recipe's default method.
    assert built.evolution.method == {
        "module": "reefine",
        "config": method_config,
    }
    component = configured_component(
        built, LiveObjects(runtime=upstream), harness=harness, sandbox={"harness_agent": {"provider": "none"}}
    )
    method = objects_of(component).method
    assert isinstance(method, ReefineMethod) and method.trial_timeout_s == 30.0
    backend = component.build_backend("demo", "harness", objects_of(component))
    execution = backend.agent
    assert backend.method is method and execution is not None
    assert isinstance(execution.executor, LocalExecutor) and execution.binary == str(binary)
    assert execution.timeout_s == 120.0
    # The gateway's key is the served model's, because the upstream is the same gateway.
    served = backend.models.served
    assert backend.multimodal is not None
    provider = backend.multimodal.provider(served.base_url, served.api_key)
    assert provider is not None and provider.api_key == "sk-upstream"
    backend.close()


def test_a_deployment_names_the_method_without_the_reefine_recipe() -> None:
    """``ReefineMethod`` reads its own config, so the harness evolution recipe runs it with no recipe of its own."""
    method = ReefineMethod.from_config({"trial_timeout_s": 45})
    assert method.trial_timeout_s == 45.0
    assert (ReefineMethod.runs_agent, ReefineMethod.runs_without_agent) == (True, True)
    for config in ({"trial_timeout_s": 0}, {"agent": {}}):
        with pytest.raises(PluginConfigError):
            ReefineMethod.from_config(config)
    # The gateway is the deployment's: neither the method's config nor the evolution section takes it.
    with pytest.raises(PluginConfigError, match=r"method\.config\.multimodal .*set harness\.multimodal"):
        ReefineMethod.from_config({"multimodal": {"api_key": "sk-or"}})
    with pytest.raises(RecipeConfigError, match=r"evolution\.multimodal .*set harness\.multimodal"):
        load_recipe(ReefineRecipe, {"evolution": evolution(multimodal={"preset": "openrouter"})}, {})


@pytest.mark.unit
def test_harbor_loads_the_reefine_health_task_directory() -> None:
    pytest.importorskip("harbor", reason="harbor is not installed")
    from harbor.models.task.task import Task

    assert Task.is_valid_dir(HEALTH_TASK_DIRECTORY)
    task = Task(HEALTH_TASK_DIRECTORY)
    assert "echo reef-ok" in task.instruction
    assert task.paths.test_path.is_file() and (task.paths.environment_dir / "Dockerfile").is_file()
