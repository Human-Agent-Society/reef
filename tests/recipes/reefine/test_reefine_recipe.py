"""Reefine configuration: the class of each service, its defaults, and the agent that each scenario's backend
binds for the method."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from reef_terminus.runner import trial_record
from tests.support.harness_jobs import configured_component

from recipes.beta.reefine import ReefineMethod, ReefineRecipe
from recipes.beta.reefine.multimodal import MultimodalSettings
from recipes.beta.reefine.recipe import SEED_DIRECTORY
from recipes.beta.reefine.scorer import HEALTH_TASK_DIRECTORY, AnswerScorer
from reef.control.scenario.live_objects import LiveObjects
from reef.core.config import config_arguments
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.evaluation.harness import ComparePolicy, FloorPolicy
from reef.execution.sandbox.process import LocalExecutor
from reef.harness.runs.run import TaskResult
from reef.harness.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.recipe.errors import RecipeConfigError
from reef.recipe.loading import build_recipe, load_recipe
from reef.recipe.registry import recipe_class_for
from reef.samples.traces import TraceSamples
from reef.train.sample2job.traces import TraceJobData

HEALTH = "[health] Run `echo reef-ok` and reply with its output."


def evolution(**section: object) -> dict[str, object]:
    """A deployment's ``evolution`` section: the health task as its one evaluation task, then ``section``."""
    return {"evaluation": {"tasks": [HEALTH]}, **section}


def test_the_recipe_class_names_one_class_for_each_service() -> None:
    """The five declarations, and what the loader makes of them without a key of the deployment."""
    declared = (
        ReefineRecipe.report,
        ReefineRecipe.samples,
        ReefineRecipe.jobs,
        ReefineRecipe.algorithm,
        ReefineRecipe.evaluation,
    )
    assert declared == (ScoredRolloutReport, TraceSamples, TraceJobData, ReefineMethod, FloorPolicy)
    # The four classes of a recipe are written in the class itself, also one that keeps the base class's value.
    # The data of a job is the default of the base class, so the recipe does not name it.
    assert {"report", "samples", "algorithm", "evaluation"} <= set(vars(ReefineRecipe))
    assert "jobs" not in vars(ReefineRecipe)
    # The method and the policy come from the attributes; section_defaults holds what no attribute names.
    assert ReefineRecipe.section_defaults["evolution"] == {
        "method": {"module": "recipes.beta.reefine.algorithm:ReefineMethod"},
        "evaluation": {"policy": "floor", "scorer": "recipes.beta.reefine.scorer:AnswerScorer"},
        "seed": str(SEED_DIRECTORY),
        "agent": {},
    }
    built = load_recipe(ReefineRecipe, {"evolution": evolution(agent=None)}, {})
    assert isinstance(built, ReefineRecipe) and built.report_type is ScoredRolloutReport
    stages = built.stages()
    assert (stages.record2sample.plugin_class, stages.sample2job.plugin_class) == (TraceSamples, TraceJobData)
    assert isinstance(configured_component(built).method, ReefineMethod)
    assert built.harness_settings().policy is FloorPolicy
    # The policy is a default: a deployment that sets compare gets Reef's compare policy, with Reefine's scorer.
    compared = load_recipe(
        ReefineRecipe, {"evolution": {"evaluation": {"tasks": [HEALTH], "policy": "compare"}, "agent": None}}, {}
    )
    assert isinstance(compared, ReefineRecipe)
    assert compared.evaluation_settings.policy == ComparePolicy.policy_name
    assert compared.harness_settings().policy is None
    assert isinstance(configured_component(compared).scorer, AnswerScorer)
    # The method is the recipe's own: a deployment gives its config, and names no other method.
    other = evolution(agent=None, method="tests.support.harness_jobs:IdleMethod")
    with pytest.raises(RecipeConfigError, match="ReefineRecipe runs the method ReefineMethod"):
        load_recipe(ReefineRecipe, {"evolution": other}, {})
    named = evolution(agent=None, method={"module": "recipes.beta.reefine:ReefineMethod"})
    assert isinstance(load_recipe(ReefineRecipe, {"evolution": named}, {}), ReefineRecipe)


def test_dotted_recipe_defaults_and_config_are_independent() -> None:
    config = {"evolution": evolution(agent=None)}
    original = copy.deepcopy(config)
    built = build_recipe("recipes.beta.reefine.recipe:ReefineRecipe", {}, config)
    assert recipe_class_for("recipes.beta.reefine.recipe:ReefineRecipe") is ReefineRecipe
    # The package exports the class too.
    assert recipe_class_for("recipes.beta.reefine:ReefineRecipe") is ReefineRecipe
    assert isinstance(built, ReefineRecipe)
    assert built.name == "reefine" and built.training_mode == "manual"
    component = configured_component(built)
    assert isinstance(component.method, ReefineMethod) and component.agent is None
    assert component.method.trial_timeout_s == 300.0 and component.method.multimodal is None
    # By default a person activates a tree that changes an extension.
    rule = built.activation_rule()
    assert isinstance(rule, AlwaysActivate) and rule.review_kinds == {"extension"}
    # The floor: the candidate alone must pass every evaluation task; the current snapshot is not run.
    assert (built.evaluation_settings.policy, built.evaluation_settings.floor_score) == ("floor", 1.0)
    assert isinstance(component.scorer, AnswerScorer)
    # Without evolution.seed the first tree is the packaged one: the starter skill.
    assert built.seed == HarnessTree.read(SEED_DIRECTORY)
    assert list(built.seed.files) == ["skills/answer-style/SKILL.md"]
    assert config == original
    assert "training_mode" in {argument.name for argument in config_arguments(ReefineRecipe)}


def test_evolution_overrides_and_training_fields_remain_available(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "rules.md").write_text("Answer in one line.\n")
    built = load_recipe(
        ReefineRecipe,
        {
            "data": {"training_mode": "manual"},
            "pipeline": {"sample2job": {"config": {"batch_size": 3}}},
            "evolution": {
                "evaluation": {"tasks": ["[fib] Compute fib(90)."], "policy": "compare"},
                "seed": str(seed),
                "agent": None,
            },
            "activation": {"module": "never"},
        },
        {},
    )
    assert isinstance(built, ReefineRecipe)
    assert built.training_mode == "manual" and built.stages().sample2job.config == {"batch_size": 3}
    assert built.seed == HarnessTree({"rules.md": "Answer in one line.\n"})
    assert isinstance(built.activation_rule(), NeverActivate)
    assert built.evaluation_settings.policy == "compare" and isinstance(
        configured_component(built).scorer, AnswerScorer
    )


@pytest.mark.parametrize(
    "section",
    [
        None,
        [],
        {"evaluation": {"tasks": []}},
        {"evaluation": "floor"},
        {"evaluation": {"tasks": ["task"]}, "seed": 3},
        {"evaluation": {"tasks": ["task"]}, "seed": "/no/such/seed"},
        {"evaluation": {"tasks": ["task"]}, "agent": "bwrap"},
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
    section = {"adapter": "terminus", "evaluation": {"tasks": [HEALTH, "/tasks/own-task"]}}
    built = load_recipe(ReefineRecipe, {"evolution": section}, {})
    assert isinstance(built, ReefineRecipe)
    assert built.evaluation_settings.tasks == (HEALTH_TASK_DIRECTORY, "/tasks/own-task")
    health = Path(HEALTH_TASK_DIRECTORY)
    for name in ("instruction.md", "task.toml", "tests/test.sh", "environment/Dockerfile"):
        assert (health / name).is_file(), name
    assert "reef-ok" in (health / "tests/test.sh").read_text()
    # A prompt adapter keeps the prompt.
    pi = load_recipe(ReefineRecipe, {"evolution": {**section, "adapter": "pi", "agent": None}}, {})
    assert isinstance(pi, ReefineRecipe) and pi.evaluation_settings.tasks[0] == HEALTH

    def ran(rewards: dict[str, float], error: str = "") -> TaskResult:
        row = trial_record(HEALTH_TASK_DIRECTORY, rewards, tmp_path, error)
        events = ({"type": "verifier", **{key: value for key, value in row.items() if key != "steps"}},)
        return TaskResult(exit_code=0, stdout="", stderr="", trajectory=events, residue=())

    scorer = AnswerScorer()
    assert scorer.score(HEALTH_TASK_DIRECTORY, ran({"reward": 1.0})) == 1.0
    assert scorer.score(HEALTH_TASK_DIRECTORY, ran({"reward": 0.0})) == 0.0
    assert scorer.score(HEALTH_TASK_DIRECTORY, ran({}, "the container never built")) == 0.0
    # The reply's last line is not the score of a task directory: a Harbor run has no assistant reply.
    assert scorer.score("[health] x", ran({"reward": 1.0})) == 0.0


def test_an_unknown_adapter_is_a_config_error() -> None:
    with pytest.raises(RecipeConfigError, match="acme"):
        load_recipe(ReefineRecipe, {"evolution": evolution(adapter="acme")}, {})


def test_off_pi_no_agent_is_built_or_warned_about(caplog) -> None:
    """The agent answers requests on pi alone: another adapter builds no agent, so an unjailed agent setting
    neither warns nor needs a sandbox there, while pi still warns."""
    environ = {"REEF_AGENT_SANDBOX": "none"}
    with caplog.at_level("WARNING"):
        built = load_recipe(ReefineRecipe, {"evolution": evolution(adapter="dsh")}, environ)
        off_pi = configured_component(built, environ=environ)
    assert built.evolution.agent is None and off_pi.agent is None
    assert "sandbox is none" not in caplog.text
    with caplog.at_level("WARNING"):
        pi = configured_component(load_recipe(ReefineRecipe, {"evolution": evolution()}, environ), environ=environ)
    assert pi.agent is not None and isinstance(pi.agent.executor, LocalExecutor)
    assert "sandbox is none" in caplog.text


@pytest.mark.parametrize("adapter", ["pi", "claude", "codex", "opencode", "hermes", "dsh", "terminus"])
def test_the_packaged_seed_is_the_first_tree_on_every_adapter(adapter: str) -> None:
    """The recipe validates its seed for the adapter at startup: the starter skill renders everywhere."""
    built = load_recipe(ReefineRecipe, {"evolution": evolution(adapter=adapter, agent=None)}, {})
    assert isinstance(built, ReefineRecipe) and built.evolution.adapter == adapter
    assert built.seed == HarnessTree.read(SEED_DIRECTORY)


def test_each_scenarios_backend_binds_the_agent_and_the_method_holds_its_own_config(tmp_path: Path) -> None:
    """The recipe gives the method Reefine's keys as its config; the component binds the agent to pi once per
    scenario, with the deployment's binary, for the method to read from its job's services."""
    binary = tmp_path / "pi"
    method_config = {"trial_timeout_s": 30, "multimodal": {"preset": "openrouter"}}
    section = evolution(
        binary=str(binary),
        state_dir=str(tmp_path / "state"),
        agent={"timeout_s": 120},
        method={"config": method_config},
    )
    upstream = InferenceProxyRuntime(base_url="https://openrouter.ai/api", api_key="sk-upstream", model_path="m")
    environ = {"REEF_AGENT_SANDBOX": "none"}
    built = load_recipe(ReefineRecipe, {"evolution": section}, environ)
    assert isinstance(built, ReefineRecipe)
    # The deployment's method config goes over the recipe's default method.
    assert built.evolution.method == {
        "module": "recipes.beta.reefine.algorithm:ReefineMethod",
        "config": method_config,
    }
    # The agent runs on the harness's own binary.
    assert built.evolution.agent == {"binary": str(binary), "timeout_s": 120}
    component = configured_component(built, LiveObjects(runtime=upstream), environ)
    method = component.method
    assert isinstance(method, ReefineMethod) and method.trial_timeout_s == 30.0
    assert isinstance(method.multimodal, MultimodalSettings)
    backend = component.build_backend("demo", "harness")
    execution = backend.agent
    assert backend.method is method and execution is not None
    assert isinstance(execution.executor, LocalExecutor) and execution.binary == str(binary)
    assert execution.timeout_s == 120.0
    # The gateway's key is the served model's, because the upstream is the same gateway.
    served = backend.models.served
    assert method.multimodal.provider(served.base_url, served.api_key).api_key == "sk-upstream"
    backend.close()


def test_a_deployment_names_the_method_without_the_reefine_recipe() -> None:
    """``ReefineMethod`` reads its own config, so the harness evolution recipe runs it with no recipe of its own."""
    method = ReefineMethod.from_config({"trial_timeout_s": 45, "multimodal": {"api_key": "sk-or"}})
    assert method.trial_timeout_s == 45.0 and method.multimodal is not None
    assert method.multimodal.provider(None, None).api_key == "sk-or"
    assert (ReefineMethod.runs_agent, ReefineMethod.runs_without_agent) == (True, True)
    for config in ({"trial_timeout_s": 0}, {"multimodal": "openrouter"}, {"agent": {}}):
        with pytest.raises(PluginConfigError):
            ReefineMethod.from_config(config)
    # The limit of a trial is the method's setting: the agent section does not take it.
    with pytest.raises(RecipeConfigError, match=r"evolution\.method\.config\.trial_timeout_s"):
        load_recipe(ReefineRecipe, {"evolution": evolution(agent={"trial_timeout_s": 30})}, {})
    with pytest.raises(RecipeConfigError, match="unknown config fields: multimodal"):
        load_recipe(ReefineRecipe, {"evolution": evolution(multimodal={"preset": "openrouter"})}, {})


@pytest.mark.unit
def test_harbor_loads_the_reefine_health_task_directory() -> None:
    pytest.importorskip("harbor", reason="harbor is not installed")
    from harbor.models.task.task import Task

    assert Task.is_valid_dir(HEALTH_TASK_DIRECTORY)
    task = Task(HEALTH_TASK_DIRECTORY)
    assert "echo reef-ok" in task.instruction
    assert task.paths.test_path.is_file() and (task.paths.environment_dir / "Dockerfile").is_file()
