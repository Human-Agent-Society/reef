"""The configuration of harness evolution: the deployment's ``harness`` section, and what a recipe gives each job.

``HarnessDeploymentSettings`` is the deployment's ``harness`` section: the adapter, the models, the sandbox and the
agent that every harness job of the process runs with. ``EvolutionSettings`` is a harness recipe's ``evolution``
section without its ``evaluation`` section (``reef.evaluation.harness.settings.EvaluationSettings``). ``HarnessJobSettings``
is what the recipe gives each job: the method, the evaluation and the limits.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef.core.config import Settings, config_option
from reef.core.errors import ConfigError
from reef.core.tasks.split import TaskSplitError, manifest_task_paths
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters.descriptor import AdapterDescriptor

#: The directory of the harness training component's jobs and starts under ``harness.state_dir``.
TRAINING_DIR = ".training"


#: The keys of the deployment's ``harness`` section, which the recipe's ``evolution`` section refuses.
DEPLOYMENT_KEYS = frozenset({"adapter", "binary", "models", "model_metadata", "state_dir", "agent", "multimodal"})


@dataclass(frozen=True)
class HarnessDeploymentSettings(Settings):
    """The parsed ``harness`` section of a deployment: what every harness job of the process runs with.

    Values: ``adapter`` names an adapter that ``reef.harness.adapters.get_adapter`` resolves, the adapter whose
    harness every scenario of the deployment evolves. ``binary`` is the adapter's program, ``None`` for its pinned
    one. ``models`` maps a name other than ``served`` to a model section (``url``, ``model``, ``api_key_env``), and
    ``model_metadata`` maps a model name to its metadata. ``state_dir`` is the non-empty directory of every
    scenario's history and job records: ``scenario_state_dir`` and ``component_state_dir`` name a scenario's and
    a component's directory under it, and ``training_dir`` the directory of the harness training component's jobs
    and starts. ``agent`` is which coding agent a method runs (``reef.train.harness_backend.agent.settings``),
    ``None`` for none. ``multimodal`` is the gateway for images, embeddings, speech and decisions that a method gives
    its agent (``reef.train.harness_backend.multimodal``), ``None`` for none. ``run_sandbox`` and
    ``agent_sandbox`` are not keys of the section: they are the deployment's
    ``sandbox.harness-runs`` (``reef.execution.sandbox.config.build_executor``) and ``sandbox.harness-agent``
    (``None`` for its default), which the server sets after it parses the section. ``inference_url`` is the server's
    own setting (``ServiceSettings.harness_inference_url``), which the server reads before this section.
    Purpose: the server parses it from the deployment (``reef.deploy.server.startup``); the harness training
    component builds itself from it, and a harness recipe checks its seed tree against ``adapter``.
    """

    adapter: str = config_option(
        "pi",
        help=(
            "The harness adapter the trees render for: pi, opencode, claude, codex, dsh, hermes, native, "
            "python, or an adapter of the reef.harness_adapters entry point."
        ),
    )
    binary: str | None = config_option(None, help="The harness binary; none installs the adapter's pinned one.")
    models: Mapping[str, Any] = config_option(
        default_factory=dict,
        help=(
            "The methods' own models by name: url, model, optional api (openai, responses or "
            "anthropic), timeout-s, api-key or api-key-env, and metadata. The name served is refused."
        ),
    )
    model_metadata: Mapping[str, Any] = config_option(
        default_factory=dict,
        help=(
            "Model metadata by exact model name: context-window, a positive token count, and reasoning, a"
            " boolean. Reef binds it only for an adapter whose model binding writes {model_metadata}, such as"
            " codex. Without an entry for the model, such an adapter's binding reads the provider's /models."
        ),
    )
    state_dir: str = config_option(
        ".reef/harness",
        help=(
            "The directory of each scenario's history and job records. A relative path resolves against "
            "the working directory of the Reef process."
        ),
    )
    agent: Mapping[str, Any] | None = config_option(
        None,
        help=(
            "The coding agent a method runs: adapter, binary and timeout-s. sandbox.harness-agent sets where it "
            "runs. An agent on the harness's own adapter without a binary runs on harness.binary. Unset runs no "
            "agent, and a job whose method needs one fails its check."
        ),
    )
    multimodal: Mapping[str, Any] | None = config_option(
        None,
        help=(
            "The gateway for images, embeddings, speech and decisions that a method's agent reaches in its trials: "
            "preset (openrouter or openai-compatible), url, and api-key or api-key-env. Without a key, Reef uses the "
            "served model's key when that model is at the same address. Unset, those routes answer 501."
        ),
    )
    run_sandbox: Mapping[str, Any] = field(default_factory=dict)
    agent_sandbox: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.state_dir.strip():
            raise ValueError("harness.state-dir must be a non-empty path")
        if "served" in self.models:
            raise ValueError("harness.models may not name a model 'served'; that is the model under test")

    def scenario_state_dir(self, scenario: str) -> Path:
        """The directory of ``scenario`` under ``state_dir``, made absolute."""
        return Path(self.state_dir).expanduser().resolve() / scenario

    def component_state_dir(self, scenario: str, component: str) -> Path:
        """The directory of ``component``'s history, step records and step progress in ``scenario``:
        ``scenario_state_dir(scenario) / component``."""
        return self.scenario_state_dir(scenario) / component

    def training_dir(self) -> Path:
        """The directory of the harness training component's jobs and starts: ``TRAINING_DIR`` under ``state_dir``,
        made absolute."""
        return Path(self.state_dir).expanduser().resolve() / TRAINING_DIR


@dataclass(frozen=True)
class EvolutionSettings(Settings):
    """The parsed ``evolution`` section of a harness recipe, without its ``evaluation`` section.

    Values: ``method`` is a plugin setting that names a ``HarnessAlgorithm`` by its built-in name or its reference
    (``reef.train.harness_backend.methods.method_reference``), ``None`` when the recipe class names none and the
    section sets none. ``seed`` is the directory of the first tree, ``None`` for the empty tree. Every
    count is ≥ 0, where 0 turns its limit off (``JobLimits``). The section refuses the keys of the deployment's
    ``harness`` section (``DEPLOYMENT_KEYS``), and the retired ``publish`` and ``review_kinds``: the top-level
    ``activation`` section decides whether a kept tree serves.
    Purpose: ``HarnessEvolutionRecipe`` parses it from the recipe's config, and puts the method and the limits in
    each job's parameters (``HarnessJobSettings``).
    """

    method: str | Mapping[str, Any] | None = config_option(
        None,
        help=(
            "The HarnessAlgorithm that evolves the tree, with its config: the name of a built-in method "
            "(reefine) or a package.module:ClassName. Required: a harness recipe without one refuses to load."
        ),
    )
    seed: str | None = config_option(
        None,
        help=(
            "The directory of the first tree, relative to Reef's working directory; none starts empty. "
            "Loading refuses a tree that fails the adapter's validation, a symbolic link, and a file that"
            " is not UTF-8 text."
        ),
    )
    max_steps: int = config_option(
        0,
        help=(
            "The most jobs before Reef skips automatic jobs; request, skipped and failed jobs count, and "
            "a training request still runs. 0 sets no limit."
        ),
    )
    max_failure_streak: int = config_option(
        0, help="Skip automatic jobs after this many rejections in a row. 0 sets no limit."
    )
    max_model_calls_per_step: int = config_option(0, help="The most model calls of one job. 0 sets no limit.")
    max_runs_per_step: int = config_option(
        0,
        help=(
            "The most runs a method's services.evaluate starts in one job; reused runs and the job's own "
            "evaluation do not count. 0 sets no limit."
        ),
    )

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, setting: str) -> EvolutionSettings:
        if isinstance(config, Mapping):
            moved = sorted(
                str(key).replace("_", "-") for key in config if str(key).replace("-", "_") in DEPLOYMENT_KEYS
            )
            if moved:
                raise ValueError(
                    f"{setting}.{moved[0]} is a setting of the deployment, not of the recipe: set harness.{moved[0]} "
                    "in the deployment file"
                )
        return super().from_config(config, setting=setting)

    def __post_init__(self) -> None:
        if self.seed is not None and not self.seed.strip():
            raise ValueError("evolution.seed must be the path of a tree directory when it is set")
        self.limits()

    def limits(self) -> JobLimits:
        """The section's four counts as ``JobLimits``; ``ValueError`` for a negative count."""
        return JobLimits(
            max_steps=self.max_steps,
            max_failure_streak=self.max_failure_streak,
            max_model_calls_per_step=self.max_model_calls_per_step,
            max_runs_per_step=self.max_runs_per_step,
        )


@dataclass(frozen=True)
class JobLimits:
    """The budgets of a harness recipe's jobs.

    Values: every count is an integer ≥ 0, where 0 turns its limit off.
    ``max_steps`` caps automatic jobs; ``max_failure_streak`` skips
    automatic jobs after that many rejections in a row;
    ``max_model_calls_per_step`` caps one job's model calls;
    ``max_runs_per_step`` caps the runs the method's
    ``services.evaluate`` runs in one job.
    Purpose: a harness recipe gives it to each job (``HarnessJobSettings``); the backend reads it in the job.
    """

    max_steps: int = 0
    max_failure_streak: int = 0
    max_model_calls_per_step: int = 0
    max_runs_per_step: int = 0

    def __post_init__(self) -> None:
        for label, value in (
            ("max_steps", self.max_steps),
            ("max_failure_streak", self.max_failure_streak),
            ("max_model_calls_per_step", self.max_model_calls_per_step),
            ("max_runs_per_step", self.max_runs_per_step),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"evolution.{label} must be at least 0 (0 turns the limit off)")


def plugin_name(setting: str | Mapping[str, Any]) -> str:
    """A stable text form of a plugin setting: the reference, or its JSON with sorted keys."""
    return setting if isinstance(setting, str) else json.dumps(dict(setting), sort_keys=True, default=str)


def configured_tasks(evaluation: EvaluationSettings) -> tuple[str, ...]:
    """The configured evaluation tasks: ``evaluation.tasks``, or the eval tasks that the task manifest names.

    Raise ``ConfigError`` for a manifest that cannot be read and for one that names no eval task.
    """
    if evaluation.task_manifest is None or evaluation.tasks_root is None:
        return evaluation.tasks
    try:
        paths = manifest_task_paths(
            Path(evaluation.task_manifest).expanduser(), Path(evaluation.tasks_root).expanduser(), "eval"
        )
    except TaskSplitError as exc:
        raise ConfigError(str(exc)) from exc
    if not paths:
        raise ConfigError(f"evolution.evaluation.task_manifest {evaluation.task_manifest} names no eval tasks")
    return tuple(str(path) for path in paths)


@dataclass(frozen=True)
class HarnessJobSettings:
    """What a harness recipe gives each of its jobs: the method, the evaluation and the limits.

    Values: ``method`` is a plugin setting that names a ``HarnessAlgorithm``. ``evaluation`` is the recipe's
    ``evolution.evaluation`` section, and ``limits`` its ``evolution`` counts. ``evaluation_class`` is the
    ``package.module:ClassName`` of the ``Evaluation`` class that the recipe names
    (``HarnessEvolutionRecipe.evaluation``) when ``evaluation.policy`` is that class's policy name; ``None`` is the
    built-in class of ``evaluation.policy``. ``offline`` is True when the jobs roll out the imported train tasks.
    Each field is a value of the recipe's configuration; the settings hold no object that runs, and
    ``to_json`` and ``from_json`` are inverse on them.
    Purpose: ``HarnessEvolutionRecipe.job_settings`` makes one; control puts ``to_json`` in each job's parameters
    under ``harness``, and the harness training component builds the job's method, scorer and evaluation from
    ``from_json``.
    """

    method: str | Mapping[str, Any]
    evaluation: EvaluationSettings
    limits: JobLimits = field(default_factory=JobLimits)
    evaluation_class: str | None = None
    offline: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.method, (str, Mapping)) or not self.method:
            raise ValueError("harness.method must name the HarnessAlgorithm that evolves the tree")
        if not isinstance(self.evaluation, EvaluationSettings) or not isinstance(self.limits, JobLimits):
            raise TypeError("HarnessJobSettings holds EvaluationSettings and JobLimits")
        if self.evaluation_class is not None and (
            not isinstance(self.evaluation_class, str) or ":" not in self.evaluation_class
        ):
            raise ValueError("harness.evaluation_class must be a package.module:ClassName")
        if not isinstance(self.offline, bool):
            raise ValueError("harness.offline must be true or false")

    def to_json(self) -> dict[str, Any]:
        """The settings as the JSON object of a job's ``harness`` parameter. ``evaluation`` has
        ``min_scored_share`` only when it is above 0."""
        evaluation = json.loads(json.dumps(dataclasses.asdict(self.evaluation), default=list))
        # A share of 0 is the default, so the JSON leaves it out, and a Reef without the setting reads the job.
        if not self.evaluation.min_scored_share:
            evaluation.pop("min_scored_share")
        return {
            "method": self.method if isinstance(self.method, str) else dict(self.method),
            "evaluation": evaluation,
            "limits": dataclasses.asdict(self.limits),
            "evaluation_class": self.evaluation_class,
            "offline": self.offline,
        }

    @classmethod
    def from_json(cls, value: Any) -> HarnessJobSettings:
        """The settings of a job's ``harness`` parameter ``value``; ``ValueError`` for a value ``to_json`` does not
        give."""
        if not isinstance(value, Mapping) or set(value) != {
            "method",
            "evaluation",
            "limits",
            "evaluation_class",
            "offline",
        }:
            raise ValueError(
                "parameters.harness of a harness job must be an object with method, evaluation, limits, "
                "evaluation_class and offline"
            )
        limits = value["limits"]
        if not isinstance(limits, Mapping):
            raise ValueError("parameters.harness.limits must be an object")
        try:
            return cls(
                method=value["method"],
                evaluation=EvaluationSettings.from_config(value["evaluation"], setting="evolution.evaluation"),
                limits=JobLimits(**limits),
                evaluation_class=value["evaluation_class"],
                offline=value["offline"],
            )
        except TypeError as exc:
            raise ValueError(f"parameters.harness: {exc}") from exc

    @classmethod
    def of_parameters(cls, parameters: Mapping[str, Any]) -> HarnessJobSettings:
        """The settings of a harness job whose parameters are ``parameters``.

        - ``harness`` is the JSON of a recipe's settings (``to_json``), or missing.
        - ``objective`` names the job's method, as a training request names a job's algorithm: a name of
          ``BUILTIN_METHODS`` or a ``package.module:Name`` reference. ``algorithm_options`` is the method's config.
          Both can be missing.

        An ``objective`` gives the method, over the method of ``harness``. The parameters choose the method alone:
        the evaluation comes only from ``harness``, since control resolves its task source (such as the imported eval
        split) for the recipe that gives it. A job without ``harness`` runs with no evaluation of its own (the
        ``none`` policy) and no limits: the scenario's activation rule decides whether its tree serves. A method that
        needs an evaluation refuses that job when the component checks it
        (``HarnessAlgorithm.check_recipe``). Raise ``ValueError`` for a job that names no method, for an
        ``objective`` that is not a non-empty text, for ``algorithm_options`` without an ``objective``, for an
        ``evaluation`` key, and for a ``harness`` that ``from_json`` refuses.
        """
        recipe = None if parameters.get("harness") is None else cls.from_json(parameters["harness"])
        objective = parameters.get("objective")
        options = parameters.get("algorithm_options")
        if "evaluation" in parameters:
            raise ValueError(
                "a harness job's parameters choose its method, not its evaluation: the evaluation and its tasks come "
                "from a harness recipe"
            )
        if objective is None:
            if options is not None:
                raise ValueError("parameters.algorithm_options of a harness job is the config of its objective")
            if recipe is None:
                raise ValueError(
                    "a harness job names its method: parameters.objective, such as reefine, or a harness recipe's "
                    "parameters.harness"
                )
            return recipe
        if not isinstance(objective, str) or not objective:
            raise ValueError("parameters.objective of a harness job must name its method")
        method: str | Mapping[str, Any] = objective if options is None else {"module": objective, "config": options}
        if recipe is not None:
            return dataclasses.replace(recipe, method=method)
        return cls(method=method, evaluation=EvaluationSettings(policy="none"))

    def key(self) -> str:
        """The settings as one text, equal for equal settings: the JSON of ``to_json`` with sorted keys."""
        return json.dumps(self.to_json(), sort_keys=True, default=str)

    def task_directories(self, descriptor: AdapterDescriptor) -> bool:
        """Whether the runs play Harbor task directories rather than prompts: always for an adapter whose
        command takes a task directory, else when the evaluation reads a task manifest or the imported tasks, or the
        jobs roll out the imported train tasks."""
        return (
            descriptor.takes_task_directory
            or self.evaluation.task_manifest is not None
            or self.evaluation.imported_tasks
            or self.offline
        )


__all__ = [
    "DEPLOYMENT_KEYS",
    "TRAINING_DIR",
    "EvolutionSettings",
    "HarnessDeploymentSettings",
    "HarnessJobSettings",
    "JobLimits",
    "configured_tasks",
    "plugin_name",
]
