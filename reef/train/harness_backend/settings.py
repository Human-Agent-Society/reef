"""The configuration of harness evolution: the deployment's ``harness`` section, and the settings of a job.

``HarnessDeploymentSettings`` is the deployment's ``harness`` section: the adapter, the models, the sandbox and the
agent that every harness job of the process runs with. ``HarnessJobSettings`` are the
settings of one job: the method and the evaluation.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef.core.config import Settings, config_option
from reef.evaluation.harness.settings import EvaluationSettings

#: The directory of the harness training component's jobs and starts under ``harness.state_dir``.
TRAINING_DIR = ".training"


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
    component builds itself from it, and it checks a start tree against ``adapter``.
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
            " boolean. Reef binds it for an adapter whose model binding writes the metadata ({model_metadata})"
            " or the window and the reply budget that it sets ({context_window}, {max_output_tokens}), as every"
            " built-in adapter does. Without an entry for the model, such an adapter's binding reads the"
            " provider's /models."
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


def plugin_name(setting: str | Mapping[str, Any]) -> str:
    """A stable text form of a plugin setting: the reference, or its JSON with sorted keys."""
    return setting if isinstance(setting, str) else json.dumps(dict(setting), sort_keys=True, default=str)


@dataclass(frozen=True)
class HarnessJobSettings:
    """The settings of a harness job: the method and the evaluation.

    Values: ``method`` is a plugin setting that names a ``HarnessAlgorithm``. ``evaluation`` is how the job evaluates
    its candidate.
    The settings hold no object that runs.
    Purpose: the harness training component reads them from a job's parameters (``of_parameters``) and builds the
    job's method, scorer and evaluation policy from them.
    """

    method: str | Mapping[str, Any]
    evaluation: EvaluationSettings

    def __post_init__(self) -> None:
        if not isinstance(self.method, (str, Mapping)) or not self.method:
            raise ValueError("harness.method must name the HarnessAlgorithm that evolves the tree")
        if not isinstance(self.evaluation, EvaluationSettings):
            raise TypeError("HarnessJobSettings holds EvaluationSettings")

    def to_json(self) -> dict[str, Any]:
        """The settings as a JSON object, for ``key``. ``evaluation`` has
        ``min_scored_share`` only when it is above 0."""
        evaluation = json.loads(json.dumps(dataclasses.asdict(self.evaluation), default=list))
        # A share of 0 is the default, so the JSON leaves it out.
        if not self.evaluation.min_scored_share:
            evaluation.pop("min_scored_share")
        return {
            "method": self.method if isinstance(self.method, str) else dict(self.method),
            "evaluation": evaluation,
        }

    @classmethod
    def of_parameters(cls, parameters: Mapping[str, Any]) -> HarnessJobSettings:
        """The settings of a harness job whose parameters are ``parameters``.

        ``objective`` names the job's method, as a training request names a job's algorithm: a name of
        ``BUILTIN_METHODS`` or a ``package.module:Name`` reference. ``algorithm_options`` is the method's config, and
        can be missing.

        The parameters choose the method alone. The job runs with no evaluation of its own (the ``none`` policy):
        the scenario's activation rule decides whether its tree serves. A method that needs an evaluation
        refuses the job when the component checks it (``HarnessAlgorithm.check_job_settings``). Raise ``ValueError`` for a
        job that names no method, for an ``objective`` that is not a non-empty text, and for an ``evaluation`` or a
        ``harness`` key.
        """
        objective = parameters.get("objective")
        options = parameters.get("algorithm_options")
        for name in ("evaluation", "harness"):
            if name in parameters:
                raise ValueError(f"a harness job's parameters choose its method, and take no {name}")
        if objective is None:
            if options is not None:
                raise ValueError("parameters.algorithm_options of a harness job is the config of its objective")
            raise ValueError("a harness job names its method: parameters.objective, such as reefine")
        if not isinstance(objective, str) or not objective:
            raise ValueError("parameters.objective of a harness job must name its method")
        method: str | Mapping[str, Any] = objective if options is None else {"module": objective, "config": options}
        return cls(method=method, evaluation=EvaluationSettings(policy="none"))

    def key(self) -> str:
        """The settings as one text, equal for equal settings: the JSON of ``to_json`` with sorted keys."""
        return json.dumps(self.to_json(), sort_keys=True, default=str)


__all__ = [
    "TRAINING_DIR",
    "HarnessDeploymentSettings",
    "HarnessJobSettings",
    "plugin_name",
]
