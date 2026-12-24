"""The method contract of harness evolution: what a method implements, and what each job gives it.

A method is a :class:`HarnessAlgorithm`. Each job gives it one :class:`HarnessJob`:
the job's :class:`~reef.train.harness_backend.workspace.Workspace`, where the
harness's components and the job's material are files, and the
:class:`Services`, the services that Reef runs for the method: model calls, the
tree check, the evaluation, and the deployment's coding agent: one run of it
(``run_agent``), or the agent itself (``agent``, an :class:`AgentExecution`)
for a method that drives it. The
method edits ``job.workspace.harness``; the tree it leaves there is the
job's candidate, and an unchanged tree skips the job. What it says about the
job it writes to ``output/`` (``Workspace.write_output``). A method never
subclasses the backend.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from reef.core.plugins import ConfiguredPlugin
from reef.evaluation.harness.history import RunRecord
from reef.evaluation.harness.settings import EvaluationSettings
from reef.execution.sandbox.process import ProgramExecutor
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.gateway import ModelCalls
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import ValidationResult
from reef.train.harness_backend.multimodal import MultimodalProvider
from reef.train.harness_backend.workspace import Workspace


@dataclass(frozen=True)
class AgentOutcome:
    """How one run of the deployment's coding agent ended.

    Values: ``exit_code`` is the agent's exit status, ``None`` when it did
    not exit by itself. ``timed_out`` is True when it ran past
    ``harness.agent.timeout_s``. ``error`` is why it could not start,
    ``None`` when it started. Exactly one holds: an exit code, a time out or
    an error. ``seconds`` ≥ 0 is how long the run took.
    Purpose: ``Services.run_agent`` returns it; the method decides what the run
    is worth, and ``to_json`` goes into its notes.
    """

    exit_code: int | None
    timed_out: bool
    error: str | None
    seconds: float

    def __post_init__(self) -> None:
        ends = (self.exit_code is not None, self.timed_out, self.error is not None)
        if sum(ends) != 1:
            raise ValueError("an agent run ends in exactly one way: an exit code, a time out or an error")
        if not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("AgentOutcome.seconds must be a finite number of at least 0")

    @property
    def succeeded(self) -> bool:
        """The agent exited by itself with status 0."""
        return self.exit_code == 0

    def describe(self) -> str:
        """How the run ended, in a few words, for a summary."""
        if self.timed_out:
            return f"ran past its limit after {self.seconds:g} s"
        if self.error is not None:
            return f"could not start: {self.error}"
        return f"exited {self.exit_code} after {self.seconds:g} s"

    def to_json(self) -> dict[str, Any]:
        return {"exit_code": self.exit_code, "timed_out": self.timed_out, "error": self.error, "seconds": self.seconds}


@dataclass(frozen=True)
class AgentExecution:
    """Where and how the deployment's coding agent runs, bound for one scenario.

    Values: ``descriptor`` is the agent's adapter, which takes a text
    prompt. ``executor`` is bound to the adapter's program, and ``binary`` is
    the agent's binary there. ``timeout_s`` > 0 bounds one run.
    Purpose: ``AgentSettings.bind`` makes one per scenario; ``run_agent``
    runs the agent with it, and ``Services.agent`` gives it to a method that
    runs the agent itself.
    """

    descriptor: AdapterDescriptor
    executor: ProgramExecutor
    binary: str
    timeout_s: float

    def __post_init__(self) -> None:
        if self.descriptor.takes_task_directory:
            raise ValueError(f"adapter {self.descriptor.name!r} plays task directories, so it cannot run a prompt")
        if self.timeout_s <= 0:
            raise ValueError("AgentExecution.timeout_s must be positive")


class Services(ABC):
    """What a method may do in one job besides editing its workspace.

    Purpose: the backend makes one per job and passes it to ``HarnessAlgorithm.run``.
    """

    @property
    @abstractmethod
    def models(self) -> ModelBindings:
        """The model bindings: ``served`` (the model under test) and every ``harness.models`` entry.

        Every call spends from the job's budget
        (``evolution.max_model_calls_per_step``) and lands in the job's call
        record (``calls.json``).
        """

    @property
    @abstractmethod
    def calls(self) -> ModelCalls:
        """The job's model-call budget, record and activity."""

    @property
    @abstractmethod
    def agent(self) -> AgentExecution | None:
        """The deployment's coding agent (``harness.agent``), bound to its adapter for the job's scenario.

        ``None`` when no agent runs for the method: the method does not set
        ``runs_agent``, or the deployment configures no agent. ``run_agent``
        runs this agent once with Reef's gateway and protocol rules. A
        method that needs its own gateway, tools or several processes reads
        the value and starts the agent itself: the adapter, the executor
        that isolates the agent, the binary there and the time limit of one
        run.
        """

    @property
    @abstractmethod
    def multimodal(self) -> MultimodalProvider | None:
        """The deployment's gateway for images, embeddings, speech and decisions (``harness.multimodal``).

        ``None`` when the deployment configures none, or when it has no key
        for it. The value holds the gateway's key: a method keeps it out of
        the workspace and out of the agent's environment.
        """

    @abstractmethod
    def check(self, tree: HarnessTree) -> ValidationResult:
        """Every problem ``tree`` has for the adapter; a candidate with problems is not evaluated."""

    @abstractmethod
    def evaluate(self, tree: HarnessTree, tasks: Sequence[str], *, repeats: int = 1) -> tuple[RunRecord, ...]:
        """The records of ``repeats`` runs of ``tree`` on each task, task by task.

        The tasks run like the job's evaluation: the same rendering, worker
        pool and scorer. A record's score is a ``RolloutScore``: failed when the
        environment could not run the run, 0 when the tree gave no answer.
        A run in the history that did not fail is reused, so asking again
        costs nothing; ask for more repeats to get new samples. Raise
        ``RuntimeError`` when the deployment configured no scorer, or when the
        call needs more runs than the job's budget
        (``evolution.max_runs_per_step``) has left; the whole
        call is refused. Raise ``ValueError`` when ``tree`` fails ``check``, and
        ``TypeError`` when ``tasks`` is one string. A refused call adds nothing
        to the history.
        """

    @abstractmethod
    def run_agent(self, prompt: str, *, tree: HarnessTree, model: str) -> AgentOutcome:
        """Run the deployment's coding agent (``harness.agent``) once in the job's workspace, and wait for it.

        The agent works in the workspace's root: it may write ``harness/``,
        ``state/``, ``scratch/`` and ``output/``, and it reads ``material/``
        and the history. ``tree`` is the agent's own harness, such as its
        rules and skills, rendered for the agent's adapter after Reef's
        protocol rules, which describe the workspace and the tools. The
        agent's model calls go to the binding ``model`` names, through a
        loopback gateway that spends from the job's budget and records each
        call; the gateway also serves ``check`` and ``evaluate`` on the
        workspace's trees. Raise ``RuntimeError`` when no agent runs for the
        method (it needs ``runs_agent`` and ``harness.agent``), ``KeyError``
        when ``model`` names no binding, and ``ValueError`` when ``tree`` does
        not render for the agent's adapter.
        """


@dataclass(frozen=True)
class HarnessJob:
    """What one job gives a method.

    Values: ``workspace`` is the job's directories: the head tree in
    ``harness/``, the material, the method's state, scratch and output. Data
    and the harness's components are files there. ``services`` are the services
    that Reef runs for the method in this job: model calls, the call record,
    the tree check, the evaluation and the coding agent.
    Purpose: the backend makes one per job and passes it to ``HarnessAlgorithm.run``.
    """

    workspace: Workspace
    services: Services

    def __post_init__(self) -> None:
        if not isinstance(self.workspace, Workspace) or not isinstance(self.services, Services):
            raise TypeError("HarnessJob needs a Workspace and Services")


class HarnessAlgorithm(ConfiguredPlugin, ABC):
    """The base class of a harness recipe's ``algorithm``: the method that evolves the harness tree.

    Values: ``runs_agent`` is True for a method that runs the deployment's
    coding agent (``Services.run_agent`` or ``Services.agent``); only such a
    method gets the agent. ``runs_without_agent`` is True for such a method
    that also runs when the deployment configures no agent, and then reads
    ``Services.agent`` as ``None``; the harness training component refuses a
    deployment that configures no agent for any other method that
    ``runs_agent``.
    Purpose: a recipe names the class in ``evolution.method``, by its
    built-in name (``reef.train.harness_backend.methods``) or by its
    reference. The harness recipe asks :meth:`check_recipe` and
    :meth:`job_samples` when it loads. The harness training component builds
    the method with ``from_config`` (its ``config`` holds the method's own
    settings, such as a time limit), and the backend calls ``run`` once per
    job. Control also builds the method when a scenario mounts the recipe, to
    check the config. A method takes what runs, such as a model, the
    coding agent or the evaluation, from ``job.services``, never from its
    constructor. A method keeps what it learns across jobs in the workspace's
    ``state/``; the backend commits that directory with the job.
    """

    runs_agent: ClassVar[bool] = False
    runs_without_agent: ClassVar[bool] = False

    @classmethod
    def check_recipe(
        cls, config: Mapping[str, Any], descriptor: AdapterDescriptor, evaluation: EvaluationSettings
    ) -> None:
        """Raise ``PluginConfigError`` for a recipe on which this method cannot run, before any job.

        ``config`` is the method's own config (``evolution.method.config``), ``descriptor`` the adapter of the
        deployment's tree, and ``evaluation`` the recipe's ``evolution.evaluation`` section. The default refuses
        nothing; a method refuses here what its first job would otherwise fail on, such as a part that the
        adapter's tree does not have.
        """

    @classmethod
    def job_samples(cls, config: Mapping[str, Any]) -> int | None:
        """The number of reported runs that one job of the method reads, for its ``config``; None (the default)
        when a job may hold any number.

        A harness recipe whose jobs are trace jobs gives that number to its job stage as ``job_samples`` and
        ``buffer_size``, so control starts a job when that many runs wait, and the job holds exactly those.
        """
        return None

    @abstractmethod
    def run(self, job: HarnessJob) -> None:
        """Edit ``job.workspace.harness`` into this job's candidate, or leave it unchanged to skip the job.

        Say what the job did in ``output/``: ``job.workspace.write_output``
        writes the summary, the notes and the requires.
        """


__all__ = ["AgentExecution", "AgentOutcome", "HarnessAlgorithm", "HarnessJob", "Services"]
