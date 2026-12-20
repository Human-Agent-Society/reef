"""The AutoEnvScaling task generator: recorded coding sessions rebuilt as Harbor tasks, and a pass-rate band.

``generate`` has the Designer rebuild the next ``count`` sessions of the sources file. Admission
(:func:`admitted_task`) holds each reply to the generator's parser and authoring checks and appends a
Dockerfile step that keeps the repository's history up to the base commit only. ``validate`` runs the task checks
on a copy under the generator's tasks root. With ``calibration`` on, the last check runs the current
solver's rollouts on the task and holds their mean reward to the band.

The generator keeps its state in its ``GeneratorState``, which is in the scenario's task store, and keeps no file
of its own. ``generate`` keeps the open generation in the document ``open/<generation>``, named by the recipe's
generation number as five digits, and ``validate`` adds each task's check results to it. ``record_results`` closes
it, also after later generations started or after a restart: it places each task that ran against the band
``[band_low, band_high]`` and writes the generation report to the document ``report/<number>``, named by the
generator's own number of the generation. A second call for a closed generation does nothing. An attempt that an
outage leaves with no task has no results to wait for, so ``generate`` writes its report at once and raises: the
recipe's retry keeps its open generation under the same name and would replace the attempt's.
Eval tasks run no training rollouts and receive no band measurement. A task that could not run is an outage, not a
band measurement. The generator reports nothing to the Designer, which is not trained here. The document ``cursor``
lets a restart continue with the next session. The directory of a run and the repository snapshots are in a
temporary directory: a restart does not read them.

With ``adaptive`` on, ``record_results`` also keeps each training task whose pass rate fell outside the band: its
files as saved files of the state, and its entry, with the digest of the files, in the document ``adaptive``. A
later generation gives up to ``variant_share`` of its slots to variants of those tasks: harder for a task the solver
passes too often, simpler for one it passes too rarely. A variant comes from the same session, so it shares the
parent's split. Eval tasks, outages and tasks whose mean reward is outside [0, 1] never become parents, and each
parent is varied once. The task checks run in ``validate``: Harbor's oracle and nop check, then the contamination
check, the test review and the solver calibration when they are on.

With ``seed_tasks_path`` an adaptive generation also takes seed tasks, Harbor tasks that reef wrote: its slots go to
variants first, then to the seeds not used yet, then to sessions. A seed takes its slot as it is, with no Designer run.
It runs the seed check and the contamination check, and a training seed outside the band becomes a parent whose
variants have no session. So a seed's first training rollouts measure it before it is varied; upstream varies its
first TMax tasks with no rollout, at a pass rate of 0.5.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import shlex
import shutil
import statistics
import tempfile
import threading
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import TypeAdapter

from recipes.beta.autoenvscaling.checks import (
    BAND_ABOVE,
    BAND_BELOW,
    BAND_INSIDE,
    CONTAMINATION_N,
    BandPlace,
    CalibrationCheck,
    CheckResult,
    ContaminationCheck,
    OracleCheck,
    PassRateBand,
    ReviewCheck,
    SeedCheck,
    TaskCheck,
    band_place,
    check_mode,
    reference_instructions,
    validate_calibration,
)
from recipes.beta.autoenvscaling.claude_designer import CLAUDE_HARNESS, TOKEN_PREFIX, ClaudeCodeDesigner, overrides_run
from recipes.beta.autoenvscaling.designer import (
    VARIANT_HARDER,
    VARIANT_SIMPLER,
    AgentDesigner,
    CandidateChecks,
    DesignedTask,
    DesignerOutageError,
    ModelRefusedError,
    PromptDesigner,
    SeedVariantDesigner,
    SourceError,
    TaskDesigner,
    TaskVariant,
    VariantDesigner,
    VariantDirection,
    workspace_reply,
)
from recipes.beta.autoenvscaling.designer_credentials import CredentialHeldError
from recipes.beta.autoenvscaling.sources import SessionSource, load_sources
from reef.core.plugins import PluginConfigError
from reef.core.tasks import HarborTask, HarborTaskError, read_harbor_task, write_harbor_task
from reef.core.tasks.harbor import TASK_NAME_PATTERN
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.process import SandboxUnavailableError
from reef.execution.sandbox.remote import RemoteExecutor
from reef.protocol.base import require_integer
from reef.protocol.samples.generator import OracleResult, TaskGenerationRequest
from reef.samples.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    GeneratorState,
    HeldOutTask,
    RejectedTask,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generator.client import (
    DuplicateTaskError,
    Generator,
    GeneratorError,
    HttpGenerator,
    TaskNameConflictError,
)
from reef.samples.generator.designer import parse_harbor_reply
from reef.samples.generator.harbor import GeneratedHarborTask, dockerfile_logical_lines, harbor_task

logger = logging.getLogger(__name__)

DEFAULT_COUNT = 8
DEFAULT_VARIANT_SHARE = 0.5
#: How many Designer runs of a generation write tasks at once; 1 writes them in turn.
DEFAULT_DESIGNER_CONCURRENCY = 1
# The most parents an adaptive generator keeps; the oldest go first.
MAX_PARENTS = 256
# A variant or a seed takes no session from the walk, so its proposal has no walk position.
VARIANT_POSITION = -1
#: The start of a seed's one source record id; the first ``SEED_ID_DIGITS`` hex digits of its digest follow.
SEED_ID_PREFIX = "seed-"
#: The hex digits of a seed's digest in its source record id.
SEED_ID_DIGITS = 16
#: A seed's source record id: ``SEED_ID_PREFIX`` and ``SEED_ID_DIGITS`` hex digits.
SEED_RECORD_ID = re.compile(f"{re.escape(SEED_ID_PREFIX)}[0-9a-f]{{{SEED_ID_DIGITS}}}")
DEFAULT_BAND_LOW = 0.25
DEFAULT_BAND_HIGH = 0.75
DEFAULT_BAND = PassRateBand(DEFAULT_BAND_LOW, DEFAULT_BAND_HIGH)
DEFAULT_MAX_CHECKS = 6
DEFAULT_MAX_MODEL_CALLS = 250
DEFAULT_AGENT_TIMEOUT_SECONDS = 2700.0
#: How long a Designer's run may take to end after a stop, so that a stopped run whose task held the Claude Code token
#: is still reported.
STOPPED_RUN_SECONDS = 60.0
DEFAULT_AGENT_API = "openai"
DEFAULT_AGENT_TOKEN_ENV = "REEF_TOKEN"
# The cloud sandbox the agent runs in: a provider of reef.execution.sandbox.config.REMOTE_EXECUTORS.
DEFAULT_AGENT_SANDBOX = "e2b"
# The Designer: the coding agent, or the generator's one-reply prompt Designer on the same sessions.
DESIGNERS = ("agent", "prompt")
DEFAULT_DESIGNER = "agent"
# The coding agent that is the agent Designer: Reefine's pi, or Claude Code signed in with its owner's OAuth token.
DESIGNER_HARNESSES = ("pi", CLAUDE_HARNESS)
DEFAULT_DESIGNER_HARNESS = "pi"
CLAUDE_KEYS = ("claude_model", "claude_token_env")
DEFAULT_CLAUDE_MODEL = "opus"
DEFAULT_CLAUDE_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
DEFAULT_REVIEW = "refuse"
DEFAULT_CALIBRATION = "off"
DEFAULT_CALIBRATION_ROLLOUTS = 4
DEFAULT_CALIBRATION_MAX_ROLLOUTS = 8
DEFAULT_CALIBRATION_MARGIN = 0.15
DEFAULT_CALIBRATION_MIN_STD = 0.1
DEFAULT_CONTAMINATION = "off"
# A repository task builds a toolchain and the repository: more room and time than a generated shell task gets. The
# build (1200 s) and the verifier (450 s) stay inside the generator's 1800 s bound on one oracle or nop trial
# (ORACLE_TIMEOUT_S), so a slow build or verifier refuses the task instead of stopping the round.
REPOSITORY_TASK_CONFIG: dict[str, dict[str, object]] = {
    "agent": {"timeout_sec": 3600},
    "verifier": {"timeout_sec": 450, "user": "root"},
    "environment": {
        "cpus": 4,
        "memory_mb": 4096,
        "storage_mb": 10240,
        "gpus": 0,
        "network_mode": "no-network",
        "build_timeout_sec": 1200,
    },
}
#: The task.toml limits a variant keeps from its parent, set or unset as the parent has them. A variant is harder or
#: simpler by what it asks, not by more time or a larger machine, so its pass rate stays comparable with its parent's
#: place in the band.
PARENT_LIMITS: Mapping[str, tuple[str, ...]] = {
    "agent": ("timeout_sec",),
    "verifier": ("timeout_sec",),
    "environment": ("cpus", "memory_mb", "storage_mb", "gpus"),
}
ERROR_CHARS = 3000
#: A generator may hold several recipes' tasks; this suffix keeps this recipe's names apart from SPADE's
#: ``harbor-<generation>-<index>``.
TASK_NAME_SUFFIX = "autoenvscaling"
# The last step of every task's Dockerfile, added at admission, so no later commit (the change the task asks for)
# reaches the solver. It runs as root: it trusts the checkout whoever owns it, and gives .git back to its owner.
HISTORY_STEP = """# Reef: the repository keeps its history up to the checked-out commit only.
RUN set -e; cd {path}; if [ -d .git ]; then \\
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'; \\
    commit=$(git rev-parse HEAD); branch=$(git symbolic-ref -q HEAD || true); \\
    for remote in $(git remote); do git remote remove "$remote"; done; \\
    git update-ref --no-deref HEAD "$commit"; \\
    git for-each-ref --format='delete %(refname)' | git update-ref --stdin; \\
    rm -f .git/FETCH_HEAD .git/ORIG_HEAD .git/packed-refs; \\
    if [ -n "$branch" ]; then git update-ref "$branch" "$commit"; git symbolic-ref HEAD "$branch"; fi; \\
    git reflog expire --expire=now --all; git gc --prune=now --quiet; \\
    chown -R "$(stat -c %u:%g .)" .git; \\
  fi"""
# The state keys: the cursor, the parents of an adaptive generator, an open generation by the recipe's generation
# number, and a report by the generator's own number.
CURSOR_KEY = "cursor"
PARENTS_KEY = "adaptive"
OPEN_PREFIX = "open/"
REPORT_PREFIX = "report/"
# Where a session that became no task in the band stopped; a task inside the band has no stage.
STAGE_SOURCE = "source"  # the source holds no session, or its repository or base commit is not there
# The Designer made no recorded call, the model provider refused its Claude Code run, or admission refused its task.
STAGE_AUTHORING = "authoring"
STAGE_OUTAGE = "outage"  # the Designer could not run; the generation ends here
# The Designer's task held its Claude Code token; the generation ends here, or at the outage that stopped the run.
STAGE_CREDENTIAL = "credential"
STAGE_CHECK = "check"  # a check found a defect in the task, or the task is a duplicate
STAGE_UNCHECKED = "unchecked"  # a refusing check could not run, so validate refused the task
STAGE_CALIBRATION = "calibration"  # the solver's calibration rollouts put the task outside the band, or barely vary
STAGE_RUN = "run"  # the recipe could not run the task
STAGE_BAND = "band"  # the task ran, and its pass rate is outside the band
STAGE_UNREACHED = "unreached"  # the round ended before it ran the task
STAGE_HELD_OUT = "held_out"  # the task is in the eval split, so the recipe did not run it
CONFIG_KEYS = frozenset(
    {
        "generator_url",
        "sources_path",
        "seed_tasks_path",
        "designer",
        "designer_harness",
        "claude_model",
        "claude_token_env",
        "count",
        "designer_concurrency",
        "band_low",
        "band_high",
        "max_checks",
        "agent_model",
        "agent_api",
        "agent_reef_url",
        "agent_token_env",
        "agent_timeout_seconds",
        "agent_sandbox",
        "agent_sandbox_options",
        "max_model_calls",
        "behaviour_rule",
        "review",
        "review_model",
        "adaptive",
        "variant_share",
        "calibration",
        "calibration_rollouts",
        "calibration_max_rollouts",
        "calibration_margin",
        "calibration_min_std",
        "calibration_model",
        "contamination",
        "contamination_tasks_path",
        "contamination_ngram",
    }
)


def with_parent_limits(task: HarborTask, parent: HarborTask) -> HarborTask:
    """``task`` with exactly ``parent``'s values of :data:`PARENT_LIMITS`.

    A limit the parent sets takes the parent's value, and a limit it does not set is removed, so the task runs on
    Harbor's default for it (the sandbox's for the machine size), as the parent does. A table left with no key is
    removed too.
    """
    config = dict(task.config)
    for section, keys in PARENT_LIMITS.items():
        limits = parent.config.get(section, {})
        current = config.get(section, {})
        # Harbor's TaskConfig, which checked both tasks, reads each of these sections as a table.
        if not isinstance(limits, Mapping) or not isinstance(current, Mapping):
            raise ValueError(f"config.{section} is not a table")
        values = {key: value for key, value in current.items() if key not in keys}
        values.update({key: limits[key] for key in keys if key in limits})
        if values:
            config[section] = values
        else:
            config.pop(section, None)
    return replace(task, config=config)


def admitted_task(
    reply: str,
    *,
    generation: int,
    index: int,
    record_id: str,
    checkout_path: str | None,
    parent: HarborTask | None = None,
) -> HarborTask:
    """A Designer's reply as a Harbor task: the one admission for every Designer's task and the agent's candidates.

    The reply goes through the generator's parser and authoring checks, the rules a prompt Designer's
    reply is held to; a task they refuse raises ``ValueError`` (a
    :class:`~reef.samples.generator.designer.DesignerReplyError` from the parser). The Dockerfile gets
    :data:`HISTORY_STEP` for the repository at ``checkout_path`` as its last step. The step runs as root; a final
    stage that switched to another user switches back after it. A task with no repository (a ``checkout_path`` of
    None: a variant of a seeded parent) gets no step, since its ``cd`` would fail the build. The task's config is
    :data:`REPOSITORY_TASK_CONFIG`, and for a variant, whose ``parent`` is the task it varies, the parent's limits
    (:func:`with_parent_limits`).
    """
    harbor_reply = parse_harbor_reply(reply)
    if checkout_path is not None:
        dockerfile = harbor_reply.environment["Dockerfile"]
        user = None
        for line in dockerfile_logical_lines(dockerfile):
            keyword, _, argument = line.partition(" ")
            if keyword.upper() == "FROM":
                user = None
            elif keyword.upper() == "USER":
                user = argument.strip()
        step = HISTORY_STEP.format(path=shlex.quote(checkout_path))
        if user is not None and user.split(":")[0] not in ("root", "0"):
            last_steps = f"USER root\n{step}\nUSER {user}"
        else:
            last_steps = step
        environment = {**harbor_reply.environment, "Dockerfile": f"{dockerfile.rstrip()}\n{last_steps}\n"}
        harbor_reply = replace(harbor_reply, environment=environment)
    generated = GeneratedHarborTask(
        reply=harbor_reply, generation=generation, index=index, source_record_id=record_id, skill=TASK_NAME_SUFFIX
    )
    task = replace(harbor_task(generated), config=REPOSITORY_TASK_CONFIG)
    return task if parent is None else with_parent_limits(task, parent)


class GeneratorChecks(CandidateChecks):
    """``task_check`` through the generator: the candidate written under a name of its own, checked by
    Harbor's oracle and nop agents, then deleted.

    The agent calls :meth:`check` on a gateway thread while the generation's event loop waits for the agent. The
    generator client is asynchronous and belongs to that loop, so each check is handed to it with
    ``run_coroutine_threadsafe`` and the gateway thread waits for the answer. Checks run one at a time; a check
    that could not run uses up none of ``max_checks``.

    With a ``reviewer``, a candidate that passes the oracle check also gets the test review, and the check passes
    only when the review finds nothing. A review that could not run says so and does not fail the check.
    ``checkout_path`` is the repository's path in the environment, or None for a task with no repository, which
    admission gives no history step. ``parent`` is the task a variant varies, or None for a task from a session: a
    variant's candidates are admitted with the parent's limits, as its task is, so a check runs with the limits the
    admitted task has.
    """

    def __init__(
        self,
        generator: Generator,
        loop: asyncio.AbstractEventLoop,
        *,
        generation: int,
        index: int,
        source_record_id: str,
        checkout_path: str | None,
        max_checks: int,
        reviewer: ReviewCheck | None = None,
        parent: HarborTask | None = None,
    ) -> None:
        super().__init__(max_checks, is_reviewing=reviewer is not None)
        self.generator = generator
        self.loop = loop
        self.generation = generation
        self.index = index
        self.source_record_id = source_record_id
        self.checkout_path = checkout_path
        self.reviewer = reviewer
        self.parent = parent
        self.used_check_count = 0
        self.is_closed = False
        self.lock = threading.Lock()

    def check(self, task_dir: Path) -> dict[str, object]:
        with self.lock:
            if self.is_closed:
                return {"ran": False, "error": "the agent's run is over; no more checks"}
            if self.used_check_count >= self.max_checks:
                return {
                    "ran": False,
                    "error": f"all {self.max_checks} checks are used; finish with the task as it stands",
                    "checks_left": 0,
                }
            try:
                answer = self.checked(task_dir, self.used_check_count + 1)
            except GeneratorError as exc:
                # A check that could not run uses up none.
                checks_left = self.max_checks - self.used_check_count
                return {"ran": False, "error": str(exc)[:ERROR_CHARS], "checks_left": checks_left}
            self.used_check_count += 1
            checks_left = self.max_checks - self.used_check_count
            return {"check": self.used_check_count, "ran": True, **answer, "checks_left": checks_left}

    def checked(self, task_dir: Path, number: int) -> dict[str, object]:
        """The workspace's task through admission, the oracle check and, once that passes, the test review.

        Raises ``GeneratorError`` when the generator could not check it.
        """
        try:
            task = admitted_task(
                workspace_reply(task_dir),
                generation=self.generation,
                index=self.index,
                record_id=self.source_record_id,
                checkout_path=self.checkout_path,
                parent=self.parent,
            )
        except (ValueError, HarborTaskError) as exc:
            return {"passed": False, "stage": "authoring", "errors": str(exc)[:ERROR_CHARS]}
        candidate = replace(task, name=f"{task.name}-check-{number}")
        try:
            result = asyncio.run_coroutine_threadsafe(self.oracle(candidate), self.loop).result()
        except DuplicateTaskError as exc:
            error = f"the task is the same as one the generator holds already: {exc}"
            return {"passed": False, "stage": "write", "errors": error[:ERROR_CHARS]}
        answer: dict[str, object] = {
            "passed": result.is_solvable,
            "stage": "oracle",
            "oracle_reward": result.oracle_reward,
            "nop_reward": result.nop_reward,
            "reason": result.reason[:ERROR_CHARS],
        }
        if self.reviewer is None or not result.is_solvable:
            return answer
        tags = {
            "role": "test-review",
            "generation": str(self.generation),
            "index": str(self.index),
            "check": str(number),
        }
        review = self.reviewer.review(task, tags=tags)
        if review.could_not_run:
            return {**answer, "review": {"ran": False, "error": review.could_not_run[:ERROR_CHARS]}}
        return {
            **answer,
            "passed": not review.errors,
            "stage": "review",
            "review": {"ran": True, "findings": review.details["findings"]},
        }

    async def oracle(self, candidate: HarborTask) -> OracleResult:
        """The candidate through the generator's check; it is deleted again whatever the check says."""
        written = await self.generator.write_task(candidate)
        try:
            return await self.generator.check(written.path)
        finally:
            await self.generator.delete_task(candidate.name)

    def close(self) -> None:
        """Refuse further checks, once the check in flight has finished and deleted its candidate."""
        with self.lock:
            self.is_closed = True


class ProposalRefusedError(ValueError):
    """A session became no task: ``stage`` says where it stopped; ``record_id`` is the Designer's last recorded
    call."""

    def __init__(self, reason: str, *, stage: str, record_id: str = "") -> None:
        super().__init__(reason)
        self.stage = stage
        self.record_id = record_id


@dataclass(frozen=True)
class GenerationCursor:
    """Where the next generation starts: its number, the walk's position of its first session, and its first seed.

    The position counts every session taken so far. The walk takes ``sources[position % len(sources)]``, so it
    cycles through the sources file. ``next_seed`` counts the seed tasks taken so far, in directory-name order, by
    generations that returned their tasks; a seed is taken once. Each field is a non-negative int.
    """

    next_generation: int = 0
    next_position: int = 0
    next_seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("next_generation", self.next_generation),
            ("next_position", self.next_position),
            ("next_seed", self.next_seed),
        ):
            require_integer(value, f"a cursor's {name}")


@dataclass(frozen=True)
class SessionProposal:
    """One session a generation took, and what became of it.

    Values: index is a non-negative integer; source_record_id is non-empty text.
    Position is a non-negative walk index or -1 exactly when parent_task and direction
    identify a variant, or seed_task alone identifies a seed; a seed is neither a variant nor a session proposal.
    A session proposal has no parent_task, direction or seed_task. Seed_task is empty or a Harbor task name, and a
    proposal with one has a seed id (``seed-`` and 16 hex digits) as its source_record_id. Designer_record_id and
    refusal are text, empty when unavailable.
    Purpose: generate saves proposals; record_results updates them for the generation report.
    ``task_name`` is a Harbor name or None, set once the Designer's task was admitted.
    ``stage`` says where a session that became no task inside the band stopped (``STAGE_*``); it is empty for a task inside the band. ``designer_record_id`` is
    the Designer's last recorded call, the one that wrote the task, or empty for a Designer that Reef records no call
    of (Claude Code; its task names the transcript instead). A variant has ``position`` -1, the name of the
    task it varies in ``parent_task`` and ``harder`` or ``simpler`` in ``direction``; both are empty otherwise.
    A seed has ``position`` -1, its directory name in ``seed_task`` and its seed id in ``source_record_id``, and a
    variant of a seeded parent names that seed in ``seed_task`` too; ``seed_task`` is empty otherwise.
    """

    index: int
    position: int
    source_record_id: str
    designer_record_id: str = ""
    task_name: str | None = None
    stage: str = ""
    refusal: str = ""
    parent_task: str = ""
    direction: VariantDirection | Literal[""] = ""
    seed_task: str = ""

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 0 or type(self.position) is not int:
            raise ValueError("a proposal needs a non-negative index and an integer position")
        if not isinstance(self.source_record_id, str) or not self.source_record_id.strip():
            raise ValueError("a proposal needs a source_record_id")
        if not all(
            isinstance(value, str)
            for value in (
                self.designer_record_id,
                self.refusal,
                self.parent_task,
                self.direction,
                self.stage,
                self.seed_task,
            )
        ):
            raise ValueError("proposal record, refusal, variant, seed and stage fields must be text")
        if self.seed_task and (
            not TASK_NAME_PATTERN.fullmatch(self.seed_task)
            or ".." in self.seed_task
            or not SEED_RECORD_ID.fullmatch(self.source_record_id)
        ):
            raise ValueError("a proposal's seed_task must be a task name, and its source_record_id the seed's id")
        if self.position == VARIANT_POSITION and not self.parent_task and not self.direction:
            if not self.seed_task:
                raise ValueError("a proposal at position -1 needs a parent task and a direction, or a seed_task")
        elif self.position == VARIANT_POSITION:
            if not TASK_NAME_PATTERN.fullmatch(self.parent_task) or ".." in self.parent_task:
                raise ValueError("a variant proposal needs a parent task name")
            if self.direction not in (VARIANT_HARDER, VARIANT_SIMPLER):
                raise ValueError("a variant proposal needs direction harder or simpler")
        elif self.position < 0 or self.parent_task or self.direction or self.seed_task:
            raise ValueError("a session proposal needs a non-negative position and no variant or seed fields")
        if self.stage not in (
            "",
            STAGE_SOURCE,
            STAGE_AUTHORING,
            STAGE_OUTAGE,
            STAGE_CREDENTIAL,
            STAGE_CHECK,
            STAGE_UNCHECKED,
            STAGE_CALIBRATION,
            STAGE_RUN,
            STAGE_BAND,
            STAGE_UNREACHED,
            STAGE_HELD_OUT,
        ):
            raise ValueError("a proposal has an unknown stage")
        if self.task_name is not None and (
            not isinstance(self.task_name, str)
            or not TASK_NAME_PATTERN.fullmatch(self.task_name)
            or ".." in self.task_name
        ):
            raise ValueError("a proposal's task_name must be a task name or None")


@dataclass(frozen=True)
class OpenGeneration:
    """A generation that ``generate`` made and ``record_results`` has not closed yet.

    Values: ``number`` is the generator's number of the generation. ``refused`` holds the sessions that made
    no task, and ``pending`` the sessions that became tasks, by task name. ``error`` is the error that stopped
    the generation, or empty. ``checks``, ``stages`` and ``paths`` are keyed by task name: the results of the
    task checks, the stage of a refused task (empty when it passed), and where ``validate`` wrote the task.
    Purpose: ``generate`` writes it to the state document ``open/<generation>`` and ``validate`` adds to it;
    ``record_results`` reads it to close the generation, also after later generations and after a restart, and gives
    it to ``save_report``. For an attempt that an outage left with no task, ``generate`` writes no document and gives
    it to ``save_report`` at once.
    """

    number: int
    refused: tuple[SessionProposal, ...]
    pending: dict[str, SessionProposal]
    error: str = ""
    checks: dict[str, tuple[CheckResult, ...]] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)


OPEN_GENERATION = TypeAdapter(OpenGeneration)


@dataclass(frozen=True)
class TaskSlot:
    """A slot of a generation whose task the Designer writes.

    Values: ``proposal`` is the slot's proposal; ``source`` is the session the Designer reads, or None for a
    variant of a seeded parent; ``variant`` is the parent it varies, or None for a task from a session. ``source`` is
    None exactly when ``variant`` names a ``seed_task``. The constructor refuses other values.
    Purpose: ``generate`` plans its slots, starts writing their tasks, and takes the tasks in slot order.
    """

    proposal: SessionProposal
    source: SessionSource | None
    variant: TaskVariant | None = None

    def __post_init__(self) -> None:
        is_seeded = self.variant is not None and bool(self.variant.seed_task)
        if (self.source is None) != is_seeded:
            raise ValueError("a slot has no session exactly when it varies a seeded parent")


@dataclass(frozen=True)
class ParentTask:
    """A training task retained for an adaptive generation to vary.

    Values: ``name`` is the task's name (a Harbor task name) and ``source_record_id`` its session's record id, or
    for a task from a seed the seed's id (``seed-`` and 16 hex digits).
    ``source_record_id`` must be non-empty. ``generation`` is a non-negative integer;
    ``rollouts`` is a positive integer. Neither accepts bool. ``pass_rate`` is a non-boolean
    number in [0, 1], representing the mean rollout reward. ``direction`` is harder or simpler.
    ``files_digest`` is non-empty text: the digest that ``GeneratorState.save_files`` gave for the task's
    directory. ``varied`` is a bool, true once a generation gave this parent a variant slot. ``seed_task`` is the
    Harbor task name (the directory name) of the seed the task comes from, the seed itself or a variant of it; a
    parent with one has the seed's id as its ``source_record_id``. It is empty for a task from a session.
    Purpose: ``record_results`` adds one per training task outside the band, after it saved the task's files in
    the generator's state; ``generate`` picks the newest unvaried parents for its variant slots, reads their
    files by ``files_digest``, and varies a parent with a ``seed_task`` without a session.
    """

    name: str
    source_record_id: str
    generation: int
    pass_rate: float
    rollouts: int
    direction: VariantDirection
    files_digest: str
    varied: bool = False
    seed_task: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not TASK_NAME_PATTERN.fullmatch(self.name) or ".." in self.name:
            raise ValueError(f"a parent's name must be a task name matching {TASK_NAME_PATTERN.pattern}")
        if not isinstance(self.files_digest, str) or not self.files_digest:
            raise ValueError("a parent needs the digest of its saved files")
        if self.direction not in (VARIANT_HARDER, VARIANT_SIMPLER):
            raise ValueError(f"a parent's direction must be {VARIANT_HARDER} or {VARIANT_SIMPLER}")
        if not isinstance(self.source_record_id, str) or not self.source_record_id.strip():
            raise ValueError("a parent needs a non-empty source_record_id")
        if not isinstance(self.seed_task, str) or (
            self.seed_task
            and (
                not TASK_NAME_PATTERN.fullmatch(self.seed_task)
                or ".." in self.seed_task
                or not SEED_RECORD_ID.fullmatch(self.source_record_id)
            )
        ):
            raise ValueError("a parent's seed_task must be empty or a task name, with the seed's id as its source")
        if type(self.varied) is not bool:
            raise ValueError("a parent's varied flag must be a bool")
        if (
            type(self.pass_rate) not in (int, float)
            or not 0 <= self.pass_rate <= 1
            or type(self.rollouts) is not int
            or self.rollouts < 1
            or type(self.generation) is not int
            or self.generation < 0
        ):
            raise ValueError("a parent needs a pass rate in [0, 1], positive rollouts and a generation")


PARENTS = TypeAdapter(list[ParentTask])


@dataclass(frozen=True)
class TaskOutcome:
    """A task that ran: its rewards, the solver's pass rate (the mean training reward), and its place in the band.

    Values: name is a Harbor task name; digest is its content identifier; path is the
    task location or empty when unwritten. Source_record_id is non-empty text.
    Rollout_rewards is a non-empty ordered tuple of finite numbers (duplicates allowed),
    and pass_rate is their arithmetic mean. Band is below, inside or above: the label
    assigned against the report's configured band, which is not stored in this value.
    Purpose: record_results creates one per trained task and serializes it in the report.
    """

    name: str
    digest: str
    path: str
    source_record_id: str
    rollout_rewards: tuple[float, ...]
    pass_rate: float
    band: BandPlace

    def __post_init__(self) -> None:
        if not TASK_NAME_PATTERN.fullmatch(self.name) or ".." in self.name:
            raise ValueError("a task outcome needs a Harbor task name")
        if not self.source_record_id.strip():
            raise ValueError("a task outcome needs a source_record_id")
        if not self.rollout_rewards or any(not math.isfinite(reward) for reward in self.rollout_rewards):
            raise ValueError("a task outcome needs finite rollout rewards")
        if self.pass_rate != statistics.fmean(self.rollout_rewards):
            raise ValueError("a task outcome's pass_rate must equal its mean reward")
        if self.band not in (BAND_BELOW, BAND_INSIDE, BAND_ABOVE):
            raise ValueError("a task outcome needs a band place")


def band_bound(value: object, label: str) -> float | None:
    """A band bound from the config: a number, or null for no bound."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number in [0, 1] or null")
    return float(value)


def seed_tasks(root: Path) -> tuple[HarborTask, ...]:
    """The seed tasks in ``root``, in directory-name order: every directory in it that reef wrote as a Harbor task.

    A directory whose name starts with a dot (the task writer's staging directory) and a file (the converter's
    ``conversion.json``) are no seeds. Raises ``ValueError`` when ``root`` is not a directory or holds no seed, and
    names the first seed that cannot be read: a seed must carry reef's ``[metadata.reef]`` table and match its digest.
    """
    if not root.is_dir():
        raise ValueError(f"seed_tasks_path {root} is not a directory")
    seeds = []
    for path in sorted(root.iterdir()):
        if path.name.startswith(".") or not path.is_dir():
            continue
        try:
            seeds.append(read_harbor_task(path))
        except HarborTaskError as exc:
            raise ValueError(f"the seed task {path.name} cannot be read: {exc}") from exc
    if not seeds:
        raise ValueError(f"seed_tasks_path {root} holds no seed task")
    return tuple(seeds)


def seed_record_id(seed: HarborTask) -> str:
    """A seed's one source record id: no record names it, and it makes each seed a split group of its own."""
    return f"{SEED_ID_PREFIX}{seed.digest[:SEED_ID_DIGITS]}"


def task_designer(
    config: Mapping[str, Any], environ: Mapping[str, str], *, scenario: str, cache_dir: Path
) -> TaskDesigner:
    """The Designer the config names, its model calls recorded under ``scenario``: the coding agent, or with
    ``designer: prompt`` the one-reply prompt Designer on the agent's model settings.

    The agent is pi, or Claude Code with ``designer_harness: claude-code`` (:func:`claude_code_designer`). It runs in
    the cloud sandbox ``agent_sandbox`` names (``e2b`` by default, or ``modal``), with that provider's options from
    ``agent_sandbox_options``. Credentials come from ``environ``: the Reef token from the variable
    ``agent_token_env`` names, and the sandbox provider's own (``E2B_API_KEY``, or Modal's token).
    """
    kind = config.get("designer", DEFAULT_DESIGNER)
    if kind not in DESIGNERS:
        raise ValueError(f"designer must be one of {DESIGNERS}")
    harness = config.get("designer_harness", DEFAULT_DESIGNER_HARNESS)
    if harness not in DESIGNER_HARNESSES:
        raise ValueError(f"designer_harness must be one of {DESIGNER_HARNESSES}")
    if harness != CLAUDE_HARNESS and any(key in config for key in CLAUDE_KEYS):
        raise ValueError(f"{' and '.join(CLAUDE_KEYS)} need designer_harness: {CLAUDE_HARNESS}")
    if harness == CLAUDE_HARNESS and kind == "prompt":
        raise ValueError(f"designer_harness: {CLAUDE_HARNESS} needs designer: agent")
    model = str(config.get("agent_model", "") or "")
    reef_url = str(config.get("agent_reef_url", "") or "")
    if not model or not reef_url or "${" in reef_url:
        raise ValueError(
            "the Designer needs agent_model and agent_reef_url: the Designer's model and the Reef it calls"
        )
    api = str(config.get("agent_api", DEFAULT_AGENT_API))
    token = environ.get(str(config.get("agent_token_env", DEFAULT_AGENT_TOKEN_ENV))) or None
    has_behaviour_rule = bool(config.get("behaviour_rule", True))
    if kind == "prompt":
        return PromptDesigner(
            reef_url=reef_url,
            token=token,
            scenario=scenario,
            model=model,
            api=api,
            has_behaviour_rule=has_behaviour_rule,
        )
    options = config.get("agent_sandbox_options") or {}
    if not isinstance(options, Mapping):
        raise ValueError("agent_sandbox_options must be a mapping of the sandbox provider's options")
    executor = remote_executor(str(config.get("agent_sandbox", DEFAULT_AGENT_SANDBOX)), options, environ)
    # Fails now, not mid-generation, without the provider's credentials or package.
    executor.preflight()
    timeout_seconds = float(config.get("agent_timeout_seconds", DEFAULT_AGENT_TIMEOUT_SECONDS))
    max_model_calls = int(config.get("max_model_calls", DEFAULT_MAX_MODEL_CALLS))
    if timeout_seconds <= 0 or max_model_calls < 1:
        raise ValueError("agent_timeout_seconds and max_model_calls must be positive")
    if harness == CLAUDE_HARNESS:
        return claude_code_designer(
            config,
            environ,
            reef_url=reef_url,
            token=token,
            executor=executor,
            cache_dir=cache_dir,
            timeout_seconds=timeout_seconds,
            max_turns=max_model_calls,
            has_behaviour_rule=has_behaviour_rule,
        )
    return AgentDesigner(
        reef_url=reef_url,
        token=token,
        scenario=scenario,
        model=model,
        api=api,
        executor=executor,
        cache_dir=cache_dir,
        timeout_seconds=timeout_seconds,
        max_model_calls=max_model_calls,
        has_behaviour_rule=has_behaviour_rule,
    )


def claude_code_designer(
    config: Mapping[str, object],
    environ: Mapping[str, str],
    *,
    reef_url: str,
    token: str | None,
    executor: RemoteExecutor,
    cache_dir: Path,
    timeout_seconds: float,
    max_turns: int,
    has_behaviour_rule: bool,
) -> ClaudeCodeDesigner:
    """Claude Code as the agent Designer, on ``claude_model``, signed in with the OAuth token in the variable
    ``claude_token_env`` names.

    Raises ``ValueError`` when that variable is unset or empty, or holds no Claude Code OAuth token, and when the
    sandbox's ``env_from`` forwards a variable that wins over the run's own setup (:func:`overrides_run`: an
    ``ANTHROPIC_*`` or ``CLAUDE_*`` variable, a base URL, a proxy, or one the run sets), or one whose value holds
    the token, which would put it on the jail's command line. No message holds the token.
    """
    token_env = config.get("claude_token_env", DEFAULT_CLAUDE_TOKEN_ENV)
    if not isinstance(token_env, str) or not token_env.isidentifier():
        raise ValueError("claude_token_env must name an environment variable")
    claude_token = environ.get(token_env, "").strip()
    if not claude_token:
        raise ValueError(f"designer_harness: {CLAUDE_HARNESS} needs a Claude Code OAuth token in {token_env}")
    if not claude_token.startswith(TOKEN_PREFIX):
        raise ValueError(
            f"{token_env} must hold a Claude Code OAuth token, which starts with {TOKEN_PREFIX} "
            "(`claude setup-token` makes one)"
        )
    model = config.get("claude_model", DEFAULT_CLAUDE_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("claude_model must be a Claude model name or alias")
    for name, value in executor.env.items():
        if overrides_run(name) or claude_token in value:
            raise ValueError(
                f"agent_sandbox_options.env_from must not forward {name} to Claude Code: it would win over the "
                f"run's own setup or carry the token, which comes from {token_env} alone"
            )
    return ClaudeCodeDesigner(
        reef_url=reef_url,
        token=token,
        claude_token=claude_token,
        model=model.strip(),
        executor=executor,
        cache_dir=cache_dir,
        timeout_seconds=timeout_seconds,
        max_turns=max_turns,
        has_behaviour_rule=has_behaviour_rule,
    )


def review_check(config: Mapping[str, Any], environ: Mapping[str, str], *, scenario: str) -> ReviewCheck | None:
    """The test review the config's ``review`` mode asks for, on the Designer's Reef and dialect; none when off.

    The model is ``review_model``, else ``agent_model``. :func:`task_designer` checked the shared settings.
    """
    mode = check_mode(config.get("review", DEFAULT_REVIEW), "review")
    if mode == "off":
        return None
    return ReviewCheck(
        reef_url=str(config["agent_reef_url"]),
        token=environ.get(str(config.get("agent_token_env", DEFAULT_AGENT_TOKEN_ENV))) or None,
        scenario=scenario,
        model=str(config.get("review_model") or config["agent_model"]),
        api=str(config.get("agent_api", DEFAULT_AGENT_API)),
        is_refusing=mode == "refuse",
    )


def int_key(config: Mapping[str, object], label: str, default: int) -> int:
    """Read an integer config field, excluding booleans."""
    value = config.get(label, default)
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def number_key(config: Mapping[str, object], label: str, default: float) -> float:
    """Read a numeric config field, excluding booleans."""
    value = config.get(label, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    return float(value)


def calibration_check(
    config: Mapping[str, object],
    generator_client: Generator,
    *,
    scenario: str,
    band: PassRateBand,
) -> CalibrationCheck | None:
    """Validate every calibration key; construct a check only when its mode is enabled."""
    mode = check_mode(config.get("calibration", DEFAULT_CALIBRATION), "calibration")
    rollouts = int_key(config, "calibration_rollouts", DEFAULT_CALIBRATION_ROLLOUTS)
    max_rollouts = int_key(config, "calibration_max_rollouts", DEFAULT_CALIBRATION_MAX_ROLLOUTS)
    margin = number_key(config, "calibration_margin", DEFAULT_CALIBRATION_MARGIN)
    min_std = number_key(config, "calibration_min_std", DEFAULT_CALIBRATION_MIN_STD)
    model = config.get("calibration_model")
    if model is not None and not (isinstance(model, str) and model.strip()):
        raise ValueError("calibration_model must be a model name or null")
    if mode == "off":
        validate_calibration(rollouts, max_rollouts, margin, min_std)
        return None
    return CalibrationCheck(
        generator_client,
        scenario=scenario,
        rollouts=rollouts,
        max_rollouts=max_rollouts,
        margin=margin,
        min_std=min_std,
        band=band,
        model=model,
        is_refusing=mode == "refuse",
    )


def contamination_check(config: Mapping[str, object]) -> ContaminationCheck | None:
    """The contamination check the config's ``contamination`` mode asks for, against the instructions under
    ``contamination_tasks_path``; none when off.

    Raises ``ValueError`` for a key of the wrong type, also when the mode is off. When the mode is not off, it also
    raises when ``contamination_tasks_path`` is null, is not a directory or holds no ``instruction.md``.
    """
    mode = check_mode(config.get("contamination", DEFAULT_CONTAMINATION), "contamination")
    n = config.get("contamination_ngram", CONTAMINATION_N)
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("contamination_ngram must be an integer of at least 1")
    tasks_path = config.get("contamination_tasks_path")
    if tasks_path is not None and not (isinstance(tasks_path, str) and tasks_path.strip()):
        raise ValueError("contamination_tasks_path must be a directory path or null")
    if mode == "off":
        if n < 1:
            raise ValueError("contamination_ngram must be an integer of at least 1")
        return None
    if tasks_path is None:
        raise ValueError("contamination needs contamination_tasks_path: the directory of the reference tasks")
    return ContaminationCheck(
        reference_instructions(Path(tasks_path).expanduser()), n=n, tasks_path=tasks_path, is_refusing=mode == "refuse"
    )


class AutoEnvScalingGenerator(TaskGenerator):
    """Recorded sessions rebuilt as Harbor tasks by the Designer, checked through the generator, and banded
    by the solver's pass rate.

    ``task_checks`` run in ``validate`` after Harbor's oracle and nop check, in order. The first refusing check
    that finds a defect, or cannot run, ends the validation. When the test review refuses, the agent's own check
    also reviews the tests. A review that only measures records its result in ``validate`` and nowhere else. A
    refusing calibration that finds the task outside the band gives it the stage ``calibration``.

    Values: ``count``, ``max_checks`` and ``designer_concurrency`` are positive. ``band`` is a PassRateBand, also used
    by ``calibration`` when present. Checks run in order: oracle, task_checks, then calibration.
    ``calibration`` is a CalibrationCheck or None. ``state`` is the generator's durable state. ``cursor`` is
    the cursor saved in the state document ``cursor``, and ``generation`` is the generation that ``generate``
    makes now. ``is_adaptive``
    is a bool and ``variant_share`` in (0, 1]; ``variant_slots``, the most variant slots of a generation, is
    ``variant_share`` of ``count`` rounded down after adding a 1e-9 slot tolerance.
    It is at least 1 when ``is_adaptive``. ``parents`` are the :class:`ParentTask` entries
    saved in the state document ``adaptive``, in insertion order, with unique names and at most
    MAX_PARENTS entries; empty unless ``is_adaptive``. ``seeds`` are the seed
    tasks in directory-name order, empty unless ``is_adaptive``; ``sources`` and ``seeds`` are not both empty.
    ``seed_designer`` is ``designer`` when it is a :class:`SeedVariantDesigner`, or None; it is set when there are
    seeds or a parent has a ``seed_task``. ``seed_checks`` is the :class:`SeedCheck`, then the contamination checks
    among the given checks: the checks a seed runs. ``temporary`` is the generator's temporary directory: it holds the
    directory of each run until the run ends, and the repository snapshots of a Designer that ``from_config`` built.
    Nothing in it is read after a restart.
    Purpose: a recipe that trains on generated tasks builds it with ``from_config`` and calls ``generate``, ``validate`` and
    ``record_results`` in each round.
    """

    def __init__(
        self,
        *,
        scenario: str,
        generator_client: Generator,
        designer: TaskDesigner,
        sources: tuple[SessionSource, ...],
        state: GeneratorState,
        temporary: tempfile.TemporaryDirectory[str],
        count: int = DEFAULT_COUNT,
        band: PassRateBand = DEFAULT_BAND,
        calibration: CalibrationCheck | None = None,
        max_checks: int = DEFAULT_MAX_CHECKS,
        task_checks: tuple[TaskCheck, ...] = (),
        is_adaptive: bool = False,
        variant_share: float = DEFAULT_VARIANT_SHARE,
        seeds: tuple[HarborTask, ...] = (),
        designer_concurrency: int = DEFAULT_DESIGNER_CONCURRENCY,
    ) -> None:
        if count < 1 or max_checks < 1:
            raise ValueError("count and max_checks must be positive")
        require_integer(designer_concurrency, "designer_concurrency", minimum=1)
        if seeds and not is_adaptive:
            raise ValueError("seed tasks need adaptive: true")
        if not sources and not seeds:
            raise ValueError("the generator needs sessions in its sources file or seed tasks")
        if not 0 < variant_share <= 1:
            raise ValueError("variant_share must be in (0, 1]")
        # The tolerance keeps a share such as 0.29 of 100 slots at 29, not 28.
        variant_slots = math.floor(count * variant_share + 1e-9)
        if is_adaptive and variant_slots < 1:
            raise ValueError(f"variant_share {variant_share} of count {count} gives no variant slot")
        if calibration is not None and calibration.band != band:
            raise ValueError("calibration and training must use the same pass-rate band")
        self.scenario = scenario
        self.generator_client = generator_client
        self.designer = designer
        if is_adaptive and not isinstance(designer, VariantDesigner):
            raise ValueError("adaptive generation needs a VariantDesigner")
        self.variant_designer = designer if isinstance(designer, VariantDesigner) else None
        if seeds and not isinstance(designer, SeedVariantDesigner):
            raise ValueError("seed tasks need a SeedVariantDesigner")
        self.seed_designer = designer if isinstance(designer, SeedVariantDesigner) else None
        self.sources = sources
        self.state = state
        self.temporary = temporary
        self.count = count
        self.designer_concurrency = designer_concurrency
        self.band = band
        self.max_checks = max_checks
        self.task_checks: tuple[TaskCheck, ...] = (OracleCheck(generator_client), *task_checks)
        if calibration is not None:
            self.task_checks = (*self.task_checks, calibration)
        self.seeds = seeds
        # A seed has no reference solution and no session: its seed check, then the contamination check.
        self.seed_checks: tuple[TaskCheck, ...] = (
            SeedCheck(generator_client),
            *(check for check in task_checks if isinstance(check, ContaminationCheck)),
        )
        # Only a refusing review may fail the agent's own check.
        self.tool_reviewer = next(
            (check for check in task_checks if isinstance(check, ReviewCheck) and check.is_refusing), None
        )
        self.calibration = calibration
        cursor_document = state.read(CURSOR_KEY)
        self.cursor = (
            GenerationCursor() if cursor_document is None else GenerationCursor(**json.loads(cursor_document))
        )
        # The generation that generate makes now; generate takes the next number from the cursor.
        self.generation = self.cursor.next_generation
        self.is_adaptive = is_adaptive
        # The most slots of a generation that go to variants: variant_share of count, rounded down.
        self.variant_slots = variant_slots
        parents_document = state.read(PARENTS_KEY) if is_adaptive else None
        self.parents: list[ParentTask] = (
            [] if parents_document is None else PARENTS.validate_json(parents_document, strict=True)
        )
        if len(self.parents) > MAX_PARENTS or len({parent.name for parent in self.parents}) != len(self.parents):
            raise ValueError(
                f"the state document {PARENTS_KEY} must hold at most {MAX_PARENTS} parents with unique names"
            )
        if self.seed_designer is None and any(parent.seed_task for parent in self.parents):
            raise ValueError(
                f"the state document {PARENTS_KEY} holds seeded parents, which need a SeedVariantDesigner"
            )

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, scenario: str, environ: Mapping[str, str], state: GeneratorState
    ) -> Self:
        unknown = sorted(str(key) for key in config if key not in CONFIG_KEYS)
        if unknown:
            raise PluginConfigError(f"AutoEnvScalingGenerator does not take {', '.join(unknown)}")
        generator_url = str(config.get("generator_url", "") or "")
        if not generator_url or "${" in generator_url:
            raise PluginConfigError(
                "AutoEnvScalingGenerator needs generator_url: the address of the deployment's generator, "
                "http://<generator.host>:<generator.port>"
            )
        sources_path = str(config.get("sources_path", "") or "")
        seed_tasks_path = config.get("seed_tasks_path")
        if seed_tasks_path is not None and not (isinstance(seed_tasks_path, str) and seed_tasks_path.strip()):
            raise PluginConfigError("AutoEnvScalingGenerator seed_tasks_path must be a directory path or null")
        if not (sources_path or seed_tasks_path):
            raise PluginConfigError("AutoEnvScalingGenerator needs a sources_path or a seed_tasks_path")
        is_adaptive = config.get("adaptive", False)
        if not isinstance(is_adaptive, bool):
            raise PluginConfigError("adaptive must be true or false")
        variant_share = config.get("variant_share", DEFAULT_VARIANT_SHARE)
        if isinstance(variant_share, bool) or not isinstance(variant_share, (int, float)):
            raise PluginConfigError("variant_share must be in (0, 1]")
        if is_adaptive is True and config.get("designer", DEFAULT_DESIGNER) != "agent":
            raise PluginConfigError("AutoEnvScalingGenerator adaptive generation needs designer: agent")
        if "variant_share" in config and is_adaptive is not True:
            raise PluginConfigError("AutoEnvScalingGenerator variant_share needs adaptive: true")
        if seed_tasks_path is not None and is_adaptive is not True:
            raise PluginConfigError("AutoEnvScalingGenerator seed_tasks_path needs adaptive: true")
        # The runs and the repository snapshots of this scenario. The snapshots are a cache: a restart clones again.
        temporary = tempfile.TemporaryDirectory(prefix="reef-autoenvscaling-")
        try:
            designer = task_designer(
                config, environ, scenario=scenario, cache_dir=Path(temporary.name) / "repositories"
            )
            generator_client = HttpGenerator(generator_url)
            band_low = band_bound(config.get("band_low", DEFAULT_BAND_LOW), "band_low")
            band_high = band_bound(config.get("band_high", DEFAULT_BAND_HIGH), "band_high")
            band = PassRateBand(band_low, band_high)
            # The contamination check runs right after the oracle check: it makes no model call and runs no rollout.
            contamination = contamination_check(config)
            review = review_check(config, environ, scenario=scenario)
            # The calibration runs last: its rollouts are the costliest check.
            calibration = calibration_check(config, generator_client, scenario=scenario, band=band)
            return cls(
                scenario=scenario,
                generator_client=generator_client,
                designer=designer,
                sources=load_sources(Path(sources_path)) if sources_path else (),
                state=state,
                temporary=temporary,
                count=int(config.get("count", DEFAULT_COUNT)),
                band=band,
                calibration=calibration,
                max_checks=int(config.get("max_checks", DEFAULT_MAX_CHECKS)),
                task_checks=tuple(check for check in (contamination, review) if check is not None),
                is_adaptive=is_adaptive,
                variant_share=variant_share,
                seeds=seed_tasks(Path(seed_tasks_path).expanduser()) if seed_tasks_path is not None else (),
                designer_concurrency=config.get("designer_concurrency", DEFAULT_DESIGNER_CONCURRENCY),
            )
        except (OSError, ValueError, SandboxUnavailableError) as exc:
            raise PluginConfigError(f"invalid AutoEnvScalingGenerator config: {exc}") from exc

    def save_cursor(self, cursor: GenerationCursor) -> None:
        """Keep ``cursor`` in the state document ``cursor``, replacing the document; without seeds, and none taken,
        the document holds no ``next_seed``."""
        document = asdict(cursor)
        if not self.seeds and cursor.next_seed == 0:
            document.pop("next_seed")
        self.state.write(CURSOR_KEY, json.dumps(document))
        self.cursor = cursor

    def save_parents(self) -> None:
        """Keep the parents in the state document ``adaptive``, replacing the document."""
        self.state.write(PARENTS_KEY, PARENTS.dump_json(self.parents).decode("utf-8"))

    def variants(self) -> list[tuple[ParentTask, SessionSource | None]]:
        """The parents this generation varies, newest first, with their sessions; none unless adaptive.

        At most ``variant_slots``; a parent whose session left the sources file is skipped. It still occupies
        parent capacity until it is dropped as the oldest entry. A seeded parent has no session: it comes with None.
        """
        if not self.is_adaptive:
            return []
        sessions = {source.record_id: source for source in self.sources}
        chosen: list[tuple[ParentTask, SessionSource | None]] = []
        for parent in sorted(self.parents, key=lambda parent: (-parent.generation, parent.name)):
            if len(chosen) >= self.variant_slots:
                break
            source = None if parent.seed_task else sessions.get(parent.source_record_id)
            if parent.varied or (source is None and not parent.seed_task):
                continue
            chosen.append((parent, source))
        return chosen

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        """One generation: the next ``count`` sessions, each rebuilt and admitted; an outage ends it with what ran.

        The sources file says what the tasks are, so the request's description goes unused. A request that
        carries source records is refused: this generator chooses its own sessions. The slots go to variants first,
        then to the seeds not taken yet (:meth:`seed_slot`), then to sessions; without sessions, the generation ends
        when its variants and seeds run out. Up to ``designer_concurrency`` tasks are written at once, started in slot
        order (:meth:`slot_task`); the slots are still taken in order.

        A slot that an outage stopped takes nothing, but a stopped run whose task held the Claude Code token is a
        proposal with stage ``credential``, since the token may have left the sandbox: :meth:`rebuilt` gives the run
        :data:`STOPPED_RUN_SECONDS` to end.

        Raises :class:`DesignerOutageError` when an outage leaves the generation with no task, after it saved the
        report of the attempt (:meth:`save_report`), since no task waits for results: the recipe tries the generation
        again, and a round whose generation runs out of attempts is not complete, so a restart gives it back. An empty
        generation that ends would count as a complete round.
        """
        # The recipe keeps its generation numbers when an upgrade drops this generator's state: never number below
        # them, so a new task never takes the name of a task that is already published.
        self.generation = max(self.cursor.next_generation, request.generation)
        # A generation number is used once, so no attempt meets the task names of an attempt a reload cancelled.
        self.save_cursor(replace(self.cursor, next_generation=self.generation + 1))
        if request.source_records:
            error = "AutoEnvScalingGenerator takes its sessions from its sources file, not from source records"
            self.save_open(request.generation, OpenGeneration(self.generation, (), {}, error))
            raise ValueError(error)
        refused: list[SessionProposal] = []
        pending: dict[str, SessionProposal] = {}
        error = ""
        tasks: list[HarborTask] = []
        slots = self.slots()
        task_slots = {index: slot for index, slot in enumerate(slots) if isinstance(slot, TaskSlot)}
        designer_slots = asyncio.Semaphore(self.designer_concurrency)
        stopped = asyncio.Event()
        writing = {
            index: asyncio.ensure_future(self.slot_task(slot, designer_slots, stopped))
            for index, slot in task_slots.items()
        }
        taken: set[int] = set()
        next_seed = self.cursor.next_seed
        ended_on_outage = False
        try:
            for index, slot in enumerate(slots):
                if not isinstance(slot, TaskSlot):
                    seeded, seed_proposal = self.seed_slot(slot, index)
                    pending[seeded.name] = seed_proposal
                    tasks.append(seeded)
                    next_seed += 1
                    continue
                proposal = slot.proposal
                is_outage = False
                try:
                    # Shielded, so a cancelled generation is cancelled here and not through the slot, whose stopped run
                    # can end with CredentialHeldError instead.
                    task = await asyncio.shield(writing[index])
                except ProposalRefusedError as exc:
                    refused.append(
                        replace(proposal, designer_record_id=exc.record_id, stage=exc.stage, refusal=str(exc))
                    )
                except DesignerOutageError as exc:
                    # An outage must not pass for the Designer's failure: it ends the generation, and the report names
                    # it. So does a task that held the token, which may have left the sandbox.
                    error = f"the Designer could not rebuild {proposal.source_record_id}: {exc}"
                    is_outage = not isinstance(exc, CredentialHeldError)
                    ended_on_outage = is_outage
                    stage = STAGE_OUTAGE if is_outage else STAGE_CREDENTIAL
                    refused.append(replace(proposal, stage=stage, refusal=error))
                else:
                    pending[task.name] = replace(
                        proposal,
                        designer_record_id=str(task.metadata.get("designer_record_id", "")),
                        task_name=task.name,
                    )
                    tasks.append(task)
                taken.add(index)
                # The session is taken; a restart continues with the next one. So is the parent, unless its Designer's
                # run was cancelled or ended on an outage, neither of them the variant's failure: the parent keeps its
                # slot for the next generation. Otherwise each parent gets one variant slot, whatever becomes of the
                # variant.
                if slot.variant is None:
                    self.save_cursor(replace(self.cursor, next_position=proposal.position + 1))
                elif not is_outage:
                    parent_name = slot.variant.parent
                    self.parents = [
                        replace(kept, varied=kept.varied or kept.name == parent_name) for kept in self.parents
                    ]
                    self.save_parents()
                if error:
                    logger.error("AutoEnvScaling generation %d stopped: %s", self.generation, error)
                    break
        finally:
            refused.extend(await self.stop_slots(writing, taken, task_slots))
        open_generation = OpenGeneration(self.generation, tuple(refused), pending, error)
        if ended_on_outage and not tasks:
            # No task waits for results, so the attempt closes now. The recipe's retry saves its open generation under
            # the same name, which would leave this attempt's taken sessions and its outage in no report.
            self.save_report(open_generation, refused, {})
            raise DesignerOutageError(error)
        self.save_open(request.generation, open_generation)
        # The seeds are taken once the open generation holds them, so a restart continues with the next one. An
        # attempt that raised or was cancelled returned no task, so it takes no seed: the retry uses them again.
        if next_seed != self.cursor.next_seed:
            self.save_cursor(replace(self.cursor, next_seed=next_seed))
        return tuple(tasks)

    async def stop_slots(
        self,
        writing: Mapping[int, asyncio.Future[HarborTask]],
        taken: AbstractSet[int],
        task_slots: Mapping[int, TaskSlot],
    ) -> list[SessionProposal]:
        """Stop the slots of ``writing`` that :meth:`generate` did not take: those still being written after an
        outage, or in a cancelled generation. They take nothing. Return the proposal of each stopped slot whose task
        held the Claude Code token, with stage ``credential``: the token may have left the sandbox, so the report
        names it."""
        for running in writing.values():
            running.cancel()
        await asyncio.gather(*writing.values(), return_exceptions=True)
        held_token: list[SessionProposal] = []
        for index, running in writing.items():
            held = None if index in taken or running.cancelled() else running.exception()
            if isinstance(held, CredentialHeldError):
                proposal = task_slots[index].proposal
                refusal = f"the Designer could not rebuild {proposal.source_record_id}: {held}"
                logger.error("AutoEnvScaling generation %d: %s", self.generation, refusal)
                held_token.append(replace(proposal, stage=STAGE_CREDENTIAL, refusal=refusal))
        return held_token

    def slots(self) -> list[TaskSlot | HarborTask]:
        """The generation's slots in order: the variants, then the seeds not taken yet, then sessions from the walk.

        A seed is the seed task itself, which no Designer writes. Sessions take the walk positions from the cursor's
        on, so the slots of a generation that is taken in order take them in order.
        """
        slots: list[TaskSlot | HarborTask] = []
        variants = self.variants()
        next_seed = self.cursor.next_seed
        position = self.cursor.next_position
        for index in range(self.count):
            if index < len(variants):
                parent, source = variants[index]
                variant = TaskVariant(
                    parent=parent.name,
                    parent_dir=self.state.files(parent.files_digest),
                    direction=parent.direction,
                    pass_rate=parent.pass_rate,
                    rollouts=parent.rollouts,
                    seed_task=parent.seed_task,
                )
                proposal = SessionProposal(
                    index,
                    VARIANT_POSITION,
                    parent.source_record_id,
                    parent_task=parent.name,
                    direction=parent.direction,
                    seed_task=parent.seed_task,
                )
                slots.append(TaskSlot(proposal, source, variant))
            elif next_seed < len(self.seeds):
                slots.append(self.seeds[next_seed])
                next_seed += 1
            elif self.sources:
                source = self.sources[position % len(self.sources)]
                slots.append(TaskSlot(SessionProposal(index, position, source.record_id), source))
                position += 1
            else:
                # Without sessions, the generation ends when its variants and seeds run out.
                break
        return slots

    async def slot_task(self, slot: TaskSlot, designer_slots: asyncio.Semaphore, stopped: asyncio.Event) -> HarborTask:
        """The task of ``slot`` (:meth:`rebuilt`), once one of ``designer_slots`` is free.

        The slots start in order. An outage or a cancellation sets ``stopped`` before it frees its slot, so no slot
        starts after it: the slots after it are cancelled before their Designer runs, and ``generate`` takes none of
        them.
        """
        async with designer_slots:
            if stopped.is_set():
                raise asyncio.CancelledError("the generation stopped before this slot started")
            try:
                return await self.rebuilt(
                    slot.source,
                    slot.proposal.index,
                    variant=slot.variant,
                    source_record_id=slot.proposal.source_record_id,
                )
            except (DesignerOutageError, asyncio.CancelledError):
                stopped.set()
                raise

    def seed_slot(self, seed: HarborTask, index: int) -> tuple[HarborTask, SessionProposal]:
        """A seed in slot ``index``: the seed as it is, under the generation's task name, and its proposal.

        No Designer runs. The task's source records are the seed's own, such as the session of a task from an earlier
        run, then the seed's id (:func:`seed_record_id`), so the seed shares a split with each task of that session
        and with its own variants. Its metadata names the seed's directory in ``seed_task`` and drops the
        ``parent_task`` and ``variant`` of a seed that was a variant in an earlier run: they name that run's tasks.
        ``validate`` runs the seed checks on it.
        """
        record_id = seed_record_id(seed)
        metadata = {key: value for key, value in seed.metadata.items() if key not in ("parent_task", "variant")}
        task = replace(
            seed,
            name=f"harbor-{self.generation:05d}-{index:03d}-{TASK_NAME_SUFFIX}",
            metadata={**metadata, "seed_task": seed.name},
            source_agent_record_ids=(
                *(source for source in seed.source_agent_record_ids if source != record_id),
                record_id,
            ),
        )
        return task, SessionProposal(index, VARIANT_POSITION, record_id, task_name=task.name, seed_task=seed.name)

    def save_open(self, generation: int, open_generation: OpenGeneration) -> None:
        """Keep an open generation in the state document ``open/<generation>``, replacing the document."""
        self.state.write(f"{OPEN_PREFIX}{generation:05d}", OPEN_GENERATION.dump_json(open_generation).decode("utf-8"))

    def save_validation(
        self, task_name: str, checks: tuple[CheckResult, ...], stage: str, path: str, *, error: str = ""
    ) -> None:
        """Add what validate found for a task, and an error that stopped it, to the open generation of the task."""
        for key in self.state.keys(OPEN_PREFIX):
            document = self.state.read(key)
            # A document that another call removed since the key was read is a closed generation.
            if document is None:
                continue
            open_generation = OPEN_GENERATION.validate_json(document)
            if task_name in open_generation.pending:
                self.save_open(
                    int(key.removeprefix(OPEN_PREFIX)),
                    replace(
                        open_generation,
                        checks={**open_generation.checks, task_name: checks},
                        stages={**open_generation.stages, task_name: stage},
                        paths={**open_generation.paths, task_name: path} if path else open_generation.paths,
                        error=error or open_generation.error,
                    ),
                )
                return

    async def rebuilt(
        self,
        source: SessionSource | None,
        index: int,
        *,
        variant: TaskVariant | None = None,
        source_record_id: str = "",
    ) -> HarborTask:
        """The Designer's task from one session, or a variant of a parent from it, admitted; its sources are the
        Designer's last recorded call and the session, so a variant shares its parent's split. A Designer with no
        recorded call but a transcript (Claude Code) gives a task whose one source is the session. The state
        keeps a copy of the transcript as saved files, and the task's metadata names the file
        (``designer_transcript``) and the digest of the saved files (``designer_transcript_files``).

        The run has a directory of its own in the temporary directory, which is removed when the run ends.

        A ``source`` of None is a ``variant`` of a seeded parent: ``source_record_id``, the seed's id, takes the
        session's place among the sources, and the task has no repository and so no history step. Its metadata
        names the seed in ``seed_task``, as each variant of a seeded parent does.

        Raises ``ValueError`` for a None ``source`` without a ``variant`` and a ``source_record_id``,
        :class:`ProposalRefusedError` when the session becomes no task, also when the model provider refused the
        Designer's run (stage ``authoring``), and ``DesignerOutageError`` when the Designer could not run. A cancelled
        call stops the run and raises ``CancelledError``, or :class:`CredentialHeldError` when the run ends within
        :data:`STOPPED_RUN_SECONDS` and its task held the token.
        """
        if source is None and (variant is None or not source_record_id):
            raise ValueError("a task without a session is a variant of a seeded parent, with the seed's id")
        record_source = source_record_id if source is None else source.record_id
        checks = GeneratorChecks(
            self.generator_client,
            asyncio.get_running_loop(),
            generation=self.generation,
            index=index,
            source_record_id=record_source,
            checkout_path=None if source is None else source.repository.path,
            max_checks=self.max_checks,
            reviewer=self.tool_reviewer,
            parent=None if variant is None else read_harbor_task(variant.parent_dir),
        )
        tags = {"role": "designer", "generation": str(self.generation), "index": str(index)}
        stop = threading.Event()
        # A cancelled run's thread can still write to the directory; what it leaves goes with ``temporary``.
        with tempfile.TemporaryDirectory(dir=self.temporary.name, prefix="run-", ignore_cleanup_errors=True) as run:
            work_dir = Path(run) / f"{self.generation:05d}-{index:03d}"
            try:
                if source is None:
                    # The check above gave a task without a session a variant.
                    if self.seed_designer is None or variant is None:
                        raise ValueError("a variant of a seeded parent needs a SeedVariantDesigner")
                    designing = asyncio.create_task(
                        asyncio.to_thread(
                            self.seed_designer.vary_seed, work_dir, checks, tags=tags, stop=stop, variant=variant
                        )
                    )
                elif variant is None:
                    designing = asyncio.create_task(
                        asyncio.to_thread(self.designer.design, source, work_dir, checks, tags=tags, stop=stop)
                    )
                else:
                    if self.variant_designer is None:
                        raise ValueError("adaptive generation needs a VariantDesigner")
                    designing = asyncio.create_task(
                        asyncio.to_thread(
                            self.variant_designer.vary, source, work_dir, checks, tags=tags, stop=stop, variant=variant
                        )
                    )
                designed = await asyncio.shield(designing)
            except asyncio.CancelledError:
                # The thread outlives the cancelled await; the stop signal ends the agent's run in it.
                stop.set()
                await stopped_run_end(designing)
                raise
            except SourceError as exc:
                raise ProposalRefusedError(
                    f"the source {record_source} cannot be rebuilt: {exc}", stage=STAGE_SOURCE
                ) from exc
            except ModelRefusedError as exc:
                logger.warning("AutoEnvScaling generation %d: %s", self.generation, exc)
                raise ProposalRefusedError(str(exc), stage=STAGE_AUTHORING) from exc
            finally:
                # A check the agent left running finishes, and deletes its candidate, before the task is written.
                await asyncio.to_thread(checks.close)
            if not designed.record_ids and not designed.transcript:
                raise ProposalRefusedError("the Designer made no model call that Reef recorded", stage=STAGE_AUTHORING)
            record_id = designed.record_ids[-1] if designed.record_ids else ""
            try:
                task = admitted_task(
                    designed.reply,
                    generation=self.generation,
                    index=index,
                    record_id=record_id or record_source,
                    checkout_path=checks.checkout_path,
                    parent=checks.parent,
                )
            except (ValueError, HarborTaskError) as exc:
                raise ProposalRefusedError(
                    f"the Designer's task is refused: {exc}", stage=STAGE_AUTHORING, record_id=record_id
                ) from exc
            lineage = {} if variant is None else {"parent_task": variant.parent, "variant": variant.direction}
            if variant is not None and variant.seed_task:
                lineage["seed_task"] = variant.seed_task
            if record_id:
                return replace(
                    task,
                    source_agent_record_ids=(record_id, record_source),
                    metadata={**task.metadata, "designer_record_id": record_id, **lineage},
                )
            # Reef has no record of this Designer's calls, and the run's directory goes with the run. So the state
            # keeps the transcript: a directory of its own that holds a copy of the file.
            transcript_dir = Path(run) / "transcript"
            transcript_dir.mkdir()
            shutil.copy2(work_dir / designed.transcript, transcript_dir)
            designer = {
                "designer_transcript": Path(designed.transcript).name,
                "designer_transcript_files": self.state.save_files(transcript_dir),
                "designer_harness": CLAUDE_HARNESS,
            }
            return replace(
                task, source_agent_record_ids=(record_source,), metadata={**task.metadata, **designer, **lineage}
            )

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        """The task checks on a written copy, which is removed again; a duplicate or a taken name is invalid.

        A refusing check that finds a defect, or cannot run, makes the task invalid, and the report keeps the two
        apart. An oracle check that cannot run raises: the generator is not usable for the round. So does
        a refusing calibration whose rollout request the generator fails. A seed (a task that names a
        ``seed_task`` and no ``parent_task``) runs ``seed_checks`` in place of ``task_checks``: no review and no
        calibration, which would keep out the seeds outside the band, the parents of the variants.
        """
        try:
            written = await self.generator_client.write_task(task)
        except (DuplicateTaskError, TaskNameConflictError) as exc:
            self.save_validation(task.name, (), STAGE_CHECK, "")
            return TaskValidationResult((f"refused: {exc}",))
        results: list[CheckResult] = []
        errors: tuple[str, ...] = ()
        stage = ""
        is_seed = "seed_task" in task.metadata and "parent_task" not in task.metadata
        try:
            for check in self.seed_checks if is_seed else self.task_checks:
                result = await check.run(task, written)
                results.append(result)
                if not check.is_refusing:
                    continue
                if result.errors:
                    errors = result.errors
                    stage = check.stage
                    break
                if result.could_not_run:
                    errors, stage = (f"the {check.name} check could not run: {result.could_not_run}",), STAGE_UNCHECKED
                    break
        except GeneratorError as exc:
            self.save_validation(
                task.name,
                tuple(results),
                stage,
                str(written.path),
                error=f"the check of {task.name} could not run: {exc}",
            )
            raise
        finally:
            # A copy that was already staged belongs to its writer, which may be running it.
            if written.created:
                await self.generator_client.delete_task(task.name)
        self.save_validation(task.name, tuple(results), stage, str(written.path))
        return TaskValidationResult(errors)

    def keep_parents(
        self, generation: int, outcomes: Mapping[str, TaskOutcome], ran: Mapping[str, HarborTask]
    ) -> None:
        """Keep each training task outside the band as a parent, with its files; the oldest beyond the bound go.

        Only rolled out training tasks reach ``outcomes``: eval tasks and outages never become parents. A task
        whose mean reward is outside [0, 1] has no pass rate to tell a variant, so it becomes no parent either. A
        parent keeps the ``seed_task`` its task names, so its variants need no session.
        The files of each parent are saved in the state before the document ``adaptive`` names their digest. The
        saved files of a dropped parent stay in the state.
        """
        direction_by_place: dict[BandPlace, VariantDirection] = {
            BAND_ABOVE: VARIANT_HARDER,
            BAND_BELOW: VARIANT_SIMPLER,
        }
        known = {parent.name for parent in self.parents}
        with tempfile.TemporaryDirectory(dir=self.temporary.name, prefix="parents-") as written:
            for name, outcome in outcomes.items():
                if outcome.band == BAND_INSIDE or name in known:
                    continue
                if not 0 <= outcome.pass_rate <= 1:
                    logger.warning(
                        "AutoEnvScaling keeps no parent for %s: its mean reward %s is outside [0, 1]",
                        name,
                        outcome.pass_rate,
                    )
                    continue
                self.parents.append(
                    ParentTask(
                        name=name,
                        source_record_id=outcome.source_record_id,
                        generation=generation,
                        pass_rate=outcome.pass_rate,
                        rollouts=len(outcome.rollout_rewards),
                        direction=direction_by_place[outcome.band],
                        files_digest=self.state.save_files(write_harbor_task(ran[name], Path(written))),
                        seed_task=str(ran[name].metadata.get("seed_task", "")),
                    )
                )
        self.parents = self.parents[-MAX_PARENTS:]
        self.save_parents()

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        """Close an open generation: save training pass rates, band measurements and held-out outcomes in its report.

        An eval task gets the stage ``held_out``. The band is only recorded in the report. It does not change the
        recipe's task store. With ``is_adaptive``, each training task outside the band also becomes a parent
        (:meth:`keep_parents`).
        """
        open_key = f"{OPEN_PREFIX}{generation:05d}"
        open_document = self.state.read(open_key)
        if open_document is None:
            logger.info("AutoEnvScaling generation %d of scenario %r is already closed", generation, self.scenario)
            return
        open_generation = OPEN_GENERATION.validate_json(open_document)
        pending = dict(open_generation.pending)
        proposals = list(open_generation.refused)
        outcomes: dict[str, TaskOutcome] = {}
        ran: dict[str, HarborTask] = {}
        for result in results:
            proposal = pending.pop(result.task.name)
            if isinstance(result, HeldOutTask):
                proposals.append(replace(proposal, stage=STAGE_HELD_OUT))
                continue
            if isinstance(result, RejectedTask):
                stage = open_generation.stages.get(result.task.name) or STAGE_RUN
                proposals.append(replace(proposal, stage=stage, refusal=result.reason))
                continue
            if isinstance(result, FailedTask):
                if result.infrastructure_failure:
                    stage = STAGE_OUTAGE
                else:
                    stage = open_generation.stages.get(result.task.name) or STAGE_RUN
                proposals.append(replace(proposal, stage=stage, refusal=result.error))
                continue
            pass_rate = statistics.fmean(result.rollout_rewards)
            band = band_place(pass_rate, self.band.low, self.band.high)
            outcome = TaskOutcome(
                name=result.task.name,
                digest=result.task.digest,
                path=open_generation.paths.get(result.task.name, ""),
                source_record_id=proposal.source_record_id,
                rollout_rewards=result.rollout_rewards,
                pass_rate=pass_rate,
                band=band,
            )
            outcomes[outcome.name] = outcome
            ran[outcome.name] = result.task
            if outcome.band == BAND_INSIDE:
                proposals.append(proposal)
                continue
            proposals.append(
                replace(proposal, stage=STAGE_BAND, refusal=f"outside the solver band: pass rate {pass_rate:.2f}")
            )
        proposals.extend(
            replace(proposal, stage=STAGE_UNREACHED, refusal="the round ended before it ran the task")
            for proposal in pending.values()
        )
        if self.is_adaptive:
            self.keep_parents(open_generation.number, outcomes, ran)
        report_key = self.save_report(open_generation, proposals, outcomes)
        self.state.remove(open_key)
        logger.info(
            "AutoEnvScaling generation %d on scenario %r: %d tasks inside the band of %d that ran, %d sessions; "
            "the report is the state document %s",
            open_generation.number,
            self.scenario,
            sum(outcome.band == BAND_INSIDE for outcome in outcomes.values()),
            len(outcomes),
            len(proposals),
            report_key,
        )

    def save_report(
        self,
        open_generation: OpenGeneration,
        proposals: list[SessionProposal],
        outcomes: Mapping[str, TaskOutcome],
    ) -> str:
        """Write the report of ``open_generation`` to the state document ``report/<number>``, replacing the document,
        and return its key.

        The report holds the generation's error, the band and, with a calibration, its settings. It holds the cursor's
        ``next_position`` and, with seeds, its ``next_seed``. It also holds ``proposals`` in index order and the tasks
        that ran (``outcomes``), each with its check results.
        """
        document = {
            "generation": open_generation.number,
            "error": open_generation.error,
            "band": {"low": self.band.low, "high": self.band.high},
            # A calibration that is off leaves no trace in the report.
            **({} if self.calibration is None else {"calibration": self.calibration.settings()}),
            "next_position": self.cursor.next_position,
            # Without seeds, the report has no seed fields.
            **({"next_seed": self.cursor.next_seed} if self.seeds else {}),
            "proposals": [
                {**proposal_document(proposal), "checks": checks_document(open_generation, proposal.task_name)}
                for proposal in sorted(proposals, key=lambda proposal: proposal.index)
            ],
            "tasks": [
                {**asdict(outcome), "checks": checks_document(open_generation, outcome.name)}
                for outcome in outcomes.values()
            ],
        }
        report_key = f"{REPORT_PREFIX}{open_generation.number:05d}"
        self.state.write(report_key, json.dumps(document, indent=2) + "\n")
        return report_key


async def stopped_run_end(designing: asyncio.Task[DesignedTask]) -> None:
    """Wait up to :data:`STOPPED_RUN_SECONDS` for a stopped Designer's run to end, and raise its
    :class:`CredentialHeldError`: the task's token may have left the sandbox. A run that has not ended by then goes
    unread, as a cancelled await's would."""
    try:
        await asyncio.wait((designing,), timeout=STOPPED_RUN_SECONDS)
    finally:
        designing.cancel()
    held = designing.exception() if designing.done() else None
    if isinstance(held, CredentialHeldError):
        raise held


def proposal_document(proposal: SessionProposal) -> dict[str, object]:
    """A proposal as the report keeps it; a session rebuilt from scratch has no variant fields, and a proposal with
    no seed no ``seed_task``."""
    document = asdict(proposal)
    if not proposal.parent_task:
        document.pop("parent_task")
        document.pop("direction")
    if not proposal.seed_task:
        document.pop("seed_task")
    return document


def checks_document(state: OpenGeneration, task_name: str | None) -> list[dict[str, object]]:
    """Each check's result for a task, as the report keeps it; none for a session that became no task."""
    return [asdict(result) for result in state.checks.get(task_name or "", ())]
