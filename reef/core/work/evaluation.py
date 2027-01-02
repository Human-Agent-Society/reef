"""The messages of the ``evaluations`` queue (``EVALUATIONS_CONTRACT``), and the IDs of its items.

Control adds one ``evaluation_rollout`` item for each rollout of an evaluation, and on ``e2b`` one
``evaluation_task_template`` item for each task. The payload of both kinds is an ``EvaluationRollout``. The rollout
worker ends a rollout item with a ``RolloutResult``, and the template worker ends a template item with a
``TaskTemplateResult``. The ID of each item names its evaluation, task and repeat (``rollout_item_id``,
``template_item_id``, ``item_position``). A rollout whose harness is a tree carries a ``TreeHarnessSpec``, which
checks its timeout and token settings before a worker opens any files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Self

from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import LEGACY_SANDBOX_KEY, calls_no_model
from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE, ROLLOUT_FAILURE_CAUSES
from reef.core.message_fields import (
    BOOLEAN,
    INTEGER,
    NAME,
    NUMBER,
    OBJECT,
    STRING,
    TEXT,
    FieldCodec,
    PatternCodec,
    TextCodec,
    TypeCodec,
    choice,
    listed,
    nullable,
)
from reef.core.messages import (
    DeclarativeMessage,
    EmptyMessage,
    message_field,
    read_text,
    read_text_map,
    stored_object,
)
from reef.core.serving import ServedArtifact
from reef.core.work.harness import token_limits
from reef.core.work.images import PreparedImage, prepared_images_from_json
from reef.core.work.inference import (
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVED_ARTIFACT,
    SERVING_QUEUE,
    ServeArtifactRequest,
)
from reef.core.work.queue import ATTEMPT_DEADLINE, NewWork, QueueContract, WorkItem, WorkKind
from reef.core.work.recipe_rounds import (
    ISOLATED_RECIPE_ROUND_KIND,
    RECIPE_ROUND_KIND,
    RECIPE_ROUNDS_QUEUE,
    RoundTrialResult,
    RoundWork,
)
from reef.protocol.base import JsonValue, MessageError, failure_text, require_text
from reef.protocol.evaluation.scores import RolloutScore
from reef.protocol.samples import FILES_DIGEST_PATTERN

#: The queue of evaluations and their rollouts.
EVALUATIONS_QUEUE = "evaluations"
#: The kind of the item of one rollout.
EVALUATION_ROLLOUT_KIND = "evaluation_rollout"
#: The kind of the item that builds the sandbox templates of one task of an evaluation on e2b.
TASK_TEMPLATE_KIND = "evaluation_task_template"
#: The keys of a template item's result when its builder gave prepared images: their JSON list, and the task digest
#: that the builder made them for. An item without them, such as one of an older Reef, gives no trial an image.
PREPARED_IMAGES_RESULT = "prepared_images"
PREPARED_DIGEST_RESULT = "task_digest"


#: The variable of a tree harness's ``env`` that caps the agent's wall-clock time, in seconds.
AGENT_TIMEOUT_ENV = "REEF_AGENT_TIMEOUT_SECONDS"
#: The variable of a tree harness's ``env`` that scales the ``[agent].timeout_sec`` of each task's ``task.toml``.
AGENT_TIMEOUT_MULTIPLIER_ENV = "REEF_AGENT_TIMEOUT_MULTIPLIER"


def agent_timeout_seconds(env: Mapping[str, str]) -> float | None:
    """Return the positive finite wall-clock timeout in seconds from ``AGENT_TIMEOUT_ENV`` in ``env``, or None when
    unset. Raise ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_ENV)
    if raw is None:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}")
    return seconds


def agent_timeout_multiplier(env: Mapping[str, str]) -> float | None:
    """Return the positive finite factor from ``AGENT_TIMEOUT_MULTIPLIER_ENV`` in ``env``, or None when unset. Raise
    ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_MULTIPLIER_ENV)
    if raw is None:
        return None
    try:
        factor = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}") from exc
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}")
    return factor


@dataclass(frozen=True)
class TreeHarnessSpec:
    """A harness tree that a rollout runs, read from an artifact item.

    Values: ``adapter`` is the name of an adapter, ``api`` the API dialect of the model calls, and ``files`` maps
    each path of the tree to its text. ``env`` maps the name of each variable that the agent's commands get to its
    value; its token limits, when it sets them, are positive integers (``token_limits``), and
    ``REEF_AGENT_TIMEOUT_SECONDS``, when set, is a positive finite number of seconds (``agent_timeout_seconds``), and
    ``REEF_AGENT_TIMEOUT_MULTIPLIER``, when set, a positive finite factor (``agent_timeout_multiplier``).
    Purpose: control reads it once when it accepts an evaluation, so that each rollout runs the same tree; a worker
    runs it.
    """

    adapter: str
    api: str
    files: Mapping[str, str]
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_text(self.adapter, "adapter")
        require_text(self.api, "api")
        if not isinstance(self.files, Mapping) or not all(
            isinstance(path, str) and isinstance(text, str) for path, text in self.files.items()
        ):
            raise TypeError("files is a mapping of paths to text")
        if not isinstance(self.env, Mapping) or not all(
            isinstance(name, str) and name and isinstance(value, str) for name, value in self.env.items()
        ):
            raise TypeError("env maps non-empty variable names to text")
        token_limits(self.env)
        agent_timeout_seconds(self.env)
        agent_timeout_multiplier(self.env)

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {"adapter": self.adapter, "api": self.api, "files": dict(self.files)}
        if self.env:
            value["env"] = dict(self.env)
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        """The tree harness of the JSON object that ``to_json`` gave. Raise ``MessageError`` for another value."""
        try:
            # A rollout stored before a tree harness had an env has none.
            env = read_text_map(value, "env") if "env" in value else {}
            return cls(read_text(value, "adapter"), read_text(value, "api"), read_text_map(value, "files"), env)
        except (TypeError, ValueError) as error:
            raise MessageError(f"tree: {error}") from error


class TreeCodec(TypeCodec[TreeHarnessSpec]):
    """A harness tree. A producer can pass a subclass that runs the tree; a message holds only its inputs."""

    def decode(self, value: object) -> TreeHarnessSpec:
        return TreeHarnessSpec.from_json(stored_object(value, "it"))

    def write(self, value: TreeHarnessSpec) -> JsonValue:
        return value.to_json()

    def settle(self, value: TreeHarnessSpec) -> TreeHarnessSpec:
        if type(value) is TreeHarnessSpec:
            return value
        return TreeHarnessSpec(value.adapter, value.api, value.files, value.env)


class PolicyModelCodec(TypeCodec[PolicyModel]):
    """The model of a candidate: an object with a non-empty ``name`` and an ``adapter`` that is text or null."""

    def decode(self, value: object) -> PolicyModel:
        return PolicyModel.from_json(value)

    def write(self, value: PolicyModel) -> JsonValue:
        return value.to_json()


class RolloutScoreCodec(TypeCodec[RolloutScore]):
    """The score of a rollout, as ``RolloutScore`` stores it: a number, or the text of a score without one."""

    def decode(self, value: object) -> RolloutScore:
        return RolloutScore.from_json(value)

    def write(self, value: RolloutScore) -> JsonValue:
        return value.to_json()


SCORE = RolloutScoreCodec(RolloutScore, "number or string")


class EvaluationRollout(DeclarativeMessage, retired=(LEGACY_SANDBOX_KEY,)):
    """The payload of an ``evaluation_rollout`` item, and of the ``evaluation_task_template`` item of its task: one
    rollout of an evaluation.

    Exactly one of ``agent`` and ``tree`` is not null, and both keys are always present. A rollout without a candidate
    has a null ``artifact_id``, a null ``component`` and an empty ``selection``. Either it calls no model: ``model`` is
    null and ``agent`` calls none (``calls_no_model``). Or it calls the model that the scenario serves, and then
    ``model`` and ``served`` are not null. An item that an older Reef
    queued has no ``log_probs``, ``owner``, ``requires_prepared_templates`` or ``task_digest``.

    Purpose: control makes it in ``ArtifactEvaluations.accept`` when it adds the rollout and template items of an
    evaluation; the evaluation service's workers and control read it from an item (``rollout_of``).
    """

    scenario: str = message_field("scenario", NAME, "the non-empty name of the scenario of the evaluation.")
    evaluation_id: str = message_field("evaluation_id", NAME, "the non-empty ID of the evaluation.")
    artifact_id: str | None = message_field(
        "artifact_id", nullable(NAME), "the non-empty ID of the candidate artifact that the rollout evaluates."
    )
    component: str | None = message_field(
        "component",
        nullable(NAME),
        "the non-empty name of the component of the scenario's artifacts that the candidate is.",
    )
    task_index: int = message_field(
        "task_index", INTEGER, "the position of the task in the evaluation's task list, from 0."
    )
    task_name: str = message_field("task_name", NAME, "the non-empty name of the task.")
    repeat: int = message_field(
        "repeat",
        INTEGER,
        "the number of this rollout among the rollouts of its task, from 0; 0 in a template item.",
    )
    model: PolicyModel | None = message_field(
        "model",
        nullable(PolicyModelCodec(PolicyModel, "object")),
        "the model that inference serves for the candidate (``PolicyModel``): ``name`` (non-empty string) and "
        "``adapter`` (a non-empty string, the location of a LoRA adapter, or null).",
    )
    agent: Mapping[str, object] | None = message_field(
        "agent", nullable(OBJECT), "the Harbor agent configuration; null when ``tree`` is the harness."
    )
    sandbox: str = message_field(
        "sandbox",
        NAME,
        "the non-empty Harbor environment type of the task's sandbox, such as ``docker`` or ``e2b``. A rollout that "
        "an older Reef queued holds it as ``environment``.",
    )
    selection: Mapping[str, JsonValue] = message_field(
        "selection",
        OBJECT,
        "the artifact selection that serves the candidate: each component name mapped to an artifact ID (a string).",
    )
    tree: TreeHarnessSpec | None = message_field(
        "tree",
        nullable(TreeCodec(TreeHarnessSpec, "object")),
        "the harness tree (``TreeHarnessSpec``); null when ``agent`` is the harness. Its keys are ``adapter`` and "
        "``api`` (non-empty strings), ``files`` (an object of path to text) and ``env`` (an object of variable name "
        "to text, left out when empty; missing reads as ``{}``).",
        default=None,
        key_required=True,
    )
    log_probs: bool = message_field(
        "log_probs",
        BOOLEAN,
        "whether the model calls ask for log probabilities. Missing reads as false.",
        default=False,
    )
    owner: str | None = message_field(
        "owner",
        nullable(TEXT),
        "for task templates and Harbor packages, the owner that the scenario record stored at admission. Null when "
        "absent or not needed. Older package work can omit it.",
        default=None,
    )
    requires_prepared_templates: bool = message_field(
        "requires_prepared_templates",
        BOOLEAN,
        "whether the rollout runs a trial only from its task's prepared templates; true only on ``e2b``. Missing "
        "reads as false.",
        default=False,
    )
    serving_config: Mapping[str, JsonValue] | None = message_field(
        "serving_config",
        OBJECT,
        "the serving fields at admission. An empty object selects deployment defaults. Older items omit it and use "
        "the current serving request.",
        default=None,
        omit_default=True,
    )
    served: ServedArtifact | None = message_field(
        "served",
        SERVED_ARTIFACT,
        "for a rollout of a harness artifact, or of the model that the scenario serves, the route of the model that "
        "the scenario served at admission: ``artifact_id``, ``url`` and ``model_name``, three non-empty strings. The "
        "agent's calls go to it, and no candidate starts. Left out for a rollout of a model artifact.",
        default=None,
        omit_default=True,
    )
    task_digest: str | None = message_field(
        "task_digest",
        nullable(PatternCodec(FILES_DIGEST_PATTERN, "a files digest")),
        "the lowercase hex SHA-256 of the accepted task's files. Left out when null, for work that pins no task "
        "files.",
        default=None,
        omit_default=True,
    )

    def check_values(self) -> None:
        has_candidate = self.artifact_id is not None or self.component is not None or bool(self.selection)
        if self.served is not None and has_candidate and self.tree is None:
            raise MessageError(
                "served is the ServedArtifact that a rollout of a harness tree or of no candidate calls", key="served"
            )
        if self.model is None:
            if has_candidate or self.served is not None:
                raise MessageError("a rollout without a model has no candidate artifact and no served model")
            if not calls_no_model(self.agent):
                raise MessageError("a rollout without a model runs an agent that calls no model", key="agent")
        elif (self.served is None or has_candidate) and (self.artifact_id is None or self.component is None):
            raise MessageError("a rollout of a candidate names its artifact_id and its component")
        if (self.agent is None) == (self.tree is None):
            raise MessageError("a rollout's harness is exactly one of agent and tree")
        if self.requires_prepared_templates and self.sandbox != "e2b":
            raise MessageError("only a rollout on e2b requires prepared templates", key="requires_prepared_templates")

    @property
    def dedicated(self) -> bool:
        """Whether this evaluation owns the server that its rollouts use. An evaluation that calls the model that the
        scenario serves (``served``) owns none."""
        return (
            self.served is None
            and self.serving_config is not None
            and self.serving_config.get("dedicated_evaluation") is True
        )

    def item_id(self) -> str:
        return rollout_item_id(self.evaluation_id, self.task_index, self.repeat)

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if "sandbox" not in value and LEGACY_SANDBOX_KEY in value:
            value = {**value, "sandbox": value[LEGACY_SANDBOX_KEY]}
        return super().from_json(value)


def rollout_item_id(evaluation_id: str, task_index: int, repeat: int) -> str:
    """The ID of the item of rollout ``repeat`` of task ``task_index`` of an evaluation."""
    return f"{EVALUATION_ROLLOUT_KIND}:{evaluation_id}:{task_index:05d}:{repeat:05d}"


PREPARATION_PREFIX = "serve_evaluation:"


def preparation_id(evaluation_id: str) -> str:
    """The serving item that control waits for before admitting this evaluation's rollouts."""
    return PREPARATION_PREFIX + evaluation_id


def candidate_work(rollout: EvaluationRollout, attempt: int | None = None) -> NewWork:
    """Prepare a dedicated evaluation once, or serve one rollout attempt for shared and legacy evaluations."""
    if attempt is None and not rollout.dedicated:
        raise ValueError("only a dedicated evaluation can prepare its own server")
    if rollout.component is None:
        raise ValueError("a rollout without a model has no candidate to serve")
    item_id = (
        preparation_id(rollout.evaluation_id) if attempt is None else candidate_item_id(rollout.item_id(), attempt)
    )
    candidate = ServeArtifactRequest(
        ArtifactSelection.from_dict(rollout.selection),
        rollout.component,
        rollout.serving_config,
        rollout_seed=rollout.to_json() if attempt is None else None,
        evaluation_id=rollout.evaluation_id,
    )
    serial_key = (
        f"serve_evaluation:{rollout.scenario}:{rollout.evaluation_id}"
        if rollout.dedicated
        else f"{SERVE_ARTIFACT_KIND}:{rollout.scenario}:{rollout.artifact_id}"
    )
    return SERVE_ARTIFACT_KIND_CONTRACT.new_work(
        SERVING_QUEUE, item_id, rollout.scenario, SERVE_ARTIFACT_KIND, candidate, serial_key=serial_key
    )


def candidate_item_id(rollout_id: str, attempt: int) -> str:
    """Keep the attempt out of the payload so that rollouts can share a successful candidate start."""
    return f"{SERVE_ARTIFACT_KIND}:{rollout_id}:{attempt}"


def candidate_rollout(item_id: str) -> tuple[str, int] | None:
    """Return the requesting rollout and attempt. Older serve items have random IDs with no rollout."""
    if not item_id.startswith(f"{SERVE_ARTIFACT_KIND}:{EVALUATION_ROLLOUT_KIND}:"):
        return None
    rollout_id, attempt = item_id.removeprefix(f"{SERVE_ARTIFACT_KIND}:").rsplit(":", 1)
    return rollout_id, int(attempt)


def template_item_id(evaluation_id: str, task_index: int) -> str:
    """The ID of the template item of task ``task_index`` of an evaluation."""
    return f"{TASK_TEMPLATE_KIND}:{evaluation_id}:{task_index:05d}"


def item_position(item_id: str) -> tuple[str, int, int]:
    """The evaluation ID, the task index and the repeat that ``item_id`` names: the ID of a rollout item
    (``rollout_item_id``) or of a template item (``template_item_id``), whose repeat is 0.

    The ID repeats these keys of the item's payload, so a read of items without their payload gets them too. Raise
    ``ValueError`` for an ID of another form."""
    kind, rest = item_id.split(":", 1)
    if kind == EVALUATION_ROLLOUT_KIND:
        evaluation_id, task_index, repeat = rest.rsplit(":", 2)
        return evaluation_id, int(task_index), int(repeat)
    if kind == TASK_TEMPLATE_KIND:
        evaluation_id, task_index = rest.rsplit(":", 1)
        return evaluation_id, int(task_index), 0
    raise ValueError(f"{item_id!r} is not the ID of an item of the evaluations queue")


class RolloutResult(DeclarativeMessage):
    """The result of a finished ``evaluation_rollout`` item: the score of the rollout.

    A result that an older Reef stored has no ``rewards``, no ``error``, no ``trial_exception`` and no
    ``truncated_calls``. If ``truncated_calls`` is None, ``trial_exception`` is None too.

    Purpose: the evaluation service's ``EvaluationRolloutWorker`` stores it; control reads the score to end the
    evaluation and counts ``trial_exception`` and ``truncated_calls`` beside it, the rollout routes show the keys as
    they are stored, and the trajectories of the rollout carry ``extra_instructions``.
    """

    score: RolloutScore = message_field(
        "score",
        SCORE,
        'the rollout\'s score, a finite number, or ``"failed"`` when the rollout ran and gave no score '
        "(``RolloutScore``).",
    )
    rewards: Mapping[str, JsonValue] | None = message_field(
        "rewards",
        nullable(OBJECT),
        "the rewards of the task's verifier (``verifier_rewards``), reward name to number, at most "
        "``MAX_VERIFIER_REWARDS``; null when the verifier wrote none. A reader checks that it is an object, but not "
        "its values: nothing scores with them. Missing reads as null.",
        default=None,
    )
    error: str | None = message_field(
        "error",
        nullable(STRING),
        'why a ``"failed"`` score has no value; null for a scored rollout. Missing reads as null.',
        default=None,
    )
    trial_exception: str | None = message_field(
        "trial_exception",
        nullable(STRING),
        "the class name of the error that ended the trial, as Harbor recorded it, such as ``AgentTimeoutError`` for a "
        "scored rollout whose agent ran out of the task's time; null for a trial with no error and for a trial with "
        "no result file. Missing reads as null.",
        default=None,
    )
    truncated_calls: int | None = message_field(
        "truncated_calls",
        nullable(INTEGER),
        "the agent calls of the attempt whose reply a token limit cut short (``TRUNCATED_FINISH_REASONS``), among the "
        "calls of the attempt that the worker gave to the store: those that the attempt's ``agent_calls`` counts. "
        "Missing reads as null: the result is older than these two keys, so how its trial ended is unknown, and its "
        'null ``trial_exception`` does not mean "no error".',
        default=None,
    )
    extra_instructions: tuple[str, ...] = message_field(
        "extra_instructions",
        listed(TEXT),
        "the texts that the rollout added after the task's instruction, in the order the agent received them "
        "(``TaskRollout.extra_instructions``). Present only when the rollout added one. Missing reads as an empty "
        "list.",
        default=(),
        omit_default=True,
    )

    def check_values(self) -> None:
        if self.truncated_calls is None and self.trial_exception is not None:
            raise MessageError("a result with a trial_exception has truncated_calls", key="truncated_calls")


class PreparedImagesCodec(FieldCodec[tuple[PreparedImage, ...]]):
    """The prepared images of one task, of which no two have the same directory and source image."""

    json_type = "list of object"

    def read(self, value: object, key: str) -> tuple[PreparedImage, ...]:
        try:
            return prepared_images_from_json(value)
        except ValueError as error:
            raise MessageError(f"{key}: {error}", key=key) from error

    def write(self, value: tuple[PreparedImage, ...]) -> JsonValue:
        return [dict[str, JsonValue](image.to_json()) for image in value]

    def check(self, value: object, key: str) -> None:
        if not isinstance(value, tuple) or not all(isinstance(image, PreparedImage) for image in value):
            raise MessageError(f"{key} is a tuple of PreparedImage values", key=key)
        if len({(image.directory, image.source_image) for image in value}) != len(value):
            raise MessageError("two prepared images of a task have the same directory and source image", key=key)


class TaskTemplateResult(DeclarativeMessage):
    """The result of a finished ``evaluation_task_template`` item: the prepared images that its builder gave, if any.

    The object is ``{}`` when the builder gave no images, as for an item that an older Reef finished.
    ``task_digest`` is present exactly when ``prepared_images`` is.

    Purpose: the evaluation service's ``TaskTemplateWorker`` stores it; a rollout of the task starts its images
    (``prepared_task_images``). Control reads only the item's state and error.
    """

    prepared_images: tuple[PreparedImage, ...] | None = message_field(
        PREPARED_IMAGES_RESULT,
        PreparedImagesCodec(),
        "the images that the trials of the task can start (``PreparedImage``), each with the keys ``directory``, "
        "``source_image``, ``image``, ``template_id``, ``start`` and ``ready``. No two of them have the same "
        "``directory`` and ``source_image``. Left out when null, when the builder gave none.",
        default=None,
        omit_default=True,
    )
    task_digest: str | None = message_field(
        PREPARED_DIGEST_RESULT,
        nullable(TEXT),
        "the non-empty task digest that the builder made the images for; null when the task resolver gave no digest. "
        "Missing reads as null.",
        default=None,
    )

    def check_values(self) -> None:
        if self.prepared_images is None and self.task_digest is not None:
            raise MessageError("a template result without prepared images has no task digest", key="task_digest")

    def to_json(self) -> dict[str, JsonValue]:
        return {} if self.prepared_images is None else super().to_json()

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        # Without images, nothing reads the digest.
        return super().from_json(value) if PREPARED_IMAGES_RESULT in value else cls()


#: The metadata of a rollout item that records the ended outcome of each attempt: the 1-based attempt number, as a
#: decimal string, to a ``RolloutAttempt`` JSON object. Workers write it in the same change that fails or gives back an
#: attempt, and control archives the current attempt into it before retrying or resuming a final rollout.
ATTEMPTS_METADATA = "attempts"
#: The longest error string kept on one ``RolloutAttempt`` entry so rollout metadata stays compact across retries.
MAX_ATTEMPT_ERROR_LENGTH = 1000
#: The ended outcomes that a recorded ``RolloutAttempt`` can have.
RolloutAttemptOutcome = Literal[
    "finished",
    "failed",
    "deferred",
    "handed_back",
    "stopped",
    "lease_expired",
    "cancelled",
]
ROLLOUT_ATTEMPT_OUTCOMES: tuple[RolloutAttemptOutcome, ...] = (
    "finished",
    "failed",
    "deferred",
    "handed_back",
    "stopped",
    "lease_expired",
    "cancelled",
)


class FailureCauseCodec(TextCodec):
    """A name of ``ROLLOUT_FAILURE_CAUSES``. It reads a cause that another release named as ``OTHER_FAILURE_CAUSE``."""

    def read(self, value: object, key: str) -> str:
        cause = super().read(value, key)
        return cause if cause in ROLLOUT_FAILURE_CAUSES else OTHER_FAILURE_CAUSE

    def check(self, value: object, key: str) -> None:
        if value not in ROLLOUT_FAILURE_CAUSES:
            raise MessageError(f"{key} must be one of {ROLLOUT_FAILURE_CAUSES}, not {value!r}", key=key)


class RolloutAttempt(DeclarativeMessage):
    """The ended outcome of one attempt of an ``evaluation_rollout`` item.

    A finished attempt has a numeric score and no error. A failed one has no score or a failed score, and only it has
    a cause. Any other outcome has neither a score nor a ``trial_exception``.

    Purpose: the evaluation worker writes it in ``ATTEMPTS_METADATA`` on failure, deferral, stop or hand-back; control
    archives a final attempt into ``ATTEMPTS_METADATA`` before retrying or resuming it; and ``EvaluationReads`` reads
    it to render per-attempt rollout history.
    """

    outcome: RolloutAttemptOutcome = message_field(
        "outcome",
        choice(ROLLOUT_ATTEMPT_OUTCOMES),
        "one of ``finished``, ``failed``, ``deferred``, ``handed_back``, ``stopped``, ``lease_expired`` or "
        "``cancelled``.",
    )
    error: str | None = message_field(
        "error",
        nullable(NAME),
        "non-empty reason for a non-finished attempt; omitted when null.",
        default=None,
        omit_default=True,
    )
    cause: str | None = message_field(
        "cause",
        nullable(FailureCauseCodec()),
        "failure cause name from ``ROLLOUT_FAILURE_CAUSES`` for a failed attempt; omitted when null.",
        default=None,
        omit_default=True,
    )
    score: RolloutScore | None = message_field(
        "score",
        nullable(SCORE),
        'finite score for a finished attempt, or ``"failed"`` for a trial that finished with a failed score; '
        "omitted when null.",
        default=None,
        omit_default=True,
    )
    trial_exception: str | None = message_field(
        "trial_exception",
        nullable(NAME),
        "Harbor exception class name when the trial ended with one; omitted when null.",
        default=None,
        omit_default=True,
    )
    started_at: float | None = message_field(
        "started_at",
        nullable(NUMBER),
        "finite Unix timestamp in seconds when the attempt was taken; omitted when null.",
        default=None,
        omit_default=True,
    )
    ended_at: float | None = message_field(
        "ended_at",
        nullable(NUMBER),
        "finite Unix timestamp in seconds when the attempt ended; omitted when null.",
        default=None,
        omit_default=True,
    )

    def check_values(self) -> None:
        if self.outcome == "finished":
            if self.error is not None:
                raise MessageError("a finished attempt has no error", key="error")
            if self.score is None or self.score.is_failed:
                raise MessageError("a finished attempt has a numeric score", key="score")
        elif self.score is not None and not (self.outcome == "failed" and self.score.is_failed):
            raise MessageError(f"a {self.outcome} attempt has no numeric score", key="score")
        if self.cause is not None and self.outcome != "failed":
            raise MessageError("only a failed attempt has a failure cause", key="cause")
        if self.trial_exception is not None and self.outcome not in ("finished", "failed"):
            raise MessageError(f"a {self.outcome} attempt has no trial_exception", key="trial_exception")


#: The metadata of a rollout item that counts the agent calls of each attempt: the attempt, as a decimal string, to the
#: number of agent calls that its worker captured (``RolloutCalls``). The worker writes it before the attempt ends; the
#: calls can still be on their way to the data store then (``agent_calls_kept``).
AGENT_CALLS_METADATA = "agent_calls"
#: The metadata of a rollout item that names why its last failed attempt with a known cause has no score:
#: ``{"attempt": the attempt, from 1, "cause": a name of ROLLOUT_FAILURE_CAUSES}``. The change that fails the attempt
#: sets it (``failed_attempt``), also when the queue lets the rollout run again, so no other end of the attempt, such
#: as an expired lease, sets it. A failed rollout whose last attempt is not ``attempt``, or that Control ended because
#: the queue lost a rollout of its evaluation, has the cause ``OTHER_FAILURE_CAUSE`` (``reef.core.evaluation``).
FAILURE_CAUSE_METADATA = "failure_cause"
#: The metadata of a final rollout item that runs again once ``max_concurrent_rollouts`` lets it: a retry or a
#: resume chose it, or the worker parked it for want of capacity (``CAPACITY_WAIT_ERROR``).
RETRY_WAIT_METADATA = "waits_for_retry"
#: The error of a rollout item that the worker parked because a service that it needs had no capacity: the item is
#: final and waits (``RETRY_WAIT_METADATA``) until its ``available_at``, and control queues it again from then.
CAPACITY_WAIT_ERROR = "waiting for capacity"
#: The metadata of the first rollout item and of each rollout item that a retry of a failure stop ran again: the
#: number of rollouts that the stop left unstarted, which wait for a resume.
RETRY_STOP_METADATA = "retry_stopped"
#: True on rollout items of an evaluation after an explicit resume overrode a decided early stop.
DECIDED_STOP_BYPASS_METADATA = "decided_stop_bypassed"
#: The attempt of a rollout that failed for a ``stop_run`` cause (``CAUSE_ACTIONS``) and that an explicit retry or resume
#: left in place. That attempt stops the evaluation no more; a later attempt of the rollout can.
STOP_RUN_ACCEPTED_METADATA = "stop_run_accepted_attempt"
#: Why control ended a rollout item that had not ended on its own: ``{reason, error}``. ``reason`` is a name of
#: ``EVALUATION_STOP_REASONS``, and ``error`` the item error of the same change. A later failure gives the item another
#: error, so the record counts only while the two errors are equal.
STOP_REASON_METADATA = "stop_reason"
#: The stop reason that left unstarted rollouts waiting for a resume after a retry (``RETRY_STOP_METADATA``).
RETRY_STOP_REASON_METADATA = "retry_stop_reason"
#: The metadata key of the number of attempts that the worker handed back at the sandbox service's request
#: (``sandbox_requeue_metadata``). Each later attempt gives it to the handoff.
SANDBOX_REQUEUE_COUNT_METADATA = "sandbox_requeue_count"
#: The provider's stop record for the attempt, saved under the rollout lease.
SANDBOX_STOP_RECORD_METADATA = "sandbox_stop_record"
#: The rollout items of the evaluations queue.
EVALUATION_ROLLOUT_KIND_CONTRACT = WorkKind(
    EVALUATION_ROLLOUT_KIND,
    "Run one rollout of an evaluation: run one task once with the candidate's model and the evaluation's harness, "
    "and store its score.",
    EvaluationRollout,
    RolloutResult,
    EmptyMessage,
)
#: The template items of the evaluations queue: one for each task of an evaluation on e2b.
TASK_TEMPLATE_KIND_CONTRACT = WorkKind(
    TASK_TEMPLATE_KIND,
    "Build the e2b sandbox templates of one task of an evaluation before its rollouts run; the payload is the task's "
    "first rollout.",
    EvaluationRollout,
    TaskTemplateResult,
    EmptyMessage,
)
#: The protocol of the evaluations queue.
EVALUATIONS_CONTRACT = QueueContract(
    EVALUATIONS_QUEUE,
    "The rollouts of the artifact evaluations that control accepted, and on e2b the template builds of their tasks.",
    producers=("control",),
    consumers=("evaluation",),
    kinds=(EVALUATION_ROLLOUT_KIND_CONTRACT, TASK_TEMPLATE_KIND_CONTRACT),
    metadata={
        RETRY_WAIT_METADATA: "true on a final rollout item that runs again once max_concurrent_rollouts lets it, "
        "else false or missing. Control writes it for a retry or a resume; the evaluation worker writes it when it "
        "parks a rollout that found no capacity, whose error is then 'waiting for capacity' and which waits until "
        "its available_at. Control reads it.",
        RETRY_STOP_METADATA: "on the first rollout item and each rollout item that a retry of a failure stop ran "
        "again, the number of rollouts that the stop left unstarted, which wait for a resume; false or missing "
        "otherwise. Control writes it, reads it, and sets it to false on a resume.",
        DECIDED_STOP_BYPASS_METADATA: "true on the first rollout item and each resumed rollout item after an "
        "explicit resume overrode a decided early stop, else false or missing. Control writes and reads it.",
        STOP_REASON_METADATA: "{reason, error}: why control cancelled the item or ended its wait, a stop reason of "
        "its evaluation, and the item error of that change. The record counts only while the item has that error. "
        "Control writes and reads it.",
        STOP_RUN_ACCEPTED_METADATA: "the attempt, from 1, of a rollout whose failure stops the evaluation, when a "
        "retry or a resume left that failure in place, else missing. That attempt does not stop the evaluation again. "
        "Control writes and reads it.",
        RETRY_STOP_REASON_METADATA: "on the first rollout item and each rollout item that a retry of a decided "
        "stop ran again, the stop reason that left unstarted rollouts waiting for a resume; false or missing "
        "otherwise (defaults to failure_stop when RETRY_STOP_METADATA is set). Control writes it, reads it, and "
        "sets it to false on a resume.",
        FAILURE_CAUSE_METADATA: "{attempt, cause}: the last attempt, from 1, that failed with a known cause, and the "
        "cause, a name of ROLLOUT_FAILURE_CAUSES; the evaluation worker sets it in the change that fails the "
        "attempt, and control reads it for a failed rollout whose last attempt is that attempt and that control did "
        "not end for lost rollouts.",
        AGENT_CALLS_METADATA: "an object of each attempt, as a decimal string, to the number of agent calls that "
        "it captured; the evaluation worker writes it before the attempt ends, and readers of the kept calls "
        "check them against it (agent_calls_kept).",
        ATTEMPTS_METADATA: "an object of each ended attempt, as a decimal string from 1, to its RolloutAttempt JSON "
        "object ({outcome, error, cause, score, trial_exception, started_at, ended_at}); the evaluation worker writes "
        "it when an attempt fails or is given back, control archives a final attempt before retrying or resuming it, "
        "and evaluation reads expose per-attempt outcomes.",
        SANDBOX_REQUEUE_COUNT_METADATA: "number of times the worker requeued this rollout at the sandbox "
        "provider's request without consuming a retry. Defaults to 0.",
        SANDBOX_STOP_RECORD_METADATA: "provider record used to stop the attempt's sandboxes and confirm "
        "they are gone before the rollout runs again. Null or absent when no stop is pending.",
        ATTEMPT_DEADLINE: "on a template item, {attempt, at, waits_for}: the Unix time at which its attempt fails when the "
        "templates are not ready, the number of that attempt among those that count, from 1, and, once its builder "
        "said that the templates are pending, the builder's reason. The evaluation "
        "worker writes it at the first check of the attempt and reads it at each later one; a retry removes it.",
    },
)


def sandbox_requeue_count(item: WorkItem) -> int:
    """Return the number of provider-requested requeues, or zero if the count is missing or invalid."""
    count = item.metadata.get(SANDBOX_REQUEUE_COUNT_METADATA, 0)
    return count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else 0


def sandbox_requeue_metadata(item: WorkItem) -> dict[str, JsonValue]:
    """The metadata that the hand-back of ``item`` sets once the sandboxes of its attempt are shown gone: no stop
    record, and one more requeue (``ItemHandedBackError``)."""
    return {SANDBOX_STOP_RECORD_METADATA: None, SANDBOX_REQUEUE_COUNT_METADATA: sandbox_requeue_count(item) + 1}


def agent_calls_kept(item: WorkItem, kept: Mapping[int, int]) -> bool:
    """Whether the data store keeps every agent call of the final rollout item ``item``: for each attempt that its
    ``AGENT_CALLS_METADATA`` counts, ``kept`` maps the attempt to at least that many kept agent calls.

    An attempt without a count captured no call, or its worker stopped before it wrote the count, or an older Reef
    ran it and kept its calls before it ended the attempt. None of them sends a call later, so it counts as complete.
    A count that is not an integer of at least 0 is no count.
    """
    counts = item.metadata.get(AGENT_CALLS_METADATA)
    if not isinstance(counts, Mapping):
        return True
    for attempt, count in counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or not str(attempt).isdecimal():
            continue
        if kept.get(int(attempt), 0) < count:
            return False
    return True


def compact_attempt_error(error: str | None) -> str | None:
    """Sanitize, trim and bound ``error`` for ``ATTEMPTS_METADATA``; return None for empty or missing text."""
    if error is None:
        return None
    trimmed = failure_text(error, default="")
    if not trimmed:
        return None
    if len(trimmed) <= MAX_ATTEMPT_ERROR_LENGTH:
        return trimmed
    return trimmed[: MAX_ATTEMPT_ERROR_LENGTH - 3].rstrip() + "..."


def parse_rollout_attempts(value: object, *, max_attempt: int | None = None) -> dict[int, RolloutAttempt]:
    """Validate and parse an ``ATTEMPTS_METADATA`` mapping strictly, raising ``ValueError`` on invalid entries."""
    if not isinstance(value, Mapping):
        raise ValueError("attempts must be a JSON object")
    parsed: dict[int, RolloutAttempt] = {}
    for key, entry in value.items():
        if not isinstance(key, str) or not key.isdecimal():
            raise ValueError("attempt keys must be decimal strings from 1")
        number = int(key)
        if number < 1 or str(number) != key:
            raise ValueError("attempt keys must be canonical decimal strings from 1")
        if max_attempt is not None and number > max_attempt:
            raise ValueError("attempt records must refer to an existing attempt")
        if not isinstance(entry, Mapping):
            raise ValueError("each attempt record must be a JSON object")
        try:
            parsed[number] = RolloutAttempt.from_json(entry)
        except MessageError as refused:
            raise ValueError(f"attempt {number}: {refused}") from refused
    return parsed


def rollout_attempts(item: WorkItem) -> dict[int, RolloutAttempt]:
    """The valid ``RolloutAttempt`` entries stored in ``item.metadata[ATTEMPTS_METADATA]``, keyed by attempt number.

    Malformed or non-matching entries are skipped so older or partially written items stay readable.
    """
    stored = item.metadata.get(ATTEMPTS_METADATA)
    if not isinstance(stored, Mapping):
        return {}
    found: dict[int, RolloutAttempt] = {}
    for key, entry in stored.items():
        if not isinstance(key, str) or not key.isdecimal() or not isinstance(entry, Mapping):
            continue
        number = int(key)
        if number < 1 or str(number) != key:
            continue
        try:
            found[number] = RolloutAttempt.from_json(entry)
        except MessageError:
            continue
    return found


def recorded_attempt_metadata(item: WorkItem, attempt: int, record: RolloutAttempt) -> dict[str, JsonValue]:
    """The ``ATTEMPTS_METADATA`` object of ``item`` with ``attempt`` set to ``record``."""
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be an integer from 1")
    updated = rollout_attempts(item)
    updated[attempt] = record
    return {str(number): updated[number].to_json() for number in sorted(updated)}


def rollout_of(item: WorkItem) -> EvaluationRollout:
    """The payload of ``item``, a rollout or a template item of the evaluations queue.

    Raises:
        MessageError: ``item`` is of another kind, or its payload is not a valid ``EvaluationRollout``.
    """
    rollout: EvaluationRollout = EVALUATIONS_CONTRACT.work_kind(item.kind).payload_of(item)
    return rollout


#: A ``recipe_round`` item. Its ID is ``round_item_id`` of its run, round and attempt.
RECIPE_ROUND_KIND_CONTRACT = WorkKind(
    RECIPE_ROUND_KIND,
    "Run one attempt of one round of a recipe run as a Harbor trial: src, then the tests, and answer what they left.",
    RoundWork,
    RoundTrialResult,
    EmptyMessage,
)
#: A ``recipe_round_isolated`` item, with the ID, the payload and the result of a ``recipe_round`` item.
ISOLATED_RECIPE_ROUND_KIND_CONTRACT = WorkKind(
    ISOLATED_RECIPE_ROUND_KIND,
    "Run one attempt of one round, as recipe_round, in a cloud sandbox of its own: only a worker with "
    "sandbox.recipe-rounds takes it.",
    RoundWork,
    RoundTrialResult,
    EmptyMessage,
)
#: The queue of the round trials.
RECIPE_ROUNDS_CONTRACT = QueueContract(
    RECIPE_ROUNDS_QUEUE,
    "The rounds of the scenarios' recipe runs, which control's round loop queues and the evaluation service runs.",
    ("control",),
    ("evaluation",),
    (RECIPE_ROUND_KIND_CONTRACT, ISOLATED_RECIPE_ROUND_KIND_CONTRACT),
)


def round_work_of(item: WorkItem) -> RoundWork:
    """The payload of ``item``, a round trial of either kind; ``MessageError`` for another item."""
    work: RoundWork = RECIPE_ROUNDS_CONTRACT.work_kind(item.kind).payload_of(item)
    return work


def round_result_of(item: WorkItem) -> RoundTrialResult | None:
    """The result of ``item``, a round trial of either kind, or None without one; ``MessageError`` for another item."""
    result: RoundTrialResult | None = RECIPE_ROUNDS_CONTRACT.work_kind(item.kind).result_of(item)
    return result
