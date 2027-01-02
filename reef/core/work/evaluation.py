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
from typing import Literal, Self, cast

from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import LEGACY_SANDBOX_KEY, calls_no_model
from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE, ROLLOUT_FAILURE_CAUSES
from reef.core.messages import (
    EmptyMessage,
    Message,
    read_bool,
    read_int,
    read_object,
    read_optional_int,
    read_optional_number,
    read_optional_object,
    read_optional_string,
    read_optional_text,
    read_string,
    read_text,
    read_text_map,
)
from reef.core.serving import ServedArtifact
from reef.core.work.harness import token_limits
from reef.core.work.images import PreparedImage, prepared_images_from_json
from reef.core.work.inference import (
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVING_QUEUE,
    ServeArtifactRequest,
)
from reef.core.work.queue import ATTEMPT_DEADLINE, NewWork, QueueContract, WorkItem, WorkKind, is_finite_time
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


@dataclass(frozen=True)
class EvaluationRollout(Message):
    """The payload of an ``evaluation_rollout`` item, and of the ``evaluation_task_template`` item of its task: one
    rollout of an evaluation.

    Exactly one of ``agent`` and ``tree`` is not null, and both keys are always present. A rollout without a candidate
    has a null ``artifact_id``, a null ``component`` and an empty ``selection``. Either it calls no model: ``model`` is
    null and ``agent`` calls none (``calls_no_model``). Or it calls the model that the scenario serves, and then
    ``model`` and ``served`` are not null. An item that an older Reef
    queued has no ``log_probs``, ``owner``, ``requires_prepared_templates`` or ``task_digest``.

    JSON keys:

    - ``scenario`` (string): the non-empty name of the scenario of the evaluation.
    - ``evaluation_id`` (string): the non-empty ID of the evaluation.
    - ``artifact_id`` (string or null): the non-empty ID of the candidate artifact that the rollout evaluates.
    - ``component`` (string or null): the non-empty name of the component of the scenario's artifacts that the
      candidate is.
    - ``task_index`` (integer): the position of the task in the evaluation's task list, from 0.
    - ``task_name`` (string): the non-empty name of the task.
    - ``repeat`` (integer): the number of this rollout among the rollouts of its task, from 0; 0 in a template item.
    - ``model`` (object or null): the model that inference serves for the candidate (``PolicyModel``): ``name``
      (non-empty string) and ``adapter`` (a non-empty string, the location of a LoRA adapter, or null).
    - ``agent`` (object or null): the Harbor agent configuration; null when ``tree`` is the harness.
    - ``sandbox`` (string): the non-empty Harbor environment type of the task's sandbox, such as ``docker`` or
      ``e2b``. A rollout that an older Reef queued holds it as ``environment``.
    - ``selection`` (object): the artifact selection that serves the candidate: each component name mapped to an
      artifact ID (a string).
    - ``tree`` (object or null): the harness tree (``TreeHarnessSpec``); null when ``agent`` is the harness. Its keys are
      ``adapter`` and ``api`` (non-empty strings), ``files`` (an object of path to text) and ``env`` (an object of
      variable name to text, left out when empty; missing reads as ``{}``).
    - ``log_probs`` (boolean): whether the model calls ask for log probabilities. Missing reads as false.
    - ``owner`` (string or null): for task templates and Harbor packages, the owner that the scenario record stored
      at admission. Null when absent or not needed. Older package work can omit it.
    - ``requires_prepared_templates`` (boolean): whether the rollout runs a trial only from its task's prepared
      templates; true only on ``e2b``. Missing reads as false.
    - ``serving_config`` (object): the serving fields at admission. An empty object selects deployment defaults.
      Older items omit it and use the current serving request.
    - ``served`` (object): for a rollout of a harness artifact, or of the model that the scenario serves, the route of
      the model that the scenario served at
      admission (``ServedArtifact``): ``artifact_id``, ``url`` and ``model_name``, three non-empty strings. The
      agent's calls go to it, and no candidate starts. Left out for a rollout of a model artifact.
    - ``task_digest`` (string): the lowercase hex SHA-256 of the accepted task's files. Left out when null, for work
      that pins no task files.

    Purpose: control makes it in ``ArtifactEvaluations.accept`` when it adds the rollout and template items of an
    evaluation; the evaluation service's workers and control read it from an item (``rollout_of``).
    """

    scenario: str
    evaluation_id: str
    artifact_id: str | None
    component: str | None
    task_index: int
    task_name: str
    repeat: int
    model: PolicyModel | None
    agent: Mapping[str, object] | None
    sandbox: str
    selection: Mapping[str, JsonValue]
    tree: TreeHarnessSpec | None = None
    log_probs: bool = False
    owner: str | None = None
    requires_prepared_templates: bool = False
    task_digest: str | None = None
    serving_config: Mapping[str, JsonValue] | None = None
    served: ServedArtifact | None = None

    def __post_init__(self) -> None:
        if self.serving_config is not None and not isinstance(self.serving_config, Mapping):
            raise TypeError("serving_config must be an object")
        has_candidate = self.artifact_id is not None or self.component is not None or bool(self.selection)
        if self.served is not None and (
            not isinstance(self.served, ServedArtifact) or (has_candidate and self.tree is None)
        ):
            raise ValueError("served is the ServedArtifact that a rollout of a harness tree or of no candidate calls")
        for value, name in (
            (self.scenario, "scenario"),
            (self.evaluation_id, "evaluation_id"),
            (self.task_name, "task_name"),
            (self.sandbox, "sandbox"),
        ):
            require_text(value, name)
        for number, name in ((self.task_index, "task_index"), (self.repeat, "repeat")):
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise ValueError(f"{name} is a non-negative integer")
        if self.model is None:
            if has_candidate or self.served is not None:
                raise ValueError("a rollout without a model has no candidate artifact and no served model")
            if not calls_no_model(self.agent):
                raise ValueError("a rollout without a model runs an agent that calls no model")
        else:
            if not isinstance(self.model, PolicyModel):
                raise TypeError("model is a PolicyModel")
            if self.served is None or has_candidate:
                require_text(self.artifact_id, "artifact_id")
                require_text(self.component, "component")
        if (self.agent is None) == (self.tree is None):
            raise ValueError("a rollout's harness is exactly one of agent and tree")
        if self.tree is not None:
            if not isinstance(self.tree, TreeHarnessSpec):
                raise TypeError("tree is a TreeHarnessSpec")
            # A producer can pass a runtime adapter. The stored value only carries its inputs.
            if type(self.tree) is not TreeHarnessSpec:
                tree = self.tree
                object.__setattr__(self, "tree", TreeHarnessSpec(tree.adapter, tree.api, tree.files, tree.env))
        if not isinstance(self.selection, Mapping):
            raise TypeError("selection is a JSON object")
        if self.agent is not None and not isinstance(self.agent, Mapping):
            raise TypeError("agent is a JSON object")
        if not isinstance(self.log_probs, bool):
            raise TypeError("log_probs is a bool")
        if self.owner is not None and (not isinstance(self.owner, str) or not self.owner):
            raise ValueError("owner is a non-empty string or None")
        if not isinstance(self.requires_prepared_templates, bool):
            raise TypeError("requires_prepared_templates is a bool")
        if self.requires_prepared_templates and self.sandbox != "e2b":
            raise ValueError("only a rollout on e2b requires prepared templates")
        if self.task_digest is not None and (
            not isinstance(self.task_digest, str) or FILES_DIGEST_PATTERN.fullmatch(self.task_digest) is None
        ):
            raise ValueError("task_digest must be a files digest")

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

    def to_json(self) -> dict[str, JsonValue]:
        return cast(
            dict[str, JsonValue],
            {
                "scenario": self.scenario,
                "evaluation_id": self.evaluation_id,
                "artifact_id": self.artifact_id,
                "component": self.component,
                "task_index": self.task_index,
                "task_name": self.task_name,
                "repeat": self.repeat,
                "model": None if self.model is None else self.model.to_json(),
                "agent": None if self.agent is None else dict(self.agent),
                "sandbox": self.sandbox,
                "selection": dict(self.selection),
                "tree": None if self.tree is None else self.tree.to_json(),
                "log_probs": self.log_probs,
                "owner": self.owner,
                "requires_prepared_templates": self.requires_prepared_templates,
                **({"serving_config": dict(self.serving_config)} if self.serving_config is not None else {}),
                **({"served": self.served.to_json()} if self.served is not None else {}),
                **({"task_digest": self.task_digest} if self.task_digest is not None else {}),
            },
        )

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        for key, kind in (
            ("agent", "a JSON object"),
            ("tree", "a JSON object"),
            ("model", "a JSON object"),
            ("artifact_id", "a string"),
            ("component", "a string"),
        ):
            # These keys are always written, null too.
            if key not in value:
                raise MessageError(f"{key} must be {kind} or null")
        tree = read_optional_object(value, "tree")
        model = read_optional_object(value, "model")
        try:
            return cls(
                read_text(value, "scenario"),
                read_text(value, "evaluation_id"),
                read_optional_text(value, "artifact_id"),
                read_optional_text(value, "component"),
                read_int(value, "task_index"),
                read_text(value, "task_name"),
                read_int(value, "repeat"),
                None if model is None else PolicyModel.from_json(model),
                read_optional_object(value, "agent"),
                # A rollout that an older Reef queued names its sandbox ``environment``.
                read_text(value, "sandbox" if "sandbox" in value else LEGACY_SANDBOX_KEY),
                read_object(value, "selection"),
                None if tree is None else TreeHarnessSpec.from_json(tree),
                # A rollout that an older Reef queued asks for no log probabilities, names no owner, does not require
                # prepared templates, and pins no task files.
                read_bool(value, "log_probs", default=False),
                read_optional_text(value, "owner"),
                read_bool(value, "requires_prepared_templates", default=False),
                read_optional_text(value, "task_digest"),
                read_object(value, "serving_config") if "serving_config" in value else None,
                ServedArtifact.from_json(value["served"]) if "served" in value else None,
            )
        except MessageError:
            raise
        except (TypeError, ValueError) as error:
            raise MessageError(str(error)) from error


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
        rollout.evaluation_id,
        rollout.to_json() if attempt is None else None,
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


@dataclass(frozen=True)
class RolloutResult(Message):
    """The result of a finished ``evaluation_rollout`` item: the score of the rollout.

    A result that an older Reef stored has no ``rewards``, no ``error``, no ``trial_exception`` and no
    ``truncated_calls``.

    JSON keys:

    - ``score`` (number or string): the rollout's score, a finite number, or ``"failed"`` when the rollout ran and
      gave no score (``RolloutScore``).
    - ``rewards`` (object or null): the rewards of the task's verifier (``verifier_rewards``), reward name to number,
      at most ``MAX_VERIFIER_REWARDS``; null when the verifier wrote none. A reader checks that it is an object, but
      not its values: nothing scores with them. Missing reads as null.
    - ``error`` (string or null): why a ``"failed"`` score has no value; null for a scored rollout. Missing reads as
      null.
    - ``trial_exception`` (string or null): the class name of the error that ended the trial, as Harbor recorded it,
      such as ``AgentTimeoutError`` for a scored rollout whose agent ran out of the task's time; null for a trial with
      no error and for a trial with no result file. Missing reads as null.
    - ``truncated_calls`` (integer or null): the agent calls of the attempt whose reply a token limit cut short
      (``TRUNCATED_FINISH_REASONS``), among the calls of the attempt that the worker gave to the store: those that the
      attempt's ``agent_calls`` counts. Missing reads as null: the result is older than these two keys, so how its trial
      ended is unknown, and its null ``trial_exception`` does not mean "no error".
    - ``extra_instructions`` (list of strings): the texts that the rollout added after the task's instruction, in the
      order the agent received them (``TaskRollout.extra_instructions``). Present only when the rollout added one.
      Missing reads as an empty list.

    Values: ``truncated_calls`` is None or an integer from 0. If ``truncated_calls`` is None, ``trial_exception`` is
    None too. ``extra_instructions`` is a tuple of non-empty strings.

    Purpose: the evaluation service's ``EvaluationRolloutWorker`` stores it; control reads the score to end the
    evaluation and counts ``trial_exception`` and ``truncated_calls`` beside it, the rollout routes show the keys as
    they are stored, and the trajectories of the rollout carry ``extra_instructions``.
    """

    score: RolloutScore
    rewards: Mapping[str, JsonValue] | None = None
    error: str | None = None
    trial_exception: str | None = None
    truncated_calls: int | None = None
    extra_instructions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.score, RolloutScore):
            raise TypeError("score is a RolloutScore")
        if not isinstance(self.extra_instructions, tuple) or any(
            not isinstance(text, str) or not text for text in self.extra_instructions
        ):
            raise TypeError("extra_instructions is a tuple of non-empty strings")
        if self.rewards is not None and not isinstance(self.rewards, Mapping):
            raise TypeError("rewards is a mapping or None")
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("error is a string or None")
        if self.trial_exception is not None and not isinstance(self.trial_exception, str):
            raise TypeError("trial_exception is a string or None")
        if self.truncated_calls is None:
            if self.trial_exception is not None:
                raise ValueError("a result with a trial_exception has truncated_calls")
        elif isinstance(self.truncated_calls, bool) or not isinstance(self.truncated_calls, int):
            raise TypeError("truncated_calls is an integer or None")
        elif self.truncated_calls < 0:
            raise ValueError("truncated_calls is at least 0")

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {
            "score": self.score.to_json(),
            "rewards": None if self.rewards is None else dict(self.rewards),
            "error": self.error,
            "trial_exception": self.trial_exception,
            "truncated_calls": self.truncated_calls,
        }
        if self.extra_instructions:
            value["extra_instructions"] = list(self.extra_instructions)
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        try:
            score = RolloutScore.from_json(value.get("score"))
        except ValueError as refused:
            raise MessageError(f"score: {refused}") from refused
        reason = None if value.get("error") is None else read_string(value, "error")
        trial_exception = read_optional_string(value, "trial_exception")
        truncated_calls = read_optional_int(value, "truncated_calls")
        if truncated_calls is None and trial_exception is not None:
            raise MessageError("truncated_calls: a result with a trial_exception has truncated_calls")
        stored_instructions = value.get("extra_instructions", [])
        if not isinstance(stored_instructions, list):
            raise MessageError("extra_instructions: a list of non-empty strings")
        extra_instructions = [text for text in stored_instructions if isinstance(text, str) and text]
        if len(extra_instructions) != len(stored_instructions):
            raise MessageError("extra_instructions: a list of non-empty strings")
        return cls(
            score,
            read_optional_object(value, "rewards"),
            reason,
            trial_exception,
            truncated_calls,
            tuple(extra_instructions),
        )


@dataclass(frozen=True)
class TaskTemplateResult(Message):
    """The result of a finished ``evaluation_task_template`` item: the prepared images that its builder gave, if any.

    The object is ``{}`` when the builder gave no images, as for an item that an older Reef finished.
    ``task_digest`` is present exactly when ``prepared_images`` is.

    JSON keys:

    - ``prepared_images`` (list of object): the images that the trials of the task can start (``PreparedImage``),
      each with the keys ``directory``, ``source_image``, ``image``, ``template_id``, ``start`` and ``ready``. No two
      of them have the same ``directory`` and ``source_image``. Left out when null, when the builder gave none.
    - ``task_digest`` (string or null): the non-empty task digest that the builder made the images for; null when the
      task resolver gave no digest. Missing reads as null.

    Purpose: the evaluation service's ``TaskTemplateWorker`` stores it; a rollout of the task starts its images
    (``prepared_task_images``). Control reads only the item's state and error.
    """

    prepared_images: tuple[PreparedImage, ...] | None = None
    task_digest: str | None = None

    def __post_init__(self) -> None:
        images = self.prepared_images
        if images is None:
            if self.task_digest is not None:
                raise ValueError("a template result without prepared images has no task digest")
            return
        if not isinstance(images, tuple) or not all(isinstance(image, PreparedImage) for image in images):
            raise TypeError("prepared_images is a tuple of PreparedImage values")
        if len({(image.directory, image.source_image) for image in images}) != len(images):
            raise ValueError("two prepared images of a task have the same directory and source image")
        if self.task_digest is not None and (not isinstance(self.task_digest, str) or not self.task_digest):
            raise ValueError("task_digest is a non-empty string or None")

    def to_json(self) -> dict[str, JsonValue]:
        if self.prepared_images is None:
            return {}
        return {
            PREPARED_IMAGES_RESULT: cast(list[JsonValue], [image.to_json() for image in self.prepared_images]),
            PREPARED_DIGEST_RESULT: self.task_digest,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if PREPARED_IMAGES_RESULT not in value:
            return cls()
        try:
            images = prepared_images_from_json(value[PREPARED_IMAGES_RESULT])
        except ValueError as error:
            raise MessageError(f"{PREPARED_IMAGES_RESULT}: {error}") from error
        return cls(images, read_optional_text(value, PREPARED_DIGEST_RESULT))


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


@dataclass(frozen=True)
class RolloutAttempt(Message):
    """The ended outcome of one attempt of an ``evaluation_rollout`` item.

    Values:

    - ``outcome`` is one of ``ROLLOUT_ATTEMPT_OUTCOMES``.
    - ``error`` is a non-empty string or None; it is always None when ``outcome`` is ``finished``.
    - ``cause`` is a name of ``ROLLOUT_FAILURE_CAUSES`` or None; it is None unless ``outcome`` is ``failed``.
    - ``score`` is a ``RolloutScore`` or None: a scored ``RolloutScore`` exactly when ``outcome`` is ``finished``,
      ``RolloutScore.failed()`` or None when ``outcome`` is ``failed``, and None for every other outcome.
    - ``trial_exception`` is a non-empty string or None; it is None unless ``outcome`` is ``finished`` or ``failed``.
    - ``started_at`` is a finite Unix timestamp in seconds or None.
    - ``ended_at`` is a finite Unix timestamp in seconds or None.

    JSON keys:

    - ``outcome`` (string): one of ``finished``, ``failed``, ``deferred``, ``handed_back``, ``stopped``,
      ``lease_expired`` or ``cancelled``.
    - ``error`` (string): non-empty reason for a non-finished attempt; omitted when null.
    - ``cause`` (string): failure cause name from ``ROLLOUT_FAILURE_CAUSES`` for a failed attempt; omitted when null.
    - ``score`` (number or string): finite score for a finished attempt, or ``"failed"`` for a trial that finished
      with a failed score; omitted when null.
    - ``trial_exception`` (string): Harbor exception class name when the trial ended with one; omitted when null.
    - ``started_at`` (number): finite Unix timestamp in seconds when the attempt was taken; omitted when null.
    - ``ended_at`` (number): finite Unix timestamp in seconds when the attempt ended; omitted when null.

    Purpose: the evaluation worker writes it in ``ATTEMPTS_METADATA`` on failure, deferral, stop or hand-back; control
    archives a final attempt into ``ATTEMPTS_METADATA`` before retrying or resuming it; and ``EvaluationReads`` reads
    it to render per-attempt rollout history.
    """

    outcome: RolloutAttemptOutcome
    error: str | None = None
    cause: str | None = None
    score: RolloutScore | None = None
    trial_exception: str | None = None
    ended_at: float | None = None
    started_at: float | None = None

    def __post_init__(self) -> None:
        if self.outcome not in ROLLOUT_ATTEMPT_OUTCOMES:
            raise ValueError(f"outcome must be one of {ROLLOUT_ATTEMPT_OUTCOMES}, not {self.outcome!r}")
        if self.error is not None:
            require_text(self.error, "error")
            if self.outcome == "finished":
                raise ValueError("a finished attempt has no error")
        if self.cause is not None:
            if self.outcome != "failed":
                raise ValueError("only a failed attempt has a failure cause")
            if self.cause not in ROLLOUT_FAILURE_CAUSES:
                raise ValueError(f"cause must be one of {ROLLOUT_FAILURE_CAUSES}, not {self.cause!r}")
        if self.score is not None and not isinstance(self.score, RolloutScore):
            raise TypeError("score is a RolloutScore or None")
        if self.outcome == "finished":
            if self.score is None or self.score.is_failed:
                raise ValueError("a finished attempt has a numeric score")
        elif self.outcome == "failed":
            if self.score is not None and not self.score.is_failed:
                raise ValueError("a failed attempt cannot have a numeric score")
        else:
            if self.score is not None:
                raise ValueError(f"a {self.outcome} attempt has no score")
        if self.trial_exception is not None:
            require_text(self.trial_exception, "trial_exception")
            if self.outcome not in ("finished", "failed"):
                raise ValueError(f"a {self.outcome} attempt has no trial_exception")
        if self.started_at is not None and not is_finite_time(self.started_at):
            raise ValueError("started_at is a finite time or None")
        if self.ended_at is not None and not is_finite_time(self.ended_at):
            raise ValueError("ended_at is a finite time or None")

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {"outcome": self.outcome}
        if self.error is not None:
            value["error"] = self.error
        if self.cause is not None:
            value["cause"] = self.cause
        if self.score is not None:
            value["score"] = self.score.to_json()
        if self.trial_exception is not None:
            value["trial_exception"] = self.trial_exception
        if self.started_at is not None:
            value["started_at"] = self.started_at
        if self.ended_at is not None:
            value["ended_at"] = self.ended_at
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        outcome = read_text(value, "outcome")
        if outcome not in ROLLOUT_ATTEMPT_OUTCOMES:
            raise MessageError(f"outcome must be one of {', '.join(ROLLOUT_ATTEMPT_OUTCOMES)}", key="outcome")
        error = read_optional_text(value, "error")
        raw_cause = read_optional_text(value, "cause")
        cause = (
            None if raw_cause is None else (raw_cause if raw_cause in ROLLOUT_FAILURE_CAUSES else OTHER_FAILURE_CAUSE)
        )
        raw_score = value.get("score")
        score: RolloutScore | None
        if raw_score is None:
            score = None
        else:
            try:
                score = RolloutScore.from_json(raw_score)
            except ValueError as refused:
                raise MessageError(f"score: {refused}", key="score") from refused
        trial_exception = read_optional_text(value, "trial_exception")
        started_at = read_optional_number(value, "started_at")
        ended_at = read_optional_number(value, "ended_at")
        try:
            return cls(
                cast(RolloutAttemptOutcome, outcome),
                error,
                cause,
                score,
                trial_exception,
                ended_at,
                started_at,
            )
        except (TypeError, ValueError) as refused:
            raise MessageError(str(refused)) from refused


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
