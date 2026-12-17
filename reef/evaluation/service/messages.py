"""The messages of the ``evaluations`` queue (``reef.evaluation.service.worker``), and the IDs of its items.

Control adds one ``evaluation_rollout`` item for each rollout of an evaluation, and on ``e2b`` one
``evaluation_task_template`` item for each task. The payload of both kinds is an ``EvaluationRollout``. The rollout
worker ends a rollout item with a ``RolloutResult``, and the template worker ends a template item with a
``TaskTemplateResult``. The ID of each item names its evaluation, task and repeat (``rollout_item_id``,
``template_item_id``, ``item_position``). ``reef.evaluation.service.worker`` states the queue
(``EVALUATIONS_CONTRACT``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, cast

from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation import LEGACY_SANDBOX_KEY, PolicyHarness, PolicyModel, RolloutScore
from reef.core.job_data import FILES_DIGEST_PATTERN
from reef.core.messages import (
    Message,
    MessageError,
    read_bool,
    read_int,
    read_object,
    read_optional_int,
    read_optional_object,
    read_optional_string,
    read_optional_text,
    read_string,
    read_text,
)
from reef.core.values import require_text
from reef.evaluation.service.harnesses import TreeHarness, agent_harness
from reef.execution.sandbox.prepared_images import PreparedImage, prepared_images_from_json
from reef.storage.coordination.served_models import (
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVING_QUEUE,
    ServeArtifactRequest,
)
from reef.storage.coordination.work_queue import JsonValue, NewWork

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


@dataclass(frozen=True)
class EvaluationRollout(Message):
    """The payload of an ``evaluation_rollout`` item, and of the ``evaluation_task_template`` item of its task: one
    rollout of an evaluation.

    Exactly one of ``agent`` and ``tree`` is not null, and both keys are always present. An item that an older Reef
    queued has no ``log_probs``, ``owner``, ``requires_prepared_templates`` or ``task_digest``.

    JSON keys:

    - ``scenario`` (string): the non-empty name of the scenario of the evaluation.
    - ``evaluation_id`` (string): the non-empty ID of the evaluation.
    - ``artifact_id`` (string): the non-empty ID of the candidate artifact that the rollout evaluates.
    - ``component`` (string): the non-empty name of the component of the scenario's artifacts that the candidate is.
    - ``task_index`` (integer): the position of the task in the evaluation's task list, from 0.
    - ``task_name`` (string): the non-empty name of the task.
    - ``repeat`` (integer): the number of this rollout among the rollouts of its task, from 0; 0 in a template item.
    - ``model`` (object): the model that inference serves for the candidate (``PolicyModel``): ``name`` (non-empty
      string) and ``adapter`` (a non-empty string, the location of a LoRA adapter, or null).
    - ``agent`` (object or null): the Harbor agent configuration; null when ``tree`` is the harness.
    - ``sandbox`` (string): the non-empty Harbor environment type of the task's sandbox, such as ``docker`` or
      ``e2b``. A rollout that an older Reef queued holds it as ``environment``.
    - ``selection`` (object): the artifact selection that serves the candidate: each component name mapped to an
      artifact ID (a string).
    - ``tree`` (object or null): the harness tree (``TreeHarness``); null when ``agent`` is the harness. Its keys are
      ``adapter`` and ``api`` (non-empty strings), ``files`` (an object of path to text) and ``env`` (an object of
      variable name to text, left out when empty; missing reads as ``{}``).
    - ``log_probs`` (boolean): whether the model calls ask for log probabilities. Missing reads as false.
    - ``owner`` (string or null): on ``e2b``, the non-empty owner that the scenario's record stored when control
      accepted the evaluation; null when the record stored none, and on every other sandbox. Missing reads as
      null.
    - ``requires_prepared_templates`` (boolean): whether the rollout runs a trial only from its task's prepared
      templates; true only on ``e2b``. Missing reads as false.
    - ``serving_config`` (object): the serving fields at admission. An empty object selects deployment defaults.
      Older items omit it and use the current serving request.
    - ``task_digest`` (string): the lowercase hex SHA-256 of the accepted task's files. Left out when null, for work
      that pins no task files.

    Purpose: control makes it in ``ArtifactEvaluations.accept`` when it adds the rollout and template items of an
    evaluation; the evaluation service's workers and control read it from an item (``rollout_of``).
    """

    scenario: str
    evaluation_id: str
    artifact_id: str
    component: str
    task_index: int
    task_name: str
    repeat: int
    model: PolicyModel
    agent: Mapping[str, object] | None
    sandbox: str
    selection: Mapping[str, JsonValue]
    tree: TreeHarness | None = None
    log_probs: bool = False
    owner: str | None = None
    requires_prepared_templates: bool = False
    task_digest: str | None = None
    serving_config: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if self.serving_config is not None and not isinstance(self.serving_config, Mapping):
            raise TypeError("serving_config must be an object")
        for value, name in (
            (self.scenario, "scenario"),
            (self.evaluation_id, "evaluation_id"),
            (self.artifact_id, "artifact_id"),
            (self.component, "component"),
            (self.task_name, "task_name"),
            (self.sandbox, "sandbox"),
        ):
            require_text(value, name)
        for number, name in ((self.task_index, "task_index"), (self.repeat, "repeat")):
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise ValueError(f"{name} is a non-negative integer")
        if not isinstance(self.model, PolicyModel):
            raise TypeError("model is a PolicyModel")
        if (self.agent is None) == (self.tree is None):
            raise ValueError("a rollout's harness is exactly one of agent and tree")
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
        """Whether this evaluation owns the server that its rollouts use."""
        return self.serving_config is not None and self.serving_config.get("dedicated_evaluation") is True

    def item_id(self) -> str:
        return rollout_item_id(self.evaluation_id, self.task_index, self.repeat)

    def policy_harness(self) -> PolicyHarness:
        """The harness side of the policy that the rollout runs."""
        return agent_harness(self.agent) if self.agent is not None else cast(TreeHarness, self.tree).policy_harness()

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
                "model": self.model.to_json(),
                "agent": None if self.agent is None else dict(self.agent),
                "sandbox": self.sandbox,
                "selection": dict(self.selection),
                "tree": None if self.tree is None else self.tree.to_json(),
                "log_probs": self.log_probs,
                "owner": self.owner,
                "requires_prepared_templates": self.requires_prepared_templates,
                **({"serving_config": dict(self.serving_config)} if self.serving_config is not None else {}),
                **({"task_digest": self.task_digest} if self.task_digest is not None else {}),
            },
        )

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        for key in ("agent", "tree"):
            # Both keys are always written, null too.
            if key not in value:
                raise MessageError(f"{key} must be a JSON object or null")
        tree = read_optional_object(value, "tree")
        try:
            return cls(
                read_text(value, "scenario"),
                read_text(value, "evaluation_id"),
                read_text(value, "artifact_id"),
                read_text(value, "component"),
                read_int(value, "task_index"),
                read_text(value, "task_name"),
                read_int(value, "repeat"),
                PolicyModel.from_json(read_object(value, "model")),
                read_optional_object(value, "agent"),
                # A rollout that an older Reef queued names its sandbox ``environment``.
                read_text(value, "sandbox" if "sandbox" in value else LEGACY_SANDBOX_KEY),
                read_object(value, "selection"),
                None if tree is None else TreeHarness.from_json(tree),
                # A rollout that an older Reef queued asks for no log probabilities, names no owner, does not require
                # prepared templates, and pins no task files.
                read_bool(value, "log_probs", default=False),
                read_optional_text(value, "owner"),
                read_bool(value, "requires_prepared_templates", default=False),
                read_optional_text(value, "task_digest"),
                read_object(value, "serving_config") if "serving_config" in value else None,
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

    Values: ``truncated_calls`` is None or an integer from 0. If ``truncated_calls`` is None, ``trial_exception`` is
    None too.

    Purpose: the evaluation service's ``EvaluationRolloutWorker`` stores it; control reads the score to end the
    evaluation and counts the last two keys beside it, and the rollout routes show all five keys as they are stored.
    """

    score: RolloutScore
    rewards: Mapping[str, JsonValue] | None = None
    error: str | None = None
    trial_exception: str | None = None
    truncated_calls: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.score, RolloutScore):
            raise TypeError("score is a RolloutScore")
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
        return {
            "score": self.score.to_json(),
            "rewards": None if self.rewards is None else dict(self.rewards),
            "error": self.error,
            "trial_exception": self.trial_exception,
            "truncated_calls": self.truncated_calls,
        }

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
        return cls(score, read_optional_object(value, "rewards"), reason, trial_exception, truncated_calls)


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


__all__ = [
    "EVALUATIONS_QUEUE",
    "EVALUATION_ROLLOUT_KIND",
    "PREPARED_DIGEST_RESULT",
    "PREPARED_IMAGES_RESULT",
    "TASK_TEMPLATE_KIND",
    "EvaluationRollout",
    "RolloutResult",
    "TaskTemplateResult",
    "candidate_item_id",
    "candidate_rollout",
    "item_position",
    "rollout_item_id",
    "template_item_id",
]
