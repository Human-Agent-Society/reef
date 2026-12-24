"""How the generated-task stage trains its published train tasks: once each, or again from a training pool.

``GeneratedTaskSamples`` paces the rounds, saves the first result of each train task, and hands the samples of the
tasks to the pipeline. A ``TaskTraining`` decides the rest: whether a round has room for more tasks, which uses of
the tasks the end of a task job ends, and which samples come after it. ``SingleUseTraining`` trains each train task
once. :class:`reef.samples.generated_tasks.pool.TrainingPool` trains them again until a review retires them.

Both read the samples of the tasks: the published train tasks of complete generations (``published_train_tasks``),
the sample of one use of a task (``task_item``, named by ``sample_name``), and the samples that the scenario's items
hold for the trainer (``task_items``).
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

from reef.core.tasks.harbor import HarborTaskError, read_harbor_task
from reef.protocol.base import canonical_json, require_integer, require_text
from reef.protocol.samples import TaskSample
from reef.samples.generated_tasks.generator import check_rewards
from reef.storage.data.tasks import GenerationState, StoredTask, TaskStore, TaskStoreError, TaskStoreReads
from reef.storage.scenario.samples import SampleListing, stage_item_id

logger = logging.getLogger(__name__)

#: The task store of the stage, and the prefix of the names of the samples that it makes.
TASK_STORE_NAME = "generated-tasks"
#: The key prefix of the documents of the task uses that a training pool saves.
USE_KEY_PREFIX = "use/"


@dataclass(frozen=True)
class TaskItem:
    """One stored sample of a generated task of one trainer, as the scenario's sample listing shows it.

    Values: ``sample_id`` is the item's non-empty ID, ``sequence`` the positive sequence of the scenario's use of
    it, ``task_name`` the non-empty name of its task, ``use_index`` the non-negative use of the task that the
    sample trains (0 for the first use, ``k`` for use ``k`` of a training pool), and ``train_counts`` the train
    count of each trainer. Purpose: ``task_items`` makes it from the listing; the stage and its ``TaskTraining``
    read the uses and the train counts of the tasks without reading a sample's content.
    """

    sample_id: str
    sequence: int
    task_name: str
    use_index: int
    train_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        require_text(self.sample_id, "a task item's sample_id")
        require_text(self.task_name, "a task item's task_name")
        require_integer(self.sequence, "a task item's sequence", minimum=1)
        require_integer(self.use_index, "a task item's use_index")

    def train_count(self, trainer: str) -> int:
        """How many commits of ``trainer`` trained the sample."""
        return self.train_counts.get(trainer, 0)


#: The samples of each generated task that the scenario's items hold for one trainer, by task name, in use order.
TaskItems = Mapping[str, tuple[TaskItem, ...]]


@dataclass(frozen=True)
class TaskToStore:
    """A sample of a published train task that the stage asks control to store.

    Values: ``generation`` is the non-negative generation that published ``task``, a ``StoredTask`` of the ``train``
    split, and ``use_index`` the non-negative use of the task that the sample trains (``task_item``). Purpose: the
    stage and its ``TaskTraining`` name the samples that come next; control reads the task's files and stores the
    sample under ``sample_name`` (``reef.control.recipe.interface.decisions.StorePublishedTasks``).
    """

    generation: int
    task: StoredTask
    use_index: int = 0

    def __post_init__(self) -> None:
        require_integer(self.generation, "a published task's generation")
        require_integer(self.use_index, "a published task's use_index")
        if self.task.split != "train":
            raise ValueError(f"task {self.task.name!r} is not a train task")

    def to_json(self) -> dict[str, object]:
        """This sample as a JSON object, which ``from_json`` reads back."""
        return {"generation": self.generation, "task": self.task.to_json(), "use_index": self.use_index}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> TaskToStore:
        """The sample that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(value["generation"], StoredTask.from_json(value["task"]), value["use_index"])


def train_task_names(state: GenerationState) -> tuple[str, ...]:
    """The names of the train tasks that a generation published, in candidate order."""
    return tuple(candidate.name for candidate in state.candidates or () if candidate.split == "train")


def published_train_tasks(store: TaskStoreReads) -> tuple[tuple[int, StoredTask], ...]:
    """The published train tasks of complete generations, with their generation, oldest first."""
    published = {stored.name: stored for stored in store.tasks(split="train")}
    return tuple(
        (state.generation, published[name])
        for state in store.generations()
        if state.is_complete
        for name in train_task_names(state)
        if name in published
    )


def task_item(store: TaskStore, generation: int, stored: StoredTask, *, use_index: int = 0) -> TaskSample:
    """The sample of a published train task, with its generation and the digest of its files.

    ``use_index`` is the use of the task that the sample trains, the ``use_index`` of its ``TaskUse``: 0 for the first
    use, and ``k`` for use ``k`` of a training pool, which the sample names as ``task.use_index``.
    """
    path = store.path(stored.files_digest)
    task = read_harbor_task(path)
    identity: dict[str, object] = {
        "name": stored.name,
        "digest": task.digest,
        "files_digest": stored.files_digest,
        "round": generation,
        "split": stored.split,
    }
    if use_index > 0:
        identity["use_index"] = use_index
    return TaskSample(
        path,
        source_agent_record_ids=task.source_agent_record_ids,
        metadata={"task": identity},
        files=store.task_files(stored.files_digest),
    )


def readable_task_item(
    store: TaskStore, scenario: str, generation: int, stored: StoredTask, *, use_index: int = 0
) -> TaskSample | None:
    """``task_item``, or None with an error in the log when the store cannot give the task's files now, or they hold
    no Harbor task. A load and a job end make the next sample of each task of a scenario: one task that cannot be
    read leaves only its own sample out, and the next load or job end tries it again."""
    try:
        return task_item(store, generation, stored, use_index=use_index)
    except (TaskStoreError, HarborTaskError, OSError):
        logger.exception(
            "generated task %r of scenario %r is left out: its files cannot be read", stored.name, scenario
        )
        return None


def sample_name(task: TaskSample) -> str:
    """The name under which the stage makes the sample of a train task: ``generated-tasks/<task name>``, and
    ``generated-tasks/<task name>@<k>`` for use ``k`` of a training pool. A task name holds no ``@``, so two
    samples never share a name."""
    identity = task.metadata["task"]
    use_index = identity.get("use_index", 0)
    name = f"{TASK_STORE_NAME}/{identity['name']}"
    return name if use_index == 0 else f"{name}@{use_index}"


def task_sample_prefix(scenario: str, trainer: str) -> str:
    """The prefix of generated sample IDs in a trainer's listing and submission records."""
    return stage_item_id(scenario, f"{trainer}:{TASK_STORE_NAME}/" if trainer else f"{TASK_STORE_NAME}/")


def task_items(listing: SampleListing, scenario: str, trainer: str) -> dict[str, tuple[TaskItem, ...]]:
    """The generated tasks that the scenario's items hold for ``trainer``, by task name: the samples of each task that
    its stage made, in use order, read from ``listing`` without content. Without a training pool, each task has
    one sample.

    A stage makes the sample of use ``k`` of task ``t`` under ``sample_name``, prefixed with ``<trainer>:`` for a
    trainer of a scenario with several, as item ``stage_item_id(scenario, ...)``; the listing gives the task and the
    use back from that ID.
    """
    head = task_sample_prefix(scenario, trainer)
    found: dict[str, list[TaskItem]] = {}
    after_sequence = 0
    while page := listing.listing(after_sequence=after_sequence, limit=1000, kind="task"):
        for listed in page:
            if listed.component != trainer or not listed.sample_id.startswith(head):
                continue
            name, _, use = listed.sample_id.removeprefix(head).partition("@")
            item = TaskItem(listed.sample_id, listed.sequence, name, int(use) if use else 0, listed.train_counts)
            found.setdefault(name, []).append(item)
        after_sequence = page[-1].sequence
    return {name: tuple(sorted(items, key=lambda item: item.use_index)) for name, items in found.items()}


@dataclass(frozen=True)
class TaskUse:
    """One use of a train task in a task job: the rewards of the task's rollouts in that job.

    Values: ``task_name`` and ``job_id`` are non-empty strings. ``use_index`` is a non-negative int, the use of the
    task whose sample trained in the job: 0 for the task's first sample, and ``k`` for its sample of use ``k``. The
    uses of one task have distinct ``use_index`` values. ``rewards`` is a tuple of finite numbers in run order; it
    is empty when no rollout of the task ran.
    Purpose: ``TaskTraining.ended_uses`` makes one for each task use that the end of a task job ends. The stage saves
    the first result of its task from the rewards; a training pool saves it under ``use/<task_name>/<job_id>``,
    reviews the rewards, and makes the task's sample of the next use.
    """

    task_name: str
    job_id: str
    use_index: int
    rewards: tuple[float, ...]

    def __post_init__(self) -> None:
        require_text(self.task_name, "task_name")
        require_text(self.job_id, "job_id")
        require_integer(self.use_index, "a task use's use_index")
        if not isinstance(self.rewards, tuple):
            raise TypeError("a task use's rewards must be a tuple of finite numbers")
        if self.rewards:
            check_rewards(self.rewards)

    @property
    def key(self) -> str:
        """The key of the use's document."""
        return f"{USE_KEY_PREFIX}{self.task_name}/{self.job_id}"

    def document(self) -> str:
        """The use as canonical JSON text."""
        return canonical_json(
            {
                "task_name": self.task_name,
                "job_id": self.job_id,
                "use_index": self.use_index,
                "rewards": list(self.rewards),
            }
        )

    @classmethod
    def from_document(cls, text: str) -> TaskUse:
        """Read the text of :meth:`document`."""
        fields = json.loads(text)
        return cls(fields["task_name"], fields["job_id"], fields["use_index"], tuple(fields["rewards"]))


@dataclass(frozen=True)
class NextSamples:
    """What the end of a task job changes in the samples that the stage hands to the pipeline.

    Values: ``tasks`` is a tuple of the samples of the next uses of train tasks (``TaskToStore``), in the order that
    the stage hands them out. ``withdrawn`` is a frozenset of the names of the tasks that do not train again: the
    stage drops each of their samples that the pipeline has not stored. No sample of ``tasks`` is of a task in
    ``withdrawn``. ``removed`` is a tuple of the distinct sample IDs of stored samples of withdrawn tasks that no job
    trained: control deletes them. The constructor refuses other values.
    Purpose: ``TaskTraining.reuse_tasks`` makes it, and ``GeneratedTaskStage.job_ended`` reads it.
    """

    tasks: tuple[TaskToStore, ...] = ()
    withdrawn: frozenset[str] = frozenset()
    removed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.tasks, tuple) or not all(isinstance(task, TaskToStore) for task in self.tasks):
            raise TypeError("the next samples must be a tuple of TaskToStore")
        if not isinstance(self.withdrawn, frozenset):
            raise TypeError("the withdrawn tasks must be a frozenset of task names")
        if any(task.task.name in self.withdrawn for task in self.tasks):
            raise ValueError("a withdrawn task has no next sample")
        if len(set(self.removed)) != len(self.removed):
            raise ValueError("the removed samples are distinct")


class TaskTraining(ABC):
    """How often the generated-task stage trains each published train task, and when a round has room for more.

    An implementation keeps what it needs to decide; the stage passes what it holds itself: the names of the
    unfinished train tasks (the published train tasks without a first result), and the task samples of the
    scenario's items (``task_items``). It reads its task store through ``TaskStoreReads`` and writes nothing: the
    documents that it keeps go to control (``take_documents``), which writes them.
    Purpose: ``GeneratedTaskSettings.task_training`` makes one for the stage of a scenario. ``GeneratedTaskSamples``
    asks it which samples a start adds (``start_samples``), whether a round is due (``is_idle``, ``has_room``), which
    uses the end of a task job ends (``ended_uses``), and what comes after the stage saved their first results
    (``reuse_tasks``). It tells it when a round published train tasks (``tasks_published``), and adds its
    ``status`` to the stage's status.
    """

    @abstractmethod
    def start_samples(self, items: TaskItems, results: frozenset[str]) -> tuple[TaskToStore, ...]:
        """The samples that a start makes besides the first sample of each published train task that ``items`` lacks.

        ``items`` is ``task_items`` at the start, and ``results`` names the tasks that have a first result.
        """

    @abstractmethod
    def is_idle(self, unfinished: AbstractSet[str]) -> bool:
        """Whether no train task waits for a job or trains in one, so no task job's end comes."""

    @abstractmethod
    def has_room(self, unfinished: AbstractSet[str], items: TaskItems, trainer: str) -> bool:
        """Whether a round may add train tasks now. ``items`` is ``task_items`` now, and ``trainer`` the trainer's
        ``train_counts`` key."""

    def needs_items_for_room(self, unfinished: AbstractSet[str]) -> bool:
        """Whether ``has_room`` needs ``task_items()`` for ``unfinished``."""
        return True

    @abstractmethod
    def ended_uses(
        self, job_id: str, rewards: Mapping[str, Sequence[float]], items: TaskItems, trainer: str
    ) -> tuple[TaskUse, ...]:
        """The task uses that the end of the task job ``job_id`` ends, each with its task's rewards in ``rewards``,
        the job's ``rollout_rewards``, or no reward when ``rewards`` does not name the task. ``items`` is
        ``task_items`` at the job's end, and ``trainer`` the trainer's ``train_counts`` key. It saves nothing."""

    @abstractmethod
    def reuse_tasks(self, uses: Sequence[TaskUse], items: TaskItems, trainer: str) -> NextSamples:
        """What follows ``uses`` (``ended_uses``) once the stage gave their first results. ``items`` is
        ``task_items`` at the job's end, and ``trainer`` the trainer's ``train_counts`` key. The end of the same job
        again makes the same samples, and keeps no document that the store holds already."""

    def refresh(self) -> None:
        """Read again what the training keeps from its task store; the stage calls it when it starts. The default
        reads nothing. A read that fails raises ``TaskStoreError``."""
        return

    def take_documents(self) -> tuple[tuple[str, str], ...]:
        """The documents, each a key and its text, that the training kept since the last call for control to write
        to its task store, in order; the default keeps none."""
        return ()

    @abstractmethod
    def tasks_published(self) -> None:
        """A round ended and published train tasks."""

    @abstractmethod
    def status(self) -> Mapping[str, object]:
        """The keys that the stage adds to its status."""


class SingleUseTraining(TaskTraining):
    """Each published train task trains once: the end of its job ends its only use.

    Values: ``refill_tasks`` is a positive int: a round has room only while fewer train tasks than this wait for a
    job. The constructor refuses other values.
    Purpose: ``GeneratedTaskSettings.task_training`` makes it when ``pool_capacity`` is 0.
    """

    def __init__(self, refill_tasks: int) -> None:
        require_integer(refill_tasks, "refill_tasks", minimum=1)
        self.refill_tasks = refill_tasks

    def start_samples(self, items: TaskItems, results: frozenset[str]) -> tuple[TaskToStore, ...]:
        return ()

    def is_idle(self, unfinished: AbstractSet[str]) -> bool:
        """Whether no train task is unfinished: a finished task does not train again."""
        return not unfinished

    def needs_items_for_room(self, unfinished: AbstractSet[str]) -> bool:
        """When fewer than ``refill_tasks`` are unfinished, ``waiting`` is strictly below ``refill_tasks``."""
        return len(unfinished) >= self.refill_tasks

    def has_room(self, unfinished: AbstractSet[str], items: TaskItems, trainer: str) -> bool:
        """Whether fewer than ``refill_tasks`` unfinished train tasks wait: no committed job trained any of their
        samples."""
        waiting = sum(all(stored.train_count(trainer) == 0 for stored in items.get(name, ())) for name in unfinished)
        return waiting < self.refill_tasks

    def ended_uses(
        self, job_id: str, rewards: Mapping[str, Sequence[float]], items: TaskItems, trainer: str
    ) -> tuple[TaskUse, ...]:
        """The use of each task of the ended job, and of an earlier job that a new training start cancelled.

        The candidates are the tasks whose first sample a committed job trained. The job's own tasks are the candidates
        that ``rewards`` names: the rewards of a finished job, or of a job that failed after its rollouts, name each
        of its tasks, with no reward for a task whose rollouts all failed. In ``auto``, a job takes tasks after those
        of the jobs before it, so a candidate before the job's first own task belongs to an earlier job that a new
        training start cancelled, and one after it to a job that started before the stage read this end. The end ends
        the uses of its own tasks and of the candidates before them; the use of a later job's task ends with the end
        of that job. A job whose rewards name tasks but no candidate, such as a job of imported tasks only, ends no
        use, whether it finished or failed: the use of a cancelled job's task waits for the end of a later job that
        trains a task after it. A failed job whose rewards name no task ends the use of every candidate.
        """
        trained = {name: stored[0] for name, stored in items.items() if stored[0].train_count(trainer) > 0}
        first_own = min((sample.sequence for name, sample in trained.items() if name in rewards), default=None)
        return tuple(
            TaskUse(name, job_id, 0, tuple(rewards.get(name) or ()))
            for name, sample in trained.items()
            if not rewards or name in rewards or (first_own is not None and sample.sequence < first_own)
        )

    def reuse_tasks(self, uses: Sequence[TaskUse], items: TaskItems, trainer: str) -> NextSamples:
        return NextSamples()

    def tasks_published(self) -> None:
        return None

    def status(self) -> Mapping[str, object]:
        return {}


__all__ = [
    "TASK_STORE_NAME",
    "NextSamples",
    "SingleUseTraining",
    "TaskItem",
    "TaskItems",
    "TaskToStore",
    "TaskTraining",
    "TaskUse",
    "published_train_tasks",
    "sample_name",
    "task_item",
    "task_items",
    "task_sample_prefix",
    "train_task_names",
]
