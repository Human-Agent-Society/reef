"""Storage contracts and values for the published Harbor tasks of a scenario.

A task store holds published tasks, each in the train or eval split. A
samples class generates them. The stage saves each generation job in
the store before any rollout. A generation holds its source record ids and the
directories of its candidate tasks. Each candidate then gets one outcome: the
stage publishes it to a split, or rejects it with a reason.

The stage chooses the split. The store keeps it and refuses writes that
conflict with it.

A task is a Harbor task directory. Its files can be text or binary, so they
are not in the database. The database keeps the state of the store and
the digest of each task directory. A ``TaskFileStore`` keeps the files under
that digest. The same files always give the same digest, so a repeated save
changes nothing. A deployment selects the file store in
``storage.task_file_backend``: ``local`` selects :class:`LocalTaskFileStore`,
and a plugin reference selects another subclass of :class:`TaskFileStore`.

A client that writes a task directory into the task file store itself computes
the digest with :class:`TaskDirectoryDigest`, one file at a time, in the order of
``task_file_order``. Every client checks a task's files against the same limits
(``task_limit_errors``, or ``TaskLimitChecker`` while it reads an archive): ``MAX_TASK_FILE_BYTES`` for one file,
``MAX_TASK_DIRECTORY_ENTRIES`` for the entries of one directory, and
``MAX_TASK_FILES`` for the files of one task.

A store also keeps documents that the stage writing the store saves under
keys of its own. The store keeps each
document as text and does not read it. A document is written once. A state
document is a second kind of document: its key can be written again and
removed. The stage keeps there the state that changes in place, such as the
state of its task generator.

A task store belongs to a scenario session. Archiving the scenario retires its
task stores and task files with its records and commits. Record retention
does not delete tasks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from reef.core.errors import MissingResourceError
from reef.core.plugins import Plugin
from reef.protocol.base import ReefError
from reef.protocol.samples import TaskFiles

SplitName = Literal["train", "eval"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "eval")

#: The most bytes of one file of a task: the hard limit of one file on the Hugging Face Hub (500 GB).
MAX_TASK_FILE_BYTES = 500 * 1000**3
#: The most entries, files and directories, directly in one directory of a task: the Hugging Face Hub's limit.
MAX_TASK_DIRECTORY_ENTRIES = 10_000
#: The most files in one task.
MAX_TASK_FILES = 100_000
#: The bytes that ``files_digest`` reads from a file at a time.
DIGEST_CHUNK_BYTES = 1024 * 1024
#: The kinds of ``TaskLimitError``, in the order that ``task_limit_errors`` returns them.
TaskLimitCode = Literal["file_too_large", "too_many_entries", "too_many_files"]
TASK_LIMIT_CODES: tuple[TaskLimitCode, ...] = ("file_too_large", "too_many_entries", "too_many_files")


class TaskStoreError(ReefError):
    """A write conflicts with the stored state, or it names state that the store does not hold."""


class TaskConflictError(TaskStoreError):
    """A task name is already published with different files or in the other split.

    Its code is ``task_conflict``.
    """

    code = "task_conflict"


class TaskFilesNotFoundError(TaskStoreError, MissingResourceError):
    """A partition of the task file store holds no complete task directory of a digest and a name.

    Its code is ``task_files_not_found``.
    """

    code = "task_files_not_found"


@dataclass(frozen=True)
class TaskCandidate:
    """One candidate task of a generation, and its outcome.

    Values: ``(name, files_digest, split, error)`` is a candidate if and only if
    ``name`` is a non-empty string, ``files_digest`` is the digest of the
    candidate's task directory in the task file store, ``split`` is ``train``,
    ``eval`` or ``None``, and ``split`` and ``error`` are not both set. A
    published candidate has a ``split``. A rejected candidate has a non-empty
    ``error``, the reason. A pending candidate has neither.

    Purpose: ``TaskStore`` makes it in ``GenerationState.candidates``. The
    samples class reads the task directory (``TaskStore.path``) and the
    outcome, to validate, publish or run the candidate, also after a restart.
    """

    name: str
    files_digest: str
    split: SplitName | None = None
    error: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.files_digest:
            raise ValueError("a candidate needs a name and a files digest")
        if self.split is not None and self.split not in SPLIT_NAMES:
            raise ValueError("split must be 'train', 'eval' or None")
        if self.split is not None and self.error:
            raise ValueError("a published candidate has no error")

    @property
    def is_pending(self) -> bool:
        return self.split is None and not self.error

    def to_json(self) -> dict[str, str | None]:
        """This candidate as a JSON object, which ``from_json`` reads back."""
        return {"name": self.name, "files_digest": self.files_digest, "split": self.split, "error": self.error}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> TaskCandidate:
        """The candidate that ``to_json`` wrote. ``KeyError`` or ``ValueError`` for a malformed value."""
        return cls(value["name"], value["files_digest"], value["split"], value["error"])


@dataclass(frozen=True)
class GenerationState:
    """The checkpoint of one generation job.

    ``candidates`` is ``None`` until the stage saves them. An empty tuple
    means that the job produced no candidate.
    """

    generation: int
    source_record_ids: tuple[str, ...]
    candidates: tuple[TaskCandidate, ...] | None = None
    is_complete: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        record_ids = self.source_record_ids
        if (
            not isinstance(record_ids, tuple)
            or any(not isinstance(record_id, str) or not record_id for record_id in record_ids)
            or len(set(record_ids)) != len(record_ids)
        ):
            raise ValueError("source_record_ids must be a tuple of distinct non-empty strings")
        if self.is_complete and (self.candidates is None or self.pending_indices):
            raise ValueError("a complete generation has an outcome for each candidate")

    @property
    def pending_indices(self) -> tuple[int, ...]:
        """The indices of the candidates that have no outcome. The stage validates these, also after a restart."""
        return tuple(index for index, candidate in enumerate(self.candidates or ()) if candidate.is_pending)

    def to_json(self) -> dict[str, Any]:
        """This checkpoint as a JSON object, which ``from_json`` reads back; ``candidates`` is null until they are
        saved."""
        return {
            "generation": self.generation,
            "source_record_ids": list(self.source_record_ids),
            "candidates": None if self.candidates is None else [candidate.to_json() for candidate in self.candidates],
            "is_complete": self.is_complete,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> GenerationState:
        """The checkpoint that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed
        value."""
        candidates = value["candidates"]
        return cls(
            value["generation"],
            tuple(value["source_record_ids"]),
            None if candidates is None else tuple(TaskCandidate.from_json(candidate) for candidate in candidates),
            value["is_complete"],
        )


@dataclass(frozen=True)
class StoredTask:
    """A published task and its split: the first candidate that published its name.

    Values: ``(name, split, files_digest)`` is a stored task if and only if
    ``name`` is a non-empty string, ``split`` is ``train`` or ``eval``, and
    ``files_digest`` is the digest of the task directory in the task file
    store. The directory has the name ``name``.

    Purpose: ``TaskStore.tasks`` makes it from the candidates. The caller reads ``split``, and gives
    ``files_digest`` to ``TaskStore.path`` to get the task directory.
    """

    name: str
    split: SplitName
    files_digest: str

    def __post_init__(self) -> None:
        if not self.name or self.split not in SPLIT_NAMES or not self.files_digest:
            raise ValueError("a stored task needs a name, the split 'train' or 'eval', and a files digest")

    def to_json(self) -> dict[str, str]:
        """This task as a JSON object, which ``from_json`` reads back."""
        return {"name": self.name, "split": self.split, "files_digest": self.files_digest}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> StoredTask:
        """The task that ``to_json`` wrote. ``KeyError`` or ``ValueError`` for a malformed value."""
        return cls(value["name"], value["split"], value["files_digest"])


class TaskStoreReads(ABC):
    """The reads of one named task store of a scenario: its generations, published tasks and documents.

    Operations: each read returns the store's current value and changes nothing, as ``TaskStore`` defines it.
    Purpose: ``TaskStore`` is one; a process that only reads a store, such as recipe code, reads through one that the
    data service answers (``GET /reef/scenarios/{scenario}/task-store``) instead of opening the store.
    """

    @abstractmethod
    def generations(self) -> tuple[GenerationState, ...]:
        """Return all generation checkpoints in generation order."""

    def generation(self, generation: int) -> GenerationState | None:
        """Return the checkpoint of one generation, or ``None`` if the generation does not exist. This reads all
        ``generations``; a store that reads one generation faster overrides it."""
        return next((state for state in self.generations() if state.generation == generation), None)

    @abstractmethod
    def tasks(self, *, split: SplitName | None = None) -> tuple[StoredTask, ...]:
        """Return the published tasks in generation and candidate order, optionally of one split."""

    def generations_and_tasks(
        self, *, split: SplitName | None = None
    ) -> tuple[tuple[GenerationState, ...], tuple[StoredTask, ...]]:
        """Return ``(generations(), tasks(split=split))``; remote readers fetch both in one request."""
        return self.generations(), self.tasks(split=split)

    @abstractmethod
    def documents(self) -> Mapping[str, str]:
        """Return ``D``: every saved document by its key."""

    @abstractmethod
    def state_document(self, key: str) -> str | None:
        """Return ``S(key)``, or ``None`` if ``S`` has no document of ``key``."""

    @abstractmethod
    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        """Return the keys of ``S`` that start with ``prefix``, in increasing string order."""

    def state_documents(self, *, prefix: str = "", nested: bool = True) -> Mapping[str, str]:
        """Return the documents of ``S`` whose keys start with ``prefix``, by key, in increasing string order of the
        keys. When ``nested`` is false, leave out each key that has a ``/`` after ``prefix``. This reads each document
        on its own; a store that reads them together overrides it."""
        keys = self.state_document_keys(prefix=prefix)
        found = ((key, self.state_document(key)) for key in keys if nested or "/" not in key[len(prefix) :])
        return {key: document for key, document in found if document is not None}

    def latest_state_documents(self, *, prefix: str, count: int) -> Mapping[str, str]:
        """Return the last ``count`` entries of ``state_documents(prefix=prefix)``, or all of them when it has fewer.
        ``count`` is an integer from 1. This reads all of ``state_documents``; a store that reads the last ones alone
        overrides it."""
        return dict(list(self.state_documents(prefix=prefix).items())[-count:])


class TaskStore(TaskStoreReads):
    """The generations, published tasks and documents of one named store of a scenario.

    Values: the state of a store is a triple ``(G, D, S)``. ``G`` is a finite
    sequence of generations in increasing ``generation``, each with its
    candidates and their outcomes. ``D : K ⇀ Str`` maps non-empty keys to
    documents, each key written once. Nothing is removed from ``G`` or ``D``.
    ``S : K ⇀ Str`` maps non-empty keys to state documents. A key of ``S``
    can be written again and removed. ``D`` and ``S`` have separate keys: a
    write to one does not change the other.
    The published tasks are the candidates with a split, in generation and
    candidate order, each name once: the first candidate that published it.
    Candidates that publish one name have the same files and split.

    Purpose: a samples class writes its generations and publishes their
    candidates. Readers take the published tasks of a split (``tasks``) and their
    directories (``path``). The stage that writes the store keeps its own
    durable state about its tasks in ``D``. It keeps the state that changes in
    place in ``S``, such as the state of its task generator. The store does
    not interpret a document of ``D`` or ``S``.

    The task files of the scenario are not part of the triple. They hold the
    directory of each candidate, and each directory that ``write_files`` saved,
    by the digest of its files.

    A store is part of a scenario session and closes with it. Each write is
    durable when it returns. An identical retry of a write changes nothing.
    Each write is atomic, so writers may run on several threads.
    """

    @abstractmethod
    def begin_generation(self, *, generation: int, source_record_ids: tuple[str, ...]) -> GenerationState:
        """Create the checkpoint of a generation, or return the checkpoint on a retry.

        Raises ``TaskStoreError`` if the generation exists with other source record ids.
        """

    @abstractmethod
    def write_candidates(self, *, generation: int, directories: tuple[Path, ...]) -> GenerationState:
        """Save a copy of each candidate task directory of a generation, in order, before validation or rollouts.

        The name of a candidate is the name of its directory. Raises
        ``TaskStoreError`` if the generation does not exist or has other
        candidates, or if a directory holds an entry that is not a file or a
        directory.
        """

    @abstractmethod
    def publish_task(self, *, generation: int, index: int, split: SplitName) -> StoredTask:
        """Publish one candidate to ``split`` and return the published task.

        Each task name is published once. A later candidate with the same
        files must give the same split. The method then returns the published
        task.

        Raises ``TaskConflictError`` if the name is published with other files or
        in the other split. Raises ``TaskStoreError`` if the candidate does not
        exist or is rejected.
        """

    @abstractmethod
    def reject_task(self, *, generation: int, index: int, reason: str) -> None:
        """Save the rejection of one candidate.

        Raises ``TaskStoreError`` if the candidate does not exist or has another outcome.
        """

    @abstractmethod
    def complete_generation(self, *, generation: int) -> GenerationState:
        """Mark a generation complete. Raises ``TaskStoreError`` if a candidate has no outcome."""

    @abstractmethod
    def write_document(self, *, key: str, document: str) -> None:
        """Save ``document`` under ``key``: after the call, ``D(key) = document``.

        An identical retry changes nothing. Raises ``TaskStoreError`` if ``key``
        is empty, or if ``D(key)`` is already another document.
        """

    @abstractmethod
    def write_state_document(self, *, key: str, document: str) -> None:
        """Save ``document`` under ``key`` in ``S``: after the call, ``S(key) = document``.

        The call replaces an earlier document of ``key``. Raises
        ``TaskStoreError`` if ``key`` is empty.
        """

    @abstractmethod
    def delete_state_document(self, *, key: str) -> None:
        """Remove ``key`` from ``S``: after the call, ``S`` has no document of ``key``.

        A key that ``S`` does not hold changes nothing.
        """

    @abstractmethod
    def write_files(self, directory: Path) -> str:
        """Save a copy of ``directory`` in the task files of the scenario and return the digest of its files.

        ``path`` returns the copy by this digest. The call does not change
        ``(G, D, S)``: the caller keeps the digest, for example in a state
        document. The copy is durable when the method returns, and a repeated
        save changes nothing. Raises ``TaskStoreError`` if ``directory`` holds
        an entry that is not a file or a directory.
        """

    @abstractmethod
    def path(self, files_digest: str) -> Path:
        """Return the local directory of a candidate, a published task or a ``write_files`` call, by its ``files_digest``.

        The caller must not change the directory. Raises ``TaskStoreError`` if
        the scenario holds no files of ``files_digest``.
        """

    @abstractmethod
    def task_files(self, files_digest: str) -> TaskFiles:
        """Return the name in the task file store of the directory that ``path`` returns for ``files_digest``.

        A job data directory names a task by it. The call does not check that the store holds the digest.
        """


def check_task_store_name(name: str) -> None:
    """Reject the private command journal, including a component's journal, in recipe and client reads."""
    if not isinstance(name, str) or not name:
        raise ValueError("a task store name must be a non-empty string")
    if name.rsplit("/", 1)[-1] == "recipe-journal":
        raise TaskStoreError("this store name is reserved for Control")


class TaskReads(ABC):
    """Opens the reads of the task stores of one scenario by name.

    Purpose: control gives one to the stages of a scenario's trainers (``PipelineContext.task_reads``): the
    scenario's ``TaskStorage`` in one process, or the data service's reads of the stores
    (``reef.storage.scenario.data_service.ServiceTaskReads``).
    """

    @abstractmethod
    def open(self, name: str) -> TaskStoreReads:
        """The reads of the task store ``name``. A store that holds nothing yet is empty."""


class TaskStorage(TaskReads):
    """Opens the task stores of one scenario by name."""

    @abstractmethod
    def open(self, name: str) -> TaskStore:
        """Open the task store ``name``. A store that holds nothing yet is empty.

        Each samples class uses its own ``name``.
        """


class ComponentTaskReads(TaskReads):
    """Opens the reads of the task stores of one component under ``<component>/<name>``, as
    ``ComponentTaskStorage`` opens the stores."""

    def __init__(self, reads: TaskReads, component: str) -> None:
        self.reads = reads
        self.component = component

    def open(self, name: str) -> TaskStoreReads:
        return self.reads.open(f"{self.component}/{name}")


class ComponentTaskStorage(TaskStorage):
    """Opens the task stores of one component under ``<component>/<name>``, so components never share a store.

    The scenario's imported tasks are not a task store: every component reads them from the scenario's sample
    store.
    """

    def __init__(self, storage: TaskStorage, component: str) -> None:
        self.storage = storage
        self.component = component

    def open(self, name: str) -> TaskStore:
        return self.storage.open(f"{self.component}/{name}")


class TaskFileStore(Plugin, ABC):
    """Keeps the directory of each saved candidate, published task and imported task, addressed by the digest of its files.

    The store also keeps each directory that ``TaskStore.write_files`` saved.
    The scenario storage owns the store and closes it.

    The store keeps its files in partitions: one for each scenario, under the scenario's name, and
    ``data/<owner>`` (``reef.storage.data.item_kinds.task_partition``) for the task items of each data owner.
    The ``partition`` argument of each method names a partition of either kind. The partitions are apart, so that
    ``archive`` retires the files of one scenario with the scenario.
    """

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any], *, directory: Path) -> Self:
        """Build the store that a deployment names.

        ``config`` is the configuration of the plugin. ``directory`` is
        ``storage.task_file_dir``. A local store keeps the files there. A
        remote store can use it as a local cache.
        """

    @abstractmethod
    def write(self, partition: str, source: Path) -> str:
        """Save a copy of the task directory ``source`` and return the digest of its files, ``files_digest(source)``.

        The copy is durable when the method returns. Raises ``TaskStoreError``
        if ``source`` holds an entry that is not a file or a directory.
        """

    @abstractmethod
    def path(self, partition: str, digest: str) -> Path:
        """Return a local task directory with the files of ``digest``.

        The directory has the name of the saved source directory. The caller
        must not change it. Raises ``TaskStoreError`` if the store does not
        hold the digest.
        """

    def stored_path(self, partition: str, digest: str) -> Path:
        """Return a local task directory with the files of ``digest`` as ``write`` saved them.

        A store whose ``path`` gives a view of the files for trials overrides this method. Such a view can rewrite
        files, or wait until a build makes something that the trials need. A template build reads this directory,
        because the build makes that thing itself. The default is ``path``. Raises ``TaskStoreError`` if the store
        does not hold the digest.
        """
        return self.path(partition, digest)

    def hold(self, path: Path) -> AbstractContextManager[None]:
        """Keep ``path``, a directory that ``path`` returned, on disk until the block ends.

        A reader that uses a directory for long, such as an evaluation trial, holds it. The default holds nothing:
        it is for a store whose directories stay. A store that removes the directories of its local cache overrides
        this method, and removes no held directory.
        """
        return nullcontext()

    @abstractmethod
    def contains(self, partition: str, digest: str, name: str) -> bool:
        """Return whether ``partition`` holds a complete task directory named ``name`` with the files of ``digest``.

        ``partition`` is a scenario, or the partition of a data owner (``reef.storage.data.item_kinds.task_partition``).
        A client can write a directory into the store itself, in the layout of the store: the directory is complete
        when the client has written its last part. When the call returns True, ``path(partition, digest)``
        returns the directory. The call does not read the files or check their digest. Raises ``ValueError`` if
        ``digest`` does not match ``FILES_DIGEST_PATTERN``.
        """

    @abstractmethod
    def archive(self, partition: str) -> tuple[str, ...]:
        """Retire the files of ``partition`` and return the locations of the archive.

        The store moves the files out of ``partition`` into an archive. A partition without files gives ``()``. The
        scenario storage calls it with the name of a scenario when it archives that scenario.
        """

    def close(self) -> None:
        """Release the resources of the store. A second call does nothing. The default holds none."""
        return


__all__ = [
    "MAX_TASK_DIRECTORY_ENTRIES",
    "MAX_TASK_FILES",
    "MAX_TASK_FILE_BYTES",
    "TASK_LIMIT_CODES",
    "ComponentTaskReads",
    "ComponentTaskStorage",
    "GenerationState",
    "SplitName",
    "StoredTask",
    "TaskCandidate",
    "TaskConflictError",
    "TaskFileStore",
    "TaskFilesNotFoundError",
    "TaskLimitCode",
    "TaskReads",
    "TaskStorage",
    "TaskStore",
    "TaskStoreError",
    "TaskStoreReads",
    "check_task_store_name",
]
