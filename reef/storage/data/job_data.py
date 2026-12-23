"""Job data directories: the data of a training job as read-only files that its training component reads.

Reef selects the samples of a job, writes them as a job data directory, and gives the training component the
directory (``TrainingJob.data.path``) and its URI (``TrainingJob.data.uri``). A component that runs the job elsewhere,
such as in a container, mounts or copies the URI there. The directory holds no training request: Reef keeps the
request for its own accounting, and a component reads only the data and the job's parameters.

Format 2 of a directory:

- ``job.json``: ``{"format": 2, "key": str, "sample_count": int, "kind": "trajectory" | "task" | null}``, with
  exactly these keys (``WrittenJobData``, ``job_header``).
- ``samples.jsonl``: one sample per line, in job order, as ``JobData.to_dict`` gives it, except that a task has no
  ``task_path``, and its ``files`` holds ``{"partition", "digest", "name"}``: the directory's name in the task file
  store (``TaskFiles``), and the name of the directory itself.

The directory holds no task files. The task file store keeps the one copy of each task's directory
(``reef.storage.data.tasks.TaskFileStore``).

A job holds a reference to its directory (``JobDataRef``), and the reference copies nothing. A component that trains
in Reef's own process or host reads ``JobDataRef.path`` and ``JobDataRef.task_paths``, or ``JobDataRef.read``. That
read makes the local copy of the directory, and takes each task's local directory from the task file store. A
component that converts each sample on its own reads them one at a time with ``job_data_samples``. A
component that runs the job elsewhere mounts or copies the URI there and takes the task directories from its own
access to the store, by the ``files`` of each line (``job_tasks``). It reads neither path, so Reef makes no local copy
for it. After a copy across storage, it can check the copy against its header (``verify_job_data``).

``key`` is ``job_data_key`` of the samples, so two jobs of the same samples share one directory. A directory does
not change after it is written. Control writes the directory of a job of many samples in batches: several threads
read batches at once, and write their lines in job order (``write_job_data_batches``). The data store keeps the
directories (``JobDirectories.write``), and deletes a directory that no job used for the time to live.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition
from typing import IO, Any

from reef.core.training_request import TrainingRequest
from reef.protocol.samples import (
    FILES_DIGEST_PATTERN,
    SAMPLE_KINDS,
    Sample,
    SampleKind,
    TaskFiles,
    TaskSample,
    sample_from_dict,
    sample_to_dict,
)
from reef.protocol.training.job_data import JobData

JOB_DATA_FORMAT = 2
JOB_FILE = "job.json"
SAMPLES_FILE = "samples.jsonl"
#: The keys of ``job.json``: no more and no fewer.
JOB_HEADER_KEYS = frozenset({"format", "key", "sample_count", "kind"})
#: A job data key: the lowercase hexadecimal SHA-256 of the lines of the samples.
JOB_DATA_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class WrittenSamples:
    """The samples of one job that its ``JobData`` does not hold, because they are already in its data directory.

    Values: ``kind`` is the one kind of every sample, or None when the job has no sample. ``count`` is their
    number, a non-negative int, and it is 0 exactly when ``kind`` is None.

    Purpose: the training pipeline sets ``StoredJobData.written_samples`` when it writes a job's samples in batches, so
    that it holds one batch and not the job (``reef.control.trainers.pipeline``). ``Jobs.job_parameters`` reads the kind
    from it, since it cannot read the samples.
    """

    kind: SampleKind | None
    count: int

    def __post_init__(self) -> None:
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError(f"WrittenSamples.kind must be one of {SAMPLE_KINDS} or None")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError("WrittenSamples.count must be a non-negative int")
        if (self.count == 0) != (self.kind is None):
            raise ValueError("WrittenSamples.count is 0 exactly when its kind is None")

    def to_dict(self) -> dict[str, Any]:
        """``{kind, count}``: the value as JSON values, which ``StoredJobData.to_dict`` holds under ``written_samples``."""
        return {"kind": self.kind, "count": self.count}


@dataclass(frozen=True)
class StoredJobData(JobData):
    """Job data for a batch pipeline whose samples already live in a directory.

    The job still observes the original count and kind. Holding a second
    in-memory copy would defeat batching.
    """

    written_samples: WrittenSamples = field(kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.written_samples, WrittenSamples):
            raise TypeError("StoredJobData requires a WrittenSamples summary")
        if self.samples:
            raise ValueError("JobData holds its samples or names the written ones, not both")

    @property
    def sample_count(self) -> int:
        return self.written_samples.count

    @property
    def sample_kind(self) -> SampleKind | None:
        return self.written_samples.kind

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "written_samples": self.written_samples.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StoredJobData:
        """Read the persisted batch summary, including selections made before a retry."""
        try:
            summary = value["written_samples"]
            body = value["request"]
            request = None if body is None else TrainingRequest.from_json(body, request_id=body["id"])
            return cls(
                value["data_id"],
                tuple(sample_from_dict(item) for item in value["samples"]),
                request=request,
                written_samples=WrittenSamples(summary["kind"], summary["count"]),
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed job data: {exc!r}") from exc


def job_data_kind(data: JobData) -> SampleKind | None:
    """The kind of the samples of ``data``, or None for data without samples; ``ValueError`` for mixed kinds."""
    return data.sample_kind


def sample_line(sample: Sample) -> dict[str, Any]:
    """The line of ``samples.jsonl`` for ``sample``. A task's line names its directory in the task file store in
    place of its local path. ``ValueError`` for a task whose directory the store does not keep."""
    entry = sample_to_dict(sample)
    if isinstance(sample, TaskSample):
        if sample.files is None:
            raise ValueError(f"the task file store does not keep the task directory {sample.task_path}")
        entry = {key: value for key, value in entry.items() if key != "task_path"}
        entry["files"] = {**entry["files"], "name": sample.task_path.name}
    return entry


def sample_lines(data: JobData) -> Iterator[dict[str, Any]]:
    """The lines of ``samples.jsonl`` for ``data``, in job order (``sample_line``). It holds one line at a time: a
    request can name tens of thousands of trajectories, whose content is gigabytes."""
    for sample in data.samples:
        yield sample_line(sample)


def job_data_key(data: JobData) -> str:
    """The SHA-256 of the lines of ``data`` (``sample_lines``): equal for two jobs of the same samples, whatever
    their data IDs and requests. A task's digest stands for its files, so the key reads no task file."""
    digest = hashlib.sha256()
    for entry in sample_lines(data):
        digest.update(key_encoding(entry))
    return digest.hexdigest()


def key_encoding(entry: Mapping[str, Any]) -> bytes:
    """The bytes of the line ``entry`` that a job data key adds to its digest. One definition keeps the key of a
    directory that ``write_job_data_rows`` writes equal to the ``job_data_key`` of the same samples."""
    return json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class WrittenJobData:
    """What one written job data directory holds: the header of the directory, which ``job.json`` stores.

    Values: ``key`` is its ``job_data_key``, 64 lowercase hexadecimal characters. ``sample_count`` is its number of
    samples, a non-negative int and not a bool, and is 0 exactly when ``kind`` is None. ``kind`` is the kind of those
    samples, ``"trajectory"`` or ``"task"``, or None when it has none.

    Purpose: ``write_job_data_rows`` returns it, and ``JobDirectories.write`` reads it to make the
    ``JobDataRef`` of the directory. ``job_header`` reads it back from ``job.json``, and ``read_job_data`` takes the
    default data ID from its key.
    """

    key: str
    sample_count: int
    kind: SampleKind | None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or JOB_DATA_KEY_PATTERN.fullmatch(self.key) is None:
            raise ValueError("WrittenJobData.key must be a SHA-256 digest of 64 lowercase hexadecimal characters")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count < 0:
            raise ValueError("WrittenJobData.sample_count must be a non-negative int")
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError("WrittenJobData.kind must be trajectory, task or None")
        if (self.sample_count == 0) != (self.kind is None):
            raise ValueError("WrittenJobData.sample_count is 0 exactly when its kind is None")


def job_file(written: WrittenJobData) -> bytes:
    """The bytes of ``job.json`` of the directory that ``written`` describes."""
    header = {
        "format": JOB_DATA_FORMAT,
        "key": written.key,
        "sample_count": written.sample_count,
        "kind": written.kind,
    }
    return json.dumps(header).encode("utf-8")


def parse_job_header(text: str, directory: Path) -> WrittenJobData:
    """The header that the text ``text`` of ``job.json`` of the directory ``directory`` holds.

    The text must be one JSON object with exactly the keys ``format``, ``key``, ``sample_count`` and ``kind``.
    ``format`` is the int ``JOB_DATA_FORMAT``, and the other three hold a valid ``WrittenJobData``. ``ValueError``,
    which names ``directory``, for any other text.
    """
    try:
        header = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{directory}/{JOB_FILE} is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{directory}/{JOB_FILE} is not a JSON object")
    format_number = header.get("format")
    if type(format_number) is not int or format_number != JOB_DATA_FORMAT:
        raise ValueError(f"{directory} is no job data directory of format {JOB_DATA_FORMAT}")
    if set(header) != JOB_HEADER_KEYS:
        raise ValueError(f"{directory}/{JOB_FILE} must hold exactly the keys {sorted(JOB_HEADER_KEYS)}")
    try:
        return WrittenJobData(header["key"], header["sample_count"], header["kind"])
    except ValueError as exc:
        raise ValueError(f"{directory}/{JOB_FILE} is malformed: {exc}") from exc


def sample_text(entry: Mapping[str, object], *, sort_keys: bool) -> str:
    """Encode a row in insertion order for serial writes or digest order for batches."""
    return json.dumps(entry, sort_keys=sort_keys, allow_nan=False, separators=(",", ":"))


def decode_samples(lines: Iterable[str], task_paths: Sequence[Path], directory: Path) -> Iterator[Sample]:
    """Restore a local path per task and stream the samples without reading any files."""
    paths = iter(task_paths)
    for line in lines:
        entry = json.loads(line)
        if entry.get("kind") == "task":
            path = next(paths, None)
            if path is None:
                raise ValueError(f"{directory} holds more tasks than the {len(task_paths)} task paths")
            files = {key: value for key, value in entry["files"].items() if key != "name"}
            entry = {**entry, "files": files, "task_path": str(path)}
        try:
            yield sample_from_dict(entry)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed job data: {exc!r}") from exc
    if next(paths, None) is not None:
        raise ValueError(f"{directory} holds fewer tasks than the {len(task_paths)} task paths")


#: The data store's segment store keeps the directory of the key ``k`` as ``job-data/<k>``.
JOB_DATA_PREFIX = "job-data"


def write_job_data_rows(rows: Iterable[Sample], directory: Path) -> WrittenJobData:
    """Write ``rows``, in job order, as a job data directory at ``directory``, which must not exist.

    The function holds one row at a time, so its memory does not grow with the number of rows. It reads ``rows``
    once, and writes the lines and the key of the directory in that one pass. A caller that selects a job's samples
    in batches gives an iterator of them and holds one batch (``reef.control.trainers.pipeline``).

    The function writes a sibling temporary directory and renames it, so a reader never sees part of a directory.
    ``ValueError`` for rows of both kinds of samples, or for a task whose directory the task file store does not
    keep. The directory is not written when a row raises.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        digest = hashlib.sha256()
        sample_count = 0
        kind: SampleKind | None = None
        # One line at a time: the lines of a job of many trajectories are gigabytes.
        with (staged / SAMPLES_FILE).open("w", encoding="utf-8") as lines:
            for sample in rows:
                row_kind: SampleKind = "task" if isinstance(sample, TaskSample) else "trajectory"
                if kind is not None and row_kind != kind:
                    raise ValueError(f"job data at {directory} holds both trajectories and tasks")
                kind = row_kind
                entry = sample_line(sample)
                digest.update(key_encoding(entry))
                lines.write(sample_text(entry, sort_keys=False) + "\n")
                sample_count += 1
        written = WrittenJobData(digest.hexdigest(), sample_count, kind)
        (staged / JOB_FILE).write_bytes(job_file(written))
        os.replace(staged, directory)
        return written
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise


class SampleBatches(ABC):
    """The samples of one job, in job order, in batches that threads can read at once.

    Values: ``batch_count`` is a non-negative int. ``read_batch(index)``, for ``0 <= index < batch_count``, returns
    the samples of the batch ``index``. The job's samples are those of batch 0, then those of batch 1, and so on.
    Reads of different batches can run at once, each in its own thread.

    Purpose: the training pipeline makes it from the plan of a job (``reef.control.trainers.pipeline``), and
    ``write_job_data_batches`` reads each batch once.
    """

    @property
    @abstractmethod
    def batch_count(self) -> int: ...

    @abstractmethod
    def read_batch(self, index: int) -> Sequence[Sample]: ...


def write_job_data_batches(batches: SampleBatches, directory: Path, workers: int) -> WrittenJobData:
    """Write the samples of ``batches``, in job order, as a job data directory at ``directory``, which must not exist.

    ``workers`` threads read and encode batches at once. A thread writes the lines of its batch to ``samples.jsonl``
    and adds them to the key after the thread of the batch before; it holds its batch until then, so at most
    ``workers`` batches are in memory. A line is the JSON of ``sample_line`` with sorted keys, so that a line without
    its newline is its ``key_encoding``, and the key is the ``job_data_key`` of the samples, whatever the batches and
    ``workers``.

    The function writes a sibling temporary directory and renames it, so a reader never sees part of a directory.
    ``ValueError`` for a ``workers`` that is not a positive int, for rows of both kinds of samples, and for a task
    whose directory the task file store does not keep. The first error stops each batch that has not started its
    read, and the function raises the error of the first batch that failed, after every thread ended, and writes no
    directory.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"job data is written by a positive number of workers, got {workers!r}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    digest = hashlib.sha256()
    turn = Condition()
    next_index = 0
    sample_count = 0
    kind: SampleKind | None = None
    failed = False

    def write(index: int, lines_file: IO[bytes]) -> None:
        nonlocal next_index, sample_count, kind, failed
        try:
            if failed:
                return
            lines: list[bytes] = []
            kinds: set[SampleKind] = set()
            for sample in batches.read_batch(index):
                kinds.add("task" if isinstance(sample, TaskSample) else "trajectory")
                entry = sample_line(sample)
                lines.append(sample_text(entry, sort_keys=True).encode())
            with turn:
                turn.wait_for(lambda: failed or next_index == index)
                if failed:
                    return
                if kind is not None:
                    kinds.add(kind)
                if len(kinds) > 1:
                    raise ValueError(f"job data at {directory} holds both trajectories and tasks")
                for line in lines:
                    digest.update(line)
                    lines_file.write(line + b"\n")
                sample_count += len(lines)
                kind = next(iter(kinds), kind)
                next_index += 1
                turn.notify_all()
        except BaseException:
            with turn:
                failed = True
                turn.notify_all()
            raise

    try:
        with (staged / SAMPLES_FILE).open("wb") as lines_file:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job-data") as writers:
                # The pool starts the batches in order, so the batch whose turn it is has always started.
                writes = [writers.submit(write, index, lines_file) for index in range(batches.batch_count)]
            for written_batch in writes:
                written_batch.result()
        written = WrittenJobData(digest.hexdigest(), sample_count, kind)
        (staged / JOB_FILE).write_bytes(job_file(written))
        os.replace(staged, directory)
        return written
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise


def write_job_data(data: JobData, directory: Path) -> WrittenJobData:
    """Write ``data`` as a job data directory at ``directory``, which must not exist (``write_job_data_rows``)."""
    return write_job_data_rows(data.samples, directory)


def job_header(directory: Path) -> WrittenJobData:
    """The header in ``job.json`` of the job data directory ``directory`` (``parse_job_header``). ``ValueError`` for
    another format or a malformed header."""
    return parse_job_header((directory / JOB_FILE).read_text(encoding="utf-8"), directory)


@dataclass(frozen=True)
class JobTask:
    """One task of a job data directory, as its line in ``samples.jsonl`` names it.

    Values: ``files`` names the task's directory in the task file store, and its ``digest`` is 64 lowercase
    hexadecimal characters. ``name`` is the name of the task's directory: one path component that is not empty, not
    ``.`` or ``..``, and holds no ``/``, ``\\`` or NUL character. The files of the task are in the directory ``name``
    of the store's directory of ``files``.

    Purpose: ``job_tasks`` makes it from the lines of a directory. A component that runs the job elsewhere reads it
    to find each task in its own copy of the task file store, such as ``mount / task.files.digest / task.name``.
    """

    files: TaskFiles
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.files, TaskFiles):
            raise TypeError("JobTask.files must be a TaskFiles")
        if FILES_DIGEST_PATTERN.fullmatch(self.files.digest) is None:
            raise ValueError("JobTask.files.digest must be 64 lowercase hexadecimal characters")
        if (
            not isinstance(self.name, str)
            or self.name in ("", ".", "..")
            or any(character in self.name for character in "/\\\0")
        ):
            raise ValueError(f"JobTask.name must be one safe path component, got {self.name!r}")


def job_tasks(directory: Path) -> tuple[JobTask, ...]:
    """Each task of the job data directory ``directory``, in job order; empty for a job of trajectories or of no
    sample. ``ValueError`` for another format, or for a line whose ``files`` is not a valid ``JobTask``."""
    if job_header(directory).kind != "task":
        return ()
    tasks = []
    with (directory / SAMPLES_FILE).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                files = json.loads(line)["files"]
                tasks.append(JobTask(TaskFiles(files["partition"], files["digest"]), files["name"]))
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f"{directory}/{SAMPLES_FILE} line {number} names no valid task: {exc!r}") from exc
    return tuple(tasks)


def job_task_files(directory: Path) -> tuple[TaskFiles, ...]:
    """The name in the task file store of each task of the job data directory ``directory``, in job order.

    Reads only ``partition`` and ``digest`` from each line's ``files`` object, so store-backed reads still accept
    existing task directory names that ``JobTask`` rejects (such as a POSIX name holding ``\\``). ``digest`` must be
    64 lowercase hexadecimal characters. ``ValueError`` for another format or for a line without valid ``partition``
    and ``digest`` fields.
    """
    if job_header(directory).kind != "task":
        return ()
    found = []
    with (directory / SAMPLES_FILE).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                files = json.loads(line)["files"]
                digest = files["digest"]
                if not isinstance(digest, str) or FILES_DIGEST_PATTERN.fullmatch(digest) is None:
                    raise ValueError("digest must be 64 lowercase hexadecimal characters")
                found.append(TaskFiles(files["partition"], digest))
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise ValueError(
                    f"{directory}/{SAMPLES_FILE} line {number} names no valid task files: {exc!r}"
                ) from exc
    return tuple(found)


def verify_job_data(directory: Path) -> WrittenJobData:
    """The header of the job data directory ``directory``, after a check that ``samples.jsonl`` agrees with it.

    The check reads one line at a time. The number of lines must be the header's ``sample_count``, each line's
    ``kind`` must match the header's ``kind``, and the SHA-256 of the ``key_encoding`` of each line, in order, must
    be the header's ``key``. ``ValueError`` for another format, for a line that is not a JSON object, or for a count,
    a kind or a key that differs.

    A component calls it after it copies a directory across storage. Reef's own reads do not call it.
    """
    header = job_header(directory)
    digest = hashlib.sha256()
    sample_count = 0
    with (directory / SAMPLES_FILE).open("rb") as lines:
        for line in lines:
            sample_count += 1
            try:
                entry = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{directory}/{SAMPLES_FILE} line {sample_count} is not JSON: {exc}") from exc
            if not isinstance(entry, dict):
                raise ValueError(f"{directory}/{SAMPLES_FILE} line {sample_count} is not a JSON object")
            if entry.get("kind") != header.kind:
                raise ValueError(
                    f"{directory}/{SAMPLES_FILE} line {sample_count} has kind {entry.get('kind')!r}, "
                    f"and the header names {header.kind!r}"
                )
            digest.update(key_encoding(entry))
    if sample_count != header.sample_count:
        raise ValueError(
            f"{directory}/{SAMPLES_FILE} holds {sample_count} samples, and the header names {header.sample_count}"
        )
    if digest.hexdigest() != header.key:
        raise ValueError(f"the samples of {directory} do not have the key {header.key} of the header")
    return header


def job_data_samples(directory: Path, task_paths: Sequence[Path]) -> Iterator[Sample]:
    """The samples of the job data directory ``directory``, in job order, one at a time. ``task_paths`` holds the
    local directory of each task, in job order (``JobDataRef.task_paths``). The generator holds one line of
    ``samples.jsonl`` at a time, so a component that converts each sample on its own reads a job of gigabytes in
    the memory of one sample.

    ``ValueError`` for another format, for a malformed line, or for a count of ``task_paths`` that is not the count
    of the tasks. The generator checks the format before the first sample, and a short count of tasks after the
    last one.
    """
    job_header(directory)
    with (directory / SAMPLES_FILE).open(encoding="utf-8") as lines:
        yield from decode_samples(lines, task_paths, directory)


def read_job_data(directory: Path, task_paths: Sequence[Path], data_id: str | None = None) -> JobData:
    """The ``JobData`` of the job data directory ``directory``, without a request: its samples
    (``job_data_samples``) in memory. The data's ID is ``data_id``, or the directory's key.

    ``ValueError`` as ``job_data_samples`` raises it.
    """
    header = job_header(directory)
    return JobData(data_id or header.key, tuple(job_data_samples(directory, task_paths)))


class JobDataReader(ABC):
    """Gives the local copies of what a job data reference names.

    Operations:

    * ``job_directory(uri)`` returns a local directory with the files of the job data directory at ``uri``.
      A reader of a remote store copies them; a second call for the same URI copies nothing.
      ``FileNotFoundError`` when no complete directory is at ``uri``.
    * ``job_task_paths(directory)`` returns the local directory of each task of the job data directory
      ``directory``, in job order, and nothing for a directory of trajectories. A reader of a remote store copies
      the directories that it does not hold. ``TaskStoreError`` for a task whose files the store does not hold.

    Purpose: ``JobDataRef`` holds the reader of its directory. ``JobDirectories`` is the reader of the references that
    it makes, and ``LocalJobData`` the reader in a process that has no data store.
    """

    @abstractmethod
    def job_directory(self, uri: str) -> Path: ...

    @abstractmethod
    def job_task_paths(self, directory: Path) -> tuple[Path, ...]: ...


@dataclass(frozen=True)
class LocalJobData(JobDataReader):
    """The reader of one job data directory whose local copies exist.

    Values: ``path`` is the local job data directory, and ``task_paths`` the local directory of each of its tasks,
    in job order. Both operations return these for every argument.
    Purpose: a job process that has no data store reads its job with it; the component that started the process
    wrote both in the job's file (``reef.train.local_jobs``).
    """

    path: Path
    task_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise TypeError("LocalJobData.path must be a Path")
        if not isinstance(self.task_paths, tuple) or any(not isinstance(path, Path) for path in self.task_paths):
            raise TypeError("LocalJobData.task_paths must be a tuple of Path")

    def job_directory(self, uri: str) -> Path:
        return self.path

    def job_task_paths(self, directory: Path) -> tuple[Path, ...]:
        return self.task_paths


@dataclass(frozen=True)
class JobDataRef:
    """The job data directory of one training job, by reference.

    Values: ``uri`` is the URI that the store gives the directory. ``key`` is the directory's ``job_data_key``, by
    which the store records the directory's use. ``data_id`` is the ``JobData.data_id`` of the job's data,
    ``sample_count`` its number of samples, and ``kind`` the kind of its samples, or None without samples.
    ``reader`` gives the local copies; two references that differ only in it are equal.

    Operations: a value copies nothing when it is made. ``path`` is a local directory with the files of the
    directory, from ``reader.job_directory(uri)``. ``task_paths`` holds the local directory of each task of the
    data, in job order, from ``reader.job_task_paths(path)``; it is empty for data without tasks. ``read`` gives
    the ``JobData`` of both. Each of the three can copy files from a remote store, and raises what the reader raises.

    Purpose: ``TrainingJob.data`` holds it. The jobs queue keeps it as ``to_dict`` gives it. A component that runs
    the job elsewhere reads ``uri`` only.
    """

    uri: str
    key: str
    data_id: str
    sample_count: int
    kind: SampleKind | None
    reader: JobDataReader = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.uri, str) or not self.uri:
            raise ValueError("JobDataRef.uri must be a non-empty string")
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("JobDataRef.key must be a non-empty string")
        if not isinstance(self.reader, JobDataReader):
            raise TypeError("JobDataRef.reader must be a JobDataReader")
        if not isinstance(self.data_id, str) or not self.data_id:
            raise ValueError("JobDataRef.data_id must be a non-empty string")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count < 0:
            raise ValueError("JobDataRef.sample_count must be a non-negative int")
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError("JobDataRef.kind must be trajectory, task or None")

    @property
    def path(self) -> Path:
        """A local directory with the files of the job data directory."""
        return self.reader.job_directory(self.uri)

    @property
    def task_paths(self) -> tuple[Path, ...]:
        """The local directory of each task of the data, in job order."""
        return self.reader.job_task_paths(self.path)

    def read(self) -> JobData:
        """The job's data, with each task at its local directory (``read_job_data``)."""
        path = self.path
        return read_job_data(path, self.reader.job_task_paths(path), self.data_id)

    def to_dict(self) -> dict[str, Any]:
        """``{data_id, uri, key, sample_count, kind}``: the reference without its reader."""
        return {
            "data_id": self.data_id,
            "uri": self.uri,
            "key": self.key,
            "sample_count": self.sample_count,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], reader: JobDataReader) -> JobDataRef:
        """The reference that ``to_dict`` wrote, with ``reader``; ``ValueError`` for another value."""
        try:
            return cls(value["uri"], value["key"], value["data_id"], value["sample_count"], value["kind"], reader)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed job data reference: {exc!r}") from exc


__all__ = [
    "JOB_DATA_FORMAT",
    "JOB_DATA_PREFIX",
    "JOB_FILE",
    "SAMPLES_FILE",
    "JobDataReader",
    "JobDataRef",
    "JobTask",
    "LocalJobData",
    "SampleBatches",
    "WrittenJobData",
    "job_data_key",
    "job_data_kind",
    "job_data_samples",
    "job_file",
    "job_header",
    "job_task_files",
    "job_tasks",
    "key_encoding",
    "read_job_data",
    "sample_line",
    "sample_lines",
    "verify_job_data",
    "write_job_data",
    "write_job_data_batches",
    "write_job_data_rows",
]
