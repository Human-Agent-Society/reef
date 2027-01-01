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

Format 3 is the format of a job that trains a trajectory more than once. ``samples.jsonl`` holds each trajectory once,
and the line of a trajectory that trains ``n > 1`` times has the key ``"repeat": n``. ``job.json`` has the further key
``line_count``, the number of lines, and its ``sample_count`` counts each time that a trajectory trains. A directory
whose lines all train once has format 2. A reader of format 2 refuses format 3, so it cannot train too little without
an error. ``job_data_rows`` gives each line once with its count, for a component that repeats by index.
``job_data_samples`` and ``read_job_data`` give a sample as often as it trains.

Format 4 is the format of a job with a trajectory that holds an image (``JobData.modalities`` has ``image``).
``job.json`` always has ``line_count``, and a line can have ``repeat``, as in format 3. A reader of an earlier format refuses format 4, so a
training image that drops images cannot train on the text that remains. A reader of format 4 trains on each image, or
refuses the job or the trajectory.

The directory holds no task files. The task file store keeps the one copy of each task's directory
(``reef.storage.data.tasks.TaskFileStore``).

A job holds a reference to its directory (``JobDataRef``), and the reference copies nothing. A component that trains
in Reef's own process or host reads ``JobDataRef.path`` and ``JobDataRef.task_paths``, or ``JobDataRef.read``. That
read makes the local copy of the directory, and takes each task's local directory from the task file store. A
component that converts each sample on its own reads them one at a time with ``job_data_samples``. A
component that runs the job elsewhere mounts or copies the URI there and takes the task directories from its own
access to the store, by the ``files`` of each line (``job_tasks``). It reads neither path, so Reef makes no local copy
for it. After a copy across storage, it can check the copy against its header (``verify_job_data``).

``key`` is the canonical ``job_data_key`` of the samples. Two trajectory jobs share a directory only when the
serialized samples also agree in object order, since that order affects template rendering. A directory is immutable.
Control writes the directory of a job of many samples in batches: several threads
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
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Condition
from typing import IO, Any

from reef.protocol.samples import (
    FILES_DIGEST_PATTERN,
    SAMPLE_KINDS,
    Sample,
    SampleKind,
    TaskFiles,
    TaskSample,
    TrajectorySample,
    sample_from_dict,
    sample_to_dict,
)
from reef.protocol.training.job_data import JobData, sample_modalities
from reef.protocol.training.modalities import TEXT_AND_IMAGES, TEXT_ONLY, check_modalities

JOB_DATA_FORMAT = 2
#: The format of a directory with a trajectory that trains more than once.
REPEATED_JOB_DATA_FORMAT = 3
#: The format of a directory with a trajectory that holds an image.
IMAGE_JOB_DATA_FORMAT = 4
JOB_DATA_FORMATS = (JOB_DATA_FORMAT, REPEATED_JOB_DATA_FORMAT, IMAGE_JOB_DATA_FORMAT)
JOB_FILE = "job.json"
SAMPLES_FILE = "samples.jsonl"
#: The keys of ``job.json``: no more and no fewer.
JOB_HEADER_KEYS = frozenset({"format", "key", "sample_count", "kind"})
#: The key of ``job.json`` that the formats after ``JOB_DATA_FORMAT`` add, and that of a repeated line of
#: ``samples.jsonl``.
LINE_COUNT_KEY = "line_count"
REPEAT_KEY = "repeat"
#: A job data key: the lowercase hexadecimal SHA-256 of the lines of the samples.
JOB_DATA_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class JobRow:
    """One line of ``samples.jsonl``: a sample, and the number of times that the job trains it.

    Values: ``sample`` is the sample. ``repeat`` is a positive int and not a bool, and is 1 for a task.
    Purpose: ``job_data_rows`` makes it. A component that repeats a sample by index reads it, so that it converts and
    keeps the sample once.
    """

    sample: Sample
    repeat: int = 1

    def __post_init__(self) -> None:
        if type(self.repeat) is not int or self.repeat < 1:
            raise ValueError(f"JobRow.repeat must be a positive int, got {self.repeat!r}")
        if self.repeat > 1 and not isinstance(self.sample, TrajectorySample):
            raise ValueError("only a trajectory can train more than once in one job")


def repeated_sample(sample: Sample, copy: int, reserved: Collection[str] = ()) -> Sample:
    """``sample`` as the job trains it for the time ``copy``, counted from 0. The result shares the document of
    ``sample``. A later copy of a comparison group is a group of its own, because the trajectories of one group are
    contiguous in a job (``trajectory_groups``). ``reserved`` holds original group names that a copy could reuse."""
    if copy == 0 or not isinstance(sample, TrajectorySample) or sample.group_id is None:
        return sample
    digest = hashlib.sha256(f"{copy}\0{sample.group_id}".encode()).hexdigest()
    name = f"{sample.group_id}#{copy + 1}:{digest}"
    # A previous job's generated name can be an original name in this job. Appending '#' cannot collide with
    # another generated name: removing all trailing '#' recovers the original stem, copy number and digest.
    while name in reserved:
        name += "#"
    return replace(sample, group_id=name)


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


def trajectory_directory_key(data: JobData) -> str | None:
    """The SHA-256 of the actual lines of a trajectory job, matching the batch writer. Other jobs use their key."""
    if data.sample_kind != "trajectory":
        return None
    digest = hashlib.sha256()
    for entry in sample_lines(data):
        digest.update((sample_text(entry) + "\n").encode())
    return digest.hexdigest()


def key_encoding(entry: Mapping[str, Any]) -> bytes:
    """The bytes of the line ``entry`` that a job data key adds to its digest. One definition keeps the key of a
    directory that ``write_job_data_rows`` writes equal to the ``job_data_key`` of the same samples."""
    return json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class WrittenJobData:
    """What one written job data directory holds: the header of the directory, which ``job.json`` stores.

    Values: ``key`` is its ``job_data_key``, 64 lowercase hexadecimal characters. ``sample_count`` is its number of
    samples, each counted as often as it trains, a non-negative int and not a bool, and is 0 exactly when ``kind`` is
    None. ``kind`` is the kind of those samples, ``"trajectory"`` or ``"task"``, or None when it has none.
    ``line_count`` is the number of lines of ``samples.jsonl``, an int and not a bool from 1 to ``sample_count`` for a
    directory with samples. It is ``sample_count`` exactly when no sample repeats, and None stands for that.
    ``modalities`` is ``JobData.modalities`` of those samples: only trajectories have more than ``text``.

    Purpose: ``write_job_data_rows`` returns it, and ``JobDirectories.write`` reads it to make the
    ``JobDataRef`` of the directory. ``job_header`` reads it back from ``job.json``, and ``read_job_data`` takes the
    default data ID from its key.
    """

    key: str
    sample_count: int
    kind: SampleKind | None
    line_count: int | None = None
    modalities: frozenset[str] = TEXT_ONLY
    #: A batch writer also gives the store the digest of the exact trajectory bytes. It is outside the header.
    sample_digest: str | None = field(default=None, kw_only=True, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or JOB_DATA_KEY_PATTERN.fullmatch(self.key) is None:
            raise ValueError("WrittenJobData.key must be a SHA-256 digest of 64 lowercase hexadecimal characters")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count < 0:
            raise ValueError("WrittenJobData.sample_count must be a non-negative int")
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError("WrittenJobData.kind must be trajectory, task or None")
        if (self.sample_count == 0) != (self.kind is None):
            raise ValueError("WrittenJobData.sample_count is 0 exactly when its kind is None")
        if self.line_count is None:
            object.__setattr__(self, "line_count", self.sample_count)
        elif type(self.line_count) is not int or not min(self.sample_count, 1) <= self.line_count <= self.sample_count:
            raise ValueError("WrittenJobData.line_count must be an int from 1 to its sample_count")
        if self.line_count != self.sample_count and self.kind != "trajectory":
            raise ValueError("only trajectories can train more than once in one job")
        check_modalities(self.modalities, "WrittenJobData.modalities")
        if self.modalities != TEXT_ONLY and self.kind != "trajectory":
            raise ValueError("only trajectories hold images")

    @property
    def repeats(self) -> bool:
        """Whether a sample trains more than once."""
        return self.line_count != self.sample_count

    @property
    def format(self) -> int:
        """The format of the directory, one of ``JOB_DATA_FORMATS``."""
        if "image" in self.modalities:
            return IMAGE_JOB_DATA_FORMAT
        return REPEATED_JOB_DATA_FORMAT if self.repeats else JOB_DATA_FORMAT


def job_file(written: WrittenJobData) -> bytes:
    """The bytes of ``job.json`` of the directory that ``written`` describes."""
    header = {
        "format": written.format,
        "key": written.key,
        "sample_count": written.sample_count,
        "kind": written.kind,
        **({} if written.format == JOB_DATA_FORMAT else {LINE_COUNT_KEY: written.line_count}),
    }
    return json.dumps(header).encode("utf-8")


def parse_job_header(text: str, directory: Path) -> WrittenJobData:
    """The header that the text ``text`` of ``job.json`` of the directory ``directory`` holds.

    The text must be one JSON object with exactly the keys ``format``, ``key``, ``sample_count`` and ``kind``, and
    ``line_count`` in each format after ``JOB_DATA_FORMAT``. ``format`` is an int of ``JOB_DATA_FORMATS``, the one
    that ``job_file`` gives the other keys, which hold a valid ``WrittenJobData``. ``ValueError``, which names ``directory``, for any other text.
    """
    try:
        header = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{directory}/{JOB_FILE} is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{directory}/{JOB_FILE} is not a JSON object")
    format_number = header.get("format")
    if type(format_number) is not int or format_number not in JOB_DATA_FORMATS:
        raise ValueError(f"{directory} is no job data directory of a format of {JOB_DATA_FORMATS}")
    keys = JOB_HEADER_KEYS if format_number == JOB_DATA_FORMAT else JOB_HEADER_KEYS | {LINE_COUNT_KEY}
    if set(header) != keys:
        raise ValueError(f"{directory}/{JOB_FILE} must hold exactly the keys {sorted(keys)}")
    try:
        written = WrittenJobData(
            header["key"],
            header["sample_count"],
            header["kind"],
            header.get(LINE_COUNT_KEY),
            modalities=TEXT_AND_IMAGES if format_number == IMAGE_JOB_DATA_FORMAT else TEXT_ONLY,
        )
    except ValueError as exc:
        raise ValueError(f"{directory}/{JOB_FILE} is malformed: {exc}") from exc
    if written.format != format_number:
        raise ValueError(f"{directory}/{JOB_FILE} of format {format_number} must count a repeated sample")
    return written


def sample_text(entry: Mapping[str, object]) -> str:
    """Encode a row in insertion order for the model's template. Only the digest sorts keys."""
    return json.dumps(entry, allow_nan=False, separators=(",", ":"))


def line_repeat(entry: Mapping[str, object], directory: Path) -> int:
    """The number of times that the job trains the sample of the line ``entry``. ``ValueError`` for a ``repeat`` that a
    writer does not write: 1, or no int."""
    if REPEAT_KEY not in entry:
        return 1
    repeat = entry[REPEAT_KEY]
    if type(repeat) is not int or repeat < 2:
        raise ValueError(f"malformed job data: {directory}/{SAMPLES_FILE} repeats a sample {repeat!r} times")
    return repeat


def sample_entry(line: str | bytes, directory: Path, number: int) -> dict[str, Any]:
    """Read one sample object, naming its file and line if the JSON is malformed or has the wrong shape."""
    try:
        entry = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{directory}/{SAMPLES_FILE} line {number} is not JSON: {exc}") from exc
    if not isinstance(entry, dict):
        raise ValueError(f"{directory}/{SAMPLES_FILE} line {number} is not a JSON object")
    return entry


def decode_rows(lines: Iterable[str | bytes], task_paths: Sequence[Path], directory: Path) -> Iterator[JobRow]:
    """Restore a local path per task and stream the rows without reading any files."""
    paths = iter(task_paths)
    for number, line in enumerate(lines, start=1):
        entry = sample_entry(line, directory, number)
        repeat = line_repeat(entry, directory)
        try:
            if entry.get("kind") == "task":
                path = next(paths, None)
                if path is None:
                    raise ValueError(f"{directory} holds more tasks than the {len(task_paths)} task paths")
                files = {key: value for key, value in entry["files"].items() if key != "name"}
                entry = {**entry, "files": files, "task_path": str(path)}
            sample = sample_from_dict({key: value for key, value in entry.items() if key != REPEAT_KEY})
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed job data: {directory}/{SAMPLES_FILE} line {number}: {exc!r}") from exc
        yield JobRow(sample, repeat)
    if next(paths, None) is not None:
        raise ValueError(f"{directory} holds fewer tasks than the {len(task_paths)} task paths")


#: The data store's segment store keeps the directory of the key ``k`` as ``job-data/<k>``.
JOB_DATA_PREFIX = "job-data"


def write_job_data_rows(rows: Iterable[Sample], directory: Path) -> WrittenJobData:
    """Write ``rows``, in job order, as a job data directory at ``directory``, which must not exist.

    The function holds one row at a time, so its memory does not grow with the number of rows. It reads ``rows``
    once, and writes the lines and the key of the directory in that one pass. A caller that selects a job's samples
    in batches gives an iterator of them and holds one batch.

    The function writes a sibling temporary directory and renames it, so a reader never sees part of a directory.
    ``ValueError`` for rows of both kinds of samples, or for a task whose directory the task file store does not
    keep. The directory is not written when a row raises.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        digest = hashlib.sha256()
        sample_count = 0
        modalities = TEXT_ONLY
        kind: SampleKind | None = None
        # One line at a time: the lines of a job of many trajectories are gigabytes.
        with (staged / SAMPLES_FILE).open("w", encoding="utf-8") as lines:
            for sample in rows:
                row_kind: SampleKind = "task" if isinstance(sample, TaskSample) else "trajectory"
                if kind is not None and row_kind != kind:
                    raise ValueError(f"job data at {directory} holds both trajectories and tasks")
                kind = row_kind
                modalities |= sample_modalities(sample)
                entry = sample_line(sample)
                digest.update(key_encoding(entry))
                lines.write(sample_text(entry) + "\n")
                sample_count += 1
        written = WrittenJobData(digest.hexdigest(), sample_count, kind, modalities=modalities)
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
    ``read_repeats(index)`` returns the number of times that the job trains each of them, in the same order, or None
    when it trains each once. Reads of different batches can run at once, each in its own thread.

    ``check_modalities(index, modalities)`` gets the modalities of each sample of the batch ``index``, in order, after
    its read and before any of its lines is written. It raises ``ValueError`` for a batch that the job cannot train,
    which stops the write. ``batch_written(index)`` follows the write of the lines of the batch ``index``: the writer
    calls it in its caller's thread, for one batch after the other. The defaults accept each batch and do nothing.

    Purpose: control's trainer makes it from the samples of a request (``RequestBatches``), and
    ``write_job_data_batches`` reads each batch once.
    """

    @property
    @abstractmethod
    def batch_count(self) -> int: ...

    @abstractmethod
    def read_batch(self, index: int) -> Sequence[Sample]: ...

    def read_repeats(self, index: int) -> Sequence[int] | None:
        return None

    def check_modalities(self, index: int, modalities: Sequence[frozenset[str]]) -> None:
        return

    def batch_written(self, index: int) -> None:
        return


def write_job_data_batches(batches: SampleBatches, directory: Path, workers: int) -> WrittenJobData:
    """Write the samples of ``batches``, in job order, as a job data directory at ``directory``, which must not exist.

    ``workers`` threads read and encode batches at once. A thread writes the lines of its batch to ``samples.jsonl``
    and adds them to the key after the thread of the batch before; it holds its batch until then, so at most
    ``workers`` batches are in memory. A line is the JSON of ``sample_line`` in insertion order, just as for serial
    writes. The key uses ``key_encoding`` and is independent of object order, batches and ``workers``.

    The function writes a sibling temporary directory and renames it, so a reader never sees part of a directory.
    ``ValueError`` for a ``workers`` that is not a positive int, for rows of both kinds of samples, and for a task
    whose directory the task file store does not keep; also what ``SampleBatches.check_modalities`` raises. The first error stops each batch that has not started its
    read, and the function raises the error of the first batch that failed, after every thread ended, and writes no
    directory.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"job data is written by a positive number of workers, got {workers!r}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    digest = hashlib.sha256()
    ordered = hashlib.sha256()
    turn = Condition()
    next_index = 0
    line_count = 0
    sample_count = 0
    kind: SampleKind | None = None
    modalities = TEXT_ONLY
    failed = False

    def write(index: int, lines_file: IO[bytes]) -> bool:
        # Whether the lines of the batch are written: another batch's error stops this one.
        nonlocal next_index, line_count, sample_count, kind, modalities, failed
        try:
            if failed:
                return False
            lines: list[tuple[bytes, bytes]] = []
            kinds: set[SampleKind] = set()
            samples = batches.read_batch(index)
            repeats = batches.read_repeats(index) or (1,) * len(samples)
            row_modalities = [sample_modalities(sample) for sample in samples]
            batches.check_modalities(index, row_modalities)
            batch_modalities = TEXT_ONLY.union(*row_modalities)
            for row in (JobRow(sample, repeat) for sample, repeat in zip(samples, repeats, strict=True)):
                kinds.add("task" if isinstance(row.sample, TaskSample) else "trajectory")
                entry = sample_line(row.sample)
                if row.repeat > 1:
                    entry[REPEAT_KEY] = row.repeat
                lines.append(((sample_text(entry) + "\n").encode(), key_encoding(entry)))
            with turn:
                turn.wait_for(lambda: failed or next_index == index)
                if failed:
                    return False
                if kind is not None:
                    kinds.add(kind)
                if len(kinds) > 1:
                    raise ValueError(f"job data at {directory} holds both trajectories and tasks")
                for line, encoded in lines:
                    digest.update(encoded)
                    ordered.update(line)
                    lines_file.write(line)
                line_count += len(lines)
                sample_count += sum(repeats)
                modalities |= batch_modalities
                kind = next(iter(kinds), kind)
                next_index += 1
                turn.notify_all()
            return True
        except BaseException:
            with turn:
                failed = True
                turn.notify_all()
            raise

    try:
        with (
            (staged / SAMPLES_FILE).open("wb") as lines_file,
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job-data") as writers,
        ):
            # The pool starts the batches in order, so the batch whose turn it is has always started.
            writes = [writers.submit(write, index, lines_file) for index in range(batches.batch_count)]
            try:
                for index, written_batch in enumerate(writes):
                    if written_batch.result():
                        batches.batch_written(index)
            except BaseException:
                # An error of ``batch_written`` is no error of a batch, so the threads do not know of it yet.
                with turn:
                    failed = True
                    turn.notify_all()
                raise
        written = WrittenJobData(
            digest.hexdigest(),
            sample_count,
            kind,
            line_count,
            modalities,
            sample_digest=ordered.hexdigest() if kind == "trajectory" else None,
        )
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


def job_task_samples(directory: Path) -> Iterator[TaskSample]:
    """Each task of the job data directory ``directory``, in job order, as its line gives it; none for a job of
    trajectories or of no sample. The ``task_path`` of a task is the name of its directory and not a local path: the
    generator reads no task file store, and it holds one line at a time.

    ``ValueError`` for another format, or for a line that ``job_task_files`` or ``job_data_rows`` refuses, or that names
    no directory. A check that reads only the names or the metadata of a job's tasks calls it, because
    ``JobDataRef.task_paths`` makes every task directory local.
    """
    if job_header(directory).kind != "task":
        return
    with (directory / SAMPLES_FILE).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                files = json.loads(line)["files"]
                if FILES_DIGEST_PATTERN.fullmatch(files["digest"]) is None:
                    raise ValueError("digest must be 64 lowercase hexadecimal characters")
                name = files["name"]
                if name in ("", ".", "..") or "/" in name or "\0" in name:
                    raise ValueError(f"{name!r} is not the name of a directory")
                (row,) = decode_rows([line], [Path(name)], directory)
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f"{directory}/{SAMPLES_FILE} line {number} holds no valid task: {exc!r}") from exc
            # ``decode_rows`` refuses a line of another kind, because the task path is then left over.
            if isinstance(row.sample, TaskSample):
                yield row.sample


def verify_job_data(directory: Path) -> WrittenJobData:
    """The header of the job data directory ``directory``, after a check that ``samples.jsonl`` agrees with it.

    The check reads one line at a time. The number of lines must be the header's ``line_count``, the sum of their
    repeats its ``sample_count``, each line's ``kind`` must match the header's ``kind``, and the SHA-256 of the ``key_encoding`` of each line, in order, must
    be the header's ``key``. ``ValueError`` for another format, for a line that is not a JSON object, or for a count,
    a kind or a key that differs.

    A component calls it after it copies a directory across storage. Reef's own reads do not call it.
    """
    header = job_header(directory)
    digest = hashlib.sha256()
    line_count = sample_count = 0
    with (directory / SAMPLES_FILE).open("rb") as lines:
        for line in lines:
            line_count += 1
            entry = sample_entry(line, directory, line_count)
            if entry.get("kind") != header.kind:
                raise ValueError(
                    f"{directory}/{SAMPLES_FILE} line {line_count} has kind {entry.get('kind')!r}, "
                    f"and the header names {header.kind!r}"
                )
            sample_count += line_repeat(entry, directory)
            digest.update(key_encoding(entry))
    if line_count != header.line_count:
        raise ValueError(
            f"{directory}/{SAMPLES_FILE} holds {line_count} lines, and the header names {header.line_count}"
        )
    if sample_count != header.sample_count:
        raise ValueError(
            f"{directory}/{SAMPLES_FILE} holds {sample_count} samples, and the header names {header.sample_count}"
        )
    if digest.hexdigest() != header.key:
        raise ValueError(f"the samples of {directory} do not have the key {header.key} of the header")
    return header


def job_data_rows(directory: Path, task_paths: Sequence[Path]) -> Iterator[JobRow]:
    """Each line of the job data directory ``directory`` once, in order, with its repeat. ``task_paths`` holds the
    local directory of each task, in job order (``JobDataRef.task_paths``). The generator holds one line of
    ``samples.jsonl`` at a time, so a component that converts each sample on its own reads a job of gigabytes in
    the memory of one sample.

    ``ValueError`` for another format, for a malformed line, or for a count of ``task_paths`` that is not the count
    of the tasks. The generator checks the format before the first row, and a short count of tasks after the last one.
    """
    job_header(directory)
    with (directory / SAMPLES_FILE).open(encoding="utf-8") as lines:
        yield from decode_rows(lines, task_paths, directory)


def job_data_samples(directory: Path, task_paths: Sequence[Path]) -> Iterator[Sample]:
    """The samples of the job data directory ``directory``, in job order, one at a time: the sample of each line, then
    those that train a second time, then those that train a third time, and so on (``repeated_sample``). It reads a
    repeated line again for each time, and holds one line at a time. It keeps offsets for repeated rows and
    original group names containing '#', the separator in a repeated name.

    ``ValueError`` as ``job_data_rows`` raises it.
    """
    repeats = job_header(directory).repeats
    repeated: list[tuple[int, int]] = []
    reserved: set[str] = set()
    with (directory / SAMPLES_FILE).open("rb") as lines:
        end = 0

        def _lines() -> Iterator[bytes]:
            nonlocal end
            while line := lines.readline():
                end += len(line)
                yield line

        start = 0
        for row in decode_rows(_lines(), task_paths, directory):
            if repeats and isinstance(row.sample, TrajectorySample) and (name := row.sample.group_id) and "#" in name:
                reserved.add(name)
            if row.repeat > 1:
                repeated.append((start, row.repeat))
            start = end
            yield row.sample
        copy = 1
        while repeated := [(start, repeat) for start, repeat in repeated if repeat > copy]:
            for start, _ in repeated:
                lines.seek(start)
                (row,) = decode_rows([lines.readline()], (), directory)
                yield repeated_sample(row.sample, copy, reserved)
            copy += 1


def read_job_data(directory: Path, task_paths: Sequence[Path], data_id: str | None = None) -> JobData:
    """The ``JobData`` of the job data directory ``directory``, without a request: its samples
    in memory, in the order of ``job_data_samples``. The times that one sample trains share its document. The data's ID
    is ``data_id``, or the directory's key.

    ``ValueError`` as ``job_data_rows`` raises it.
    """
    header = job_header(directory)
    rows = list(job_data_rows(directory, task_paths))
    samples = [row.sample for row in rows]
    reserved: set[str] = set()
    if header.repeats:
        reserved = {s.group_id for s in samples if isinstance(s, TrajectorySample) and s.group_id is not None}
    copy = 1
    while rows := [row for row in rows if row.repeat > copy]:
        samples.extend(repeated_sample(row.sample, copy, reserved) for row in rows)
        copy += 1
    return JobData(data_id or header.key, tuple(samples))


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

    Values: ``uri`` is the URI that the store gives the directory. ``key`` is the canonical ``job_data_key``.
    ``sample_digest`` is the digest of the exact lines of a trajectory, absent on older references and other jobs.
    ``data_id`` is the ``JobData.data_id`` of the job's data,
    ``sample_count`` its number of samples, and ``kind`` the kind of its samples, or None without samples.
    ``modalities`` is ``JobData.modalities``: a component refuses a job with one that it does not train on, before it
    reads the data. ``reader`` gives the local copies; two references that differ only in it are equal.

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
    modalities: frozenset[str] = field(default=TEXT_ONLY, kw_only=True)
    sample_digest: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.uri, str) or not self.uri:
            raise ValueError("JobDataRef.uri must be a non-empty string")
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("JobDataRef.key must be a non-empty string")
        if self.sample_digest is not None and (
            not isinstance(self.sample_digest, str) or JOB_DATA_KEY_PATTERN.fullmatch(self.sample_digest) is None
        ):
            raise ValueError("JobDataRef.sample_digest must be a SHA-256 digest")
        if not isinstance(self.reader, JobDataReader):
            raise TypeError("JobDataRef.reader must be a JobDataReader")
        if not isinstance(self.data_id, str) or not self.data_id:
            raise ValueError("JobDataRef.data_id must be a non-empty string")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count < 0:
            raise ValueError("JobDataRef.sample_count must be a non-negative int")
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError("JobDataRef.kind must be trajectory, task or None")
        check_modalities(self.modalities, "JobDataRef.modalities")
        if self.modalities != TEXT_ONLY and self.kind != "trajectory":
            raise ValueError("only trajectories hold images")

    @property
    def directory_key(self) -> str:
        """The store's immutable directory and lease identity, including order for new trajectory references."""
        return self.sample_digest or self.key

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
        """The reference without its reader, including the physical directory key when distinct."""
        return {
            "data_id": self.data_id,
            "uri": self.uri,
            "key": self.key,
            **({} if self.sample_digest is None else {"directory_key": self.sample_digest}),
            "sample_count": self.sample_count,
            "kind": self.kind,
            **({} if self.modalities == TEXT_ONLY else {"modalities": sorted(self.modalities)}),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], reader: JobDataReader) -> JobDataRef:
        """The reference that ``to_dict`` wrote, with ``reader``; ``ValueError`` for another value."""
        # A release of 2026-12-23 wrote ``holds_images`` for a job with images. It must not read as a job of text.
        modalities = ["text", "image"] if value.get("holds_images") else value.get("modalities", TEXT_ONLY)
        try:
            return cls(
                value["uri"],
                value["key"],
                value["data_id"],
                value["sample_count"],
                value["kind"],
                reader,
                modalities=frozenset(modalities),
                sample_digest=value.get("directory_key"),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed job data reference: {exc!r}") from exc


__all__ = [
    "IMAGE_JOB_DATA_FORMAT",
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
    "job_task_samples",
    "job_tasks",
    "key_encoding",
    "read_job_data",
    "sample_line",
    "sample_lines",
    "trajectory_directory_key",
    "verify_job_data",
    "write_job_data",
    "write_job_data_batches",
    "write_job_data_rows",
]
