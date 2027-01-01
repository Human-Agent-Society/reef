"""The job data of a trainer: the samples that a training request names, written for the request's job."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from reef.control.trainers.trainer_requests import TrainerRequests
from reef.core.errors import InternalError, ReefError
from reef.core.training_request import TrainingRequest, request_parameter
from reef.core.work.training_requests import DataProgress, DataProgressSink
from reef.protocol.samples import Sample, SampleKind, TrajectorySample
from reef.protocol.training.modalities import MODALITIES
from reef.storage.data.item_kinds import task_partition
from reef.storage.data.items import SetMembers
from reef.storage.data.job_data import JobDataRef, SampleBatches, job_task_files
from reef.storage.data.job_directories import JobDirectories
from reef.storage.data.tasks import TaskStoreError
from reef.storage.scenario.samples import ListedSample, StoredSample, TrainerSamples

logger = logging.getLogger(__name__)

#: The most samples of a request that control reads and writes at once.
REQUEST_BATCH_SAMPLES = 128
#: The most sample IDs that a message names.
NAMED_SAMPLES = 5
#: The shortest time between two reports of how far the write of one job's data is, apart from its first and its last.
PROGRESS_SECONDS = 10.0

#: Checks the job of a request before its data is written, by the kind of its samples, and returns the modalities that
#: the job trains on (``JobLoop.submit``).
DraftCheck = Callable[[SampleKind], frozenset[str]]


class RequestDataError(ReefError, ValueError):
    """The content of a training request gives no job data, and a later attempt gives none either.

    The message says which data is wrong and what to do. The request fails with it at once. An error of a store or of
    the network has another type, and the submission is repeated for a while
    (``LocalTrainingWorkers.settle_submission_error``). Its code is ``request_data_unusable``.
    """

    code = "request_data_unusable"


def named(sample_ids: Sequence[str]) -> str:
    """``sample_ids`` for a message: the first ``NAMED_SAMPLES``, and the number of the others."""
    first = ", ".join(repr(name) for name in sample_ids[:NAMED_SAMPLES])
    others = len(sample_ids) - NAMED_SAMPLES
    return first if others <= 0 else f"{first} and {others} more"


class DataWriteProgress:
    """Counts the samples that the write of one request's job data wrote, and reports them.

    Values: ``request_id`` names the request, ``sample_count`` is the number of its distinct samples, a positive int,
    and ``sink`` takes each ``DataProgress``. ``written`` is the number of samples written.

    ``start`` reports 0. ``add(count)`` reports the new count when the last report is at least ``PROGRESS_SECONDS``
    old, or when it is the last one. A report that the store refuses or does not answer is logged and changes nothing else: the data matters, and the
    progress only informs.
    Purpose: ``RequestJobData.write`` makes it, and ``RequestBatches.batch_written`` calls it.
    """

    def __init__(self, request_id: str, sample_count: int, sink: DataProgressSink) -> None:
        self.request_id = request_id
        self.sample_count = sample_count
        self.sink = sink
        self.written = 0
        self.reported_at = 0.0

    def start(self) -> None:
        self.send()

    def add(self, count: int) -> None:
        self.written += count
        if self.written == self.sample_count or time.monotonic() - self.reported_at >= PROGRESS_SECONDS:
            self.send()

    def send(self) -> None:
        try:
            self.sink.report_data(self.request_id, DataProgress(self.written, self.sample_count, time.time()))
        except (ReefError, OSError, SQLAlchemyError):
            logger.warning("could not report the data progress of request %s", self.request_id, exc_info=True)
        self.reported_at = time.monotonic()


@dataclass(frozen=True)
class RequestInputs:
    """What the requests of a trainer can name.

    Values: a request can always name trajectories. With ``imported_tasks``, it can name imported tasks of the
    ``train`` split instead. With ``request_text``, the job reads the request itself: a request can name no sample,
    and the job's parameters hold the request under ``request`` (``request_parameter``).
    Purpose: ``TrainerSpec`` holds the one of its component, and ``RequestJobData`` reads it.
    """

    imported_tasks: bool = False
    request_text: bool = False


@dataclass(frozen=True)
class RequestBatches(SampleBatches):
    """The samples of a request, read one batch at a time.

    Values: ``samples`` is the trainer's sample store. ``batches`` holds the checked samples in training order, cut
    into tuples of at most ``REQUEST_BATCH_SAMPLES``. ``repeats`` maps the ID of a sample that the job trains more than
    once to the number of times (``TrainingRequest.repeated_samples``). A trajectory without a group of its own trains
    in the group that the store holds for it. A read refuses a sample that is no longer as it was checked.
    ``modalities`` is what the job trains on: a batch with a sample of another modality raises ``RequestDataError``,
    which stops the write. ``progress`` counts the written samples, or is None.

    Purpose: ``RequestJobData`` makes it, and the data store writes the job data directory from it
    (``JobDirectories.write_batches``), several batches at once.
    """

    samples: TrainerSamples
    batches: tuple[tuple[ListedSample, ...], ...]
    repeats: Mapping[str, int]
    modalities: frozenset[str] = MODALITIES
    progress: DataWriteProgress | None = None

    @classmethod
    def of(cls, samples: TrainerSamples, listed: Sequence[ListedSample], repeats: Mapping[str, int]) -> RequestBatches:
        """The batches of ``listed`` with ``repeats``. ``RequestDataError`` when the trajectories of one comparison
        group have different repeats: a later copy of the group would lack members."""
        repeated: dict[str, tuple[str, int]] = {}
        for entry in listed:
            sample_id, group = entry.sample_id, entry.training_group
            if group is None:
                continue
            repeat = repeats.get(sample_id, 1)
            first_id, first_repeat = repeated.setdefault(group, (sample_id, repeat))
            if first_repeat != repeat:
                raise RequestDataError(
                    f"the trajectories of one comparison group need the same repeat, but in the group {group!r} "
                    f"{first_id!r} trains {first_repeat} times and {sample_id!r} {repeat} times; send a new request "
                    "with one repeat for the sets that hold the group"
                )
        return cls(samples, tuple(batched(listed, REQUEST_BATCH_SAMPLES)), repeats)

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    def read_batch(self, index: int) -> tuple[Sample, ...]:
        """The samples of the batch ``index``. ``InternalError`` when one left the scenario or changed since its check
        (``ListedSample.identity``); the next pass checks the samples again."""
        batch = self.batches[index]
        stored = {sample.sample_id: sample for sample in self.samples.read([entry.sample_id for entry in batch])}
        read = {sample_id: sample.identity for sample_id, sample in stored.items()}
        changed = [entry.sample_id for entry in batch if read.get(entry.sample_id) != entry.identity]
        if changed:
            raise InternalError(f"the samples {named(changed)} changed while their job data was written")
        return tuple(self.trained_sample(stored[entry.sample_id]) for entry in batch)

    @staticmethod
    def trained_sample(stored: StoredSample) -> Sample:
        """The sample of ``stored`` as the job trains it."""
        sample = stored.sample
        if isinstance(sample, TrajectorySample) and sample.group_id is None:
            return replace(sample, group_id=stored.group)
        return sample

    def read_repeats(self, index: int) -> tuple[int, ...]:
        return tuple(self.repeats.get(entry.sample_id, 1) for entry in self.batches[index])

    def check_modalities(self, index: int, modalities: Sequence[frozenset[str]]) -> None:
        refused = {
            entry.sample_id: held - self.modalities
            for entry, held in zip(self.batches[index], modalities, strict=True)
            if not held <= self.modalities
        }
        if refused:
            raise RequestDataError(
                f"the trajectories {named(list(refused))} hold {sorted(frozenset().union(*refused.values()))}, and the "
                f"job trains on {sorted(self.modalities)}. Reef stopped at the first ones that it found, so others can "
                "hold them too. Send a request without such trajectories, or with a training image that trains on them"
            )

    def batch_written(self, index: int) -> None:
        if self.progress is not None:
            self.progress.add(len(self.batches[index]))


@dataclass(frozen=True)
class WrittenRequest:
    """The job data directory of a request.

    Values: ``request`` is the request. ``sample_ids`` holds the IDs of the samples that the job trains, distinct and
    in training order. ``identities`` holds the ``ListedSample.identity`` of each at the check, in the same order.
    ``directory`` is the job data directory, which holds their rows as they were at that check.
    Purpose: ``RequestJobData.write`` makes it, and ``JobLoop.submit`` submits the job of ``directory``, whose commit
    consumes ``sample_ids``. It holds no sample content.
    """

    request: TrainingRequest
    sample_ids: tuple[str, ...]
    identities: tuple[str, ...]
    directory: JobDataRef


class RequestJobData:
    """The queued requests of one trainer, and the job data that it writes for them.

    Values: ``samples`` is what the trainer reads of the scenario's samples, and ``inputs`` what its requests can
    name. ``job_directories`` keeps the job data directories, or is None to use ``samples.data.job_directories``.
    ``requests`` holds the requests that the scenario gave the trainer. ``written`` is what the trainer wrote last, or
    None.

    A job trains one request with its admitted samples in store order and their requested repeats. A request
    persisted before selection digests may train the samples it still holds. The trainer reserves the oldest
    request (``TrainerJobs.reserve_job``) and writes its data at the submission (``write``). A request that gives no job data fails, so it does not hold the
    requests behind it (``RequestDataError``). The trainer's lock covers ``requests``. ``write`` runs without the lock,
    in the one cycle that the scenario runs at a time; ``written`` belongs to that cycle.
    Purpose: ``Trainer`` owns one as ``job_data``.
    """

    def __init__(
        self,
        samples: TrainerSamples,
        inputs: RequestInputs,
        *,
        job_directories: JobDirectories | None = None,
    ) -> None:
        self.samples = samples
        self.inputs = inputs
        self.job_directories = samples.data.job_directories if job_directories is None else job_directories
        self.requests = TrainerRequests()
        #: Kept so that a poll of a job that waits for its check reads no sample again.
        self.written: WrittenRequest | None = None

    # ------------------------------------------------------------ requests

    def next_request(self) -> TrainingRequest | None:
        """The oldest queued request, or None. A trainer takes each request that the scenario gives it: ``write``
        finds out whether it gives job data."""
        return next(iter(self.requests.queued.values()), None)

    def trains(self, listed: ListedSample) -> bool:
        """Whether this trainer trains the sample of ``listed``: a sample that a trainer's own work made only when
        that trainer is this one, an imported task of ``train`` when its requests can name tasks, and any upload."""
        if listed.component is not None:
            return listed.component == self.samples.trainer
        return listed.kind == "trajectory" or (listed.split == "train" and self.inputs.imported_tasks)

    def listed_samples(
        self, request: TrainingRequest, *, all_stored: bool, members: SetMembers | None = None
    ) -> tuple[ListedSample, ...]:
        """The samples of ``request`` that the scenario uses. ``RequestDataError`` when this trainer cannot train one
        of them, when they are of two kinds, when the scenario uses none, and, with ``all_stored``, when it does not
        use each. A request that names none needs a trainer whose jobs read the request.

        It reads the listing of the samples, not their content: a request can name tens of thousands of trajectories,
        whose content is gigabytes. With ``members``, it lists the samples of that snapshot (``SampleStore.listed_members``).
        """
        if not request.samples:
            if self.inputs.request_text:
                return ()
            raise RequestDataError("the request names no samples to train; name trajectory sets or benchmarks in sets")
        if members is None:
            listed = self.samples.listed(request.samples)
        else:
            listed = self.samples.listed_members(request.samples, members)
        used = {entry.sample_id for entry in listed}
        unknown = sorted(set(request.samples) - used)
        # Keep the specific all-deleted error at dispatch, even for an exact selection.
        if all_stored and unknown and (listed or request.selection_digest is None):
            raise RequestDataError(f"the scenario holds no samples {unknown}")
        if not listed:
            raise RequestDataError(
                f"the scenario uses no sample of the request any more: {named(unknown)}; they were deleted, or left "
                "the sets of the scenario. Add samples and send a new request"
            )
        untrainable = sorted(entry.sample_id for entry in listed if not self.trains(entry))
        if untrainable:
            if not self.inputs.imported_tasks and any(entry.kind == "task" for entry in listed):
                raise RequestDataError(
                    f"this trainer cannot train the samples {untrainable}: its requests take trajectories, not tasks. "
                    "Name trajectories, or name trajectory sets in sets"
                )
            raise RequestDataError(
                f"this trainer cannot train the samples {untrainable}; an eval task, and a sample that another "
                "component made, train in no job of it. Send a request without them"
            )
        kinds: set[SampleKind] = {entry.kind for entry in listed}
        if len(kinds) > 1:
            raise RequestDataError(
                "a request names samples of one kind: trajectories or tasks. Send a request for each kind"
            )
        return listed

    def selection_digest(self, request: TrainingRequest, listed: Sequence[ListedSample]) -> str:
        """Bind the resolved training order, repeats and route without reading any sample content."""
        store = self.samples.store
        repeats = request.repeated_samples
        rows = [(entry.sample_id, entry.identity, repeats.get(entry.sample_id, 1)) for entry in listed]
        fields = [store.owner, store.scenario, self.samples.trainer, request.component, rows]
        return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()

    def check_request(self, request: TrainingRequest, members: SetMembers | None = None) -> TrainingRequest:
        """Check the request and keep the identity of this listing with it for dispatch. ``members`` is the snapshot
        that resolved the sets of the request, or None to read its samples now."""
        listed = self.listed_samples(request, all_stored=True, members=members)
        if not listed:
            return request
        digest = self.selection_digest(request, listed)
        if request.selection_digest is not None and request.selection_digest != digest:
            raise RequestDataError("the selected samples changed after admission, send a new request")
        return replace(request, selection_digest=digest)

    # ------------------------------------------------------------ job data

    def data_id(self, request: TrainingRequest) -> str:
        """The ID of the job data of ``request``."""
        return f"{self.samples.store.scenario}:request:{request.id}"

    def job_parameters(self, request: TrainingRequest) -> dict[str, Any]:
        """The parameters of the job of ``request``: the request's own ones, and the request itself for a trainer
        whose jobs read it. The component's defaults join them at the submission (``JobLoop.submit``)."""
        if self.inputs.request_text:
            return {**request.parameters, "request": request_parameter(request)}
        return dict(request.parameters)

    def write(
        self, request: TrainingRequest, check: DraftCheck | None = None, *, sink: DataProgressSink | None = None
    ) -> WrittenRequest:
        """List and check the samples of ``request``, and write its job data directory.

        Before the write of samples, ``check`` checks the job with their kind, and its errors propagate. The write
        stops at the first batch with a modality that ``check`` did not return. ``sink`` gets how far the write is
        (``DataWriteProgress``). None checks or reports nothing.

        The store reads ``JOB_DATA_WRITERS`` batches of ``REQUEST_BATCH_SAMPLES`` samples at once and writes each before
        it reads another, so the call holds that many batches of sample content. A sample that trains more than once is
        in the directory once, with its repeat. The call writes nothing when the samples that it listed are those of
        ``written``, by their identities: the rows of that directory are then the rows of this check. A job that waits
        for its training component is submitted again every two seconds, and each call then costs the listing alone.

        Raise ``RequestDataError`` when the content of the request gives no data: as ``listed_samples``,
        ``RequestBatches.of`` and ``RequestBatches.check_modalities`` do, for a sample that the data store refuses to encode (``ValueError``), and for a task
        whose files the task file store does not hold. Raise ``InternalError`` when a sample changed after its check
        (``RequestBatches.read_batch``), so the job trains only what was checked. An error of a store propagates.
        """
        # Older queue items only stored IDs, so they keep their previous subset policy.
        listed = self.listed_samples(request, all_stored=request.selection_digest is not None)
        batches = RequestBatches.of(self.samples, listed, request.repeated_samples)
        if request.selection_digest is not None and self.selection_digest(request, listed) != request.selection_digest:
            raise RequestDataError("the selected samples changed after admission, send a new request")
        identities = tuple(entry.identity for entry in listed)
        written = self.written
        if written is not None and (written.request, written.identities) == (request, identities):
            return written
        if check is not None and listed:
            batches = replace(batches, modalities=check(listed[0].kind))
        if sink is not None and listed:
            progress = DataWriteProgress(request.id, len(listed), sink)
            progress.start()
            batches = replace(batches, progress=progress)
        try:
            directory = self.job_directories.write_batches(self.data_id(request), batches)
            self.copy_task_files(directory)
        except TaskStoreError:
            # The type does not say whether the store lost the files or does not answer now, so ask it.
            missing = self.missing_task_files(listed)
            if not missing:
                raise
            raise RequestDataError(
                f"the task file store holds no files of the tasks {named(missing)}; upload these tasks again and send "
                "a new request"
            ) from None
        except RequestDataError:
            raise
        except ValueError as exc:
            raise RequestDataError(f"the samples of the request give no job data: {exc}") from exc
        self.written = WrittenRequest(request, tuple(entry.sample_id for entry in listed), identities, directory)
        return self.written

    def missing_task_files(self, listed: Sequence[ListedSample]) -> list[str]:
        """The tasks of ``listed`` whose files the task file store of the scenario's samples does not hold."""
        data = self.samples.data
        partition = task_partition(self.samples.store.owner)
        return [
            entry.sample_id
            for entry in listed
            if entry.kind == "task" and not data.task_files.contains(partition, entry.digest, entry.sample_id)
        ]

    def copy_task_files(self, directory: JobDataRef) -> None:
        """Copy the task files that ``directory`` names to the store of the job data directories, when the scenario's
        samples are in another one."""
        source_files, target_files = self.samples.data.task_files, self.job_directories.task_files
        if target_files is source_files:
            return
        for task in dict.fromkeys(job_task_files(directory.path)):
            source = source_files.stored_path(task.partition, task.digest)
            with source_files.hold(source):
                if not target_files.contains(task.partition, task.digest, source.name):
                    target_files.write(task.partition, source)

    def consume(self, request_id: str) -> None:
        """Consume the request for a commit, and forget what was written for it: it trains no more job."""
        self.requests.consume(request_id)
        if self.written is not None and self.written.request.id == request_id:
            self.written = None


__all__ = [
    "PROGRESS_SECONDS",
    "REQUEST_BATCH_SAMPLES",
    "DataWriteProgress",
    "DraftCheck",
    "RequestBatches",
    "RequestDataError",
    "RequestInputs",
    "RequestJobData",
    "WrittenRequest",
]
