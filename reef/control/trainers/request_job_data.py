"""The job data of a trainer: the samples that a training request names, written for the request's job."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

from reef.control.trainers.trainer_requests import TrainerRequests
from reef.core.training_request import TrainingRequest, request_parameter
from reef.protocol.samples import Sample, SampleKind, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import JobDataRef, SampleBatches, StoredJobData, WrittenSamples, job_task_files
from reef.storage.data.job_directories import JobDirectories
from reef.storage.scenario.samples import ListedSample, StoredSample, TrainerSamples, consumed_sample_id

#: The most samples of a request that control reads and writes at once.
REQUEST_BATCH_SAMPLES = 128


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

    Values: ``samples`` is the trainer's sample store. ``batches`` holds the IDs of the samples in training order, cut
    into tuples of at most ``REQUEST_BATCH_SAMPLES``. ``repeats`` maps the ID of a sample that the job trains more than
    once to the number of times (``TrainingRequest.repeated_samples``). A trajectory without a group of its own
    trains in the group that the store holds for it.

    Purpose: ``RequestJobData`` makes it, and the data store writes the job data directory from it
    (``JobDirectories.write_batches``), several batches at once.
    """

    samples: TrainerSamples
    batches: tuple[tuple[str, ...], ...]
    repeats: Mapping[str, int]

    @classmethod
    def of(cls, samples: TrainerSamples, listed: Sequence[ListedSample], repeats: Mapping[str, int]) -> RequestBatches:
        """The batches of ``listed`` with ``repeats``. ``ValueError`` when the samples of one stored group have
        different repeats: a later copy of the group would lack members."""
        grouped = [entry.sample_id for entry in listed if repeats and entry.group is not None]
        group_repeats: dict[str, int] = {}
        for batch in batched(grouped, REQUEST_BATCH_SAMPLES):
            for stored in samples.read(batch):
                # A trajectory with a group of its own trains in that one.
                if stored.group is None or (
                    isinstance(stored.sample, TrajectorySample) and stored.sample.group_id is not None
                ):
                    continue
                repeat = repeats.get(stored.sample_id, 1)
                if group_repeats.setdefault(stored.group, repeat) != repeat:
                    raise ValueError(f"the samples of comparison group {stored.group!r} need the same repeat")
        sample_ids = [entry.sample_id for entry in listed]
        return cls(samples, tuple(batched(sample_ids, REQUEST_BATCH_SAMPLES)), repeats)

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    def read_batch(self, index: int) -> tuple[Sample, ...]:
        stored = {sample.sample_id: sample for sample in self.samples.read(self.batches[index])}
        return tuple(self.trained_sample(stored[sample_id]) for sample_id in self.batches[index])

    @staticmethod
    def trained_sample(stored: StoredSample) -> Sample:
        """The sample of ``stored`` as the job trains it."""
        sample = stored.sample
        if isinstance(sample, TrajectorySample) and sample.group_id is None:
            return replace(sample, group_id=stored.group)
        return sample

    def read_repeats(self, index: int) -> tuple[int, ...]:
        return tuple(self.repeats.get(sample_id, 1) for sample_id in self.batches[index])


@dataclass(frozen=True)
class JobReservation:
    """The data of a request's job and the samples that it takes, until the trainer releases or consumes them.

    Values: ``data`` is the data of a request. ``reserved_sample_ids`` holds distinct non-empty IDs of samples that
    the request names, in training order. ``parameters`` are the job's parameters. ``directory`` is the job data
    directory of ``StoredJobData``, with the same ID, sample count and kind; any other data has none. A failed request
    has no samples, no parameters and no directory.
    Purpose: ``RequestJobData`` makes it, and ``TrainerJobs`` submits the job from it.
    """

    data: JobData
    reserved_sample_ids: tuple[str, ...]
    parameters: Mapping[str, Any]
    directory: JobDataRef | None = None

    def __post_init__(self) -> None:
        ids = self.reserved_sample_ids
        if not isinstance(ids, tuple) or not all(isinstance(name, str) and name for name in ids):
            raise ValueError("reserved sample IDs must be a tuple of nonempty strings")
        request = self.data.request
        if not isinstance(request, TrainingRequest):
            raise TypeError("a reservation requires the queued control request")
        unique = set(ids)
        repeats = request.repeated_samples
        if sum(repeats.get(name, 1) for name in ids) < self.data.sample_count or len(unique) != len(ids):
            raise ValueError("reserve each sample once, including every job row")
        if unique.difference(request.samples):
            raise ValueError("reserved samples must belong to the request")
        if isinstance(self.data, StoredJobData):
            directory = self.directory
            if (
                directory is None
                or directory.data_id != self.data.data_id
                or directory.sample_count != self.data.sample_count
                or directory.kind != self.data.sample_kind
            ):
                raise ValueError("job directory must match the stored data ID, sample count and kind")
        elif self.directory is not None:
            raise ValueError("only stored job data requires a directory")

    @property
    def request(self) -> TrainingRequest:
        """The request whose job trains the data."""
        request = self.data.request
        if not isinstance(request, TrainingRequest):
            raise TypeError("a reservation requires the queued control request")
        return request


@dataclass(frozen=True)
class WrittenRequest:
    """The reservation that a trainer wrote last, and the digest of its samples at that time.

    Values: ``identity`` is ``TrainerSamples.identity_digest`` of the request's samples; ``reservation`` has a
    directory. It holds no sample content.
    Purpose: ``RequestJobData`` gives ``reservation`` again while the request and the digest are the same.
    """

    identity: str
    reservation: JobReservation

    def __post_init__(self) -> None:
        if self.reservation.directory is None:
            raise ValueError("cached job data requires a written request")


class RequestJobData:
    """The queued requests of one trainer, and the data of the one job that the trainer prepares.

    Values: ``samples`` is what the trainer reads of the scenario's samples, and ``inputs`` what its requests can
    name. ``job_directories`` keeps the job data directories, or is None to use ``samples.data.job_directories``.
    ``requests`` holds the requests that the scenario gave the trainer. ``pending`` is the reservation of the job that
    the trainer prepares, or None, and ``written`` what the trainer wrote last, or None.

    A job trains one request: the samples that it names and the scenario still uses, each once in the order of the
    store, or as often as the request asks. The trainer builds the data (``build``), and a commit consumes it
    (``acknowledge``) or the trainer gives it back (``release``). The trainer's lock covers each call.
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
        self.pending: JobReservation | None = None
        #: Kept so that a poll of a job that waits for its check reads no sample again.
        self.written: WrittenRequest | None = None

    # ------------------------------------------------------------ requests

    def next_request(self) -> TrainingRequest | None:
        """The oldest queued request when this trainer runs it, else None.

        The trainer runs a request with one or more samples that it trains (``count_samples``), and one without samples
        when its jobs read the request (``RequestInputs.request_text``). A failed request
        (``TrainerRequests.failure``) counts too: its commit consumes the request alone.
        """
        requests = self.requests
        request = next(iter(requests.queued.values()), None)
        if request is None or request.id in requests.failures:
            return request
        if not request.samples:
            return request if self.inputs.request_text else None
        if request.id not in requests.selected:
            try:
                requests.selected[request.id] = self.count_samples(request, all_stored=False) > 0
            except ValueError:
                # Another trainer's request.
                requests.selected[request.id] = False
        return request if requests.selected[request.id] else None

    def waits(self) -> bool:
        """Whether job data is reserved, or a request waits whose data ``build`` can write."""
        return self.pending is not None or self.next_request() is not None

    def trains(self, listed: ListedSample) -> bool:
        """Whether this trainer trains the sample of ``listed``: a sample that a trainer's own work made only when
        that trainer is this one, an imported task of ``train`` when its requests can name tasks, and any upload."""
        if listed.component is not None:
            return listed.component == self.samples.trainer
        return listed.kind == "trajectory" or (listed.split == "train" and self.inputs.imported_tasks)

    def count_samples(self, request: TrainingRequest, *, all_stored: bool) -> int:
        """The number of the samples of ``request`` that the scenario uses. ``ValueError`` when this trainer cannot
        train one of them, when they are of two kinds, and, with ``all_stored``, when the scenario does not use each.

        It reads the listing of the samples, not their content: a request can name tens of thousands of trajectories,
        whose content is gigabytes.
        """
        listed = self.samples.listed(request.samples)
        unknown = sorted(set(request.samples) - {entry.sample_id for entry in listed})
        if all_stored and unknown:
            raise ValueError(f"the scenario holds no samples {unknown}")
        untrainable = sorted(entry.sample_id for entry in listed if not self.trains(entry))
        if untrainable:
            raise ValueError(f"this trainer cannot train the samples {untrainable}")
        kinds: set[SampleKind] = {entry.kind for entry in listed}
        if len(kinds) > 1:
            raise ValueError("a request names samples of one kind: trajectories or tasks")
        return len(listed)

    def check_request(self, request: TrainingRequest) -> None:
        """Raise ``ValueError`` unless this trainer can run ``request``: the scenario uses each sample that it names,
        and this trainer trains them (``count_samples``). A request that names none needs a trainer whose jobs read
        the request."""
        if request.samples:
            self.count_samples(request, all_stored=True)
        elif not self.inputs.request_text:
            raise ValueError("the request names no samples to train")

    # ------------------------------------------------------------ job data

    def build(self) -> JobData | None:
        """The reserved data, or the data of the next request, which this call reserves (``pending``); None when no
        request waits. The data of a failed request holds no sample. Raise as ``write_request`` does."""
        if self.pending is None:
            request = self.next_request()
            if request is None:
                return None
            if self.requests.failure(request.id) is not None:
                self.pending = JobReservation(JobData(self.data_id(request), (), request=request), (), {})
            else:
                self.pending = self.write_request(request)
        return self.pending.data

    def data_id(self, request: TrainingRequest) -> str:
        """The ID of the job data of ``request``."""
        return f"{self.samples.store.scenario}:request:{request.id}"

    def job_parameters(self, request: TrainingRequest) -> dict[str, Any]:
        """The parameters of the job of ``request``: the request's own ones, and the request itself for a trainer
        whose jobs read it. The component's defaults join them at the submission (``JobLoop.submit``)."""
        if self.inputs.request_text:
            return {**request.parameters, "request": request_parameter(request)}
        return dict(request.parameters)

    def write_request(self, request: TrainingRequest) -> JobReservation:
        """Write the job data directory of ``request`` and return its reservation.

        The store reads ``JOB_DATA_WRITERS`` batches of ``REQUEST_BATCH_SAMPLES`` samples at once and writes each before
        it reads another, so the call holds that many batches of sample content. The reservation keeps the IDs and a
        summary of the written rows. A sample that trains more than once is in the directory once, with its repeat.
        The trainer writes again only when the request or its samples change. A job that waits for its training
        component releases its data, and the worker polls every two seconds: without the cache, each poll would read
        every named sample again.

        The commit consumes every sample of the data. Raise ``ValueError`` as ``RequestBatches.of`` does.
        """
        # The digest reads no content, so an unchanged request costs one query for each batch and no sample.
        identity = self.samples.identity_digest(request.samples)
        written = self.written
        if written is not None and written.reservation.request == request and written.identity == identity:
            return written.reservation
        listed = self.samples.listed(request.samples)
        batches = RequestBatches.of(self.samples, listed, request.repeated_samples)
        data_id = self.data_id(request)
        directory = self.job_directories.write_batches(data_id, batches)
        self.copy_task_files(directory)
        data = StoredJobData(
            data_id, (), request=request, written_samples=WrittenSamples(directory.kind, directory.sample_count)
        )
        sample_ids = tuple(entry.sample_id for entry in listed)
        reservation = JobReservation(data, sample_ids, self.job_parameters(request), directory)
        self.written = WrittenRequest(identity, reservation)
        return reservation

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

    # ------------------------------------------------------------ the end of a reservation

    def reservation(self, data_id: str) -> JobReservation:
        """The reservation of the job data ``data_id``. ``ValueError``: it is not the reserved data."""
        if self.pending is None or self.pending.data.data_id != data_id:
            raise ValueError(f"unknown data_id {data_id!r}")
        return self.pending

    def reserve_whole_request(self, data_id: str) -> None:
        """Reserve every sample that the request of the reserved data names, so that ``acknowledge`` consumes them.
        Raise as ``reservation`` does."""
        held = self.reservation(data_id)
        self.pending = replace(held, reserved_sample_ids=held.request.samples)

    def acknowledge(self, data_id: str) -> frozenset[str]:
        """End the reservation: a commit submits the job of its data. Return what the commit consumes,
        ``sample:<id>`` for each reserved sample and the request's ID. The commit counts the samples trained, whatever
        the job's outcome. Raise as ``reservation`` does."""
        held = self.reservation(data_id)
        self.consume_request(held.request.id)
        self.pending = None
        return frozenset({held.request.id, *(consumed_sample_id(name) for name in held.reserved_sample_ids)})

    def release(self, data_id: str) -> None:
        """End the reservation and consume nothing; the next ``build`` prepares the request again. Raise as
        ``reservation`` does."""
        self.reservation(data_id)
        self.pending = None

    def discard_request(self, request_id: str) -> frozenset[str]:
        """Consume one queued request without job data; the committed row that names it is what recovery skips.
        ``ValueError``: its data is reserved, or no such request is queued."""
        if self.pending is not None and self.pending.request.id == request_id:
            raise ValueError(f"training request {request_id!r} is reserved; release its job data first")
        if request_id not in self.requests.queued:
            raise ValueError(f"unknown training request {request_id!r}")
        self.consume_request(request_id)
        return frozenset({request_id})

    def consume_request(self, request_id: str) -> None:
        """Consume the request, and forget what was written for it: it trains no more job."""
        self.requests.consume(request_id)
        if self.written is not None and self.written.reservation.request.id == request_id:
            self.written = None


__all__ = ["REQUEST_BATCH_SAMPLES", "JobReservation", "RequestBatches", "RequestInputs", "RequestJobData"]
