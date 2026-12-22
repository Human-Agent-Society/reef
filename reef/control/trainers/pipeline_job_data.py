"""The job data of a training pipeline: its planning, its batch writing, and its handoff to the trainer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

from reef.control.recipe.classic import REQUEST_BATCH_SAMPLES
from reef.control.recipe.interface.algorithm import RecipeFacts
from reef.control.recipe.interface.decisions import RecipeDecision, StartJob
from reef.control.recipe.interface.events import JobSlotFree, RecipeEvent, TrainingRequested
from reef.control.recipe.interface.plan import JobPlan, JobPlanEntry
from reef.control.trainers.pipeline_requests import PipelineRequests
from reef.control.trainers.sample_selection import SampleSelection
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import JobDataRef, SampleBatches, StoredJobData, WrittenSamples
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.samples import ListedSample, StoredSample, TrainerSamples, consumed_sample_id


@dataclass(frozen=True)
class PlanBatches(SampleBatches):
    """The samples of a job plan's entries, read one batch of entries at a time.

    Values: ``samples`` is the trainer's sample store, which holds the sample of each entry. ``batches`` is the
    plan's entries, in order, cut into tuples of at most ``REQUEST_BATCH_SAMPLES`` entries. ``data_id`` is the ID of
    the job's data. Batch ``i`` is ``JobPlan(batches[i]).job_data`` of the stored samples of its entries.

    Purpose: ``PipelineJobData.request_job_data`` makes it, and the data store writes the job data directory from it
    (``JobDirectories.write_batches``), several batches at once.
    """

    samples: TrainerSamples
    batches: tuple[tuple[JobPlanEntry, ...], ...]
    data_id: str

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    def read_batch(self, index: int) -> tuple[Sample, ...]:
        entries = self.batches[index]
        stored = {sample.sample_id: sample for sample in self.samples.read([entry.sample_id for entry in entries])}
        samples = {sample_id: sample.sample for sample_id, sample in stored.items()}
        groups = {sample_id: sample.group for sample_id, sample in stored.items()}
        return JobPlan(entries).job_data(samples, groups, self.data_id).samples


@dataclass(frozen=True)
class JobReservation:
    """One prepared job held until release or acknowledgement.

    Data identifies the job. The sample IDs are the plan's ordered selection and parameters
    are the recipe's job settings. Only a batched job has a directory. A failed request
    reserves no samples and carries empty parameters. Preparation publishes all fields at once.
    """

    data: JobData
    reserved_sample_ids: tuple[str, ...]
    parameters: Mapping[str, Any]
    directory: JobDataRef | None = None

    def __post_init__(self) -> None:
        if isinstance(self.data, StoredJobData) != (self.directory is not None):
            raise ValueError("only stored job data requires a directory")


@dataclass(frozen=True)
class WrittenRequestJobData:
    """The job data directory that the pipeline last wrote for a training request.

    Values: ``request_id`` is that request. ``identity`` is ``SampleStore.identity_digest`` of the samples that it
    names, as they were when the directory was written. ``directory`` is the reference of the directory.
    ``reserved_sample_ids`` are the samples that its commit consumes, in job order, ``samples`` describes its
    rows, and ``parameters`` are its job's parameters, which the recipe gave with the plan.

    Purpose: ``PipelineJobData.request_job_data`` makes it and reads it. A later call for the same request
    whose samples give the same ``identity`` returns these values again, and reads no sample content. It holds no
    sample, so it does not reserve the job's data and the scenario's other operations run.
    """

    request_id: str
    identity: str
    directory: JobDataRef
    reserved_sample_ids: tuple[str, ...]
    samples: WrittenSamples
    parameters: Mapping[str, Any]


def grouped(stored: StoredSample, sample: Sample) -> Sample:
    """``sample`` as job data trains it: a trajectory of a stored group without its own ``group_id`` gets the group."""
    if isinstance(sample, TrajectorySample) and sample.group_id is None and stored.group is not None:
        return replace(sample, group_id=stored.group)
    return sample


@dataclass(frozen=True)
class PipelineStores:
    """The stores of one trainer that control opens and writes for its pipeline.

    Values: ``task_storage`` opens the trainer's generated task stores, or is None without a scenario session.
    ``samples`` is the trainer's samples, or None: the pipeline then keeps its samples in memory.
    Purpose: ``Trainer.build`` gives them to the pipeline (``TrainingPipeline.use_stores``). The recipe never gets
    them: its stages read through ``PipelineContext``, and control carries out the decisions that write the stores.
    """

    task_storage: TaskStorage | None = None
    samples: TrainerSamples | None = None


class JobDataPipeline(ABC):
    """The pipeline whose job data a ``PipelineJobData`` builds.

    Values: ``scenario`` names the scenario and ``facts`` describes its trainer's recipe. ``store`` holds the
    trainer's samples. The sample selection owns untrained listings and local acknowledgements. The trainer keeps queued
    requests in ``requests``.

    Purpose: ``TrainingPipeline`` implements it. Its ``PipelineJobData`` asks it for the recipe's plan of each job,
    and reads the planned samples from its store.
    """

    scenario: str
    facts: RecipeFacts
    untrained: SampleSelection
    requests: PipelineRequests

    @property
    @abstractmethod
    def store(self) -> TrainerSamples:
        """The trainer's samples."""

    @abstractmethod
    def give(self, event: RecipeEvent) -> tuple[RecipeDecision, ...]:
        """Give the recipe ``event``, carry out its decisions about samples and records, and return every decision."""


class PipelineJobData:
    """The data of the one job that a training pipeline hands out, from its build until the trainer acknowledges or
    releases it.

    Values: ``pipeline`` owns the recipe and sample state for this trainer, including its queued requests.
    ``pending`` is the reservation handed out, or None. It holds the job data, ordered sample IDs,
    parameters and optional directory until acknowledgement or release.
    ``written_request`` is what ``request_job_data`` last wrote, or None. ``data_number`` counts the job data built;
    the ID of automatic job data holds it. ``planned_samples`` holds the samples read while the recipe plans an
    automatic job, and is None outside that planning.

    Purpose: ``TrainingPipeline`` makes one (``TrainingPipeline.job_data``). Its ``build_job_data`` calls ``build``,
    and its ``acknowledge`` and ``release_job_data`` call ``acknowledge`` and ``release``. ``PipelineQueries`` reads
    the pending reservation and ``planned_samples``.
    """

    def __init__(self, pipeline: JobDataPipeline) -> None:
        self.pipeline = pipeline
        #: The job data handed out and not yet acknowledged. While it exists the pipeline is ready, hands out the
        #: same object, and must not reshuffle what it references.
        self.pending: JobReservation | None = None
        #: Kept so that a poll of a job that waits for its check reads no sample again; None before the first write,
        #: and after the request that it names was consumed or discarded.
        self.written_request: WrittenRequestJobData | None = None
        self.data_number = 0
        self.planned_samples: dict[str, StoredSample] | None = None

    def build(self, sample_count: int | None, request: TrainingRequest | None, *, request_failed: bool) -> JobData:
        """Build the next job's data, hand it out (``pending``), and return it.

        With ``request``, the job trains that request. The data of a failed request (``request_failed``) holds no
        sample: the trainer consumes the request with a skip row, so the recipe plans nothing. Else the recipe plans
        the request's job (``request_job_data``). Without ``request``, the recipe plans the next automatic job of at
        least ``sample_count`` samples (``automatic_job_data``). Raise as those two do.
        """
        self.data_number += 1
        if request is not None and request_failed:
            data = JobData(f"{self.pipeline.scenario}:request:{request.id}", (), request=request)
            self.pending = JobReservation(data, (), {})
        elif request is not None:
            self.pending = self.request_job_data(request)
        else:
            self.pending = self.automatic_job_data(sample_count)
        return self.pending.data

    def automatic_job_data(self, sample_count: int | None) -> JobReservation:
        """The data of the automatic job that the recipe plans (``JobSlotFree``) for ``sample_count``, from the
        samples that the plan takes. Set ``reserved_sample_ids`` and ``parameters``.

        The samples that the recipe read while it planned are not read again (``planned_samples``). Raise
        ``RuntimeError`` when the recipe plans no job, and when a sample of the plan left the store or no longer
        trains (``check_taken_samples``); raise ``ValueError`` as ``start_job`` does.
        """
        data_id = f"{self.pipeline.scenario}:data:{self.data_number}"
        planned: dict[str, StoredSample] = {}
        self.planned_samples = planned
        try:
            start = self.start_job(JobSlotFree(data_id, sample_count))
            if start is None:
                raise RuntimeError(
                    f"the recipe of scenario {self.pipeline.scenario!r} planned no job, although its samples wait"
                )
            taken = start.plan.taken_sample_ids
            # The listing reads no content, so a sample that left the store or its split fails before any read.
            listed = {entry.sample_id: entry for entry in self.pipeline.store.listed(taken)} if taken else {}
            self.check_taken_samples(data_id, taken, listed)
            unread = [sample_id for sample_id in dict.fromkeys(taken) if sample_id not in planned]
            if unread:
                for stored in self.pipeline.store.read(unread):
                    planned[stored.sample_id] = stored
            # The content that the recipe read can be older than the listing, so check it too.
            self.check_taken_samples(data_id, taken, planned)
            samples = {sample_id: planned[sample_id].sample for sample_id in taken}
            groups = {sample_id: planned[sample_id].group for sample_id in taken}
        finally:
            self.planned_samples = None
        return JobReservation(start.plan.job_data(samples, groups, data_id), taken, start.parameters)

    def check_taken_samples(
        self, data_id: str, taken: Sequence[str], found: Mapping[str, ListedSample | StoredSample]
    ) -> None:
        """Raise ``RuntimeError`` unless each sample of ``taken``, which job ``data_id`` takes, is in ``found`` and in
        the ``train`` split without the stale mark. First drop each sample that fails from ``held``. A sample missing
        from ``found`` fails with the "missing" error before one that is no longer trainable."""
        missing = [sample_id for sample_id in taken if sample_id not in found]
        untrainable = [
            sample_id
            for sample_id in taken
            if sample_id in found and (found[sample_id].split != "train" or found[sample_id].stale)
        ]
        self.pipeline.untrained.discard((*missing, *untrainable))
        if missing:
            raise RuntimeError(
                f"scenario {self.pipeline.scenario!r} is missing samples planned for job {data_id}: {sorted(missing)}"
            )
        if untrainable:
            raise RuntimeError(
                f"scenario {self.pipeline.scenario!r} samples planned for job {data_id} are no longer trainable: "
                f"{sorted(untrainable)}"
            )

    def start_job(self, event: JobSlotFree | TrainingRequested) -> StartJob | None:
        """Give the recipe ``event`` and return the job that it plans, or None. ``ValueError``: the recipe planned more
        than one job, or a job of a sample that its trainer cannot take now (``check_plan``)."""
        starts = [decision for decision in self.pipeline.give(event) if isinstance(decision, StartJob)]
        if len(starts) > 1:
            raise ValueError(
                f"the recipe of scenario {self.pipeline.scenario!r} planned {len(starts)} jobs for one free slot"
            )
        if not starts:
            return None
        self.check_plan(starts[0], event)
        return starts[0]

    def check_plan(self, start: StartJob, event: JobSlotFree | TrainingRequested) -> None:
        """Raise ``ValueError`` unless ``start`` is a job that the trainer can take for ``event``: an automatic job
        takes only held samples that no job data reserved, and a request's job only samples that the request names,
        once each, and names that request."""
        taken = start.plan.taken_sample_ids
        if isinstance(event, TrainingRequested):
            if start.request_id != event.request.id:
                raise ValueError(
                    f"the recipe planned the job of request {start.request_id!r} for {event.request.id!r}"
                )
            unknown = set(taken) - set(event.request.samples)
        else:
            if start.request_id is not None:
                raise ValueError("the recipe planned a request's job for a free slot")
            unknown = {sample_id for sample_id in taken if sample_id not in self.pipeline.untrained.held}
            if self.pending is not None:
                unknown |= set(taken) & set(self.pending.reserved_sample_ids)
        if unknown:
            raise ValueError(
                f"the recipe planned a job of samples that the trainer cannot take now: {sorted(unknown)}"
            )

    def request_job_data(self, request: TrainingRequest) -> JobReservation:
        """Write the data of ``request``'s job, which the recipe plans (``TrainingRequested``), and return it. Set
        ``reserved_sample_ids`` and ``parameters``, and ``directory`` when it writes a directory.

        A jobs class that ``builds_job_data_in_batches`` reads each sample on its own, so the pipeline writes the job
        data directory from the plan in batches of ``REQUEST_BATCH_SAMPLES`` samples (``PlanBatches``): the store
        reads ``JOB_DATA_WRITERS`` batches at once and writes each before it reads another, so the call holds that
        many batches, and its memory does not grow with the number of samples that the request names. It returns
        data that names the written samples. It keeps what it wrote (``written_request``), and plans and writes again
        only when the request names other samples, or one of them changed: a job that waits for the check of its
        training component releases its data, and the worker polls every two seconds, so the pipeline would otherwise
        read every named sample again every two seconds, which is gigabytes for a request of many trajectories.
        Another jobs class gets data that holds its samples.

        The commit consumes every sample that the plan takes, including one that the recipe leaves out of the data.
        Raise ``ValueError`` when the recipe plans no job, and as ``start_job`` does.
        """
        data_id = f"{self.pipeline.scenario}:request:{request.id}"
        batches = self.pipeline.facts.builds_job_data_in_batches
        store = self.pipeline.store
        # The digest reads no content, so an unchanged request costs one query for each batch and no sample.
        identity = store.identity_digest(request.samples) if batches else ""
        written = self.written_request
        if batches and written is not None and written.request_id == request.id and written.identity == identity:
            data = StoredJobData(data_id, (), request=request, written_samples=written.samples)
            return JobReservation(data, written.reserved_sample_ids, written.parameters, written.directory)
        start = self.start_job(TrainingRequested(request))
        if start is None:
            raise ValueError(f"the recipe planned no job for training request {request.id!r}")
        plan = start.plan
        # Reserve the samples only after the read: a failed read leaves them to later jobs.
        if not batches:
            stored = {sample.sample_id: sample for sample in store.read(plan.sample_ids)}
            samples = {sample_id: sample.sample for sample_id, sample in stored.items()}
            groups = {sample_id: sample.group for sample_id, sample in stored.items()}
            return JobReservation(
                plan.job_data(samples, groups, data_id, request), plan.taken_sample_ids, start.parameters
            )

        plan_batches = PlanBatches(store, tuple(batched(plan.entries, REQUEST_BATCH_SAMPLES)), data_id)
        directory = store.data.job_directories.write_batches(data_id, plan_batches)
        written_samples = WrittenSamples(directory.kind, directory.sample_count)
        self.written_request = WrittenRequestJobData(
            request.id, identity, directory, plan.taken_sample_ids, written_samples, start.parameters
        )
        data = StoredJobData(data_id, (), request=request, written_samples=written_samples)
        return JobReservation(data, plan.taken_sample_ids, start.parameters, directory)

    def discard_request(self, request_id: str) -> frozenset[str]:
        """Consume one queued request without job data; the committed row that names it is what recovery skips."""
        pending = self.pending
        if pending is not None and pending.data.request is not None and pending.data.request.id == request_id:
            raise ValueError(f"training request {request_id!r} is reserved; release its job data first")
        if request_id not in self.pipeline.requests.queued:
            raise ValueError(f"unknown training request {request_id!r}")
        self.consume_request(request_id)
        return frozenset({request_id})

    def consume_request(self, request_id: str) -> None:
        """Consume the request and drop only its own cached job data."""
        self.pipeline.requests.consume(request_id)
        written = self.written_request
        if written is not None and written.request_id == request_id:
            # The request trains no more job, so what was written for it is of no use.
            self.written_request = None

    def reservation(self, data_id: str) -> JobReservation:
        """Return the held reservation for data_id. Reject an unknown or released job."""
        if self.pending is None or self.pending.data.data_id != data_id:
            raise ValueError(f"unknown data_id {data_id!r}")
        return self.pending

    def acknowledge(self, data_id: str) -> frozenset[str]:
        """The commit that submits the job data's job consumed it: return the consumed IDs, ``sample:<id>`` for each
        stored sample of the data, and the request's ID, which the pipeline consumes. The commit counts the samples
        trained, whatever the job's outcome; this process no longer holds them. ``ValueError``: ``data_id`` is not the
        handed out data."""
        held = self.reservation(data_id)
        self.pipeline.untrained.consume(held.reserved_sample_ids)
        consumed = frozenset(consumed_sample_id(sample_id) for sample_id in held.reserved_sample_ids)
        if held.data.request is not None:
            self.consume_request(held.data.request.id)
            consumed = consumed | {held.data.request.id}
        self.pending = None
        return consumed

    def release(self, data_id: str) -> None:
        """Forget the handed out job data without consuming anything; the next ``build`` plans again.
        ``ValueError``: ``data_id`` is not the handed out data."""
        self.reservation(data_id)
        self.pending = None
