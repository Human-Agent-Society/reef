"""Job data planning, batch writing, and handoff mixin for TrainingPipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

from reef.control.recipe.classic import REQUEST_BATCH_SAMPLES
from reef.control.recipe.interface import (
    ControlQueries,
    JobPlan,
    JobPlanEntry,
    JobSlotFree,
    RecipeDecision,
    RecipeEvent,
    RecipeFacts,
    StartJob,
    TrainingRequested,
)
from reef.core.training_request import TrainingRequest
from reef.samples.context import PipelineContext
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.job_data import JobDataRef, SampleBatches, StoredJobData, WrittenSamples
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.samples import ListedSample, StoredSample, TrainerSamples, consumed_sample_id
from reef.train.types import JobData, Sample, TrajectorySample


@dataclass(frozen=True)
class PlanBatches(SampleBatches):
    """The samples of a job plan's entries, read one batch of entries at a time.

    Values: ``samples`` is the trainer's sample store, which holds the sample of each entry. ``batches`` is the
    plan's entries, in order, cut into tuples of at most ``REQUEST_BATCH_SAMPLES`` entries. ``data_id`` is the ID of
    the job's data. Batch ``i`` is ``JobPlan(batches[i]).job_data`` of the stored samples of its entries.

    Purpose: ``TrainingPipeline.request_job_data`` makes it, and the data store writes the job data directory from it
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
class WrittenRequestJobData:
    """The job data directory that the pipeline last wrote for a training request.

    Values: ``request_id`` is that request. ``identity`` is ``SampleStore.identity_digest`` of the samples that it
    names, as they were when the directory was written. ``directory`` is the reference of the directory.
    ``reserved_sample_ids`` are the samples that its commit consumes, in job order, ``samples`` describes its
    rows, and ``parameters`` are its job's parameters, which the recipe gave with the plan.

    Purpose: ``TrainingPipeline.request_job_data`` makes it and reads it. A later call for the same request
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


class PipelineQueriesBase(ControlQueries):
    """Base type for ``PipelineQueries`` attributes read by ``PipelineJobDataMixin``."""

    planned_samples: dict[str, StoredSample] | None

    def forget(self) -> None:
        raise NotImplementedError


class PipelineJobDataMixin:
    """Job data readiness, planning, batch writing, acknowledgement, and release for TrainingPipeline."""

    scenario: str
    facts: RecipeFacts
    held: dict[str, ListedSample]
    trained_sample_ids: set[str]
    reserved_sample_ids: tuple[str, ...]
    consumed_requests: set[str]
    failed_requests: dict[str, str]
    data_number: int
    queries: PipelineQueriesBase
    pending: JobData | None
    pending_parameters: Mapping[str, Any]
    pending_directory: JobDataRef | None
    written_request: WrittenRequestJobData | None
    context: PipelineContext

    @property
    def store(self) -> TrainerSamples:
        raise NotImplementedError

    @property
    def training_mode(self) -> str:
        raise NotImplementedError

    def advance(self) -> None:
        raise NotImplementedError

    def next_request(self) -> TrainingRequest | None:
        raise NotImplementedError

    def auto_sample_ids(self) -> tuple[str, ...]:
        raise NotImplementedError

    def listed_trains(self, listed: ListedSample) -> bool:
        raise NotImplementedError

    def consume_request(self, request_id: str) -> None:
        raise NotImplementedError

    def give(self, event: RecipeEvent, *, item: WorkItem | None = None) -> tuple[RecipeDecision, ...]:
        raise NotImplementedError

    def ready(self, sample_count: int | None) -> bool:
        """Advance the pipeline and check readiness (``holds_job_data``).

        A held sample that left the scenario, left its ``train`` split, or that a record selection marked stale since
        the pipeline read it, leaves the next automatic job.
        """
        self.advance()
        while self.pending is None and self.next_request() is None and self.holds_job_data(sample_count):
            ids = self.auto_sample_ids()
            used = {entry.sample_id for entry in self.store.listed(ids) if entry.split == "train" and not entry.stale}
            left = [sample_id for sample_id in ids if sample_id not in used]
            if not left:
                return True
            for sample_id in left:
                self.held.pop(sample_id, None)
        return self.holds_job_data(sample_count)

    def holds_job_data(self, sample_count: int | None) -> bool:
        """Whether the pipeline holds the next job's data now, as ``ready`` decides it, without advancing it.

        Handed out job data holds, and so does a queued request that this trainer runs (``next_request``), in both
        modes and whatever ``sample_count``. Else ``auto`` needs ``sample_count`` samples for the next automatic job
        (``auto_sample_ids``); with ``sample_count`` None it starts no automatic job. ``manual`` trains only requests.
        """
        if self.pending is not None or self.next_request() is not None:
            return True
        if self.training_mode != "auto" or sample_count is None:
            return False
        return len(self.auto_sample_ids()) >= sample_count

    def build_job_data(self, sample_count: int | None) -> JobData:
        """Return the handed out job data, or build the next job's data when ``ready`` for ``sample_count``.

        A queued request trains first: the recipe plans its job (``TrainingRequested``, ``request_job_data``). Else the
        recipe plans the next automatic job (``JobSlotFree``) of at least ``sample_count`` samples. The pipeline writes
        the job's data from the plan and keeps the job's parameters (``pending_parameters``). The data of a failed
        request (``request_failure``) holds no sample: the trainer consumes the request with a skip row and trains
        nothing, so the pipeline asks the recipe nothing and reads no sample that the request names.
        """
        if self.pending is not None:
            return self.pending
        if not self.ready(sample_count):
            raise RuntimeError(f"scenario {self.scenario!r} has no job data ready")
        self.data_number += 1
        request = self.next_request()
        if request is not None and request.id in self.failed_requests:
            self.reserved_sample_ids = ()
            self.pending_parameters = {}
            self.pending = JobData(f"{self.scenario}:request:{request.id}", (), request=request)
            return self.pending
        if request is not None:
            self.pending = self.request_job_data(request)
            return self.pending
        data_id = f"{self.scenario}:data:{self.data_number}"
        planned: dict[str, StoredSample] = {}
        self.queries.planned_samples = planned
        try:
            start = self.start_job(JobSlotFree(data_id, sample_count))
            if start is None:
                raise RuntimeError(
                    f"the recipe of scenario {self.scenario!r} planned no job, although its samples wait"
                )
            taken = start.plan.taken_sample_ids
            live_by_id = {entry.sample_id: entry for entry in self.store.listed(taken)} if taken else {}
            missing_live = [sample_id for sample_id in taken if sample_id not in live_by_id]
            ineligible_live = [
                sample_id
                for sample_id in taken
                if sample_id in live_by_id and (live_by_id[sample_id].split != "train" or live_by_id[sample_id].stale)
            ]
            if missing_live or ineligible_live:
                for sample_id in (*missing_live, *ineligible_live):
                    self.held.pop(sample_id, None)
                if missing_live:
                    raise RuntimeError(
                        f"scenario {self.scenario!r} is missing samples planned for job {data_id}: "
                        f"{sorted(missing_live)}"
                    )
                raise RuntimeError(
                    f"scenario {self.scenario!r} samples planned for job {data_id} are no longer trainable: "
                    f"{sorted(ineligible_live)}"
                )
            unread = [sample_id for sample_id in dict.fromkeys(taken) if sample_id not in planned]
            if unread:
                for stored in self.store.read(unread):
                    planned[stored.sample_id] = stored
            missing = [sample_id for sample_id in taken if sample_id not in planned]
            if missing:
                for sample_id in missing:
                    self.held.pop(sample_id, None)
                raise RuntimeError(
                    f"scenario {self.scenario!r} is missing samples planned for job {data_id}: {sorted(missing)}"
                )
            ineligible = [
                sample_id for sample_id in taken if planned[sample_id].split != "train" or planned[sample_id].stale
            ]
            if ineligible:
                for sample_id in ineligible:
                    self.held.pop(sample_id, None)
                raise RuntimeError(
                    f"scenario {self.scenario!r} samples planned for job {data_id} are no longer trainable: "
                    f"{sorted(ineligible)}"
                )
            samples = {sample_id: planned[sample_id].sample for sample_id in taken}
            groups = {sample_id: planned[sample_id].group for sample_id in taken}
        finally:
            self.queries.planned_samples = None
        self.reserved_sample_ids = taken
        self.pending_parameters = start.parameters
        self.pending = start.plan.job_data(samples, groups, data_id)
        return self.pending

    def start_job(self, event: JobSlotFree | TrainingRequested) -> StartJob | None:
        """Give the recipe ``event`` and return the job that it plans, or None. ``ValueError``: the recipe planned more
        than one job, or a job of a sample that its trainer cannot take now (``check_plan``)."""
        starts = [decision for decision in self.give(event) if isinstance(decision, StartJob)]
        if len(starts) > 1:
            raise ValueError(f"the recipe of scenario {self.scenario!r} planned {len(starts)} jobs for one free slot")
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
            unknown = {sample_id for sample_id in taken if sample_id not in self.held}
            unknown |= set(taken) & set(self.reserved_sample_ids)
        if unknown:
            raise ValueError(
                f"the recipe planned a job of samples that the trainer cannot take now: {sorted(unknown)}"
            )

    def request_job_data(self, request: TrainingRequest) -> JobData:
        """Write the data of ``request``'s job, which the recipe plans (``TrainingRequested``), and return it.

        A jobs class that ``builds_job_data_in_batches`` reads each sample on its own, so the pipeline writes the job
        data directory from the plan in batches of ``REQUEST_BATCH_SAMPLES`` samples (``PlanBatches``): the store
        reads ``JOB_DATA_WRITERS`` batches at once and writes each before it reads another, so the call holds that
        many batches, and its memory does not grow with the number of samples that the request names. It returns
        data that names the written samples. It keeps what it wrote (``written_request``), and plans and writes again only when the request names other samples, or one of
        them changed: a job that waits for the check of its training component releases its data, and the worker
        polls every two seconds, so the pipeline would otherwise read every named sample again every two seconds,
        which is gigabytes for a request of many trajectories. Another jobs class gets data that holds its samples.

        The commit consumes every sample that the plan takes, including one that the recipe leaves out of the data.
        """
        data_id = f"{self.scenario}:request:{request.id}"
        batches = self.facts.builds_job_data_in_batches
        # The digest reads no content, so an unchanged request costs one query for each batch and no sample.
        identity = self.store.identity_digest(request.samples) if batches else ""
        written = self.written_request
        if batches and written is not None and written.request_id == request.id and written.identity == identity:
            self.reserved_sample_ids = written.reserved_sample_ids
            self.pending_parameters = written.parameters
            self.pending_directory = written.directory
            return StoredJobData(data_id, (), request=request, written_samples=written.samples)
        start = self.start_job(TrainingRequested(request))
        if start is None:
            raise ValueError(f"the recipe planned no job for training request {request.id!r}")
        plan = start.plan
        self.reserved_sample_ids = plan.taken_sample_ids
        self.pending_parameters = start.parameters
        if not batches:
            stored = {sample.sample_id: sample for sample in self.store.read(plan.sample_ids)}
            samples = {sample_id: sample.sample for sample_id, sample in stored.items()}
            groups = {sample_id: sample.group for sample_id, sample in stored.items()}
            return plan.job_data(samples, groups, data_id, request)

        plan_batches = PlanBatches(self.store, tuple(batched(plan.entries, REQUEST_BATCH_SAMPLES)), data_id)
        directory = self.store.data.job_directories.write_batches(data_id, plan_batches)
        self.pending_directory = directory
        written_samples = WrittenSamples(directory.kind, directory.sample_count)
        self.written_request = WrittenRequestJobData(
            request.id, identity, directory, self.reserved_sample_ids, written_samples, start.parameters
        )
        return StoredJobData(data_id, (), request=request, written_samples=written_samples)

    def acknowledge(self, data_id: str) -> frozenset[str]:
        """The commit that submits the job data's job consumed it: return the consumed IDs, ``sample:<id>`` for each
        stored sample of the data, and the request's ID. The commit counts the samples trained, whatever the
        job's outcome; this process no longer holds them."""
        if self.pending is None or self.pending.data_id != data_id:
            raise ValueError(f"unknown data_id {data_id!r}")
        for sample_id in self.reserved_sample_ids:
            self.held.pop(sample_id, None)
            self.trained_sample_ids.add(sample_id)
        consumed = frozenset(consumed_sample_id(sample_id) for sample_id in self.reserved_sample_ids)
        self.reserved_sample_ids = ()
        if self.pending.request is not None:
            self.consume_request(self.pending.request.id)
            consumed = consumed | {self.pending.request.id}
        self.pending = None
        self.pending_parameters = {}
        self.pending_directory = None
        return consumed

    def release_job_data(self, data_id: str) -> None:
        """Forget the handed out job data without consuming anything; the next ``build_job_data`` selects again."""
        if self.pending is None or self.pending.data_id != data_id:
            raise ValueError(f"unknown data_id {data_id!r}")
        self.pending = None
        self.pending_parameters = {}
        self.pending_directory = None
        self.reserved_sample_ids = ()

    def release_requests(self, request_ids: frozenset[str]) -> None:
        """Forget the consumed requests ``request_ids``, whose commit is durable: the queue no longer gives them."""
        self.consumed_requests -= request_ids
