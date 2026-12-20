"""Sample listing, filtering, request validation, and recipe read queries for ``TrainingPipeline``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence, Set
from typing import Any, Literal

from reef.control.recipe.interface import ControlQueries, RecipeAlgorithm, RecipeFacts, SampleOrigin, SampleSummary
from reef.control.trainers.pipeline_job_data import PipelineJobData
from reef.core.training_request import TrainingRequest
from reef.core.values import JsonValue
from reef.protocol.records import AgentRecord
from reef.protocol.training.job_data import SampleKind
from reef.samples.context import PipelineContext
from reef.storage.data.queries import MAX_QUERY_LIMIT
from reef.storage.scenario.samples import ListedSample, StoredSample, TrainerSamples
from reef.train.types import Sample, TrajectorySample


class PipelineReadsBase(ABC):
    """The pipeline that ``PipelineReads`` and ``PipelineQueries`` read.

    Values: a pipeline with these attributes and with the abstract members below. ``held`` and ``store_sequence``
    are the untrained samples and the store cursor that ``PipelineReads`` reads and changes, and ``job_data`` is
    the handed out job data, whose reserved samples no automatic job takes.

    Purpose: ``TrainingPipeline`` implements it for its ``PipelineReads`` and ``PipelineQueries`` collaborators.
    """

    facts: RecipeFacts
    held: dict[str, ListedSample]
    sample_reads: PipelineReads
    queries: PipelineQueries
    recipe: RecipeAlgorithm
    store_sequence: int
    trained_sample_ids: set[str]
    job_data: PipelineJobData
    context: PipelineContext

    @property
    @abstractmethod
    def accepts_imported_tasks(self) -> bool:
        """Whether the recipe trains the scenario's imported ``train`` tasks."""

    @property
    @abstractmethod
    def accepts_trajectories(self) -> bool:
        """Whether the trainer gives the pipeline uploaded trajectories."""

    @property
    @abstractmethod
    def store(self) -> TrainerSamples:
        """The trainer's samples."""

    @property
    @abstractmethod
    def training_mode(self) -> str:
        """The training mode selected for the pipeline: ``auto`` or ``manual``."""

    @abstractmethod
    def read_state(self, key: str) -> JsonValue:
        """The recipe state stored under ``key``, or None."""


class PipelineReads:
    """Store cursor reading, trainability checks, and request entry validation for ``TrainingPipeline``.

    Values: ``pipeline`` is the owning pipeline (``PipelineReadsBase``).

    Purpose: ``TrainingPipeline`` owns one as ``sample_reads`` to read untrained sample listings and validate requests.
    """

    def __init__(self, pipeline: PipelineReadsBase) -> None:
        self.pipeline = pipeline

    def reconcile_held(self) -> None:
        """Remove held sample IDs that left the store, left ``train``, or became stale."""
        if not self.pipeline.held:
            return
        ids = tuple(self.pipeline.held)
        live = {
            entry.sample_id for entry in self.pipeline.store.listed(ids) if entry.split == "train" and not entry.stale
        }
        for sample_id in ids:
            if sample_id not in live:
                self.pipeline.held.pop(sample_id, None)

    def read_store(self) -> None:
        """Read sample listings after the store cursor that this trainer reads: hold metadata for each untrained
        sample that it can train without retaining sample content in memory. Uploaded trajectories are batch-read once
        per page so ``RecipeAlgorithm.trains_upload`` still filters them, then only the listing is kept.

        Manual mode reads nothing: a request names its samples (``request_entries``), and a scenario can hold more
        trajectories than this process can keep in memory."""
        if self.pipeline.training_mode == "manual":
            return
        while listed_samples := self.pipeline.store.listing(after_sequence=self.pipeline.store_sequence):
            # Read the content of the untrained uploads of the page together: the recipe decides on the content.
            upload_ids = [
                listed.sample_id
                for listed in listed_samples
                if listed.component is None
                and listed.kind == "trajectory"
                and self.pipeline.accepts_trajectories
                and not self.trained_or_stale(listed)
            ]
            uploads = (
                {stored.sample_id: stored for stored in self.pipeline.store.read(upload_ids)} if upload_ids else {}
            )
            untrainable: list[str] = []
            for listed in listed_samples:
                self.pipeline.store_sequence = listed.sequence
                if self.trained_or_stale(listed):
                    self.pipeline.held.pop(listed.sample_id, None)
                    continue
                if listed.component is None and listed.kind == "trajectory":
                    upload = uploads.get(listed.sample_id)
                    keeps = (
                        self.pipeline.accepts_trajectories
                        and upload is not None
                        and isinstance(upload.sample, TrajectorySample)
                        and self.pipeline.recipe.trains_upload(upload.sample_id, upload.sample)
                    )
                else:
                    keeps = self.listed_trains(listed)
                if keeps:
                    self.pipeline.held[listed.sample_id] = listed
                elif listed.sample_id in self.pipeline.held:
                    untrainable.append(listed.sample_id)
            if untrainable:
                # A scenario can use one item more than once (RFC #1420). A use that does not train ends the held
                # sample only when no use of the item trains now.
                trains = {
                    entry.sample_id for entry in self.pipeline.store.listed(untrainable) if entry.split == "train"
                }
                for sample_id in untrainable:
                    if sample_id not in trains:
                        self.pipeline.held.pop(sample_id, None)

    def trained_or_stale(self, listed: ListedSample) -> bool:
        """Whether no automatic job of this trainer takes the sample of ``listed`` again: a commit counted it trained
        by this trainer, job data of this process consumed it (``trained_sample_ids``), or it carries the stale
        mark."""
        return (
            listed.train_counts.get(self.pipeline.store.trainer, 0) > 0
            or listed.sample_id in self.pipeline.trained_sample_ids
            or listed.stale
        )

    def trainable(self, stored: StoredSample) -> Sample | None:
        """The sample of ``stored`` when this trainer trains it, or None.

        A sample that this trainer's stages made trains, and another trainer's does not. A task of no component is an
        imported task: a ``train`` task trains when the jobs class accepts imported tasks, and an ``eval`` task never
        trains, since an evaluation runs it. A trajectory of no component is an upload, which trains only when the
        jobs class accepts uploads and the recipe can render it now (``RecipeAlgorithm.trains_upload``). The recipe
        renders it when it plans the job.
        """
        if stored.component is not None:
            # Another trainer's sample is that trainer's to train.
            return stored.sample if stored.component == self.pipeline.store.trainer else None
        if not isinstance(stored.sample, TrajectorySample):
            return stored.sample if stored.split == "train" and self.pipeline.accepts_imported_tasks else None
        if not self.pipeline.accepts_trajectories or not self.pipeline.recipe.trains_upload(
            stored.sample_id, stored.sample
        ):
            return None
        return stored.sample

    def listed_trains(self, listed: ListedSample) -> bool:
        """Whether this trainer trains the sample of ``listed``, as ``trainable`` decides from the content: a sample of
        a component when it is this trainer's, an imported task when it is in ``train`` and the jobs class accepts
        imported tasks, and an upload when the jobs class accepts uploads. It does not render an upload, so an upload
        that ``trainable`` skips can pass."""
        if listed.component is not None:
            return listed.component == self.pipeline.store.trainer
        if listed.kind == "task":
            return listed.split == "train" and self.pipeline.accepts_imported_tasks
        return self.pipeline.accepts_trajectories

    def has_unread_samples(self) -> bool:
        """Whether the store holds samples after the store cursor that this trainer reads."""
        return self.pipeline.training_mode == "auto" and bool(
            self.pipeline.store.listing(after_sequence=self.pipeline.store_sequence, limit=1)
        )

    def auto_sample_ids(self) -> tuple[str, ...]:
        """The sample IDs that the next automatic job takes, as the recipe chooses them, without reading content."""
        if self.pipeline.training_mode != "auto":
            return ()
        self.pipeline.queries.forget()
        return tuple(self.pipeline.recipe.automatic_job_samples(self.pipeline.queries))

    def auto_entries(self) -> tuple[tuple[StoredSample, Sample], ...]:
        """The samples that the next automatic job takes, as the recipe chooses them
        (``RecipeAlgorithm.automatic_job_samples``), in store order, each with its stored sample. Reads sample content
        only for the selected IDs. ``manual`` starts no automatic job, so it has none."""
        selected = self.auto_sample_ids()
        if not selected:
            return ()
        by_id = {stored.sample_id: stored for stored in self.pipeline.store.read(selected)}
        return tuple((by_id[sample_id], by_id[sample_id].sample) for sample_id in selected if sample_id in by_id)

    def request_entries(self, request: TrainingRequest) -> tuple[tuple[StoredSample, Sample], ...]:
        """The samples that ``request`` names and the store holds, in store order, each with the sample that it
        trains. A sample that trained before trains again; staleness does not apply, since the client chose.

        Raise ``ValueError`` when this trainer cannot train one of them (another trainer's sample, an ``eval`` or an
        imported task that it does not take, an upload that its stage cannot render), for samples of more than one
        kind, and for more than the stage's ``max_job_samples``.
        """
        return self.sample_entries(self.pipeline.store.read(request.samples))

    def sample_entries(self, samples: Sequence[StoredSample]) -> tuple[tuple[StoredSample, Sample], ...]:
        """``samples`` of a request, each with the sample that it trains; raise ``ValueError`` as
        ``request_entries`` does."""
        entries: list[tuple[StoredSample, Sample]] = []
        untrainable: list[str] = []
        for stored in samples:
            sample = self.trainable(stored)
            if sample is None:
                untrainable.append(stored.sample_id)
            else:
                entries.append((stored, sample))
        self.check_entries(untrainable, {stored.kind for stored, _ in entries}, len(entries))
        return tuple(entries)

    def check_entries(self, untrainable: Sequence[str], kinds: Set[SampleKind], entry_count: int) -> None:
        """Raise ``ValueError`` as ``request_entries`` does for a request whose stored samples have ``untrainable``
        IDs that this trainer cannot train, and ``entry_count`` others, of ``kinds``."""
        if untrainable:
            raise ValueError(f"this trainer cannot train the samples {sorted(untrainable)}")
        if len(kinds) > 1:
            raise ValueError("a request names samples of one kind: trajectories or tasks")
        limit = self.pipeline.facts.max_job_samples
        if limit is not None and entry_count > limit:
            raise ValueError(f"one job's data holds at most {limit} samples")

    def count_request_entries(self, request: TrainingRequest, *, all_stored: bool) -> int:
        """The number of the samples of ``request`` that this trainer trains (``listed_trains``); raise ``ValueError``
        as ``request_entries`` does for a sample that it does not train. With ``all_stored``, raise ``ValueError``
        first when the store lacks a sample that ``request`` names.

        It reads the listing of the samples (``SampleStore.listed``), not their content: a request can name tens of
        thousands of trajectories, whose content is gigabytes. So it does not render an upload: the recipe leaves an
        upload that the samples class cannot render out of the request's job, as it does for an automatic job
        (``ClassicRecipe.job``).
        """
        stored_ids: set[str] = set()
        untrainable: list[str] = []
        kinds: set[SampleKind] = set()
        for listed in self.pipeline.store.listed(request.samples):
            stored_ids.add(listed.sample_id)
            if self.listed_trains(listed):
                kinds.add(listed.kind)
            else:
                untrainable.append(listed.sample_id)
        unknown = sorted(set(request.samples) - stored_ids)
        if all_stored and unknown:
            raise ValueError(f"the scenario holds no samples {unknown}")
        entry_count = len(stored_ids) - len(untrainable)
        self.check_entries(untrainable, kinds, entry_count)
        return entry_count

    def check_request(self, request: TrainingRequest) -> None:
        """Raise ``ValueError`` unless this trainer can run ``request``: the store holds each sample that it names,
        and ``request_entries`` takes them; a request that names none needs a stage that
        ``reads_requests``."""
        if not request.samples:
            if not self.pipeline.facts.reads_requests:
                raise ValueError("the request names no samples to train")
            return
        self.count_request_entries(request, all_stored=True)

    def next_job_listing(self) -> tuple[Mapping[str, Any], ...]:
        """The samples of the next automatic job (``auto_sample_ids``) as JSON: ``sample_id``, ``kind``, ``group``,
        ``component`` and ``train_count`` of this trainer, read from held metadata without reading content."""
        return tuple(
            {
                "sample_id": listed.sample_id,
                "kind": listed.kind,
                "group": listed.group,
                "component": listed.component,
                "train_count": listed.train_counts.get(self.pipeline.store.trainer, 0),
            }
            for sample_id in self.auto_sample_ids()
            if (listed := self.pipeline.held.get(sample_id)) is not None
        )


class PipelineQueries(ControlQueries):
    """The reads that a training pipeline answers for its recipe (``ControlQueries``).

    Values: ``pipeline`` is the pipeline. A sample's origin is ``recipe`` for a sample of the pipeline's trainer,
    ``upload`` for a trajectory of no component and ``imported`` for a task of no component; another trainer's
    samples are not the recipe's to read as untrained.

    Purpose: ``TrainingPipeline`` makes one and gives it with each event (``TrainingPipeline.give``). In ``auto`` mode
    the untrained samples are the ones that the pipeline holds (``TrainingPipeline.held``) and that no job data
    reserved, so a read costs no query. In ``manual`` mode the pipeline holds none, and the read lists the store
    without content. Either list stays until the pipeline gives the next event or reads the next automatic job
    (``forget``).
    """

    def __init__(self, pipeline: PipelineReadsBase) -> None:
        self.pipeline = pipeline
        #: The untrained samples, listed once for each event; None before the first read.
        self.listed_untrained: list[SampleSummary] | None = None
        #: The position of each sample of ``listed_untrained``, by ID; None before the first page.
        self.positions: dict[str, int] | None = None

    def forget(self) -> None:
        """Drop what the reads of the last event listed, so that the next read lists the samples again."""
        self.listed_untrained = None
        self.positions = None

    @staticmethod
    def summary(listed: ListedSample) -> SampleSummary:
        """The summary of one stored sample of this scenario, from its listing."""
        origin: SampleOrigin
        if listed.component is not None:
            origin = "recipe"
        elif listed.kind == "trajectory":
            origin = "upload"
        else:
            origin = "imported"
        return SampleSummary(
            listed.sample_id, listed.kind, listed.group, origin, "train" if listed.split == "train" else "eval"
        )

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        reader = self.pipeline.context.records
        found = {} if reader is None else reader.read_many(record_ids)
        return tuple(found[record_id] for record_id in record_ids)

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        if not sample_ids:
            return ()
        planned = self.pipeline.job_data.planned_samples
        if planned is None:
            read = {stored.sample_id: stored.sample for stored in self.pipeline.store.read(sample_ids)}
            return tuple(read[sample_id] for sample_id in sample_ids)
        missing = [sample_id for sample_id in dict.fromkeys(sample_ids) if sample_id not in planned]
        if missing:
            for stored in self.pipeline.store.read(missing):
                planned[stored.sample_id] = stored
        return tuple(planned[sample_id].sample for sample_id in sample_ids)

    def untrained(self) -> list[SampleSummary]:
        """Every untrained sample that the recipe reads, in store order, read once until ``forget``."""
        if self.listed_untrained is not None:
            return self.listed_untrained
        pipeline = self.pipeline
        reserved = set(pipeline.job_data.reserved_sample_ids)
        untrained: list[SampleSummary] = []
        if pipeline.training_mode == "auto":
            pipeline.sample_reads.read_store()
            pipeline.sample_reads.reconcile_held()
            untrained = [
                self.summary(listed) for sample_id, listed in pipeline.held.items() if sample_id not in reserved
            ]
        else:
            trainer = pipeline.store.trainer
            after_sequence = 0
            while listed := pipeline.store.store.listing(after_sequence=after_sequence, limit=MAX_QUERY_LIMIT):
                after_sequence = listed[-1].sequence
                untrained.extend(
                    self.summary(entry)
                    for entry in listed
                    if entry.component in (trainer, None)
                    and not entry.stale
                    and not entry.train_counts.get(trainer)
                    and entry.sample_id not in reserved
                    and entry.sample_id not in pipeline.trained_sample_ids
                )
            # A scenario can use one item more than once (RFC #1420): the recipe reads each sample once.
            untrained = list({summary.sample_id: summary for summary in untrained}.values())
        self.listed_untrained = untrained
        return untrained

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        untrained = self.untrained()
        if self.positions is None:
            self.positions = {summary.sample_id: index for index, summary in enumerate(untrained)}
        start = 0 if after is None else self.positions[after] + 1
        return tuple(untrained[start : start + limit])

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple[SampleSummary, ...]:
        return tuple(self.summary(entry) for entry in self.pipeline.store.listed(sample_ids))

    def imported_tasks(self, split: Literal["train", "eval"]) -> tuple[SampleSummary, ...]:
        # A scenario can use one item more than once (RFC #1420): the recipe reads each task once.
        tasks = {
            entry.sample_id: self.summary(entry)
            for entry in self.pipeline.store.store.listed_imported_tasks()
            if entry.split == split
        }
        return tuple(tasks.values())

    def running_job_ids(self) -> tuple[str, ...]:
        pending = self.pipeline.job_data.pending
        return () if pending is None else (pending.data_id,)

    def state(self, key: str) -> JsonValue:
        return self.pipeline.read_state(key)
