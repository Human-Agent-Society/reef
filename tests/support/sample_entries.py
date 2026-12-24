"""The samples of a training request, each with the sample that it trains, read with their content.

Production counts and checks a request from the sample listing (``PipelineReads.count_request_entries``) and leaves
the content to the job data. Tests read the content to check which samples a request's job takes.
"""

from __future__ import annotations

from dataclasses import replace

from reef.control.trainers.pipeline_queries import PipelineReads
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import Sample, TrajectorySample
from reef.storage.scenario.samples import StoredSample


def trainable(reads: PipelineReads, stored: StoredSample) -> Sample | None:
    """The sample of ``stored`` when the trainer of ``reads`` trains it, or None.

    A sample that this trainer's stages made trains, and another trainer's does not. A task of no component is an
    imported task: a ``train`` task trains when the jobs class accepts imported tasks, and an ``eval`` task never
    trains. A trajectory of no component is an upload, which trains only when the jobs class accepts uploads and the
    recipe can render it now (``RecipeAlgorithm.trains_upload``).
    """
    pipeline = reads.pipeline
    if stored.component is not None:
        return stored.sample if stored.component == pipeline.store.trainer else None
    if not isinstance(stored.sample, TrajectorySample):
        return stored.sample if stored.split == "train" and pipeline.facts.accepts_imported_tasks else None
    if not pipeline.facts.accepts_trajectories or not pipeline.recipe.trains_upload(stored.sample_id, stored.sample):
        return None
    return stored.sample


def request_entries(reads: PipelineReads, request: TrainingRequest) -> tuple[tuple[StoredSample, Sample], ...]:
    """The samples that ``request`` names and the store holds, in store order, each with the sample that it trains.

    Raise ``ValueError`` as ``PipelineReads.check_entries`` does for a sample that the trainer cannot train, for
    samples of more than one kind, and for more than the stage's ``max_job_samples``.
    """
    entries: list[tuple[StoredSample, Sample]] = []
    untrainable: list[str] = []
    for stored in reads.pipeline.store.read(request.samples):
        sample = trainable(reads, stored)
        if sample is None:
            untrainable.append(stored.sample_id)
        else:
            entries.append((stored, sample))
    reads.check_entries(untrainable, {stored.kind for stored, _ in entries}, len(entries))
    return tuple(entries)


def grouped(stored: StoredSample, sample: Sample) -> Sample:
    """``sample`` as job data trains it: a trajectory of a stored group without its own ``group_id`` gets the group."""
    if isinstance(sample, TrajectorySample) and sample.group_id is None and stored.group is not None:
        return replace(sample, group_id=stored.group)
    return sample
