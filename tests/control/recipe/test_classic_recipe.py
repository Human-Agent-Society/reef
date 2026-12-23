"""A recipe of the classes Samples, Jobs and ActivationRule makes the same samples and jobs through the decision
interface (``ClassicRecipe``) as through the training pipeline."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.interface_control import MemoryControl, StoredEntry
from tests.support.recipe_files import SDPO_MOUNT, mounted_recipe, sft_recipe
from tests.support.sample_entries import grouped, request_entries
from tests.support.trajectories import recorded_trajectory

from recipes.sdpo.report import GridRolloutReport
from reef.control.recipe.classic import ClassicRecipe
from reef.control.recipe.host import SubprocessHost
from reef.control.recipe.interface.events import (
    ArtifactMade,
    RecordArrived,
    ServedChanged,
    TimePassed,
    TrainingRequested,
)
from reef.core.activation import MadeArtifact
from reef.core.training_request import TrainingRequest
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import PipelineContext
from reef.samples.staleness import ServedArtifacts
from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVIRONMENT = {"REEF_TOKEN": "test-token", "TINKER_API_KEY": "test-key", "REEF_MINIMAL_STATE_DIR": "/tmp/reef-minimal"}


def minimal() -> OfflinePipeline:
    """The runs that pass a check train, four a job (``data/scored_runs.recipe.yaml``), on the Tinker deployment of the
    minimal recipe."""
    deployment = REPO_ROOT / "recipes" / "minimal" / "examples" / "tinker" / "serve.yaml"
    return OfflinePipeline.from_deployment(deployment, Path(__file__).with_name("data") / "scored_runs.recipe.yaml")


def sdft() -> OfflinePipeline:
    """Reef's built-in SDFT classes (``data/sdft.recipe.yaml``) on the deployment of the sdft quickstart."""
    deployment = REPO_ROOT / "recipes" / "sdft" / "examples" / "quickstart" / "serve.yaml"
    return OfflinePipeline.from_deployment(deployment, Path(__file__).with_name("data") / "sdft.recipe.yaml")


def sft() -> OfflinePipeline:
    return OfflinePipeline(sft_recipe({"pipeline": {"jobs": {"config": {"job_samples": 3}}}}))


def runs(pipeline: OfflinePipeline) -> None:
    """Seven two-call runs; every third fails its check."""
    for run in range(7):
        question = {"role": "user", "content": f"What is {run} + 2?"}
        pipeline.call([question], "Let me add them.")
        answer = str(run + 2) if run % 3 else "0"
        last = pipeline.call(
            [question, {"role": "assistant", "content": "Let me add them."}, {"role": "user", "content": "Go on."}],
            answer,
        )
        pipeline.report([last], score=1.0 if run % 3 else 0.0)


def demonstrations(pipeline: OfflinePipeline) -> None:
    """Seven calls, each reported with a demonstration."""
    for run in range(7):
        receipt = pipeline.call([{"role": "user", "content": f"What is {run} + 1?"}], "I do not know.")
        pipeline.report([receipt], metadata={"teacher_context": f"The answer is {run + 1}."})


def sdpo() -> OfflinePipeline:
    config = {
        "pipeline": {
            "samples": {"config": {"groups_per_step": 1, "rollouts_per_group": 2}},
            "jobs": {"config": {"job_samples": 2}},
        }
    }
    return OfflinePipeline(mounted_recipe(SDPO_MOUNT, config), backend="slime", scenario="science")


def sdpo_steps(pipeline: OfflinePipeline) -> None:
    """Two steps of one group of two rollouts; the second rollout of each step answers correctly."""
    for step in range(2):
        for rollout in range(2):
            name = f"s{step}r{rollout}"
            pipeline.push(
                AgentRecord.create(
                    scenario=pipeline.scenario,
                    request_type=RequestType.INFERENCE,
                    agent_record_id=name,
                    artifact_id="slime-v3",
                    payload={
                        "messages": [{"role": "user", "content": f"Question {step}?"}],
                        "response": {"choices": [{"message": {"role": "assistant", "content": f"Answer {name}"}}]},
                    },
                )
            )
            body = GridRolloutReport(
                step=step, group=0, rollout=rollout, score=float(rollout), teacher_context=""
            ).to_dict(references=(name,))
            pipeline.push(
                AgentRecord.create(
                    scenario=pipeline.scenario,
                    request_type=RequestType.REPORT,
                    agent_record_id=f"report-{name}",
                    references=(name,),
                    payload=body,
                )
            )


def recorded(pipeline: OfflinePipeline, script: Callable[[OfflinePipeline], None]) -> list[AgentRecord]:
    """The records that ``script`` makes in ``pipeline``, in the order the pipeline read them."""
    script(pipeline)
    pipeline.close()
    return list(pipeline.records.values())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("make", "script"),
    [(minimal, runs), (sft, demonstrations), (sdft, demonstrations), (sdpo, sdpo_steps)],
    ids=["minimal", "sft", "sdft", "sdpo"],
)
@pytest.mark.parametrize("host", ["in-process", "subprocess"])
def test_the_interface_makes_the_samples_and_jobs_of_the_pipeline(monkeypatch, make, script, host):
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    records = recorded(make(), script)

    reference = make()
    reference_jobs = []
    for record in records:
        reference.push(record)
        while (job := reference.next_job()) is not None:
            reference_jobs.append((job.data, job.parameters))

    base = make()
    context = PipelineContext(
        base.scenario,
        base.recipe.report_type,
        training_mode=base.recipe.training_mode,
        job_parameters=base.pipeline.context.job_parameters,
    )
    # A recipe in its own process makes the same samples and jobs (``reef.control.recipe.host``).
    recipe = (
        ClassicRecipe.of(base.recipe, context)
        if host == "in-process"
        else SubprocessHost().start(base.recipe.stages(), context)
    )
    jobs = base.pipeline.classic_recipe.jobs
    # Control reads the stage classes' facts from the recipe's answer, not from the classes.
    assert recipe.facts == base.pipeline.facts
    assert (recipe.facts.job_samples, recipe.facts.buffer_size) == (jobs.job_samples, jobs.buffer_size)
    control = MemoryControl(recipe, scenario=base.scenario)
    job_samples = base.pipeline.facts.job_samples
    for record in records:
        control.give(RecordArrived(record))
        # The reference advances the stage before it looks for a job (``OfflinePipeline.next_job``); control's step
        # gives the time as well, then offers a job slot until the recipe starts no more jobs.
        control.give(TimePassed(time.time()))
        while control.offer_job(job_samples):
            pass

    recipe.close()
    assert reference_jobs, "the script makes at least one job"
    assert [(data.data_id, data.samples, parameters) for data, parameters in control.jobs] == [
        (data.data_id, data.samples, dict(parameters)) for data, parameters in reference_jobs
    ]
    # The store names each sample under its scenario (``<scenario>.<sample ID>``); the recipe names the sample ID.
    prefix = f"{base.scenario}."
    listing = reference.pipeline.store.store.listing(after_sequence=0, limit=1000)
    stored = {entry.sample_id.removeprefix(prefix): (entry.group, entry.stale) for entry in listing}
    assert {sample_id: (entry.group, entry.stale) for sample_id, entry in control.entries.items()} == {
        sample_id: (None if group is None else group.removeprefix(prefix), stale)
        for sample_id, (group, stale) in stored.items()
    }


def interface_of(pipeline: OfflinePipeline) -> MemoryControl:
    """A memory control of the classic recipe of ``pipeline``'s recipe, with its own stages."""
    context = PipelineContext(
        pipeline.scenario,
        pipeline.recipe.report_type,
        training_mode=pipeline.recipe.training_mode,
        job_parameters=pipeline.pipeline.context.job_parameters,
    )
    return MemoryControl(ClassicRecipe.of(pipeline.recipe, context), scenario=pipeline.scenario)


@pytest.mark.unit
def test_new_served_artifacts_mark_the_samples_that_lag_behind_as_the_pipeline_does(monkeypatch):
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)

    def lagging_runs(pipeline: OfflinePipeline) -> None:
        # Three passing runs of the artifact a1: fewer than the four samples of a job.
        for run in range(3):
            question = {"role": "user", "content": f"What is {run} + 2?"}
            last = pipeline.call([question], str(run + 2), artifact_id="a1")
            pipeline.report([last], score=1.0)

    records = recorded(minimal(), lagging_runs)
    served = ServedArtifacts(("a1", "a2"), commit_number=1)
    reference = minimal()
    for record in records:
        reference.push(record)
    reference.pipeline.produce()
    reference.pipeline.mark_stale(served)
    control = interface_of(minimal())
    for record in records:
        control.give(RecordArrived(record))
    control.give(ServedChanged(served))

    prefix = f"{reference.scenario}."
    listing = reference.pipeline.store.store.listing(after_sequence=0, limit=1000)
    stale = {entry.sample_id.removeprefix(prefix) for entry in listing if entry.stale}
    assert len(stale) == 3
    assert {sample_id for sample_id, entry in control.entries.items() if entry.stale} == stale
    assert not control.jobs


@pytest.mark.unit
def test_a_training_request_trains_the_samples_that_it_names_as_the_pipeline_does():
    records = recorded(sft(), demonstrations)[:4]
    reference = sft()
    for record in records:
        reference.push(record)
    reference.pipeline.produce()
    control = interface_of(sft())
    for record in records:
        control.give(RecordArrived(record))
    assert not control.jobs, "two samples are fewer than the three of an automatic job"

    sample_ids = tuple(control.entries)
    request = TrainingRequest("train these", "session", "artifact", id="request-1", samples=sample_ids)
    # The store names a sample under its scenario; the memory control names it as the recipe does.
    stored_ids = tuple(f"{reference.scenario}.{sample_id}" for sample_id in sample_ids)
    stored_request = replace(request, samples=stored_ids)
    reference.pipeline.queue_requests([stored_request])
    data = reference.pipeline.build_job_data(None)
    # SFT's jobs class writes a request's rows in batches, so the reference data holds none: its rows are the
    # request's samples with their stored groups.
    rows = tuple(
        grouped(stored, sample) for stored, sample in request_entries(reference.pipeline.sample_reads, stored_request)
    )
    control.give(TrainingRequested(request))

    assert len(control.jobs) == 1
    job_data, parameters = control.jobs[0]
    assert (job_data.data_id, job_data.samples) == (data.data_id, rows)
    assert parameters == dict(reference.pipeline.classic_recipe.jobs.job_parameters(data, ()))


@pytest.mark.unit
def test_the_activation_rule_decides_each_made_artifact():
    always = interface_of(sft())
    always.give(ArtifactMade("artifact-2", MadeArtifact("weights")))
    never = interface_of(
        OfflinePipeline(
            sft_recipe({"pipeline": {"jobs": {"config": {"job_samples": 3}}}, "activation": {"module": "never"}})
        )
    )
    never.give(ArtifactMade("artifact-2", MadeArtifact("weights")))
    assert always.activations == {"artifact-2": True}
    assert never.activations == {"artifact-2": False}


@pytest.mark.unit
def test_an_upload_trains_as_the_samples_class_renders_it():
    pipeline = OfflinePipeline(sft_recipe({"pipeline": {"jobs": {"config": {"job_samples": 1}}}}))
    upload = recorded_trajectory("call-1", {"messages": [{"role": "user", "content": "Hi"}]}, 1.0)
    control = interface_of(pipeline)
    control.entries["upload-1"] = StoredEntry(upload, None, origin="upload")
    # Control's polls: the next automatic job would take the upload, which the recipe can render. They plan no job.
    assert control.recipe.automatic_job_samples(control) == ("upload-1",)
    assert control.recipe.trains_upload("upload-1", upload)
    assert control.jobs == []
    assert control.offer_job(1)

    rendered = pipeline.pipeline.classic_recipe.samples.uploaded_sample(upload)
    assert len(control.jobs) == 1
    assert control.jobs[0][0].samples == (rendered,)


@pytest.mark.unit
def test_an_upload_that_the_samples_class_cannot_render_does_not_train(monkeypatch, caplog):
    pipeline = OfflinePipeline(sft_recipe({"pipeline": {"jobs": {"config": {"job_samples": 1}}}}))
    upload = recorded_trajectory("call-1", {"messages": [{"role": "user", "content": "Hi"}]}, 1.0)
    control = interface_of(pipeline)

    def refused(trajectory):
        raise ValueError("the upload is longer than max_tokens")

    monkeypatch.setattr(control.recipe.samples, "uploaded_sample", refused)
    assert not control.recipe.trains_upload("upload-1", upload)
    assert "uploaded trajectory upload-1" in caplog.text
