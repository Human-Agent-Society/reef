"""SAO's recipe files on Reef: the recipe that each one makes, and a full accept -> train -> commit loop against a
stub training component.

A recipe file of SAO names the generic weight recipe, the built-in ``sao`` algorithm and the samples class
``ScoredRolloutSamples``. Everything here is torch/ray free so it runs in the minimal CI gate. The samples class is
covered by ``tests/samples/test_scored_rollout_samples.py``, and the Slime algorithm by the ``test_sao_*`` modules
of ``tests/slime_backend/``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.component_trainers import advance_job
from tests.support.config_helpers import example_sections, load_deployment, recipe_file_of
from tests.support.conversations import conversation
from tests.support.polling import became_true
from tests.support.records import report
from tests.support.runtime_stubs import STUB_ROOT, StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.samples import sample_store
from tests.support.samples_service import make_samples
from tests.support.serving import wait_for_serving
from tests.support.stored_checkpoints import store_checkpoints

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.config import stage_config_in_pipeline
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.plugins import PluginConfigError
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.snapshot import SnapshotRef
from reef.core.training_jobs import SavedCheckpoint
from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.core.trajectory.rendering import rendered_job_data
from reef.deploy.scenario_cli import recipe_object
from reef.deploy.server.startup_recipes import DeploymentRecipes
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import PipelineContext
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.jobs.distill import DistillJobData
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling

EXAMPLES = Path(__file__).resolve().parents[3] / "recipes" / "sao" / "examples"

#: The samples class that SAO's recipe files name in their ``pipeline`` section.
SAMPLES_MODULE = "reef.plugins.samples:ScoredRolloutSamples"


def sao_recipe(pipeline: Mapping[str, Any] | None = None, **sections: Any) -> WeightTrainingRecipe:
    """The weight recipe that an SAO recipe file makes: the ``sao`` objective and ``ScoredRolloutSamples``, with the
    ``pipeline`` section's other stages and the other config ``sections``."""
    return load_recipe(
        WeightTrainingRecipe,
        {
            "data": {"job_parameters": {"objective": "sao"}},
            "pipeline": {"samples": {"module": SAMPLES_MODULE}, **(pipeline or {})},
            **sections,
        },
        {},
    )


def single_rollout_recipe() -> WeightTrainingRecipe:
    """SAO's stages with jobs of one sample; with a runtime batch size of 1 each rollout is one optimizer step."""
    return sao_recipe({"jobs": {"config": {"job_samples": 1}}})


def sao_processor(
    context: PipelineContext, job_samples: int | None = None, stores: PipelineStores | None = None
) -> TrainingPipeline:
    return TrainingPipeline(
        context,
        stores=stores,
        samples=ScoredRolloutSamples.from_config({}, context=context, environ={}),
        jobs=DistillJobData(context, None, job_samples),
    )


def _sao_inference(agent_record_id: str, *, artifact_id: str | None = "artifact-3") -> AgentRecord:
    """A served call of one turn, without training tensors, as the inference service records it."""
    record = conversation(agent_record_id, 1)
    payload: dict[str, Any] = dict(record.payload)
    # The inference service records the artifact that answered.
    if artifact_id:
        payload["artifact_id"] = artifact_id
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload=payload,
        agent_record_id=agent_record_id,
        artifact_id=artifact_id,
        created_at=record.created_at,
    )


# --- recipe ---------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("example", "max_artifact_lag"),
    [
        ("ceobench/serve.yaml", 64),
        ("imo_answerbench/serve.yaml", 18),
        ("imo_answerbench/serve-30b.yaml", 18),
        ("imo_answerbench/serve-30b-multi.yaml", 4),
    ],
)
def test_example_recipe_file_names_the_sao_algorithm(example: str, max_artifact_lag: int) -> None:
    deployment = EXAMPLES / example
    with patch.dict(os.environ, {"SAO_BATCH": "128", "SAO_CKPT_DIR": "/tmp/sao", "REEF_TOKEN": "token"}):
        settings = service_config_from_mapping(load_deployment(deployment))
        recipe = DeploymentRecipes(settings, os.environ).load(recipe_object(recipe_file_of(deployment)))

    assert type(recipe) is WeightTrainingRecipe
    assert recipe.report_type is ScoredRolloutReport
    stages = recipe.stages()
    assert (stages.samples.plugin_class, stages.jobs.plugin_class) == (ScoredRolloutSamples, DistillJobData)
    # The recipe file sets the staleness bound that control reads; the jobs do not carry it.
    assert recipe.max_artifact_lag == max_artifact_lag
    parameters = recipe.parameters_by_kind("slime")
    assert set(parameters) == {"trajectory", "task"}
    assert parameters["trajectory"]["objective"] == "sao"
    assert parameters["trajectory"]["algorithm_options"] == {"length-adaptive-lambda": True, "lambda-alpha": "1.5"}


@pytest.mark.unit
def test_sao_recipe_defaults_are_reef_side_only() -> None:
    recipe = sao_recipe()

    # Objective defaults live with the Slime implementation. The Reef recipe
    # owns only its stages.
    stages = recipe.stages()
    assert (stages.samples.plugin_class, stages.jobs.plugin_class) == (ScoredRolloutSamples, DistillJobData)
    # Without a configured buffer_size the buffer holds the data of one job.
    sized = sao_recipe({"jobs": {"config": {"job_samples": 128}}})
    assert TrainingPipeline.of(sized.stages(), PipelineContext("math")).facts.buffer_size == 128


@pytest.mark.unit
def test_sao_recipe_reads_reef_side_config() -> None:
    recipe = sao_recipe({"jobs": {"config": {"job_samples": 2, "buffer_size": 16}}})

    jobs = TrainingPipeline.of(recipe.stages(), PipelineContext("math")).classic_recipe.jobs
    assert (jobs.job_samples, jobs.buffer_size) == (2, 16)


@pytest.mark.unit
@pytest.mark.parametrize("example", ["imo_answerbench/serve.yaml", "ceobench/serve.yaml"])
def test_example_pipeline_section_builds_the_sao_stages(example: str) -> None:
    # The deployment file and its recipe file, recipe.yaml.
    deployment = example_sections(EXAMPLES / example)
    recipe = load_recipe(WeightTrainingRecipe, {"pipeline": stage_config_in_pipeline(deployment)["pipeline"]}, {})
    # One job is one optimizer step: the recipe file's job-samples is Slime's global batch size.
    global_batch_size = deployment["recipe"]["jobs"]["job-samples"]
    assert int(deployment["recipe"]["config"]["job-parameters"]["options"]["global-batch-size"]) == global_batch_size

    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("math"))
    assert pipeline.facts.job_samples == global_batch_size

    classic = pipeline.classic_recipe
    assert isinstance(classic.samples, ScoredRolloutSamples)
    assert classic.samples.exclusive_sources, "every rollout owns its inference records"
    assert isinstance(classic.jobs, DistillJobData)
    assert pipeline.facts.buffer_size is not None and pipeline.facts.buffer_size >= global_batch_size


@pytest.mark.unit
@pytest.mark.parametrize("key", ["batch_size", "batch-size"])
def test_sao_recipe_refuses_batch_size_in_the_recipe_config(key: str) -> None:
    with pytest.raises(RecipeConfigError, match="does not consume"):
        load_recipe(WeightTrainingRecipe, {"data": {key: 2}}, {})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        ({"jobs": {"config": {"batch_size": 8}}}, "DistillJobData: unknown config fields: batch_size"),
        ({"jobs": {"config": {"buffer_size": 0}}}, "buffer_size must be None or a positive int"),
        ({"jobs": {"config": {"groups_per_step": 2}}}, "groups_per_step"),
        ({"samples": {"config": {"batch_size": 2}}}, "ScoredRolloutSamples: unknown config fields: batch_size"),
    ],
)
def test_sao_recipe_refuses_a_bad_stage_config_when_the_pipeline_builds(
    pipeline: dict[str, Any], message: str
) -> None:
    samples = {"module": SAMPLES_MODULE, **pipeline.get("samples", {})}
    recipe = load_recipe(WeightTrainingRecipe, {"pipeline": {**pipeline, "samples": samples}}, {})
    with pytest.raises(PluginConfigError, match=message):
        TrainingPipeline.of(recipe.stages(), PipelineContext("math"))


@pytest.mark.unit
def test_sao_options_belong_in_the_job_parameters_and_only_the_bound_in_the_algorithm_section() -> None:
    # The generic weight recipe names no algorithm class, so its algorithm section configures none: SAO's options
    # go in each job's algorithm_options. The staleness bound stays in the section, which control reads.
    with pytest.raises(RecipeConfigError, match=r"recipe\.algorithm"):
        sao_recipe(algorithm={"max-artifact-lag": 4, "lambda-alpha": "1.5"})

    recipe = sao_recipe(algorithm={"max-artifact-lag": 4})
    assert recipe.max_artifact_lag == 4
    assert recipe.parameters_by_kind("slime")["trajectory"] == {"objective": "sao"}


# --- e2e: accept -> train -> commit ----------------------------------------


class _SAOComponent(StubTrainingComponent):
    """A training component that renders and prepares each job's data as the Slime component does, one sample per
    step.

    ``payloads`` lists the prepared Slime payload of each job. Each job saves
    one checkpoint whose metrics carry SAO's async telemetry, as a real SAO
    backend reports it (the shapes are asserted in test_sao_slime_component).
    """

    def __init__(self, checkpoint_root: Path) -> None:
        super().__init__(checkpoint_root)
        self.payloads: list[dict[str, Any]] = []

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        data, left_out = rendered_job_data(job.data.read(), CharTemplate())
        assert left_out == ()
        prepared = prepare_slime_job(
            data,
            job.parameters["objective"],
            {},
            StepScheduling(**job.parameters.get("scheduling", {})),
            step_size=1,
        )
        assert prepared.payload is not None
        self.payloads.append(dict(prepared.payload))
        [checkpoint] = super().train(job)
        return (
            SavedCheckpoint(
                0, checkpoint.path, checkpoint.artifact_path, {"sao/critic_updates": 2, "sao/actor_trained": 1}
            ),
        )


def _repository(tmp_path: Path) -> ArtifactBackend:
    return InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")


def _sao_dispatcher(
    tmp_path: Path,
    recipe: WeightTrainingRecipe,
    live: LiveObjects,
    *,
    repository: ArtifactBackend | None = None,
    agent_dir: Path | None = None,
) -> Dispatcher:
    return assemble_dispatcher(
        _repository(tmp_path) if repository is None else repository,
        live=live,
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(agent_dir),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    ).start()


def _rollout(dispatcher: Dispatcher, index: int, score: float) -> None:
    """Accept rollout ``i<index>`` as served by the scenario's served artifact, and its report."""
    served = dispatcher.lifecycle.registry.get_or_create("math").serving_artifact_id()
    dispatcher.records.accept_record(_sao_inference(f"i{index}", artifact_id=served))
    dispatcher.records.accept_record(report(f"r{index}", f"i{index}", score=score))


def _wait_for_finished_jobs(dispatcher: Dispatcher, count: int) -> None:
    if not became_true(
        lambda: JobLoopState.from_dict(dispatcher.lifecycle.registry.get_or_create("math").trainer.state).finished_jobs
        == count,
        timeout_seconds=5.0,
        interval_seconds=0.01,
    ):
        pytest.fail(f"scenario did not finish {count} jobs: {dispatcher.training_status.build()}")


def _checkpoint_commits(dispatcher: Dispatcher) -> list[CommitRecord]:
    history = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    return [
        record for record in history if (record.metrics or {}).get("training_job", {}).get("event") == "checkpoint"
    ]


@pytest.mark.unit
def test_sao_submits_every_batch_with_the_sao_objective() -> None:
    parameters = sao_recipe().parameters_by_kind("slime")["trajectory"]

    assert parameters == {"objective": "sao"}, "the training component owns the step schedule"


@pytest.mark.integration
def test_dispatcher_runs_a_full_sao_train_step_per_rollout(tmp_path) -> None:
    component = _SAOComponent(tmp_path / "checkpoints")
    dispatcher = _sao_dispatcher(tmp_path, single_rollout_recipe(), live_objects(component))
    try:
        _rollout(dispatcher, 1, 0.9)

        # A component batch size of 1 => exactly one accepted rollout is one training job,
        # submitted asynchronously by the dispatcher's training worker.
        _wait_for_finished_jobs(dispatcher, 1)

        [job] = component.submitted
        assert [source_record_id(item) for item in job.data.read().samples] == ["i1"]
        [payload] = component.payloads
        assert payload["loss"] == "sao"
        # SAO defers advantages to the critic in the backend; reef ships none.
        assert "advantages" not in payload
        assert trajectory_reward(job.data.read().samples[0]) == pytest.approx(0.9)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_an_activation_rule_that_activates_nothing_keeps_the_checkpoint_from_serving(tmp_path) -> None:
    component = _SAOComponent(tmp_path / "checkpoints")
    inference = StubInferenceRuntime()
    recipe = sao_recipe({"jobs": {"config": {"job_samples": 1}}}, activation={"module": "never"})
    dispatcher = _sao_dispatcher(tmp_path, recipe, live_objects(component, inference))
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        wait_for_serving(dispatcher)
        base = inference.activated[:]
        served = scenario.repository.require_current_artifact()
        _rollout(dispatcher, 1, 0.9)

        _wait_for_finished_jobs(dispatcher, 1)

        # The checkpoint is published as the chain tip, but never serves: only the root snapshot was activated.
        assert inference.activated == base
        [job] = component.submitted
        [record] = _checkpoint_commits(dispatcher)
        assert record.checkpoint and not record.activated
        assert record.metrics["training_job"] == {
            "job_id": job.job_id,
            "backend": component.facts.name,
            "event": "checkpoint",
            "step": 0,
        }
        assert scenario.repository.require_current_artifact() == served
        assert scenario.repository.checkpoint_artifact == record.snapshot
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_sao_train_step_swaps_the_served_artifact(tmp_path) -> None:
    # The paper's async claim: after a step, the artifact that answers an
    # inference IS the freshly-trained one, not the pre-train head.
    component = _SAOComponent(tmp_path / "checkpoints")
    inference = StubInferenceRuntime()
    dispatcher = _sao_dispatcher(
        tmp_path,
        single_rollout_recipe(),
        live_objects(component, inference),
        agent_dir=tmp_path / "records",
    )
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        wait_for_serving(dispatcher)
        pre_head = scenario.repository.require_current_artifact()
        pre_served = scenario.serving_artifact_id()

        _rollout(dispatcher, 1, 0.9)

        _wait_for_finished_jobs(dispatcher, 1)
        head = scenario.repository.require_current_artifact()
        wait_for_serving(dispatcher)
        # The new head is the saved snapshot of the trained checkpoint, and it
        # actually moved off the pre-train head (guards against a constant stub).
        assert head.revision != pre_head.revision
        # The runtime loaded the checkpoint once, and the scenario serves its artifact.
        assert inference.activated == [pre_head.revision, "w1"]
        assert pre_served != scenario.serving_artifact_id() == scenario.repository.materialize(head).artifact_id
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_sao_recovers_its_job_state_from_the_commit_log_after_restart(tmp_path) -> None:
    # Kill/restart recovery at the pipeline level: drop the in-memory dispatcher
    # and rebuild the scenario from durable state ALONE (commit history + snapshot),
    # then prove the job state was reconstructed, not remembered, and that
    # training resumes at the next rollout from the last checkpoint.
    # The component keeps its jobs across the restart; the inference runtime starts anew.
    component = _SAOComponent(tmp_path / "checkpoints")
    agent_dir = tmp_path / "records"
    repository = _repository(tmp_path)

    def _make_dispatcher() -> Dispatcher:
        recipe = single_rollout_recipe()
        return _sao_dispatcher(tmp_path, recipe, live_objects(component), repository=repository, agent_dir=agent_dir)

    first = _make_dispatcher()
    try:
        _rollout(first, 1, 0.9)
        _wait_for_finished_jobs(first, 1)
    finally:
        first.close()

    # Simulated restart: discard the dispatcher, rebuild over the SAME durable
    # commit history + repository backend. Nothing carries the state in memory.
    del first
    second = _make_dispatcher()
    try:
        recovered = second.lifecycle.registry.get_or_create("math")

        state = JobLoopState.from_dict(recovered.trainer.state)
        assert (state.finished_jobs, state.jobs) == (1, ())  # from the commit history
        assert state.start == str(tmp_path / "checkpoints" / "1")
        assert recovered.store.durable
        # SAO's async telemetry is carried opaquely on the durable record, so a
        # checkpoint's schedule cadence survives the restart that produced it.
        [record] = _checkpoint_commits(second)
        assert record.metrics["sao/critic_updates"] == 2
        assert record.metrics["sao/actor_trained"] == 1

        # Training resumes at the next rollout from the first job's checkpoint.
        _rollout(second, 2, 0.5)
        _wait_for_finished_jobs(second, 2)
        assert [job.start for job in component.submitted] == [
            component.base_start,
            str(tmp_path / "checkpoints" / "1"),
        ]
        assert source_record_id(component.submitted[-1].data.read().samples[0]) == "i2"
    finally:
        second.close()


@pytest.mark.integration
def test_sao_train_step_recovers_across_a_restart(tmp_path) -> None:
    # Restore the job state and record progress as scenario recovery does;
    # retained records from the first rollout must not train again. The
    # samples service stores the samples of both rollouts before the first
    # job, as items of the scenario, so the second one survives the
    # restart.
    component = _SAOComponent(tmp_path / "checkpoints")

    def _trainer(storage, session, algorithm_state: Mapping[str, Any] | None = None) -> Trainer:
        return Trainer.build(
            "math",
            session.records,
            pipeline_factory=lambda context, stores: sao_processor(context, job_samples=1, stores=stores),
            job_loop=JobLoop(store_checkpoints(component, "math", None), scenario="math"),
            job_parameters=sao_recipe().parameters_by_kind("slime"),
            root=STUB_ROOT,
            algorithm_state=algorithm_state,
            samples=sample_store(storage, "math", session).for_trainer(""),
        )

    first_storage = SQLiteScenarioStorage(tmp_path / "records")
    first_session = first_storage.open("math")
    for item in (
        _sao_inference("i1"),
        report("r1", "i1", score=1.0),
        _sao_inference("i2"),
        report("r2", "i2", score=0.5),
    ):
        first_session.records.append(item)
    first = _trainer(first_storage, first_session)
    make_samples(first)
    consumed: set[str] = set()
    # Submission, the checkpoint decision and the job's end are one commit each.
    for step in range(1, 4):
        result = advance_job(first.jobs)
        assert result is not None
        prepared = first.jobs.prepare_commit(result)
        first_session.append_commit(
            expected_commit_number=step - 1,
            commit=CommitRecord(
                scenario="math",
                commit_number=step,
                snapshot=SnapshotRef("snapshot:base", "base"),
                checkpoint=False,
                algorithm_state=prepared.algorithm_state,
                high_water_sequence=prepared.high_water_sequence,
                high_water_offset=prepared.high_water_offset,
                consumed_ids=prepared.consumed_ids,
            ),
        )
        first.jobs.settle_commit(prepared)
        consumed |= prepared.consumed_ids
    assert JobLoopState.from_dict(first.state).finished_jobs == 1
    assert first_session.records.count("math") == 4
    first_session.close()
    first_storage.close()

    second_storage = SQLiteScenarioStorage(tmp_path / "records")
    second_session = second_storage.open("math")
    try:
        second = _trainer(second_storage, second_session, prepared.algorithm_state)
        second.data.restore_consumed_records(frozenset(consumed))
        make_samples(second)
        assert JobLoopState.from_dict(second.state).finished_jobs == 1
        assert advance_job(second.jobs) is not None
        assert [source_record_id(job.data.read().samples[0]) for job in component.submitted] == [
            "i1",
            "i2",
        ]
    finally:
        second_session.close()
        second_storage.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
