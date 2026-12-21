"""Control stores the state that a recipe keeps (``PutState``) and answers the recipe's read of it."""

from pathlib import Path

import pytest
from tests.support.samples import data_storage
from tests.support.threshold_pipeline import threshold_pipeline

from reef.control.recipe.interface.decisions import PutState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.samples.context import PipelineContext
from reef.storage.data.tasks import ComponentTaskStorage, TaskStorage


def pipeline_on(task_storage: TaskStorage) -> TrainingPipeline:
    pipeline = threshold_pipeline(PipelineContext("s"))
    pipeline.use_stores(PipelineStores(task_storage, None))
    return pipeline


@pytest.mark.unit
def test_a_pipeline_without_a_scenario_session_keeps_the_recipes_state_in_memory() -> None:
    pipeline = threshold_pipeline(PipelineContext("s"))
    assert pipeline.queries.state("rounds/1") is None
    pipeline.decisions.carry_out((PutState("rounds/1", {"step": "train", "scores": [0.5, None]}), PutState("best", 1)))
    assert pipeline.queries.state("rounds/1") == {"step": "train", "scores": [0.5, None]}
    assert pipeline.queries.state("best") == 1
    pipeline.decisions.carry_out((PutState("best", None), PutState("never-stored", None)))
    assert pipeline.queries.state("best") is None


@pytest.mark.integration
def test_the_recipes_state_is_there_after_a_restart_and_each_component_has_its_own(tmp_path: Path) -> None:
    storage = data_storage(tmp_path / "records")
    session = storage.open("s")
    weights = pipeline_on(ComponentTaskStorage(session.tasks, "weights"))
    weights.decisions.carry_out((PutState("rounds/1", {"step": "score"}), PutState("best", 0), PutState("gone", "x")))
    weights.decisions.carry_out((PutState("best", 1), PutState("gone", None)))
    harness = pipeline_on(ComponentTaskStorage(session.tasks, "harness"))
    assert harness.queries.state("best") is None, "a trainer reads only its own recipe's state"
    session.close()
    storage.close()

    storage = data_storage(tmp_path / "records")
    session = storage.open("s")
    try:
        restarted = pipeline_on(ComponentTaskStorage(session.tasks, "weights"))
        assert restarted.queries.state("rounds/1") == {"step": "score"}
        assert restarted.queries.state("best") == 1, "a later value replaces the earlier one"
        assert restarted.queries.state("gone") is None
    finally:
        session.close()
        storage.close()


@pytest.mark.unit
@pytest.mark.parametrize("value", [float("nan"), {"scores": [float("inf")]}, {"made": object()}])
def test_a_state_value_is_a_json_value_with_finite_numbers(value: object) -> None:
    with pytest.raises(ValueError, match="JSON value with finite numbers"):
        PutState("score", value)  # type: ignore[arg-type]
