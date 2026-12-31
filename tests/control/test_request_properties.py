"""Request identity and per-component order must survive retries, settlement and cleanup."""

from contextlib import closing
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubFacts, StubTrainingComponent

from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import MODEL_INPUT
from reef.control.scenario.live_objects import LiveObjects, default_start
from reef.control.training_requests import TrainingRequestQueue
from reef.core.training_request import TrainingRequest
from reef.inference.null import NullInferenceRuntime
from reef.storage.scenario.records import RecordConflictError


# Fixes: 085fae090, 1b55b307f
@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["weights", "harness", None]), st.booleans()), min_size=1, max_size=10))
def test_settle_consumes_component_prefixes_then_delete_cancels_the_rest(actions):
    with closing(memory_coordination()) as coordination:
        requests = TrainingRequestQueue(coordination.work_queue)
        target, other = requests.of("s"), requests.of("t")
        unrelated = other.file(TrainingRequest(id="elsewhere", text="elsewhere", session="s-1", artifact_id="r-1"))
        consumed, blocked = set(), set()
        waiting = []
        for index, (component, done) in enumerate(actions):
            key = f"r{index}"
            row = TrainingRequest(id=key, text=key, session="s-1", artifact_id="r-1", component=component)
            original = target.file(row)
            assert target.file(row) == original
            with pytest.raises(RecordConflictError):
                target.file(replace(row, text="changed"))
            if done:
                consumed.add(key)
            else:
                blocked.add(component)
            if component in blocked:
                waiting.append(key)
        target.settle(consumed)
        assert [row.id for row in target.queued()] == waiting
        assert target.cancel_all("deleted") == len(waiting)
        assert target.cancel_all("deleted") == 0
        assert all(target.get(key).cancelled for key in waiting)
        assert other.get("elsewhere") == unrelated


class ScenarioModelFacts(StubFacts):
    """A trainer that accepts the starting model chosen by each scenario."""

    trains_scenario_models = True

    def model_start(self, model: str) -> DefaultStart:
        return DefaultStart(inputs={**self.default_start_inputs, MODEL_INPUT: model})


# Fixes: 6d5656d0e
@pytest.mark.unit
@given(st.from_regex("[a-zA-Z0-9]{1,20}/[a-zA-Z0-9._-]{1,20}", fullmatch=True))
def test_a_disabled_inference_runtime_does_not_constrain_the_training_model(model):
    live = LiveObjects(
        runtime=NullInferenceRuntime(), training=ScenarioModelFacts(StubTrainingComponent(shares_scenarios=True))
    )
    assert default_start(live, model).inputs[MODEL_INPUT] == model
