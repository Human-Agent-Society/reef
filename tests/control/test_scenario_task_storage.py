"""The stores that the trainers of one scenario share."""

from __future__ import annotations

from pathlib import Path

from tests.support.component_trainers import HARNESS, WEIGHTS, _dispatcher, _scenario


def test_each_component_reads_the_scenarios_samples_as_itself(tmp_path: Path) -> None:
    dispatcher, _ = _dispatcher(tmp_path)
    try:
        scenario = _scenario(dispatcher)
        weights, harness = (scenario.trainer_for(name).samples for name in (WEIGHTS, HARNESS))
        # The weights trainer owns the unnamed stores of the scenario.
        samples = dispatcher.storage.sample_store("agent", scenario.store)
        assert weights == samples.for_trainer("") and harness == samples.for_trainer(HARNESS)
    finally:
        dispatcher.close()
