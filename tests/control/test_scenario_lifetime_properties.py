"""Registry publication, weightless scenarios and transitions between round stages."""

import time
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.control.evaluations.settlement import results
from reef.control.operations.recipe_rounds import open_round
from reef.control.recipe.rounds.access import RoundClosedError
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.scenario.live_objects import LiveObjects
from reef.core.errors import ScenarioNotFoundError
from reef.core.http.auth import RoundCredential
from tests.support.component_trainers import Dispatchers, _repository, _scenario
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime
from tests.support.trajectory_uploads import dispatcher_for


# Fixes: 5dc04ef32
@settings(max_examples=4, deadline=None)
@given(st.from_regex("flat-[a-z]{1,6}", fullmatch=True))
def test_records_only_reopen_does_not_require_weights_the_original_root_never_had(name):
    with TemporaryDirectory() as directory, closing(Dispatchers(Path(directory))) as dispatchers:
        factory = _repository(Path(directory))
        facts = DeclaredFacts()
        facts.trains_scenario_models = True
        initial, _ = dispatchers.open(
            live=LiveObjects(runtime=StubInferenceRuntime(), training=facts), backend_factory=factory
        )
        assert _scenario(initial, name=name).snapshot_queries.root_source.empty_weights
        initial.close()
        reopened, _ = dispatchers.open(live=LiveObjects(), backend_factory=factory)
        current = _scenario(reopened, name=name)
        assert current.components.names == () and not current.missing_weights()


# Fixes: 3811000aa
@settings(max_examples=5, deadline=None)
@given(st.lists(st.sampled_from(["math", "science"]), min_size=1, max_size=5))
def test_reloading_each_scenario_holds_its_own_procedure_lock_through_publication(order):
    with TemporaryDirectory() as directory, closing(dispatcher_for(Path(directory))) as dispatcher:
        registry = dispatcher.lifecycle.registry
        current = {name: registry.get_or_create(name) for name in ("math", "science")}
        locks = {name: registry.procedure_lock(name) for name in current}
        visited = []
        apply_settings = registry.apply_stored_settings

        def observe(instance):
            visited.append(instance.name)
            assert locks[instance.name].locked()
            assert registry.get_optional(instance.name) is current[instance.name]
            apply_settings(instance)

        with patch.object(registry, "apply_stored_settings", observe):
            for name in order:
                new = registry.reload(name)
                assert new is not current[name] and registry.get_optional(name) is new
                current[name] = new
                assert registry.procedure_lock(name) is locks[name] and not locks[name].locked()
        assert visited == order


# Fixes: 238be3e4b
@settings(max_examples=5, deadline=None)
@given(st.integers(1, 5), st.integers(1, 4))
def test_a_round_uses_the_loaded_scenario_and_cannot_return_to_source_after_testing(reads, checks):
    with TemporaryDirectory() as directory, closing(dispatcher_for(Path(directory))) as dispatcher:
        dispatcher.lifecycle.round_loop.stop()
        current = dispatcher.lifecycle.registry.get_or_create("s")
        with dispatcher.lifecycle.access.locked("s") as instance:
            assert current is instance
            run = scenario_recipe_runs(current).start("0" * 64, "weights", {}, actions=(), objectives=())
            scenario_recipe_rounds(current, run.run_id).open(0, 1, None, None)

            def credential(phase):
                return RoundCredential("s", run.run_id, 0, 1, phase, int(time.time()) + 600)

            for _ in range(reads):
                assert open_round(current, credential("src"))[1].stage == "src"
            for _ in range(checks):
                assert open_round(current, credential("tests"))[1].stage == "tests"
                with pytest.raises(RoundClosedError):
                    open_round(current, credential("src"))


# Fixes: 5a1327dda
@given(st.sampled_from([None, ScenarioNotFoundError, OSError]), st.integers(1, 10000))
def test_only_a_missing_scenario_is_benign_when_a_late_rollout_settles(failure, number):
    service = Mock()
    service.attempt = partial(results.EvaluationResults.attempt, service)
    service.settle.side_effect = None if failure is None else failure("evaluation")
    with patch.object(results, "logger") as logger:
        name = f"scenario-{number}"
        assert results.EvaluationResults.settle_changed(service, name, "evaluation-1") == (failure is not OSError)
        assert logger.exception.called == (failure is OSError)
        service.settle.assert_called_once_with(name, "evaluation-1")
