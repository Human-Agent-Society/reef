"""Worker sizing is generic; only component capability checks know the role."""

import pytest
from tests.support.harness_jobs import configured_component, evolution_config
from tests.support.strategies import resolve_task_scorer

from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.control.scenario.live_objects import LiveObjects
from reef.deploy.execution import process_executor_config
from reef.evaluation.harness import evaluation_selection
from reef.evaluation.harness.runner import evaluation_executor_config
from reef.execution.executor import WorkerSpec
from reef.execution.executor.config import executor_settings, select_executor
from reef.execution.executor.requirements import ExecutionRequirements
from reef.inference.http import InferenceProxyRuntime


def scorer(task, result):
    return 1.0


@pytest.mark.parametrize("workers, backend", [(1, "uni"), (8, "mp"), ("8", "mp")])
def test_generic_sizing_drives_real_recipe(workers, backend):
    config = {
        "execution": {
            "evolution": {"workers": workers, "resources": {"cpus_per_worker": "2", "gpus_per_worker": "0"}}
        },
        **evolution_config(),
    }
    recipe = load_recipe(HarnessEvolutionRecipe, config, {})
    live = LiveObjects(runtime=InferenceProxyRuntime(model_path="test", base_url="http://unused", api_key="dummy"))
    component = configured_component(recipe, live, execution=config)
    scorer = component.job_objects(recipe.job_settings()).scorer
    assert scorer is not None
    selected, needs = evaluation_selection(scorer, component.worker_executor)
    assert selected.settings.backend == backend
    assert needs.workers == int(workers)
    assert needs.cpus_per_worker == 2
    assert component.worker_executor.workers == int(workers)


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "many", None])
def test_invalid_generic_worker_count(workers):
    with pytest.raises(ValueError, match="workers"):
        executor_settings({}, {"workers": workers})


@pytest.mark.parametrize("field", ["cpus_per_worker", "gpus_per_worker"])
@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "nan", None, "many"])
def test_invalid_generic_resources(field, value):
    with pytest.raises(ValueError, match=field):
        executor_settings({}, {"resources": {field: value}})


@pytest.mark.parametrize("resources", [None, [], {"num_gpus": 1}, {"memory": 8}])
def test_unknown_resource_schema_rejected(resources):
    with pytest.raises(ValueError, match="resources"):
        executor_settings({}, {"resources": resources})


def test_gpu_resources_and_cpu_reservations_reach_ray_without_initializing_it():
    settings = executor_settings(
        {}, {"backend": "ray", "workers": 3, "resources": {"cpus_per_worker": 2, "gpus_per_worker": 0.5}}
    )
    selection, needs = evaluation_selection(resolve_task_scorer(scorer), settings)
    config = evaluation_executor_config(selection, needs, WorkerSpec(dict))
    assert selection.settings.backend == "ray"
    assert len(config.workers) == 3
    assert config.options == {"num_cpus": 2, "num_gpus": 0.5}


def test_omitted_gpu_request_preserves_component_requirement(monkeypatch):
    monkeypatch.setattr("reef.execution.executor.config.visible_cuda_devices", lambda: ("0", "1"))
    selected = select_executor(
        executor_settings({}, {"workers": 2}), role="evolution", requirements=ExecutionRequirements(gpus_per_worker=1)
    )
    assert selected.settings.backend == "mp"
    with pytest.raises(ValueError, match="below"):
        select_executor(
            executor_settings({}, {"resources": {"gpus_per_worker": 0}}),
            role="evolution",
            requirements=ExecutionRequirements(gpus_per_worker=1),
        )


@pytest.mark.parametrize("resource, option", [("cpus_per_worker", "num_cpus"), ("gpus_per_worker", "num_gpus")])
def test_conflicting_raw_actor_options_are_rejected(resource, option):
    settings = executor_settings({}, {"resources": {resource: 1}, "options": {option: 2}})
    with pytest.raises(ValueError, match="resources"):
        evaluation_selection(resolve_task_scorer(scorer), settings)


class VisibleDeviceWorker:
    def __init__(self):
        import os

        self.devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.pid = os.getpid()

    def placement(self):
        return self.pid, self.devices


def test_mp_assigns_disjoint_gpu_masks_before_worker_construction(monkeypatch):
    import os

    from reef.execution.executor import Executor

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-first,GPU-second")
    monkeypatch.setattr("reef.execution.executor.config.visible_cuda_devices", lambda: ("GPU-first", "GPU-second"))
    settings = executor_settings({}, {"workers": 2, "resources": {"gpus_per_worker": 1}})
    selection, needs = evaluation_selection(resolve_task_scorer(scorer), settings)
    config = evaluation_executor_config(selection, needs, WorkerSpec(VisibleDeviceWorker))
    executor = Executor.create(config)
    try:
        placements = executor.collective_rpc("placement")
        assert [devices for _, devices in placements] == ["GPU-first", "GPU-second"]
        assert len({pid for pid, _ in placements}) == 2
        assert all(pid != os.getpid() for pid, _ in placements)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-first,GPU-second"
    finally:
        executor.shutdown()


@pytest.mark.parametrize("role", ["training", "rollout"])
@pytest.mark.parametrize("selection", [{"workers": 1}, {"resources": {"gpus_per_worker": 1}}])
def test_slime_does_not_silently_ignore_generic_topology(role, selection):
    with pytest.raises(ValueError, match="model topology"):
        select_executor(executor_settings({}, selection), role=role)


def test_services_map_resource_requests_but_do_not_create_replicas(tmp_path):
    execution = {"services": {"workers": 1, "resources": {"cpus_per_worker": 2, "gpus_per_worker": 1}}}
    config = process_executor_config({"execution": execution}, {}, tmp_path, 30, tmp_path / "config.yaml")
    assert config.workers[0].options == {"num_cpus": 2, "num_gpus": 1}
    execution["services"]["workers"] = 2
    with pytest.raises(ValueError, match="replication"):
        process_executor_config({"execution": execution}, {}, tmp_path, 30, tmp_path / "config.yaml")
