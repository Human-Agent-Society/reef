"""Role-aware selection must not confuse local processes with GPU launchers."""

from __future__ import annotations

import sys
from itertools import product
from types import ModuleType, SimpleNamespace

import pytest

from reef.deploy.execution import process_executor_config, process_executor_selection
from reef.execution.executor.config import (
    ExecutorSettings,
    WorkerResources,
    executor_settings,
    local_gpu_assignments,
    select_executor,
)
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.requirements import ExecutionRequirements
from reef.execution.executor.uniproc import UniProcExecutor
from reef.train.slime_backend.reef_adapters.executors.config import slime_executor_class
from reef.train.slime_backend.reef_adapters.executors.ray import SlimeRayExecutor


def test_service_auto_uses_placement_only_when_local_cuda_is_not_set():
    for resources, placement, local in product((False, True), repeat=3):
        context = {
            "role": "services",
            "requires_resources": resources,
            "in_ray_placement_group": placement,
            "local_cuda": local,
        }
        if resources and local:
            with pytest.raises(ValueError, match="cannot combine"):
                select_executor(ExecutorSettings(), **context)
        else:
            decision = select_executor(ExecutorSettings(), **context)
            assert decision.settings.backend == ("ray" if (resources or placement) and not local else "uni")
            assert decision.reason
        for backend in ("uni", "ray", "custom:Executor"):
            explicit = ExecutorSettings(backend, {"custom_option": 1})
            assert select_executor(explicit, **context).settings == explicit


def test_auto_profile_keeps_options_and_rejects_conflicting_cuda():
    settings = executor_settings({"executors": {"gpu": {"backend": "auto", "options": {"num_gpus": 2}}}}, "gpu")
    result = select_executor(settings, role="services")
    assert result.settings == ExecutorSettings("ray", {"num_gpus": 2})
    with pytest.raises(ValueError, match="cannot combine"):
        select_executor(settings, role="services", local_cuda=True)
    assert executor_settings({}, None).backend == "auto"


@pytest.mark.parametrize("placement_group", [None, object()])
def test_only_existing_ray_placement_context_changes_default(monkeypatch, placement_group):
    ray = ModuleType("ray")
    ray.is_initialized = lambda: True
    util = ModuleType("ray.util")
    util.get_current_placement_group = lambda: placement_group
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "ray.util", util)
    assert process_executor_selection({}, {}).settings.backend == ("ray" if placement_group else "uni")
    assert process_executor_selection({}, {"executor": "uni"}).settings.backend == "uni"
    assert process_executor_selection({}, {"cuda": 0}).settings.backend == "uni"
    ray.is_initialized = lambda: False
    assert process_executor_selection({}, {}).settings.backend == "uni"


def test_ray_address_alone_does_not_import_or_select_ray(monkeypatch):
    monkeypatch.delitem(sys.modules, "ray", raising=False)
    monkeypatch.setenv("RAY_ADDRESS", "ray://cluster:10001")
    assert process_executor_selection({}, {}).settings.backend == "uni"
    assert "ray" not in sys.modules


def test_service_resources_auto_select_ray_without_starting_it(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "ray", raising=False)
    config = process_executor_config({}, {"resources": {"num_gpus": 2}}, tmp_path, 30, tmp_path / "config.yaml")
    assert config.backend is RayExecutor
    assert config.workers[0].options == {"num_gpus": 2}
    assert "ray" not in sys.modules
    config = process_executor_config({}, {"cuda": 0}, tmp_path, 30, tmp_path / "config.yaml")
    assert config.backend is UniProcExecutor


@pytest.mark.parametrize("backend", [None, "auto", "ray"])
def test_slime_auto_maps_to_specialized_backend_before_launch(backend):
    assert slime_executor_class(backend) is SlimeRayExecutor


@pytest.mark.parametrize("backend", ["mp", "uni"])
def test_slime_rejects_unsupported_builtin_gpu_launchers(backend):
    with pytest.raises(ValueError, match="not a GPU launcher"):
        slime_executor_class(backend)


def test_slime_component_auto_and_cli_auto_override_yaml(caplog):
    from reef.train.slime_backend.reef_adapters.startup import configure_executors

    args = SimpleNamespace(reef_executor_backend="auto")
    with caplog.at_level("INFO"):
        configure_executors(args, {}, [])
    assert args.reef_executor_backend == "ray"
    assert "training: executor=ray" in caplog.text
    assert "Slime model workers" in caplog.text
    args.reef_executor_backend = "auto"
    configure_executors(args, {"execution": {"training": "custom:Training"}}, ["--reef-executor-backend", "auto"])
    assert args.reef_executor_backend == "ray"


@pytest.mark.parametrize("gpus", [1, 8])
def test_train_group_auto_resolves_before_create(gpus):
    from reef.train.slime_backend.reef_adapters.train_groups import SlimeTrainGroup

    group = SlimeTrainGroup(
        SimpleNamespace(reef_executor_backend="auto", reef_train_executor_options={}), 1, gpus, pg=None
    )
    assert group._executor_launch.backend is SlimeRayExecutor
    assert group._executor is None


def test_unknown_service_backend_does_not_fall_back(tmp_path):
    with pytest.raises(ValueError, match="unknown executor backend 'nonexistent'; use one of: mp, ray, uni"):
        process_executor_config({}, {"executor": "nonexistent"}, tmp_path, 30, tmp_path / "config.yaml")


@pytest.mark.parametrize(
    "requirements, expected",
    [
        (ExecutionRequirements(), "uni"),
        (ExecutionRequirements(workers=4), "mp"),
        (ExecutionRequirements(cluster=True), "ray"),
    ],
)
def test_component_needs_drive_selection_not_installed_hardware(monkeypatch, requirements, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("RAY_ADDRESS", "ray://cluster:10001")
    selected = select_executor(ExecutorSettings(), role="evolution", requirements=requirements)
    assert selected.settings.backend == expected


def test_unsupported_component_launcher_is_rejected():
    requirements = ExecutionRequirements(workers=2, supported_backends=("uni",))
    with pytest.raises(ValueError, match="does not support"):
        select_executor(ExecutorSettings(), role="evolution", requirements=requirements)


def test_scorer_can_declare_gpu_needs_without_yaml(monkeypatch):
    from reef.evaluation.harness.runner import evaluation_selection
    from reef.evaluation.harness.scoring import TaskScorer

    class GPUScorer(TaskScorer):
        def execution_requirements(self):
            return ExecutionRequirements(gpus_per_worker=1)

        def score(self, task, result):
            return 1.0

    monkeypatch.setattr("reef.execution.executor.config.visible_cuda_devices", lambda: ("0", "1"))
    selected, requirements = evaluation_selection(GPUScorer(), ExecutorSettings(workers=2))
    assert selected.settings.backend == "mp"
    assert requirements.workers == 2 and requirements.gpus_per_worker == 1
    with pytest.raises(ValueError, match="below"):
        evaluation_selection(GPUScorer(), ExecutorSettings(workers=2, resources=WorkerResources(gpus_per_worker=0)))


@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "1"])
def test_invalid_gpu_requirement_is_rejected(value):
    with pytest.raises(ValueError, match="gpus_per_worker"):
        ExecutionRequirements(gpus_per_worker=value)


@pytest.mark.parametrize("visible", [0, 1, 2, 4, 8])
def test_local_gpu_workers_get_disjoint_masks_or_require_explicit_ray(monkeypatch, visible):
    devices = tuple(f"GPU-{i}" for i in range(visible))
    monkeypatch.setattr("reef.execution.executor.config.visible_cuda_devices", lambda: devices)
    monkeypatch.setattr("reef.execution.executor.config.in_ray_placement_group", lambda: False)
    for workers, count in product(range(1, 5), repeat=2):
        requirements = ExecutionRequirements(workers=workers, gpus_per_worker=count)
        if workers * count > visible:
            with pytest.raises(ValueError, match="explicitly select ray"):
                select_executor(ExecutorSettings(), role="evolution", requirements=requirements)
            selected = select_executor(ExecutorSettings("ray"), role="evolution", requirements=requirements)
            assert selected.settings.backend == "ray"
            continue
        selected = select_executor(ExecutorSettings(), role="evolution", requirements=requirements)
        assert selected.settings.backend == ("uni" if workers == 1 else "mp")
        masks = local_gpu_assignments(requirements)
        assert [len(mask) for mask in masks] == [count] * workers
        assert tuple(device for mask in masks for device in mask) == devices[: workers * count]


def test_cpu_selection_never_probes_cuda(monkeypatch):
    def forbidden():
        raise AssertionError("CPU-only execution probed GPUs")

    monkeypatch.setattr("reef.execution.executor.config.visible_cuda_devices", forbidden)
    assert select_executor(ExecutorSettings(workers=2), role="evolution").settings.backend == "mp"


@pytest.mark.parametrize("workers, expected", [(1, "uni"), (2, "ray")])
def test_worker_topology_honors_existing_ray_placement_group(monkeypatch, workers, expected):
    monkeypatch.setattr("reef.execution.executor.config.in_ray_placement_group", lambda: True)
    assert select_executor(ExecutorSettings(workers=workers), role="evolution").settings.backend == expected
    assert select_executor(ExecutorSettings("mp", workers=workers), role="evolution").settings.backend == "mp"


def test_fractional_gpu_reservations_require_ray():
    with pytest.raises(ValueError, match="fractional reservations"):
        select_executor(ExecutorSettings(), role="evolution", requirements=ExecutionRequirements(gpus_per_worker=0.5))
