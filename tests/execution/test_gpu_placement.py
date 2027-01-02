"""Reef reserves GPUs in one placement group and slices them into training and inference bundles."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.executor.placement import (
    GpuBundles,
    ModelGpuLayout,
    ModelGpuReservation,
    host_cache_fraction,
    host_gpu_count,
    reserve_model_gpus,
)


@pytest.mark.property
@pytest.mark.parametrize("total", [1, 2, 3, 4, 8])
@settings(max_examples=20)
@given(st.permutations(range(8)), st.lists(st.integers(0, 7), min_size=8, max_size=8))
@example(list(reversed(range(8))), [0, 1, 2, 3] * 2)
def test_every_layout_partitions_the_ordered_bundles_without_reassigning_devices(
    total: int, order: list[int], gpu_ids: list[int]
) -> None:
    # Placement indices need not follow GPU order. Different nodes can repeat device IDs.
    indices = [i for i in order if i < total]
    devices = gpu_ids[:total]
    bundles = GpuBundles(object(), indices.copy(), devices.copy())
    for training in range(total + 1):
        layout = ModelGpuLayout(training, total - training)
        assert (layout.total, layout.inference_offset) == (total, training)
        reservation = ModelGpuReservation(bundles, layout)
        train, serve = reservation.training, reservation.inference
        assert train.group is serve.group is bundles.group
        assert train.bundle_indices == indices[:training] and train.gpu_ids == devices[:training]
        assert serve.bundle_indices == indices[training:] and serve.gpu_ids == devices[training:]
        # A consumer may drain its local bundle lists without changing the reservation.
        train.bundle_indices.clear()
        serve.gpu_ids.clear()
        assert reservation.training.bundle_indices + reservation.inference.bundle_indices == indices
        assert reservation.training.gpu_ids + reservation.inference.gpu_ids == devices


@pytest.mark.property
def test_layout_rejects_impossible_shapes():
    for invalid in (-1, True, False, 1.0, None):
        with pytest.raises(ValueError, match="training_gpus must be a non-negative int"):
            ModelGpuLayout(invalid, 2)
        with pytest.raises(ValueError, match="inference_gpus must be a non-negative int"):
            ModelGpuLayout(2, invalid)
    with pytest.raises(ValueError, match="at least one GPU"):
        ModelGpuLayout(0, 0)
    with pytest.raises(ValueError, match="do not match"):
        ModelGpuReservation(GpuBundles(None, [0], [0]), ModelGpuLayout(2, 2))


@pytest.mark.property
def test_release_returns_the_group_once(monkeypatch):
    released = []
    # Release imports the module lazily; a stand-in keeps this test free of Ray.
    placement_module = ModuleType("ray.util.placement_group")
    placement_module.remove_placement_group = released.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ray.util.placement_group", placement_module)
    groups = [SimpleNamespace(id=f"pg-{i}") for i in range(3)]
    reservations = [
        ModelGpuReservation(GpuBundles(group, [0, 1], [0, 1]), ModelGpuLayout(i, 2 - i))
        for i, group in enumerate(groups)
    ]
    for times, reservation in enumerate(reservations, 1):
        for _ in range(times):
            reservation.release()
        assert released == groups[:times]


def test_real_ray_reservation_orders_bundles_by_node_and_device(monkeypatch):
    """A local Ray cluster with pretend GPUs exercises placement without CUDA."""
    ray = pytest.importorskip("ray")
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    ray.init(address="local", num_cpus=4, num_gpus=4, include_dashboard=False)
    try:
        reservation = reserve_model_gpus(ModelGpuLayout(training_gpus=2, inference_gpus=2), wait_log_interval_s=1)
        try:
            training, inference = reservation.training, reservation.inference
            assert sorted(training.gpu_ids + inference.gpu_ids) == [0, 1, 2, 3]
            assert training.gpu_ids == [0, 1] and inference.gpu_ids == [2, 3]
            assert set(training.bundle_indices).isdisjoint(inference.bundle_indices)
            assert training.group is inference.group
        finally:
            reservation.release()
        serving = reserve_model_gpus(ModelGpuLayout(training_gpus=0, inference_gpus=2), wait_log_interval_s=1)
        try:
            assert serving.training.bundle_indices == [] and len(serving.inference.gpu_ids) == 2
        finally:
            serving.release()
        assert not ray.util.placement_group_table() or all(
            entry["state"] == "REMOVED" for entry in ray.util.placement_group_table().values()
        )
    finally:
        ray.shutdown()


def test_the_host_gpu_count_is_never_below_what_the_deployment_says(tmp_path) -> None:
    assert host_gpu_count(3, tmp_path / "missing") == 3
    for name in ("0000:01:00.0", "0000:02:00.0"):
        (tmp_path / name).mkdir()
    assert (host_gpu_count(1, tmp_path), host_gpu_count(8, tmp_path)) == (2, 8)


@pytest.mark.property
@given(st.data())
def test_engine_caches_fit_in_host_memory_in_any_order_of_starts_and_exits(data) -> None:
    """SGLang's two steps, a reading of the free memory and a slow fill, in any order for engines of any size.

    One dead engine at a time can hold its memory for longer. The TLA+ model and the proof of the bound say the same.
    """
    sizes = data.draw(st.lists(st.sampled_from([1, 2, 4, 8]), min_size=1, max_size=6))
    gpus = sum(sizes) + data.draw(st.integers(0, 4))
    budget = data.draw(st.floats(-50, 2000))
    planned, filled, dead = [0.0] * len(sizes), [0.0] * len(sizes), 0.0
    for _ in range(data.draw(st.integers(0, 40))):
        engine = data.draw(st.integers(0, len(sizes) - 1))
        step = data.draw(st.sampled_from(["start", "fill", "fill", "exit", "crash", "free"]))
        if step == "start" and not planned[engine]:
            # An engine without memory for its cache refuses to start.
            planned[engine] = max((budget - sum(filled) - dead) * host_cache_fraction(sizes[engine], gpus), 0)
        elif step == "fill":
            filled[engine] += (planned[engine] - filled[engine]) * data.draw(st.sampled_from([0.3, 1]))
        elif step == "free":
            dead = 0.0
        elif step in ("exit", "crash") and (step == "exit" or not dead):
            dead = filled[engine] if step == "crash" else dead
            planned[engine] = filled[engine] = 0.0
        assert sum(filled) + dead <= max(budget, 0) * (1 + 1e-9)
