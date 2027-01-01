from __future__ import annotations

import types
from itertools import product

import pytest
from tests.support.stub_engine import bare_worker

from reef.execution.executor.delegating import DelegatingExecutor
from reef.execution.executor.uniproc import UniProcExecutor
from reef.inference.engines.sglang.config import SGLangSettings

torch = pytest.importorskip("torch")
ray = pytest.importorskip("ray", reason="requires the optional Ray runtime")
pytest.importorskip("slime")

from slime.utils import dp_schedule, misc

from reef.inference.engines.sglang import worker as sglang_worker
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm
from reef.train.slime_backend.preparation import to_slime_rollout_data
from reef.train.slime_backend.reef_adapters import batches


@pytest.fixture
def killed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, dict[str, object]]]:
    """Answer each Ray call in this process, and record the target and the options of each ``ray.kill``."""
    killed: list[tuple[object, dict[str, object]]] = []
    monkeypatch.setattr(ray, "get", lambda handles, **_kwargs: handles)
    monkeypatch.setattr(
        ray,
        "wait",
        lambda refs, num_returns=1, **_kwargs: (list(refs[:num_returns]), list(refs[num_returns:])),
    )
    monkeypatch.setattr(ray, "kill", lambda target, **options: killed.append((target, options)))
    return killed


class _RecordingRolloutExecutor(DelegatingExecutor):
    def _init_executor(self):
        self.calls = []
        self.closed = False
        executor = self

        class Worker:
            def __getattr__(self, name):
                def invoke(*args, **kwargs):
                    executor.calls.append((name, args, kwargs))
                    return name

                return invoke

            def shutdown(self):
                executor.closed = True

        self._rpc = UniProcExecutor.from_workers([Worker()], owned=True)


def test_rollout_manager_routes_entire_serving_lifecycle_through_custom_executor():
    from reef.inference.engines.control import EngineControl

    args = SGLangSettings("model", 1, 1, 1, executor=_RecordingRolloutExecutor)
    manager = EngineControl(args, "placement")
    executor = manager._serving
    assert executor.config.options == {"config": args, "pg": "placement"}
    methods = [
        "inference_url",
        "get_runtime_load_ids",
        "pause_generation_for_update",
        "continue_generation_after_update",
        "terminate_updatable_engines",
        "updatable_engines",
        "recover_updatable_engines",
    ]
    for method in methods:
        assert getattr(manager, method)() == method
    assert manager.load_adapter_from_disk("adapter", "/release/adapter", "deployment:3") == "load_adapter_from_disk"
    assert manager.load_weights_from_disk("/release", "deployment:4") == "load_weights_from_disk"
    assert executor.calls[-2:] == [
        ("load_adapter_from_disk", ("adapter", "/release/adapter", "deployment:3"), {}),
        ("load_weights_from_disk", ("/release", "deployment:4"), {}),
    ]
    manager.shutdown()
    assert executor.closed


def test_rollout_init_failure_releases_already_launched_engines(monkeypatch, killed):
    engine = types.SimpleNamespace(shutdown=_RemoteMethod("shutdown"))

    class Cluster:
        def __init__(self, config, pg):
            self.group = types.SimpleNamespace(all_engines=[engine])
            self.routers = []

        def start(self):
            raise RuntimeError("failed init")

    monkeypatch.setattr(sglang_worker, "SGLangCluster", Cluster)
    args = SGLangSettings("model", 1, 1, 1)
    with pytest.raises(RuntimeError, match="failed init"):
        sglang_worker.SGLangWorker(args, "borrowed-placement")
    assert [target for target, _ in killed] == [engine]


def _worker(group, config=None):
    """A bare serving worker over ``group``, with the inference control its constructor builds."""
    config = SGLangSettings("model", 1, 1, 1) if config is None else config
    cluster = types.SimpleNamespace(group=group, routers=[])
    return bare_worker(sglang_worker.SGLangWorker, "SGLang", config.pause_mode, config=config, cluster=cluster)


def healthy_engine() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        check_health=_RemoteMethod(None), shutdown=_RemoteMethod(None), pause_generation=_RemoteMethod(None)
    )


class _ServerGroup:
    def __init__(self, engines: list[object | None]) -> None:
        self.all_engines = engines
        self.recover_calls = 0

    def recover(self):
        self.recover_calls += 1
        self.all_engines[:] = [engine or healthy_engine() for engine in self.all_engines]


class _RemoteMethod:
    def __init__(self, result: object) -> None:
        self.result = result

    def remote(self, *_args, **_kwargs):
        return self.result


@pytest.mark.property
def test_recovery_starts_only_dead_engines(killed):
    for present in product((False, True), repeat=4):
        initial = [healthy_engine() if alive else None for alive in present]
        group = _ServerGroup(initial.copy())
        worker = _worker(group)
        assert worker.recover_updatable_engines() == present.count(False)
        assert group.recover_calls == int(not all(present))
        assert all(engine is not None for engine in group.all_engines)
        assert all(
            before is after for before, after in zip(initial, group.all_engines, strict=True) if before is not None
        )
        assert worker.recover_updatable_engines() == 0
        assert group.recover_calls == int(not all(present))
    assert killed == []


@pytest.mark.integration
def test_reef_external_fields_are_tensorized_without_patching_slime() -> None:
    data = {
        "action_masks": [[1, 0]],
        "advantages": [[0.5, -0.25]],
        "topk_indices": [[[3, 7], [4, 8]]],
        "prm_teacher_topk_log_probs_cand": [[[[-0.1, -0.2], [-0.3, -0.4]]]],
    }

    from tests.support.objectives import SLIME_ALGORITHMS

    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

    # Each family declares its own columns; the manager applies whatever the
    # active family declared. Both sets here, so one call covers the table.
    declared = {
        **resolve_loss_family(SLIME_ALGORITHMS["sao"]).rollout_tensor_dtypes,
        **resolve_loss_family("openclawrl").rollout_tensor_dtypes,
    }
    # Preserve ragged metadata while detaching non-contiguous training fields.
    views = [torch.arange(n * 2.0, requires_grad=True)[::2] for n in range(1, 6)]
    metadata = [[1], [2, 3]]
    data.update(returns=views, teacher_tokens=metadata)
    batches.tensorize_external_fields(data, declared)
    assert data["teacher_tokens"] is metadata
    for row, expected in zip(data["returns"], views, strict=True):
        assert row.is_contiguous() and not row.requires_grad
        torch.testing.assert_close(row, expected)

    assert data["action_masks"][0].dtype == torch.int32
    assert data["advantages"][0].dtype == torch.float32
    assert data["topk_indices"][0].dtype == torch.int64
    assert data["prm_teacher_topk_log_probs_cand"][0].is_contiguous()


@pytest.mark.integration
def test_uncertain_weight_update_synchronously_retires_engine_handles(killed) -> None:
    engines = [
        types.SimpleNamespace(shutdown=_RemoteMethod("shutdown-0")),
        types.SimpleNamespace(shutdown=_RemoteMethod("shutdown-1")),
    ]
    group = _ServerGroup(list(engines))
    manager = _worker(group, SGLangSettings("model", 1, 1, 1, pause_mode="retract"))

    assert manager.terminate_updatable_engines() == 2
    assert group.all_engines == [None, None]
    assert [engine for engine, _ in killed] == engines
    assert all(kwargs == {"no_restart": True} for _, kwargs in killed)
    assert manager.terminate_updatable_engines() == 0
    assert manager.recover_updatable_engines() == len(engines)
    assert all(new is not old for new, old in zip(group.all_engines, engines, strict=True))
    assert manager.recover_updatable_engines() == 0
    assert len(killed) == len(engines)


@pytest.mark.unit
def test_recovered_engine_is_paused_before_an_in_place_update_continues(killed) -> None:
    lifecycle: list[str] = []

    class RecordingRemote:
        def __init__(self, event: str) -> None:
            self.event = event

        def remote(self, *args):
            lifecycle.append(f"{self.event}:{','.join(map(str, args))}")
            return self.event

    class DeadServerGroup(_ServerGroup):
        def recover(self):
            self.all_engines[:] = [
                types.SimpleNamespace(check_health=_RemoteMethod(object()), pause_generation=RecordingRemote("pause"))
            ]

    manager = _worker(DeadServerGroup([None]))
    manager.control.paused = True

    manager.recover_updatable_engines()

    assert lifecycle == ["pause:in_place"]


@pytest.mark.unit
@pytest.mark.parametrize("pause_mode", ["retract", "in_place"])
def test_a_pause_before_a_publication_reaches_each_live_engine_in_the_configured_mode(killed, pause_mode: str) -> None:
    """Each engine actor clears its own cache in a retracting pause (``tests/inference/engines/sglang/test_sglang_engine.py``)."""
    calls: list[str] = []

    class RecordingRemote:
        def __init__(self, event: str) -> None:
            self.event = event

        def remote(self, *args):
            calls.append(":".join((self.event, *map(str, args))))
            return self.event

    engines = [
        types.SimpleNamespace(check_health=_RemoteMethod(object()), pause_generation=RecordingRemote("pause"))
        for _ in range(2)
    ]
    # The dead slot recovers later; the pause fences the engines that survive.
    group = _ServerGroup([*engines, None])
    manager = _worker(group, SGLangSettings("model", 1, 1, 1, pause_mode=pause_mode))

    manager.pause_generation_for_update()

    assert calls == [f"pause:{pause_mode}"] * 2


@pytest.mark.property
def test_the_artifact_id_follows_each_sample_through_partial_multi_step_partitions(monkeypatch):
    manager = _manager_for_schedule(monkeypatch, global_batch_size=99, keys=("producing_artifact_ids",))
    for sizes in product(range(2, 6), repeat=2):
        ids = list(range(sum(sizes)))
        artifacts = [f"artifact-{i}" if i % 3 else None for i in ids]
        packed = manager._split_train_data_by_dp(
            {
                "tokens": [[i] for i in ids],
                "rollout_ids": ids,
                "external_step_sizes": list(sizes),
                "producing_artifact_ids": artifacts,
            }
        )
        for rank, fields in enumerate(packed):
            expected = ids[: sizes[0]][rank::2] + ids[sizes[0] :][rank::2]
            assert fields["partition"] == expected
            assert fields["producing_artifact_ids"] == [artifacts[i] for i in expected]
            assert [row.item() for row in fields["tokens"]] == expected


def _round_robin_dp_schedule(_args, config, total_lengths, *, global_batch_size, rollout_indices):
    """Stand-in packer: one micro-batch per rank per step, samples dealt round-robin."""
    dp_size = config["dp_size"]
    partitions = [list(range(rank, len(total_lengths), dp_size)) for rank in range(dp_size)]
    micro_batches = [[list(range(len(partitions[rank])))] for rank in range(dp_size)]
    return partitions, micro_batches, [1], [global_batch_size]


def _manager_for_schedule(monkeypatch: pytest.MonkeyPatch, *, global_batch_size: int, keys: tuple[str, ...] = ()):
    monkeypatch.setattr(dp_schedule, "build_dp_schedule", _round_robin_dp_schedule)
    monkeypatch.setattr(ray, "put", lambda value, **_kwargs: value)
    monkeypatch.setattr(misc, "Box", lambda value: value)
    args = types.SimpleNamespace(
        global_batch_size=global_batch_size,
        rollout_data_transport="object-store",
        custom_rollout_data_keys=keys,
        reef_rollout_tensor_dtypes={},
    )
    return batches.TrainingBatchProcessor(args, {"dp_size": 2})


@pytest.mark.unit
def test_distillation_sampler_rows_follow_noncontiguous_rank_partitions(monkeypatch):
    family = SdftAlgorithm()
    manager = _manager_for_schedule(monkeypatch, global_batch_size=4, keys=family.rollout_data_keys)
    manager.tensor_dtypes = dict(family.rollout_tensor_dtypes)
    rows = []
    for number, recorded in enumerate((True, False, False, True), 1):
        tokens = [0, *range(number)]
        probabilities = [-float(number)] * number if recorded else []
        rows.append([f"s{number}", tokens, [1] * number, probabilities, 1.0, tokens, 1.0])
    payload = {"loss": "sdft", "samples": rows, "rollout_ids": list(range(4)), "external_step_sizes": [4]}
    packed = manager.prepare_external_train_data(to_slime_rollout_data(payload, family))
    for rank, fields in enumerate(packed):
        assert fields["partition"] == [rank, rank + 2]
        assert "rollout_log_probs" not in fields
        for local, index in enumerate(fields["partition"]):
            values = fields["distill_sampler_log_probs"][local]
            assert values.dtype == torch.float32
            assert fields["distill_sampler_present"][local] == bool(rows[index][3])
            assert values.tolist() == (rows[index][3] or [0.0] * (index + 1))


@pytest.mark.unit
def test_dp_packaging_splices_reef_step_sizes_with_a_partial_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _manager_for_schedule(monkeypatch, global_batch_size=99)

    packed = manager._split_train_data_by_dp(
        {
            "tokens": [[10], [11], [20], [30], [31], [40]],
            "rollout_ids": [0, 0, 1, 2, 2, 3],
            "external_step_sizes": [2, 2],
        }
    )

    # step 0 = rollouts {0, 1} = samples [0, 1, 2]; step 1 = rollouts {2, 3} = samples [3, 4, 5]
    assert [rank["partition"] for rank in packed] == [[0, 2, 3, 5], [1, 4]]
    assert [[row.tolist() for row in rank["tokens"]] for rank in packed] == [[[10], [20], [30], [40]], [[11], [31]]]
    assert [rank["micro_batch_indices"] for rank in packed] == [[[0, 1], [2, 3]], [[0], [1]]]
    assert packed[0]["num_microbatches"] == [1, 1]
    assert packed[0]["global_batch_sizes"] == [2, 2]

    partial = manager._split_train_data_by_dp(
        {"tokens": [[1], [2], [3], [4], [5]], "rollout_ids": [0, 1, 2, 3, 4], "external_step_sizes": [3, 2]}
    )
    assert partial[0]["global_batch_sizes"] == [3, 2]
    assert [rank["partition"] for rank in partial] == [[0, 2, 3], [1, 4]]


@pytest.mark.unit
def test_packing_many_steps_visits_each_rollout_row_a_bounded_number_of_times(monkeypatch: pytest.MonkeyPatch) -> None:
    class RolloutIds(list[int]):
        """An ordered list of integer rollout IDs, with repeats allowed.

        Each instance starts with zero visits. Each iterator yields IDs in list order and increments
        the same instance counter once per ID yielded, including on repeated or partial traversals.
        """

        visits = 0

        def __iter__(self):
            for rollout_id in super().__iter__():
                self.visits += 1
                yield rollout_id

    # The second row of each rollout comes after all the first rows.
    rollouts = RolloutIds([*range(64), *range(64)])
    processor = _manager_for_schedule(monkeypatch, global_batch_size=2)
    ranks = processor.prepare_external_train_data(
        {
            "tokens": [[index] for index in range(len(rollouts))],
            "rollout_ids": rollouts,
            "external_step_sizes": [2] * 32,
        }
    )

    assert ranks[0]["partition"] == [row for index in range(0, 64, 2) for row in (index, index + 64)]
    assert ranks[1]["partition"] == [row for index in range(1, 64, 2) for row in (index, index + 64)]
    assert rollouts.visits <= 4 * len(rollouts)


def test_shutdown_retires_the_engines_and_the_router_once(killed):
    engine = types.SimpleNamespace(shutdown=_RemoteMethod("shutdown"))
    group = _ServerGroup([engine])
    worker = _worker(group, SGLangSettings("model", 1, 1, 1, pause_mode="retract"))
    stopped = []
    router = types.SimpleNamespace(
        is_alive=lambda: False,
        terminate=lambda: stopped.append("terminate"),
        join=lambda timeout: stopped.append("join"),
    )
    worker.cluster.routers.append(router)
    worker.shutdown()
    worker.shutdown()
    assert [target for target, _ in killed] == [engine]
    assert group.all_engines == [None]
    assert stopped == ["join"] and worker.cluster.routers == []
