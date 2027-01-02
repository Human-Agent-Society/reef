from __future__ import annotations

from threading import Barrier
from types import SimpleNamespace

import pytest

from reef.execution.executor.base import Executor, ExecutorFuture, resolve
from reef.execution.executor.failure import ExecutorFailureListener
from reef.train.slime_backend.reef_adapters import train_groups
from reef.train.slime_backend.reef_adapters.train_groups import SlimeTrainGroup
from tests.support.executor_helpers import AttachedTestGroup


class _Worker:
    def __init__(self, rank):
        self.rank = rank
        self.init_calls = []
        self.layout_calls = 0
        self.train_calls = []
        self.save_calls = []
        self.shutdown_calls = 0

    def init(self, args, role, *, with_ref, with_opd_teacher):
        self.args = args
        self.init_calls.append((args.load, role, with_ref, with_opd_teacher))
        if args.fail_init_rank == self.rank:
            raise RuntimeError("worker init failed")
        return args.start_ids[self.rank]

    def parallel_layout(self):
        self.layout_calls += 1
        return {"dp_size": 2, "cp_size": 2 if self.args.split_layout and self.rank else 1}

    def train(self, rollout_id, data, *, external_data):
        self.train_calls.append((rollout_id, data, external_data))
        if self.args.train_barrier is not None:
            self.args.train_barrier.wait(timeout=60)
        return {"rank": self.rank, "external_data": external_data}

    def save_model(self, rollout_id, *, force_sync):
        self.save_calls.append((rollout_id, force_sync))
        if self.args.fail_save_rank == self.rank:
            raise RuntimeError("worker save failed")
        return self.rank

    def shutdown(self):
        self.shutdown_calls += 1


class CpuSlimeExecutor(Executor):
    """Custom launcher consumes the real Slime config but runs CPU test workers."""

    def _init_executor(self):
        self.rpc_waits = []
        self.launch_options = dict(self.config.options)
        count = self.launch_options["num_nodes"] * self.launch_options["num_gpus_per_node"]
        self.workers = [self.launch_options["actor_cls"](rank) for rank in range(count)]
        self._local = AttachedTestGroup.from_workers(self.workers, owned=True)
        self.launch_options["args"].launches.append(self)

    def collective_rpc(self, method, *, args=(), kwargs=None, timeout=None, non_block=False):
        self.rpc_waits.append((method, timeout))
        return self._local.collective_rpc(method, args=args, kwargs=kwargs, timeout=timeout, non_block=non_block)

    def rpc(self, rank, method, *, args=(), kwargs=None, timeout=None, non_block=False):
        self.rpc_waits.append((method, timeout))
        return self._local.rpc(rank, method, args=args, kwargs=kwargs, timeout=timeout, non_block=non_block)

    def check_health(self, timeout=None):
        self.rpc_waits.append(("check_health", timeout))
        self._local.check_health(timeout=timeout)

    def shutdown(self):
        self._local.shutdown()


@pytest.fixture
def make_group():
    groups = []

    def make(*, role="actor", train_timeout_s=14400, **overrides):
        values = {
            "reef_executor_backend": f"{__name__}:CpuSlimeExecutor",
            "reef_train_executor_options": {},
            "save": "checkpoint-root",
            "load": "initial-checkpoint",
            "ckpt_step": 3,
            "finetune": True,
            "no_load_optim": True,
            "no_save_optim": False,
            "no_load_rng": True,
            "launches": [],
            "start_ids": [4, 4],
            "fail_init_rank": None,
            "split_layout": False,
            "fail_save_rank": None,
            "train_barrier": None,
        }
        values.update(overrides)
        args = SimpleNamespace(**values)
        group = SlimeTrainGroup(
            args,
            1,
            2,
            pg="shared-placement",
            role=role,
            actor_cls=_Worker,
            num_gpus_per_actor=0.4,
            with_ref=True,
            with_opd_teacher=True,
            train_timeout_s=train_timeout_s,
        )
        groups.append(group)
        return group

    yield make
    for group in groups:
        group.release()


@pytest.mark.integration
@pytest.mark.parametrize(
    "fault,reason",
    [
        ({"fail_init_rank": 1}, "worker init failed"),
        ({"start_ids": [4, 5]}, "disagree on start rollout"),
        ({"split_layout": True}, "disagree on training parallel config"),
    ],
)
def test_executor_restart_uses_fresh_workers_after_partial_initialization(make_group, fault, reason):
    group = make_group(**fault)
    with pytest.raises(RuntimeError, match=reason):
        group.create()
    (failed,) = group.args.launches
    assert [worker.shutdown_calls for worker in failed.workers] == [1, 1]
    with pytest.raises(RuntimeError, match="not running"):
        _ = group.executor
    group.args.fail_init_rank = None
    group.args.start_ids = [4, 4]
    group.args.split_layout = False
    assert group.create() == [4, 4]
    assert group.train_parallel_config == {"dp_size": 2, "cp_size": 1}
    executor = group.executor
    assert isinstance(executor, CpuSlimeExecutor)
    assert executor.launch_options["pg"] == "shared-placement"
    assert executor.launch_options["num_gpus_per_actor"] == 0.4
    for worker in executor.workers:
        assert worker.init_calls == [("initial-checkpoint", "actor", True, True)]
        assert worker.layout_calls == 1
    assert group.create() is None
    assert len(group.args.launches) == 2

    assert resolve(group.async_train(4, "retry")) == [{"rank": rank, "external_data": None} for rank in range(2)]
    assert group.save_model(4, force_sync=True) == [0, 1]
    group.release()
    group.release()
    assert [worker.shutdown_calls for worker in executor.workers] == [1, 1]
    # Released workers stay released: a group never starts its workers again on its own.
    with pytest.raises(RuntimeError, match="not running"):
        group.async_train(5, "batch")
    assert len(group.args.launches) == 2
    assert all(not w.train_calls and not w.save_calls and w.shutdown_calls == 1 for w in failed.workers)


@pytest.mark.integration
def test_async_train_preserves_rank_critic_values_and_dispatches_all_before_waiting(make_group) -> None:
    group = make_group(train_barrier=Barrier(2))
    group.create()
    batch = object()
    critic_values = [{}, {"values": [0.25, 0.5]}]

    # An invalid dispatch must leave every worker free for a barrier-synchronized retry.
    for width in (0, 1, 3, 4):
        with pytest.raises(ValueError, match="one entry per training worker"):
            group.async_train(6, batch, external_data=[{} for _ in range(width)])
        assert all(not worker.train_calls for worker in group.executor.workers)
    pending = group.async_train(6, batch, external_data=critic_values)
    assert len(pending) == 2
    assert all(isinstance(value, ExecutorFuture) for value in pending)
    assert resolve(pending, timeout=60) == [
        {"rank": 0, "external_data": {}},
        {"rank": 1, "external_data": {"values": [0.25, 0.5]}},
    ]
    for rank, worker in enumerate(group.executor.workers):
        assert worker.train_calls == [(6, batch, critic_values[rank])]
        assert worker.train_calls[0][2] is critic_values[rank]
    broadcast = {"values": [0.75]}
    resolve(group.async_train(7, batch, external_data=broadcast))
    assert all(worker.train_calls[1][2] is broadcast for worker in group.executor.workers)


@pytest.mark.integration
def test_a_save_leaves_the_checkpoint_load_arguments_as_they_are(make_group) -> None:
    group = make_group(fail_save_rank=1)
    group.create()
    before = (
        group.args.load,
        group.args.ckpt_step,
        group.args.finetune,
        group.args.no_load_optim,
        group.args.no_load_rng,
    )

    with pytest.raises(RuntimeError, match="worker save failed"):
        group.save_model(6, force_sync=True)

    assert (
        group.args.load,
        group.args.ckpt_step,
        group.args.finetune,
        group.args.no_load_optim,
        group.args.no_load_rng,
    ) == before
    assert all(worker.save_calls == [(6, True)] for worker in group.executor.workers)
    group.args.fail_save_rank = None
    assert group.save_model(6, force_sync=True) == [0, 1]
    assert all(worker.save_calls == [(6, True)] * 2 for worker in group.executor.workers)
    assert (
        group.args.load,
        group.args.ckpt_step,
        group.args.finetune,
        group.args.no_load_optim,
        group.args.no_load_rng,
    ) == before


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["critic_config", "critic_init"])
def test_critic_setup_failure_rolls_back_both_groups_before_recovery(
    make_group,
    monkeypatch: pytest.MonkeyPatch,
    failure,
) -> None:
    args = make_group(
        megatron_config_path=None,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        critic_num_nodes=1,
        critic_num_gpus_per_node=2,
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
        use_critic=True,
        start_rollout_id=None,
    ).args

    def prepare_critic(config):
        assert all(worker.layout_calls == 1 for worker in config.launches[0].workers)
        if failure == "critic_config":
            raise ValueError("invalid critic configuration")
        critic = SimpleNamespace(**vars(config))
        critic.fail_init_rank = 1
        return critic

    monkeypatch.setattr(train_groups, "prepare_critic_args", prepare_critic)
    error = ValueError if failure == "critic_config" else RuntimeError
    message = "invalid critic configuration" if failure == "critic_config" else "worker init failed"

    try:
        with pytest.raises(error, match=message):
            train_groups.create_train_groups(
                args,
                {"actor": "shared-placement", "critic": "shared-placement"},
                actor_cls=_Worker,
            )

        assert len(args.launches) == (1 if failure == "critic_config" else 2)
        assert args.launches[0].launch_options["role"] == "actor"
        if failure == "critic_init":
            assert args.launches[1].launch_options["role"] == "critic"
        for launched in args.launches:
            assert [worker.shutdown_calls for worker in launched.workers] == [1, 1]
        assert args.start_rollout_id is None
        monkeypatch.setattr(train_groups, "prepare_critic_args", lambda config: SimpleNamespace(**vars(config)))
        actor, critic = train_groups.create_train_groups(
            args, {"actor": "shared-placement", "critic": "shared-placement"}, actor_cls=_Worker
        )
        assert critic is not None and args.start_rollout_id == 4
        assert [actor.save_model(4), critic.save_model(4)] == [[0, 1], [0, 1]]
        actor.release()
        critic.release()
        assert all(worker.shutdown_calls == 1 for launch in args.launches for worker in launch.workers)
    finally:
        for launched in args.launches:
            launched.shutdown()


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"update_weight_mode": "delta", "update_weight_transport": "disk"}, None),
        ({"update_weight_transport": "disk"}, r"update_weight_transport='nccl' \(got 'disk'\)"),
        (
            {"update_weight_mode": "full", "update_weight_transport": "disk"},
            r"update_weight_transport='nccl' \(got 'disk'\)",
        ),
        (
            {"update_weight_mode": "delta", "update_weight_transport": "gloo"},
            r"update_weight_mode='delta'\) requires update_weight_transport='disk' \(got 'gloo'\)",
        ),
    ],
)
def test_create_train_groups_validates_actor_weight_sync_override_before_launching_workers(
    make_group, tmp_path, monkeypatch: pytest.MonkeyPatch, overrides, refusal
) -> None:
    import yaml

    from tests.support.slime_component import install_slime_parser_stubs

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    config_path = tmp_path / "megatron.yaml"
    config_path.write_text(
        yaml.safe_dump({"megatron": [{"name": "actor", "role": "actor", "overrides": overrides}]}),
        encoding="utf-8",
    )
    args = make_group(
        megatron_config_path=str(config_path),
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
        use_critic=False,
        start_rollout_id=None,
    ).args
    # parse_megatron_role_args deep-copies args, so track launches outside the namespace.
    recorded_launches: list[CpuSlimeExecutor] = []
    init_executor = CpuSlimeExecutor._init_executor

    def record_launch(executor: CpuSlimeExecutor) -> None:
        recorded_launches.append(executor)
        init_executor(executor)

    monkeypatch.setattr(CpuSlimeExecutor, "_init_executor", record_launch)

    if refusal is None:
        actor_group, critic_group = train_groups.create_train_groups(args, {"actor": "actor-pg"}, actor_cls=_Worker)
        try:
            assert critic_group is None
            assert len(recorded_launches) == 1
            assert len(actor_group.args.launches) == 1
            assert (actor_group.args.update_weight_mode, actor_group.args.update_weight_transport) == (
                "delta",
                "disk",
            )
        finally:
            actor_group.release()
    else:
        with pytest.raises(ValueError, match=refusal):
            train_groups.create_train_groups(args, {"actor": "actor-pg"}, actor_cls=_Worker)
        assert recorded_launches == []


@pytest.mark.parametrize(
    ("actor_overrides", "critic_overrides", "expected_actor", "expected_critic"),
    [
        ({"use_checkpoint_opt_param_scheduler": True}, {}, (False, True), (True, False)),
        ({}, {"use_checkpoint_opt_param_scheduler": True}, (True, False), (False, True)),
        ({"override_opt_param_scheduler": False}, {}, (False, False), (True, False)),
        ({}, {"override_opt_param_scheduler": False}, (True, False), (False, False)),
        ({}, {}, (True, False), (True, False)),
    ],
)
def test_create_train_groups_resolves_default_scheduler_override_after_role_overrides(
    make_group,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    actor_overrides: dict[str, object],
    critic_overrides: dict[str, object],
    expected_actor: tuple[bool, bool],
    expected_critic: tuple[bool, bool],
) -> None:
    import yaml

    from tests.support.slime_component import install_slime_parser_stubs

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    config_path = tmp_path / "megatron.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "megatron": [
                    {"name": "actor", "role": "actor", "overrides": actor_overrides},
                    {"name": "critic", "role": "critic", "overrides": critic_overrides},
                ]
            }
        ),
        encoding="utf-8",
    )
    args = make_group(
        megatron_config_path=str(config_path),
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        critic_num_nodes=1,
        critic_num_gpus_per_node=2,
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
        use_critic=True,
        start_rollout_id=None,
        finetune=False,
        no_load_optim=False,
        override_opt_param_scheduler=False,
        use_checkpoint_opt_param_scheduler=False,
        reef_auto_override_opt_param_scheduler=True,
        reef_override_opt_param_scheduler_disabled=False,
        critic_save=None,
        critic_init=None,
        critic_lr=None,
        megatron_lora_rank=0,
        custom_model_provider_path=None,
        loss_family=None,
    ).args
    recorded_launches: list[CpuSlimeExecutor] = []
    init_executor = CpuSlimeExecutor._init_executor

    def record_launch(executor: CpuSlimeExecutor) -> None:
        recorded_launches.append(executor)
        init_executor(executor)

    monkeypatch.setattr(CpuSlimeExecutor, "_init_executor", record_launch)
    actor_group, critic_group = train_groups.create_train_groups(
        args,
        {"actor": "actor-pg", "critic": "critic-pg"},
        actor_cls=_Worker,
    )
    try:
        assert critic_group is not None
        assert (
            actor_group.args.override_opt_param_scheduler,
            actor_group.args.use_checkpoint_opt_param_scheduler,
        ) == expected_actor
        assert (
            critic_group.args.override_opt_param_scheduler,
            critic_group.args.use_checkpoint_opt_param_scheduler,
        ) == expected_critic
        assert actor_group.args.reef_override_opt_param_scheduler_disabled is (
            actor_overrides.get("override_opt_param_scheduler") is False
        )
        assert critic_group.args.reef_override_opt_param_scheduler_disabled is (
            critic_overrides.get("override_opt_param_scheduler") is False
        )
        assert args.override_opt_param_scheduler is False
        assert args.reef_override_opt_param_scheduler_disabled is False
    finally:
        for group in (critic_group, actor_group):
            if group is not None:
                group.release()


@pytest.mark.integration
@pytest.mark.parametrize("optimizer", [False, True])
def test_create_train_groups_does_not_leak_actor_default_override_into_critic_without_optimizer_state(
    make_group,
    tmp_path,
    optimizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from reef.storage.durable_files import write_json
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import checkpoint_record_path

    critic_save = tmp_path / "megatron-critic"
    (critic_save / "iter_0000003").mkdir(parents=True)
    (critic_save / "latest_checkpointed_iteration.txt").write_text("3", encoding="utf-8")
    write_json(
        checkpoint_record_path(tmp_path, 3),
        {
            "version": 1,
            "status": "COMPLETE",
            "job_id": "job",
            "rollout_id": 3,
            "bytes": 1,
            "reward": None,
            "has_optimizer_state": optimizer,
        },
    )
    args = make_group(
        megatron_config_path=None,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        critic_num_nodes=1,
        critic_num_gpus_per_node=2,
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
        use_critic=True,
        start_rollout_id=None,
        finetune=False,
        no_load_optim=False,
        override_opt_param_scheduler=False,
        use_checkpoint_opt_param_scheduler=False,
        reef_auto_override_opt_param_scheduler=True,
        reef_override_opt_param_scheduler_disabled=False,
        reef_load_optimizer_state=None,
        critic_save=str(critic_save),
        critic_init=None,
        critic_lr=None,
        megatron_lora_rank=0,
        custom_model_provider_path=None,
        loss_family=None,
    ).args

    # Keep executor objects off args so prepare_critic_args's deepcopy skips SimpleQueue state.
    def init_without_storing_on_args(executor: CpuSlimeExecutor) -> None:
        executor.rpc_waits = []
        executor.launch_options = dict(executor.config.options)
        count = executor.launch_options["num_nodes"] * executor.launch_options["num_gpus_per_node"]
        executor.workers = [executor.launch_options["actor_cls"](rank) for rank in range(count)]
        executor._local = AttachedTestGroup.from_workers(executor.workers, owned=True)

    monkeypatch.setattr(CpuSlimeExecutor, "_init_executor", init_without_storing_on_args)
    actor_group, critic_group = train_groups.create_train_groups(
        args,
        {"actor": "actor-pg", "critic": "critic-pg"},
        actor_cls=_Worker,
    )
    try:
        assert critic_group is not None
        assert actor_group.args.override_opt_param_scheduler is True
        assert critic_group.args.override_opt_param_scheduler is optimizer
        assert critic_group.args.no_load_optim is not optimizer
        assert actor_group.args.no_load_optim is False
        assert args.override_opt_param_scheduler is False
    finally:
        for group in (critic_group, actor_group):
            if group is not None:
                group.release()


@pytest.mark.parametrize("invalid", [None, {"dp_size": 99}])
def test_a_start_refuses_a_missing_or_inconsistent_parallel_layout(make_group, monkeypatch, invalid):
    group = make_group()

    def layout(worker):
        return {"dp_size": 2, "cp_size": 1} if worker.rank == 0 else invalid

    monkeypatch.setattr(_Worker, "parallel_layout", layout)
    with pytest.raises(RuntimeError, match="training parallel config"):
        group.create()
    with pytest.raises(RuntimeError, match="not running"):
        _ = group.executor


def test_failure_observer_follows_recreated_training_workers(make_group):
    failures = []

    class Observer(ExecutorFailureListener):
        def on_executor_failure(self, failure):
            failures.append(failure)

    group = make_group()
    group.register_failure_listener(Observer())
    group.create()
    first = group.executor
    group.release()
    group.create()
    assert group.executor is not first
    assert failures == []
    group.executor._fail("replacement worker died", rank=1)
    assert len(failures) == 1
    assert failures[0].reason == "replacement worker died"
    assert failures[0].rank == 1


@pytest.mark.parametrize("timeout", [14400, 43200, 0.5])
def test_actor_and_critic_use_job_timeout_without_changing_initialization(make_group, monkeypatch, timeout):
    args = make_group(
        megatron_config_path=None,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        critic_num_nodes=1,
        critic_num_gpus_per_node=2,
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
        use_critic=True,
        start_rollout_id=None,
    ).args
    monkeypatch.setattr(train_groups, "prepare_critic_args", lambda config: SimpleNamespace(**vars(config)))
    groups = train_groups.create_train_groups(
        args,
        {"actor": "actor-pg", "critic": "critic-pg"},
        actor_cls=_Worker,
        train_timeout_s=timeout,
    )
    try:
        for group in groups:
            assert group is not None
            group.save_model(4, force_sync=True)
            assert all(worker.save_calls == [(4, True)] for worker in group.executor.workers)
            group.check_health()
            # Starting the workers waits the startup budget; a job's calls and the check before it wait the job
            # timeout.
            assert group.executor.rpc_waits == [
                ("init", 14400),
                ("parallel_layout", 14400),
                ("save_model", timeout),
                ("check_health", timeout),
            ]
    finally:
        for group in groups:
            group.release()
