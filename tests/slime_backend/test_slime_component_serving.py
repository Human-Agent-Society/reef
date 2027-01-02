"""The serving session that a Slime job follows, and the rollout arguments that it keeps."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.reef_adapters import startup
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.slime_arguments import (
    configure_reef_loss_args as configure_reef_loss_args_real,
)
from reef.train.slime_backend.rollout_group import serving_config_digest, serving_session_args
from reef.train.slime_backend.runner import start_slime_runner
from tests.support.slime_component import FakeTrainGroup, checkpoint_storage, install_slime_parser_stubs
from tests.support.slime_component_jobs import first_job, settings


@pytest.mark.integration
@pytest.mark.parametrize(
    ("second_objective", "second_options", "second_load_optimizer_state", "reuses_serving"),
    [
        ("slime_dataset", {"lr": 1e-6}, None, True),
        ("slime_dataset", {"lr": 5e-7, "clip-grad": 0.5}, None, True),
        ("slime_dataset", {"lr": 1e-6, "weight-decay": 0.1}, None, True),
        ("slime_dataset", {"lr": 1e-6}, True, True),
        ("slime_dataset", {"lr": 1e-6}, False, True),
        ("sft", {"lr": 1e-6, "disable-compute-advantages-and-returns": True}, None, True),
        ("slime_dataset", {"lr": 1e-6, "rollout-temperature": 0.9}, None, False),
        ("slime_dataset", {"lr": 1e-6, "rollout-batch-size": 4}, None, False),
        ("slime_dataset", {"lr": 1e-6, "rollout-max-response-len": 256}, None, False),
    ],
    ids=[
        "same-parameters",
        "another-lr-and-clip-grad",
        "another-weight-decay",
        "load-optimizer-state-true",
        "load-optimizer-state-false",
        "sft-after-slime-dataset",
        "another-rollout-temperature",
        "another-rollout-batch-size",
        "another-rollout-max-response-len",
    ],
)
def test_a_job_with_other_parameters_follows_the_serving_session(
    tmp_path, build_calls, monkeypatch, second_objective, second_options, second_load_optimizer_state, reuses_serving
) -> None:
    pytest.importorskip("ray")
    pytest.importorskip("slime")
    install_slime_parser_stubs()
    from slime.ray import placement_group, rollout, serving

    from reef.train.slime_backend import rollout_group
    from reef.train.slime_backend.reef_adapters import slime_arguments

    monkeypatch.setattr(slime_arguments, "configure_reef_loss_args", configure_reef_loss_args_real)

    actors: dict[str, Any] = {}
    serving_created: list[int] = []
    disposed: list[str] = []
    train_args: list[SlimeArguments] = []
    base = build_calls["args"]
    base.rollout_num_gpus = 2
    base.use_critic = False
    base.offload_train = False
    base.rollout_data_transport = "object-store"
    base.rollout_external = False
    base.ci_test = False
    base.check_weight_update_equal = False
    base.rollout_health_check_timeout = 1
    base.sglang_router_ip = "127.0.0.1"
    base.sglang_router_port = 30000
    base.rollout_temperature = 0.6
    base.rollout_batch_size = 2
    base.over_sampling_batch_size = 2
    base.rollout_max_response_len = 128
    base.data_source_path = "slime.data.data_source.RolloutDataSourceWithBuffer"
    base.rollout_function_path = "slime.rollout.sglang_rollout.generate_rollout"
    base.global_batch_size = 2
    base.n_samples_per_prompt = 2
    base.advantage_estimator = "grpo"
    base.rewards_normalization = True
    base.use_score_centering = False
    base.score_centering = False
    base.score_centering_top_k = 128
    base.score_centering_min_tail_mass = 1e-6
    base.reef_rollout_tensor_dtypes = {}
    base.reef_external_batch_keys = ()
    base.reef_rollout_log_skip_keys = ()
    base.lr = 1e-6
    base.clip_grad = 1.0
    base.weight_decay = 0.01
    base.start_weight_decay = 0.01
    base.end_weight_decay = 0.01
    base.loss_type = "policy_loss"

    class LocalActor:
        def __init__(self, value: Any) -> None:
            self.value = value

        def __getattr__(self, name: str) -> Any:
            return SimpleNamespace(remote=getattr(self.value, name))

    class FakeManager:
        def __init__(self, *args: Any, **options: Any) -> None:
            pass

        def detach_training(self) -> None:
            pass

        def dispose(self, timeout: float | None = None) -> None:
            pass

        def attach_training(self, args: Any, deployment: Any) -> Any:
            return SimpleNamespace(restore_plan=None, reused=deployment.reused, apply=lambda value: value)

    real_serving = serving.ServingCluster.__ray_metadata__.modified_class

    class TrackedServing(real_serving):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            serving_created.append(1)
            super().__init__(*args, **kwargs)

    def parse(arguments: list[str]) -> SlimeArguments:
        parsed = SlimeArguments(**vars(base))
        parsed.compute_advantages_and_returns = "--disable-compute-advantages-and-returns" not in arguments
        for flag, _, value in (argument.partition("=") for argument in arguments):
            if flag in ("--lr", "--clip-grad", "--rollout-temperature"):
                setattr(parsed, flag[2:].replace("-", "_"), float(value))
            elif flag == "--weight-decay":
                # Mirror Megatron's validate_args for the default constant weight-decay schedule.
                parsed.weight_decay = parsed.start_weight_decay = parsed.end_weight_decay = float(value)
            elif flag in ("--rollout-batch-size", "--rollout-max-response-len"):
                setattr(parsed, flag[2:].replace("-", "_"), int(value))
        if "--rollout-batch-size" in [argument.partition("=")[0] for argument in arguments]:
            parsed.over_sampling_batch_size = parsed.rollout_batch_size
        return parsed

    def actor_class(ray_class: Any) -> Any:
        real = getattr(getattr(ray_class, "__ray_metadata__", None), "modified_class", ray_class)

        def options(name: str | None = None, **_: Any) -> Any:
            def remote(*args: Any, **kwargs: Any) -> LocalActor:
                if name is None:
                    return LocalActor(real(*args, **kwargs))
                if name not in actors:
                    actors[name] = LocalActor(real(*args, **kwargs))
                return actors[name]

            return SimpleNamespace(remote=remote)

        return SimpleNamespace(options=options)

    def get_actor(name: str, namespace: str) -> LocalActor:
        if name not in actors:
            raise ValueError(name)
        return actors[name]

    def kill(actor: LocalActor, no_restart: bool) -> None:
        for name in [key for key, running in actors.items() if running is actor]:
            actors.pop(name)
            disposed.append(name)

    fake_ray = SimpleNamespace(
        get=lambda value, timeout=None: value,
        kill=kill,
        get_actor=get_actor,
        get_runtime_context=lambda: SimpleNamespace(get_job_id=lambda: "driver"),
    )
    for module in (placement_group, serving, rollout_group):
        monkeypatch.setattr(module, "ray", fake_ray)
    monkeypatch.setattr(
        placement_group,
        "create_placement_groups",
        lambda args: {role: (None, [0, 1], [0, 1]) for role in ("actor", "critic", "rollout")},
    )
    monkeypatch.setattr("slime.backends.sglang_utils.deployment.start_rollout_servers", lambda args, pg: ({}, []))
    monkeypatch.setattr(serving, "Lock", actor_class(object))
    monkeypatch.setattr(serving, "ServingCluster", actor_class(TrackedServing))
    monkeypatch.setattr(rollout, "RolloutManager", actor_class(FakeManager))
    monkeypatch.setattr(startup, "parse_slime_args", parse)
    monkeypatch.setattr(slime_runner, "retire_lease", lambda lease, nodes: None)

    def create_groups(args: SlimeArguments, *_: Any, **__: Any) -> tuple[FakeTrainGroup, None]:
        train_args.append(args)
        return FakeTrainGroup(args.save_hf), None

    monkeypatch.setattr(slime_runner, "create_train_groups", create_groups)
    monkeypatch.setattr(
        slime_runner, "prepare_checkpoint_storage", lambda args, retention, **_: checkpoint_storage(tmp_path)
    )
    if second_load_optimizer_state is True:
        started_jobs = 0

        def continued(job: Any, directory: Path, megatron_root: Path) -> int | None:
            nonlocal started_jobs
            started_jobs += 1
            return None if started_jobs == 1 else 0

        monkeypatch.setattr(slime_runner, "continued_rollout_id", continued)
        monkeypatch.setattr(startup, "check_start_in_save_root", lambda save, rollout_id, load_opt: bool(load_opt))

    def start_job(objective: str, options: dict[str, object], load_optimizer_state: bool | None = None) -> None:
        job, directory = first_job(tmp_path, objective=objective)
        job.parameters["options"] = options
        if objective == "slime_dataset":
            job.parameters["dataset"] = {"path": str(tmp_path / "prompts.jsonl")}
        job.parameters["load_optimizer_state"] = load_optimizer_state
        start_slime_runner(settings(), job, directory, serving=True).close()

    start_job("slime_dataset", {"lr": 1e-6})
    start_job(second_objective, second_options, second_load_optimizer_state)

    assert len(serving_created) == (1 if reuses_serving else 2)
    assert bool(disposed) is (not reuses_serving)
    # Training workers still receive the full job-specific options.
    if "lr" in second_options:
        assert train_args[1].lr == second_options["lr"]
    if "clip-grad" in second_options:
        assert train_args[1].clip_grad == second_options["clip-grad"]
    if "weight-decay" in second_options:
        assert train_args[1].weight_decay == second_options["weight-decay"]
        assert train_args[1].start_weight_decay == second_options["weight-decay"]
        assert train_args[1].end_weight_decay == second_options["weight-decay"]
    assert train_args[1].loss_family == second_objective.removesuffix("_dataset")
    if second_load_optimizer_state is not None:
        assert train_args[1].reef_load_optimizer_state is second_load_optimizer_state


@pytest.mark.property
@given(st.floats(1e-7, 1e-3), st.floats(0.0, 1.0), st.floats(0.1, 2.0), st.integers(1, 128))
@example(2e-6, 0.01, 0.8, 4)
def test_serving_session_args_keeps_rollout_fields_and_normalizes_non_rollout_source(rate, decay, temperature, batch):
    training = {
        "lr": rate,
        "gamma": 0.99,
        "clip_grad": 0.5,
        "weight_decay": decay,
        "start_weight_decay": decay,
        "end_weight_decay": decay,
        "loss_family": "sft",
        "loss_family_ref": "reef.train.slime_backend.objectives.sft:SftAlgorithm",
        "loss_type": "sft_loss",
        "compute_advantages_and_returns": False,
        "reef_load_optimizer_state": True,
        "custom_rollout_data_keys": ("k",),
    }
    default = "slime.data.data_source.RolloutDataSourceWithBuffer"
    serving = {"rollout_temperature": temperature, "rollout_batch_size": batch, "data_source_path": default}
    args = SlimeArguments(**training, **serving)
    assert vars(serving_session_args(args, is_rollout=True)) == serving
    assert vars(serving_session_args(args, is_rollout=False)) == {
        **serving,
        "data_source_path": "reef.train.slime_backend.dataset_source.ReefDatasetSource",
    }
    assert vars(args) == {**training, **serving}
    asynchronous = {
        "rollout_sample_hook_path": [],
        "data_source_path": "slime.data.queue_data_source.QueueDataSource",
        "rollout_function_path": "slime.rollout.fully_async_rollout.generate_rollout_fully_async",
        "eval_function_path": "slime.rollout.sglang_rollout.generate_rollout",
        "eval_datasets": [SimpleNamespace(custom_rm_path=None, custom_generate_function_path=None)],
    }
    projected = serving_session_args(SlimeArguments(**training, **asynchronous), is_rollout=True)
    assert vars(projected) == asynchronous


@pytest.mark.property
@pytest.mark.parametrize(
    "hook_fields",
    [
        {},
        {"custom_rm_path": "pkg.hooks.reward"},
        {"eval_custom_rm_path": "pkg.hooks.eval_reward"},
        {"custom_reward_post_process_path": "pkg.hooks.post_reward"},
        {"custom_convert_samples_to_train_data_path": "pkg.hooks.convert"},
        {"custom_generate_function_path": "pkg.hooks.generate"},
        {"rollout_sample_hook_path": ["pkg.hooks.sample"]},
        {"rollout_sample_filter_path": "pkg.hooks.sample_filter"},
        {"rollout_all_samples_process_path": "pkg.hooks.process_all"},
        {"dynamic_sampling_filter_path": "pkg.hooks.dynamic_filter"},
        {"buffer_filter_path": "pkg.hooks.buffer_filter"},
        {"custom_rollout_log_function_path": "pkg.hooks.rollout_log"},
        {"custom_eval_rollout_log_function_path": "pkg.hooks.eval_rollout_log"},
        {"data_source_path": "pkg.hooks.CustomDataSource"},
        {"rollout_function_path": "pkg.hooks.custom_rollout"},
        {"eval_function_path": "pkg.hooks.custom_eval"},
        {"eval_datasets": [SimpleNamespace(custom_rm_path="pkg.hooks.ds_rm", custom_generate_function_path=None)]},
        {"eval_datasets": [{"custom_generate_function_path": "pkg.hooks.ds_gen"}]},
    ],
)
@given(field=st.sampled_from(["lr", "gamma", "loss_type", "weight_decay", "start_weight_decay", "end_weight_decay"]))
def test_serving_session_args_keeps_full_args_when_rollout_hook_is_configured(hook_fields, field) -> None:
    pytest.importorskip("slime")
    training = {
        "lr": 2e-6,
        "gamma": 0.99,
        "loss_type": "policy_loss",
        "weight_decay": 0.01,
        "start_weight_decay": 0.01,
        "end_weight_decay": 0.01,
    }
    base = {
        **training,
        "reef_load_optimizer_state": True,
        "rollout_temperature": 0.8,
        "rollout_batch_size": 4,
        "data_source_path": "reef.train.slime_backend.dataset_source.ReefDatasetSource",
        "rollout_function_path": "slime.rollout.sglang_rollout.generate_rollout",
        **hook_fields,
    }
    changed = {**base, field: "custom_loss" if field == "loss_type" else training[field] * 2}
    original = serving_session_args(SlimeArguments(**base), is_rollout=True)
    updated = serving_session_args(SlimeArguments(**changed), is_rollout=True)
    if hook_fields:
        assert vars(original) == base and vars(updated) == changed
    else:
        assert vars(original) == vars(updated)
        assert training.keys().isdisjoint(vars(original))
    assert (serving_config_digest(original) != serving_config_digest(updated)) is bool(hook_fields)


@pytest.mark.integration
def test_batch_builder_reward_post_process_hook_reads_training_args(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("slime")
    install_slime_parser_stubs()
    from slime.data.batch_builder import BatchBuilder

    hook_file = tmp_path / "custom_rollout_hook.py"
    hook_file.write_text(
        "def post_process(args, samples):\n"
        "    assert args.loss_type == 'policy_loss'\n"
        "    assert args.lr == 3e-6\n"
        "    raw = [sample.reward for sample in samples]\n"
        "    return raw, [reward * args.gamma for reward in raw]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    args = SlimeArguments(
        lr=3e-6,
        gamma=0.97,
        loss_type="policy_loss",
        rollout_function_path="slime.rollout.sglang_rollout.generate_rollout",
        data_source_path="reef.train.slime_backend.dataset_source.ReefDatasetSource",
        custom_reward_post_process_path="custom_rollout_hook.post_process",
        custom_convert_samples_to_train_data_path=None,
    )
    serving_args = serving_session_args(args, is_rollout=True)
    builder = BatchBuilder(serving_args)

    raw, processed = builder._post_process_rewards([SimpleNamespace(reward=2.0)])
    assert raw == [2.0]
    assert processed == [pytest.approx(1.94)]

    # Changing a training field read by the hook changes the session digest so engines restart cleanly.
    changed = SlimeArguments(**{**vars(args), "gamma": 0.5})
    updated = serving_session_args(changed, is_rollout=True)
    assert serving_config_digest(updated) != serving_config_digest(serving_args)
    assert BatchBuilder(updated)._post_process_rewards([SimpleNamespace(reward=2.0)]) == ([2.0], [1.0])
