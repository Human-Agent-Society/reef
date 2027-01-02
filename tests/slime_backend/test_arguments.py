from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("torch")

from reef.train.slime_backend.reef_adapters import preflight
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.slime_arguments import (
    REEF_BEFORE_TRAIN_STEP_HOOK_PATH,
    REEF_MEGATRON_INIT_PATH,
    REEF_MODEL_PROVIDER_PATH,
    add_reef_slime_arguments,
    configure_reef_loss_args,
    finalize_reef_slime_args,
)
from tests.support.objectives import SLIME_ALGORITHMS


def slime_args(**overrides):
    values = {
        "critic_steps_per_actor": 2,
        "critic_save_interval": 1,
        "save": "/tmp/megatron",
        "use_critic": False,
        "offload_train": False,
        "disable_grad_buffers_cpu_backup": False,
        "disable_param_buffers_cpu_backup": False,
        "train_env_vars": {},
        "megatron_lora_rank": 0,
        "megatron_lora_alpha": None,
        "megatron_lora_dropout": 0.0,
        "megatron_lora_target_modules": None,
        "megatron_to_hf_mode": "raw",
        "only_train_params_name_list": None,
        "freeze_params_name_list": None,
        "custom_megatron_init_path": "custom.initialize",
        "custom_model_provider_path": "custom.model_provider",
        "loss_family": None,
        "score_centering": False,
        "advantage_estimator": "grpo",
    }
    values.update(overrides)
    return SlimeArguments(**values)


@pytest.mark.property
def test_reef_slime_argument_hook_owns_only_reef_options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", default="unused")
    add_reef_slime_arguments(parser)
    for rank, critic, joined in product((1, 4, 8), (False, True), (True, False)):
        flags = ["--megatron-to-hf-mode=bridge", "--native=preserved"]
        flags.extend([f"--megatron-lora-rank={rank}"] if joined else ["--megatron-lora-rank", str(rank)])
        if critic:
            flags.append("--use-critic")
        args, remaining = parser.parse_known_args([*flags, "--unowned=pass-through"])
        assert args.megatron_to_hf_mode == "bridge" and args.megatron_lora_rank == rank
        assert bool(args.use_critic) == critic and args.reef_executor_backend == "auto"
        assert args.native == "preserved" and remaining == ["--unowned=pass-through"]


@pytest.mark.integration
def test_finalize_arguments_chains_user_hooks_and_enables_explicit_critic() -> None:
    args = slime_args(
        disable_grad_buffers_cpu_backup=True,
        disable_param_buffers_cpu_backup=True,
        megatron_to_hf_mode="bridge",
        megatron_lora_rank=8,
        custom_megatron_init_path="custom.initialize",
        custom_model_provider_path="custom.model_provider",
        custom_megatron_before_train_step_hook_path="custom.before_step",
    )

    finalize_reef_slime_args(args, ["--use-critic", "--megatron-lora-rank=8"])

    assert args.use_critic is True
    assert args.offload_train is True
    assert args.disable_grad_buffers_cpu_backup is True
    assert args.disable_param_buffers_cpu_backup is True
    assert args.megatron_lora_alpha == 8
    assert args.custom_megatron_init_path == REEF_MEGATRON_INIT_PATH
    assert args.reef_chained_megatron_init_path == "custom.initialize"
    assert args.custom_model_provider_path == REEF_MODEL_PROVIDER_PATH
    assert args.reef_chained_model_provider_path == "custom.model_provider"
    # Every optimizer step passes Reef's learning-rate hook, which runs the user's hook first.
    assert args.custom_megatron_before_train_step_hook_path == REEF_BEFORE_TRAIN_STEP_HOOK_PATH
    assert args.reef_chained_before_train_step_hook_path == "custom.before_step"
    # A second projection must preserve the original user hooks rather than chaining Reef into itself.
    before = vars(args).copy()
    finalize_reef_slime_args(args, ["--use-critic", "--megatron-lora-rank=8"])
    assert vars(args) == before


@pytest.mark.property
def test_finalizing_critic_flags_is_idempotent_and_respects_residency() -> None:
    for offload, resident in product((False, True), repeat=2):
        args = slime_args(offload_train=offload)
        flags = ["--use-critic"]
        if resident:
            flags.append("--no-offload-train")
        finalize_reef_slime_args(args, flags)
        assert args.use_critic is True and args.offload_train is not resident
        saved = vars(args).copy()
        finalize_reef_slime_args(args, flags)
        assert vars(args) == saved


@pytest.mark.property
def test_family_projection_preserves_user_keys_and_activates_only_the_expected_primitives():
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

    for family in ("sao", "openclawrl", "sft"):
        spec = resolve_loss_family(family)
        for ref in (family, SLIME_ALGORITHMS[family]):
            args = slime_args(loss_family=family, loss_family_ref=ref, custom_rollout_data_keys=("user",))
            configure_reef_loss_args(args)
            assert args.custom_rollout_data_keys == ("user", *spec.rollout_data_keys)
            assert args.advantage_estimator == ("cispo" if family == "sao" else "grpo")
            assert getattr(args, "compute_advantages_and_returns", None) is (None if family == "sft" else True)
            if family == "sft":
                assert not hasattr(args, "compute_advantages_and_returns")
            first = vars(args).copy()
            configure_reef_loss_args(args)
            assert vars(args) == first


def component_args(**overrides):
    values = {
        "compute_advantages_and_returns": False,
        "num_rollout": 1,
        "save_hf": "/tmp/hf/checkpoint-{rollout_id}",
        "save": "/tmp/megatron",
        "debug_train_only": False,
        "debug_rollout_only": False,
        "colocate": False,
        "offload_train": False,
        "offload_rollout": False,
        "disable_grad_buffers_cpu_backup": False,
        "disable_param_buffers_cpu_backup": False,
        "train_env_vars": {},
        "release_train": False,
        "megatron_lora_rank": 0,
        "rollout_num_gpus": 0,
        "actor_num_nodes": 1,
        "actor_num_gpus_per_node": 4,
        **overrides,
    }
    return SlimeArguments(**values)


@pytest.mark.integration
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"megatron_lora_rank": 32},
        {"offload_train": True},
        # The component's own rollout engines: on GPUs of their own, or on some or all of the training GPUs.
        {"rollout_num_gpus": 2},
        {"colocate": True, "offload_train": True, "offload_rollout": True, "rollout_num_gpus": 4},
        {"colocate": True, "offload_train": True, "offload_rollout": True, "rollout_num_gpus": 2},
        # Weight-only checkpoints: each job then starts Adam again, and its driver logs that.
        {"no_save_optim": True},
    ],
)
@settings(max_examples=12)
@given(count=st.integers(1, 1024), rank=st.integers(1, 256), gpus=st.integers(1, 4))
@example(count=1, rank=32, gpus=2)
def test_slime_args_accept_a_run_the_training_component_can_run(overrides, count, rank, gpus) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_slime_args

    args = component_args(num_rollout=count, **overrides)
    validate_slime_args(args, None)
    # Engines and a LoRA adapter work separately. Removing either must be enough to recover.
    args.rollout_num_gpus, args.megatron_lora_rank = gpus, rank
    with pytest.raises(ValueError, match="remove --megatron-lora-rank"):
        validate_slime_args(args, None)
    args.megatron_lora_rank = 0
    validate_slime_args(args, None)
    args.rollout_num_gpus, args.megatron_lora_rank = 0, rank
    validate_slime_args(args, None)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        # Reef's LoRA adapters are not wired into Slime's weight transfer to its engines.
        ({"rollout_num_gpus": 2, "megatron_lora_rank": 32}, "remove --megatron-lora-rank"),
        ({"debug_train_only": True}, "--debug-train-only"),
        ({"debug_rollout_only": True}, "--debug-rollout-only"),
        ({"num_rollout": 0}, "positive --num-rollout"),
        ({"save_hf": "/tmp/hf/checkpoint"}, "{rollout_id}"),
        # The workers keep running through a job, so nothing releases and recreates them.
        ({"release_train": True}, "remove --release-train"),
        # The loss family of these arguments computes no advantages.
        ({"compute_advantages_and_returns": True}, "set disable-compute-advantages-and-returns"),
    ],
)
@settings(max_examples=12)
@given(count=st.integers(1, 1024), delta=st.booleans())
@example(count=1, delta=False)
def test_slime_args_refuse_what_the_training_component_cannot_run(overrides, refusal, count, delta) -> None:
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
    from reef.train.slime_backend.reef_adapters.preflight import validate_slime_args

    spec = resolve_loss_family("sft")
    defaults: dict[str, object] = {"num_rollout": count}
    if delta:
        defaults.update(update_weight_mode="delta", update_weight_transport="disk")
    args = component_args(**(defaults | overrides))
    with pytest.raises(ValueError, match=re.escape(refusal)):
        validate_slime_args(args, spec)
    # Each bad setting must be independently repairable with either weight transport.
    field = "megatron_lora_rank" if "megatron_lora_rank" in overrides else next(iter(overrides))
    setattr(args, field, getattr(component_args(**defaults), field))
    validate_slime_args(args, spec)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["delta", "full"])
def test_prepare_slime_arguments_validates_weight_sync_mode_and_transport(monkeypatch, mode):
    from reef.train.slime_backend.reef_adapters import startup

    def fake_parse(arguments):
        parser = argparse.ArgumentParser()
        parser.add_argument("--update-weight-mode", default="full")
        parser.add_argument("--update-weight-transport", default="nccl")
        parser.add_argument("--rollout-num-gpus", type=int, default=0)
        parsed = parser.parse_args(list(arguments))
        return component_args(
            update_weight_mode=parsed.update_weight_mode,
            update_weight_transport=parsed.update_weight_transport,
            rollout_num_gpus=parsed.rollout_num_gpus,
            use_wandb=False,
            wandb_key=None,
            megatron_to_hf_mode="raw",
            load=None,
            reef_executor_backend="ray",
        )

    defaults = SlimeArguments()
    assert (defaults.update_weight_mode, defaults.update_weight_transport) == ("full", "nccl")
    monkeypatch.setattr(startup, "parse_slime_args", fake_parse)

    # Transport constraints apply independently of whether rollout engines start.
    required = {"full": "nccl", "delta": "disk"}[mode]
    for transport, count in product(("nccl", "disk", "gloo"), (0, 2)):
        argv = [
            f"--update-weight-mode={mode}",
            f"--update-weight-transport={transport}",
            f"--rollout-num-gpus={count}",
        ]
        if transport == required:
            args, _ = startup.prepare_slime_arguments(argv, execution={"training": "ray"})
            assert (args.update_weight_mode, args.update_weight_transport, args.rollout_num_gpus) == (
                mode,
                transport,
                count,
            )
        else:
            message = f"update_weight_transport='{required}' (got '{transport}')"
            with pytest.raises(ValueError, match=re.escape(message)) as refusal:
                startup.prepare_slime_arguments(argv, execution={"training": "ray"})
            if mode == "delta":
                assert "update_weight_mode='delta') requires" in str(refusal.value)
            # Repair only transport. Neither a prior invalid call nor the GPU count changes the accepted mode.
            argv[1] = f"--update-weight-transport={required}"
            args, _ = startup.prepare_slime_arguments(argv, execution={"training": "ray"})
            assert (args.update_weight_mode, args.update_weight_transport) == (mode, required)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "transport", "accepted"),
    [
        (None, None, True),
        (None, "nccl", True),
        (None, "disk", False),
        (None, "gloo", False),
        ("full", "disk", False),
        ("delta", "disk", True),
        ("delta", "nccl", False),
        ("delta", "gloo", False),
    ],
)
def test_role_arguments_enforce_weight_sync_only_on_the_actor(tmp_path, mode, transport, accepted):
    import yaml

    from reef.train.slime_backend.reef_adapters.train_groups import role_arguments
    from tests.support.slime_component import install_slime_parser_stubs

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    config_path = tmp_path / "megatron.yaml"
    overrides = {}
    if mode is not None:
        overrides["update_weight_mode"] = mode
    if transport is not None:
        overrides["update_weight_transport"] = transport
    roles = [{"name": role, "role": role, "overrides": dict(overrides)} for role in ("actor", "critic")]
    config_path.write_text(yaml.safe_dump({"megatron": roles}), encoding="utf-8")
    args = component_args(megatron_config_path=str(config_path))
    expected = mode or "full", transport or "nccl"
    critic = role_arguments(args, "critic")
    assert (critic.update_weight_mode, critic.update_weight_transport) == expected
    if accepted:
        actor = role_arguments(args, "actor")
        assert (actor.update_weight_mode, actor.update_weight_transport) == expected
    else:
        required = "disk" if mode == "delta" else "nccl"
        message = f"update_weight_transport='{required}' (got '{transport}') in the actor overrides of --megatron-config-path"
        with pytest.raises(ValueError, match=re.escape(message)) as error:
            role_arguments(args, "actor")
        if mode == "delta":
            assert "update_weight_mode='delta') requires" in str(error.value)
    assert (args.update_weight_mode, args.update_weight_transport) == ("full", "nccl")


@pytest.mark.property
def test_allocator_settings_turn_on_expandable_segments_with_a_true_pair() -> None:
    from reef.train.slime_backend.reef_adapters.preflight import enables_expandable_segments

    options = (
        "",
        "max_split_size_mb:512",
        "roundup_power2_divisions:[64:8,256:4]",
        "expandable_segments",
        "expandable_segments:False",
        "expandable_segments:true",
        " expandable_segments : True ",
    )
    # A repeated key is unsafe if any reader could see a true value, independent of option order.
    for left, right in product(options, repeat=2):
        settings = ",".join(filter(None, (left, right)))
        expected = left in options[-2:] or right in options[-2:]
        assert enables_expandable_segments(settings) is expected, settings


# Slime turns off the CPU copy of the buffers of a trainer it offloads.
NO_CPU_COPY = {"disable_grad_buffers_cpu_backup": True, "disable_param_buffers_cpu_backup": True}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("trainer", "environ"),
    [
        # Slime offloads the trainer with --colocate, with --offload or --offload-train, and with a ppo critic.
        (
            {"colocate": True, "offload_train": True, "offload_rollout": True, "rollout_num_gpus": 4, **NO_CPU_COPY},
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        ),
        ({"offload_train": True, **NO_CPU_COPY}, {"SLIME_ENABLE_EXPANDABLE_SEGMENTS": "1"}),
        # The critic's role gets the CPU copy of its parameter buffers back, but not of its gradient buffers.
        (
            {"use_critic": True, "offload_train": True, "disable_grad_buffers_cpu_backup": True},
            {"PYTORCH_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:true"},
        ),
        # A role that turns off the CPU copy of its parameter buffers only.
        (
            {"offload_train": True, "disable_param_buffers_cpu_backup": True},
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        ),
    ],
)
def test_an_offloaded_trainer_without_a_cpu_copy_refuses_expandable_segments(trainer, environ) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    [(name, value)] = environ.items()
    with pytest.raises(ValueError) as refusal:
        validate_training_worker_environment(component_args(**trainer), environ)
    message = str(refusal.value)
    assert f"({name}={value} in the environment)" in message
    assert "writes the zeros into the weights" in message
    fix = (
        f"set {name} to 0" if name == "SLIME_ENABLE_EXPANDABLE_SEGMENTS" else f"remove expandable_segments from {name}"
    )
    assert f"To fix this, {fix}, or keep the workers on the GPU" in message
    # Apply the suggested remedy and check the same trainer is now allowed.
    corrected = "0" if name == "SLIME_ENABLE_EXPANDABLE_SEGMENTS" else "max_split_size_mb:512"
    validate_training_worker_environment(component_args(**trainer), {name: corrected})


@pytest.mark.property
def test_allocator_refusals_report_only_active_worker_settings_after_overrides():
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    # An explicit safe setting overrides an unsafe inherited value for that variable only.
    cuda, slime = "PYTORCH_CUDA_ALLOC_CONF", "SLIME_ENABLE_EXPANDABLE_SEGMENTS"
    cuda_options = ("max_split_size_mb:512", "expandable_segments:True")
    for inherited, inherited_slime, override, override_slime in product(
        cuda_options, ("0", "1"), (None, *cuda_options), (None, "0", "1")
    ):
        environment = {cuda: inherited, slime: inherited_slime}
        worker = {name: value for name, value in ((cuda, override), (slime, override_slime)) if value is not None}
        trainer = component_args(offload_train=True, train_env_vars=worker, **NO_CPU_COPY)
        expected = []
        for key, unsafe in ((cuda, "expandable_segments:True"), (slime, "1")):
            if worker.get(key, environment[key]) == unsafe:
                source = "--train-env-vars" if key in worker else "the environment"
                expected.append(f"{key}={unsafe} in {source}")
        if expected:
            with pytest.raises(ValueError) as exc:
                validate_training_worker_environment(trainer, environment)
            assert f"({', '.join(expected)})" in str(exc.value)
        else:
            validate_training_worker_environment(trainer, environment)


@pytest.mark.property
def test_critic_allocator_safety_tracks_final_offload_and_backup_modes():
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    for ppo, resident, unsafe in product((True, False), repeat=3):
        options = (
            {"advantage_estimator": "ppo", "use_critic": True, "offload_train": True, **NO_CPU_COPY} if ppo else {}
        )
        args = slime_args(**options)
        flags = ["--use-critic", "--no-offload-train"] if resident else ([] if ppo else ["--use-critic"])
        finalize_reef_slime_args(args, flags)
        assert args.offload_train is (not resident)
        env = {"PYTORCH_CUDA_ALLOC_CONF": f"expandable_segments:{unsafe}"}
        if ppo and not resident and unsafe:
            with pytest.raises(ValueError, match="cannot use expandable segments"):
                validate_training_worker_environment(args, env)
        else:
            validate_training_worker_environment(args, env)


@pytest.mark.property
def test_critic_intervals_must_be_positive_and_may_only_omit_the_update_count() -> None:
    for interval, steps in product((-1, 0, 1, 2), (None, -1, 0, 1, 2)):
        args = slime_args(critic_save_interval=interval, critic_steps_per_actor=steps)
        if interval < 1 or (steps is not None and steps < 1):
            message = "critic-save-interval" if interval < 1 else "critic-steps-per-actor"
            with pytest.raises(ValueError, match=message):
                finalize_reef_slime_args(args, [])
        else:
            finalize_reef_slime_args(args, [])
            assert (args.critic_save_interval, args.critic_steps_per_actor) == (interval, steps)


@pytest.mark.property
def test_optimizer_recovery_requires_a_save_directory_and_refuses_only_explicit_no_load_optim() -> None:
    # Slime itself can disable the load on first start. Only the explicit flag would restart Adam at every job.
    for save, explicit in product((None, " ", "/tmp/checkpoints"), (False, True)):
        args = slime_args(save=save, no_load_optim=True)
        flags = ["--no-load-optim"] if explicit else []
        if save and save.strip() and not explicit:
            finalize_reef_slime_args(args, flags)
            assert args.no_load_optim is True
        else:
            message = "remove --no-load-optim" if save and save.strip() else "requires --save"
            with pytest.raises(ValueError, match=message):
                finalize_reef_slime_args(args, flags)


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.integers(-100, 100), st.booleans())
@example(0, False)
@example(-1, False)
@example(3, True)
def test_critic_storage_and_parser_agree_on_valid_save_intervals(interval, critic):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
        from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings

        args = SlimeArguments(
            save_hf=str(tmp_path / "hf" / "{rollout_id}"),
            save=str(tmp_path / "megatron"),
            critic_save=None,
            use_critic=critic,
            hf_checkpoint=None,
            load=None,
            megatron_lora_rank=0,
            critic_save_interval=interval,
        )
        parsed = slime_args(critic_save_interval=interval)
        if interval <= 0:
            with pytest.raises(ValueError, match="critic-save-interval"):
                finalize_reef_slime_args(parsed, [])
            with pytest.raises(ValueError, match="critic_save_interval"):
                prepare_checkpoint_storage(args, RetentionSettings())
            assert not list(tmp_path.iterdir())
        else:
            finalize_reef_slime_args(parsed, [])
            storage = prepare_checkpoint_storage(args, RetentionSettings(), check_capacity=False)
            assert storage.critic_save_interval == parsed.critic_save_interval == interval
            assert storage.critic_root == (tmp_path / "megatron-critic" if critic else None)


@pytest.mark.integration
def test_parser_recovers_from_both_refusals_without_leaking_arguments_or_stderr(monkeypatch, capfd):
    import os

    from reef.train.slime_backend.reef_adapters import slime_arguments, startup
    from reef.train.slime_backend.reef_adapters.megatron import hf_arguments

    streams, descriptors, connections, finalized = [], [], [], []
    argv, stderr = sys.argv, sys.stderr

    def parse_args(add_custom_arguments):
        descriptors.append(sys.stderr.fileno())
        connections.append(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"))
        parser = argparse.ArgumentParser(prog="slime")
        parser.add_argument("--rollout-batch-size", type=int, required=True)
        parser.add_argument("--tensor-model-parallel-size", type=int)
        args = parser.parse_args()
        if args.tensor_model_parallel_size is None:
            raise AssertionError("please set --num-rollout or --num-epoch")
        print("parsed", file=sys.stderr)
        return args

    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "slime.utils.arguments",
        SimpleNamespace(parse_args=parse_args, configure_logger=lambda: streams.append(sys.stderr)),
    )
    monkeypatch.setattr(hf_arguments, "add_hf_architecture_arguments", list)
    monkeypatch.setattr(slime_arguments, "finalize_reef_slime_args", lambda args, flags: finalized.append(flags))
    with pytest.raises(ValueError, match=r"Slime's parser refused the arguments: .*--rollout-batch-size"):
        startup.parse_slime_args(["--num-rollout=1"])
    assert "--rollout-batch-size" in capfd.readouterr().err
    assert sys.argv is argv and sys.stderr is stderr and not finalized
    with pytest.raises(ValueError, match=r"Slime refused the arguments: please set --num-rollout"):
        startup.parse_slime_args(["--rollout-batch-size=1"])
    assert sys.argv is argv and sys.stderr is stderr and not finalized
    flags = ["--rollout-batch-size=8", "--tensor-model-parallel-size=4"]
    args = startup.parse_slime_args(flags)
    assert args.tensor_model_parallel_size == 4 and args.rollout_batch_size == 8
    assert finalized == [flags] and connections == ["1"] * 3
    assert streams == [stderr] * 3 and descriptors == [stderr.fileno()] * 3
    assert sys.argv is argv and sys.stderr is stderr
    assert capfd.readouterr().err == "parsed\n"


@pytest.mark.property
def test_fixed_batching_requires_a_positive_microbatch_size() -> None:
    for size in (None, True, False, *range(-2, 5)):
        dynamic = SlimeArguments(use_dynamic_batch_size=True, micro_batch_size=size)
        assert dynamic.micro_batch_size is size
        if type(size) is int and size > 0:
            fixed = SlimeArguments(use_dynamic_batch_size=False, micro_batch_size=size)
            assert fixed.micro_batch_size == size
        else:
            with pytest.raises(ValueError, match="Fixed batching needs a positive micro_batch_size"):
                SlimeArguments(use_dynamic_batch_size=False, micro_batch_size=size)


# Fixes: 8e1391df9
@pytest.mark.property
def test_preflight_and_actor_overrides_require_transport_for_effective_weight_mode(tmp_path):
    """A partial actor override can invalidate a previously valid pair in either direction."""
    import yaml

    from reef.train.slime_backend.reef_adapters.preflight import validate_slime_args
    from reef.train.slime_backend.reef_adapters.train_groups import role_arguments
    from tests.support.slime_component import install_slime_parser_stubs

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    path = tmp_path / "megatron.yaml"
    supported = {("full", "nccl"), ("delta", "disk")}
    for base, mode, transport, gpus in product(
        sorted(supported), (None, "full", "delta"), (None, "disk", "nccl", "gloo"), (0, 2)
    ):
        overrides = {}
        if mode is not None:
            overrides["update_weight_mode"] = mode
        if transport is not None:
            overrides["update_weight_transport"] = transport
        path.write_text(yaml.safe_dump({"megatron": [{"name": "actor", "role": "actor", "overrides": overrides}]}))
        args = component_args(megatron_config_path=str(path), rollout_num_gpus=gpus)
        if base[0] == "delta":
            args.update_weight_mode, args.update_weight_transport = base
        validate_slime_args(args, None)
        effective = mode or base[0], transport or base[1]
        direct = component_args(
            update_weight_mode=effective[0], update_weight_transport=effective[1], rollout_num_gpus=gpus
        )
        if effective in supported:
            validate_slime_args(direct, None)
            actor = role_arguments(args, "actor")
            assert (actor.update_weight_mode, actor.update_weight_transport) == effective
            validate_slime_args(actor, None)
        else:
            with pytest.raises(ValueError, match="update_weight_transport"):
                validate_slime_args(direct, None)
            with pytest.raises(ValueError, match="actor overrides"):
                role_arguments(args, "actor")
        assert (args.update_weight_mode, args.update_weight_transport) == base


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    ("per_engine", "host", "config", "share"),
    [(1, 8, None, 1 / 8), (2, 8, None, 1 / 4), (16, 8, None, 1), (4, 8, "x.yaml", 1 / 8)],
)
def test_a_rollout_engine_gets_the_share_of_host_memory_of_its_gpus(
    monkeypatch, tmp_path, enabled, per_engine, host, config, share
) -> None:
    monkeypatch.setattr(preflight, "host_gpu_count", lambda at_least: max(at_least, host))

    def fraction(*arguments: str, **written: float | None) -> float | None:
        """``written`` is in the --custom-config-path file, whose values Slime puts into its parsed arguments."""
        custom = tmp_path / "custom.yaml"
        custom.write_text(json.dumps(written))
        args = SlimeArguments(
            rollout_num_gpus=8,
            rollout_num_gpus_per_engine=per_engine,
            num_gpus_per_node=4,
            sglang_enable_hierarchical_cache=enabled,
            sglang_config=config,
            custom_config_path=str(custom),
            **written,
        )
        preflight.share_host_cache_memory(args, arguments)
        return args.sglang_hicache_host_memory_fraction

    # A group of an sglang_config can turn the cache on for itself, so the share does not depend on the main option.
    assert fraction("--lr", "1") == 0.75 * share
    # A size that the deployment writes stays, also one that equals the option's default.
    assert fraction("--sglang-hicache-size", "30") == 0.8
    assert fraction("--sglang-hicache-host-memory-fraction=0.8") == 0.8
    assert fraction(sglang_hicache_size=30) == fraction(sglang_hicache_ratio=3.0) == 0.8
    assert fraction(sglang_hicache_host_memory_fraction=0.05) == 0.05
    assert fraction(sglang_hicache_host_memory_fraction=0.8) == 0.8
    assert fraction(sglang_hicache_ratio=None) == 0.75 * share


@pytest.mark.parametrize(
    ("job", "by_default"),
    [
        ({}, True),
        ({"rollout_num_gpus": 0}, False),
        ({"colocate": True}, False),
        ({"offload_train": True}, False),
        ({"offload_rollout": True}, False),
        ({"rollout_external": True}, False),
        ({"sglang_config": "x.yaml"}, False),
        ({"sglang_disable_radix_cache": True}, False),
    ],
)
def test_rollout_engines_keep_conversations_in_host_memory_unless_the_job_needs_it(
    monkeypatch, job, by_default
) -> None:
    """The deployment left the cache to Reef. Trainers that share the GPUs keep their own state in that memory."""
    monkeypatch.setattr(preflight, "host_gpu_count", lambda at_least: at_least)
    values = {
        "rollout_num_gpus": 4,
        "rollout_num_gpus_per_engine": 1,
        "num_gpus_per_node": 4,
        "colocate": False,
        "offload_train": False,
        "offload_rollout": False,
        "sglang_config": None,
        "sglang_disable_radix_cache": False,
        "reef_optional_host_cache": True,
        **job,
    }
    args = SlimeArguments(**values)
    preflight.share_host_cache_memory(args, ())
    assert args.reef_optional_host_cache is args.sglang_enable_hierarchical_cache is by_default
    if by_default:
        assert args.sglang_hicache_host_memory_fraction == 0.5 / 4


@pytest.mark.parametrize("in_file", [True, False])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hicache_size", 30),
        ("hicache_size", 0),
        ("hicache_host_memory_fraction", 0.8),
        ("hicache_ratio", None),
        ("enable_hierarchical_cache", False),
        ("enable_hierarchical_cache", None),
    ],
)
def test_a_written_option_of_the_host_cache_keeps_the_default_off(tmp_path, in_file, name, value) -> None:
    """Also when the value equals Slime's own default, which the parsed arguments cannot show."""
    custom = tmp_path / "custom.yaml"
    custom.write_text(json.dumps({f"sglang_{name}": value} if in_file else {}))
    args = SlimeArguments(
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=1,
        num_gpus_per_node=4,
        colocate=False,
        offload_train=False,
        offload_rollout=False,
        sglang_config=None,
        reef_optional_host_cache=True,
        custom_config_path=str(custom),
        **{f"sglang_{name}": value},
    )
    preflight.share_host_cache_memory(args, () if in_file else (f"--sglang-{name.replace('_', '-')}={value}",))
    assert not args.reef_optional_host_cache
    assert not args.sglang_enable_hierarchical_cache


def router_arguments(**values: object) -> SlimeArguments:
    return SlimeArguments(
        **{
            "rollout_num_gpus": 4,
            "rollout_num_gpus_per_engine": 1,
            "router_policy": "cache_aware",
            "router_assignment_mode": "random",
            **values,
        }
    )


@pytest.mark.parametrize(
    ("job", "keeps"),
    [
        ({}, True),
        ({"rollout_num_gpus": 0}, False),
        ({"rollout_num_gpus": 1}, False),
        ({"rollout_num_gpus_per_engine": 4}, False),
        ({"rollout_num_gpus_per_engine": 2}, True),
        ({"rollout_external": True}, False),
        ({"sglang_config": "x.yaml"}, False),
        ({"prefill_num_servers": 1}, False),
    ],
)
def test_each_trial_stays_on_one_of_several_equal_engines(job, keeps) -> None:
    args = router_arguments(**job)
    preflight.keep_trials_on_engines(args, ("--lr", "1"))
    expected = ("manual", "min_group") if keeps else ("cache_aware", "random")
    assert (args.router_policy, args.router_assignment_mode) == expected


@pytest.mark.parametrize("in_file", [True, False])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("router_policy", "cache_aware"),
        ("router_assignment_mode", "random"),
        ("router_balance_abs_threshold", 10),
        ("router_balance_rel_threshold", 1.2),
    ],
)
def test_a_written_router_option_keeps_the_calls_where_the_deployment_sends_them(
    tmp_path, in_file, name, value
) -> None:
    """Also when the value equals Slime's own default, which the parsed arguments cannot show."""
    custom = tmp_path / "custom.yaml"
    custom.write_text(json.dumps({name: value} if in_file else {}))
    args = router_arguments(custom_config_path=str(custom), **{name: value})
    preflight.keep_trials_on_engines(args, () if in_file else (f"--{name.replace('_', '-')}={value}",))
    assert (args.router_policy, args.router_assignment_mode) == ("cache_aware", "random")
