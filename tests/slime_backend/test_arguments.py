from __future__ import annotations

import argparse
import re
import sys
from itertools import product
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from tests.support.objectives import SLIME_ALGORITHMS

from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.slime_arguments import (
    REEF_BEFORE_TRAIN_STEP_HOOK_PATH,
    REEF_MEGATRON_INIT_PATH,
    REEF_MODEL_PROVIDER_PATH,
    add_reef_slime_arguments,
    configure_reef_loss_args,
    finalize_reef_slime_args,
)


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


@pytest.mark.unit
def test_reef_slime_argument_hook_owns_only_reef_options() -> None:
    parser = add_reef_slime_arguments(argparse.ArgumentParser())

    args = parser.parse_args(["--megatron-to-hf-mode=bridge", "--megatron-lora-rank=4", "--use-critic"])

    assert args.megatron_to_hf_mode == "bridge"
    assert args.megatron_lora_rank == 4
    assert args.use_critic is True
    assert args.reef_executor_backend == "auto"


@pytest.mark.unit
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


@pytest.mark.unit
def test_finalize_arguments_lets_an_explicit_no_offload_train_stand() -> None:
    # --use-critic offloads the idle model by default; a launch that says
    # --no-offload-train keeps the actor and the critic resident.
    args = slime_args(offload_train=False)

    finalize_reef_slime_args(args, ["--use-critic", "--no-offload-train"])

    assert args.use_critic is True
    assert args.offload_train is False


@pytest.mark.unit
def test_finalize_arguments_rejects_nonpositive_critic_steps() -> None:
    with pytest.raises(ValueError, match="critic-steps-per-actor"):
        finalize_reef_slime_args(slime_args(critic_steps_per_actor=0), [])


@pytest.mark.unit
def test_loss_family_projection_uses_public_slime_primitives() -> None:
    # The driver stamps a recipe family's reference beside its name.
    sao = slime_args(loss_family="sao", loss_family_ref=SLIME_ALGORITHMS["sao"])
    configure_reef_loss_args(sao)
    assert sao.advantage_estimator == "cispo"
    assert sao.compute_advantages_and_returns is True

    topk = slime_args(loss_family="openclawrl", loss_family_ref="openclawrl")
    configure_reef_loss_args(topk)
    assert topk.compute_advantages_and_returns is True

    neutral = slime_args(loss_family="sft")
    configure_reef_loss_args(neutral)
    assert not hasattr(neutral, "compute_advantages_and_returns")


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


@pytest.mark.unit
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
        # NCCL is the supported full-mode transport; delta mode uses UpdateWeightFromDiskDelta and requires disk.
        {"update_weight_transport": "nccl"},
        {"update_weight_transport": "nccl", "rollout_num_gpus": 2},
        {"update_weight_mode": "full", "update_weight_transport": "nccl"},
        {"update_weight_mode": "delta", "update_weight_transport": "disk"},
        {"update_weight_mode": "delta", "update_weight_transport": "disk", "rollout_num_gpus": 2},
    ],
)
def test_slime_args_accept_a_run_the_training_component_can_run(overrides) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_slime_args

    validate_slime_args(component_args(**overrides), None)


@pytest.mark.unit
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
        # Reef does not reload Slime's rollout engines after a full disk sync, and refuses other non-nccl transports
        # even when rollout_num_gpus is 0 (as during deployment startup validation). Delta mode requires disk.
        ({"update_weight_transport": "disk"}, "update_weight_transport='nccl'"),
        ({"update_weight_transport": "disk", "rollout_num_gpus": 2}, "update_weight_transport='nccl'"),
        ({"update_weight_mode": "full", "update_weight_transport": "disk"}, "update_weight_transport='nccl'"),
        ({"update_weight_transport": "gloo"}, "update_weight_transport='nccl'"),
        ({"update_weight_transport": "gloo", "rollout_num_gpus": 2}, "update_weight_transport='nccl'"),
        ({"update_weight_mode": "full", "update_weight_transport": "gloo"}, "update_weight_transport='nccl'"),
        (
            {"update_weight_mode": "delta", "update_weight_transport": "nccl"},
            "update_weight_mode='delta') requires update_weight_transport='disk' (got 'nccl')",
        ),
        (
            {"update_weight_mode": "delta", "update_weight_transport": "gloo"},
            "update_weight_mode='delta') requires update_weight_transport='disk' (got 'gloo')",
        ),
        # The loss family of these arguments computes no advantages.
        ({"compute_advantages_and_returns": True}, "set disable-compute-advantages-and-returns"),
    ],
)
def test_slime_args_refuse_what_the_training_component_cannot_run(overrides, refusal) -> None:
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
    from reef.train.slime_backend.reef_adapters.preflight import validate_slime_args

    with pytest.raises(ValueError, match=re.escape(refusal)):
        validate_slime_args(component_args(**overrides), resolve_loss_family("sft"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "transport", "refusal"),
    [
        ("full", "nccl", None),
        ("delta", "disk", None),
        ("full", "disk", "update_weight_transport='nccl' (got 'disk')"),
        ("full", "gloo", "update_weight_transport='nccl' (got 'gloo')"),
        ("delta", "nccl", "update_weight_mode='delta') requires update_weight_transport='disk' (got 'nccl')"),
        ("delta", "gloo", "update_weight_mode='delta') requires update_weight_transport='disk' (got 'gloo')"),
    ],
)
@pytest.mark.parametrize("rollout_num_gpus", [0, 2])
def test_prepare_slime_arguments_validates_weight_sync_mode_and_transport(
    monkeypatch: pytest.MonkeyPatch, mode: str, transport: str, refusal: str | None, rollout_num_gpus: int
) -> None:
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
    argv = [
        f"--update-weight-mode={mode}",
        f"--update-weight-transport={transport}",
        f"--rollout-num-gpus={rollout_num_gpus}",
    ]
    if refusal is None:
        args, _ = startup.prepare_slime_arguments(argv, execution={"training": "ray"})
        assert (args.update_weight_mode, args.update_weight_transport) == (mode, transport)
    else:
        with pytest.raises(ValueError, match=re.escape(refusal)):
            startup.prepare_slime_arguments(argv, execution={"training": "ray"})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, ("full", "nccl")),
        ({"update_weight_transport": "nccl"}, ("full", "nccl")),
        ({"update_weight_mode": "delta", "update_weight_transport": "disk"}, ("delta", "disk")),
    ],
)
def test_role_arguments_accept_supported_actor_weight_sync_overrides(tmp_path, overrides, expected) -> None:
    import yaml
    from tests.support.slime_component import install_slime_parser_stubs

    from reef.train.slime_backend.reef_adapters.train_groups import role_arguments

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    config_path = tmp_path / "megatron.yaml"
    config_path.write_text(
        yaml.safe_dump({"megatron": [{"name": "actor", "role": "actor", "overrides": overrides}]}),
        encoding="utf-8",
    )
    args = component_args(megatron_config_path=str(config_path))
    actor_args = role_arguments(args, "actor")
    assert (actor_args.update_weight_mode, actor_args.update_weight_transport) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        (
            {"update_weight_transport": "disk"},
            "update_weight_transport='nccl' (got 'disk') in the actor overrides of --megatron-config-path",
        ),
        (
            {"update_weight_mode": "full", "update_weight_transport": "disk"},
            "update_weight_transport='nccl' (got 'disk') in the actor overrides of --megatron-config-path",
        ),
        (
            {"update_weight_transport": "gloo"},
            "update_weight_transport='nccl' (got 'gloo') in the actor overrides of --megatron-config-path",
        ),
        (
            {"update_weight_mode": "delta", "update_weight_transport": "gloo"},
            (
                "update_weight_mode='delta') requires update_weight_transport='disk' (got 'gloo') "
                "in the actor overrides of --megatron-config-path"
            ),
        ),
        (
            {"update_weight_mode": "delta", "update_weight_transport": "nccl"},
            (
                "update_weight_mode='delta') requires update_weight_transport='disk' (got 'nccl') "
                "in the actor overrides of --megatron-config-path"
            ),
        ),
    ],
)
def test_role_arguments_refuse_unsupported_actor_weight_sync_overrides(tmp_path, overrides, refusal: str) -> None:
    import yaml
    from tests.support.slime_component import install_slime_parser_stubs

    from reef.train.slime_backend.reef_adapters.train_groups import role_arguments

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    config_path = tmp_path / "megatron.yaml"
    config_path.write_text(
        yaml.safe_dump({"megatron": [{"name": "actor", "role": "actor", "overrides": overrides}]}),
        encoding="utf-8",
    )
    args = component_args(megatron_config_path=str(config_path))
    with pytest.raises(ValueError, match=re.escape(refusal)):
        role_arguments(args, "actor")


@pytest.mark.unit
def test_role_arguments_leave_critic_weight_transport_override_unchecked(tmp_path) -> None:
    import yaml
    from tests.support.slime_component import install_slime_parser_stubs

    from reef.train.slime_backend.reef_adapters.train_groups import role_arguments

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    config_path = tmp_path / "megatron.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"megatron": [{"name": "critic", "role": "critic", "overrides": {"update_weight_transport": "disk"}}]}
        ),
        encoding="utf-8",
    )
    args = component_args(megatron_config_path=str(config_path))
    assert role_arguments(args, "critic").update_weight_transport == "disk"
    assert role_arguments(args, "actor").update_weight_transport == "nccl"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("allocator_settings", "enabled"),
    [
        ("expandable_segments:True", True),
        ("expandable_segments:true", True),
        (" max_split_size_mb:512 , expandable_segments : True ", True),
        ("roundup_power2_divisions:[64:8,256:4],expandable_segments:True", True),
        # Readers can take either pair of a repeated key.
        ("expandable_segments:True,expandable_segments:False", True),
        ("expandable_segments:False,expandable_segments:True", True),
        ("expandable_segments:False", False),
        ("max_split_size_mb:512", False),
        ("expandable_segments", False),
        ("", False),
    ],
)
def test_allocator_settings_turn_on_expandable_segments_with_a_true_pair(allocator_settings, enabled) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import enables_expandable_segments

    assert enables_expandable_segments(allocator_settings) is enabled


EXPANDABLE_SEGMENTS_ENVIRONMENTS = [
    {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    {"PYTORCH_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:true"},
    {"SLIME_ENABLE_EXPANDABLE_SEGMENTS": "1"},
]
# Slime turns off the CPU copy of the buffers of a trainer it offloads.
NO_CPU_COPY = {"disable_grad_buffers_cpu_backup": True, "disable_param_buffers_cpu_backup": True}


@pytest.mark.unit
@pytest.mark.parametrize(
    "trainer",
    [
        # Slime offloads the trainer with --colocate, with --offload or --offload-train, and with a ppo critic.
        {"colocate": True, "offload_train": True, "offload_rollout": True, "rollout_num_gpus": 4, **NO_CPU_COPY},
        {"offload_train": True, **NO_CPU_COPY},
        # The critic's role gets the CPU copy of its parameter buffers back, but not of its gradient buffers.
        {"use_critic": True, "offload_train": True, "disable_grad_buffers_cpu_backup": True},
        # A role that turns off the CPU copy of its parameter buffers only.
        {"offload_train": True, "disable_param_buffers_cpu_backup": True},
    ],
)
@pytest.mark.parametrize("environ", EXPANDABLE_SEGMENTS_ENVIRONMENTS)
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


@pytest.mark.unit
def test_the_refusal_names_the_train_env_vars_that_reach_the_workers() -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    trainer = component_args(
        offload_train=True, train_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, **NO_CPU_COPY
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "(PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in --train-env-vars, "
            "SLIME_ENABLE_EXPANDABLE_SEGMENTS=1 in the environment)"
        ),
    ):
        validate_training_worker_environment(
            trainer, {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512", "SLIME_ENABLE_EXPANDABLE_SEGMENTS": "1"}
        )
    # Slime's --train-env-vars go over the environment.
    trainer.train_env_vars = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}
    validate_training_worker_environment(trainer, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})


@pytest.mark.unit
@pytest.mark.parametrize("environ", EXPANDABLE_SEGMENTS_ENVIRONMENTS)
def test_a_trainer_that_keeps_its_weights_keeps_expandable_segments(environ) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    # The trainer stays on the GPU.
    validate_training_worker_environment(component_args(rollout_num_gpus=2, **NO_CPU_COPY), environ)
    # The trainer sleeps, but every page keeps its CPU copy.
    validate_training_worker_environment(component_args(use_critic=True, offload_train=True), environ)
    # An offloaded trainer keeps the allocator settings that do not turn them on.
    validate_training_worker_environment(
        component_args(offload_train=True, **NO_CPU_COPY),
        {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512", "SLIME_ENABLE_EXPANDABLE_SEGMENTS": "0"},
    )


@pytest.mark.unit
def test_a_critic_refuses_expandable_segments_only_when_slime_turns_off_the_cpu_copy() -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    environ = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    # Slime's ppo critic offloads the trainer without the CPU copy.
    ppo = slime_args(advantage_estimator="ppo", use_critic=True, offload_train=True, **NO_CPU_COPY)
    finalize_reef_slime_args(ppo, [])
    with pytest.raises(ValueError, match="cannot use expandable segments"):
        validate_training_worker_environment(ppo, environ)
    # --use-critic with --no-offload-train keeps the actor and the critic on the GPU.
    resident = slime_args(advantage_estimator="ppo", use_critic=True, offload_train=True, **NO_CPU_COPY)
    finalize_reef_slime_args(resident, ["--use-critic", "--no-offload-train"])
    validate_training_worker_environment(resident, environ)
    # Reef's --use-critic offloads a grpo trainer, as SAO's imo_answerbench example does, with the CPU copy.
    offloaded = slime_args()
    finalize_reef_slime_args(offloaded, ["--use-critic"])
    assert offloaded.offload_train is True
    validate_training_worker_environment(offloaded, environ)


@pytest.mark.unit
@pytest.mark.parametrize("interval", [0, -1])
def test_finalize_arguments_rejects_nonpositive_critic_save_interval(interval: int) -> None:
    with pytest.raises(ValueError, match="critic-save-interval"):
        finalize_reef_slime_args(slime_args(critic_save_interval=interval), [])


@pytest.mark.unit
def test_finalize_arguments_refuses_no_load_optim() -> None:
    # Each job's driver loads the latest checkpoint, so the flag would restart Adam at every job.
    with pytest.raises(ValueError, match="remove --no-load-optim"):
        finalize_reef_slime_args(slime_args(), ["--no-load-optim"])


@pytest.mark.unit
@pytest.mark.parametrize("save", [None, " "])
def test_finalize_arguments_requires_save(save: str | None) -> None:
    # Megatron checks --save-interval only with --save, and the bridge reads --save-interval.
    with pytest.raises(ValueError, match="requires --save"):
        finalize_reef_slime_args(slime_args(save=save), [])


@pytest.mark.unit
@pytest.mark.parametrize("interval", [0, -1])
def test_checkpoint_preflight_preserves_invalid_interval_for_validation(tmp_path, interval: int) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
    from reef.train.slime_backend.reef_adapters.training_job.storage import RetentionSettings

    args = SlimeArguments(
        save_hf=str(tmp_path / "hf" / "{rollout_id}"),
        save=str(tmp_path / "megatron"),
        use_critic=False,
        hf_checkpoint=None,
        load=None,
        megatron_lora_rank=0,
        critic_save_interval=interval,
    )
    with pytest.raises(ValueError, match="critic_save_interval"):
        prepare_checkpoint_storage(args, RetentionSettings())
    assert not (tmp_path / "megatron").exists()


@pytest.mark.unit
def test_slime_parses_tensor_parallel_arguments_without_the_workers_cuda_variable(monkeypatch) -> None:
    """Megatron's check wants CUDA_DEVICE_MAX_CONNECTIONS=1 in the parsing process: the Reef server and each driver."""
    from reef.train.slime_backend.reef_adapters import slime_arguments, startup
    from reef.train.slime_backend.reef_adapters.megatron import hf_arguments

    seen: list[str | None] = []

    def parse_args(add_custom_arguments):
        import os

        seen.append(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"))
        return argparse.Namespace()

    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.setitem(
        sys.modules, "slime.utils.arguments", SimpleNamespace(parse_args=parse_args, configure_logger=lambda: None)
    )
    monkeypatch.setattr(hf_arguments, "add_hf_architecture_arguments", lambda arguments: list(arguments))
    monkeypatch.setattr(slime_arguments, "finalize_reef_slime_args", lambda args, arguments: None)
    startup.parse_slime_args(["--tensor-model-parallel-size=4"])
    assert seen == ["1"]


@pytest.mark.unit
def test_slimes_logger_and_faulthandler_keep_the_process_stderr_after_the_parse(monkeypatch, capfd) -> None:
    """Slime configures its logger in the parse, and Megatron enables faulthandler on import: both outlive it."""
    from reef.train.slime_backend.reef_adapters import slime_arguments, startup
    from reef.train.slime_backend.reef_adapters.megatron import hf_arguments

    streams = []
    descriptors = []

    def parse_args(add_custom_arguments):
        descriptors.append(sys.stderr.fileno())
        print("parsed", file=sys.stderr)
        return argparse.Namespace()

    monkeypatch.setitem(
        sys.modules,
        "slime.utils.arguments",
        SimpleNamespace(parse_args=parse_args, configure_logger=lambda: streams.append(sys.stderr)),
    )
    monkeypatch.setattr(hf_arguments, "add_hf_architecture_arguments", lambda arguments: list(arguments))
    monkeypatch.setattr(slime_arguments, "finalize_reef_slime_args", lambda args, arguments: None)
    startup.parse_slime_args(["--num-rollout=1"])
    assert streams == [sys.stderr]
    assert descriptors == [sys.stderr.fileno()]
    assert "parsed" in capfd.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize("size", [None, 0, -1, True])
def test_fixed_batching_requires_a_positive_microbatch_size(size) -> None:
    with pytest.raises(ValueError, match="Fixed batching needs a positive micro_batch_size"):
        SlimeArguments(use_dynamic_batch_size=False, micro_batch_size=size)


@pytest.mark.unit
def test_slimes_refusal_of_the_arguments_is_a_value_error_with_its_message(monkeypatch, capsys) -> None:
    from reef.train.slime_backend.reef_adapters import slime_arguments, startup
    from reef.train.slime_backend.reef_adapters.megatron import hf_arguments

    def refuse_with(failure: BaseException):
        def parse_args(add_custom_arguments):
            parser = argparse.ArgumentParser(prog="slime")
            parser.add_argument("--rollout-batch-size", type=int, required=True)
            if isinstance(failure, SystemExit):
                parser.parse_args(sys.argv[1:])
            raise failure

        return parse_args

    monkeypatch.setattr(hf_arguments, "add_hf_architecture_arguments", lambda arguments: list(arguments))
    monkeypatch.setattr(slime_arguments, "finalize_reef_slime_args", lambda args, arguments: None)
    argv = list(sys.argv)
    # The Reef server parses each job's arguments: a missing required flag must not exit the server.
    monkeypatch.setitem(
        sys.modules,
        "slime.utils.arguments",
        SimpleNamespace(parse_args=refuse_with(SystemExit(2)), configure_logger=lambda: None),
    )
    with pytest.raises(ValueError, match=r"Slime's parser refused the arguments: .*--rollout-batch-size"):
        startup.parse_slime_args(["--num-rollout=1"])
    assert sys.argv == argv
    # The parser's own message still reaches stderr.
    assert "--rollout-batch-size" in capsys.readouterr().err
    assertion = AssertionError("please set --num-rollout or --num-epoch")
    monkeypatch.setitem(
        sys.modules,
        "slime.utils.arguments",
        SimpleNamespace(parse_args=refuse_with(assertion), configure_logger=lambda: None),
    )
    with pytest.raises(ValueError, match=r"Slime refused the arguments: please set --num-rollout"):
        startup.parse_slime_args(["--rollout-batch-size=1"])
    assert sys.argv == argv


# Fixes: 8e1391df9
@pytest.mark.unit
def test_preflight_and_actor_overrides_require_transport_for_effective_weight_mode(tmp_path):
    """A partial actor override can invalidate a previously valid pair in either direction."""
    import yaml
    from tests.support.slime_component import install_slime_parser_stubs

    from reef.train.slime_backend.reef_adapters.preflight import validate_slime_args
    from reef.train.slime_backend.reef_adapters.train_groups import role_arguments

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
        else:
            with pytest.raises(ValueError, match="update_weight_transport"):
                validate_slime_args(direct, None)
            with pytest.raises(ValueError, match="actor overrides"):
                role_arguments(args, "actor")
        assert (args.update_weight_mode, args.update_weight_transport) == base
