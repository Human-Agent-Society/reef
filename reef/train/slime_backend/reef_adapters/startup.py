"""Build the Slime arguments that the training component's workers start with.

``prepare_slime_arguments`` runs before any placement group or GPU worker
exists. It separates Reef's checkpoint retention options, parses the rest
through Slime, applies the startup loss family and Reef's adjustments, and
refuses arguments, and a worker environment, the component cannot run with.
``load_start_checkpoint`` points the workers at the checkpoint that a job continues, and
``job_runtime_env`` is the Ray environment of the workers.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.execution.sandbox.task_environment import TASK_IMAGES_VARIABLE
from reef.train.slime_backend.loss_families import UnknownLossFamilyError, loss_family_reference, resolve_loss_family
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.executors.config import slime_executor_class
from reef.train.slime_backend.reef_adapters.preflight import (
    configure_critic_args_hook,
    configure_rollout_runtime,
    validate_slime_args,
    validate_training_worker_environment,
)
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    MEGATRON_TRACKER,
    RetentionSettings,
    checkpoint_has_optimizer_state,
    latest_megatron_iteration,
    megatron_iteration_path,
    retention_options,
)

logger = logging.getLogger(__name__)


def prepare_slime_arguments(
    arguments: Sequence[str], *, loss_family: str, recipe: str, execution: Mapping[str, Any]
) -> tuple[SlimeArguments, object | None, RetentionSettings]:
    """Return the workers' Slime arguments, the startup loss family's driver config and the checkpoint retention.

    ``arguments`` are the native Slime arguments with Reef's retention
    options. ``loss_family`` is the startup loss family, by name or
    dotted reference; ``recipe`` names the recipe in error messages.
    ``execution`` holds the deployment's ``execution`` and ``executors``
    sections. Raise ``RuntimeError`` for an unknown loss family, before Slime
    parses anything, and ``ValueError`` or ``RuntimeError`` for arguments,
    or a worker environment, the component cannot run with.
    """
    try:
        spec = resolve_loss_family(loss_family)
    except UnknownLossFamilyError as exc:
        raise RuntimeError(f"recipe {recipe!r} declares unsupported loss family {loss_family!r}: {exc}") from exc
    retention, remaining = retention_options(arguments)
    loss_family_config, slime_arguments = spec.parse_driver_options(remaining)
    args = parse_slime_args(slime_arguments)
    configure_executors(args, execution, slime_arguments)
    validate_tracking_args(args)
    use_megatron_bridge_first_start_load(args)
    spec.apply_driver_options(args, loss_family_config)
    stamp_loss_family_reference(args, loss_family)
    # Imported here: the argument module reaches the Megatron LoRA stack (test_dependency_boundaries).
    from reef.train.slime_backend.reef_adapters.slime_arguments import configure_reef_loss_args

    configure_reef_loss_args(args)
    spec.validate_backend_args(args, recipe=recipe)
    validate_slime_args(args, spec)
    # The workers get the Ray cluster's environment, usually this process's; each worker checks its own again
    # (ReefMegatronTrainRayActor.init).
    validate_training_worker_environment(args, os.environ)
    configure_critic_args_hook(args)
    configure_rollout_runtime(args)
    # Resolve the executor before any worker starts.
    slime_executor_class(args.reef_executor_backend)
    return args, loss_family_config, retention


def parse_slime_args(arguments: Sequence[str]) -> SlimeArguments:
    """Parse prepared arguments through Slime, with Reef's options and hooks."""
    if not arguments:
        raise RuntimeError("no Slime arguments: configure training options in the deployment config")

    from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import add_hf_architecture_arguments

    prepared_arguments = add_hf_architecture_arguments(arguments)
    # Megatron's argument check requires it in the parsing process with tensor or context parallelism; the
    # workers get the same value (job_runtime_env).
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    original_argv = sys.argv
    sys.argv = [original_argv[0], *prepared_arguments]
    try:
        from slime.utils.arguments import parse_args

        from reef.train.slime_backend.reef_adapters.slime_arguments import (
            add_reef_slime_arguments,
            finalize_reef_slime_args,
        )

        args = SlimeArguments(**vars(parse_args(add_custom_arguments=add_reef_slime_arguments)))
        finalize_reef_slime_args(args, prepared_arguments)
        return args
    finally:
        sys.argv = original_argv


def configure_executors(args: SlimeArguments, execution: Mapping[str, Any], arguments: Sequence[str]) -> None:
    """Select the training executor: an explicit Slime flag, else the deployment's role setting."""
    from reef.execution.executor.config import (
        ExecutorSettings,
        executor_settings,
        role_executor_settings,
        select_executor,
    )

    def flag_given(flag: str) -> bool:
        return any(value == flag or value.startswith(flag + "=") for value in arguments)

    def selected(settings: ExecutorSettings, role: str) -> ExecutorSettings:
        selection = select_executor(settings, role=role)
        logger.info("%s: executor=%s (%s)", role, selection.settings.backend, selection.reason)
        return selection.settings

    if flag_given("--reef-executor-backend"):
        training = selected(executor_settings(execution, args.reef_executor_backend), "training")
    else:
        training = selected(role_executor_settings(execution, "training"), "training")
    args.reef_executor_backend = training.backend
    args.reef_train_executor_options = dict(training.options)


def validate_tracking_args(args: SlimeArguments) -> None:
    """Refuse Slime's own W&B options; Reef's ``observability.wandb`` section configures tracking."""
    if args.wandb_key:
        raise RuntimeError("--wandb-key is not supported; use WANDB_API_KEY or the W&B credential store")
    if args.use_wandb:
        raise RuntimeError(
            "--use-wandb in training.slime_flags is not supported; use Reef's observability.wandb config"
        )


def use_megatron_bridge_first_start_load(args: SlimeArguments) -> None:
    """Load the Hugging Face checkpoint on a Megatron Bridge first start, and the save directory after it.

    ``--load`` always names the persistent save directory. On a first start it
    has no checkpoint tracker, and Slime's parse normalizes such a ``--load`` to
    ``ref_load``, ``None`` here; the HF checkpoint is then the source.
    """
    if args.megatron_to_hf_mode != "bridge":
        return
    load = args.load
    if isinstance(load, str) and load.strip() and (Path(load) / MEGATRON_TRACKER).is_file():
        return
    first_start_load = args.ref_load or args.hf_checkpoint
    if not isinstance(first_start_load, str) or not first_start_load.strip():
        raise RuntimeError(
            "Megatron Bridge first start requires --ref-load or --hf-checkpoint when --load has no checkpoint"
        )
    args.load = first_start_load
    args.start_rollout_id = 0


def startup_weights_load(args: SlimeArguments) -> str | None:
    """Where the workers load the startup weights from: what Slime's first start loads, or ``None`` for nothing.

    Megatron Bridge loads ``--ref-load`` or the HF checkpoint (``use_megatron_bridge_first_start_load``); the raw
    conversion loads ``--ref-load`` alone, Slime's own first start.
    """
    if args.megatron_to_hf_mode == "bridge":
        return args.ref_load or args.hf_checkpoint
    return args.ref_load


def check_start_checkpoint(args: SlimeArguments, rollout_id: int | None, load_optimizer_state: bool | None) -> bool:
    """Whether the workers load the optimizer state when a job continues rollout ``rollout_id``.

    ``rollout_id`` is a rollout that the save root of ``args.save`` saved, or ``None`` for the startup weights.
    ``load_optimizer_state`` is the job's parameter: ``True`` loads the optimizer state, ``False`` starts Adam
    again, and ``None`` loads it when the checkpoint's record says that the checkpoint holds it. Raise
    ``ValueError`` when the workers cannot continue the rollout: retention deleted its Megatron checkpoint, the
    job asks for an optimizer state that the checkpoint does not hold, or the startup weights have no source once
    the save root holds a checkpoint.
    """
    save = Path(args.save)
    if rollout_id is None:
        if load_optimizer_state:
            raise ValueError("the startup weights hold no optimizer state; set load_optimizer_state to false or null")
        if latest_megatron_iteration(save) is not None and not startup_weights_load(args):
            raise ValueError(
                "a job starts from the startup weights after a rollout was saved only with --ref-load, or with "
                "--megatron-to-hf-mode=bridge"
            )
        return False
    if not megatron_iteration_path(save, rollout_id).is_dir():
        raise ValueError(
            f"the Megatron checkpoint of rollout {rollout_id} is no longer in {save}: checkpoint retention deleted it"
        )
    has_optimizer_state = checkpoint_has_optimizer_state(save, rollout_id)
    if load_optimizer_state and not has_optimizer_state:
        stated = "states that it holds none" if has_optimizer_state is False else "does not say that it holds one"
        raise ValueError(f"load_optimizer_state is true, but the record of rollout {rollout_id}'s checkpoint {stated}")
    if load_optimizer_state is None:
        return bool(has_optimizer_state)
    return load_optimizer_state


def load_start_checkpoint(args: SlimeArguments, rollout_id: int | None, load_optimizer_state: bool | None) -> None:
    """Make the workers load the checkpoint of rollout ``rollout_id``, as ``check_start_checkpoint`` decides.

    A saved rollout loads its Megatron iteration from ``args.save`` (``--ckpt-step``), with or without its
    optimizer state, so a job can continue any rollout that retention kept, not only the latest. The startup
    weights on a first start keep what Slime's parse chose; after a saved rollout they load as Slime's first start
    does, without optimizer state. Call it after ``prepare_checkpoint_storage``, which pins ``args.save`` to the
    storage's Megatron root. ``ValueError``: ``check_start_checkpoint`` refuses.
    """
    is_optimizer_state_loaded = check_start_checkpoint(args, rollout_id, load_optimizer_state)
    save = Path(args.save)
    if rollout_id is None:
        if latest_megatron_iteration(save) is None:
            return
        args.load = startup_weights_load(args)
        args.no_load_optim, args.no_load_rng, args.finetune = True, True, True
        args.ckpt_step = args.ref_ckpt_step
        args.start_rollout_id = 0
        return
    args.load = str(save)
    args.ckpt_step = rollout_id
    args.no_load_optim = not is_optimizer_state_loaded
    if not is_optimizer_state_loaded:
        logger.warning(
            "the workers load rollout %d's checkpoint without its optimizer state: they rebuild the fp32 master "
            "weights from its bf16 weights and start Adam again",
            rollout_id,
        )


def stamp_loss_family_reference(args: SlimeArguments, reference: str) -> None:
    """Carry a dotted family reference to the workers, which start without the driver's registrations."""
    dotted = reference if ":" in reference else loss_family_reference(reference)
    if dotted is not None:
        args.loss_family_ref = dotted


#: The credentials of Harbor's cloud task environments, which Ray's actors do not inherit from this process.
TASK_ENVIRONMENT_CREDENTIALS = ("E2B_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
#: The endpoints of a self-hosted service for the ``e2b`` task environment, which Ray's actors do not inherit either,
#: and the manifest of the prepared images of the job's tasks (``TASK_IMAGES_VARIABLE``).
TASK_ENVIRONMENT_ENDPOINTS = ("E2B_API_URL", "E2B_SANDBOX_URL", "E2B_DOMAIN", TASK_IMAGES_VARIABLE)


def job_runtime_env(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Ray job ``runtime_env`` for the training workers: the CUDA/NCCL defaults and this process's ``PYTHONPATH``.

    Ray actors are forked from the raylet, whose environment predates the
    service. The workers get ``CUDA_DEVICE_MAX_CONNECTIONS=1`` and
    ``NCCL_NVLS_ENABLE=0`` unless this process sets them, and the service's
    ``PYTHONPATH``: cookbook loss families resolve inside the workers, so
    without it the first actor fails to import ``recipes``. A task job's
    Harbor rollouts run in Slime's rollout manager, an actor too, so it gets the
    non-empty credentials of a cloud task environment that this process sets.
    It also gets each ``TASK_ENVIRONMENT_ENDPOINTS`` variable that this process
    sets, with its value unchanged, even when it is empty, so the rollouts
    reach the same E2B service, and start the same prepared images, as this
    process.
    """
    source = os.environ if environ is None else environ
    env_vars = {
        "CUDA_DEVICE_MAX_CONNECTIONS": source.get("CUDA_DEVICE_MAX_CONNECTIONS", "1"),
        "NCCL_NVLS_ENABLE": source.get("NCCL_NVLS_ENABLE", "0"),
    }
    pythonpath = source.get("PYTHONPATH", "").strip()
    if pythonpath:
        env_vars["PYTHONPATH"] = pythonpath
    env_vars.update({name: source[name] for name in TASK_ENVIRONMENT_CREDENTIALS if source.get(name)})
    env_vars.update({name: source[name] for name in TASK_ENVIRONMENT_ENDPOINTS if name in source})
    return {"env_vars": env_vars}


__all__ = ["check_start_checkpoint", "job_runtime_env", "load_start_checkpoint", "prepare_slime_arguments"]
