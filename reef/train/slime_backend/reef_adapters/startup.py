"""Build the Slime arguments that the training component's workers start with.

``prepare_slime_arguments`` runs before any placement group or GPU worker
exists. It separates Reef's checkpoint retention options, parses the rest
through Slime, applies Reef's adjustments, and refuses arguments, and a worker
environment, the component cannot run with. ``loss_family_arguments`` makes a
copy of those arguments for the loss family of one job, and refuses a family
that cannot run with them. ``load_start_checkpoint`` points the workers at the
checkpoint that a job continues, and ``job_runtime_env`` is the Ray environment
of the workers.
"""

from __future__ import annotations

import contextlib
import copy
import io
import logging
import os
import re
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from reef.execution.sandbox.task_environment import TASK_IMAGES_VARIABLE
from reef.execution.sandbox.trial_settings import E2B_TRIAL_ENVIRONMENT_VARIABLE
from reef.train.slime_backend.facts import option_values
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, loss_family_reference
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.executors.config import slime_executor_class
from reef.train.slime_backend.reef_adapters.preflight import (
    configure_critic_args_hook,
    configure_rollout_runtime,
    share_host_cache_memory,
    validate_advantage_computation,
    validate_slime_args,
    validate_training_worker_environment,
)
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    MEGATRON_TRACKER,
    is_optimizer_state_loaded,
    latest_saved_rollout,
    megatron_iteration_path,
    start_export,
)
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings, retention_options

logger = logging.getLogger(__name__)
#: Held while Slime parses: the parser reads ``sys.argv``, which ``parse_slime_args`` replaces, and the Reef server
#: parses the arguments of each job that it checks.
PARSE_LOCK = threading.Lock()


def prepare_slime_arguments(
    arguments: Sequence[str], *, execution: Mapping[str, Any]
) -> tuple[SlimeArguments, RetentionSettings]:
    """Return the deployment's Slime arguments, without a loss family, and the checkpoint retention.

    ``arguments`` are the native Slime arguments with Reef's retention
    options. ``execution`` holds the deployment's ``execution`` and
    ``executors`` sections. Raise ``ValueError`` or ``RuntimeError`` for
    arguments, or a worker environment, the component cannot run with.
    ``loss_family_arguments`` adds the loss family of a job.
    """
    retention, remaining = retention_options(arguments)
    args = parse_slime_args(remaining)
    configure_executors(args, execution, remaining)
    validate_tracking_args(args)
    use_megatron_bridge_first_start_load(args)
    # Slime can replace an unsupported HF actor with --ref-load before Reef sees its namespace.
    requested = option_values(remaining, "--load")
    if (
        requested
        and (Path(requested[-1]) / "config.json").is_file()
        and (not args.load or Path(args.load).resolve() != Path(requested[-1]).resolve())
    ):
        raise ValueError("Slime did not select the explicit actor in --load")
    validate_slime_args(args, None)
    # The workers get the Ray cluster's environment, usually this process's; each worker checks its own again
    # (ReefMegatronTrainRayActor.init).
    validate_training_worker_environment(args, os.environ)
    configure_rollout_runtime(args)
    share_host_cache_memory(args, remaining)
    # Resolve the executor before any worker starts.
    slime_executor_class(args.reef_executor_backend)
    return args, retention


def loss_family_arguments(
    args: SlimeArguments, family: SlimeAlgorithm, arguments: Sequence[str]
) -> tuple[SlimeArguments, object | None]:
    """Return the arguments of workers that train the loss family ``family``, and the family's driver config.

    ``args`` are the result of ``prepare_slime_arguments``; this function changes a copy of them. ``family`` is the
    job's algorithm. ``arguments`` are the native arguments that hold the family's options as
    ``--<loss_family>-<name>`` flags. The copy gets the family's ``--loss-type`` unless ``arguments`` set one, the
    family's options, the reference by which the workers import it (``loss_family_reference``), its wire keys and
    backend arguments, and Reef's critic hook. Raise ``ValueError`` or ``RuntimeError`` when the family cannot run
    with the arguments, for example a family that needs the critic when ``--use-critic`` is off.
    """
    family_config, _ = family.parse_driver_options(arguments)
    family_args = copy.deepcopy(args)
    if option_values(arguments, "--loss-type") is None:
        family_args.loss_type = family.loss_type
    family.apply_driver_options(family_args, family_config)
    stamp_loss_family_reference(family_args, loss_family_reference(family))
    # Imported here: the argument module reaches the Megatron LoRA stack (test_dependency_boundaries).
    from reef.train.slime_backend.reef_adapters.slime_arguments import configure_reef_loss_args

    configure_reef_loss_args(family_args)
    family.validate_backend_args(family_args)
    validate_advantage_computation(family_args, family)
    configure_critic_args_hook(family_args)
    return family_args, family_config


class ParserOutput(io.StringIO):
    """The text that Slime's parse writes to stderr, which holds argparse's reason when it refuses the arguments.

    ``stderr`` is the process's stderr. ``fileno`` is its file descriptor: a module that the parse imports may
    enable faulthandler, which writes to a file descriptor, not to this buffer.
    """

    def __init__(self, stderr: TextIO) -> None:
        super().__init__()
        self.stderr = stderr

    def fileno(self) -> int:
        return self.stderr.fileno()


def parse_slime_args(arguments: Sequence[str]) -> SlimeArguments:
    """Parse prepared arguments through Slime, with Reef's options and hooks.

    ``ValueError``: Slime's parser refuses the arguments, for example when they miss a required flag. Its own
    message, which it writes to stderr, ends the error's message.
    """
    if not arguments:
        raise RuntimeError("no Slime arguments: configure training options in the deployment config")

    from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import add_hf_architecture_arguments

    prepared_arguments = add_hf_architecture_arguments(arguments)
    # Megatron's argument check requires it in the parsing process with tensor or context parallelism; the
    # workers get the same value (job_runtime_env).
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    with PARSE_LOCK:
        original_argv = sys.argv
        sys.argv = [original_argv[0], *prepared_arguments]
        parser_output = ParserOutput(sys.stderr)
        try:
            from slime.utils.arguments import configure_logger, parse_args

            from reef.train.slime_backend.reef_adapters.slime_arguments import (
                add_reef_slime_arguments,
                finalize_reef_slime_args,
            )

            # Slime's parse configures the root logger once, on the stderr of that moment: configure it on the
            # process's stderr, not on the parser's output.
            configure_logger()
            with contextlib.redirect_stderr(parser_output):
                namespace = parse_args(add_custom_arguments=add_reef_slime_arguments)
        except SystemExit as exc:
            message = parser_output.getvalue().strip().splitlines()
            raise ValueError(f"Slime's parser refused the arguments: {message[-1] if message else exc}") from None
        except AssertionError as exc:
            raise ValueError(f"Slime refused the arguments: {exc}") from exc
        finally:
            sys.argv = original_argv
            sys.stderr.write(parser_output.getvalue())
    args = SlimeArguments(**vars(namespace))
    finalize_reef_slime_args(args, prepared_arguments)
    return args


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
    """Keep the checkpoint Slime recognized. Supply a fallback for an empty save root.

    Slime can select an explicit Hugging Face actor even when the KL reference
    is a different model. Only a first start without such a selection needs
    the reference or the deployment's Hugging Face model.
    """
    if args.megatron_to_hf_mode != "bridge":
        return
    load = args.load
    if (
        isinstance(load, str)
        and load.strip()
        and ((Path(load) / MEGATRON_TRACKER).is_file() or (Path(load) / "config.json").is_file())
    ):
        return
    first_start_load = args.ref_load or args.hf_checkpoint
    if not isinstance(first_start_load, str) or not first_start_load.strip():
        # A deployment that names no model: the driver of each job adds the --hf-checkpoint of its scenario's model.
        return
    args.load = first_start_load
    args.start_rollout_id = 0


def set_startup_schedule(args: SlimeArguments, samples: int | None) -> None:
    """Apply external progress only to the HF actor. Slime reads a native checkpoint first if both exist."""
    if samples is not None:
        actor = Path(args.load) if args.load else None
        if (
            actor is None
            or not args.hf_checkpoint
            or actor.resolve() != Path(args.hf_checkpoint).resolve()
            or not (actor / "config.json").is_file()
            or (actor / MEGATRON_TRACKER).is_file()
            or re.fullmatch(r"iter_\d{7}", actor.name)
        ):
            raise ValueError("the startup schedule requires the actor weights from --hf-checkpoint")
    args.reef_startup_scheduler_samples = samples


def check_start_checkpoint(args: SlimeArguments, rollout_id: int | None, load_optimizer_state: bool | None) -> bool:
    """Whether the workers load the optimizer state when a job continues rollout ``rollout_id``.

    ``rollout_id`` is a rollout that the save root of ``args.save`` saved, or ``None`` for the startup weights.
    ``load_optimizer_state`` is the job's parameter, which ``is_optimizer_state_loaded`` reads. Raise
    ``ValueError`` when the workers cannot continue the rollout: retention deleted its Megatron checkpoint, the
    job asks for an optimizer state that the checkpoint does not hold, or the save root holds a checkpoint, after
    which only Slime's first start loads the startup weights.
    """
    return check_start_in_save_root(Path(args.save), rollout_id, load_optimizer_state)


def check_start_in_save_root(save: Path, rollout_id: int | None, load_optimizer_state: bool | None) -> bool:
    """``check_start_checkpoint`` for the directory of the Megatron checkpoints, ``save``, with no Slime arguments."""
    if rollout_id is None:
        if load_optimizer_state:
            raise ValueError("the startup weights hold no optimizer state; set load_optimizer_state to false or null")
        if latest_saved_rollout(save) is not None:
            raise ValueError(
                "the workers load the startup weights only before the first saved rollout; train from a saved "
                "rollout, or create the scenario again"
            )
        return False
    if start_export(save, rollout_id) is not None:
        if load_optimizer_state:
            raise ValueError(
                f"load_optimizer_state is true, but the Megatron save of rollout {rollout_id} in {save} was lost: "
                "only its weights remain"
            )
        return False
    if not megatron_iteration_path(save, rollout_id).is_dir():
        raise ValueError(
            f"the Megatron checkpoint of rollout {rollout_id} is no longer in {save}: checkpoint retention deleted it"
        )
    return is_optimizer_state_loaded(save, rollout_id, load_optimizer_state)


def load_start_checkpoint(args: SlimeArguments, rollout_id: int | None, load_optimizer_state: bool | None) -> None:
    """Make the workers load the checkpoint of rollout ``rollout_id``, as ``check_start_checkpoint`` decides.

    A saved rollout loads its Megatron iteration from ``args.save`` (``--ckpt-step``), with or without its
    optimizer state, so a job can continue any rollout that retention kept, not only the latest. The workers
    resume that rollout, whatever Slime's parse chose: they load its RNG state and, as the job decides, its
    optimizer state, and the next rollout is ``rollout_id + 1`` (``--start-rollout-id``), from which the runner
    reads the rollout that its workers hold. The startup weights, on a first start, keep what Slime's parse chose.
    Call it after ``prepare_checkpoint_storage``, which pins ``args.save`` to the storage's Megatron root.
    A rollout whose Megatron save was lost loads its Hugging Face export instead (``start_export``,
    ``load_start_export``). Its RNG state and optimizer state are gone.
    ``ValueError``: ``check_start_checkpoint`` refuses.
    """
    is_loaded = check_start_checkpoint(args, rollout_id, load_optimizer_state)
    # The critic decides from its own checkpoint with the same choice (apply_critic_checkpoint_roots).
    args.reef_load_optimizer_state = load_optimizer_state
    if rollout_id is None:
        return
    args.load = args.save
    args.ckpt_step = rollout_id
    export = start_export(Path(args.save), rollout_id)
    args.reef_start_export = None if export is None else str(export)
    # Slime's parse sees a first start when the --load that it gets holds no checkpoint, as in the driver of a job
    # in a scenario's save root: it sets --start-rollout-id 0, --no-load-rng and --finetune, which loads the
    # weights as iteration 0 without the optimizer state. A saved rollout resumes, as in Slime's own resume.
    args.start_rollout_id = rollout_id + 1
    args.finetune = False
    args.no_load_rng = False
    args.no_load_optim = not is_loaded
    # Defer the automatic override default until actor and critic role overrides are applied so a role-specific
    # use_checkpoint_opt_param_scheduler=True never collides with an inherited override_opt_param_scheduler=True.
    args.reef_auto_override_opt_param_scheduler = is_loaded and not getattr(
        args, "reef_override_opt_param_scheduler_disabled", False
    )
    if not is_loaded:
        logger.warning(
            "the actor loads rollout %d's checkpoint without its optimizer state: it rebuilds the fp32 master "
            "weights from the bf16 weights and starts Adam again",
            rollout_id,
        )


def stamp_loss_family_reference(args: SlimeArguments, reference: str) -> None:
    """Carry the family's ``package.module:SPEC`` reference to the workers: ``reference`` itself, or the reference
    of a built-in name (``loss_family_reference``). Nothing for another name."""
    dotted = reference if ":" in reference else BUILTIN_LOSS_FAMILIES.get(reference)
    if dotted is not None:
        args.loss_family_ref = dotted


#: The credentials of Harbor's cloud task environments, which Ray's actors do not inherit from this process.
TASK_ENVIRONMENT_CREDENTIALS = ("E2B_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
#: The endpoints of a self-hosted service for the ``e2b`` task environment, which Ray's actors do not inherit either,
#: the class of its trial environment (``E2B_TRIAL_ENVIRONMENT_VARIABLE``), and the manifest of the prepared images of
#: the job's tasks (``TASK_IMAGES_VARIABLE``).
TASK_ENVIRONMENT_ENDPOINTS = (
    "E2B_API_URL",
    "E2B_SANDBOX_URL",
    "E2B_DOMAIN",
    E2B_TRIAL_ENVIRONMENT_VARIABLE,
    TASK_IMAGES_VARIABLE,
)


def job_runtime_env(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Ray job ``runtime_env`` for the training workers: the CUDA/NCCL defaults and this process's ``PYTHONPATH``.

    Ray actors are forked from the raylet, whose environment predates the
    service. The workers get ``CUDA_DEVICE_MAX_CONNECTIONS=1`` and
    ``NCCL_NVLS_ENABLE=0`` unless this process sets them, and the service's
    ``PYTHONPATH``: the workers import an algorithm that a job names by its
    reference, which can live there. A task job's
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


__all__ = [
    "check_start_checkpoint",
    "job_runtime_env",
    "load_start_checkpoint",
    "loss_family_arguments",
    "prepare_slime_arguments",
]
