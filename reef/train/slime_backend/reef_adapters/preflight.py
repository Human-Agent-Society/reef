"""Fail-fast checks before Reef starts Slime's training workers.

Everything here runs before any placement group or GPU worker exists, so a
configuration or storage problem stops the start with a clear error instead
of a half-started cluster. Each training worker checks its own environment
again before it builds the model.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from reef.execution.executor.placement import (
    DEFAULT_HOST_CACHE_FRACTION,
    HOST_CACHE_FRACTION,
    HOST_CACHE_SIZES,
    host_cache_by_default,
    host_cache_fraction,
    host_gpu_count,
)
from reef.train.slime_backend.facts import option_values
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, resolve_loss_family
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

CRITIC_ARGS_HOOK_PATH = "reef.train.slime_backend.reef_adapters.worker_hooks.configure_critic_objective"
REEF_ROLLOUT_DATA_KEYS = ("producing_artifact_ids",)
#: The PyTorch allocator settings that can turn on expandable segments; PyTorch and torch_memory_saver read both.
PYTORCH_ALLOCATOR_ENVS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
#: Slime's own switch: ``1`` turns on expandable segments when a training worker starts.
SLIME_EXPANDABLE_SEGMENTS_ENV = "SLIME_ENABLE_EXPANDABLE_SEGMENTS"
#: Slime's options that choose the engine of a call. With one of them written, the deployment places the calls itself.
ROUTER_PLACEMENT_OPTIONS = (
    "router_policy",
    "router_assignment_mode",
    "router_balance_abs_threshold",
    "router_balance_rel_threshold",
)


def validate_slime_args(args: SlimeArguments, spec: SlimeAlgorithm | None) -> None:
    """Reject Slime arguments the training component cannot run with.

    Slime places each job and starts its rollout engines itself; Reef's
    serving engines are separate.
    """
    num_rollout = args.num_rollout
    if not isinstance(num_rollout, int) or isinstance(num_rollout, bool) or num_rollout <= 0:
        raise ValueError("Slime training requires a positive --num-rollout")
    save_hf = args.save_hf
    if not isinstance(save_hf, str) or "{rollout_id}" not in save_hf:
        raise ValueError("Slime training requires --save-hf with a {rollout_id} path template")
    validate_advantage_computation(args, spec)
    if args.debug_train_only:
        raise ValueError("Reef runs Slime's training for every job; remove --debug-train-only")
    if args.debug_rollout_only:
        raise ValueError("Slime has no rollout loop in Reef; remove --debug-rollout-only")
    if args.rollout_num_gpus and args.megatron_lora_rank:
        # Reef's LoRA adapters are not wired into Slime's weight transfer to its engines.
        raise ValueError(
            "rollout engines need a full-weight actor; remove --megatron-lora-rank or the rollout engines"
        )
    if args.release_train:
        raise ValueError("the training workers keep running through a job; remove --release-train")
    validate_update_weight_transport(args)


def validate_update_weight_transport(args: SlimeArguments, *, source: str | None = None) -> None:
    """Validate ``update_weight_transport`` against ``update_weight_mode``.

    In ``"delta"`` mode, Slime uses ``UpdateWeightFromDiskDelta`` (which reloads
    rollout engines itself) and requires ``update_weight_transport="disk"``.
    Otherwise (including ``"full"`` mode, the default), only ``"nccl"`` is
    accepted because Reef does not run ``RayTrainGroup``'s engine reload after
    ``UpdateWeightFromDisk``.

    When ``source`` names where the value came from (such as the actor overrides
    in ``--megatron-config-path``), the error directs the operator to remove
    that override instead of the CLI flag.
    """
    where = "" if source is None else f" in {source}"
    if args.update_weight_mode == "delta":
        if args.update_weight_transport == "disk":
            return
        fix_disk = (
            "set --update-weight-transport to disk or remove --update-weight-mode=delta"
            if source is None
            else "set update_weight_transport to disk or remove the override"
        )
        raise ValueError(
            f"Slime delta weight sync (update_weight_mode='delta') requires update_weight_transport='disk' "
            f"(got {args.update_weight_transport!r}){where}; {fix_disk}"
        )
    if args.update_weight_transport != "nccl":
        fix = (
            "remove --update-weight-transport or set it to nccl"
            if source is None
            else "remove the override or set it to nccl"
        )
        raise ValueError(
            f"Reef supports only update_weight_transport='nccl' (got {args.update_weight_transport!r}){where}; "
            f"disk weight sync does not reload Slime's rollout engines; {fix}"
        )


def enables_expandable_segments(allocator_settings: str) -> bool:
    """Whether PyTorch allocator settings turn on expandable segments.

    The settings are comma-separated ``key:value`` pairs, such as
    ``max_split_size_mb:512,expandable_segments:True``. Whitespace does not
    matter, and ``true`` counts as ``True``, as torch_memory_saver reads it.
    One such pair is sufficient, because PyTorch and torch_memory_saver can
    read different pairs of a repeated key.
    """
    for pair in allocator_settings.split(","):
        key, _, value = pair.partition(":")
        if key.strip() == "expandable_segments" and value.strip().lower() == "true":
            return True
    return False


def validate_training_worker_environment(args: SlimeArguments, environ: Mapping[str, str]) -> None:
    """Refuse expandable segments for training workers that Slime offloads without a CPU copy of their buffers.

    ``environ`` is the environment the workers inherit, the training
    service's or a worker's own; Slime's ``--train-env-vars`` go over it.
    Slime offloads the workers and turns off the CPU copy of Megatron's
    parameter and gradient buffers with ``--colocate``, ``--offload``,
    ``--offload-train`` or a ppo critic. torch_memory_saver then frees the
    workers' GPU memory while they sleep. With expandable segments, it decides
    the CPU copy for each 20 MiB page, not for each tensor. A tensor that shares
    a page with a buffer can then come back as zeros, and the next optimizer
    step writes the zeros into the weights.
    """
    if not (args.offload_train and (args.disable_grad_buffers_cpu_backup or args.disable_param_buffers_cpu_backup)):
        return
    worker_environ = {**environ, **args.train_env_vars}
    names = [name for name in PYTORCH_ALLOCATOR_ENVS if enables_expandable_segments(worker_environ.get(name, ""))]
    if worker_environ.get(SLIME_EXPANDABLE_SEGMENTS_ENV) == "1":
        names.append(SLIME_EXPANDABLE_SEGMENTS_ENV)
    if not names:
        return
    settings = ", ".join(
        f"{name}={worker_environ[name]} in {'--train-env-vars' if name in args.train_env_vars else 'the environment'}"
        for name in names
    )
    fixes = [
        f"set {name} to 0" if name == SLIME_EXPANDABLE_SEGMENTS_ENV else f"remove expandable_segments from {name}"
        for name in names
    ]
    raise ValueError(
        "Slime offloads these training workers without a CPU copy of their parameter or gradient buffers "
        "(--colocate, --offload, --offload-train or advantage-estimator ppo), and they cannot use expandable "
        f"segments ({settings}): torch_memory_saver keeps their CPU copy per 20 MiB page, so a tensor that shares "
        "a page with a buffer can come back as zeros after the workers sleep, and the optimizer step writes the "
        f"zeros into the weights. To fix this, {' and '.join(fixes)}, or keep the workers on the GPU: remove "
        "--offload and --offload-train, give the rollout engines GPUs of their own instead of --colocate, and "
        "keep a ppo critic on the GPU with --use-critic and --no-offload-train"
    )


def configure_critic_args_hook(args: SlimeArguments) -> None:
    """Install Reef's critic argument hook through Slime's public hook, after a user's own hook.

    ``finalize_reef_slime_args`` installs the Megatron init hook.
    """
    if args.loss_family is None:
        return
    critic_hook = args.custom_critic_args_hook_path
    if critic_hook and critic_hook != CRITIC_ARGS_HOOK_PATH:
        args.reef_chained_critic_args_hook_path = critic_hook
    args.custom_critic_args_hook_path = CRITIC_ARGS_HOOK_PATH


def configure_rollout_runtime(args: SlimeArguments) -> None:
    """Declare Reef's per-sample columns through Slime's payload hook."""
    configured = tuple(args.custom_rollout_data_keys or ())
    args.custom_rollout_data_keys = tuple(dict.fromkeys((*configured, *REEF_ROLLOUT_DATA_KEYS)))


def written_options(args: SlimeArguments, arguments: Sequence[str], names: Iterable[str]) -> set[str]:
    """The arguments among ``names`` that the deployment writes.

    They are in ``arguments`` or in Slime's ``--custom-config-path`` file. The parsed values do not show them: Slime
    gives each option a value, which can equal a written one. ``null`` in the file is a written value too.
    """
    in_file: set[str] = set()
    if args.custom_config_path:
        import yaml

        in_file = set(yaml.safe_load(Path(args.custom_config_path).read_text(encoding="utf-8")) or {})
    return {
        name
        for name in names
        if name in in_file or option_values(arguments, f"--{name.replace('_', '-')}") is not None
    }


def written_host_cache_options(args: SlimeArguments, arguments: Sequence[str]) -> set[str]:
    """The options of the KV cache in host memory that the deployment writes, as SGLang ``ServerArgs`` names."""
    names = (f"sglang_{name}" for name in ("enable_hierarchical_cache", *HOST_CACHE_SIZES))
    return {name.removeprefix("sglang_") for name in written_options(args, arguments, names)}


def keep_trials_on_engines(args: SlimeArguments, arguments: Sequence[str]) -> None:
    """Let the router keep each trial of a task job on one engine, unless the deployment places the calls itself.

    An engine keeps the KV cache of the conversations that it served. Slime's default policy sends a call to the engine
    that got the longest part of its prompt. All trials of a job start with the same system prompt, so one engine gets
    most new trials until it has 10 calls more than another. Calls then move, and their new engine computes the whole
    conversation again. The ``manual`` policy sends all calls with one ``X-SMG-Routing-Key`` to one engine, and with
    ``min_group`` a new key goes to the engine that answers the fewest keys at that moment.

    Only the calls of ``TrialEngineChat`` have that key. The policy sends calls without it to random engines, so a job
    that samples a prompt dataset keeps Slime's default. Groups of ``sglang_config``, prefill servers and external
    engines keep it too: they choose between engines of different kinds.
    """
    if (
        not args.rollout_num_gpus
        or args.rollout_num_gpus <= args.rollout_num_gpus_per_engine
        or args.sglang_config is not None
        or args.prefill_num_servers is not None
        or args.rollout_external
        or written_options(args, arguments, ROUTER_PLACEMENT_OPTIONS)
    ):
        return
    args.router_policy = "manual"
    args.router_assignment_mode = "min_group"


def share_host_cache_memory(args: SlimeArguments, arguments: Sequence[str]) -> None:
    """Divide a node's memory among the rollout engines that keep KV there, when the deployment gives no size.

    Each group of ``sglang_config`` can turn that cache on for itself, and the share does nothing for engines without it.

    The deployment writes a size in ``arguments`` or in Slime's ``--custom-config-path`` file.
    With ``reef_optional_host_cache`` the engines keep KV there by default. ``reef_optional_host_cache`` then stays true
    only where this default applies: not with an option that excludes it, nor for engines or trainers that move their
    own state to host memory, nor with ``sglang_config``, whose groups can hold any option.
    """
    written = written_host_cache_options(args, arguments)
    if args.reef_optional_host_cache:
        options = {
            name.removeprefix("sglang_"): value for name, value in vars(args).items() if name.startswith("sglang_")
        }
        for name in {"enable_hierarchical_cache", *HOST_CACHE_SIZES} - written:
            options.pop(name, None)
        args.reef_optional_host_cache = (
            bool(args.rollout_num_gpus)
            and not (args.colocate or args.offload_rollout or args.offload_train)
            and args.sglang_config is None
            and not args.rollout_external
            and host_cache_by_default(options)
        )
        if args.reef_optional_host_cache:
            args.sglang_enable_hierarchical_cache = True
    total = DEFAULT_HOST_CACHE_FRACTION if args.reef_optional_host_cache else HOST_CACHE_FRACTION
    if args.rollout_num_gpus and all(
        getattr(args, f"sglang_{name}") is None for name in written & {*HOST_CACHE_SIZES}
    ):
        # The groups of ``sglang_config`` can have engines of any size, and one fraction holds for all of them.
        smallest = args.rollout_num_gpus_per_engine if args.sglang_config is None else 1
        args.sglang_hicache_host_memory_fraction = host_cache_fraction(
            smallest, host_gpu_count(args.num_gpus_per_node), total
        )


def validate_advantage_computation(args: SlimeArguments, spec: SlimeAlgorithm | None) -> None:
    """Reef supplies training signals externally, with spec-declared exceptions.

    A loss family that keeps Slime's advantage pass declares
    ``allows_slime_advantage_computation``. Without a resolved family, any
    built-in family that allows it is accepted.
    """
    if not args.compute_advantages_and_returns:
        return
    if spec is not None:
        if spec.allows_slime_advantage_computation:
            return
    else:
        if any(resolve_loss_family(name).allows_slime_advantage_computation for name in BUILTIN_LOSS_FAMILIES):
            return
    raise ValueError(
        "Reef supplies training signals externally; set disable-compute-advantages-and-returns in the job's options"
    )


def prepare_checkpoint_storage(
    args: SlimeArguments,
    retention: RetentionSettings,
    *,
    check_capacity: bool = True,
    jobs_root: str | Path | None = None,
    reconcile: bool = False,
) -> CheckpointStorage:
    """Build the checkpoint store, refuse a storage that cannot hold the next checkpoint, and pin paths.

    Rewrites ``args.save_hf`` / ``args.save`` (and ``args.critic_save`` when a
    critic trains) to the storage's resolved absolute paths so the workers and
    the component agree on locations. A critic run without an explicit
    ``--critic-save`` gets ``<save>-critic`` so the critic's weights and
    optimizer survive restarts instead of cold-starting the value head.

    Without ``check_capacity`` the storage is not checked: a deployment that
    names no model has no checkpoint to estimate, and the driver of each job,
    whose arguments name the scenario's model, checks the storage.

    By default ``reconcile`` is false so preflight inspects capacity without
    publishing or deleting pending saves, staging directories, receipts, or
    tombstones while prior workers may still write. Callers that hold the
    driver lock after confirming prior worker release pass ``reconcile=True``
    (and ``jobs_root`` so reconciliation can discard an abandoned Case-2 or
    Case-3 save intent belonging to a terminal job instead of wedging later
    jobs).
    """
    critic_root = (args.critic_save or f"{args.save}-critic") if args.use_critic else None
    storage = CheckpointStorage(
        retention,
        hf_template=args.save_hf,
        megatron_root=args.save,
        critic_root=critic_root,
        source_hf=args.hf_checkpoint,
        source_megatron=args.load,
        lora=bool(args.megatron_lora_rank),
        critic_save_interval=args.critic_save_interval,
        saves_optimizer=not args.no_save_optim,
        jobs_root=jobs_root,
    )
    if check_capacity:
        storage_plan = storage.validate_capacity(active_rollouts=set(), reconcile=reconcile)
        if storage_plan["blocked"]:
            reasons = "; ".join(storage_plan["reasons"])
            raise RuntimeError(f"checkpoint storage preflight blocked Slime's start: {reasons}")
    args.save_hf, args.save = storage.hf_template, str(storage.megatron_root)
    if storage.critic_root is not None:
        args.critic_save = str(storage.critic_root)
    return storage
