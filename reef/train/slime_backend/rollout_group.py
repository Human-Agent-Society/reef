"""Slime's own rollout group: the SGLang engines of Slime's serving session, for the component's rollout jobs.

The engines belong to the training component, not to Reef's serving: they answer only the rollouts of a dataset job
or a task job (``reef.train.slime_backend.rollouts``), at the weights that the job trains. Slime starts, syncs
and offloads them as in its own training loop. With ``--colocate`` they share the training GPUs, and Slime moves
the GPU memory between the engines and the training workers; otherwise they run on GPUs of their own.

Slime's ``ServingCluster`` owns the engines, their router and the GPUs of the job's placement. It is a detached
Ray actor, named after the save root, so it outlives the job's driver: the next job's driver attaches to it and
finds the engines started. The component disposes it when it closes (``dispose_serving``). The session's actors
run under a process lease of their own (``SERVING_FILE``), so a driver's process cleanup leaves them running.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import ray

from reef.core.closing import CloseErrors
from reef.execution.executor.placement import GpuBundles
from reef.execution.executor.process_guard import DEPLOYMENT_ENV
from reef.storage.durable_files import read_json, write_json
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.native import (
    DATASET_SOURCE_PATH,
    SLIME_DEFAULT_SOURCE_PATH,
    SLIME_SYNC_ROLLOUT_PATH,
    TASK_ASYNC_ROLLOUT_PATH,
)
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.train_groups import SlimeTrainGroup

#: The variable that loads Reef's SGLang plugin into an engine (``reef.inference.engines.sglang.plugin``). The image's
#: SGLang takes a weight update only inside a session that Slime does not open; the plugin opens it.
SGLANG_PLUGIN_ENV = "SGLANG_REEF_PLUGIN"


#: The component's Slime serving session, in its save root: ``session``, the name of Slime's serving actors,
#: ``lease``, the process lease (``reef.execution.executor.process_guard``) that they and their engines run under,
#: ``config_digest``, the digest of Slime's retained rollout configuration for the session's canonical arguments,
#: and optionally ``needs_dispose`` when an interrupted colocated driver left the engines needing disposal.
SERVING_FILE = "reef-serving.json"

#: Maximum seconds to wait for ``ServingCluster.detach_training`` when closing after an interrupted rollout call.
#: Bounded so cleanup finishes well inside ``DRIVER_STOP_TIMEOUT_S`` (60 s).
INTERRUPTED_DETACH_TIMEOUT_S = 15.0

#: Slime's built-in queue data source for ``straw`` transport.
SLIME_QUEUE_SOURCE_PATH = "slime.data.queue_data_source.QueueDataSource"
#: Slime's built-in asynchronous rollout function, sibling to ``SLIME_SYNC_ROLLOUT_PATH``.
SLIME_ASYNC_ROLLOUT_PATH = (
    f"{SLIME_SYNC_ROLLOUT_PATH.rsplit('.', 2)[0]}.fully_async_rollout.generate_rollout_fully_async"
)
#: Data source paths built into Slime or Reef that do not pass arbitrary training fields to user hooks.
DEFAULT_DATA_SOURCE_PATHS = frozenset({None, SLIME_DEFAULT_SOURCE_PATH, SLIME_QUEUE_SOURCE_PATH, DATASET_SOURCE_PATH})
#: Rollout and evaluation function paths built into Slime or Reef.
DEFAULT_ROLLOUT_FUNCTION_PATHS = frozenset(
    {None, SLIME_SYNC_ROLLOUT_PATH, SLIME_ASYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH}
)
#: Slime rollout-manager hook flags whose callables receive ``args`` directly.
#: When any of these (or a non-default data source, rollout/eval function, or per-dataset eval hook) is set,
#: ``serving_session_args`` keeps the full namespace so custom hooks can read training fields such as
#: ``loss_type``, ``gamma``, or ``lr`` and ``serving_config_digest`` restarts the session if they change.
ROLLOUT_MANAGER_HOOK_ARGS = (
    "custom_rm_path",
    "eval_custom_rm_path",
    "custom_reward_post_process_path",
    "custom_convert_samples_to_train_data_path",
    "custom_generate_function_path",
    "rollout_sample_hook_path",
    "rollout_sample_filter_path",
    "rollout_all_samples_process_path",
    "dynamic_sampling_filter_path",
    "buffer_filter_path",
    "custom_rollout_log_function_path",
    "custom_eval_rollout_log_function_path",
)

#: Training-only argument names removed before handing arguments to Slime's serving owner and rollout manager
#: when no custom rollout-manager hook is configured. None of these fields are read by ``ServingCluster``,
#: ``RolloutManager``, ``BatchBuilder``, ``ReefDatasetSource``, SGLang deployment/rollout, or Reef's task rollout
#: generator.
TRAINING_ONLY_SERVING_ARGS = frozenset(
    {
        # Optimizer, schedule, and regularization.
        "num_steps_per_rollout",
        "optimizer",
        "lr",
        "min_lr",
        "lr_decay_style",
        "lr_decay_iters",
        "lr_warmup_iters",
        "lr_warmup_fraction",
        "lr_warmup_init",
        "override_opt_param_scheduler",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
        "weight_decay",
        "start_weight_decay",
        "end_weight_decay",
        "clip_grad",
        "attention_dropout",
        "hidden_dropout",
        "decoupled_lr",
        # Loss, objective, and critic trainer controls.
        "loss_type",
        "loss_family",
        "loss_family_ref",
        "pg_loss_type",
        "eps_clip",
        "eps_clip_high",
        "eps_clip_c",
        "kl_coef",
        "use_kl_loss",
        "kl_loss_coef",
        "kl_loss_type",
        "entropy_coef",
        "gamma",
        "lambd",
        "use_tis",
        "tis_clip",
        "tis_clip_low",
        "compute_advantages_and_returns",
        "calculate_per_token_loss",
        "score_centering",
        "score_centering_min_tail_mass",
        "critic_lr",
        "critic_steps_per_actor",
        "num_critic_only_steps",
        "critic_save",
        "critic_init",
        "critic_save_interval",
        # Worker-side hooks and wire metadata.
        "custom_loss_function_path",
        "custom_pg_loss_function_path",
        "custom_advantage_function_path",
        "custom_megatron_before_log_prob_hook_path",
        "custom_megatron_init_path",
        "custom_critic_args_hook_path",
        "custom_model_provider_path",
        "custom_rollout_data_keys",
        # Worker-side LoRA, backup, checkpoint, and reference model settings.
        "megatron_lora_rank",
        "megatron_lora_alpha",
        "megatron_lora_dropout",
        "megatron_lora_target_modules",
        "disable_grad_buffers_cpu_backup",
        "disable_param_buffers_cpu_backup",
        "no_save_optim",
        "no_save_rng",
        "keep_old_actor",
        "ref_update_interval",
        "ref_load",
        "moe_router_enable_expert_bias",
    }
)


@contextmanager
def serving_lease(lease: str) -> Iterator[None]:
    """Give the Ray actors that Slime creates meanwhile ``lease``, instead of the driver's process lease.

    Slime creates its serving owner and rollout manager with its default Ray environment, and the engines and
    routers they start inherit theirs; the training workers, which Slime creates later with the same defaults,
    keep the driver's lease, which the driver retires when it exits.
    """
    from slime.ray import utils

    utils.RAY_DEFAULT_ENV_VARS[DEPLOYMENT_ENV] = lease
    try:
        yield
    finally:
        utils.RAY_DEFAULT_ENV_VARS.pop(DEPLOYMENT_ENV)


def has_custom_rollout_hook(values: Mapping[str, object]) -> bool:
    """Whether ``values`` configures a custom Slime rollout-manager hook that receives ``args``."""
    if any(values.get(name) for name in ROLLOUT_MANAGER_HOOK_ARGS):
        return True
    if values.get("data_source_path") not in DEFAULT_DATA_SOURCE_PATHS:
        return True
    if values.get("rollout_function_path") not in DEFAULT_ROLLOUT_FUNCTION_PATHS:
        return True
    if values.get("eval_function_path") not in DEFAULT_ROLLOUT_FUNCTION_PATHS:
        return True
    eval_datasets = values.get("eval_datasets")
    if isinstance(eval_datasets, list | tuple):
        for dataset in eval_datasets:
            if isinstance(dataset, Mapping):
                if dataset.get("custom_rm_path") or dataset.get("custom_generate_function_path"):
                    return True
            elif getattr(dataset, "custom_rm_path", None) or getattr(dataset, "custom_generate_function_path", None):
                return True
    return False


def serving_session_args(
    args: SlimeArguments, *, is_rollout: bool, family: SlimeAlgorithm | None = None
) -> SlimeArguments:
    """Return a copy of ``args`` stripped of training-only fields for Slime's serving session.

    Removes fields in ``TRAINING_ONLY_SERVING_ARGS``, attributes starting with ``reef_``, and ``family``'s own
    settings attributes so training-only changes reuse the running ``ServingCluster`` without failing Slime's
    ``validate_attachment`` check. Rollout, engine, router, and batch-building fields stay intact so genuine
    rollout changes recycle the session via ``serving_config_digest``.

    When any custom rollout-manager hook is configured (``has_custom_rollout_hook``), all fields are kept so user
    hooks can read training fields such as ``loss_type``, ``gamma``, or ``lr`` and restart cleanly when those
    fields change.

    For non-rollout jobs (``is_rollout=False``) attaching only to share GPU placements, Slime's unset or default
    ``data_source_path`` is normalized to ``DATASET_SOURCE_PATH`` so a trajectory job can reuse a session started
    by a dataset or task job.
    """
    serving_args = copy.deepcopy(args)
    values = vars(serving_args)
    if not is_rollout and values.get("data_source_path") in (None, SLIME_DEFAULT_SOURCE_PATH):
        serving_args.data_source_path = DATASET_SOURCE_PATH
    if has_custom_rollout_hook(values):
        return serving_args
    removed = set(TRAINING_ONLY_SERVING_ARGS)
    if family is not None:
        removed.update(family.settings_attributes().values())
    for name in list(values):
        if name in removed or name.startswith("reef_"):
            values.pop(name, None)
    return serving_args


def serving_config_digest(args: SlimeArguments) -> str:
    """Return a SHA-256 hex digest of Slime's ``retained_rollout_configuration`` for ``args``."""
    from slime.ray.training_recovery import retained_rollout_configuration

    encoded = json.dumps(retained_rollout_configuration(args), sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def serving_session(args: SlimeArguments) -> str:
    """The name of the Slime serving session that a driver with ``args`` creates or attaches to."""
    from slime.ray.training_recovery import training_session_name

    return training_session_name(args)


def serving_exists(session: str) -> bool:
    """Whether Slime's serving owner of ``session`` runs on the connected Ray cluster."""
    from slime.ray.training_recovery import RECOVERY_NAMESPACE

    try:
        ray.get_actor(f"{session}:serving", namespace=RECOVERY_NAMESPACE)
    except ValueError:
        return False
    return True


def dispose_serving(session: str, timeout_s: float) -> None:
    """Stop the rollout manager and the serving owner of ``session``: its engines, routers and GPUs.

    If stopping the rollout manager fails, it is still killed and the serving owner is still stopped and killed
    before the first error is raised.
    """
    from slime.ray.training_recovery import RECOVERY_NAMESPACE

    errors = CloseErrors()
    # The manager first: it borrows the engines that the serving owner holds.
    for name in (session, f"{session}:serving"):
        try:
            actor = ray.get_actor(name, namespace=RECOVERY_NAMESPACE)
        except ValueError:
            continue

        def stop_actor(target=actor) -> object:
            return ray.get(target.dispose.remote(timeout_s), timeout=timeout_s)

        try:
            if not errors.attempt(stop_actor) and not isinstance(errors.errors[-1], Exception):
                errors.raise_first()
        finally:
            errors.attempt(ray.kill, actor, no_restart=True)
    errors.raise_first()


class SlimeRolloutGroup:
    """The rollout engines of one Slime training component, behind Slime's ``RolloutManager``.

    Values: ``startup`` is Slime's ``RolloutStartup`` of this driver: the Ray handles of the manager and the serving
    owner, the serving session's placements and the arguments with the router's address. ``colocated`` is True when
    the engines share the training GPUs, so they hold GPU memory only between ``sync`` and ``release``.
    ``router_url`` is the non-empty base URL of the engines' router.
    Purpose: ``start`` creates or attaches to the component's serving session; the component syncs the engines
    to the actor's weights before each rollout and releases them before it trains, and ``close`` detaches the
    driver, leaving the engines to the next job.
    """

    def __init__(
        self,
        startup: Any,
        *,
        colocated: bool,
        router_url: str,
        serving_file: Path | None = None,
        lease: str | None = None,
    ) -> None:
        if not router_url:
            raise ValueError("SlimeRolloutGroup.router_url must be non-empty")
        self.startup = startup
        self.manager = startup.manager
        self.colocated = colocated
        self.router_url = router_url
        self.serving_file = serving_file
        self.lease = lease
        self.generation_interrupted = False

    @classmethod
    def start(cls, args: SlimeArguments, lease: str, *, serving_file: Path | None = None) -> SlimeRolloutGroup:
        """Create or attach to the serving session of ``args``, whose actors run under ``lease``.

        A new session places the GPUs and starts the engines; colocated engines start offloaded.
        ``serving_file``, when given, lets an interrupted colocated close mark the session for disposal.
        """
        from slime.ray.placement_group import create_rollout_manager

        with serving_lease(lease):
            startup = create_rollout_manager(args)
        router = f"http://{startup.args.sglang_router_ip}:{startup.args.sglang_router_port}"
        return cls(
            startup,
            colocated=bool(args.colocate),
            router_url=router,
            serving_file=serving_file,
            lease=lease,
        )

    @property
    def placements(self) -> dict[str, GpuBundles | None]:
        """The serving session's GPUs, by role (``actor``, ``critic``, ``rollout``), which the workers train on."""
        return {role: None if value is None else GpuBundles(*value) for role, value in self.startup.placements.items()}

    def check_health(self, timeout_s: float) -> None:
        """Raise unless the session's rollout manager and serving owner both answer within ``timeout_s`` seconds.

        The check uses the handles of the two actors that this driver attached to, so a later session of the same name
        does not pass. ``RuntimeError``: the startup holds no serving owner, as with external engines.
        """
        owner = self.startup.serving
        if owner is None:
            raise RuntimeError("Slime's rollout startup holds no serving owner, so Reef cannot check its session")
        ray.get([actor.__ray_ready__.remote() for actor in (self.manager, owner)], timeout=timeout_s)

    def sync(self, actor_group: SlimeTrainGroup) -> None:
        """Load the actor's weights into the engines, which then hold GPU memory and serve."""
        if self.colocated:
            ray.get(self.manager.onload_weights.remote())
        actor_group.update_weights()
        if self.colocated:
            ray.get(self.manager.onload_kv.remote())

    def weight_version(self) -> int | None:
        """The version of the weights that every engine holds, one more after each ``sync``; None without engines."""
        return ray.get(self.manager.get_weight_version.remote())

    def release(self) -> None:
        """Free the colocated engines' GPU memory for training; engines on their own GPUs keep it."""
        if self.colocated:
            ray.get(self.manager.offload.remote())

    def rollouts_per_epoch(self) -> int:
        """The rollouts of one pass over the data source's dataset, in ``--rollout-batch-size`` prompts."""
        return int(ray.get(self.manager.get_num_rollout_per_epoch.remote()))

    def generate(self, rollout_id: int) -> Any:
        """Generate and reward rollout ``rollout_id`` with Slime's rollout function: its training data per DP rank."""
        return ray.get(self.manager.generate.remote(rollout_id))

    def mark_generation_interrupted(self) -> None:
        """Record that a signal interrupted a rollout call while the manager actor may still be running it."""
        self.generation_interrupted = True

    def close(self) -> None:
        """Detach this driver from the session: the engines, their router and the GPUs stay for the next job.

        When a signal interrupted ``sync`` or ``generate``, skip waiting for the busy manager, terminate it
        immediately, and detach from the serving owner with a timeout bounded by ``INTERRUPTED_DETACH_TIMEOUT_S``.
        For colocated engines, mark ``serving_file`` with ``needs_dispose`` so the next job disposes the session
        before reusing its GPUs.
        """
        if not self.generation_interrupted:
            self.startup.close(failed=True)
            return
        errors = CloseErrors()
        serving_file = self.serving_file
        if self.colocated and serving_file is not None:

            def mark_needs_dispose(path: Path = serving_file) -> None:
                record = read_json(path)
                if record is not None and (self.lease is None or record.get("lease") == self.lease):
                    write_json(path, {**record, "needs_dispose": True})

            errors.attempt(mark_needs_dispose)
        if self.manager is not None:
            kill_errors = CloseErrors()
            if not kill_errors.attempt(ray.kill, self.manager, no_restart=True):
                if not isinstance(kill_errors.errors[0], Exception):
                    kill_errors.raise_first()
                kill_errors.log()
        self.manager = None
        self.startup.manager = None
        startup_args = getattr(self.startup, "args", None)
        if startup_args is not None:
            configured = getattr(startup_args, "rollout_cleanup_timeout", INTERRUPTED_DETACH_TIMEOUT_S)
            if isinstance(configured, int | float) and not isinstance(configured, bool):
                startup_args.rollout_cleanup_timeout = min(float(configured), INTERRUPTED_DETACH_TIMEOUT_S)
            else:
                startup_args.rollout_cleanup_timeout = INTERRUPTED_DETACH_TIMEOUT_S
        errors.attempt(self.startup.close, failed=True)
        errors.raise_first()
