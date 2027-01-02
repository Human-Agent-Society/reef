"""Slime training policy over a replaceable, ordered worker executor.

The group owns checkpoint semantics. Executors own worker
placement, launch, RPC and termination. Slime's rollout payloads and GPU
collectives remain owned by its backend, independently of control RPC.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.execution.executor.base import Executor, ExecutorLaunch
from reef.execution.executor.failure import ExecutorFailureListener
from reef.execution.lifecycle import release_after_failure
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.executors.config import slime_executor_class
from reef.train.slime_backend.reef_adapters.preflight import validate_update_weight_transport
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    MEGATRON_TRACKER,
    is_optimizer_state_loaded,
    latest_megatron_iteration,
)
from reef.train.slime_backend.reef_adapters.worker_hooks import configure_critic_objective

logger = logging.getLogger(__name__)


#: The wait for one worker call, in seconds, when the deployment sets no ``train_timeout_s``.
#: Worker startup (``init`` and ``parallel_layout``) always waits this long.
DEFAULT_TRAIN_TIMEOUT_S = 14_400


def merge_rank_metrics(per_rank: list[dict[str, Any]]) -> dict[str, Any]:
    """One metrics mapping from every rank's, in rank order; the lowest rank wins a shared key."""
    merged: dict[str, Any] = {}
    for metrics in reversed(per_rank):
        merged.update(metrics or {})
    return merged


class SlimeTrainGroup:
    """Training operations shared by actor and critic worker groups.

    Custom executors receive the Slime launch configuration in
    ``ExecutorLaunch.options`` and must provide workers with Slime's methods
    and rollout-data transport. Selecting a launcher does not reshard model
    state or change the configured parallel topology. ``world_size`` counts all worker ranks.
    """

    def __init__(
        self,
        args: SlimeArguments,
        num_nodes: int,
        num_gpus_per_node: int,
        pg: Any,
        num_gpus_per_actor: float = 1,
        role: str = "actor",
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        actor_cls: type | None = None,
        *,
        executor_backend: str | type[Executor] | None = None,
        train_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S,
    ) -> None:
        if num_nodes < 1 or num_gpus_per_node < 1:
            raise ValueError("training groups require positive node and GPU counts")
        self.train_timeout_s = train_timeout_s
        self.args = args
        self.role = role
        self._with_ref = with_ref
        self._with_opd_teacher = with_opd_teacher
        self.world_size = num_nodes * num_gpus_per_node
        backend = args.reef_executor_backend if executor_backend is None else executor_backend
        # Resolve before reserving or launching any workers.
        executor_class = slime_executor_class(backend)
        self._executor_launch = ExecutorLaunch(
            backend=executor_class,
            options={
                **args.reef_train_executor_options,
                "args": args,
                "num_nodes": num_nodes,
                "num_gpus_per_node": num_gpus_per_node,
                "pg": pg,
                "num_gpus_per_actor": num_gpus_per_actor,
                "role": role,
                "with_ref": with_ref,
                "with_opd_teacher": with_opd_teacher,
                "actor_cls": actor_cls,
            },
        )
        self._executor: Executor | None = None
        self._failure_listener: ExecutorFailureListener | None = None
        # The workers' parallel layout, which ``create`` reads from them.
        self.train_parallel_config: dict[str, Any] = {}

    @property
    def executor(self) -> Executor:
        if self._executor is None:
            raise RuntimeError("training workers are not running; call create() before executing work")
        return self._executor

    def create(self) -> list[Any] | None:
        """Start the workers and read their parallel layout into ``train_parallel_config``.

        Return each rank's start rollout, or ``None`` when the workers already
        run. Raise ``RuntimeError``, and release the workers, when the ranks
        report different start rollouts or layouts.
        """
        if self._executor is not None:
            return None
        executor = Executor.create(self._executor_launch)
        self._executor = executor
        try:
            if self._failure_listener is not None:
                executor.register_failure_listener(self._failure_listener)
            start_ids = executor.collective_rpc(
                "init",
                args=(self.args, self.role),
                kwargs={"with_ref": self._with_ref, "with_opd_teacher": self._with_opd_teacher},
                timeout=DEFAULT_TRAIN_TIMEOUT_S,
            )
            if len(start_ids) != self.world_size or len(set(start_ids)) != 1:
                raise RuntimeError(f"Slime workers disagree on start rollout id: {start_ids!r}")
            layouts = executor.collective_rpc("parallel_layout", timeout=DEFAULT_TRAIN_TIMEOUT_S)
            if not layouts or not isinstance(layouts[0], dict) or any(layout != layouts[0] for layout in layouts):
                raise RuntimeError(f"Slime workers disagree on training parallel config: {layouts!r}")
            self.train_parallel_config = layouts[0]
            return start_ids
        except BaseException as failure:
            release_after_failure(failure, self.release)
            raise

    def release(self) -> None:
        executor = self._executor
        if executor is not None:
            executor.shutdown()
            self._executor = None

    def register_failure_listener(self, listener: ExecutorFailureListener) -> None:
        """Observe current and replacement workers from the operations owner."""
        self._failure_listener = listener
        if self._executor is not None:
            self._executor.register_failure_listener(listener)

    def check_health(self) -> None:
        """Raise unless every worker answers within ``train_timeout_s``."""
        self.executor.check_health(timeout=self.train_timeout_s)

    def async_train(self, rollout_id, rollout_data_ref, external_data=None):
        # Validate before dispatch: one wrong-length critic result must not
        # launch only part of a collective and strand the other ranks.
        if isinstance(external_data, list) and len(external_data) != self.world_size:
            raise ValueError("critic results must contain one entry per training worker")
        return [
            self.executor.rpc(
                rank,
                "train",
                args=(rollout_id, rollout_data_ref),
                kwargs={"external_data": external_data[rank] if isinstance(external_data, list) else external_data},
                non_block=True,
            )
            for rank in range(self.world_size)
        ]

    def save_model(self, rollout_id, force_sync=False):
        return self.executor.collective_rpc(
            "save_model",
            args=(rollout_id,),
            kwargs={"force_sync": force_sync},
            timeout=self.train_timeout_s,
        )

    def export_hf(self, rollout_id: int) -> list[Any]:
        """Export the actor's already-loaded weights to Hugging Face format without re-saving Megatron state."""
        return self.executor.collective_rpc(
            "export_hf",
            args=(rollout_id,),
            timeout=self.train_timeout_s,
        )

    def export_version(self, rollout_id: int) -> None:
        """Export the trained weights durably before ``save_training_state`` writes the same rollout."""
        self.executor.collective_rpc("export_version", args=(rollout_id,), timeout=self.train_timeout_s)

    def save_training_state(self, rollout_id: int) -> None:
        """Write the durable Megatron checkpoint of a rollout that ``export_version`` exported."""
        self.executor.collective_rpc("save_training_state", args=(rollout_id,), timeout=self.train_timeout_s)

    def set_rollout_manager(self, rollout_manager: Any) -> None:
        """Hand every worker the Ray handle of the component's rollout manager, whose engines ``update_weights`` loads."""
        self.executor.collective_rpc("set_rollout_manager", args=(rollout_manager,), timeout=self.train_timeout_s)

    def update_weights(self) -> None:
        """Load the actor's current weights into the rollout manager's engines, with Slime's own weight transfer."""
        self.executor.collective_rpc("update_weights", timeout=self.train_timeout_s)

    def async_pop_metrics(self):
        """Drain every rank's metrics, in rank order.

        Slime logs a train step (loss, grad norm, learning rate) on the last
        pipeline stage, which is not rank 0 under pipeline parallelism.
        """
        return self.executor.collective_rpc("pop_metrics", non_block=True)


def role_scheduler_override_disabled(megatron_config_path: str | Path, role: str) -> bool:
    """Return whether ``role`` explicitly sets ``override_opt_param_scheduler: false`` in ``megatron_config_path``."""
    import yaml

    raw_config = yaml.safe_load(Path(megatron_config_path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw_config, Mapping):
        return False
    megatron_entries = raw_config.get("megatron")
    if not isinstance(megatron_entries, list):
        return False
    role_entries = [entry for entry in megatron_entries if isinstance(entry, Mapping) and entry.get("role") == role]
    if len(role_entries) != 1:
        return False
    role_entry = role_entries[0]
    overrides = role_entry.get("overrides") or role_entry.get("args") or {}
    return isinstance(overrides, Mapping) and overrides.get("override_opt_param_scheduler") is False


def role_arguments(args: SlimeArguments, role: str) -> SlimeArguments:
    """The arguments of the ``role`` workers, ``actor`` or ``critic``: ``args`` with the overrides that the file of
    ``--megatron-config-path`` gives the role, or ``args`` itself without the file. Each call reads the file,
    preserves an explicit role-level ``override_opt_param_scheduler: false`` opt-out, and checks actor weight-sync
    overrides: ``delta`` with ``disk`` is allowed, while ``full`` with ``disk`` and unsupported transports are
    refused."""
    if args.megatron_config_path is None:
        return args
    from slime.utils.arguments import parse_megatron_role_args

    role_args = SlimeArguments(**vars(parse_megatron_role_args(args, args.megatron_config_path, role=role)))
    if role_scheduler_override_disabled(args.megatron_config_path, role):
        role_args.reef_override_opt_param_scheduler_disabled = True
    if role == "actor":
        validate_update_weight_transport(role_args, source="the actor overrides of --megatron-config-path")
    return role_args


def resolve_default_scheduler_override(
    role_args: SlimeArguments, *, base_args: SlimeArguments | None = None
) -> SlimeArguments:
    """Apply the deferred automatic ``override_opt_param_scheduler`` default to ``role_args``.

    Leaves ``role_args`` untouched unless ``reef_auto_override_opt_param_scheduler`` is set, the role loads
    optimizer state without ``finetune``, and neither ``use_checkpoint_opt_param_scheduler`` nor the explicit
    opt-out ``reef_override_opt_param_scheduler_disabled`` is enabled. When ``role_args`` is ``base_args``,
    mutates a shallow copy so sibling roles derive from the unmodified base namespace.
    """
    if (
        not getattr(role_args, "reef_auto_override_opt_param_scheduler", False)
        or getattr(role_args, "no_load_optim", False)
        or getattr(role_args, "finetune", False)
        or getattr(role_args, "use_checkpoint_opt_param_scheduler", False)
        or getattr(role_args, "reef_override_opt_param_scheduler_disabled", False)
    ):
        return role_args
    resolved = copy.copy(role_args) if base_args is not None and role_args is base_args else role_args
    resolved.override_opt_param_scheduler = True
    return resolved


def prepare_critic_args(args: SlimeArguments) -> SlimeArguments:
    """Derive a critic namespace and apply Reef's role-specific policy."""
    if args.megatron_config_path is not None:
        critic_args = role_arguments(args, "critic")
    else:
        critic_args = copy.deepcopy(args)
        critic_args.disable_param_buffers_cpu_backup = False

    configure_critic_objective(critic_args)
    # A critic's last stage holds a value head, not an output embedding. With tied embeddings, Megatron would add the
    # gradients of the head and of the first stage's embedding, whose shapes differ, and the job would hang.
    critic_args.untie_embeddings_and_output_weights = True
    # The value model may train faster than the policy (SAO uses 5e-6 against
    # a 1e-6 policy lr); --critic-lr scopes that to the critic role without
    # the --megatron-config-path role surgery.
    critic_lr = critic_args.critic_lr
    if critic_lr is not None:
        critic_args.lr = float(critic_lr)
    # A LoRA actor gets a LoRA critic: the value model keeps the same frozen
    # base with its own adapters and a trainable value head (Slime swaps the
    # head in after Reef's provider wraps the model), so a critic the size of
    # the policy fits beside it. Without LoRA the critic trains every
    # parameter through the user's own provider, as before.
    if not critic_args.megatron_lora_rank:
        # Imported here: slime_arguments loads the Megatron LoRA stack, which the
        # component's import chain must not pull in (test_dependency_boundaries).
        from reef.train.slime_backend.reef_adapters.slime_arguments import REEF_MODEL_PROVIDER_PATH

        critic_args.megatron_lora_alpha = None
        critic_args.megatron_lora_target_modules = None
        if critic_args.custom_model_provider_path == REEF_MODEL_PROVIDER_PATH:
            critic_args.custom_model_provider_path = critic_args.reef_chained_model_provider_path
    apply_critic_checkpoint_roots(critic_args)
    return resolve_default_scheduler_override(critic_args)


def apply_critic_checkpoint_roots(critic_args: SlimeArguments) -> None:
    critic_save = critic_args.critic_save
    if not critic_save:
        return
    critic_args.save = critic_save
    critic_init = critic_args.critic_init
    critic_rollout_id = latest_megatron_iteration(Path(critic_save).expanduser())
    if critic_rollout_id is not None:
        load, reason = critic_save, "resumes from its own checkpoint root"
        # As for the actor (check_start_checkpoint): the job's choice and the checkpoint's record decide.
        is_loaded = is_optimizer_state_loaded(
            Path(critic_save).expanduser(), critic_rollout_id, critic_args.reef_load_optimizer_state
        )
        critic_args.reef_auto_override_opt_param_scheduler = is_loaded and not getattr(
            critic_args, "reef_override_opt_param_scheduler_disabled", False
        )
        if not is_loaded:
            logger.warning(
                "the critic loads rollout %d's checkpoint without its optimizer state: it rebuilds the fp32 master "
                "weights from the bf16 weights and starts Adam again",
                critic_rollout_id,
            )
    elif critic_init and (Path(critic_init).expanduser() / MEGATRON_TRACKER).is_file():
        # A value model trained on earlier rollouts: its weights and optimizer
        # come from --critic-init once, and every later start resumes from
        # what this run has saved since. The learning-rate schedule is this
        # run's, not the checkpoint's: the earlier run may have used another
        # batch size, and Megatron otherwise refuses a schedule whose total
        # iteration count differs.
        is_disabled = getattr(critic_args, "reef_override_opt_param_scheduler_disabled", False)
        critic_args.reef_auto_override_opt_param_scheduler = not is_disabled
        if not is_disabled and not getattr(critic_args, "use_checkpoint_opt_param_scheduler", False):
            critic_args.override_opt_param_scheduler = True
        load, reason = critic_init, "starts from the checkpoint in --critic-init"
        is_loaded = critic_args.reef_load_optimizer_state is not False
    else:
        if critic_init:
            raise ValueError(
                f"critic-init {critic_init!r} has no latest_checkpointed_iteration.txt; "
                "provide a checkpoint root or omit critic-init for a fresh critic"
            )
        logger.info(
            "critic checkpoint root %s has no checkpoint yet; using the inherited load fallback",
            critic_save,
        )
        return
    critic_args.load = load
    critic_args.reef_start_export = None
    critic_args.no_load_optim = not is_loaded
    critic_args.no_load_rng = False
    critic_args.finetune = False
    critic_args.ckpt_step = None
    resolve_default_scheduler_override(critic_args)
    logger.info("critic %s %s", reason, load)


def create_train_groups(
    args: SlimeArguments,
    placement_groups: Mapping[str, Any],
    *,
    actor_cls: type,
    train_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S,
) -> tuple[SlimeTrainGroup, SlimeTrainGroup | None]:
    """Start the actor group, and the critic group when ``args.use_critic``, on their placement groups.

    ``placement_groups`` maps ``actor`` (and ``critic``) to Ray placement
    groups. Every worker must report the same start rollout, which becomes
    ``args.start_rollout_id`` when that is unset. A failure releases every
    started group.
    """
    actor_args = resolve_default_scheduler_override(role_arguments(args, "actor"), base_args=args)
    actor_group = SlimeTrainGroup(
        args=actor_args,
        num_nodes=args.actor_num_nodes,
        num_gpus_per_node=args.actor_num_gpus_per_node,
        pg=placement_groups["actor"],
        num_gpus_per_actor=0.4,
        with_ref=actor_args.kl_coef != 0 or actor_args.use_kl_loss,
        with_opd_teacher=actor_args.use_opd and actor_args.opd_type == "megatron",
        actor_cls=actor_cls,
        train_timeout_s=train_timeout_s,
    )
    actor_start_rollout_ids = actor_group.create()

    critic_group = None
    try:
        start_rollout_ids = actor_start_rollout_ids
        if args.use_critic:
            critic_args = prepare_critic_args(args)
            critic_group = SlimeTrainGroup(
                args=critic_args,
                num_nodes=args.critic_num_nodes,
                num_gpus_per_node=args.critic_num_gpus_per_node,
                pg=placement_groups["critic"],
                num_gpus_per_actor=0.4,
                role="critic",
                actor_cls=actor_cls,
                train_timeout_s=train_timeout_s,
            )
            start_rollout_ids = critic_group.create()

        if not start_rollout_ids or len(set(start_rollout_ids)) != 1:
            raise RuntimeError(f"Slime workers disagree on start rollout id: {start_rollout_ids!r}")
        if args.start_rollout_id is None:
            args.start_rollout_id = start_rollout_ids[0]
        return actor_group, critic_group
    except BaseException as failure:
        release_after_failure(failure, *(group.release for group in (critic_group, actor_group) if group is not None))
        raise


__all__ = [
    "SlimeTrainGroup",
    "create_train_groups",
    "merge_rank_metrics",
    "prepare_critic_args",
    "resolve_default_scheduler_override",
    "role_arguments",
]
