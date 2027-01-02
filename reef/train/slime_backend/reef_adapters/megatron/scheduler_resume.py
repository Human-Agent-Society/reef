"""Restore scheduler progress and align optimizer param groups after Megatron loads a checkpoint."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from reef.storage.durable_files import mkdir_durable, write_text
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import pending_scheduler_path, saved_progress

#: Schedule-bound keys included in Megatron's ``param_group_identifier_keys``.
OPTIMIZER_BOUND_KEYS = ("max_lr", "min_lr", "start_wd", "end_wd")
#: Runtime per-group optimizer hyperparameters that should reflect the resuming job's arguments.
OPTIMIZER_HYPERPARAM_KEYS = ("lr", "betas", "eps", "weight_decay")


def param_group_identifier_value(group: Mapping[str, object], key: str) -> object:
    """Return Megatron's identifier value for ``key``, honoring ``pre_`` aliases and missing-as-None."""
    if key in group:
        return group[key]
    pre_key = f"pre_{key}"
    if pre_key in group:
        return group[pre_key]
    return None


def align_saved_optimizer_param_groups(
    saved_groups: Sequence[Mapping[str, object]],
    current_groups: Sequence[Mapping[str, object]],
    identifier_keys: Sequence[str],
) -> list[dict[str, object]]:
    """Return copies of ``saved_groups`` updated with runtime bounds and Adam hyperparameters.

    Megatron's ``DistributedOptimizer.load_state_dict`` and
    ``MegatronOptimizer._filter_and_reorder_param_groups`` match saved groups to
    current groups using ``param_group_identifier_keys`` (which include
    ``max_lr``, ``min_lr``, ``start_wd``, and ``end_wd``), and then overwrite
    ``betas``, ``eps``, and ``weight_decay`` from the saved group dicts.

    Groups are paired first by unique full identifier tuple, and any remaining
    unmatched groups are paired by unique structural identifier tuple (all keys
    except ``OPTIMIZER_BOUND_KEYS``). Ambiguous structural matches are left
    untouched so Megatron reports the mismatch rather than pairing the wrong
    group.
    """
    structural_keys = tuple(key for key in identifier_keys if key not in OPTIMIZER_BOUND_KEYS)

    def full_key(group: Mapping[str, object]) -> tuple[object, ...]:
        return tuple(param_group_identifier_value(group, key) for key in identifier_keys)

    def structural_key(group: Mapping[str, object]) -> tuple[object, ...]:
        return tuple(param_group_identifier_value(group, key) for key in structural_keys)

    def index_by_key(
        groups: Sequence[Mapping[str, object]],
        indices: Sequence[int],
        key_fn: Callable[[Mapping[str, object]], tuple[object, ...]],
    ) -> dict[tuple[object, ...], list[int]]:
        indexed: dict[tuple[object, ...], list[int]] = {}
        for index in indices:
            indexed.setdefault(key_fn(groups[index]), []).append(index)
        return indexed

    all_saved = list(range(len(saved_groups)))
    all_current = list(range(len(current_groups)))
    pairs: dict[int, int] = {}

    for key_fn in (full_key, structural_key):
        matched_current = set(pairs.values())
        unmatched_saved = [index for index in all_saved if index not in pairs]
        unmatched_current = [index for index in all_current if index not in matched_current]
        saved_by_key = index_by_key(saved_groups, unmatched_saved, key_fn)
        current_by_key = index_by_key(current_groups, unmatched_current, key_fn)
        for key, saved_indices in saved_by_key.items():
            current_indices = current_by_key.get(key)
            if len(saved_indices) == 1 and current_indices is not None and len(current_indices) == 1:
                pairs[saved_indices[0]] = current_indices[0]

    aligned: list[dict[str, object]] = []
    for saved_index, saved_group in enumerate(saved_groups):
        current_index = pairs.get(saved_index)
        if current_index is None:
            aligned.append(dict(saved_group))
            continue
        current_group = current_groups[current_index]
        updated = dict(saved_group)
        for bound_key in OPTIMIZER_BOUND_KEYS:
            if bound_key in current_group:
                updated[bound_key] = current_group[bound_key]
            else:
                updated.pop(bound_key, None)
        for hyperparam_key in OPTIMIZER_HYPERPARAM_KEYS:
            if hyperparam_key in current_group:
                updated[hyperparam_key] = current_group[hyperparam_key]
        aligned.append(updated)
    return aligned


def align_saved_optimizer_state_dict(
    optimizer: object,
    state_dict: Mapping[str, object],
    identifier_keys: Sequence[str],
) -> Mapping[str, object]:
    """Return a shallow copy of ``state_dict`` with saved param groups aligned to ``optimizer.param_groups``."""
    current_groups = getattr(optimizer, "param_groups", None)
    if not isinstance(current_groups, list) or not current_groups:
        return state_dict
    nested = state_dict.get("optimizer")
    if isinstance(nested, dict) and isinstance(nested.get("param_groups"), list):
        aligned_groups = align_saved_optimizer_param_groups(nested["param_groups"], current_groups, identifier_keys)
        return {**state_dict, "optimizer": {**nested, "param_groups": aligned_groups}}
    top_level_groups = state_dict.get("param_groups")
    if isinstance(top_level_groups, list):
        aligned_groups = align_saved_optimizer_param_groups(top_level_groups, current_groups, identifier_keys)
        return {**state_dict, "param_groups": aligned_groups}
    return state_dict


@contextmanager
def aligned_optimizer_load(args: object) -> Iterator[None]:
    """Align saved optimizer param groups and preserve legacy scheduler progress during checkpoint load.

    Only active when loading optimizer state with ``override_opt_param_scheduler``
    enabled and ``finetune`` disabled. When loading and saving the same root
    without ``use_stateless_adam``, also captures the checkpoint scheduler's
    saved ``num_steps`` and restores it after Megatron's override if the loaded
    iteration has no ``reef_scheduler_samples.txt`` count file. Restores Slime's
    checkpoint loader and each wrapped ``load_state_dict`` attribute on exit.
    """
    if (
        getattr(args, "no_load_optim", False)
        or getattr(args, "finetune", False)
        or not getattr(args, "override_opt_param_scheduler", False)
    ):
        yield
        return

    from megatron.core.optimizer import param_group_identifier_keys
    from slime.backends.megatron_utils import model as slime_model

    loader_attr = "load_checkpoint"
    method_attr = "load_state_dict"
    step_attr = "step"
    original_load: Callable[[object, object, object, object], object] = getattr(slime_model, loader_attr)

    def load_with_aligned_param_groups(
        ddp_model: object,
        optimizer: object,
        opt_param_scheduler: object,
        checkpointing_context: object,
    ) -> object:
        if optimizer is None or getattr(optimizer, "is_stub_optimizer", False):
            return original_load(ddp_model, optimizer, opt_param_scheduler, checkpointing_context)
        chained = getattr(optimizer, "chained_optimizers", None)
        targets: tuple[object, ...] = tuple(chained) if chained else (optimizer,)
        saved_methods: list[tuple[object, bool, Callable[[Mapping[str, object]], object]]] = []
        for target in targets:
            if getattr(target, "is_stub_optimizer", False):
                continue
            instance_dict = getattr(target, "__dict__", None)
            had_instance_method = isinstance(instance_dict, dict) and method_attr in instance_dict
            original_method: Callable[[Mapping[str, object]], object] = getattr(target, method_attr)

            def load_state_dict(
                state_dict: Mapping[str, object],
                method: Callable[[Mapping[str, object]], object] = original_method,
                opt: object = target,
            ) -> object:
                return method(align_saved_optimizer_state_dict(opt, state_dict, param_group_identifier_keys))

            setattr(target, method_attr, load_state_dict)
            saved_methods.append((target, had_instance_method, original_method))
        root = getattr(args, "load", None)
        capture_scheduler = (
            opt_param_scheduler is not None
            and not getattr(args, "use_stateless_adam", False)
            and isinstance(root, (str, Path))
            and bool(root)
            and root == getattr(args, "save", None)
        )
        saved_num_steps: int | None = None
        if capture_scheduler:
            scheduler_dict = getattr(opt_param_scheduler, "__dict__", None)
            had_scheduler_method = isinstance(scheduler_dict, dict) and method_attr in scheduler_dict
            original_scheduler_method: Callable[[Mapping[str, object]], object] = getattr(
                opt_param_scheduler, method_attr
            )

            def capture_scheduler_state_dict(
                state_dict: Mapping[str, object],
                method: Callable[[Mapping[str, object]], object] = original_scheduler_method,
            ) -> object:
                nonlocal saved_num_steps
                if isinstance(state_dict, Mapping):
                    raw_steps = state_dict.get("num_steps")
                    if type(raw_steps) is int and raw_steps >= 0:
                        saved_num_steps = raw_steps
                return method(state_dict)

            setattr(opt_param_scheduler, method_attr, capture_scheduler_state_dict)
            saved_methods.append((opt_param_scheduler, had_scheduler_method, original_scheduler_method))
        try:
            result = original_load(ddp_model, optimizer, opt_param_scheduler, checkpointing_context)
        finally:
            for target, had_instance_method, original_method in saved_methods:
                instance_dict = getattr(target, "__dict__", None)
                if not had_instance_method and isinstance(instance_dict, dict):
                    instance_dict.pop(method_attr, None)
                else:
                    setattr(target, method_attr, original_method)
        if (
            capture_scheduler
            and isinstance(root, (str, Path))
            and saved_num_steps is not None
            and isinstance(result, tuple)
            and result
            and type(result[0]) is int
            and result[0] >= 0
        ):
            count, _ = saved_progress(Path(root), result[0])
            if count is None:
                current: int = getattr(opt_param_scheduler, "num_steps", 0)
                delta = saved_num_steps - current
                if delta != 0:
                    step_fn: Callable[..., object] = getattr(opt_param_scheduler, step_attr)
                    step_fn(increment=delta)
        return result

    setattr(slime_model, loader_attr, load_with_aligned_param_groups)
    try:
        yield
    finally:
        setattr(slime_model, loader_attr, original_load)


@contextmanager
def load_start_export(args: object) -> Iterator[None]:
    """Load ``reef_start_export``, the Hugging Face export of ``--ckpt-step``, in place of its lost Megatron checkpoint.

    The load reports the rollout as a Megatron checkpoint does, so every reader of ``--load`` and ``--ckpt-step`` sees
    a resume. Loads of other checkpoints, such as a reference model, stay as they are.
    """
    export, root = getattr(args, "reef_start_export", None), getattr(args, "load", None)
    if export is None:
        yield
        return
    from slime.backends.megatron_utils import model as slime_model
    from slime.backends.megatron_utils.checkpoint import _load_checkpoint_hf

    loader_attr = "load_checkpoint"
    original_load: Callable[..., object] = getattr(slime_model, loader_attr)

    def load(
        ddp_model: object, optimizer: object, opt_param_scheduler: object, checkpointing_context: object
    ) -> object:
        if getattr(args, "load", None) != root:
            return original_load(ddp_model, optimizer, opt_param_scheduler, checkpointing_context)
        _load_checkpoint_hf(ddp_model=ddp_model, optimizer=optimizer, args=args, load_path=export)
        return getattr(args, "ckpt_step", None), 0

    setattr(slime_model, loader_attr, load)
    try:
        yield
    finally:
        setattr(slime_model, loader_attr, original_load)


def save_scheduler_progress(root: Path, rollout_id: int, count: int) -> None:
    """Write before rank zero enters Megatron's save and publishes its iteration tracker."""
    if type(count) is not int or count < 0:
        raise ValueError("invalid scheduler sample count")
    pending = pending_scheduler_path(root, rollout_id)
    mkdir_durable(pending.parent)
    write_text(pending, f"{count}\n")


def scheduler_samples_to_restore(args: Any, start_rollout_id: int, scheduler: Any) -> int:
    """Return the signed adjustment to Megatron's scheduler sample count."""
    if scheduler is None or start_rollout_id <= 0 or getattr(args, "finetune", False):
        return 0
    # Stateless Adam restores its own scheduler, including a legitimate zero.
    if getattr(args, "use_stateless_adam", False):
        return 0
    root = getattr(args, "load", None)
    current = getattr(scheduler, "num_steps", 0)
    weights_only = getattr(args, "no_load_optim", False)
    if weights_only:
        if current != 0:
            return 0
    elif not getattr(args, "override_opt_param_scheduler", False) or root != getattr(args, "save", None):
        # A native optimizer restore owns its schedule. A separate --critic-init starts a new one.
        return 0
    if root:
        iteration = start_rollout_id - 1
        selected = getattr(args, "ckpt_step", None)
        if selected is not None and selected != iteration:
            raise ValueError("scheduler checkpoint does not match the loaded rollout")
        count, _ = saved_progress(Path(root), iteration)
        if count is not None:
            # With an override, Megatron can replace num_steps with a stale consumed_train_samples.
            # Step by the difference so it refreshes both lr and weight decay with the runtime bounds.
            return count - current
    if not weights_only:
        return 0
    # Keep the approximation only for legacy checkpoints without an exact count.
    per_rollout = int(getattr(args, "rollout_batch_size", 0) or 0) * int(getattr(args, "n_samples_per_prompt", 1) or 1)
    return start_rollout_id * per_rollout


def restore_scheduler_progress(
    args: Any, start_rollout_id: int, scheduler: Any, *, startup_samples: int | None = None
) -> int:
    """Apply the signed sample adjustment and return it."""
    if startup_samples is None:
        samples = scheduler_samples_to_restore(args, start_rollout_id, scheduler)
    else:
        if scheduler is None or scheduler.num_steps != 0 or getattr(args, "ckpt_step", None) is not None:
            raise ValueError("startup scheduler progress requires fresh weights and an empty scheduler")
        samples = startup_samples
    if samples:
        scheduler.step(increment=samples)
    return samples
