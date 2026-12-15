"""Lightweight Reef hooks loaded by Slime worker/role initialization."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from reef.artifact.cpu_model_cache import CPU_MODEL_CACHE_BYTES, cpu_model_cache_enabled
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.distill import DistillAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    UnknownLossFamilyError,
    resolve_args_loss_family,
    resolve_objective_paths,
)

#: ``--custom-loss-function-path`` of a custom-loss family with score centering on;
#: the family's own path moves to ``args.reef_score_centering_base_loss_path``.
SCORE_CENTERED_CUSTOM_LOSS_PATH = "reef.train.slime_backend.objectives.score_centering.term.score_centered_custom_loss"

_WORKER_METRICS: dict[str, float] = {}
_WORKER_STEP_METRICS: list[dict[str, float]] = []
#: Key under which ``drain_worker_metrics`` returns the per-optimizer-step
#: metric dicts of a training job, in order. Slime logs one dict per step
#: under the ``train/step`` step key; the flat merge above keeps only the
#: last, this keeps them all for experiment trackers that plot every step.
WORKER_STEP_METRICS_KEY = "train_steps"
#: Reserved for the actor's count in the metrics RPC. The runner removes it before reporting metrics.
OPTIMIZER_UPDATES_METRIC = "_reef_optimizer_updates"


@dataclass
class AppliedLearningRate:
    """The rate the before-step hook set for the current optimizer step.

    ``value`` is ``None`` while no recipe-selected learning-rate schedule is
    active. Slime logs its own scheduler's rate (``train/lr-pg_*``), which the
    schedule overrides. ``step_start_samples`` is Slime's scheduler sample count
    at the latest observation, or None before the first attempt.
    ``completed_updates`` is the nonnegative count of successful updates observed in this rollout.
    The before-step hook sets the rate. The actor reports the final update count.
    """

    value: float | None = field(init=False, default=None)
    step_start_samples: int | None = field(init=False, default=None)
    completed_updates: int = field(init=False, default=0)

    def begin_rollout(self) -> None:
        """Clear the applied rate and start with no observed updates."""
        self.value = None
        self.step_start_samples = None
        self.completed_updates = 0

    def observe(self, samples: int) -> None:
        """Count the pending attempt if Slime advanced its scheduler, then record the counter."""
        if self.step_start_samples is not None and samples > self.step_start_samples:
            self.completed_updates += 1
        self.step_start_samples = samples


APPLIED_LEARNING_RATE = AppliedLearningRate()


def _loss_family_spec(args) -> SlimeAlgorithm | None:
    """Resolve the worker's loss-family spec from ``args``, or ``None``.

    Mirrors :func:`resolve_objective_paths`: the training component stamps
    ``loss_family`` on the arguments before the workers start, so the spec's
    wire-surface declarations are readable here without the component
    forwarding each one.

    ``None`` means arguments without a family, or with one this process
    cannot resolve. The key-set declarations survive that: the component
    mirrors them onto ``args`` (``configure_reef_loss_args``) and every caller
    unions both sources. ``critic_value_head_zero_init`` has no args-carried
    mirror, so it is the one declaration that needs the spec.
    """
    if not getattr(args, "loss_family", None):
        return None
    try:
        return resolve_args_loss_family(args)
    except UnknownLossFamilyError:
        return None


def resolve_tensor_dtype(name: str):
    """Map a wire-declared dtype name (``rollout_tensor_dtypes``) to a torch dtype."""
    import torch

    dtypes = {"int": torch.int, "long": torch.long, "float32": torch.float32}
    try:
        return dtypes[name]
    except KeyError:
        raise ValueError(f"unknown tensor dtype name {name!r}; expected one of {sorted(dtypes)}") from None


def reef_rollout_env_vars(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment that must cross Slime's explicit Ray runtime boundary."""
    source = os.environ if environ is None else environ
    values = {
        name: value for name, value in source.items() if name.startswith("SGLANG_") or name == CPU_MODEL_CACHE_BYTES
    }
    host_ip = source.get("SLIME_HOST_IP", "").strip()
    if not host_ip:
        return values

    bypass: list[str] = []
    for name in ("NO_PROXY", "no_proxy"):
        bypass.extend(part.strip() for part in source.get(name, "").split(",") if part.strip())
    bypass.extend(("127.0.0.1", "localhost", "::1", host_ip.strip("[]")))
    no_proxy = ",".join(dict.fromkeys(bypass))
    values.update(SLIME_HOST_IP=host_ip, NO_PROXY=no_proxy, no_proxy=no_proxy)
    return values


def reef_node_ip_and_free_port(start_port: int = 10000, consecutive: int = 1):
    """Use Slime's deployment address for its train-actor rendezvous."""
    from slime.utils.http_utils import get_host_info
    from slime.utils.misc import get_free_port

    address = get_host_info()[1].strip("[]")
    return address, get_free_port(start_port=start_port, consecutive=consecutive)


def initialize_megatron_objective(args) -> None:
    """Run a user's hook, resolve objectives, and install worker-local adapters."""
    chained_path = getattr(args, "reef_chained_megatron_init_path", None)
    if chained_path:
        from slime.utils.misc import load_function

        load_function(chained_path)(args)

    resolve_objective_paths(args)
    _install_external_batch_keys(args)
    _install_step_batch_size()
    _install_metric_capture()
    _install_rollout_logging()
    _install_critic_metrics(args)
    _install_critic_hf_bootstrap(args)
    # Inside the LoRA wrapper, so that the cache sees only the base tensors that the LoRA filter lets through.
    install_cpu_model_cache()
    _install_lora_hf_bootstrap(args)
    _install_pg_primitive(args)
    _install_score_centering(args)


def _install_external_batch_keys(args) -> None:
    from slime.backends.megatron_utils import model

    current = model.get_batch
    if getattr(current, "_reef_external_keys", False):
        return

    def get_batch(data_iterator, keys, *call_args, **kwargs):
        # Read per call: the hook reads the loss family that ``args`` names.
        spec = _loss_family_spec(args)
        declared = spec.external_batch_keys if spec is not None else ()
        external_keys = dict.fromkeys((*declared, *getattr(args, "reef_external_batch_keys", ())))
        extended = [*keys, *(key for key in external_keys if key not in keys)]
        return current(data_iterator, extended, *call_args, **kwargs)

    marked_get_batch: Any = get_batch
    marked_get_batch._reef_external_keys = True
    model.get_batch = get_batch


def _install_step_batch_size() -> None:
    from slime.backends.megatron_utils import loss, model

    current = loss.loss_function
    if getattr(current, "_reef_step_batch_size", False):
        return

    def loss_function(args, batch, num_microbatches, step_global_batch_size, logits):
        batch["step_global_batch_size"] = step_global_batch_size
        return current(args, batch, num_microbatches, step_global_batch_size, logits)

    marked_loss_function: Any = loss_function
    marked_loss_function._reef_step_batch_size = True
    loss.loss_function = loss_function
    model.loss_function = loss_function


def _install_metric_capture() -> None:
    from slime.observability import logging_utils

    current = logging_utils.log
    if getattr(current, "_reef_metric_capture", False):
        return

    def log(args, metrics, step_key):
        metrics = finalize_critic_metrics(metrics)
        learning_rate = APPLIED_LEARNING_RATE.value
        if learning_rate is not None and step_key == "train/step":
            # The recipe's schedule set this step's rate, not Slime's scheduler.
            metrics = {
                key: learning_rate if key.startswith("train/lr-pg_") else value for key, value in metrics.items()
            }
        record_worker_metrics(metrics)
        if step_key == "train/step":
            record_worker_step(metrics)
        return current(args, metrics, step_key)

    marked_log: Any = log
    marked_log._reef_metric_capture = True
    logging_utils.log = log


def _install_rollout_logging() -> None:
    from slime.observability import train_metric_utils

    current = train_metric_utils.log_rollout_data
    if getattr(current, "_reef_external_fields", False):
        return
    # The shared wire layer attaches these source fields for every loss
    # family, but Slime's rollout logger only aggregates numeric values. Loss
    # families hide their own fields through their declared
    # ``rollout_log_skip_keys``.
    skipped = {
        "producing_artifact_ids",
    }

    def log_rollout_data(rollout_id, args, rollout_data):
        spec = _loss_family_spec(args)
        declared = spec.rollout_log_skip_keys if spec is not None else ()
        hidden = skipped | set(declared) | set(getattr(args, "reef_rollout_log_skip_keys", ()) or ())
        prepared = {key: value for key, value in rollout_data.items() if key not in hidden}
        # Integer columns (masks, ids) cannot be averaged as they are; cast the
        # ones the family declared so the logger reports their rate.
        dtypes = dict(spec.rollout_tensor_dtypes) if spec is not None else {}
        dtypes.update(getattr(args, "reef_rollout_tensor_dtypes", None) or {})
        for key, name in dtypes.items():
            if name in ("int", "long") and key in prepared:
                prepared[key] = [value.float() for value in prepared[key]]
        return current(rollout_id, args, prepared)

    marked_log_rollout_data: Any = log_rollout_data
    marked_log_rollout_data._reef_external_fields = True
    # The Megatron actor calls it through the module.
    train_metric_utils.log_rollout_data = log_rollout_data


def _install_critic_metrics(args) -> None:
    import torch
    from slime.backends.megatron_utils import loss

    spec = _loss_family_spec(args)
    mask_key = spec.critic_value_mask_key if spec is not None else None
    current = loss.value_loss_function
    if getattr(current, "_reef_explained_variance", False):
        return

    def value_loss_function(args, batch, logits, sum_of_sample_mean):
        value, metrics = current(args, batch, logits, sum_of_sample_mean)
        with torch.no_grad():
            returns = torch.cat(batch["returns"], dim=0)
            old_values = torch.cat(batch["values"], dim=0)
            masks = batch.get(mask_key) if mask_key else None
            if masks is not None:
                selected = torch.cat(masks, dim=0).to(device=returns.device, dtype=torch.bool)
                if selected.numel() != returns.numel():
                    raise RuntimeError(f"{mask_key}/returns length mismatch: {selected.numel()} vs {returns.numel()}")
                returns = returns[selected]
                old_values = old_values[selected]
            # Additive statistics survive Slime's microbatch and DP/CP
            # reductions. Averaging microbatch EVs does not compute global EV.
            returns = returns.double()
            errors = returns - old_values.double()
        metrics = dict(metrics)
        metrics.update(
            ev_count=returns.new_tensor(returns.numel()),
            ev_return_sum=returns.sum(),
            ev_return_square_sum=returns.square().sum(),
            ev_error_sum=errors.sum(),
            ev_error_square_sum=errors.square().sum(),
        )
        return value, metrics

    marked_value_loss: Any = value_loss_function
    marked_value_loss._reef_explained_variance = True
    loss.value_loss_function = value_loss_function


def install_cpu_model_cache() -> None:
    """Serve the base model's Hugging Face load from the CPU model cache when it is on
    (``reef_adapters.megatron.cpu_model_cache``)."""
    if not cpu_model_cache_enabled():
        return
    # Imported here: the module loads torch.
    from reef.train.slime_backend.reef_adapters.megatron import cpu_model_cache

    cpu_model_cache.install_cpu_model_cache()


def _install_critic_hf_bootstrap(args) -> None:
    """Leave a new scalar value-head bias at its local zero initialization.

    Installed for loss families that declare ``critic_value_head_zero_init``:
    their critic's value head has no counterpart tensor in the HF checkpoint,
    so its bias lookup is answered with zeros instead of a failing HF read.
    """
    spec = _loss_family_spec(args)
    if spec is None or not spec.critic_value_head_zero_init:
        return
    import torch
    from slime.backends.megatron_utils import hf_to_megatron

    current = hf_to_megatron.load_model_hf_weights
    if getattr(current, "_reef_critic_value_head", False):
        return

    # wraps copies the markers of the wrappers inside, so that each install sees its own marker on any outer wrapper.
    @wraps(current)
    def load_model_hf_weights(args, model, path, config, get_hf_tensor):
        def critic_hf_tensor(name, reader, hf_config):
            normalized = name
            while normalized.startswith("module."):
                normalized = normalized.removeprefix("module.")
            normalized = normalized.removeprefix("language_model.")
            if normalized == "output_layer.bias":
                return torch.zeros(1)
            return get_hf_tensor(name, reader, hf_config)

        return current(args, model, path, config, critic_hf_tensor)

    marked_loader: Any = load_model_hf_weights
    marked_loader._reef_critic_value_head = True
    hf_to_megatron.load_model_hf_weights = load_model_hf_weights


def _install_lora_hf_bootstrap(args) -> None:
    """Load an HF base model through Bridge wrappers without loading adapters."""
    from reef.train.slime_backend.reef_adapters.megatron.lora import is_megatron_lora_parameter, megatron_lora_enabled

    if not megatron_lora_enabled(args):
        return

    from slime.backends.megatron_utils import hf_to_megatron
    from slime.backends.megatron_utils.update_weight import common as update_common

    current_loader = hf_to_megatron.load_model_hf_weights
    if getattr(current_loader, "_reef_lora_hf_bootstrap", False):
        return
    current_named_tensors = update_common.named_params_and_buffers

    def base_named_tensors(*loader_args, **loader_kwargs):
        for name, parameter in current_named_tensors(*loader_args, **loader_kwargs):
            if is_megatron_lora_parameter(name):
                continue
            yield name.replace(".to_wrap.", "."), parameter

    @wraps(current_loader)
    def load_model_hf_weights(*loader_args, **loader_kwargs):
        previous = update_common.named_params_and_buffers
        update_common.named_params_and_buffers = base_named_tensors
        try:
            return current_loader(*loader_args, **loader_kwargs)
        finally:
            update_common.named_params_and_buffers = previous

    marked_loader: Any = load_model_hf_weights
    marked_loader._reef_lora_hf_bootstrap = True
    hf_to_megatron.load_model_hf_weights = load_model_hf_weights


def _install_pg_primitive(args) -> None:
    """Route Slime's CISPO callsite onto the family's pg primitive, looked up per call."""
    from slime.backends.megatron_utils import loss
    from slime.utils.misc import load_function

    current = loss.compute_cispo_loss
    if getattr(current, "_reef_pg_primitive", False):
        return

    def compute_cispo_loss(ppo_kl, log_probs, advantages, eps_clip, eps_clip_high):
        # ``advantage_estimator`` was already routed to "cispo" driver-side
        # (``configure_reef_loss_args``) for a family that registers a
        # primitive; Slime's own CISPO runs for a family that does not.
        path = args.custom_pg_loss_function_path
        if not path:
            return current(ppo_kl, log_probs, advantages, eps_clip, eps_clip_high)
        return load_function(path)(args, ppo_kl, log_probs, advantages)

    marked_compute_cispo_loss: Any = compute_cispo_loss
    marked_compute_cispo_loss._reef_pg_primitive = True
    loss.compute_cispo_loss = compute_cispo_loss


def _install_score_centering(args) -> None:
    """Add score centering to the family's loss: around ``policy_loss_function``, or in place of a custom path."""
    # A critic derives its namespace from the actor's; its value loss has no
    # policy-gradient term to center.
    if not args.score_centering or args.loss_type == "value_loss":
        return
    from slime.backends.megatron_utils import loss

    from reef.train.slime_backend.objectives.score_centering.term import add_score_centering

    # Installed whatever the family's loss type: the wrapper only runs for
    # Slime's policy loss.
    current = loss.policy_loss_function
    if not getattr(current, "_reef_score_centering", False):

        def policy_loss_function(args, batch, logits, sum_of_sample_mean):
            base, log = current(args, batch, logits, sum_of_sample_mean)
            return add_score_centering(args, batch, logits, sum_of_sample_mean, base, log)

        marked_policy_loss_function: Any = policy_loss_function
        marked_policy_loss_function._reef_score_centering = True
        loss.policy_loss_function = policy_loss_function
    route_score_centered_loss(args)


def route_score_centered_loss(args) -> None:
    """Put the score-centered loss in place of a custom-loss family's own path; refuse a loss it cannot center."""
    if args.loss_type == "custom_loss":
        # Distillation computes its teacher advantage and effective masks inside
        # its loss, where it also adds the correction exactly once.
        if isinstance(resolve_args_loss_family(args), DistillAlgorithm):
            return
        if args.custom_loss_function_path != SCORE_CENTERED_CUSTOM_LOSS_PATH:
            args.reef_score_centering_base_loss_path = args.custom_loss_function_path
            args.custom_loss_function_path = SCORE_CENTERED_CUSTOM_LOSS_PATH
        return
    if args.loss_type != "policy_loss":
        raise RuntimeError(f"score centering adds to a policy-gradient loss, not --loss-type {args.loss_type}")


def apply_learning_rate_schedule(args, rollout_id, step_id, model, optimizer, opt_param_scheduler) -> None:
    """Slime's before-train-step hook: set the step's rate from the schedule the recipe selected.

    ``args.reef_learning_rate_schedule_state`` is the job's schedule state (the
    schedule and the steps it completed before the job), or ``None`` to leave
    Slime's configured scheduler in charge. ``step_id`` counts the job's
    attempts from 0. Slime advances its native sample counter only after an update.
    Read that counter to identify successful attempts.
    """
    samples_before_hook = opt_param_scheduler.num_steps if args.reef_learning_rate_schedule_state is not None else None
    chained_hook_path = args.reef_chained_before_train_step_hook_path
    if chained_hook_path:
        from slime.utils.misc import load_function

        load_function(chained_hook_path)(args, rollout_id, step_id, model, optimizer, opt_param_scheduler)
    schedule_state_record = args.reef_learning_rate_schedule_state
    if schedule_state_record is None:
        APPLIED_LEARNING_RATE.value = None
        return
    schedule_state = LearningRateScheduleState.from_dict(schedule_state_record)
    if step_id == 0:
        APPLIED_LEARNING_RATE.begin_rollout()
    if samples_before_hook is not None:
        APPLIED_LEARNING_RATE.observe(samples_before_hook)
    # The chained hook can adjust the scheduler between optimizer attempts.
    APPLIED_LEARNING_RATE.step_start_samples = opt_param_scheduler.num_steps
    learning_rate = schedule_state.schedule.learning_rate(
        schedule_state.completed_steps + APPLIED_LEARNING_RATE.completed_updates
    )
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate * param_group.get("lr_mult", 1.0)
    APPLIED_LEARNING_RATE.value = learning_rate


def finalize_critic_metrics(metrics: Mapping[str, object]) -> dict[str, object]:
    """Replace the critic's additive moments with its token-weighted explained variance.

    The value loss hook logs five moments per step: the token count and the
    sums and square sums of the returns and of the value errors. Slime reduces
    them over microbatches and ranks by the same factor, so their ratios give
    the global moments. Zero return variance has no defined EV; the result
    then carries ``explained_variance_valid`` 0 and no ``explained_variance``.
    """
    result = dict(metrics)
    for key in metrics:
        if not key.endswith("ev_count"):
            continue
        prefix = key.removesuffix("ev_count")
        moments: list[float] = []
        for name in ("count", "return_sum", "return_square_sum", "error_sum", "error_square_sum"):
            value = result.pop(f"{prefix}ev_{name}")
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise TypeError(f"{prefix}ev_{name} must be a numeric scalar")
            moments.append(float(value))
        count, return_sum, return_square_sum, error_sum, error_square_sum = moments
        if count > 0:
            return_variance = max(0.0, return_square_sum / count - (return_sum / count) ** 2)
            error_variance = max(0.0, error_square_sum / count - (error_sum / count) ** 2)
        else:
            return_variance, error_variance = 0.0, 0.0
        result[f"{prefix}return_variance"] = return_variance
        result[f"{prefix}explained_variance_valid"] = float(return_variance > 0)
        if return_variance > 0:
            result[f"{prefix}explained_variance"] = 1.0 - error_variance / return_variance
    return result


def record_worker_metrics(metrics: Mapping[str, Any]) -> None:
    """Merge numeric worker metrics for the training component's next drain (``drain_worker_metrics``).

    Non-finite values are dropped: a loss family may log NaN for a metric
    whose phase is absent from a step, and the drained metrics are written
    into the durable training-job marker with ``allow_nan=False``.
    """
    for name, value in metrics.items():
        if name == OPTIMIZER_UPDATES_METRIC:
            continue
        if name.endswith("explained_variance_valid") and value == 0:
            _WORKER_METRICS.pop(name.removesuffix("_valid"), None)
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
            _WORKER_METRICS[str(name)] = float(value)


def record_worker_step(metrics: Mapping[str, Any]) -> None:
    """Append one optimizer step's numeric metrics for the training component's next drain."""
    numeric = {
        str(name): float(value)
        for name, value in metrics.items()
        if name != OPTIMIZER_UPDATES_METRIC
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    }
    if numeric:
        _WORKER_STEP_METRICS.append(numeric)


def drain_worker_metrics() -> dict[str, int | float | list[dict[str, float]]]:
    """Drain numeric metrics and the ordered per-step metric mappings."""
    metrics: dict[str, int | float | list[dict[str, float]]] = dict(_WORKER_METRICS)
    _WORKER_METRICS.clear()
    if _WORKER_STEP_METRICS:
        metrics[WORKER_STEP_METRICS_KEY] = list(_WORKER_STEP_METRICS)
        _WORKER_STEP_METRICS.clear()
    return metrics


def configure_critic_objective(args) -> None:
    """Project the Reef loss family onto a derived Slime critic namespace."""
    chained_path = getattr(args, "reef_chained_critic_args_hook_path", None)
    if chained_path:
        from slime.utils.misc import load_function

        load_function(chained_path)(args)

    # A critic can be requested without a Reef loss family (--use-critic on a
    # driver that names none, or Slime deriving it from --advantage-estimator
    # ppo); there is then no family critic policy to project.
    spec = _loss_family_spec(args)
    if spec is not None:
        spec.configure_critic_args(args)
