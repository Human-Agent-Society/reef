"""Reef's Megatron training worker implemented through Slime's Ray actor hook."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from slime.utils.reloadable_process_group import monkey_patch_torch_dist

# Megatron's gradient buffer binds ``torch.distributed.reduce_scatter_tensor``,
# ``all_gather_into_tensor`` and ``_coalescing_manager`` when it is imported. Slime
# applies this patch later, inside ``MegatronTrainRayActor.init``, so the bound
# functions receive ``ReloadableProcessGroup`` objects and run through torch's
# Python process-group trampoline, whose work handle crashes in ``wait`` on
# torch 2.13. Patching before the Slime actor import makes Megatron bind the
# wrappers, which unwrap the group first. Slime's later call is a per-process no-op.
monkey_patch_torch_dist()

# isort: split
from megatron.core import mpu
from megatron.core.tensor_parallel import param_is_not_tensor_parallel_duplicate
from slime.backends.megatron_utils.actor import MegatronTrainRayActor
from slime.observability.timer import Timer
from torch_memory_saver import torch_memory_saver

from reef.storage.durable_files import mkdir_durable
from reef.train.slime_backend.objectives.distill.teacher import TeacherWeights
from reef.train.slime_backend.reef_adapters.batches import (
    WORKER_SWITCH_KEY,
    check_step_counts,
    rank_reward_rows,
    rank_step_counts,
    trained_reward_metrics,
)
from reef.train.slime_backend.reef_adapters.megatron.attention_backend import (
    installed_flash_attn_4_version,
    installed_flash_attn_version,
    resolve_attention_backend_for_device,
)
from reef.train.slime_backend.reef_adapters.megatron.hf_export import MegatronToHfWeightIterator
from reef.train.slime_backend.reef_adapters.megatron.lora import (
    count_lora_parameters,
    lora_train_metrics,
    megatron_lora_enabled,
    zero_megatron_lora_adapters,
)
from reef.train.slime_backend.reef_adapters.megatron.lora_checkpoint import (
    export_lora_adapter_tensors,
    save_lora_adapter_to_path,
)
from reef.train.slime_backend.reef_adapters.megatron.response_logits import install_response_only_logits
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import (
    aligned_optimizer_load,
    load_start_export,
    restore_scheduler_progress,
    save_scheduler_progress,
)
from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    HF_COMPLETE_MARKER,
    CheckpointStorageError,
    sync_hf_export_dir,
    write_hf_export_marker,
)
from reef.train.slime_backend.reef_adapters.worker_hooks import (
    APPLIED_LEARNING_RATE,
    OPTIMIZER_UPDATES_METRIC,
    _loss_family_spec,
    drain_worker_metrics,
    record_worker_metrics,
    reef_node_ip_and_free_port,
    resolve_tensor_dtype,
)

#: Keep the existing ``rollout/dropped_samples`` metric for successful rollouts. It is always zero.
DROPPED_SAMPLES_KEY = "dropped_samples"


def _loss_family_hook(args: Any, arg_name: str) -> Any:
    """Load the worker function of the active loss family that ``args`` holds under ``arg_name``, or None.

    ``resolve_objective_paths`` sets the dotted path of each function that a
    family names onto ``args`` during Megatron init, so families extend the
    actor without this adapter naming any of them.
    """
    path = getattr(args, arg_name, None)
    if not path:
        return None
    from slime.utils.misc import load_function

    return load_function(path)


def current_rank_cuda_device(environ: Mapping[str, str]) -> int:
    """Return the CUDA device index Slime selects for this worker rank.

    Matches ``slime.ray.train_actor.TrainRayActor.init``, which parses
    ``LOCAL_RANK`` before calling ``accelerator.set_device``. Falls back to
    ``torch.cuda.current_device()`` when ``LOCAL_RANK`` is unset, negative, or
    not a valid integer.
    """
    raw = environ.get("LOCAL_RANK")
    if raw is not None:
        try:
            parsed = int(raw)
        except ValueError:
            parsed = -1
        if parsed >= 0:
            return parsed
    return int(torch.cuda.current_device())


class ReefMegatronTrainRayActor(MegatronTrainRayActor):
    """Expose Reef training operations on one Slime actor or critic rank.

    ``optimizer_updates`` counts this rollout's successful actor updates under the job's learning-rate schedule.
    It is None before an actor reports a count or after ``pop_metrics`` consumes it.
    ``training_rollout_id`` is the rollout that the rank trains, None before its first ``train_actor``. An
    algorithm's function that runs before the step reads it.
    ``self_teacher`` is the teacher that such a function set for this rollout, else None. The rank tells it when
    every step of the rollout was skipped.
    ``precomputed_actor_log_probs`` holds the actor's log-probs that such a function computed, for one call of
    ``compute_log_prob``, else None.
    """

    optimizer_updates: int | None = None
    training_rollout_id: int | None = None
    self_teacher: TeacherWeights | None = None
    precomputed_actor_log_probs: dict[str, list[torch.Tensor]] | None = None

    _get_current_node_ip_and_free_port = staticmethod(reef_node_ip_and_free_port)

    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        # Ray can give the worker variables that the service never saw, such as an external cluster's.
        validate_training_worker_environment(args, os.environ)
        # torch.load never checks the CRC-32 of a saved tensor, and computing it took a third of a measured save.
        torch.serialization.set_crc32_options(False)
        compute_capability = (
            torch.cuda.get_device_capability(current_rank_cuda_device(os.environ))
            if torch.cuda.is_available()
            else None
        )
        resolve_attention_backend_for_device(
            args,
            compute_capability,
            installed_flash_attn_version(),
            flash_attn_4_version=installed_flash_attn_4_version(),
            environ=os.environ,
        )
        with aligned_optimizer_load(args), load_start_export(args):
            result = super().init(args, role, with_ref=with_ref, with_opd_teacher=with_opd_teacher)
        # Slime leaves the last reference or teacher in the live model unless it offloads the actor.
        # A worker hook can copy these weights over the actor backup before Slime switches back.
        if role == "actor" and (with_ref or with_opd_teacher) and not args.offload_train:
            self._switch_model("actor")
        if isinstance(result, int):
            samples = getattr(args, "reef_startup_scheduler_samples", None) if role == "actor" else None
            restore_scheduler_progress(args, result, self.opt_param_scheduler, startup_samples=samples)
        # A LoRA actor's save converts its adapter through Megatron Bridge; the critic saves no adapter.
        self.lora_weight_iterator: MegatronToHfWeightIterator | None = None
        if role == "actor" and megatron_lora_enabled(args):
            self.lora_weight_iterator = MegatronToHfWeightIterator(args, self.model, None, None)
        if role == "actor":
            install_response_only_logits(getattr(self, "model", None), args)
            init_hook = _loss_family_hook(args, "reef_actor_init_hook_path")
            if init_hook is not None:
                init_hook(self)
        return result

    def set_learning_rate_schedule(self, worker_switch: Mapping[str, Any]) -> None:
        """Set the job's learning-rate schedule state on this actor.

        ``learning_rate_schedule_state`` is the job's schedule state, or ``None`` for Slime's configured scheduler.
        """
        self.args.reef_learning_rate_schedule_state = worker_switch["learning_rate_schedule_state"]

    def check_step_plan(self, rollout_data: dict[str, Any]) -> None:
        """Refuse empty steps and incomplete rollout plans on every rank before training.

        The data-parallel ranks sum their counts first. Slime sends every rank the same raw rewards, one per
        converted sample. Reef's own trajectory batches carry no raw rewards. A custom rollout function can
        change the number of samples, so the driver cannot check divisibility before generation.
        """
        loss_masks = rollout_data["loss_masks"]
        loss_token_counts = torch.stack([mask.sum() for mask in loss_masks]).tolist()
        counts = rank_step_counts(
            loss_token_counts, rollout_data["micro_batch_indices"], rollout_data["num_microbatches"]
        )
        # Use the existing collective. A split rollout can contribute segments on several ranks.
        reward_rows = rank_reward_rows(rollout_data, loss_token_counts) if "raw_reward" in rollout_data else []
        summed = torch.tensor(counts + reward_rows, dtype=torch.long, device=loss_masks[0].device)
        torch.distributed.all_reduce(summed, group=mpu.get_data_parallel_group())
        reduced = summed.tolist()
        step_counts = reduced[: len(counts)]
        check_step_counts(step_counts, rollout_data["global_batch_sizes"])
        # The first of each step's three counts is its samples.
        planned = sum(step_counts[0::3])
        if "raw_reward" not in rollout_data:
            return
        converted = len(rollout_data["raw_reward"])
        if planned != converted:
            raise RuntimeError(
                f"Slime plans {planned} of {converted} converted samples in steps of "
                f"{list(rollout_data['global_batch_sizes'])} rollouts. Make the rollout function return "
                "complete steps for --global-batch-size."
            )
        record_worker_metrics(trained_reward_metrics(reduced[len(counts) :], rollout_data["raw_reward"], planned))
        rollout_data[DROPPED_SAMPLES_KEY] = torch.tensor(0.0)

    def parallel_layout(self) -> dict[str, Any]:
        """Return this rank's training parallel layout, which the component's batch split reads.

        The layout is Slime's ``train_parallel_config``: the data-parallel and
        context-parallel sizes and the virtual-pipeline microbatch grouping.
        """
        return dict(self.train_parallel_config)

    def compute_log_prob(
        self,
        data_iterator: Any,
        num_microbatches: Any,
        store_prefix: str = "",
        use_rollout_top_p_replay: bool = True,
    ) -> dict[str, list[torch.Tensor]]:
        """Reuse actor log-probs computed by ``before_train`` when available, avoiding a second forward pass."""
        if store_prefix == "" and self.precomputed_actor_log_probs is not None:
            cached = self.precomputed_actor_log_probs
            self.precomputed_actor_log_probs = None
            return cached
        return super().compute_log_prob(
            data_iterator,
            num_microbatches,
            store_prefix=store_prefix,
            use_rollout_top_p_replay=use_rollout_top_p_replay,
        )

    def train_actor(self, rollout_id, rollout_data, external_data=None):
        self.optimizer_updates = None
        self.training_rollout_id = rollout_id
        self.self_teacher = None
        self.precomputed_actor_log_probs = None
        has_schedule = self.args.reef_learning_rate_schedule_state is not None
        try:
            pre_train_hook = _loss_family_hook(self.args, "reef_actor_pre_train_hook_path")
            if pre_train_hook is not None:
                pre_train_hook(self, rollout_data)
            if has_schedule:
                APPLIED_LEARNING_RATE.begin_rollout()
            start_samples = self.opt_param_scheduler.num_steps
            result = super().train_actor(rollout_id, rollout_data, external_data=external_data)
        finally:
            self.precomputed_actor_log_probs = None
        samples = self.opt_param_scheduler.num_steps
        if has_schedule:
            if APPLIED_LEARNING_RATE.step_start_samples is None and samples != start_samples:
                raise RuntimeError("The actor updated its scheduler without running the learning-rate schedule hook.")
            APPLIED_LEARNING_RATE.observe(samples)
            self.optimizer_updates = APPLIED_LEARNING_RATE.completed_updates
        if self.self_teacher is not None and samples == start_samples:
            # Slime steps the scheduler only with the optimizer. Both skip a step whose gradients are not finite.
            # Slime backed up the actor's weights at the end of the rollout, which the teacher can compare.
            self.self_teacher.record_skipped_rollout(self.weights_backuper.get)
        if megatron_lora_enabled(self.args):
            totals = count_lora_parameters(
                self.model,
                param_is_not_tensor_parallel_duplicate,
                expert_parallel_rank=mpu.get_expert_model_parallel_rank(),
            )
            torch.distributed.all_reduce(totals[0], group=mpu.get_model_parallel_group())
            torch.distributed.all_reduce(totals[1], group=mpu.get_expert_tensor_model_pipeline_parallel_group())
            record_worker_metrics(lora_train_metrics(totals))
        return result

    def _get_rollout_data(self, rollout_data_ref):
        rollout_data = super()._get_rollout_data(rollout_data_ref)
        self.check_step_plan(rollout_data)
        from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

        # A job whose schedule state differs from the workers' current one carries a worker switch. The critic
        # follows no schedule of a job.
        worker_switch = rollout_data.pop(WORKER_SWITCH_KEY, None)
        if worker_switch is not None and self.role == "actor":
            self.set_learning_rate_schedule(worker_switch)

        device = torch.cuda.current_device()
        # Slime's own per-response-token tensors, plus the ones the loss
        # family declared as response-aligned.
        sliced: list[tuple[str, torch.dtype]] = [("advantages", torch.float32), ("returns", torch.float32)]
        spec = _loss_family_spec(self.args)
        if spec is not None:
            sliced.extend(
                (key, resolve_tensor_dtype(spec.rollout_tensor_dtypes[key])) for key in spec.response_aligned_keys
            )
        for key, dtype in sliced:
            if key not in rollout_data:
                continue
            rollout_data[key] = [
                slice_log_prob_with_cp(value, total_length, response_length).to(
                    device=device,
                    dtype=dtype,
                    non_blocking=True,
                )
                for value, total_length, response_length in zip(
                    rollout_data[key],
                    rollout_data["total_lengths"],
                    rollout_data["response_lengths"],
                    strict=True,
                )
            ]
        return rollout_data

    def pop_metrics(self) -> dict[str, int | float | list[dict[str, float]]]:
        """Drain worker metrics and the actor's own update count, if available."""
        metrics = drain_worker_metrics()
        metrics.pop(OPTIMIZER_UPDATES_METRIC, None)
        if self.optimizer_updates is not None:
            metrics[OPTIMIZER_UPDATES_METRIC] = self.optimizer_updates
            self.optimizer_updates = None
        return metrics

    def is_global_rank_zero(self) -> bool:
        """Return whether this worker is global rank 0 (using distributed rank when initialized)."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return getattr(self.args, "rank", 0) == 0

    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        # Not ``@timer``: Slime's own ``save_model`` carries that decorator, and
        # its Timer is a singleton that refuses a second start under the same
        # name ("Timer save_model already started"). Delegating under the
        # decorator therefore failed every full-weight save — the LoRA branch
        # below never delegates, which is why only non-LoRA runs hit it. Time
        # that branch explicitly instead.
        self.record_scheduler_progress(rollout_id)
        if not megatron_lora_enabled(self.args):
            save_hf = getattr(self.args, "save_hf", None)
            role = getattr(self, "role", None)
            if not self.args.debug_rollout_only and save_hf is not None and role == "actor":
                output_dir: Path | None = Path(save_hf.format(rollout_id=rollout_id))
                is_rank_zero = self.is_global_rank_zero()
            else:
                output_dir = None
                is_rank_zero = False
            if output_dir is not None:
                self.prepare_full_hf_export(output_dir, is_rank_zero=is_rank_zero)
            super().save_model(rollout_id, force_sync=force_sync)
            if output_dir is not None:
                self.finish_full_hf_export(output_dir, rollout_id, is_rank_zero=is_rank_zero)
            return
        with Timer().context("save_model"):
            self._save_lora_model(rollout_id, force_sync=force_sync)

    def prepare_full_hf_export(self, output_dir: Path, *, is_rank_zero: bool) -> None:
        """Refuse symlinked export paths, create the HF root durably, and clear any stale completion marker."""
        marker = output_dir / HF_COMPLETE_MARKER
        if output_dir.is_symlink() or marker.is_symlink():
            raise RuntimeError(f"HF checkpoint output path must not be a symlink: {output_dir}")
        if is_rank_zero:
            mkdir_durable(output_dir.parent)
            marker.unlink(missing_ok=True)

    def finish_full_hf_export(self, output_dir: Path, rollout_id: int, *, is_rank_zero: bool) -> None:
        """Sync exported files on each node writer rank before rank 0 writes the completion marker."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            error: str | None = None
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            gpus_per_node = max(
                1,
                int(
                    getattr(self.args, "actor_num_gpus_per_node", None)
                    or getattr(self.args, "num_gpus_per_node", 1)
                    or 1
                ),
            )
            inferred_nodes = max(1, (world_size + gpus_per_node - 1) // gpus_per_node)
            configured_nodes = int(getattr(self.args, "actor_num_nodes", None) or inferred_nodes)
            num_nodes = max(1, min(configured_nodes, inferred_nodes))
            writer_ranks = {node * gpus_per_node for node in range(num_nodes) if node * gpus_per_node < world_size}
            if rank in writer_ranks and not is_rank_zero:
                try:
                    sync_hf_export_dir(output_dir)
                except (OSError, CheckpointStorageError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
            errors: list[str | None] = [None] * world_size
            torch.distributed.all_gather_object(errors, error)
            failures = [item for item in errors if item is not None]
            if failures:
                raise RuntimeError(f"failed to fsync HF export directory {output_dir}: {'; '.join(failures)}")
        if is_rank_zero:
            write_hf_export_marker(output_dir, rollout_id)

    def export_full_hf(self, rollout_id: int, output_dir: Path) -> None:
        """Export full actor weights via Slime's HF saver and write the completion marker on rank 0."""
        is_rank_zero = self.is_global_rank_zero()
        self.prepare_full_hf_export(output_dir, is_rank_zero=is_rank_zero)
        from slime.backends.megatron_utils.hf_checkpoint_saver import save_hf_model_to_path

        save_hf_model_to_path(self.args, output_dir, self.model)
        self.finish_full_hf_export(output_dir, rollout_id, is_rank_zero=is_rank_zero)

    def export_lora_hf(self, rollout_id: int, output_dir: Path) -> None:
        """Export this rank's LoRA adapter from the actor backup to ``output_dir``."""
        if self.lora_weight_iterator is None:
            raise RuntimeError("a LoRA actor saves its adapter, but it built no adapter export")
        context = torch_memory_saver.disable() if self.args.offload_train else nullcontext()
        with context:
            adapter_tensors = export_lora_adapter_tensors(
                self.lora_weight_iterator, self.weights_backuper.get("actor")
            )
            save_lora_adapter_to_path(self.args, output_dir, adapter_tensors, rollout_id=rollout_id)

    def export_hf(self, rollout_id: int) -> None:
        """Export the actor's already-loaded weights to ``--save-hf`` without re-saving Megatron state."""
        if self.args.debug_rollout_only or self.args.save_hf is None or self.role != "actor":
            return
        if self.args.offload_train:
            self.wake_up()
        try:
            output_dir = Path(self.args.save_hf.format(rollout_id=rollout_id))
            if megatron_lora_enabled(self.args):
                self.export_lora_hf(rollout_id, output_dir)
            else:
                self.export_full_hf(rollout_id, output_dir)
        finally:
            if self.args.offload_train:
                self.sleep()

    def record_scheduler_progress(self, rollout_id: int) -> None:
        """Stage the count of the scheduler's samples on rank 0, for the record of the saved ``rollout_id``."""
        if (
            not self.args.debug_rollout_only
            and self.opt_param_scheduler is not None
            and not getattr(self.args, "use_stateless_adam", False)
            and self.args.rank == 0
        ):
            save_scheduler_progress(Path(self.args.save), rollout_id, self.opt_param_scheduler.num_steps)

    def export_version(self, rollout_id: int) -> None:
        """Export the trained weights before the Megatron save, with the scheduler count that a start from the export
        alone needs."""
        self.record_scheduler_progress(rollout_id)
        self.export_hf(rollout_id)

    def save_training_state(self, rollout_id: int) -> None:
        """Write the durable Megatron checkpoint of ``rollout_id`` without an export."""
        if self.args.debug_rollout_only:
            return
        self.record_scheduler_progress(rollout_id)
        if self.args.offload_train:
            self.wake_up()
        try:
            with Timer().context("save_model"):
                self.write_megatron_checkpoint(rollout_id, force_sync=True)
        finally:
            if self.args.offload_train:
                self.sleep()

    def write_megatron_checkpoint(self, rollout_id: int, *, force_sync: bool) -> None:
        """Save the live model, optimizer and scheduler. ``force_sync`` also waits for Megatron's background writes."""
        if self.args.async_save:
            from megatron.training.async_utils import maybe_finalize_async_save

            maybe_finalize_async_save(blocking=True)

        from slime.backends.megatron_utils.model import save

        save(rollout_id, self.model, self.optimizer, self.opt_param_scheduler)
        if force_sync and self.args.async_save:
            maybe_finalize_async_save(blocking=True)

    def _save_lora_model(self, rollout_id: int, force_sync: bool = False) -> None:
        if self.args.debug_rollout_only:
            return

        if self.args.offload_train:
            self.wake_up()
        try:
            self.write_megatron_checkpoint(rollout_id, force_sync=force_sync)
            if self.args.save_hf is not None and self.role == "actor":
                output_dir = Path(self.args.save_hf.format(rollout_id=rollout_id))
                self.export_lora_hf(rollout_id, output_dir)
        finally:
            if self.args.offload_train:
                self.sleep()

    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        super().load_other_checkpoint(model_tag, path)
        if model_tag == "ref" and megatron_lora_enabled(self.args):
            zero_megatron_lora_adapters(self.model)
            self.weights_backuper.backup(model_tag)

    def load_frozen_checkpoint(self, model_tag: str, path: str) -> None:
        """Load the checkpoint ``path`` into the backups under ``model_tag``, as weights that the job does not train.

        The caller has backed up the actor's weights: the load writes into the model.

        - The checkpoint's own tracker selects its iteration. The step that the actor resumed (``--ckpt-step``)
          names an iteration of the actor's checkpoint, not of this one.
        - With LoRA, the adapters are zero before the load. A checkpoint that holds adapters loads its own. A
          base model, whose load leaves the adapter tensors out, stays without the adapters that the job trained.
        """
        resume_step = self.args.ckpt_step
        self.args.ckpt_step = None
        if megatron_lora_enabled(self.args):
            zero_megatron_lora_adapters(self.model)
        try:
            self.load_other_checkpoint(model_tag, path)
        finally:
            self.args.ckpt_step = resume_step


__all__ = ["DROPPED_SAMPLES_KEY", "ReefMegatronTrainRayActor"]
