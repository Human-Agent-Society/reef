"""Driver-process Slime job runner: worker groups, rollout serving sessions, and checkpoint loops.

``reef.train.slime_backend.driver`` imports this module inside the job's driver process. The server-side
``SlimeTrainingComponent`` lives in ``reef.train.slime_backend.component``.
"""

from __future__ import annotations

import logging
import math
import os
import uuid
from collections.abc import Mapping
from dataclasses import replace
from itertools import accumulate
from pathlib import Path
from statistics import mean
from typing import Any

from reef.core.closing import CloseErrors
from reef.core.training_jobs import SavedCheckpoint
from reef.core.trajectory.rendering import ChatTemplate, TokenizerChatTemplate, needs_rendering, render_job_data
from reef.execution.executor.base import resolve
from reef.protocol.samples import TaskSample
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.learning_rate import (
    LearningRateScheduleState,
    learning_rate_metrics,
    resolve_learning_rate_schedule_state,
)
from reef.train.slime_backend.arguments import job_slime_arguments
from reef.train.slime_backend.checkpoints import (
    JOBS_DIRECTORY,
    PUBLISHED_START,
    START_STATE,
    SlimeRound,
    SlimeStart,
    write_rollout_start,
)
from reef.train.slime_backend.dataset import DATASET_FILE, DatasetSettings
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    ROLLOUT_FILE,
    SlimeJobs,
    continued_rollout_id,
    objective_loss_family,
)
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family
from reef.train.slime_backend.objectives.native import SLIME_SYNC_ROLLOUT_PATH
from reef.train.slime_backend.objectives.score_centering import ScoreCentering, settings_from_args
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.preparation import prepare_slime_job, slime_payload_steps, to_slime_rollout_data
from reef.train.slime_backend.publication import (
    CheckpointPublisher,
    check_publication_start,
    publish_saved_checkpoint,
)
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import WORKER_SWITCH_KEY, TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
from reef.train.slime_backend.reef_adapters.startup import job_runtime_env, load_start_checkpoint, set_startup_schedule
from reef.train.slime_backend.reef_adapters.train_groups import (
    DEFAULT_TRAIN_TIMEOUT_S,
    SlimeTrainGroup,
    create_train_groups,
    merge_rank_metrics,
    role_arguments,
)
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    CheckpointStorage,
    checkpoint_record_path,
    critic_checkpoint_due,
    is_optimizer_state_loaded,
    latest_megatron_iteration,
    publication_step,
    same_checkpoint_state,
)
from reef.train.slime_backend.reef_adapters.worker_hooks import OPTIMIZER_UPDATES_METRIC
from reef.train.slime_backend.resources import SlimeDeploymentResources, retire_lease
from reef.train.slime_backend.rollout_group import (
    SERVING_FILE,
    SGLANG_PLUGIN_ENV,
    SlimeRolloutGroup,
    dispose_serving,
    serving_config_digest,
    serving_exists,
    serving_session,
    serving_session_args,
)
from reef.train.slime_backend.rollout_state import (
    TaskJobSource,
    TaskRolloutResult,
    check_rollout_can_train,
    check_rollout_failure_rate,
    read_task_rollout_results,
    read_task_rollout_results_since,
    remove_unfinished_rollout_row,
    task_job_metrics,
    untrained_rollout_metrics,
)
from reef.train.slime_backend.rollouts import has_group_baseline
from reef.train.slime_backend.settings import SlimeSettings
from reef.train.task_rollouts import HarborSettings, TooManyRolloutsFailedError, task_name

logger = logging.getLogger(__name__)

#: How long each actor of a serving session may take to stop before a new session replaces it, in seconds.
SERVING_DISPOSE_TIMEOUT_S = 120.0


def rollout_reward_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """The diagnostic and trained scores of one rollout, independent of its checkpoint retention score."""
    names = ("rollout/raw_reward", "rollout/rewards", "rollout/trained_reward", "rollout/trained_rollouts")
    return {name: metrics[name] for name in names if name in metrics}


class SlimeJobRunner(SlimeJobs):
    """Train a job as Slime rollouts on the runner's workers, from Slime's latest checkpoint.

    A driver makes one runner and calls ``run`` for its job. For each further
    job, which continues the last one on the same workers, it calls
    ``prepare_next_job`` and then ``run``. The CPU
    tests run it as an in-process component. A job's parameters are
    ``SlimeJobParameters``. Each
    run of ``save_interval`` steps trains as one Slime rollout and saves one
    checkpoint; without it, the job is one rollout with one checkpoint. A
    checkpoint's step is the job's optimizer steps up to it. The job's last
    checkpoint records the objective's state after the job's data; an
    earlier checkpoint records the state of the job's start, since the
    objective computes its state for the whole data. A job whose objective
    skips its data saves no checkpoint, so the next job continues the start's
    weights and objective state, as on every training component. If the chat
    template rejects every trajectory, ``run`` raises ``RuntimeError`` before
    training or saving a checkpoint.

    The workers load Slime's latest checkpoint, so a job's start must name
    it: the latest saved rollout's start, or, before the first rollout, the
    base start. ``run`` checks it again, since a job queued behind another
    job runs after that job moved the checkpoint on.

    A dataset job and a task job need ``rollout_group`` and run Slime's own
    loop (``run_slime_loop``). A task job reports each task's rewards of the
    rollouts that ran (``rollout_rewards``, by task name). If engine sync or
    generation raises, the loop attempts release and propagates the original
    failure.

    ``args`` are the arguments the workers started with, those of the loss
    family ``loss_family`` (a name or a reference), whose driver config is
    ``loss_family_config``. The workers train that family only, and the runner
    refuses a job of another family. ``storage`` bounds
    the paired checkpoints on disk, and has a critic root exactly when a
    critic group trains. ``rollout_group`` is Slime's rollout engines of a
    dataset job or a task job, or None. ``resources`` is the driver's Ray session
    and GPUs, which ``close`` releases.

    The first job that trains on workers that loaded a saved rollout without
    its optimizer state reports the metric ``optimizer_restarted`` as 1. Every
    other job omits it.
    """

    def __init__(
        self,
        args: SlimeArguments,
        actor_group: SlimeTrainGroup,
        critic_group: SlimeTrainGroup | None,
        *,
        batch_processor: TrainingBatchProcessor,
        storage: CheckpointStorage,
        lora: bool,
        loss_family: str,
        loss_family_config: object | None = None,
        score_centering: ScoreCentering | None = None,
        train_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S,
        resources: SlimeDeploymentResources | None = None,
        rollout_group: SlimeRolloutGroup | None = None,
        publish_checkpoint: CheckpointPublisher | None = None,
    ) -> None:
        if lora and publish_checkpoint is not None:
            raise ValueError("checkpoint publication requires full weights")
        self.publish_checkpoint = publish_checkpoint
        self.rollout_group = rollout_group
        self.train_timeout_s = train_timeout_s
        #: The chat template of the trained model, made at the first job that renders a trajectory.
        self.template: ChatTemplate | None = None
        self.group = actor_group
        if (critic_group is None) != (storage.critic_root is None):
            raise ValueError("the critic group saves into the storage's critic root: give both or neither")
        self.critic_group = critic_group
        self.batch_processor = batch_processor
        self.storage = storage
        self.score_centering = score_centering
        self.resources = resources
        self.critic_steps_per_actor = args.critic_steps_per_actor
        self.critic_only_steps = args.num_critic_only_steps
        self.loss_family = loss_family
        self.loss_family_config = loss_family_config
        self.algorithm = self.bound_algorithm()
        # The learning-rate schedule state of the actor workers; None is Slime's configured scheduler.
        self.schedule_state: LearningRateScheduleState | None = None
        self.next_rollout_id = int(args.start_rollout_id or 0)
        # The workers loaded the checkpoint of the rollout before the next one, which load_start_checkpoint sets from
        # the rollout that they load, or the startup weights. A job that a restart stopped after Megatron saved that
        # rollout writes that rollout's start when it resumes.
        self.loaded_rollout_id: int | None = self.next_rollout_id - 1 if self.next_rollout_id > 0 else None
        actor_args = role_arguments(args, "actor")
        #: Whether the actor loaded that rollout without its optimizer state, until a job reports it in its metrics.
        #: The actor's own arguments decide it: a role override of ``no_load_optim`` applies to the actor alone.
        self.optimizer_restarted = self.loaded_rollout_id is not None and (
            actor_args.no_load_optim or actor_args.finetune
        )
        #: Completed training steps for the active trajectory job, updated before metric collection or saving.
        self.job_trained_steps = 0
        super().__init__(args, lora=lora)
        # A job that continues an earlier rollout saves after the latest one, which Megatron's tracker names, so no
        # two rollouts share an ID.
        latest = latest_megatron_iteration(storage.megatron_root)
        if latest is not None:
            self.next_rollout_id = max(self.next_rollout_id, latest + 1)

    def bound_algorithm(self) -> SlimeAlgorithm:
        """The algorithm that the workers train, with the state of a new run (``SlimeAlgorithm.bind``)."""
        return resolve_loss_family(self.loss_family).bind(
            self.loss_family_config,
            critic_steps_per_actor=self.critic_steps_per_actor,
            critic_only_steps=self.critic_only_steps,
        )

    def prepare_next_job(self) -> None:
        """Prepare for a job that continues the last one on the same workers. Raise when a worker or the serving
        session is unavailable.

        The workers keep their weights and optimizer state. The algorithm gets the state of a new run, as in a new
        driver, and the last job's algorithm is closed. ``ValueError``: the jobs ask for the optimizer state
        (``load_optimizer_state``), and the record of the critic's latest checkpoint does not say that it holds one.
        """
        critic_root = self.storage.critic_root
        if critic_root is not None:
            # The critic of a new driver would load this checkpoint (apply_critic_checkpoint_roots). It can be older
            # than the job's start, which check_start checks. All jobs of these workers have the same parameter.
            critic_rollout_id = latest_megatron_iteration(critic_root)
            if critic_rollout_id is not None:
                is_optimizer_state_loaded(critic_root, critic_rollout_id, self.args.reef_load_optimizer_state)
        for group in (self.group, self.critic_group):
            if group is not None:
                group.check_health()
        if self.rollout_group is not None:
            self.rollout_group.check_health(self.train_timeout_s)
        # ``close_resources`` closes only ``self.algorithm``. So a failed bind leaves the last algorithm to it, and a
        # failed close below leaves the new one.
        previous, self.algorithm = self.algorithm, self.bound_algorithm()
        # ``bind`` can return the same object for each job.
        if self.algorithm is not previous:
            previous.close()

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        """A task job rolls its tasks out on this runner's rollout engines, as the ``harbor`` parameter says."""
        if self.rollout_group is None:
            raise ValueError(
                "Slime started no rollout engines for this task job; set training.options.colocate or rollout-num-gpus"
            )
        super().check_task_jobs(parameters)

    def check_start(self, job: TrainingJob, parameters: SlimeJobParameters) -> None:
        """The workers hold one checkpoint: a job continues the rollout that they loaded."""
        self.check_held_weights(SlimeStart.read(Path(job.start)).rollout_id, job.start)

    def loss_family_args(self, family: SlimeAlgorithm, parameters: SlimeJobParameters) -> SlimeArguments:
        """The workers' own arguments, for a job of their loss family; ``ValueError`` for another family.

        The driver started the workers for its first job, with that job's ``options`` and ``algorithm_options``. Its
        further jobs have the same ones (``SlimeTrainingComponent.continues_job``).
        """
        if family.loss_family != self.algorithm.loss_family:
            raise ValueError(
                f"these Slime workers train the loss family {self.algorithm.loss_family!r}, not "
                f"{family.loss_family!r}: a job of another family needs a driver of its own"
            )
        return self.args

    def check_held_weights(self, rollout_id: int | None, start: str) -> None:
        """Raise ``ValueError`` unless the workers hold the weights of ``rollout_id``, which ``start`` names.

        ``None`` names the startup weights. A driver loads the start of its first job
        (``load_start_checkpoint``), so only a further job on the same workers can fail.
        """
        if rollout_id != self.loaded_rollout_id:
            held = "the startup weights" if self.loaded_rollout_id is None else f"rollout {self.loaded_rollout_id}"
            wanted = "the startup weights" if rollout_id is None else f"rollout {rollout_id}"
            raise ValueError(
                f"these Slime workers hold {held}; they cannot train a job that starts from {wanted} ({start})"
            )

    def chat_template(self) -> ChatTemplate:
        """The chat template of ``--hf-checkpoint``'s tokenizer, with ``--apply-chat-template-kwargs``, which must be
        the template arguments that the serving engine renders with."""
        if self.template is None:
            # transformers is part of the training environment.
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.args.hf_checkpoint, trust_remote_code=True)
            self.template = TokenizerChatTemplate(tokenizer, self.args.apply_chat_template_kwargs or {})
        return self.template

    def close_resources(self) -> None:
        """Close the algorithm, then release the workers, the engines and the GPUs (``release_workers``).

        An error of ``algorithm.close`` is only logged, because it does not change whether the workers were released.
        An interruption of that call is raised after the release.
        """
        errors = CloseErrors()
        try:
            if not errors.attempt(self.algorithm.close):
                logger.error(
                    "the algorithm of the loss family %s did not close", self.loss_family, exc_info=errors.errors[0]
                )
        finally:
            self.release_workers()
        if errors.errors and not isinstance(errors.errors[0], Exception):
            errors.raise_first()

    def release_workers(self) -> None:
        """Release the critic, the actor, the engines and the driver's Ray resources. A failed release does not prevent
        the next ones, and the first error is raised after them (``CloseErrors``)."""
        errors = CloseErrors()
        for group in (self.critic_group, self.group):
            if group is not None:
                errors.attempt(group.release)
        # After the workers: the serving session releases whatever trainers are still attached to it.
        if self.rollout_group is not None:
            errors.attempt(self.rollout_group.close)
        if self.resources is not None:
            errors.attempt(self.resources.close)
        errors.raise_first()

    # -- One job

    def publish_rollout(self, job_id: str, rollout_id: int, step: int, *, new_save: bool = False) -> None:
        """Offer a pinned save only after the storage lock has been released."""
        if new_save:
            if self.publish_checkpoint is None:
                return
        else:
            record = read_json(checkpoint_record_path(self.root, rollout_id))
            if record is None or publication_step(record) is None:
                return
        if self.publish_checkpoint is None:
            raise RuntimeError(f"job {job_id} step {step} needs a checkpoint publisher to resume")
        publish_saved_checkpoint(self.storage, job_id, rollout_id, step, self.publish_checkpoint)

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        # An interruption can leave a recorded checkpoint waiting for its acknowledgement.
        # Replay before an end-of-plan return or any new training.
        saved = self.saved(directory)
        if saved:
            last_rollout = SlimeStart.read(Path(saved[-1].path)).rollout_id
            if last_rollout is not None:
                self.publish_rollout(job.job_id, last_rollout, saved[-1].step)
        parameters = self.job_parameters(job.parameters, is_submitted=True)
        if parameters.dataset is not None:
            return self.run_dataset(
                job, directory, parameters.dataset, parameters.save_interval, parameters.resume_step
            )
        if parameters.harbor is not None:
            return self.run_task_job(job, directory, parameters.harbor, parameters.save_interval)
        start = SlimeStart.read(Path(job.start))
        started = read_json(directory / ROLLOUT_FILE)
        # The workers hold the job's last saved rollout, or its start before it saved one. After a restart that
        # stopped the job once Megatron saved a rollout, they hold that rollout, which the loop below records.
        if started is None or started["rollout_id"] != self.loaded_rollout_id:
            held = SlimeStart.read(Path(saved[-1].path)) if saved else start
            self.check_held_weights(held.rollout_id, job.start)
        data = job.data.read()
        rollout_metrics: dict[str, Any] = {}
        # Prepare the recorded trajectories for the actor, which computes log-probabilities with the weights
        # from the start of this job.
        if needs_rendering(data):
            rendered = render_job_data(data, self.chat_template())
            data = rendered.data
            if rendered.left_out:
                rollout_metrics["unrenderable_samples"] = len(rendered.left_out)
                if not data.samples:
                    raise RuntimeError(
                        f"none of the {len(rendered.left_out)} trajectories can train: {rendered.reasons()}"
                    )
        start_state = start.state_for(parameters.objective)
        prepared = prepare_slime_job(
            data,
            parameters.objective,
            start_state,
            parameters.scheduling,
            step_size=self.args.global_batch_size,
            sampler_topk=self.score_centering is not None,
        )
        next_state = dict(prepared.next_algorithm_state)
        payload = prepared.payload
        if payload is None:
            if parameters.resume_step:
                raise ValueError("resume_step exceeds the empty training plan")
            # The objective skipped the job's data: the job saves no checkpoint.
            return {**prepared.metrics, **rollout_metrics, "trained_steps": 0}
        algorithm = self.algorithm
        algorithm.validate_payload(payload)
        step_count = len(payload["external_step_sizes"])
        interval = parameters.save_interval or step_count
        done = saved[-1].step if saved else parameters.resume_step
        if done > step_count:
            raise ValueError(f"resume_step {done} exceeds the plan of {step_count} batches")
        if done == step_count:
            self.job_trained_steps = done
            return {**prepared.metrics, **rollout_metrics, "trained_steps": done}
        if saved:
            # A resumed job continues after its last saved checkpoint, with that checkpoint's schedule progress.
            schedule_state = SlimeStart.read(Path(saved[-1].path)).schedule_state
        else:
            schedule_state = resolve_learning_rate_schedule_state(
                start.schedule_state, parameters.learning_rate_schedule
            )
            if parameters.resume_step and schedule_state != start.schedule_state:
                raise ValueError("resume_step requires the original recipe schedule progress")
        if schedule_state is not None and self.args.decoupled_lr is not None:
            raise RuntimeError("a job's learning_rate_schedule cannot drive --decoupled-lr parameter groups")
        # Keep the original checkpoint boundaries even when the cursor falls inside an interval.
        runs = [
            (max(first, done), min(first + interval, step_count))
            for first in range(done - done % interval, step_count, interval)
        ]
        # Slime's --num-steps-per-rollout does not determine the boundaries of external data.
        for first, last in runs:
            algorithm.validate_rollout_steps(last - first)
        # Reuse the same step boundaries for preflight and training. A single rollout needs no index.
        offsets = list(accumulate(payload["external_step_sizes"], initial=0)) if len(runs) > 1 else None
        if self.loaded_rollout_id is None and done and self.critic_only_steps and start.next_rollout_id is None:
            raise ValueError("resume_step with critic warm-up requires the saved rollout position")
        if type(algorithm).build_rollout_data is SlimeAlgorithm.build_rollout_data:
            # The policy builder preserves the rows and their token lengths.
            projection = {
                "rollout_ids": payload["rollout_ids"],
                "external_step_sizes": payload["external_step_sizes"],
            }
            if self.batch_processor.args.use_dynamic_batch_size:
                projection["tokens"] = [row[1] for row in payload["samples"]]
            self.batch_processor.check_external_steps(projection, done)
        else:
            # A custom builder can change the projected rows. Use the same payload slices as training.
            for first, last in runs:
                steps = slime_payload_steps(payload, first, last, rollout_offsets=offsets)
                self.batch_processor.check_external_steps(
                    to_slime_rollout_data(steps, algorithm), 0, step_offset=first
                )
        # Warm-up counts rollouts. Neither input batches nor successful updates determine their number.
        if self.loaded_rollout_id is None and start.next_rollout_id is not None:
            self.next_rollout_id = start.next_rollout_id
        metrics: dict[str, Any] = {**prepared.metrics, **rollout_metrics}
        self.job_trained_steps = done
        try:
            for first, last in runs:
                if self.stopping(directory):
                    break
                # Only the job's last rollout has trained all the data that the objective's next state is for.
                if last == step_count:
                    objective, state = (parameters.objective if next_state else None), next_state
                else:
                    objective, state = start.objective, dict(start.algorithm_state)
                # Optimizer steps advance only a job's own schedule.
                next_schedule = None if schedule_state is None else schedule_state.advanced(last - first)
                steps = slime_payload_steps(payload, first, last, rollout_offsets=offsets)
                rollout = SlimeRound(self.next_rollout_id, last, schedule_state, next_schedule, objective, state)
                started = read_json(directory / ROLLOUT_FILE)
                if started is not None and started["step"] == last and started["rollout_id"] == self.loaded_rollout_id:
                    # A restart stopped the job after Megatron saved this rollout, which the workers loaded again.
                    # The job records that checkpoint instead of training the same data a second time.
                    rollout = replace(rollout, rollout_id=started["rollout_id"])
                    owned = self.storage.check_rollout_owner(job.job_id, rollout.rollout_id)
                    # The workers hold the trained rollout, also when the recording of its checkpoint fails.
                    self.job_trained_steps = last
                    schedule_state = self.recovered_schedule(rollout, owned, started)
                    rewards = to_slime_rollout_data(dict(steps), algorithm)["rewards"]
                    self.recover_rollout(job.job_id, directory, rollout, schedule_state, {}, reward=mean(rewards))
                    metrics.update(rollout_id=rollout.rollout_id, resumed=1)
                else:
                    write_json(directory / ROLLOUT_FILE, {"rollout_id": rollout.rollout_id, "step": last})
                    schedule_state = self.train_and_save(job, directory, rollout, steps)
                    metrics["rollout_id"] = rollout.rollout_id
                    if self.optimizer_restarted:
                        metrics["optimizer_restarted"] = 1
                        self.optimizer_restarted = False
                self.job_trained_steps = last
        except JobFailedWithMetricsError as exc:
            raise JobFailedWithMetricsError(
                str(exc), {**exc.metrics, "trained_steps": self.job_trained_steps}
            ) from exc
        except Exception:
            write_json(directory / DRIVER_ERROR_FILE, {"metrics": {"trained_steps": self.job_trained_steps}})
            raise
        metrics["trained_steps"] = self.job_trained_steps
        return metrics

    def recovered_schedule(
        self, rollout: SlimeRound, owned: bool, started: Mapping[str, Any]
    ) -> LearningRateScheduleState | None:
        """Use the confirmed schedule from the start or the intent recorded before the native save."""
        start_dir = self.starts_root / f"rollout_{rollout.rollout_id}"
        path = start_dir / START_STATE
        if self.starts_root.is_symlink() or start_dir.is_symlink() or path.is_symlink():
            raise RuntimeError(f"checkpoint start is unsafe: {path}")
        confirmed = None
        if "schedule_state" in started:
            confirmed = LearningRateScheduleState.from_dict(started["schedule_state"])
        if path.exists():
            if not owned or not path.is_file():
                raise RuntimeError(f"checkpoint start has no matching storage record: {path}")
            start = SlimeStart.read(start_dir)
            if (start.rollout_id, start.objective) != (rollout.rollout_id, rollout.objective):
                raise RuntimeError(f"checkpoint start has the wrong rollout or objective: {path}")
            recovered = start.schedule_state
            if confirmed is not None and confirmed != recovered:
                raise RuntimeError(f"checkpoint start disagrees with the confirmed schedule: {path}")
        elif confirmed is not None:
            recovered = confirmed
        else:
            # Legacy drivers did not persist the rank consensus before saving.
            return rollout.next_schedule
        if rollout.schedule_state is None:
            if recovered is None:
                return None
        elif (
            rollout.next_schedule is not None
            and recovered is not None
            and recovered.schedule == rollout.schedule_state.schedule
            and rollout.schedule_state.completed_steps
            <= recovered.completed_steps
            <= rollout.next_schedule.completed_steps
        ):
            return recovered
        raise RuntimeError(f"checkpoint start has invalid schedule progress: {path}")

    def train_and_save(
        self, job: TrainingJob, directory: Path, rollout: SlimeRound, payload: Mapping[str, Any]
    ) -> LearningRateScheduleState | None:
        """Train ``rollout``, save its checkpoint pair and record it as the job's checkpoint and the next start.

        ``payload`` is the payload of the rollout's optimizer steps, which the
        runner's algorithm trains. Storage
        admission bounds the checkpoints on disk, and retention never deletes
        the rollout that the workers hold. Return the schedule progress that
        the checkpoint records after the actor's successful updates.
        """
        algorithm = self.algorithm
        rollout_data = to_slime_rollout_data(dict(payload), algorithm)
        if self.score_centering is not None:
            # Torch, like the tensorization that follows; loaded only when the term is on.
            from reef.train.slime_backend.objectives.score_centering.heads import attach_sampler_heads

            attach_sampler_heads(rollout_data, payload, self.score_centering)
        algorithm.validate_payload(rollout_data)
        protected = set() if self.loaded_rollout_id is None else {self.loaded_rollout_id}
        with self.storage.admit(rollout_id=rollout.rollout_id, active_rollouts=protected) as storage_plan:
            if storage_plan["blocked"]:
                # The job fails; its data was consumed when Reef submitted it.
                raise RuntimeError(
                    f"checkpoint storage is full at step {rollout.step}: {'; '.join(storage_plan['reasons'])}"
                )
            saved_schedule = rollout.schedule_state
            algorithm_metrics = algorithm.prepare_rollout(rollout_data)
            if rollout.schedule_state != self.schedule_state:
                state = rollout.schedule_state
                rollout_data[WORKER_SWITCH_KEY] = {
                    "learning_rate_schedule_state": None if state is None else state.to_dict()
                }
            # Local batch processing preserves Slime's DP schedule and object-store transport: one Box per DP rank.
            packed = self.batch_processor.prepare_external_train_data(rollout_data)
            result = algorithm.train(
                rollout.rollout_id,
                packed,
                actor_group=self.group,
                critic_group=self.critic_group,
                resolve=self.resolve,
            )
            self.job_trained_steps = rollout.step
            metrics = next(
                (dict(value) for value in result.worker_results if isinstance(value, Mapping) and value), {}
            )
            per_rank = self.resolve(self.group.async_pop_metrics())
            rank_metrics = merge_rank_metrics(per_rank)
            rank_metrics.pop(OPTIMIZER_UPDATES_METRIC, None)
            metrics.update(rank_metrics)
            metrics.update(algorithm_metrics)
            metrics.update(result.durable_metrics)
            metrics.update(algorithm.rollout_metrics(rollout_data))
            if result.actor_trained:
                # The actor fetched the rollout's data, and with it any worker switch.
                self.schedule_state = rollout.schedule_state
                if rollout.schedule_state is not None:
                    planned_steps = len(rollout_data["external_step_sizes"])
                    updates = [rank.get(OPTIMIZER_UPDATES_METRIC) if rank is not None else None for rank in per_rank]
                    confirmed = updates[0] if updates else None
                    if (
                        len(updates) != self.group.world_size
                        or not isinstance(confirmed, int | float)
                        or not 0 <= confirmed <= planned_steps
                        or int(confirmed) != confirmed
                        or any(
                            not isinstance(count, int | float) or isinstance(count, bool) or count != confirmed
                            for count in updates
                        )
                    ):
                        raise RuntimeError("Actor ranks did not agree on a valid optimizer update count.")
                    completed_steps = int(confirmed)
                    saved_schedule = rollout.schedule_state.advanced(completed_steps)
                    if completed_steps:
                        rates = rollout.schedule_state.learning_rates(completed_steps)
                        metrics.update(learning_rate_metrics(rates, saved_schedule))
            if saved_schedule is not None:
                # A restart can see Megatron's tracker before it sees the start or the retention record.
                write_json(
                    directory / ROLLOUT_FILE,
                    {
                        "rollout_id": rollout.rollout_id,
                        "step": rollout.step,
                        "schedule_state": saved_schedule.to_dict(),
                    },
                )
            rewards = rollout_data["rewards"]
            self.save_rollout(job, directory, rollout, saved_schedule, metrics, mean(rewards))
        self.publish_rollout(job.job_id, rollout.rollout_id, rollout.step, new_save=True)
        return saved_schedule

    def recover_rollout(
        self,
        job_id: str,
        directory: Path,
        rollout: SlimeRound,
        schedule_state: LearningRateScheduleState | None,
        fallback_metrics: Mapping[str, object],
        *,
        reward: float | None,
    ) -> None:
        """Record and offer the same checkpoint a transfer-only retry may already have delivered."""
        publication = self.complete_recovered_rollout(
            job_id,
            rollout.rollout_id,
            reward=reward,
            schedule_state=None if schedule_state is None else schedule_state.to_dict(),
        )
        metrics = fallback_metrics
        if publication is not None:
            if (
                publication["step"] != rollout.step
                or not isinstance(publication["metrics"], Mapping)
                or publication["objective"] != rollout.objective
                or not same_checkpoint_state(publication["algorithm_state"], rollout.algorithm_state)
            ):
                raise ValueError("the recovered rollout disagrees with the checkpoint publication")
            # Keep a conflicting saved start or link intact for a transfer retry.
            check_publication_start(
                self.starts_root / f"rollout_{rollout.rollout_id}",
                self.storage.pair_paths(rollout.rollout_id)[0],
                SlimeStart(rollout.rollout_id, rollout.objective, rollout.algorithm_state, schedule_state),
                allow_missing=True,
            )
            metrics = publication["metrics"]
        self.record_rollout(
            directory, rollout, schedule_state, metrics, recovering_publication=publication is not None
        )
        self.publish_rollout(job_id, rollout.rollout_id, rollout.step)

    def complete_recovered_rollout(
        self,
        job_id: str,
        rollout_id: int,
        *,
        reward: float | None,
        schedule_state: Mapping[str, Any] | None,
    ) -> Mapping[str, object] | None:
        """Finish an earlier driver's save and return its journaled publication metadata, if present.

        When a Case-3 pre-save intent remains, hold the storage lock while checking the export,
        applying any required evictions, re-exporting the missing Hugging Face checkpoint from the
        already-loaded actor weights, and publishing the storage record so concurrent reconciliation
        cannot delete the in-progress export.
        """
        with self.storage.hold_lock():
            pending = self.storage.read_pending_intent()
            if pending is not None:
                if (pending["job_id"], pending["rollout_id"]) != (job_id, rollout_id):
                    raise RuntimeError(
                        f"rollout {pending['rollout_id']} of job {pending['job_id']} has an incomplete save; "
                        f"cannot finish rollout {rollout_id} of job {job_id}"
                    )
                if "publication" in pending and not same_checkpoint_state(pending["schedule_state"], schedule_state):
                    raise ValueError("the recovered schedule differs from the pending save")
                if not self.storage.is_hf_export_complete(rollout_id):
                    protected = (
                        {rollout_id} if self.loaded_rollout_id is None else {self.loaded_rollout_id, rollout_id}
                    )
                    storage_plan = self.storage.prepare_recovery_space(active_rollouts=protected)
                    if storage_plan["blocked"]:
                        raise RuntimeError(f"checkpoint storage is full: {'; '.join(storage_plan['reasons'])}")
                    if self.storage.read_pending_intent() is None:
                        raise RuntimeError(
                            f"pending save intent for rollout {rollout_id} of job {job_id} was discarded before export"
                        )
                    self.group.export_hf(rollout_id)
                self.storage.finish_pending_save(job_id, rollout_id)
                return pending.get("publication")
        record = self.storage.completed_record(job_id, rollout_id)
        if record is not None:
            if ("scheduler_samples" in record and "schedule_state" not in record) or (
                ("scheduler_samples" in record or "publication" in record)
                and not same_checkpoint_state(record.get("schedule_state"), schedule_state)
            ):
                raise ValueError("the job or recipe schedule differs from the published checkpoint")
            return record.get("publication")
        if schedule_state is None:
            self.storage.complete(job_id, rollout_id, reward=reward)
        else:
            self.storage.complete(job_id, rollout_id, reward=reward, schedule_state=schedule_state)
        return None

    def save_rollout(
        self,
        job: TrainingJob,
        directory: Path,
        rollout: SlimeRound,
        schedule_state: LearningRateScheduleState | None,
        metrics: Mapping[str, Any],
        reward: float | None,
    ) -> None:
        """Save the trained ``rollout``'s checkpoint pair, with ``reward`` for retention (None when the rollout
        reported none), and record it."""
        schedule = None if schedule_state is None else schedule_state.to_dict()
        self.storage.begin_save(
            job.job_id,
            rollout.rollout_id,
            reward=reward,
            schedule_state=schedule,
            publication=(
                {
                    "step": rollout.step,
                    "metrics": dict(metrics),
                    "objective": rollout.objective,
                    "algorithm_state": dict(rollout.algorithm_state),
                }
                if self.publish_checkpoint is not None
                else None
            ),
        )
        self.group.save_model(rollout.rollout_id, force_sync=True)
        if self.critic_group is not None and critic_checkpoint_due(
            rollout.rollout_id, self.storage.critic_save_interval
        ):
            # The critic's weights and optimizer persist beside the actor's, so the value head survives a restart.
            # No Hugging Face export: the critic never serves.
            self.critic_group.save_model(rollout.rollout_id, force_sync=True)
        self.storage.record_saved(
            job.job_id,
            rollout.rollout_id,
            reward=reward,
            schedule_state=schedule,
        )
        self.record_rollout(directory, rollout, schedule_state, metrics)

    def run_dataset(
        self,
        job: TrainingJob,
        directory: Path,
        settings: DatasetSettings,
        save_interval: int | None,
        resume_step: int = 0,
    ) -> Mapping[str, Any]:
        """Train a dataset job with Slime's own loop: ``epochs`` passes over the dataset, in rollouts that Slime generates."""
        if self.rollout_group is None:
            raise RuntimeError("a dataset job rolls out on Slime's serving session, which this runner lacks")
        if resume_step and (
            self.args.rollout_function_path != SLIME_SYNC_ROLLOUT_PATH
            or self.args.partial_rollout
            or self.args.dynamic_sampling_filter_path
            or self.args.over_sampling_batch_size not in (None, self.args.rollout_batch_size)
        ):
            raise ValueError("resume_step requires a fixed number of prompts per rollout")
        done = self.resume_slime_loop(job, directory) or resume_step
        write_json(
            self.root / DATASET_FILE,
            {"job_id": job.job_id, "path": str(settings.path), "skip_rollouts": done, "token": uuid.uuid4().hex},
        )
        total = self.rollout_group.rollouts_per_epoch() * settings.epochs
        if total == 0:
            raise ValueError(f"the dataset {settings.path} holds fewer prompts than one rollout batch")
        if done > total:
            raise ValueError(f"resume_step {done} exceeds the plan of {total} rollouts")
        return {"dataset_rollouts": total, **self.run_slime_loop(job, directory, done, total, save_interval)}

    def run_task_job(
        self, job: TrainingJob, directory: Path, settings: HarborSettings, save_interval: int | None
    ) -> Mapping[str, Any]:
        """Train a task job with Slime's own loop, whose generate step runs one Harbor rollout of each sample's task.

        The job trains every task at least once: the last rollout's batch wraps to the first tasks when the tasks do
        not fill it, as Slime's data source wraps to its next epoch.
        """
        done = self.resume_slime_loop(job, directory)
        tasks = tuple(
            # The task's path keeps its links: prepared task images name each task by its os.path.abspath.
            (task_name(item), os.path.abspath(item.task_path))
            for item in job.data.read().samples
            if isinstance(item, TaskSample)
        )
        source = TaskJobSource(
            job.job_id, uuid.uuid4().hex, tasks, settings, str(directory.resolve()), self.train_timeout_s, done
        )
        write_json(self.root / DATASET_FILE, source.to_record())
        total = math.ceil(len(tasks) / self.args.rollout_batch_size)
        metrics = self.run_slime_loop(job, directory, done, total, save_interval, source)
        names = [name for name, _ in tasks]
        return {"task_rollouts": total, **metrics, **task_job_metrics(names, read_task_rollout_results(directory))}

    def resume_slime_loop(self, job: TrainingJob, directory: Path) -> int:
        """The job's rollouts of Slime's own loop that trained before this driver.

        ``ValueError``: the workers do not hold the job's start or its last checkpoint. A rollout that Megatron saved
        before a restart stopped the job is recorded here.
        """
        saved = self.saved(directory)
        started = read_json(directory / ROLLOUT_FILE)
        recorded = saved[-1].step if saved else 0
        if started is not None and started["rollout_id"] == self.loaded_rollout_id and started["step"] > recorded:
            # A restart stopped the job after Megatron saved this rollout, which the workers loaded again.
            rollout = SlimeRound(started["rollout_id"], started["step"], None, None, None, {})
            reward = started.get("reward")
            metrics: dict[str, Any] = {"resumed": 1}
            if "reward_metrics" in started:
                metrics.update(rollout_reward_metrics(started["reward_metrics"]))
            elif reward is not None:
                # Older drivers stored only the whole-batch score, or no reward at all.
                metrics["rollout/raw_reward"] = reward
            try:
                self.recover_rollout(job.job_id, directory, rollout, None, metrics, reward=reward)
            except Exception:
                # The workers hold the trained rollout, also when the recording of its checkpoint fails.
                write_json(directory / DRIVER_ERROR_FILE, {"metrics": {"trained_steps": started["step"]}})
                raise
            return started["step"]
        held = SlimeStart.read(Path(saved[-1].path if saved else job.start))
        self.check_held_weights(held.rollout_id, job.start)
        if held.next_rollout_id is not None:
            self.next_rollout_id = held.next_rollout_id
        return recorded

    def run_slime_loop(
        self,
        job: TrainingJob,
        directory: Path,
        done: int,
        total: int,
        save_interval: int | None,
        tasks: TaskJobSource | None = None,
    ) -> dict[str, Any]:
        """Train the job's rollouts ``done`` to ``total`` of Slime's own loop: rollouts that Slime generates and trains.

        Each rollout runs Slime's sequence: the engines take the workers' weights, generate the rollout and release
        their memory, and the workers train it. Every ``save_interval`` rollouts (None: only the last) and the last
        save a checkpoint, whose step counts the job's rollouts. With ``tasks``, a rollout whose cumulative unscored
        fraction (including earlier resumed drivers) exceeds ``tasks.harbor.max_failed_fraction`` raises
        ``TooManyRolloutsFailedError`` before training (``check_rollout_failure_rate``) while preserving any earlier
        saved checkpoints. When an earlier driver recorded the result count of a generated rollout in
        ``ROLLOUT_FILE`` and stopped before it decided this, the loop decides it before it generates another. Before
        that record, the loop cannot tell the results of a generated rollout from those of a rollout that did not
        finish, so they decide nothing until the next rollout of the loop is generated. A rollout whose prompt groups
        cannot train fails the job with ``JobFailedWithMetricsError`` (``check_rollout_can_train``).
        ``metrics["trained_steps"]`` reports the completed rollout count of the job, including when the loop raises
        ``JobFailedWithMetricsError``; on any other ``Exception``, the loop writes
        ``{"metrics": {"trained_steps": trained_steps}}`` to ``DRIVER_ERROR_FILE`` before re-raising. A resumed loop
        counts from the last saved checkpoint (``done``): the steps that a stopped driver trained after that checkpoint
        ended with it.

        If sync or generation raises an ``Exception``, attempt engine release before re-raising that failure and
        log any release failure. If a non-``Exception`` ``BaseException`` (such as ``SystemExit`` or
        ``KeyboardInterrupt``) interrupts sync or generation, mark the rollout group as interrupted and skip the
        blocking release so closing terminates the busy manager immediately. After successful generation, a release
        failure stops the rollout before training.
        """
        if self.rollout_group is None:
            raise RuntimeError("Slime's own loop rolls out on the serving session, which this runner lacks")
        interval = save_interval or total
        metrics: dict[str, Any] = {}
        if done and (saved := self.saved(directory)):
            metrics.update(rollout_reward_metrics(saved[-1].metrics))
        results_offset = 0
        all_results: list[TaskRolloutResult] = []
        trained_steps = done
        try:
            if tasks is not None:
                remove_unfinished_rollout_row(directory)
                earlier, results_offset = read_task_rollout_results_since(directory, results_offset)
                all_results.extend(earlier)
                started = read_json(directory / ROLLOUT_FILE)
                # An earlier driver can stop after it generated a rollout and before it recorded a refusal. The results
                # of a rollout that it did not finish decide nothing: the first of them can all be failures.
                if started is not None and len(all_results) >= started.get("result_count", math.inf):
                    check_rollout_failure_rate(
                        all_results,
                        max_failed_fraction=tasks.harbor.max_failed_fraction,
                        task_names=[name for name, _ in tasks.tasks],
                    )
            for index in range(done, total):
                if self.stopping(directory):
                    break
                rollout_id = self.next_rollout_id
                step = index + 1
                try:
                    self.rollout_group.sync(self.group)
                    # Generation has side effects, such as task sandboxes. The component reads this file and does not
                    # run a job again whose driver failed after it.
                    write_json(directory / ROLLOUT_FILE, {"rollout_id": rollout_id, "step": step})
                    data = self.rollout_group.generate(rollout_id)
                except Exception:
                    try:
                        self.rollout_group.release()
                    except BaseException:
                        logging.getLogger(__name__).exception("could not release Slime rollout engines")
                    raise
                except BaseException:
                    self.rollout_group.mark_generation_interrupted()
                    raise
                self.rollout_group.release()
                if tasks is not None:
                    appended, results_offset = read_task_rollout_results_since(directory, results_offset)
                    all_results.extend(appended)
                    write_json(
                        directory / ROLLOUT_FILE,
                        {"rollout_id": rollout_id, "step": step, "result_count": len(all_results)},
                    )
                    new_results = [result for result in appended if result.token == tasks.token]
                    check_rollout_failure_rate(
                        all_results,
                        max_failed_fraction=tasks.harbor.max_failed_fraction,
                        task_names=[name for name, _ in tasks.tasks],
                    )
                    try:
                        check_rollout_can_train(new_results, group_size=2 if has_group_baseline(self.args) else 1)
                    except RuntimeError as exc:
                        # The job stops on its rollouts, not on a failure of its processes: it reports what it trained.
                        raise JobFailedWithMetricsError(
                            str(exc), untrained_rollout_metrics([name for name, _ in tasks.tasks], all_results)
                        ) from exc
                    # Two finite scores can overflow a float sum even when their mean fits.
                    task_reward = mean(result.reward for result in new_results if result.reward is not None)
                else:
                    task_reward = None
                self.resolve(self.group.async_train(rollout_id, data))
                trained_steps = step
                if self.optimizer_restarted:
                    metrics["optimizer_restarted"] = 1
                    self.optimizer_restarted = False
                rollout_metrics = merge_rank_metrics(self.resolve(self.group.async_pop_metrics()))
                # Workers that keep an earlier job's schedule report their update count; this loop has no schedule.
                rollout_metrics.pop(OPTIMIZER_UPDATES_METRIC, None)
                if task_reward is not None:
                    rollout_metrics["rollout/raw_reward"] = task_reward
                metrics.update(rollout_metrics)
                if step % interval and step != total:
                    self.next_rollout_id = rollout_id + 1
                    continue
                rollout = SlimeRound(rollout_id, step, None, None, None, {})
                # Workers that report no reward give the checkpoint none: a reward of 0 would rank it among the scored
                # checkpoints under the ``best_reward`` retention policy.
                raw_reward = rollout_metrics.get("rollout/raw_reward")
                reported = raw_reward if raw_reward is not None else rollout_metrics.get("rollout/rewards")
                if task_reward is None:
                    # Keep the full-batch diagnostic. Older workers only report that mean.
                    reported = rollout_metrics.get("rollout/trained_reward", reported)
                reward = None if reported is None else float(reported)
                protected = set() if self.loaded_rollout_id is None else {self.loaded_rollout_id}
                with self.storage.admit(rollout_id=rollout_id, active_rollouts=protected) as storage_plan:
                    if storage_plan["blocked"]:
                        raise RuntimeError(
                            f"checkpoint storage is full at step {step}: {'; '.join(storage_plan['reasons'])}"
                        )
                    # Local saves without a publication hook have no other copy of the reward diagnostics.
                    write_json(
                        directory / ROLLOUT_FILE,
                        {
                            "rollout_id": rollout_id,
                            "step": step,
                            "reward": reward,
                            "reward_metrics": rollout_reward_metrics(rollout_metrics),
                        },
                    )
                    self.save_rollout(job, directory, rollout, None, rollout_metrics, reward)
                self.publish_rollout(job.job_id, rollout_id, step, new_save=True)
                metrics["rollout_id"] = rollout_id
        except TooManyRolloutsFailedError as exc:
            raise TooManyRolloutsFailedError(str(exc), {**exc.metrics, "trained_steps": trained_steps}) from exc
        except JobFailedWithMetricsError as exc:
            raise JobFailedWithMetricsError(str(exc), {**exc.metrics, "trained_steps": trained_steps}) from exc
        except Exception:
            write_json(directory / DRIVER_ERROR_FILE, {"metrics": {"trained_steps": trained_steps}})
            raise
        metrics["trained_steps"] = trained_steps
        return metrics

    def record_rollout(
        self,
        directory: Path,
        rollout: SlimeRound,
        schedule_state: LearningRateScheduleState | None,
        metrics: Mapping[str, Any],
        *,
        recovering_publication: bool = False,
    ) -> None:
        """Record the saved ``rollout`` as the job's checkpoint at ``rollout.step`` and as the next start, which
        records ``schedule_state`` and the rollout's objective state."""
        hf = Path(self.args.save_hf.format(rollout_id=rollout.rollout_id))
        if hf.is_symlink() or not hf.is_dir():
            raise RuntimeError(f"checkpoint is missing or unsafe: {hf}")
        self.next_rollout_id = max(self.next_rollout_id, rollout.rollout_id + 1)
        component_root = directory.parent.parent if directory.parent.name == JOBS_DIRECTORY else self.root
        start_dir, artifact_dir = write_rollout_start(
            self.starts_root,
            hf,
            rollout,
            schedule_state,
            lora=self.lora,
            component_root=component_root,
            keep_link=recovering_publication and (hf / PUBLISHED_START).exists(),
        )
        self.loaded_rollout_id = rollout.rollout_id
        self.save_checkpoint(directory, SavedCheckpoint(rollout.step, str(start_dir), str(artifact_dir), metrics))

    def resolve(self, value: Any) -> Any:
        return resolve(value, timeout=self.train_timeout_s)


class SlimeWorkers:
    """The runner of one driver and all that its start takes: the Ray session, the GPUs and the serving session.

    Values: ``resources``, ``rollout_group`` and ``runner`` are what ``start`` took so far, each None before that.
    ``is_released`` is False from the moment before ``start`` takes something until a complete ``close``. While it
    is False, workers can still use the GPUs.
    Purpose: a caller makes this object before it starts anything. Then ``close`` releases what ``start`` took also
    when ``start`` fails, or when a signal interrupts it or the return of its runner.
    """

    def __init__(self) -> None:
        self.resources: SlimeDeploymentResources | None = None
        self.rollout_group: SlimeRolloutGroup | None = None
        self.runner: SlimeJobRunner | None = None
        self.is_released = True
        self.has_closed = False

    def start(
        self,
        settings: SlimeSettings,
        job: TrainingJob,
        directory: Path,
        *,
        serving: bool = False,
        publish_checkpoint: CheckpointPublisher | None = None,
    ) -> SlimeJobRunner:
        """Prepare the arguments, place the job, start its workers (and engines) and return the runner.

        The workers train the loss family of the job's objective (``objective_loss_family``), with the arguments of
        that family and the job's ``options`` and ``algorithm_options`` (``job_slime_arguments``). They load the
        checkpoint that ``job``, whose directory is ``directory``, continues (``continued_rollout_id``), with its
        optimizer state as the job's ``load_optimizer_state`` decides.

        With ``serving``, and arguments that give the rollout engines GPUs, the driver creates or attaches to the
        component's Slime serving session (``SlimeRolloutGroup``), which holds the GPUs and the engines across jobs,
        and trains on its placements; otherwise it places the job with Slime's own placement and starts no engines.
        The engines start before the workers, as in Slime's own training loop: colocated engines take their GPU
        memory and release it before the workers load the model on the same GPUs.

        A failed start leaves the release to ``close``.
        """
        parameters = SlimeJobParameters.from_parameters(job.parameters, is_submitted=True)
        family = objective_loss_family(parameters.objective)
        args, loss_family_config, retention = job_slime_arguments(settings, family, parameters)
        if publish_checkpoint is not None and args.megatron_lora_rank:
            raise ValueError("checkpoint publication requires full weights")
        storage = prepare_checkpoint_storage(args, retention, jobs_root=directory.parent, reconcile=True)
        selected = continued_rollout_id(job, directory, storage.megatron_root)
        pending = storage.read_pending_intent()
        if pending is not None and (pending["job_id"], pending["rollout_id"]) != (job.job_id, selected):
            raise RuntimeError(
                f"rollout {pending['rollout_id']} of job {pending['job_id']} has an incomplete save; "
                f"cannot start job {job.job_id} until that job finishes it"
            )
        load_start_checkpoint(args, selected, parameters.load_optimizer_state)
        if selected is None:
            set_startup_schedule(args, SlimeStart.read(Path(job.start)).scheduler_samples)
        with_engines = serving and bool(args.rollout_num_gpus)
        runtime_env = job_runtime_env()
        if with_engines:
            runtime_env["env_vars"][SGLANG_PLUGIN_ENV] = "1"
        resources = SlimeDeploymentResources(
            args,
            ray_address=settings.ray_address,
            namespace=settings.namespace,
            runtime_env=runtime_env,
            place=not with_engines,
        )
        self.resources = resources
        self.is_released = False
        resources.start()
        # Imported here: the worker class loads torch, Megatron and Slime's Ray actor.
        from reef.train.slime_backend.reef_adapters.megatron.lora import megatron_lora_enabled
        from reef.train.slime_backend.reef_adapters.megatron.train_actor import ReefMegatronTrainRayActor

        if with_engines:
            # The component's save root records its one serving session: the job's directory is in its jobs.
            root = directory.parent.parent
            is_rollout = parameters.dataset is not None or parameters.harbor is not None
            serving_args = serving_session_args(args, is_rollout=is_rollout, family=family)
            lease = serving_record(serving_args, root)
            self.rollout_group = SlimeRolloutGroup.start(serving_args, lease, serving_file=root / SERVING_FILE)
            resources.adopt(self.rollout_group.placements)
        actor_group, critic_group = create_train_groups(
            args,
            resources.placement_groups,
            actor_cls=ReefMegatronTrainRayActor,
            train_timeout_s=settings.train_timeout_s,
        )
        if self.rollout_group is not None:
            actor_group.set_rollout_manager(self.rollout_group.manager)
        self.runner = SlimeJobRunner(
            args,
            actor_group,
            critic_group,
            batch_processor=TrainingBatchProcessor(args, actor_group.train_parallel_config),
            storage=storage,
            lora=megatron_lora_enabled(args),
            loss_family=loss_family_reference(family),
            loss_family_config=loss_family_config,
            score_centering=settings_from_args(args),
            train_timeout_s=settings.train_timeout_s,
            resources=resources,
            rollout_group=self.rollout_group,
            publish_checkpoint=publish_checkpoint,
        )
        return self.runner

    def close(self) -> None:
        """Release what ``start`` took. Only the first call does something.

        An error or an interruption leaves ``is_released`` False, because a second release could not confirm more. An
        error of the algorithm's own ``close`` is only logged (``SlimeJobRunner.close_resources``).
        """
        if self.has_closed:
            return
        self.has_closed = True
        if self.runner is not None:
            self.runner.close()
        else:
            errors = CloseErrors()
            if self.rollout_group is not None:
                errors.attempt(self.rollout_group.close)
            if self.resources is not None:
                errors.attempt(self.resources.close)
            errors.raise_first()
        self.is_released = True


def start_slime_runner(
    settings: SlimeSettings,
    job: TrainingJob,
    directory: Path,
    *,
    serving: bool = False,
    publish_checkpoint: CheckpointPublisher | None = None,
) -> SlimeJobRunner:
    """Start the workers of ``job`` (``SlimeWorkers.start``) and return the runner, which the caller closes.

    For full weights, an optional synchronous publisher takes the job ID and each saved checkpoint.
    It owns its timeout, cancellation and retries by job ID and step. Raise to stop the job and retain the export.
    A failed start releases what it took and raises its error, or the error of that release.
    """
    workers = SlimeWorkers()
    try:
        return workers.start(settings, job, directory, serving=serving, publish_checkpoint=publish_checkpoint)
    except BaseException:
        workers.close()
        raise


def serving_record(args: SlimeArguments, root: Path) -> str:
    """The process lease of the serving session of ``args``: the recorded one while the session runs, else a new one.

    ``root`` is the component's save root, whose ``SERVING_FILE`` records its one session. Each scenario's save root
    has a session of its own, which holds the rollout engines' GPUs. So the recorded session is disposed and its
    processes are retired before a new lease replaces its record when the session name changes, when its rollout
    configuration digest changes, when an interrupted colocated driver marked ``needs_dispose``, or when its owner
    already ended: a disposal that did not end can have left processes. A legacy record without ``config_digest``
    is disposed and replaced once. If this fails, the call raises, and the record stays for the next one.
    A new lease is recorded before the session starts, so the component disposes a session whose driver failed while
    starting it. A save root serves one deployment: a second one would attach to the running session under the same
    lease.

    A component's driver holds the lock of the drivers (``DRIVER_LOCK_FILE``) until it ends, so no driver and no
    disposal of another component changes the record or the session meanwhile. A process without a component
    (``start_single_job``) takes no lock, and must be the only one that uses its save root.
    """
    session = serving_session(args)
    digest = serving_config_digest(args)
    record = read_json(root / SERVING_FILE)
    if record is not None:
        if (
            record["session"] == session
            and not record.get("needs_dispose")
            and record.get("config_digest") == digest
            and serving_exists(session)
        ):
            return record["lease"]
        dispose_serving(record["session"], SERVING_DISPOSE_TIMEOUT_S)
        retire_lease(record["lease"], [])
    lease = uuid.uuid4().hex
    write_json(root / SERVING_FILE, {"session": session, "lease": lease, "config_digest": digest})
    return lease


def dispose_component_serving(
    root: Path, lease: str, *, ray_address: str, namespace: str, timeout_s: float, keeps_record: bool
) -> None:
    """Dispose the serving session that ``root``'s ``SERVING_FILE`` records under ``lease``, and retire its processes.

    A record with another lease is a later session, which can have the same name, and stays. The process holds the
    lock of the drivers until it ends (``SlimeTrainingComponent.dispose_session``), so no other component's driver
    starts or reuses a session before the record is gone. The component's own driver shares the lock. While that one
    still runs, the caller sets ``keeps_record``, and the call leaves the file as it is. The record goes last, so it
    also stays when a step fails or the process ends before.
    """
    import ray

    record = read_json(root / SERVING_FILE)
    if record is None or record["lease"] != lease:
        return
    ray.init(address=ray_address, namespace=namespace)
    try:
        dispose_serving(record["session"], timeout_s)
        retire_lease(lease, [])
    finally:
        ray.shutdown()
    if not keeps_record:
        (root / SERVING_FILE).unlink()


__all__ = [
    "SlimeJobRunner",
    "SlimeWorkers",
    "dispose_component_serving",
    "serving_record",
    "start_slime_runner",
]
