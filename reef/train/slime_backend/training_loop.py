"""Trajectory, dataset and task training on the workers held by one Slime driver.

Worker creation and serving leases belong to runner. Each successful checkpoint
advances this runner's loaded rollout and can be replayed after a driver restart.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import mean
from typing import Any

from reef.core.closing import CloseErrors, close_after_failure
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
from reef.train.slime_backend.checkpoints import (
    JOBS_DIRECTORY,
    PUBLISHED_START,
    SlimeRound,
    SlimeStart,
    write_rollout_start,
)
from reef.train.slime_backend.dataset import DATASET_FILE, DatasetSettings
from reef.train.slime_backend.generated_results import GeneratedResults, drop_untrained_groups
from reef.train.slime_backend.jobs import DRIVER_ERROR_FILE, ROLLOUT_FILE, SlimeJobs
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.native import SLIME_SYNC_ROLLOUT_PATH
from reef.train.slime_backend.objectives.score_centering import ScoreCentering
from reef.train.slime_backend.parameters import SlimeHarborSettings, SlimeJobParameters
from reef.train.slime_backend.preparation import prepare_slime_job, slime_payload_steps, to_slime_rollout_data
from reef.train.slime_backend.publication import CheckpointPublisher, check_publication_start, publish_saved_checkpoint
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import WORKER_SWITCH_KEY, TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.train_groups import (
    DEFAULT_TRAIN_TIMEOUT_S,
    SlimeTrainGroup,
    merge_rank_metrics,
    role_arguments,
)
from reef.train.slime_backend.reef_adapters.training_job.catalog import publication_step, same_checkpoint_state
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    checkpoint_record_path,
    critic_checkpoint_due,
    is_optimizer_state_loaded,
    latest_megatron_iteration,
    latest_saved_rollout,
)
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from reef.train.slime_backend.reef_adapters.worker_hooks import OPTIMIZER_UPDATES_METRIC
from reef.train.slime_backend.resources import SlimeDeploymentResources
from reef.train.slime_backend.rollout_group import SlimeRolloutGroup
from reef.train.slime_backend.rollout_state import RolloutCursorState, TaskBatch, TaskJobSource, task_batch_count
from reef.train.slime_backend.rollouts import overlaps_training
from reef.train.slime_backend.trajectory_plan import confirmed_updates, recovered_schedule, trajectory_batches
from reef.train.task_rollouts import TooManyRolloutsFailedError, task_name

logger = logging.getLogger(__name__)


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
        self.resolve = partial(resolve, timeout=train_timeout_s)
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
        # A job that continues an earlier rollout saves after the latest one, so no two rollouts share an ID.
        latest = latest_saved_rollout(storage.megatron_root)
        if latest is not None:
            self.next_rollout_id = max(self.next_rollout_id, latest + 1)

    @property
    def reports_export_first(self) -> bool:
        """Whether a job reports a checkpoint before its Megatron save (``save_rollout``).

        A publisher gets only complete pairs, an adapter's save is short, and stateless Adam keeps its schedule in the
        Megatron checkpoint. A job that requires the optimizer state cannot continue an export.
        """
        return (
            self.publish_checkpoint is None
            and not self.lora
            and not getattr(self.args, "use_stateless_adam", False)
            and not getattr(self.args, "reef_load_optimizer_state", None)
        )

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
            return self.run_task_job(
                job, directory, parameters.harbor, parameters.save_interval, parameters.resume_step
            )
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
            rollout_metrics.update(rendered.sources.metrics())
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
        runs, offsets = trajectory_batches(
            payload,
            algorithm,
            self.batch_processor,
            done=done,
            interval=interval,
            missing_warmup_position=self.loaded_rollout_id is None
            and bool(self.critic_only_steps)
            and start.next_rollout_id is None,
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
                    schedule_state = recovered_schedule(self.starts_root, rollout, owned, started)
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
                    completed_steps = confirmed_updates(per_rank, self.group.world_size, planned_steps)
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
                or not same_checkpoint_state(publication.get("rollout_cursor"), rollout.rollout_cursor)
            ):
                raise ValueError("the recovered rollout disagrees with the checkpoint publication")
            # Keep a conflicting saved start or link intact for a transfer retry.
            check_publication_start(
                self.starts_root / f"rollout_{rollout.rollout_id}",
                self.storage.pair_paths(rollout.rollout_id)[0],
                SlimeStart(
                    rollout.rollout_id,
                    rollout.objective,
                    rollout.algorithm_state,
                    schedule_state,
                    rollout_cursor=rollout.rollout_cursor,
                ),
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
        reported none), and record it.

        With ``reports_export_first``, the job reports the checkpoint as soon as its export is durable, so Reef can
        serve it during the Megatron save. If that save is lost, the export is the checkpoint (``recover_intent``).
        """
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
                    **({} if rollout.rollout_cursor is None else {"rollout_cursor": dict(rollout.rollout_cursor)}),
                }
                if self.publish_checkpoint is not None
                else None
            ),
        )
        if self.reports_export_first:
            self.group.export_version(rollout.rollout_id)
            self.record_rollout(directory, rollout, schedule_state, metrics)
            self.group.save_training_state(rollout.rollout_id)
        else:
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
        if not self.reports_export_first:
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
        self,
        job: TrainingJob,
        directory: Path,
        settings: SlimeHarborSettings,
        save_interval: int | None,
        resume_step: int = 0,
    ) -> Mapping[str, Any]:
        """Train a task job with Slime's own loop, whose generate step runs one Harbor rollout of each sample's task.

        The job trains every task at least once: the last rollout's batch wraps to the first tasks when the tasks do
        not fill it, as Slime's data source wraps to its next epoch. When the rollouts overlap training
        (``overlaps_training``), the job continues from the cursor of its last checkpoint (``task_cursor``).
        """
        done = self.resume_slime_loop(job, directory) or resume_step
        tasks = tuple(
            # The task's path keeps its links: prepared task images name each task by its os.path.abspath.
            (task_name(item), os.path.abspath(item.task_path))
            for item in job.data.read().samples
            if isinstance(item, TaskSample)
        )
        total = task_batch_count(len(tasks), self.args.rollout_batch_size)
        if done > total:
            raise ValueError(f"resume_step {done} exceeds the plan of {total} rollouts")
        drop_untrained_groups(directory, done)
        source = TaskJobSource(
            job.job_id,
            uuid.uuid4().hex,
            tasks,
            settings,
            str(directory.resolve()),
            self.train_timeout_s,
            done,
            self.task_cursor(job, directory, done, len(tasks)) if overlaps_training(self.args) else None,
        )
        write_json(self.root / DATASET_FILE, source.to_record())
        metrics = self.run_slime_loop(job, directory, done, total, save_interval, source)
        return {"task_rollouts": total, **metrics}

    def task_cursor(self, job: TrainingJob, directory: Path, done: int, task_count: int) -> RolloutCursorState:
        """Where an overlapping task job goes on after ``done`` steps: the cursor that its last checkpoint recorded.

        ``ValueError``: the checkpoint records no cursor, or one that did not finish exactly the groups of ``done``
        steps, so the job would drop or repeat a group.
        """
        if not done:
            return RolloutCursorState()
        saved = self.saved(directory)
        start = saved[-1].path if saved else job.start
        record = SlimeStart.read(Path(start)).rollout_cursor
        if record is None:
            raise ValueError(f"{start} records no rollout cursor, so an overlapping task job cannot continue from it")
        cursor = RolloutCursorState.from_record(record)
        finished = cursor.finished(task_count)
        if finished != done * self.args.rollout_batch_size:
            raise ValueError(
                f"{start} records {finished} finished task groups, not the {done * self.args.rollout_batch_size} of "
                f"{done} steps"
            )
        return cursor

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
            rollout = SlimeRound(
                started["rollout_id"], started["step"], None, None, None, {}, started.get("rollout_cursor")
            )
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
        trained_steps = done
        try:
            progress = None if tasks is None else GeneratedResults(directory, tasks)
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
                    close_after_failure(self.rollout_group.release)
                    raise
                except BaseException:
                    self.rollout_group.mark_generation_interrupted()
                    raise
                self.rollout_group.release()
                batch = None
                group_ages: dict[str, float] = {}
                if tasks is not None and overlaps_training(self.args):
                    batch = TaskBatch.read(directory, token=tasks.token, rollout_id=rollout_id)
                cursor = None if batch is None else batch.cursor
                task_reward = None if progress is None else progress.record(rollout_id, step, self.args, batch)
                weight_version = None if batch is None else self.rollout_group.weight_version()
                self.resolve(self.group.async_train(rollout_id, data))
                trained_steps = step
                if progress is not None and batch is not None:
                    group_ages = progress.record_groups(batch, step, weight_version)
                if self.optimizer_restarted:
                    metrics["optimizer_restarted"] = 1
                    self.optimizer_restarted = False
                rollout_metrics = merge_rank_metrics(self.resolve(self.group.async_pop_metrics()))
                # Workers that keep an earlier job's schedule report their update count; this loop has no schedule.
                rollout_metrics.pop(OPTIMIZER_UPDATES_METRIC, None)
                if task_reward is not None:
                    rollout_metrics["rollout/raw_reward"] = task_reward
                rollout_metrics.update(group_ages)
                metrics.update(rollout_metrics)
                if step % interval and step != total:
                    self.next_rollout_id = rollout_id + 1
                    continue
                rollout = SlimeRound(rollout_id, step, None, None, None, {}, cursor)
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
                            **({} if cursor is None else {"rollout_cursor": cursor}),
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
        if progress is not None:
            metrics.update(progress.final_metrics())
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
