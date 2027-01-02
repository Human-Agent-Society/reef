"""Driver-process Slime job runner: worker groups and rollout serving sessions.

``reef.train.slime_backend.driver`` imports this module inside the job's driver process. The server-side
``SlimeTrainingComponent`` lives in ``reef.train.slime_backend.component``.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from reef.core.closing import CloseErrors
from reef.execution.executor.placement import OPTIONAL_HOST_CACHE_ENV
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.slime_backend.arguments import job_slime_arguments
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.jobs import continued_rollout_id, objective_loss_family
from reef.train.slime_backend.objectives.loss_families import loss_family_reference
from reef.train.slime_backend.objectives.score_centering import settings_from_args
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.publication import CheckpointPublisher
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
from reef.train.slime_backend.reef_adapters.startup import job_runtime_env, load_start_checkpoint, set_startup_schedule
from reef.train.slime_backend.reef_adapters.train_groups import create_train_groups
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
from reef.train.slime_backend.settings import SlimeSettings
from reef.train.slime_backend.training_loop import SlimeJobRunner

#: How long each actor of a serving session may take to stop before a new session replaces it, in seconds.
SERVING_DISPOSE_TIMEOUT_S = 120.0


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
            runtime_env["env_vars"][OPTIONAL_HOST_CACHE_ENV] = str(int(args.reef_optional_host_cache))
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
    "SlimeWorkers",
    "dispose_component_serving",
    "serving_record",
    "start_slime_runner",
]
