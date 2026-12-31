"""Optional W&B provider for Reef's scenario experiment contract.

Importing this module does not import :mod:`wandb`; the dependency is loaded
only when an enabled tracker binds its first scenario.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import partial
from numbers import Real
from pathlib import Path
from threading import RLock, current_thread
from typing import Any, Literal

from reef.core.artifact_selection import ArtifactSelection
from reef.core.config import config_metadata, config_option, folded_keys
from reef.core.work.training import ExperimentRun
from reef.observability.base import (
    ExperimentLogger,
    ExperimentTracker,
    TrainFromExperimentEvent,
    TrainingExperimentContext,
    TrainingExperimentEvent,
)

logger = logging.getLogger(__name__)

#: ``event.metrics`` key carrying a training job's per-optimizer-step metric
#: dicts (the Slime backend fills it; see ``worker_hooks.WORKER_STEP_METRICS_KEY``).
OPTIMIZER_STEPS_KEY = "train_steps"
#: Run-summary key of the run-wide optimizer-step counter behind ``step/*`` (``step/step``).
OPTIMIZER_STEP_COUNTER = "reef/optimizer_steps"

WandbMode = Literal["online", "offline", "disabled"]
_SECRET_KEY_PARTS = ("api_key", "apikey", "credential", "password", "secret", "token")
_UNSAFE_TRAINING_FIELDS = frozenset({"slime_flags", "wandb"})
_METRIC_NAMESPACE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
#: The seconds after a failed ``wandb.init`` before the next event tries to open the run again.
INIT_RETRY_BACKOFF_SECONDS = 300.0


@dataclass(frozen=True, slots=True)
class WandbSettings:
    """The settings of the ``observability.wandb`` section.

    Values: ``enabled`` and ``upload_checkpoints`` are bools. ``mode`` is ``online``, ``offline`` or ``disabled``.
    ``project`` is a non-empty string. ``entity``, ``group_prefix``, ``name_prefix`` and ``directory`` are None
    or non-empty strings. ``tags`` is a tuple of distinct non-empty strings. No string has surrounding space.
    The constructor strips the strings, reads a blank optional string as None and a blank or null ``project``
    as ``reef``, drops repeated tags, and refuses other values with ``ValueError``.
    Purpose: ``from_mapping`` parses it from the section; ``WandbExperimentTracker`` reads it.
    """

    enabled: bool = config_option(False, help="Turn on W&B experiment tracking.")
    project: str = config_option("reef", help="W&B project of the runs.")
    entity: str | None = config_option(
        None, help="W&B entity (user or team) of the runs. Reef needs it to give the URL of an offline run."
    )
    group_prefix: str | None = config_option(
        None,
        help=(
            "Prefix of each scenario's W&B group. The group is <group-prefix>/<scenario>; without a prefix it "
            "is the scenario name."
        ),
    )
    name_prefix: str | None = config_option(
        None,
        help="Start of each run name in place of the scenario name. A run is named <name-prefix>-segment-<N>.",
    )
    tags: tuple[str, ...] = config_option((), help="W&B tags of every run.")
    mode: WandbMode = field(
        default="disabled",
        metadata=config_metadata(
            "W&B mode: online, offline (local files for a later wandb sync) or disabled. A section without "
            "it is online when enabled is true."
        ),
    )
    directory: str | None = config_option(None, help="Directory of the local W&B run files. Reef creates it.")
    upload_checkpoints: bool = config_option(
        False, help="Upload the files of each committed checkpoint as a W&B artifact."
    )

    def __post_init__(self) -> None:
        _boolean(self.enabled, "observability.wandb.enabled")
        mode = _optional_string(self.mode, "observability.wandb.mode")
        if mode not in {"online", "offline", "disabled"}:
            raise ValueError("observability.wandb.mode must be online, offline, or disabled")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "project", _optional_string(self.project, "observability.wandb.project") or "reef")
        object.__setattr__(self, "entity", _optional_string(self.entity, "observability.wandb.entity"))
        object.__setattr__(
            self, "group_prefix", _optional_string(self.group_prefix, "observability.wandb.group-prefix")
        )
        object.__setattr__(self, "name_prefix", _optional_string(self.name_prefix, "observability.wandb.name-prefix"))
        object.__setattr__(self, "tags", _tags(self.tags))
        object.__setattr__(self, "directory", _optional_string(self.directory, "observability.wandb.directory"))
        _boolean(self.upload_checkpoints, "observability.wandb.upload-checkpoints")

    @classmethod
    def from_mapping(cls, value: object) -> WandbSettings:
        """Read the ``observability.wandb`` section; ``None`` is the default settings.

        A section without ``mode``, or with a blank one, is ``online`` when ``enabled`` and ``disabled`` otherwise.
        A key takes hyphens or underscores. ``ValueError`` when ``value`` is no mapping, names an unknown setting or
        one setting in both spellings, or holds a value that the constructor refuses.
        """
        if value is None:
            return cls()
        section = folded_keys(
            value, setting="observability.wandb", known={setting.name for setting in dataclasses.fields(cls)}
        )
        enabled = section.get("enabled", False)
        default_mode: WandbMode = "online" if enabled else "disabled"
        mode = section.get("mode")
        if mode is None or (isinstance(mode, str) and not mode.strip()):
            mode = default_mode
        return cls(
            enabled=enabled,
            project=section.get("project", "reef"),
            entity=section.get("entity"),
            group_prefix=section.get("group_prefix"),
            name_prefix=section.get("name_prefix"),
            tags=section.get("tags", ()),
            mode=mode,
            directory=section.get("directory"),
            upload_checkpoints=section.get("upload_checkpoints", False),
        )

    @property
    def active(self) -> bool:
        return self.enabled and self.mode != "disabled"


class _WandbScenarioLogger(ExperimentLogger):
    """Stable scenario proxy whose underlying W&B run rotates when a trainer starts from another artifact."""

    def __init__(
        self,
        tracker: WandbExperimentTracker,
        *,
        scenario: str,
        recipe: str,
        source_artifacts: ArtifactSelection,
        run_segment: int,
    ) -> None:
        self._tracker = tracker
        self._scenario = scenario
        self._recipe = recipe
        self._source_artifacts = source_artifacts
        self._run_segment = run_segment
        self._event_counts: dict[str, int] = {}
        self._defined_namespaces: set[str] = set()

    def log(self, metrics: Mapping[str, Any], *, namespace: str) -> None:
        self._tracker.record_namespace(self, metrics, namespace)

    def _context(self) -> TrainingExperimentContext:
        return TrainingExperimentContext(
            scenario=self._scenario,
            recipe=self._recipe,
            commit_number=self._run_segment,
            source_artifacts=self._source_artifacts,
            run_segment=self._run_segment,
        )

    def _rebind(self, *, recipe: str, source_artifacts: ArtifactSelection, run_segment: int) -> None:
        self._recipe = recipe
        if run_segment != self._run_segment:
            self._event_counts = {}
            self._defined_namespaces = set()
        self._source_artifacts = source_artifacts
        self._run_segment = run_segment

    def _rotate(self, *, source_artifacts: ArtifactSelection, run_segment: int) -> None:
        self._source_artifacts = source_artifacts
        self._run_segment = run_segment
        self._event_counts = {}
        self._defined_namespaces = set()

    def _next_event(self, namespace: str, summary: Any) -> int:
        current = self._event_counts.get(namespace)
        if current is None:
            recovered = None
            if summary is not None:
                try:
                    recovered = summary.get(f"reef/{namespace}_events")
                except Exception:
                    recovered = None
            current = recovered if isinstance(recovered, int) and recovered >= 0 else 0
        self._event_counts[namespace] = current + 1
        return current


class ManagedLock:
    """Weak-referenceable wrapper around ``threading.RLock``.

    Values: ``lock`` is the underlying reentrant lock.
    Purpose: ``WandbExperimentTracker`` stores per-run and per-scenario locks in ``WeakValueDictionary`` maps
    so idle entries are reclaimed once no thread holds them.
    """

    def __init__(self) -> None:
        self.lock = RLock()

    def __enter__(self) -> RLock:
        self.lock.acquire()
        return self.lock

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.lock.release()


@dataclass(frozen=True)
class CheckpointUpload:
    """One checkpoint upload of ``WandbExperimentTracker``: the run that logs it (``run_id``, ``run``), the read of its
    files (``prepared``, whose result is the W&B artifact, or None when nothing is uploaded), and ``logged``, which is
    done once its version is logged or skipped. ``submit_checkpoint_upload`` makes it, and ``log_versions`` ends it."""

    run_id: str
    run: Any
    prepared: Future[object | None]
    logged: Future[None]


class WandbExperimentTracker(ExperimentTracker):
    """W&B observer for Reef's provider-neutral training commit events."""

    def __init__(
        self,
        config: WandbSettings,
        *,
        model: str | None,
        training_config: Mapping[str, Any],
        client: Any | None = None,
    ) -> None:
        self.config = config
        self._model = model
        self._training_config = _safe_mapping(training_config, skip=_UNSAFE_TRAINING_FIELDS)
        self._client = client
        self._runs: dict[str, Any] = {}
        self._scenario_loggers: dict[str, _WandbScenarioLogger] = {}
        self.retry_after: dict[str, float] = {}
        self._run_locks: weakref.WeakValueDictionary[str, ManagedLock] = weakref.WeakValueDictionary()
        # Per scenario, held while a run of it is picked, logged to, finished or rotated: a namespace write never
        # reopens a run that a rotation finished, and the logger of one scenario never waits on another's.
        self.scenario_locks: weakref.WeakValueDictionary[str, ManagedLock] = weakref.WeakValueDictionary()
        self.upload_executor: ThreadPoolExecutor | None = None
        self.pending_uploads: dict[str, set[Future[None]]] = {}
        # Per checkpoint artifact name, its uploads whose version is not logged yet, in the order of their commits, and
        # the names whose versions a pool task logs now (``log_versions``).
        self.upload_queues: dict[str, deque[CheckpointUpload]] = {}
        self.logging_names: set[str] = set()
        self.closed = False
        self._run_configs: dict[str, dict[str, Any]] = {}
        self._client_lock = RLock()
        # Per run, the trainers seen so far: each gets its metric axis once and its backend in the config.
        self.run_components: dict[str, dict[str, dict[str, Any]]] = {}
        # Per run, the optimizer step keys already bound to a component's counter.
        self.step_keys: dict[str, set[str]] = {}
        self._lock = RLock()

    def _run_lock(self, run_id: str) -> ManagedLock:
        with self._lock:
            lock = self._run_locks.get(run_id)
            if lock is None:
                lock = ManagedLock()
                self._run_locks[run_id] = lock
            return lock

    def scenario_lock(self, scenario: str) -> ManagedLock:
        """The lock of ``scenario``'s run lifecycle; take it before any run lock."""
        with self._lock:
            lock = self.scenario_locks.get(scenario)
            if lock is None:
                lock = ManagedLock()
                self.scenario_locks[scenario] = lock
            return lock

    def submit_checkpoint_upload(self, run_id: str, run: Any, event: TrainingExperimentEvent) -> None:
        """Upload the checkpoint of ``event`` as a version of its artifact name, without waiting.

        A thread of the pool reads the files at once (``prepare_checkpoint``). The versions of one name are logged in
        the order of their commits by one pool task at a time (``log_versions``): a version waits for the read of each
        earlier version of its name, and a failed read logs nothing. No thread waits for a read, and the submitting
        thread logs nothing: a pool thread that ends a read logs the ready versions of its name itself."""
        name = checkpoint_artifact_name(event)
        with self._lock:
            if self.closed:
                return
            if self.upload_executor is None:
                self.upload_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reef-wandb-upload")
            executor = self.upload_executor
            upload = CheckpointUpload(run_id, run, executor.submit(self.prepare_checkpoint, event), Future())
            self.upload_queues.setdefault(name, deque()).append(upload)
            self.pending_uploads.setdefault(run_id, set()).add(upload.logged)

        def cleanup(done: Future[None]) -> None:
            with self._lock:
                entries = self.pending_uploads.get(run_id)
                if entries is not None:
                    entries.discard(done)
                    if not entries:
                        self.pending_uploads.pop(run_id, None)

        submitting_thread = current_thread()

        def start_logging(_: object) -> None:
            with self._lock:
                queue = self.upload_queues.get(name)
                if name in self.logging_names or not queue or not queue[0].prepared.done():
                    return
                self.logging_names.add(name)
            if current_thread() is submitting_thread:
                # The read ended before this callback was added, so the callback runs here: the pool logs.
                executor.submit(self.log_versions, name)
            else:
                # The pool thread that ended the read logs at once, so no other read can delay a ready version.
                self.log_versions(name)

        upload.logged.add_done_callback(cleanup)
        upload.prepared.add_done_callback(start_logging)

    def log_versions(self, name: str) -> None:
        """Log the versions of ``name`` whose read ended, in their order, until the next one is still being read.

        The read of that one starts this task again when it ends: its future is done before its callbacks run, so
        either this loop sees it done, or the callback finds no task of ``name`` and starts one."""
        while True:
            with self._lock:
                queue = self.upload_queues.get(name)
                if not queue or not queue[0].prepared.done():
                    self.logging_names.discard(name)
                    if not queue:
                        self.upload_queues.pop(name, None)
                    return
                upload = queue.popleft()
            try:
                artifact = upload.prepared.result()
                if artifact is not None:
                    with self._run_lock(upload.run_id):
                        upload.run.log_artifact(artifact)
            except Exception as exc:
                logger.warning("W&B checkpoint upload failed (%s); training will continue", type(exc).__name__)
            finally:
                upload.logged.set_result(None)

    def wait_for_uploads(self, run_id: str | None = None) -> None:
        while True:
            with self._lock:
                if run_id is None:
                    pending = [future for entries in self.pending_uploads.values() for future in entries]
                else:
                    pending = list(self.pending_uploads.get(run_id, ()))
            if not pending:
                return
            wait(pending)

    @property
    def operational_metrics_enabled(self) -> bool:
        return self.config.active

    def bind_scenario(
        self,
        *,
        scenario: str,
        recipe: str,
        source_artifacts: ArtifactSelection,
        run_segment: int,
    ) -> ExperimentLogger:
        with self.scenario_lock(scenario):
            run_id: str | None = None
            context: TrainingExperimentContext | None = None
            with self._lock:
                logger = self._scenario_loggers.get(scenario)
                if logger is None:
                    logger = _WandbScenarioLogger(
                        self,
                        scenario=scenario,
                        recipe=recipe,
                        source_artifacts=source_artifacts,
                        run_segment=run_segment,
                    )
                    self._scenario_loggers[scenario] = logger
                else:
                    logger._rebind(
                        recipe=recipe,
                        source_artifacts=source_artifacts,
                        run_segment=run_segment,
                    )
                if self.config.active:
                    context = logger._context()
                    run_id = self._run_id(context)
            if run_id is not None and context is not None:
                with self._run_lock(run_id):
                    with self._lock:
                        existing = self._runs.get(run_id)
                    if existing is None:
                        self._initialize_run(run_id, context)
            return logger

    def correlation_metrics(self, context: TrainingExperimentContext) -> Mapping[str, Any]:
        if not self.config.active:
            return {}
        metrics: dict[str, Any] = {
            "experiment/provider": "wandb",
            "experiment/project": self.config.project,
            "experiment/group": _scenario_group(self.config.group_prefix, context.scenario),
            "experiment/run_id": self._run_id(context),
        }
        if self.config.entity is not None:
            metrics["experiment/entity"] = self.config.entity
        return metrics

    def experiment_run(self, context: TrainingExperimentContext) -> ExperimentRun | None:
        """The W&B run of ``context`` while this tracker has it open; None when tracking is off, or the run never
        opened in this process or ended.

        The URL is the one that the open run gives (``run.url``). When the run gives none, such as an offline run,
        it is ``https://wandb.ai/<entity>/<project>/runs/<run_id>`` with the configured entity, where the run is once
        it is synced; without a configured entity it is None.
        """
        if not self.config.active:
            return None
        run_id = self._run_id(context)
        with self._lock:
            run = self._runs.get(run_id)
        if run is None:
            return None
        try:
            run_url = run.url
        except Exception as exc:
            logger.warning("W&B run URL lookup failed (%s)", type(exc).__name__)
            run_url = None
        entity = self.config.entity
        if isinstance(run_url, str) and run_url:
            url: str | None = run_url
        elif entity is not None:
            url = f"https://wandb.ai/{entity}/{self.config.project}/runs/{run_id}"
        else:
            url = None
        return ExperimentRun("wandb", self.config.project, run_id, entity, url)

    def record(self, event: TrainingExperimentEvent) -> None:
        if not self.config.active:
            return
        run_id = self._run_id(event.context)
        with self._run_lock(run_id):
            upload_run = self._record(event)
            if upload_run is not None:
                self.submit_checkpoint_upload(run_id, upload_run, event)

    def record_train_from(self, event: TrainFromExperimentEvent) -> None:
        """Finish the current curve and immediately open its next run segment."""
        if not self.config.active:
            return
        with self.scenario_lock(event.scenario):
            run_id = stable_run_id(
                project=self.config.project,
                entity=self.config.entity,
                group=_scenario_group(self.config.group_prefix, event.scenario),
                name_prefix=self.config.name_prefix,
                scenario=event.scenario,
                recipe=event.recipe,
                run_segment=event.run_segment,
            )
            with self._run_lock(run_id), self._lock:
                run = self._runs.pop(run_id, None)
                self._run_configs.pop(run_id, None)
                self.retry_after.pop(run_id, None)
                self.run_components.pop(run_id, None)
                self.step_keys.pop(run_id, None)
            # Drain after removing run_id from _runs (no new uploads can start) and before run.finish().
            self.wait_for_uploads(run_id)
            if run is not None:
                with self._run_lock(run_id):
                    try:
                        run.summary.update(
                            {
                                "reef/ended_by": "train_from",
                                "reef/train_from_commit_number": event.commit_number,
                                "reef/train_from_artifact_ids": event.start_artifacts.artifact_ids,
                            }
                        )
                        run.finish()
                    except Exception as exc:
                        logger.warning("W&B run finalization failed (%s)", type(exc).__name__)
            next_run_id: str | None = None
            next_context: TrainingExperimentContext | None = None
            with self._lock:
                scenario_logger = self._scenario_loggers.get(event.scenario)
                if scenario_logger is not None:
                    scenario_logger._rotate(
                        source_artifacts=event.start_artifacts,
                        run_segment=event.commit_number,
                    )
                    next_context = scenario_logger._context()
                    next_run_id = self._run_id(next_context)
            if next_run_id is not None and next_context is not None:
                with self._run_lock(next_run_id):
                    with self._lock:
                        existing = self._runs.get(next_run_id)
                    if existing is None:
                        self._initialize_run(next_run_id, next_context)

    def _record(self, event: TrainingExperimentEvent) -> Any | None:
        if not self.config.active:
            return None
        run_id = self._run_id(event.context)
        component = event.context.component
        # Decided before the run opens: opening it records the component in the config.
        with self._lock:
            first_step = component is not None and component not in self.run_components.get(run_id, {})
            run = self._runs.get(run_id)
        if run is None:
            run = self._initialize_run(run_id, event.context)
        if run is None:
            return None
        if first_step:
            # A trainer's first step puts its metrics on the run's train/step axis, as train/* is. Its
            # optimizer step rows get exact definitions as they appear (_record_optimizer_steps): a
            # second glob under the same prefix would overlap this one, and W&B picks between
            # overlapping globs in no fixed order.
            try:
                run.define_metric(f"{component}/*", step_metric="train/step")
                run.define_metric(f"{component}/step/step")
            except Exception as exc:
                logger.warning("W&B metric definition failed (%s); training will continue", type(exc).__name__)
        self._update_run_config(run, run_id, event.context)
        metadata = self._event_metadata(event, run_id)
        self._record_optimizer_steps(run, event)
        # The backend's drained metrics may themselves carry a "train/step"
        # (Slime's accumulated_step_id, which is not monotonic across jobs of
        # varying length); list the authoritative context counters last so
        # they win the dict merge and the train/* step axis stays monotonic.
        numeric = _numeric_metrics(event.metrics)
        component = event.context.component
        if component is not None:
            # Two trainers of one scenario log into one run; each one's metrics keep their own names.
            numeric = {f"{component}/{key}": value for key, value in numeric.items()}
            metadata = {**metadata, "component": component}
        values: dict[str, Any] = {
            **numeric,
            **{
                f"reef/{key}": value for key, value in metadata.items() if value is not None and key != "commit_number"
            },
            "train/step": event.context.run_step,
            "reef/commit_number": event.context.commit_number,
        }
        try:
            run.log(values)
            run.summary.update({f"reef/{key}": value for key, value in metadata.items() if value is not None})
            if event.checkpoint is not None and self.config.upload_checkpoints:
                return run
        except Exception as exc:
            logger.warning("W&B logging failed (%s); training will continue", type(exc).__name__)
        return None

    def close(self) -> None:
        with self._lock:
            self.closed = True
            executor, self.upload_executor = self.upload_executor, None
            runs, self._runs = tuple(self._runs.values()), {}
            self._scenario_loggers = {}
            self._run_configs = {}
            self.retry_after = {}
            self.run_components = {}
            self.step_keys = {}
        self.wait_for_uploads()
        if executor is not None:
            executor.shutdown(wait=True)
        with self._lock:
            self._run_locks.clear()
            self.scenario_locks.clear()
        for run in runs:
            completes(run.finish, "W&B shutdown")

    def _record_optimizer_steps(self, run: Any, event: TrainingExperimentEvent) -> None:
        """Log every optimizer step of the job as its own row under ``step/*``.

        A backend that trains several optimizer steps per job (Slime cuts a
        batch into ``--global-batch-size`` steps, times epochs) hands them
        over as ``metrics["train_steps"]``, a list of per-step metric dicts.
        Each becomes one row keyed by ``step/step``, a run-wide optimizer-step
        counter kept in the run summary, so the curve survives restarts and
        resumed segments (it replaces the backend's own per-step counter,
        which need not be monotonic across jobs of varying length); the
        job-level row that follows keeps its ``train/*`` keys unchanged.
        """
        steps = event.metrics.get(OPTIMIZER_STEPS_KEY)
        if not isinstance(steps, Sequence) or isinstance(steps, str | bytes) or not steps:
            return
        # A trainer of several keeps its own step rows and counter, as its job level row keeps its own name.
        component = event.context.component
        prefix = "step" if component is None else f"{component}/step"
        counter = OPTIMIZER_STEP_COUNTER if component is None else f"reef/{component}/optimizer_steps"
        try:
            start = int(run.summary.get(counter) or 0)
        except (TypeError, ValueError):
            start = 0
        logged = 0
        with self._lock:
            defined = self.step_keys.setdefault(self._run_id(event.context), set())
        try:
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                values = {
                    f"{prefix}/{key.removeprefix('train/')}": value for key, value in _numeric_metrics(step).items()
                }
                if component is not None:
                    # An exact definition binds the key to the component's counter ahead of any glob; a
                    # definition the client refuses is not tried again, and the rows are logged anyway.
                    for key in values:
                        if key in defined:
                            continue
                        defined.add(key)
                        try:
                            run.define_metric(key, step_metric=f"{prefix}/step")
                        except Exception as exc:
                            logger.warning(
                                "W&B metric definition of %s failed (%s); training will continue",
                                key,
                                type(exc).__name__,
                            )
                values[f"{prefix}/step"] = start + logged
                values["reef/commit_number"] = event.context.commit_number
                run.log(values)
                logged += 1
            run.summary[counter] = start + logged
        except Exception as exc:
            logger.warning("W&B optimizer-step logging failed (%s); training will continue", type(exc).__name__)

    def _load_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                import wandb

                release_console_writes()
                self._client = wandb
            return self._client

    def _initialize_run(self, run_id: str, context: TrainingExperimentContext) -> Any | None:
        with self._lock:
            retry_at = self.retry_after.get(run_id)
            if retry_at is not None and time.monotonic() < retry_at:
                return None
            existing = self._runs.get(run_id)
            if existing is not None:
                return existing
            initial_config = self.config_values(run_id, context)
        run = None
        try:
            client = self._load_client()
            directory = None
            if self.config.directory:
                directory = str(Path(self.config.directory).expanduser())
                Path(directory).mkdir(parents=True, exist_ok=True)
            run = client.init(
                id=run_id,
                project=self.config.project,
                entity=self.config.entity,
                group=_scenario_group(self.config.group_prefix, context.scenario),
                name=_run_name(self.config.name_prefix or context.scenario, context.run_segment),
                tags=list(self.config.tags),
                mode=self.config.mode,
                dir=directory,
                resume="allow",
                reinit="create_new",
                settings={"console": "off"},
                config={
                    **initial_config,
                    "training": dict(self._training_config),
                },
            )
            run.define_metric("train/step")
            run.define_metric("train/*", step_metric="train/step")
            run.define_metric("step/step")
            run.define_metric("step/*", step_metric="step/step")
            with self._lock:
                self._runs[run_id] = run
                self._run_configs[run_id] = initial_config
                self.retry_after.pop(run_id, None)
            return run
        except Exception as exc:
            if run is None or not completes(run.finish, "W&B run finalization"):
                completes(partial(release_failed_run_id, run_id), "W&B run ID release")
            with self._lock:
                self.run_components.pop(run_id, None)
                self.step_keys.pop(run_id, None)
                self.retry_after[run_id] = time.monotonic() + INIT_RETRY_BACKOFF_SECONDS
            logger.warning("W&B initialization failed (%s); training will continue", type(exc).__name__)
            return None

    def record_namespace(
        self,
        scenario_logger: _WandbScenarioLogger,
        metrics: Mapping[str, Any],
        namespace: str,
    ) -> None:
        if not self.config.active:
            return
        namespace = _metric_namespace(namespace)
        numeric_metrics = _numeric_metrics(metrics)
        if not numeric_metrics:
            return
        with self.scenario_lock(scenario_logger._scenario):
            with self._lock:
                context = scenario_logger._context()
                run_id = self._run_id(context)
            with self._run_lock(run_id):
                with self._lock:
                    run = self._runs.get(run_id)
                if run is None:
                    run = self._initialize_run(run_id, context)
                if run is None:
                    return
                try:
                    event_step = scenario_logger._next_event(namespace, run.summary)
                    values = {
                        f"{namespace}/event": event_step,
                        **{f"{namespace}/{key}": value for key, value in numeric_metrics.items()},
                    }
                    if namespace == "operations":
                        values["operations/time_seconds"] = time.time()
                    if namespace not in scenario_logger._defined_namespaces:
                        axis = "operations/time_seconds" if namespace == "operations" else f"{namespace}/event"
                        run.define_metric(axis)
                        run.define_metric(f"{namespace}/*", step_metric=axis)
                        scenario_logger._defined_namespaces.add(namespace)
                    run.log(values)
                    run.summary[f"reef/{namespace}_events"] = event_step + 1
                except Exception as exc:
                    logger.warning(
                        "W&B %s logging failed (%s); execution will continue", namespace, type(exc).__name__
                    )

    def config_values(self, run_id: str, context: TrainingExperimentContext) -> dict[str, Any]:
        """The run config: one backend for a flat scenario, one per component when several trainers share the run."""
        reef: dict[str, Any] = {
            "scenario": context.scenario,
            "recipe": context.recipe,
            "backend": context.backend,
            "model": self._model,
            "run_segment": context.run_segment,
            "source_artifact_ids": context.source_artifacts.artifact_ids,
        }
        if context.component is not None:
            with self._lock:
                components = self.run_components.setdefault(run_id, {})
                components[context.component] = {"backend": context.backend}
                reef["backend"] = None
                reef["components"] = {name: dict(entry) for name, entry in components.items()}
        return {"reef": reef}

    def _update_run_config(self, run: Any, run_id: str, context: TrainingExperimentContext) -> None:
        values = self.config_values(run_id, context)
        with self._lock:
            if self._run_configs.get(run_id) == values:
                return
        try:
            run.config.update(values, allow_val_change=True)
            with self._lock:
                self._run_configs[run_id] = values
        except Exception as exc:
            logger.warning("W&B run config update failed (%s); execution will continue", type(exc).__name__)

    def _run_id(self, context: TrainingExperimentContext) -> str:
        return stable_run_id(
            project=self.config.project,
            entity=self.config.entity,
            group=_scenario_group(self.config.group_prefix, context.scenario),
            name_prefix=self.config.name_prefix,
            scenario=context.scenario,
            recipe=context.recipe,
            run_segment=context.run_segment,
        )

    def _event_metadata(self, event: TrainingExperimentEvent, run_id: str) -> dict[str, Any]:
        source = event.context.source_artifacts
        produced = event.produced_artifacts
        return {
            "commit_number": event.context.commit_number,
            "run_segment": event.context.run_segment,
            "run_step": event.context.run_step,
            "run_id": run_id,
            "scenario": event.context.scenario,
            "recipe": event.context.recipe,
            "backend": event.context.backend,
            "training_job_id": event.training_job_id,
            "outcome": event.outcome,
            "source_artifact_ids": source.artifact_ids,
            "produced_artifact_ids": produced.artifact_ids,
        }

    def prepare_checkpoint(self, event: TrainingExperimentEvent) -> object | None:
        """The W&B artifact of the checkpoint files of ``event``, read from the artifact store, or None without a
        client or a checkpoint."""
        client = self._client
        if client is None or event.checkpoint is None:
            return None
        # The committed snapshot is read from the artifact store: the process that commits holds no checkpoint file.
        component = event.context.component
        files = event.checkpoint if component is None else event.checkpoint.component(component)
        directory = files.materialize().local_path
        if directory is None:
            raise RuntimeError(f"snapshot {event.checkpoint.ref.revision} has no local files to upload")
        artifact = client.Artifact(name=checkpoint_artifact_name(event), type="model")
        artifact.add_dir(str(directory))
        return artifact


def checkpoint_artifact_name(event: TrainingExperimentEvent) -> str:
    """The W&B artifact name of the checkpoint of ``event``: one name for each training job, or for each commit of
    an event without a job."""
    identity = event.training_job_id or f"{event.context.scenario}-commit-{event.context.commit_number}"
    return f"reef-checkpoint-{_artifact_name(identity)}"


def completes(action: Callable[[], object], name: str) -> bool:
    """Run ``action`` and return whether it ended without an error. An error is logged as a failure of ``name``."""
    try:
        action()
    except Exception as exc:
        logger.warning("%s failed (%s)", name, type(exc).__name__)
        return False
    return True


def release_failed_run_id(run_id: str) -> None:
    """Release ``run_id`` from an already-running W&B service after a failed ``wandb.init``.

    When ``wandb.init(id=run_id, ...)`` fails after registering the run ID with the W&B service process, the
    service keeps ``run_id`` marked in use so later retries with the same ID fail with ``run ID ... is in use``.
    Sending ``inform_finish(run_id)`` over the existing service connection releases it without importing
    :mod:`wandb` or starting a new service process.
    """
    wandb_setup = sys.modules.get("wandb.sdk.wandb_setup")
    if wandb_setup is None:
        return
    singleton = getattr(wandb_setup, "_singleton", None)
    if singleton is not None and getattr(singleton, "_pid", os.getpid()) != os.getpid():
        singleton = None
    if singleton is None:
        setup_cls = getattr(wandb_setup, "_WandbSetup", None)
        singleton = getattr(setup_cls, "_instance", None)
    connection = getattr(singleton, "_connection", None)
    inform_finish = getattr(connection, "inform_finish", None)
    if callable(inform_finish):
        inform_finish(run_id)


def release_console_writes() -> None:
    """Give ``sys.stdout`` and ``sys.stderr`` back their own ``write`` after W&B's import replaced it.

    W&B replaces the ``write`` of both streams when it is imported (``wandb.sdk.lib.console_capture``), whether a run
    starts or not, and each write then takes W&B's module lock and logs an error under it when a callback fails. In a
    process whose threads log at once, such as a Slime rollout session, a thread that holds a logging handler's lock
    and one that holds W&B's lock wait for each other for good. Reef records metrics in W&B, never console output, so
    the streams keep their own writes. This module is Reef's one owner of W&B's behavior.
    """
    try:
        from wandb.sdk.lib import console_capture  # noqa: F401  (its import replaces the writes)
    except ImportError:
        return
    for stream in (sys.stdout, sys.stderr):
        write = getattr(stream, "write", None)
        code, cells = getattr(write, "__code__", None), getattr(write, "__closure__", None)
        if code is not None and code.co_name == "write_with_callbacks" and cells:
            stream.write = cells[code.co_freevars.index("orig_write")].cell_contents  # type: ignore[method-assign]


def stable_run_id(
    *,
    project: str,
    entity: str | None,
    group: str | None,
    name_prefix: str | None,
    scenario: str,
    recipe: str | None,
    run_segment: int,
) -> str:
    identity = json.dumps(
        {
            "entity": entity,
            "group": group,
            "name_prefix": name_prefix,
            "project": project,
            "recipe": recipe,
            "scenario": scenario,
            "run_segment": run_segment,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(b"reef-wandb-v2\0" + identity).hexdigest()[:32]


def _numeric_metrics(value: Mapping[str, Any], prefix: str = "") -> dict[str, int | float]:
    metrics: dict[str, int | float] = {}
    for raw_key, item in value.items():
        key = f"{prefix}/{raw_key}" if prefix else str(raw_key)
        if isinstance(item, Mapping):
            metrics.update(_numeric_metrics(item, key))
        elif isinstance(item, Real) and not isinstance(item, bool):
            number = float(item)
            if math.isfinite(number):
                metrics[key] = int(item) if isinstance(item, int) else number
    return metrics


def _safe_mapping(value: Mapping[str, Any], *, skip: frozenset[str] = frozenset()) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for raw_key, item in value.items():
        key = str(raw_key)
        lowered = key.lower()
        if lowered in skip or any(part in lowered for part in _SECRET_KEY_PARTS):
            continue
        prepared = _safe_value(item)
        if prepared is not None:
            safe[key] = prepared
    return safe


def _safe_value(value: Any) -> Any | None:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return _safe_mapping(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        prepared = [_safe_value(item) for item in value]
        return [item for item in prepared if item is not None]
    return None


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _optional_string(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    return value.strip() or None


def _tags(value: object) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("observability.wandb.tags must be a list of strings")
    tags: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("observability.wandb.tags must be a list of non-empty strings")
        tags.append(item.strip())
    return tuple(dict.fromkeys(tags))


def _artifact_name(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _run_name(base: str, run_segment: int) -> str:
    return f"{base}-segment-{run_segment}"


def _scenario_group(prefix: str | None, scenario: str) -> str:
    return scenario if prefix is None else f"{prefix}/{scenario}"


def _metric_namespace(value: str) -> str:
    if not isinstance(value, str) or _METRIC_NAMESPACE_RE.fullmatch(value) is None:
        raise ValueError("experiment metric namespace must start with a letter and contain only letters, numbers, ._-")
    return value


__all__ = ["WandbExperimentTracker", "WandbSettings", "stable_run_id"]
