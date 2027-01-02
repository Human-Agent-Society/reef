"""Optional W&B provider for Reef's scenario experiment contract.

Importing this module does not import :mod:`wandb`; the dependency is loaded
only when an enabled tracker binds its first scenario.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import sys
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import RLock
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
from reef.observability.checkpoint_uploads import CheckpointRun, CheckpointUploads
from reef.observability.wandb_metrics import OPTIMIZER_STEP_COUNTER, OPTIMIZER_STEPS_KEY, RunMetrics, namespace_metrics

logger = logging.getLogger(__name__)

WandbMode = Literal["online", "offline", "disabled"]
_SECRET_KEY_PARTS = ("api_key", "apikey", "credential", "password", "secret", "token")
_UNSAFE_TRAINING_FIELDS = frozenset({"slime_flags", "wandb"})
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

    def __init__(self, tracker: WandbExperimentTracker, context: TrainingExperimentContext) -> None:
        self._tracker = tracker
        self.context = context

    def log(self, metrics: Mapping[str, Any], *, namespace: str) -> None:
        self._tracker.record_namespace(self, metrics, namespace)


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
class WandbCheckpointRun(CheckpointRun):
    """The W&B run that was active at commit time, even while the tracker is rotating or closing."""

    tracker: WandbExperimentTracker
    run: Any

    def prepare(self, event: TrainingExperimentEvent) -> object | None:
        return self.tracker.prepare_checkpoint(event)

    def publish(self, prepared: Future[object | None]) -> None:
        try:
            artifact = prepared.result()
            if artifact is not None:
                with self.tracker._run_lock(self.run_id):
                    self.run.log_artifact(artifact)
        except Exception as exc:
            logger.warning("W&B checkpoint upload failed (%s); training will continue", type(exc).__name__)


class WandbRun:
    """Write one run's metrics under the tracker's run lock. SDK failures stay local to the provider."""

    def __init__(self, run: Any, metrics: RunMetrics) -> None:
        self.run = run
        self.metrics = metrics
        self.define_axis("train", "train/step")
        self.define_axis("step", "step/step")

    def define_axis(self, namespace: str, axis: str) -> None:
        self.run.define_metric(axis)
        self.run.define_metric(f"{namespace}/*", step_metric=axis)

    def record_namespace(self, namespace: str, numeric: Mapping[str, int | float]) -> None:
        counter = f"reef/{namespace}_events"
        recovered = None
        if namespace not in self.metrics.event_counts:
            try:
                recovered = self.run.summary.get(counter)
            except Exception:
                recovered = None
        try:
            axis, values = self.metrics.namespace_row(namespace, numeric, recovered)
            if namespace not in self.metrics.defined_namespaces:
                self.define_axis(namespace, axis)
                self.metrics.defined_namespaces.add(namespace)
            self.run.log(values)
            self.run.summary[counter] = self.metrics.event_counts[namespace]
        except Exception as exc:
            logger.warning("W&B %s logging failed (%s); execution will continue", namespace, type(exc).__name__)

    def record_training(self, event: TrainingExperimentEvent) -> bool:
        """Write optimizer rows before their job. Only a logged job can trigger a checkpoint upload."""
        context = event.context
        if self.metrics.register_component(context):
            # A second optimizer glob would overlap the trainer's glob. Bind exact keys as they appear.
            try:
                self.run.define_metric(f"{context.component}/*", step_metric="train/step")
                self.run.define_metric(f"{context.component}/step/step")
            except Exception as exc:
                logger.warning("W&B metric definition failed (%s); training will continue", type(exc).__name__)
        config = self.metrics.config_values(context)
        if self.metrics.config != config:
            try:
                self.run.config.update(config, allow_val_change=True)
                self.metrics.config = config
            except Exception as exc:
                logger.warning("W&B run config update failed (%s); execution will continue", type(exc).__name__)
        self.record_optimizer_steps(event)
        values, summary = self.metrics.training_row(event)
        try:
            self.run.log(values)
            self.run.summary.update(summary)
        except Exception as exc:
            logger.warning("W&B logging failed (%s); training will continue", type(exc).__name__)
            return False
        return True

    def record_optimizer_steps(self, event: TrainingExperimentEvent) -> None:
        steps = event.metrics.get(OPTIMIZER_STEPS_KEY)
        if not isinstance(steps, Sequence) or isinstance(steps, str | bytes) or not steps:
            return
        component = event.context.component
        counter = OPTIMIZER_STEP_COUNTER if component is None else f"reef/{component}/optimizer_steps"
        try:
            start = int(self.run.summary.get(counter) or 0)
        except (TypeError, ValueError):
            start = 0
        try:
            logged = 0
            for keys, values in self.metrics.optimizer_rows(event, steps, start):
                for key in keys:
                    try:
                        self.run.define_metric(key, step_metric=f"{component}/step/step")
                    except Exception as exc:
                        logger.warning(
                            "W&B metric definition of %s failed (%s); training will continue", key, type(exc).__name__
                        )
                self.run.log(values)
                logged += 1
            self.run.summary[counter] = start + logged
        except Exception as exc:
            logger.warning("W&B optimizer-step logging failed (%s); training will continue", type(exc).__name__)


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
        self._runs: dict[str, WandbRun] = {}
        self._scenario_loggers: dict[str, _WandbScenarioLogger] = {}
        self.retry_after: dict[str, float] = {}
        self._run_locks: weakref.WeakValueDictionary[str, ManagedLock] = weakref.WeakValueDictionary()
        # Per scenario, held while a run of it is picked, logged to, finished or rotated: a namespace write never
        # reopens a run that a rotation finished, and the logger of one scenario never waits on another's.
        self.scenario_locks: weakref.WeakValueDictionary[str, ManagedLock] = weakref.WeakValueDictionary()
        self._client_lock = RLock()
        self._lock = RLock()
        self.uploads = CheckpointUploads(self._lock)

    def named_lock(self, locks: weakref.WeakValueDictionary[str, ManagedLock], name: str) -> ManagedLock:
        with self._lock:
            lock = locks.get(name)
            if lock is None:
                lock = ManagedLock()
                locks[name] = lock
            return lock

    def _run_lock(self, run_id: str) -> ManagedLock:
        return self.named_lock(self._run_locks, run_id)

    def scenario_lock(self, scenario: str) -> ManagedLock:
        """Take the scenario lock before any run lock when selecting or rotating a run."""
        return self.named_lock(self.scenario_locks, scenario)

    def submit_checkpoint_upload(self, run_id: str, run: Any, event: TrainingExperimentEvent) -> None:
        """Queue file preparation and serialize publishing with other writes to this run."""
        self.uploads.submit(WandbCheckpointRun(run_id, self, run), checkpoint_artifact_name(event), event)

    def wait_for_uploads(self, run_id: str | None = None) -> None:
        self.uploads.drain(run_id)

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
        # Binding is part of scenario load. The first event opens the provider run.
        context = TrainingExperimentContext(
            scenario=scenario,
            recipe=recipe,
            commit_number=run_segment,
            source_artifacts=source_artifacts,
            run_segment=run_segment,
        )
        with self.scenario_lock(scenario), self._lock:
            logger = self._scenario_loggers.get(scenario)
            if logger is None:
                logger = _WandbScenarioLogger(self, context)
                self._scenario_loggers[scenario] = logger
            else:
                logger.context = context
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
            writer = self._runs.get(run_id)
        if writer is None:
            return None
        try:
            run_url = writer.run.url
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
            writer = self._get_run(run_id, event.context)
            if writer is None:
                return
            logged = writer.record_training(event)
            if logged and event.checkpoint is not None and self.config.upload_checkpoints:
                self.submit_checkpoint_upload(run_id, writer.run, event)

    def record_train_from(self, event: TrainFromExperimentEvent) -> None:
        """Finish the current curve and immediately open its next run segment."""
        if not self.config.active:
            return
        with self.scenario_lock(event.scenario):
            run_id = self._run_id(event)
            with self._run_lock(run_id), self._lock:
                writer = self._runs.pop(run_id, None)
                self.retry_after.pop(run_id, None)
            # Drain after removing run_id from _runs (no new uploads can start) and before run.finish().
            self.wait_for_uploads(run_id)
            if writer is not None:
                run = writer.run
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
            with self._lock:
                scenario_logger = self._scenario_loggers.get(event.scenario)
                if scenario_logger is None:
                    return
                next_context = dataclasses.replace(
                    scenario_logger.context,
                    source_artifacts=event.start_artifacts,
                    commit_number=event.commit_number,
                    run_segment=event.commit_number,
                )
                scenario_logger.context = next_context
            next_run_id = self._run_id(next_context)
            with self._run_lock(next_run_id):
                self._get_run(next_run_id, next_context)

    def close(self) -> None:
        with self._lock:
            executor = self.uploads.stop()
            runs, self._runs = tuple(writer.run for writer in self._runs.values()), {}
            self._scenario_loggers = {}
            self.retry_after = {}
        self.wait_for_uploads()
        if executor is not None:
            executor.shutdown(wait=True)
        with self._lock:
            self._run_locks.clear()
            self.scenario_locks.clear()
        for run in runs:
            completes(run.finish, "W&B shutdown")

    def _load_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                import wandb

                release_console_writes()
                self._client = wandb
            return self._client

    def _get_run(self, run_id: str, context: TrainingExperimentContext) -> WandbRun | None:
        with self._lock:
            existing = self._runs.get(run_id)
            if existing is not None:
                return existing
            retry_at = self.retry_after.get(run_id)
            if retry_at is not None and time.monotonic() < retry_at:
                return None
        metrics = RunMetrics(run_id, self._model, context)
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
                    **metrics.config,
                    "training": dict(self._training_config),
                },
            )
            writer = WandbRun(run, metrics)
            with self._lock:
                self._runs[run_id] = writer
                self.retry_after.pop(run_id, None)
            return writer
        except Exception as exc:
            if run is None or not completes(run.finish, "W&B run finalization"):
                completes(partial(release_failed_run_id, run_id), "W&B run ID release")
            with self._lock:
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
        numeric = namespace_metrics(namespace, metrics)
        if not numeric:
            return
        with self.scenario_lock(scenario_logger.context.scenario):
            context = scenario_logger.context
            run_id = self._run_id(context)
            with self._run_lock(run_id):
                writer = self._get_run(run_id, context)
                if writer is not None:
                    writer.record_namespace(namespace, numeric)

    def _run_id(self, context: TrainingExperimentContext | TrainFromExperimentEvent) -> str:
        return stable_run_id(
            project=self.config.project,
            entity=self.config.entity,
            group=_scenario_group(self.config.group_prefix, context.scenario),
            name_prefix=self.config.name_prefix,
            scenario=context.scenario,
            recipe=context.recipe,
            run_segment=context.run_segment,
        )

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


__all__ = ["WandbExperimentTracker", "WandbSettings", "stable_run_id"]
