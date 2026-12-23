"""Durable step orchestration for TTT-Discover harness runs.

One search step is one Reef training job. Reef commits a job at its
submission, at each saved checkpoint and at its end, so the controller counts
finished jobs (``finished_jobs`` in ``GET /reef/status``), not commits.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Version 2 names the served artifact (``served_artifact_id``); version 1 named an engine load ID.
STATE_FORMAT_VERSION = 2


class TTTDRunStateError(RuntimeError):
    """The search archive and Reef's durable training state do not align."""


class TTTDTrainingTimeoutError(RuntimeError):
    """Reef did not commit a TTTD training step before its deadline."""


@dataclass(frozen=True)
class TTTDRunIdentity:
    scenario: str
    model: str
    recipe: str
    inference_path: str
    instruction_sha256: str
    groups_per_step: int
    rollouts_per_group: int
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    enable_thinking: bool
    exploration: float
    invalid_reward: float


@dataclass(frozen=True)
class ScenarioTrainingFailure:
    step: int
    reason: str
    artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScenarioTrainingStatus:
    """One scenario's training as ``GET /reef/status`` reports it.

    ``finished_jobs`` is the number of training jobs that ended, a
    non-negative int; one job trains one search step. ``running_job_id`` is
    the ID of a running job, the first when several run, or ``None`` while no job runs. ``served_artifact_id``
    is the ID of the artifact that serves the scenario's requests, or ``None``. ``failed_steps`` are the TTTD steps
    the samples class discarded. ``failed_job_error`` is the error of the last
    commit's job when that job failed, or ``None``. ``ReefTrainingStatusClient``
    makes the value and ``TTTDRunController`` reads it.
    """

    finished_jobs: int
    running_job_id: str | None
    served_artifact_id: str | None
    job_data_ready: bool
    failed_steps: tuple[ScenarioTrainingFailure, ...] = ()
    failed_job_error: str | None = None


class SearchHarness(ABC):
    archive: Any

    @abstractmethod
    def run_step(self, step: int) -> Sequence[Any]: ...


class TrainingStatusReader(ABC):
    @abstractmethod
    def scenario_status(self, scenario: str) -> ScenarioTrainingStatus | None: ...


class ReefTrainingStatusClient(TrainingStatusReader):
    """Read Reef's public training status without coupling the harness to Ray."""

    def __init__(
        self,
        service_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 30.0,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("status timeout must be positive")
        self._url = service_url.rstrip("/") + "/reef/status"
        self._token = token
        self._timeout_s = float(timeout_s)
        self._opener = opener

    def scenario_status(self, scenario: str) -> ScenarioTrainingStatus | None:
        request = urllib.request.Request(self._url)
        if self._token:
            request.add_header("Authorization", f"Bearer {self._token}")
        try:
            with self._opener(request, timeout=self._timeout_s) as response:
                payload = json.loads(response.read())
        except Exception as exc:
            raise RuntimeError(f"cannot read Reef training status from {self._url}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise RuntimeError("Reef training status is not an object")
        if payload.get("error"):
            raise RuntimeError(f"Reef training worker failed: {payload['error']}")
        preload_errors = payload.get("preload_errors")
        if isinstance(preload_errors, Mapping) and scenario in preload_errors:
            raise RuntimeError(f"Reef could not restore scenario {scenario!r}: {preload_errors[scenario]}")
        scenarios = payload.get("scenarios")
        if not isinstance(scenarios, Mapping) or scenario not in scenarios:
            return None
        value = scenarios[scenario]
        if not isinstance(value, Mapping):
            raise RuntimeError(f"Reef status for scenario {scenario!r} is not an object")
        finished_jobs = value.get("finished_jobs")
        if not isinstance(finished_jobs, int) or isinstance(finished_jobs, bool) or finished_jobs < 0:
            raise RuntimeError(f"Reef status for scenario {scenario!r} has invalid finished_jobs {finished_jobs!r}")
        running_jobs = value.get("training_jobs")
        if not isinstance(running_jobs, list) or not all(
            isinstance(job, Mapping) and isinstance(job.get("job_id"), str) and job["job_id"] for job in running_jobs
        ):
            raise RuntimeError(f"Reef status for scenario {scenario!r} has invalid training_jobs {running_jobs!r}")
        served_artifact_id = value.get("served_artifact_id")
        if served_artifact_id is not None and (not isinstance(served_artifact_id, str) or not served_artifact_id):
            raise RuntimeError(
                f"Reef status for scenario {scenario!r} has invalid served artifact ID {served_artifact_id!r}"
            )
        pipeline = value.get("pipeline")
        failed_values = pipeline.get("failed_steps", []) if isinstance(pipeline, Mapping) else []
        if not isinstance(failed_values, list):
            raise RuntimeError(f"Reef status for scenario {scenario!r} has invalid pipeline failures")
        failed_steps: list[ScenarioTrainingFailure] = []
        for failure in failed_values:
            if not isinstance(failure, Mapping):
                raise RuntimeError(f"Reef status for scenario {scenario!r} has an invalid pipeline failure")
            failed_step = failure.get("step")
            reason = failure.get("reason")
            versions = failure.get("artifact_ids")
            if (
                not isinstance(failed_step, int)
                or isinstance(failed_step, bool)
                or failed_step < 0
                or not isinstance(reason, str)
                or not reason
                or not isinstance(versions, list)
                or not all(isinstance(version, str) and version for version in versions)
            ):
                raise RuntimeError(f"Reef status for scenario {scenario!r} has an invalid pipeline failure")
            failed_steps.append(
                ScenarioTrainingFailure(
                    step=failed_step,
                    reason=reason,
                    artifact_ids=tuple(versions),
                )
            )
        # The last commit's job outcome: a failed job ends with event "failed" and its error.
        last_commit = value.get("last_training_commit")
        metrics = last_commit.get("metrics") if isinstance(last_commit, Mapping) else None
        last_job = metrics.get("training_job") if isinstance(metrics, Mapping) else None
        failed_job_error = (
            str(last_job.get("error") or "the training job failed")
            if isinstance(last_job, Mapping) and last_job.get("event") == "failed"
            else None
        )
        return ScenarioTrainingStatus(
            finished_jobs=finished_jobs,
            running_job_id=running_jobs[0]["job_id"] if running_jobs else None,
            served_artifact_id=served_artifact_id,
            job_data_ready=value.get("job_data_ready") is True,
            failed_steps=tuple(failed_steps),
            failed_job_error=failed_job_error,
        )


class TTTDRunStateStore:
    """Atomically pair the post-step PUCT archive with Reef's committed step."""

    def __init__(self, path: str | Path, identity: TTTDRunIdentity) -> None:
        self.path = Path(path)
        self.identity = identity

    def load(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TTTDRunStateError(f"cannot read TTTD state {self.path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format_version") != STATE_FORMAT_VERSION:
            raise TTTDRunStateError(f"unsupported TTTD state format in {self.path}")
        if payload.get("identity") != asdict(self.identity):
            raise TTTDRunStateError(
                f"TTTD state identity does not match this run: {payload.get('identity')!r} != {asdict(self.identity)!r}"
            )
        phase = payload.get("phase")
        next_step = payload.get("next_step")
        if phase not in {"pending", "committed"}:
            raise TTTDRunStateError(f"TTTD state has invalid phase {phase!r}")
        if not isinstance(next_step, int) or isinstance(next_step, bool) or next_step < 1:
            raise TTTDRunStateError(f"TTTD state has invalid next_step {next_step!r}")
        if not isinstance(payload.get("archive"), Mapping):
            raise TTTDRunStateError("TTTD state has no PUCT archive")
        return payload

    def save_pending(
        self,
        *,
        next_step: int,
        previous_served_artifact_id: str | None,
        archive: Mapping[str, Any],
    ) -> None:
        self._write(
            {
                "format_version": STATE_FORMAT_VERSION,
                "identity": asdict(self.identity),
                "phase": "pending",
                "next_step": next_step,
                "previous_served_artifact_id": previous_served_artifact_id,
                "archive": dict(archive),
            }
        )

    def save_committed(
        self,
        *,
        next_step: int,
        served_artifact_id: str,
        archive: Mapping[str, Any],
    ) -> None:
        if not served_artifact_id:
            raise ValueError("committed TTTD state requires a served artifact ID")
        self._write(
            {
                "format_version": STATE_FORMAT_VERSION,
                "identity": asdict(self.identity),
                "phase": "committed",
                "next_step": next_step,
                "served_artifact_id": served_artifact_id,
                "archive": dict(archive),
            }
        )

    def _write(self, payload: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class TTTDRunOutcome:
    results: tuple[Any, ...]
    start_step: int
    next_step: int
    served_artifact_id: str | None


class TTTDRunController:
    """Run search steps only after the preceding step's Reef training job ends."""

    def __init__(
        self,
        harness: SearchHarness,
        status_reader: TrainingStatusReader,
        state_store: TTTDRunStateStore,
        *,
        train_timeout_s: float = 14_400.0,
        poll_interval_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        emit: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        if train_timeout_s <= 0 or poll_interval_s <= 0:
            raise ValueError("training timeout and poll interval must be positive")
        self.harness = harness
        self.status_reader = status_reader
        self.state_store = state_store
        self.train_timeout_s = float(train_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self._sleep = sleep
        self._emit = emit or (lambda _event: None)

    def run(self, total_steps: int) -> TTTDRunOutcome:
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        next_step, served_artifact_id = self._restore()
        start_step = next_step
        if next_step > total_steps:
            raise TTTDRunStateError(
                f"saved TTTD state is already at step {next_step}, beyond requested total {total_steps}"
            )

        all_results: list[Any] = []
        for step in range(next_step, total_steps):
            before = self.status_reader.scenario_status(self.state_store.identity.scenario)
            if before is None:
                if step != 0:
                    raise TTTDRunStateError(f"Reef has no status for resumed TTTD step {step}")
                previous_served_artifact_id = None
            else:
                if before.running_job_id is not None or before.finished_jobs != step:
                    raise TTTDRunStateError(
                        f"Reef finished {before.finished_jobs} training jobs (running: {before.running_job_id}), "
                        f"but the PUCT archive expects {step}"
                    )
                previous_served_artifact_id = before.served_artifact_id

            self._emit({"event": "tttd_step_started", "step": step, "served_artifact_id": previous_served_artifact_id})
            results = tuple(self.harness.run_step(step))
            expected_rollouts = (
                self.state_store.identity.groups_per_step * self.state_store.identity.rollouts_per_group
            )
            if len(results) != expected_rollouts:
                raise RuntimeError(f"TTTD step {step} returned {len(results)} rollouts, expected {expected_rollouts}")
            archive = self.harness.archive.state_dict()
            self.state_store.save_pending(
                next_step=step + 1,
                previous_served_artifact_id=previous_served_artifact_id,
                archive=archive,
            )
            committed = self._wait_for_step(step + 1, previous_served_artifact_id)
            self.state_store.save_committed(
                next_step=step + 1,
                served_artifact_id=committed.served_artifact_id,
                archive=archive,
            )
            served_artifact_id = committed.served_artifact_id
            all_results.extend(results)
            candidates = self.harness.archive.candidates
            self._emit(
                {
                    "event": "tttd_step_committed",
                    "step": step,
                    "next_step": step + 1,
                    "served_artifact_id": served_artifact_id,
                    "archive_size": len(candidates),
                    "archive_best_reward": max(candidate.reward for candidate in candidates),
                }
            )

        return TTTDRunOutcome(
            results=tuple(all_results),
            start_step=start_step,
            next_step=total_steps,
            served_artifact_id=served_artifact_id,
        )

    def _restore(self) -> tuple[int, str | None]:
        saved = self.state_store.load()
        if saved is None:
            current = self.status_reader.scenario_status(self.state_store.identity.scenario)
            if current is not None and (current.finished_jobs != 0 or current.running_job_id is not None):
                raise TTTDRunStateError(
                    f"Reef already finished {current.finished_jobs} training jobs "
                    f"(running: {current.running_job_id}), but no PUCT state exists"
                )
            return 0, None if current is None else current.served_artifact_id

        self.harness.archive.load_state_dict(saved["archive"])
        next_step = int(saved["next_step"])
        if saved["phase"] == "pending":
            previous = saved.get("previous_served_artifact_id")
            if previous is not None and not isinstance(previous, str):
                raise TTTDRunStateError("pending TTTD state has an invalid previous served artifact ID")
            committed = self._wait_for_step(next_step, previous)
            self.state_store.save_committed(
                next_step=next_step,
                served_artifact_id=committed.served_artifact_id,
                archive=saved["archive"],
            )
            return next_step, committed.served_artifact_id

        expected_version = saved.get("served_artifact_id")
        if not isinstance(expected_version, str) or not expected_version:
            raise TTTDRunStateError("committed TTTD state has no served artifact ID")
        current = self._wait_for_current_step(next_step)
        if not isinstance(current.served_artifact_id, str) or not current.served_artifact_id:
            raise TTTDRunStateError(f"Reef restored step {next_step} without a served artifact ID")
        if current.served_artifact_id != expected_version:
            # Reef's durable scenario step is the fence between the archive
            # and training. The served artifact can change without a step,
            # for example when an operator activates another artifact, so
            # record the artifact that serves now.
            self.state_store.save_committed(
                next_step=next_step,
                served_artifact_id=current.served_artifact_id,
                archive=saved["archive"],
            )
            self._emit(
                {
                    "event": "tttd_served_artifact_id_rebound",
                    "step": next_step,
                    "previous_served_artifact_id": expected_version,
                    "served_artifact_id": current.served_artifact_id,
                }
            )
        return next_step, current.served_artifact_id

    def _wait_for_current_step(
        self,
        expected_step: int,
        *,
        previous_served_artifact_id: str | None = None,
    ) -> ScenarioTrainingStatus:
        deadline = time.monotonic() + self.train_timeout_s
        last: ScenarioTrainingStatus | None = None
        while time.monotonic() < deadline:
            last = self.status_reader.scenario_status(self.state_store.identity.scenario)
            if last is not None:
                failed_rollout = expected_step - 1
                failure = next((item for item in last.failed_steps if item.step == failed_rollout), None)
                if failure is not None:
                    raise TTTDRunStateError(
                        f"TTTD step {failure.step} failed ({failure.reason}); artifacts={list(failure.artifact_ids)!r}"
                    )
                if last.finished_jobs > expected_step:
                    raise TTTDRunStateError(
                        f"Reef finished {last.finished_jobs} training jobs, beyond PUCT step {expected_step}"
                    )
                if last.finished_jobs == expected_step and last.running_job_id is None:
                    if last.failed_job_error is not None:
                        raise TTTDRunStateError(
                            f"the training job of TTTD step {expected_step - 1} failed: {last.failed_job_error}"
                        )
                    if previous_served_artifact_id is None or last.served_artifact_id != previous_served_artifact_id:
                        # The job's checkpoint serves only once Reef activates
                        # it. Keep polling until the served artifact changes,
                        # so the next step samples from the new checkpoint.
                        return last
            self._sleep(self.poll_interval_s)
        raise TTTDTrainingTimeoutError(
            f"Reef scenario did not restore step {expected_step} after {self.train_timeout_s:g}s: {last}"
        )

    def _wait_for_step(
        self,
        expected_step: int,
        previous_served_artifact_id: str | None,
    ) -> ScenarioTrainingStatus:
        current = self._wait_for_current_step(
            expected_step,
            previous_served_artifact_id=previous_served_artifact_id,
        )
        if not isinstance(current.served_artifact_id, str) or not current.served_artifact_id:
            raise TTTDRunStateError(f"Reef committed step {expected_step} without a served artifact ID")
        return current


__all__ = [
    "ReefTrainingStatusClient",
    "ScenarioTrainingFailure",
    "ScenarioTrainingStatus",
    "TTTDRunController",
    "TTTDRunIdentity",
    "TTTDRunOutcome",
    "TTTDRunStateError",
    "TTTDRunStateStore",
    "TTTDTrainingTimeoutError",
]
