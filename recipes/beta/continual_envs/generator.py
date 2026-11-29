"""TrafficTaskGenerator: Harbor tasks built from the failed sessions of live traffic by a generation service.

The flow of one generation, in the order it runs:

    generate        The round's records become traffic sessions (``sessions.traffic_sessions``). The sessions that
                    scored at most ``max_score`` go to one generation run of ``spec`` as a ``records`` source. The
                    generator waits until the run ends, then downloads each task that the run published. Each task
                    gets the record IDs of the session that it came from as its source records.
    validate        Harbor's oracle and nop agents on this host: the reference solution scores 1 and doing nothing
                    scores below 1. The training rollouts run on this host, so a task whose environment does not
                    build here does not train.
    record_results  The first rollout rewards of each task of the generation go to the state document
                    ``results/<generation>``, which an analysis reads.

The generation service owns the method: its spec mines environments from the failures, builds and reviews tasks,
and keeps what the reviews learned about building tasks (the stage memory of its generator). The generator here only
moves sessions in and tasks out, so a deployment changes the method by changing the spec.

The state keeps the run of each generation, so a restart waits for that run and starts no second one. A run that
ended ``failed`` or ``cancelled`` is the end of one attempt: the stage's next attempt starts a new run.

    run/<generation>        starting: the request ID, input digest and exact start body
                           accepted: the request ID, input digest and accepted run ID

Only the caller that still owns the start can bind its reply. A pending start reuses its request ID.
A legacy record with a run ID still identifies its run. A timestamp alone cannot identify an accepted run.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

from recipes.beta.continual_envs.generation_service import (
    GenerationRun,
    GenerationService,
    PlatformGenerationService,
    PublishedTask,
)
from recipes.beta.continual_envs.sessions import TrafficSession, record_files, traffic_sessions
from reef.core.plugins import PluginConfigError
from reef.core.tasks import HarborTask, read_harbor_task, write_harbor_task
from reef.core.values import JsonValue
from reef.recipe.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    GeneratorState,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generator.harbor import oracle_check
from reef.samples.generator.inputs import TaskGenerationRequest

logger = logging.getLogger(__name__)

#: The name of the run source that carries the sessions; the spec's mine stage reads it.
SOURCE_NAME = "traffic"
#: The generation service's limit of the files of one source is 16 MiB; the rest is room for the JSON around them.
DEFAULT_MAX_SOURCE_BYTES = 15 * 1024**2


@dataclass(frozen=True)
class TrafficGeneratorSettings:
    """The config of ``TrafficTaskGenerator``.

    Values: ``service_url`` is the Reef Platform's http or https URL, and ``token_env`` the variable of the
    deployment's environment that holds a workspace access token with the scope ``generators:write``. ``spec`` names
    the generation spec (``<name>`` or ``<name>@<version>``), and ``generator`` the service's generator, whose item
    tables and stage memory every generation of the scenario shares. ``stage`` is the spec's build stage that
    publishes the tasks. ``params`` and ``targets`` go to each run as they are. A session is a failure when its
    report's score is at most ``max_score``, in [0, 1]; 1 sends every scored session. ``max_source_bytes`` > 0 bounds
    the files of one run's source. A run that has not ended after ``run_timeout_seconds`` > 0 is cancelled, and its
    state is read every ``poll_seconds`` > 0. ``oracle_check`` runs Harbor's oracle and nop agents on each task, in the
    Harbor environment ``oracle_environment``.
    Purpose: ``TrafficTaskGenerator.from_config`` reads it from the section's config.
    """

    service_url: str
    spec: str
    generator: str
    token_env: str = "REEF_ACCESS_TOKEN"
    stage: str = "tasks"
    params: Mapping[str, JsonValue] = field(default_factory=dict)
    targets: Mapping[str, JsonValue] = field(default_factory=dict)
    max_score: float = 0.5
    max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES
    run_timeout_seconds: float = 6 * 3600.0
    poll_seconds: float = 30.0
    oracle_check: bool = True
    oracle_environment: str = "docker"

    def __post_init__(self) -> None:
        texts = {
            "service_url": self.service_url,
            "spec": self.spec,
            "generator": self.generator,
            "token_env": self.token_env,
            "stage": self.stage,
            "oracle_environment": self.oracle_environment,
        }
        for name, text in texts.items():
            if not isinstance(text, str) or not text.strip():
                raise PluginConfigError(f"TrafficTaskGenerator {name} must be a non-empty string")
        if not isinstance(self.params, Mapping) or not isinstance(self.targets, Mapping):
            raise PluginConfigError("TrafficTaskGenerator params and targets must be mappings")
        numbers = {
            "max_score": self.max_score,
            "max_source_bytes": self.max_source_bytes,
            "run_timeout_seconds": self.run_timeout_seconds,
            "poll_seconds": self.poll_seconds,
        }
        for name, number in numbers.items():
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                raise PluginConfigError(f"TrafficTaskGenerator {name} must be a number")
        if not 0 <= self.max_score <= 1:
            raise PluginConfigError("TrafficTaskGenerator max_score must be from 0 to 1")
        if not isinstance(self.max_source_bytes, int) or self.max_source_bytes <= 0:
            raise PluginConfigError("TrafficTaskGenerator max_source_bytes must be a whole number above 0")
        if self.run_timeout_seconds <= 0 or self.poll_seconds <= 0:
            raise PluginConfigError("TrafficTaskGenerator run_timeout_seconds and poll_seconds must be above 0")
        if not isinstance(self.oracle_check, bool):
            raise PluginConfigError("TrafficTaskGenerator oracle_check must be true or false")


class TrafficTaskGenerator(TaskGenerator):
    """The generator of one scenario: the flow at the top of the module.

    ``service`` is the generation service, ``settings`` the config, and ``state`` the scenario's generator state.
    """

    def __init__(self, service: GenerationService, settings: TrafficGeneratorSettings, state: GeneratorState) -> None:
        self.service = service
        self.settings = settings
        self.state = state

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, scenario: str, environ: Mapping[str, str], state: GeneratorState
    ) -> Self:
        known = {setting.name for setting in fields(TrafficGeneratorSettings)}
        unknown = sorted(str(key) for key in config if key not in known)
        if unknown:
            raise PluginConfigError(f"TrafficTaskGenerator does not take {', '.join(unknown)}")
        try:
            settings = TrafficGeneratorSettings(**config)
        except TypeError as error:
            raise PluginConfigError(f"TrafficTaskGenerator needs service_url, spec and generator: {error}") from error
        token = environ.get(settings.token_env, "")
        if not token:
            raise PluginConfigError(f"TrafficTaskGenerator needs a workspace access token in {settings.token_env}")
        return cls(PlatformGenerationService(settings.service_url, token), settings, state)

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        sessions = [
            session
            for session in traffic_sessions(request.source_records)
            if session.score is not None and session.score <= self.settings.max_score
        ]
        files, left_out = record_files(sessions, self.settings.max_source_bytes)
        if left_out:
            logger.warning(
                "generation %d leaves out %d sessions over the source limit", request.generation, len(left_out)
            )
        if not files:
            if any(
                self.state.read(f"{prefix}/{request.generation:05d}") is not None for prefix in ("run", "starting")
            ):
                raise RuntimeError("the generation already has a start for another source window")
            logger.info("generation %d has no failed session within the source limit", request.generation)
            return ()
        excluded = set(left_out)
        selected = {
            session.source_folder: session for session in sessions if session.report.agent_record_id not in excluded
        }
        run, stage = await self.started_run(request.generation, files, selected)
        run = await self.ended_run(run)
        if run.state != "finished":
            raise RuntimeError(f"the generation run {run.run_id} ended {run.state}: {run.error or 'no error text'}")
        publications = await self.service.published_tasks(run.run_id, stage)
        logger.info("generation %d: run %s published %d tasks", request.generation, run.run_id, len(publications))
        return await self.downloaded_tasks(publications, selected)

    async def started_run(
        self, generation: int, files: Mapping[str, str], sessions: Mapping[str, TrafficSession]
    ) -> tuple[GenerationRun, str]:
        """Create one start intent per attempt. Only that attempt can record the accepted run."""
        key = f"run/{generation:05d}"
        body = {
            "spec": self.settings.spec,
            "generator": self.settings.generator,
            "sources": [
                {"name": SOURCE_NAME, "kind": "records", "id": f"generation-{generation:05d}", "files": dict(files)}
            ],
            "params": dict(self.settings.params),
            "targets": dict(self.settings.targets),
        }
        inputs = [
            self.settings.service_url.rstrip("/"),
            files,
            {name: session.record_ids for name, session in sessions.items()},
        ]
        fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

        def read_attempt() -> tuple[str | None, dict | None]:
            stored = self.state.read(key)
            if stored is None:
                return None, None
            attempt = json.loads(stored)
            if isinstance(attempt, dict) and set(attempt) == {"run_id"}:
                return stored, {"state": "accepted", "stage": self.settings.stage, **attempt}
            if not isinstance(attempt, dict) or attempt.get("state") not in ("starting", "accepted"):
                raise RuntimeError(f"generation {generation} has an unknown start record")
            if attempt.get("input_digest") != fingerprint:
                raise RuntimeError(f"generation {generation} already has a start for different inputs")
            return stored, attempt

        stored, attempt = read_attempt()
        if attempt is None or attempt["state"] == "accepted":
            if attempt is not None:
                run = await self.service.run(attempt["run_id"])
                if run.state not in ("failed", "cancelled"):
                    return run, attempt["stage"]
            elif self.state.read(f"starting/{generation:05d}") is not None:
                raise RuntimeError(f"generation {generation} has a legacy pending start; restore its verified run ID")
            attempt = {
                "state": "starting",
                "request_id": uuid4().hex,
                "input_digest": fingerprint,
                "stage": self.settings.stage,
                "body": body,
            }
            pending = json.dumps(attempt, separators=(",", ":"))
            if self.state.compare_and_swap(key, stored, pending):
                stored = pending
            else:
                # Join the winning attempt. A late caller cannot rotate its successor.
                stored, attempt = read_attempt()
                if attempt is None:
                    raise RuntimeError(f"generation {generation} lost its start record")
                if attempt["state"] == "accepted":
                    return await self.service.run(attempt["run_id"]), attempt["stage"]

        run = await self.service.start(request_id=attempt["request_id"], **attempt["body"])
        accepted = json.dumps(
            {key: value for key, value in attempt.items() if key != "body"}
            | {"state": "accepted", "run_id": run.run_id},
            separators=(",", ":"),
        )
        if not self.state.compare_and_swap(key, stored, accepted) and self.state.read(key) != accepted:
            raise RuntimeError(f"generation {generation} no longer owns the accepted start")
        return run, attempt["stage"]

    async def ended_run(self, run: GenerationRun) -> GenerationRun:
        """``run`` once it ended. A run that has not ended within ``run_timeout_seconds`` is cancelled."""
        deadline = time.monotonic() + self.settings.run_timeout_seconds
        while not run.ended:
            if time.monotonic() >= deadline:
                await self.service.cancel(run.run_id)
                raise TimeoutError(f"the generation run {run.run_id} ran past {self.settings.run_timeout_seconds} s")
            await asyncio.sleep(self.settings.poll_seconds)
            run = await self.service.run(run.run_id)
        return run

    async def downloaded_tasks(
        self, publications: tuple[PublishedTask, ...], sessions: Mapping[str, TrafficSession]
    ) -> tuple[HarborTask, ...]:
        """The tasks in the publication receipts. Each task's source records are those of the sessions that it names among
        its own source records. The run names the session by its source folder."""
        tasks = []
        for publication in publications:
            with tempfile.TemporaryDirectory(prefix="reef-traffic-tasks-") as scratch:
                task = read_harbor_task(await self.service.download_task(publication, Path(scratch)))
                folders = task.source_agent_record_ids
                if not folders or any(folder not in sessions for folder in folders):
                    raise RuntimeError(f"published task {task.name} has source records outside the accepted window")
                named = [sessions[folder] for folder in folders]
                ids = tuple(dict.fromkeys(record_id for session in named for record_id in session.record_ids))
                tasks.append(replace(task, source_agent_record_ids=ids))
        return tuple(tasks)

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        if not self.settings.oracle_check:
            return TaskValidationResult()
        with tempfile.TemporaryDirectory(prefix="reef-traffic-check-") as scratch:
            path = write_harbor_task(task, Path(scratch))
            result = await asyncio.to_thread(oracle_check, path, environment=self.settings.oracle_environment)
        return TaskValidationResult() if result.is_solvable else TaskValidationResult((result.reason,))

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        rows: list[JsonValue] = []
        for result in results:
            match result:
                case RolledOutTask(task=task, rollout_rewards=rewards):
                    rows.append({"task": task.name, "result": "rolled_out", "rewards": list(rewards)})
                case RejectedTask(task=task, reason=reason):
                    rows.append({"task": task.name, "result": "rejected", "reason": reason})
                case HeldOutTask(task=task):
                    rows.append({"task": task.name, "result": "held_out"})
                case FailedTask(task=task, error=error):
                    rows.append({"task": task.name, "result": "failed", "reason": error})
        self.state.write(f"results/{generation:05d}", json.dumps(rows))
