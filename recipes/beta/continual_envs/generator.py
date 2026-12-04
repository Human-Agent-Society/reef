"""TrafficTaskGenerator: Harbor tasks built from the failed sessions of live traffic by a generation service.

The flow of one generation, in the order it runs:

    generate        The round's records become traffic sessions (``sessions.traffic_sessions``). The sessions that
                    scored at most ``max_score`` go to a new generation run of ``spec`` as a ``records`` source. The
                    generator then collects: it reads every run of the scenario that still works, this round's and
                    those of earlier rounds, and takes each task that a run published since the last collection. It
                    returns as soon as ``min_tasks`` new tasks downloaded, or when no run still works. A round with
                    no failed session (a collection round of the stage) takes the tasks that are there and returns.
                    So a run goes on across rounds: a task that one round's training does not wait for trains in a
                    later round.
                    Each task gets the record IDs of the session that it came from as its source records.
    validate        Harbor's oracle and nop agents on this host: the reference solution scores 1 and doing nothing
                    scores below 1. The training rollouts run on this host, so a task whose environment does not
                    build here does not train.
    record_results  The first rollout rewards of each task of the generation go to the state document
                    ``results/<generation>``, which an analysis reads.

A run has no time limit. A run that is stuck, whose stage counts have not changed for ``stall_seconds`` while it
runs, is cancelled; its tasks that passed before still train. A run that ended ``failed`` or ``cancelled`` gives the
tasks that it published, like one that finished. A run of the generation that ended so before it published a task
fails the generation's attempt, after ``FAILED_START_SECONDS``: the next attempt starts a new run, and after the last
attempt the stage gives the round's sessions to the next round.

The generation service owns the method: its spec mines environments from the failures, builds and reviews tasks,
and keeps what the reviews learned about building tasks (the stage memory of its generator). The generator here only
moves sessions in and tasks out, so a deployment changes the method by changing the spec.

The state keeps every run, so a restart goes on collecting from the runs that work and starts no second run for a
generation:

    starting/<generation>   {requested_at}: written before the start of the run
    run/<generation>        {run_id}: written when the service queued the run
    sessions/<generation>   {report ID: [record ID]}: the sessions that the run builds from, for the source records
    delivered/<task>        {generation}: the task went to that generation
    done/<generation>       {state}: the run ended, and each task that it published was delivered

A start that the service refuses because the workspace has its most queued and running runs (429) waits in
``pending/<generation>`` (the run's files) and is tried again at each look of a collection. A start whose answer was
lost leaves ``starting`` only. After a restart, the newest run of ``generator`` queued after
``requested_at`` that no other generation names is the run of the generation; with none, the generation starts a run
again.
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Self

from recipes.beta.continual_envs.generation_service import (
    GenerationRun,
    GenerationService,
    GenerationServiceError,
    PlatformGenerationService,
)
from recipes.beta.continual_envs.sessions import record_files, traffic_sessions
from reef.core.plugins import PluginConfigError
from reef.core.tasks import HarborTask, read_harbor_task, write_harbor_task
from reef.core.values import JsonValue
from reef.samples.generated_tasks.generator import (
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
#: How far the service's clock may be behind this host's when the generator looks for a run that a lost answer queued.
CLOCK_SKEW_SECONDS = 120.0
#: The wait after a run of this generation ended before it published a task, before the next attempt starts a run.
FAILED_START_SECONDS = 600.0


@dataclass(frozen=True)
class TrafficGeneratorSettings:
    """The config of ``TrafficTaskGenerator``.

    Values: ``service_url`` is the Reef Platform's http or https URL, and ``token_env`` the variable of the
    deployment's environment that holds a workspace access token with the scope ``generators:write``. ``spec`` names
    the generation spec (``<name>`` or ``<name>@<version>``), and ``generator`` the service's generator, whose item
    tables and stage memory every generation of the scenario shares. ``stage`` is the spec's build stage that
    publishes the tasks. ``params`` and ``targets`` go to each run as they are. A session is a failure when its
    report's score is at most ``max_score``, in [0, 1]; 1 sends every scored session. ``max_source_bytes`` > 0 bounds
    the files of one run's source. A generation returns once ``min_tasks`` > 0 new tasks are there (one task job's
    tasks), or when no run works; a generation with no failed session looks once. The runs are read every ``poll_seconds`` > 0, and a running run whose stage counts
    have not changed for ``stall_seconds`` > 0 is stuck and is cancelled. ``oracle_check`` runs Harbor's oracle and nop agents on each task, in the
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
    min_tasks: int = 8
    stall_seconds: float = 2 * 3600.0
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
            "min_tasks": self.min_tasks,
            "stall_seconds": self.stall_seconds,
            "poll_seconds": self.poll_seconds,
        }
        for name, number in numbers.items():
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                raise PluginConfigError(f"TrafficTaskGenerator {name} must be a number")
        if not 0 <= self.max_score <= 1:
            raise PluginConfigError("TrafficTaskGenerator max_score must be from 0 to 1")
        if not isinstance(self.max_source_bytes, int) or self.max_source_bytes <= 0:
            raise PluginConfigError("TrafficTaskGenerator max_source_bytes must be a whole number above 0")
        if not isinstance(self.min_tasks, int) or self.min_tasks <= 0:
            raise PluginConfigError("TrafficTaskGenerator min_tasks must be a whole number above 0")
        if self.stall_seconds <= 0 or self.poll_seconds <= 0:
            raise PluginConfigError("TrafficTaskGenerator stall_seconds and poll_seconds must be above 0")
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
        #: The progress of each running run when it last changed, and the time of that change.
        self.progress: dict[str, tuple[str, float]] = {}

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
        if sessions:
            files, left_out = record_files(sessions, self.settings.max_source_bytes)
            if left_out:
                logger.warning(
                    "generation %d leaves out %d sessions over the source limit", request.generation, len(left_out)
                )
            ids = {session.report.agent_record_id: list(session.record_ids) for session in sessions}
            self.state.write(f"sessions/{request.generation:05d}", json.dumps(ids))
            if self.state.read(f"run/{request.generation:05d}") is None:
                self.state.write(f"pending/{request.generation:05d}", json.dumps(files))
        else:
            logger.info("generation %d has no failed session", request.generation)
        return await self.collected(request.generation, wait=bool(sessions))

    async def started_run(self, generation: int, files: Mapping[str, str]) -> GenerationRun:
        """The run of ``generation``: the one that the state names, or a new one. A generation has one run: a later
        attempt of the generation collects from it, also after it ended."""
        if (document := self.state.read(f"run/{generation:05d}")) is not None:
            return await self.service.run(json.loads(document)["run_id"])
        if (document := self.state.read(f"starting/{generation:05d}")) is not None:
            # The clocks of this host and of the service differ a little; a run of another generation is known.
            earliest = json.loads(document)["requested_at"] - CLOCK_SKEW_SECONDS
            known = {json.loads(self.state.read(key) or "{}").get("run_id") for key in self.state.keys("run/")}
            listed = await self.service.runs(self.settings.generator)
            queued = [
                run for run in listed if run.created_at >= earliest and run.run_id not in known and not run.ended
            ]
            if queued:
                self.state.write(f"run/{generation:05d}", json.dumps({"run_id": queued[0].run_id}))
                return queued[0]
        self.state.write(f"starting/{generation:05d}", json.dumps({"requested_at": time.time()}))
        source: dict[str, JsonValue] = {
            "name": SOURCE_NAME,
            "kind": "records",
            "id": f"generation-{generation:05d}",
            "files": dict(files),
        }
        run = await self.service.start(
            spec=self.settings.spec,
            generator=self.settings.generator,
            sources=[source],
            params=self.settings.params,
            targets=self.settings.targets,
        )
        self.state.write(f"run/{generation:05d}", json.dumps({"run_id": run.run_id}))
        logger.info(
            "generation %d: run %s of %s with %d sessions", generation, run.run_id, self.settings.spec, len(files)
        )
        return run

    async def start_pending(self) -> int:
        """Start the run of each generation that waits for one, oldest first, and return how many still wait. A
        start that the service refuses because the workspace has its most queued and running runs (429) waits for
        the next look, and the runs that work meanwhile give their tasks."""
        for key in sorted(self.state.keys("pending/")):
            generation = int(key.removeprefix("pending/"))
            try:
                await self.started_run(generation, json.loads(self.state.read(key) or "{}"))
            except GenerationServiceError as error:
                if "(429)" not in str(error):
                    raise
                logger.info("generation %d waits for a free run of the workspace", generation)
                break
            self.state.remove(key)
        return len(self.state.keys("pending/"))

    async def collected(self, generation: int, *, wait: bool) -> tuple[HarborTask, ...]:
        """The tasks that the runs published and no generation took yet. With ``wait``, once ``min_tasks`` of them
        downloaded or no run works; without it, after one look. A run that ended, and whose tasks were all delivered, is done and is not read again.
        """
        tasks: list[HarborTask] = []
        while True:
            fresh: dict[str, list[str]] = {}
            ended: dict[str, str] = {}
            working = await self.start_pending()  # a run that waits to start is work to come
            for key in sorted(self.state.keys("run/")):
                run_generation = key.removeprefix("run/")
                if self.state.read(f"done/{run_generation}") is not None:
                    continue
                run = await self.service.run(json.loads(self.state.read(key) or "{}")["run_id"])
                names = await self.service.published_tasks(run.run_id, self.settings.stage)
                fresh[run_generation] = [name for name in names if self.state.read(f"delivered/{name}") is None]
                if run.ended and run.state != "finished" and not names and run_generation == f"{generation:05d}":
                    # It ended before it published a task (the service could not start its work): the generation's
                    # next attempt starts a new run, and the stage hands the sessions to the next round after the
                    # last attempt, so they are not lost.
                    self.state.remove(key)
                    self.state.remove(f"starting/{run_generation}")
                    await asyncio.sleep(FAILED_START_SECONDS)
                    raise RuntimeError(f"the generation run {run.run_id} ended {run.state}: {run.error}")
                if run.ended:
                    ended[run_generation] = run.state
                    if run.state != "finished":
                        logger.warning("the generation run %s ended %s: %s", run.run_id, run.state, run.error)
                elif self.stuck(run):
                    await self.service.cancel(run.run_id)
                    logger.warning("the generation run %s is stuck: cancelled", run.run_id)
                else:
                    working += 1
            # Only a task that downloaded counts: one that does not is taken at a later collection.
            tasks += await self.downloaded_tasks(fresh, generation)
            for run_generation, state in ended.items():
                if all(self.state.read(f"delivered/{name}") is not None for name in fresh[run_generation]):
                    self.state.write(f"done/{run_generation}", json.dumps({"state": state}))
            if not wait or len(tasks) >= self.settings.min_tasks or not working:
                break
            await asyncio.sleep(self.settings.poll_seconds)
        logger.info("generation %d: %d tasks, %d runs work", generation, len(tasks), working)
        return tuple(tasks)

    def stuck(self, run: GenerationRun) -> bool:
        """Whether the running ``run`` kept the same progress for ``stall_seconds``."""
        now = time.monotonic()
        seen, since = self.progress.get(run.run_id, ("", now))
        if run.progress != seen:
            self.progress[run.run_id] = (run.progress, now)
            return False
        return now - since >= self.settings.stall_seconds

    async def downloaded_tasks(self, names: Mapping[str, list[str]], generation: int) -> tuple[HarborTask, ...]:
        """The published tasks ``names`` of each run's generation. A task's source records are those of the sessions
        that it names among its own source records: the run names a task's session by its record folder, the
        report's ID. A task that does not download now is taken at a later collection."""
        tasks = []
        with tempfile.TemporaryDirectory(prefix="reef-traffic-tasks-") as scratch:
            for run_generation, run_names in names.items():
                sessions = json.loads(self.state.read(f"sessions/{run_generation}") or "{}")
                for name in run_names:
                    try:
                        task = read_harbor_task(await self.service.download_task(name, Path(scratch)))
                    except GenerationServiceError as error:
                        logger.warning("the task %s is left for a later collection: %s", name, error)
                        continue
                    named = [sessions[folder] for folder in task.source_agent_record_ids if folder in sessions]
                    ids = tuple(dict.fromkeys(record_id for record_ids in named for record_id in record_ids))
                    tasks.append(replace(task, source_agent_record_ids=ids))
                    self.state.write(f"delivered/{name}", json.dumps({"generation": generation}))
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
