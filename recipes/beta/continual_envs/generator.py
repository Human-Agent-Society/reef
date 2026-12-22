"""TrafficTaskGenerator: Harbor tasks built from the failed sessions of live traffic by a generation service.

The flow of one generation, in the order it runs:

    generate        The round's records become traffic sessions (``sessions.traffic_sessions``). The sessions that
                    scored at most ``max_score`` go to a new generation run of ``spec`` as a ``records`` source. The
                    generator then collects: it reads every run of the scenario that still works, this round's and
                    those of earlier rounds, and takes each task that a run published and no generation kept. It
                    returns as soon as ``min_tasks`` new tasks downloaded, or when no run still works. A round with
                    no failed session (a collection round of the stage) takes the tasks that are there and returns.
                    So a run goes on across rounds: a task that one round's training does not wait for trains in a
                    later round.
                    Each task is the revision that the run published: its files must have the digest of the run's
                    receipt. It gets the record IDs of the sessions that it came from as its source records; a name
                    that is not a session of its run's source is dropped.
    validate        Harbor's oracle and nop agents on this host: the reference solution scores 1 and doing nothing
                    scores below 1. The training rollouts run on this host, so a task whose environment does not
                    build here does not train.
    record_results  The first rollout rewards of each task of the generation go to the state document
                    ``results/<generation>``, which an analysis reads. Results of no task release the
                    generation's offer (below).

A run has no time limit. A run that is stuck, whose stage counts have not changed for ``stall_seconds`` while it
runs, is cancelled; its tasks that passed before still train. A run that ended ``failed`` or ``cancelled`` gives the
tasks that it published, like one that finished. A run of the generation that ended so before it published a task
fails the generation's attempt, after ``FAILED_START_SECONDS``: the next attempt starts a new run, and after the last
attempt the next round finishes the generation.

The generation service owns the method: its spec mines environments from the failures, builds and reviews tasks,
and keeps what the reviews learned about building tasks (the stage memory of its generator). The generator here only
moves sessions in and tasks out, so a deployment changes the method by changing the spec.

The state keeps every run, so a restart goes on collecting from the runs that work and starts no second run for a
generation:

    pending/<generation>    {path: text}: the files of the run's source, until the service queued the run
    attempt/<generation>    {attempt}: the attempt of the generation's next start, 0 when absent
    run/<generation>        {run_id, request_id, attempt, stage}: written when the service queued the run
    sessions/<generation>   {source folder: [record ID]}: the sessions that the run builds from, for source records
    offered/<generation>    [item]: the items ``<run>/<stage>/<item>`` that the generation's last generate call
                            returned, until the next generate call
    delivered/<run>/<stage>/<item>   {generation}: that generation kept the item's revision
    done/<generation>       {state}: the run ended, and each task that it published was delivered

A task counts as delivered only after its generation kept it. A generate call writes ``offered/<generation>`` just
before it returns, and the recipe saves the returned tasks as the generation's candidates before it can stop. The
recipe calls generate for a generation only while the generation has no candidates, and for another generation only
after it saved them: it finishes an incomplete generation first, also after a restart. So the next generate
call reads each offer: an offer of another generation was kept, and its items become ``delivered``; an offer of the
called generation was not kept, and its items go out again. A call that a deadline cancels, or that fails, writes no
offer, and the next generate call takes its tasks again. Each item is in at most one offer, so no two generations
keep it. A generation that ends after its failed attempts without saved candidates gets results of no task, before the
next generate call; ``record_results`` then removes its offer, so its items go out again. If that delivery fails until
the next generate call, that call takes the offer as kept. One case still loses an offer: a generation that saved its
candidates and ended before their checks passed. Reef rejects them, so ``record_results`` gets their results and the
next generate call takes the offer as kept, although no check ran. Telling those rejections apart needs a change of
the ``TaskGenerator`` contract.

Each start carries a request ID that the attempt gives: the SHA-256 of the generator, the run's source (the window
of sessions) and the attempt (``start_request_id``). The service gives the run of an earlier start with the same
request ID, so a start whose answer was lost, a restart, and two callers of one attempt all get one run, and nothing
is saved before the start. A run of the generation that ended before it published a task ends the attempt: the
generator writes the next attempt, so the next start makes a new run. A start that the service refuses as a conflict
(409) ends the attempt too: ``spec``, ``params`` or ``targets`` changed after a start whose answer was lost, and the
run of that start is not collected. The service must keep the request ID of a run as long as a generation can start
again.

A start that the service refuses because the workspace has its most queued and running runs (429) waits in
``pending/<generation>`` and is tried again at each look of a collection; the generation waits for it. A pending
start of an earlier generation, whose round already ended, does not stop or hold a later generation: a failure that
can pass leaves it pending for the next look, and another refusal (4xx) ends it, with an error in the log, and its
sessions build no task.

Older records: a ``run`` record of only ``{run_id}`` reads its tasks from ``stage``, and its tasks that went out under
``delivered/<task name>`` are not delivered again. A ``starting/<generation>`` record of an older start without a
``run`` record cannot name a run that the service queued (``OlderStartError``). Its generation fails, and its start
waits, until an operator writes the verified ``run/<generation>`` record, or removes ``starting/<generation>`` when
the service queued no run for it (as after a 429).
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
from http import HTTPStatus
from pathlib import Path
from typing import Any, Self

from recipes.beta.continual_envs.generation_service import (
    GenerationRefusedError,
    GenerationRun,
    GenerationService,
    GenerationServiceError,
    PlatformGenerationService,
    PublishedTask,
)
from recipes.beta.continual_envs.sessions import record_files, traffic_sessions
from reef.core.plugins import PluginConfigError
from reef.core.tasks.harbor import HarborTask, read_harbor_task, write_harbor_task
from reef.protocol.base import JsonValue
from reef.protocol.samples.generator import TaskGenerationRequest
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

logger = logging.getLogger(__name__)

#: The name of the run source that carries the sessions; the spec's mine stage reads it.
SOURCE_NAME = "traffic"
#: The generation service's limit of the files of one source is 16 MiB; the rest is room for the JSON around them.
DEFAULT_MAX_SOURCE_BYTES = 15 * 1024**2
#: The wait after a run of this generation ended before it published a task, before the next attempt starts a run.
FAILED_START_SECONDS = 600.0


class OlderStartError(RuntimeError):
    """A generation has a ``starting/<generation>`` record of an older version of the generator and no run record, so
    the generator cannot tell whether the service queued a run for it. ``started_run`` raises it; an operator resolves
    it (the module docstring)."""


def start_request_id(generator: str, source: Mapping[str, JsonValue], attempt: int) -> str:
    """The request ID of the start of ``generator``'s run on ``source`` (the run's source of sessions) in the
    generation's attempt ``attempt``: the hex SHA-256 of the three as canonical JSON. One attempt on one source always
    gives the same ID, and a new attempt or another window gives another. The sessions' record IDs in the source's
    files keep the IDs of two scenarios apart."""
    canonical = json.dumps([generator, source, attempt], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def delivered_item(task: PublishedTask) -> str:
    """The item of the published revision ``task`` in the generator's state: ``<run>/<stage>/<item>``."""
    return f"{task.run_id}/{task.stage}/{task.item_id}"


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
        self.settle_offers(request.generation)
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
            # A task names its sessions by the folders of its run's source; a session left out is not in it.
            ids = {
                session.source_folder: list(session.record_ids)
                for session in sessions
                if session.report.agent_record_id not in left_out
            }
            self.state.write(f"sessions/{request.generation:05d}", json.dumps(ids))
            if self.state.read(f"run/{request.generation:05d}") is None:
                self.state.write(f"pending/{request.generation:05d}", json.dumps(files))
        else:
            logger.info("generation %d has no failed session", request.generation)
        tasks = await self.collected(request.generation, wait=bool(sessions))
        # No await follows: the recipe saves the tasks before the generation can stop (the module docstring).
        self.state.write(f"offered/{request.generation:05d}", json.dumps(list(tasks)))
        return tuple(tasks.values())

    def settle_offers(self, generation: int) -> None:
        """Read each offer before a generate call of ``generation``. The recipe kept the offer of another
        generation, so its items become delivered to it. It did not keep an earlier offer of ``generation``, so that
        offer is removed and its items go out again."""
        for key in self.state.keys("offered/"):
            offered = int(key.removeprefix("offered/"))
            if offered != generation:
                for item in json.loads(self.state.read(key) or "[]"):
                    self.state.write(f"delivered/{item}", json.dumps({"generation": offered}))
            self.state.remove(key)

    async def started_run(self, generation: int, files: Mapping[str, str]) -> GenerationRun:
        """The run of ``generation``: the one that the state names, or the run of the generation's attempt, which
        the service queues at the first start with the attempt's request ID. A generation has one run per attempt:
        a later attempt of the generation collects from it, also after it ended."""
        if (document := self.state.read(f"run/{generation:05d}")) is not None:
            return await self.service.run(json.loads(document)["run_id"])
        if self.state.read(f"starting/{generation:05d}") is not None:
            raise OlderStartError(
                f"generation {generation} has an older start record that names no run: write its verified run ID "
                f"to run/{generation:05d}, or remove starting/{generation:05d} if the service queued no run for it"
            )
        attempt = json.loads(self.state.read(f"attempt/{generation:05d}") or '{"attempt": 0}')["attempt"]
        source: dict[str, JsonValue] = {
            "name": SOURCE_NAME,
            "kind": "records",
            "id": f"generation-{generation:05d}",
            "files": dict(files),
        }
        request_id = start_request_id(self.settings.generator, source, attempt)
        try:
            run = await self.service.start(
                request_id=request_id,
                spec=self.settings.spec,
                generator=self.settings.generator,
                sources=[source],
                params=self.settings.params,
                targets=self.settings.targets,
            )
        except GenerationRefusedError as error:
            # The request ID has another body: ``spec``, ``params`` or ``targets`` changed after a start whose answer
            # was lost. That ends the attempt, so the next start of the generation has a new request ID.
            if error.status == HTTPStatus.CONFLICT:
                self.state.write(f"attempt/{generation:05d}", json.dumps({"attempt": attempt + 1}))
            raise
        record = {"run_id": run.run_id, "request_id": request_id, "attempt": attempt, "stage": self.settings.stage}
        self.state.write(f"run/{generation:05d}", json.dumps(record))
        logger.info(
            "generation %d: run %s of %s with %d sessions, attempt %d",
            generation,
            run.run_id,
            self.settings.spec,
            len(files),
            attempt,
        )
        return run

    async def start_pending(self, current: int) -> int:
        """Start the run of each generation that waits for one, oldest first, and return how many wait for a free
        run of the workspace. A start that the service refuses because the workspace has its most queued and running
        runs (429) waits for the next look, with the starts after it, and the runs that work meanwhile give their
        tasks. A start that fails otherwise raises its error for the generation ``current`` only; the start of
        another generation does not stop this one's, and is not work that this one waits for: a refusal (4xx) ends
        that start, a failure that can pass leaves it pending for the next look, and an ``OlderStartError`` leaves
        it pending for an operator."""
        pending = sorted(self.state.keys("pending/"))
        for index, key in enumerate(pending):
            generation = int(key.removeprefix("pending/"))
            try:
                await self.started_run(generation, json.loads(self.state.read(key) or "{}"))
            except GenerationRefusedError as error:
                if error.status == HTTPStatus.TOO_MANY_REQUESTS:
                    logger.info("generation %d waits for a free run of the workspace", generation)
                    return len(pending) - index
                if generation == current:
                    raise
                logger.error("the start of generation %d was refused, and ends: %s", generation, error)
                self.state.remove(key)
                continue
            except GenerationServiceError as error:
                if generation == current:
                    raise
                logger.warning("the start of generation %d waits for the next look: %s", generation, error)
                continue
            except OlderStartError as error:
                if generation == current:
                    raise
                logger.error("the start of generation %d waits for an operator: %s", generation, error)
                continue
            self.state.remove(key)
        return 0

    async def collected(self, generation: int, *, wait: bool) -> dict[str, HarborTask]:
        """The tasks that the runs published and no generation kept, by their item ``<run>/<stage>/<item>``, each
        once. With ``wait``, once ``min_tasks`` of them downloaded or no run works; without it, after one look. A run
        that ended, and whose tasks were all delivered, is done and is not read again."""
        tasks: dict[str, HarborTask] = {}
        while True:
            fresh: dict[str, list[PublishedTask]] = {}
            working = await self.start_pending(generation)  # a run that waits to start is work to come
            for key in sorted(self.state.keys("run/")):
                run_generation = key.removeprefix("run/")
                if self.state.read(f"done/{run_generation}") is not None:
                    continue
                record = json.loads(self.state.read(key) or "{}")
                run = await self.service.run(record["run_id"])
                # A run record of an older generator has no stage: its run built the stage of the config.
                published = await self.service.published_tasks(run.run_id, record.get("stage", self.settings.stage))
                undelivered = [task for task in published if not self.delivered(task, record)]
                fresh[run_generation] = [task for task in undelivered if delivered_item(task) not in tasks]
                if run.ended and run.state != "finished" and not published and run_generation == f"{generation:05d}":
                    # It ended before it published a task (the service could not start its work): the generation's
                    # next attempt starts a new run with a new request ID, and the stage hands the sessions to the
                    # next round after the last attempt, so they are not lost. The next attempt follows from the
                    # run's own, so two callers that see the same run write the same attempt.
                    current = json.loads(self.state.read(f"attempt/{run_generation}") or '{"attempt": 0}')["attempt"]
                    self.state.write(
                        f"attempt/{run_generation}", json.dumps({"attempt": record.get("attempt", current) + 1})
                    )
                    self.state.remove(key)
                    self.state.remove(f"starting/{run_generation}")
                    await asyncio.sleep(FAILED_START_SECONDS)
                    raise RuntimeError(f"the generation run {run.run_id} ended {run.state}: {run.error}")
                if run.ended:
                    # A task that a generation took but did not keep yet is not delivered: it can go out again.
                    if not undelivered:
                        self.state.write(f"done/{run_generation}", json.dumps({"state": run.state}))
                    if run.state != "finished":
                        logger.warning("the generation run %s ended %s: %s", run.run_id, run.state, run.error)
                elif self.stuck(run):
                    await self.service.cancel(run.run_id)
                    logger.warning("the generation run %s is stuck: cancelled", run.run_id)
                else:
                    working += 1
            # Only a task that downloaded counts: one that does not is taken at a later look.
            tasks.update(await self.downloaded_tasks(fresh))
            if not wait or len(tasks) >= self.settings.min_tasks or not working:
                break
            await asyncio.sleep(self.settings.poll_seconds)
        logger.info("generation %d: %d tasks, %d runs work", generation, len(tasks), working)
        return tasks

    def stuck(self, run: GenerationRun) -> bool:
        """Whether the running ``run`` kept the same progress for ``stall_seconds``."""
        now = time.monotonic()
        seen, since = self.progress.get(run.run_id, ("", now))
        if run.progress != seen:
            self.progress[run.run_id] = (run.progress, now)
            return False
        return now - since >= self.settings.stall_seconds

    def delivered(self, task: PublishedTask, record: Mapping[str, JsonValue]) -> bool:
        """Whether the revision ``task`` of the run of ``record`` went to a generation. The run of an older record
        delivered its tasks by name."""
        if self.state.read(f"delivered/{delivered_item(task)}") is not None:
            return True
        return "request_id" not in record and self.state.read(f"delivered/{task.name}") is not None

    async def downloaded_tasks(self, published: Mapping[str, list[PublishedTask]]) -> dict[str, HarborTask]:
        """The task revisions ``published`` of each run's generation, by their item (``delivered_item``). A task's
        source records are those of the sessions that it names among its own source records: the run names each
        session by its source folder. A name that is not a session of the run's source is dropped. A task that does
        not download now, or whose files do not have its receipt's digest, is taken at a later look."""
        tasks = {}
        for run_generation, run_tasks in published.items():
            sessions = json.loads(self.state.read(f"sessions/{run_generation}") or "{}")
            for publication in run_tasks:
                # Two runs can publish revisions of one task name: each downloads to its own directory.
                with tempfile.TemporaryDirectory(prefix="reef-traffic-tasks-") as scratch:
                    try:
                        task = read_harbor_task(await self.service.download_task(publication, Path(scratch)))
                    except GenerationServiceError as error:
                        logger.warning("the task %s is left for a later collection: %s", publication.name, error)
                        continue
                named = [sessions[folder] for folder in task.source_agent_record_ids if folder in sessions]
                ids = tuple(dict.fromkeys(record_id for record_ids in named for record_id in record_ids))
                tasks[delivered_item(publication)] = replace(task, source_agent_record_ids=ids)
        return tasks

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        if not self.settings.oracle_check:
            return TaskValidationResult()
        with tempfile.TemporaryDirectory(prefix="reef-traffic-check-") as scratch:
            path = write_harbor_task(task, Path(scratch))
            result = await asyncio.to_thread(oracle_check, path, environment=self.settings.oracle_environment)
        return TaskValidationResult() if result.is_solvable else TaskValidationResult((result.reason,))

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        offer = self.state.read(f"offered/{generation:05d}")
        if not results and offer is not None:
            # A generation with no candidate did not keep its offer: the offered tasks go out again.
            if json.loads(offer):
                logger.warning("generation %d ended without saving its offered tasks; they go out again", generation)
            self.state.remove(f"offered/{generation:05d}")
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
