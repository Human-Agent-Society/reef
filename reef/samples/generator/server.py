"""The generator: the slow, container bound steps of task generation behind a small HTTP API.

A samples class that generates tasks runs on the trainer's record selection and must not block the trainer; it also
must not need Docker, the ``harbor`` command line or reef-eval in that process. So the steps that need
them run here, in a process ``reef serve`` starts beside the Reef server (see ``reef.deploy``):

- ``POST /proposals``: ask the designer's model for one task (a job): the generator's designer model when it
  has one, else the request's model; the reply parsed and held to the task contract, the
  designer's record id beside the task or the refusal.
- ``POST /proposals/{record_id}/report``: report a score against the designer's receipt.
- ``POST /tasks``: write a task under the tasks root, refusing a duplicate (by content hash) or a
  different task under a taken name. Writing the same task again under its name answers 200 with the
  path, so a caller can stage a task again after a stop. ``DELETE /tasks/{name}`` removes one.
- ``POST /checks``: Harbor's oracle and nop agents on a written task (a job).
- ``POST /rollouts``: an agent runs rollouts of the request's model on a written task (a job). Reef keeps no
  record of their model calls; each rollout comes back with its reward and its answered calls (``turns``).
- ``GET /jobs/{id}``: a job's state and result.
- ``GET /healthz``: ok once reef-eval imports, the harbor command line resolves and the host has what the Harbor
  environment needs (``reef.execution.sandbox.task_environment``); until then 503 naming what is missing, so ``reef serve``
  waits on a generator that cannot check tasks or run rollouts.

The request's model is the ``model`` of a proposal or rollout request, a name that Reef serves for the request's
``scenario``. A request without ``model`` asks for ``active``, the artifact that the scenario serves: each scenario
names its own model, so the generator, which serves every scenario of the deployment, has no model of its own.

Jobs run at the same time on one job worker; a rollout job waits only for the generator's rollout slots, so a
proposal or a check never waits behind rollouts. Closing the server stops the harbor runs a job has in flight, so
``reef serve`` leaves no container behind. Everything here is stateless beyond the tasks
root: a restarted generator serves the same root.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import shutil
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from aiohttp import web
from reef_client.client import ReefClientError

from reef.core.evaluation.policy import RolloutRequest
from reef.core.http import generator
from reef.core.http.generator import (
    WireError,
    checked_count,
    checked_object,
    checked_string,
    checked_tags,
    oracle_document,
    rollout_document,
)
from reef.core.tasks.harbor import (
    TASK_NAME_PATTERN,
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    read_harbor_task,
    write_harbor_task,
)
from reef.core.work.inference import ACTIVE
from reef.execution.jobs import BackgroundJobRunner, BackgroundJobWorker, Failed, SupportsReceipt
from reef.execution.processes import CURRENT_PROCESS_SCOPE
from reef.execution.sandbox.task_environment import (
    ModuleProbe,
    ReadinessProbe,
    checked_task_environment,
    task_environment_probes,
)
from reef.harness.harbor.rollouts import TaskRolloutError, TaskRolloutRunner, checked_labels
from reef.protocol.samples.generator import DesignerRequest, OracleResult, TaskRollout
from reef.samples.generator.designer import (
    Designer,
    DesignerError,
    DesignerReplyError,
    designer_messages,
    parse_harbor_reply,
)
from reef.samples.generator.harbor import GeneratedHarborTask, content_hash, harbor_task, oracle_check
from reef.samples.generator.wire import task_document, task_from_document

logger = logging.getLogger(__name__)


# ------------------------------------------------------------- the readiness


class HarborProbe(ReadinessProbe):
    """The harbor command line resolves: the configured path, or ``harbor`` on PATH."""

    name = "harbor"

    def __init__(self, *, harbor: str | None = None) -> None:
        self.harbor = harbor

    def missing(self) -> str:
        if self.harbor is None:
            return "" if shutil.which("harbor") is not None else "the harbor command line is not on PATH"
        return "" if shutil.which(self.harbor) is not None else f"{self.harbor} is not an executable"


def readiness_probes(*, harbor: str | None = None, environment: str = "docker") -> tuple[ReadinessProbe, ...]:
    """What checking a task and running its rollouts takes: reef-eval, the harbor command line, and ``environment``.

    The needs of the Harbor task environment come from ``reef.execution.sandbox.task_environment.task_environment_probes``;
    the generator adds only its own. Raise ``ValueError`` for an environment that module cannot check.
    """
    return (
        ModuleProbe("reef_eval", hint="a dependency of reef-infra; reinstall reef-infra"),
        HarborProbe(harbor=harbor),
        *task_environment_probes(environment, credential_hint="export it before reef serve starts"),
    )


# reef serve kills the generator 30 s after its term; the harbor grace and the worker's close must both fit in that
# window.
CLOSE_GRACE_S = 10.0
#: The most jobs that run or wait at the same time.
MAX_JOBS_IN_FLIGHT = 256


# ------------------------------------------------------------------ the work


class TaskChecks(ABC):
    """The check before a written task runs rollouts: Harbor's oracle and nop agents through the harbor command line."""

    @abstractmethod
    def oracle(self, task_path: Path) -> OracleResult: ...


class HarborChecks(TaskChecks):
    """The checks through the harbor command line, in one Harbor environment.

    Values: ``harbor`` is the harbor command line, or None for ``harbor`` on PATH. ``environment`` is one of
    ``reef.execution.sandbox.task_environment.PROBED_TASK_ENVIRONMENTS``.
    Purpose: ``CheckJob`` calls ``oracle``, which runs both checks in ``environment``. The default generator
    delegates process ownership and shutdown to its worker.
    """

    def __init__(self, *, harbor: str | None = None, environment: str = "docker") -> None:
        self.harbor = harbor
        self.environment = checked_task_environment(environment)

    def oracle(self, task_path: Path) -> OracleResult:
        return oracle_check(task_path, harbor=self.harbor, environment=self.environment)


class GeneratorRollouts(ABC):
    """Who runs rollouts of a written task for one arm: the served model through a Harbor agent."""

    @abstractmethod
    async def run_rollouts(
        self,
        task_path: Path,
        *,
        scenario: str,
        model: str,
        arm: str,
        count: int,
        extra_instruction_paths: Sequence[Path],
        tags: Mapping[str, str],
    ) -> tuple[TaskRollout, ...]: ...


class ReefGeneratorRollouts(GeneratorRollouts):
    """A rollout runner per call, its rollouts tagged with the arm; at most ``concurrency`` rollouts of all calls in flight.

    Values: ``reef_url`` is the Reef server the agent's calls go to, with ``token`` as its bearer or None.
    ``work_dir`` is where the runners keep trials. ``agent`` is a Harbor agent config mapping or None for
    Terminus 2, and ``agent_host`` an address of this host the task's sandbox reaches, or None. ``environment`` is
    one of ``reef.execution.sandbox.task_environment.PROBED_TASK_ENVIRONMENTS``, for every rollout. ``rollout_slots`` is a
    semaphore with ``concurrency`` slots, a positive int.
    Purpose: the generator process makes it; ``RolloutJob`` calls ``run_rollouts``. The server's job worker runs
    every rollout on its one event loop, so all calls share the rollout slots.
    """

    def __init__(
        self,
        *,
        reef_url: str,
        work_dir: Path,
        token: str | None = None,
        agent: Mapping[str, object] | None = None,
        agent_host: str | None = None,
        environment: str = "docker",
        concurrency: int = 2,
    ) -> None:
        environment = checked_task_environment(environment)
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError("concurrency must be a positive int")
        self.reef_url = reef_url
        self.work_dir = Path(work_dir)
        self.token = token
        self.agent = agent
        self.agent_host = agent_host
        self.environment = environment
        self.rollout_slots = asyncio.Semaphore(concurrency)

    async def run_rollouts(
        self,
        task_path: Path,
        *,
        scenario: str,
        model: str,
        arm: str,
        count: int,
        extra_instruction_paths: Sequence[Path],
        tags: Mapping[str, str],
    ) -> tuple[TaskRollout, ...]:
        if count < 1:
            return ()
        runner = TaskRolloutRunner(
            reef_url=self.reef_url,
            scenario=scenario,
            model=model,
            work_dir=self.work_dir,
            token=self.token,
            agent=self.agent,
            agent_host=self.agent_host,
            environment=self.environment,
            labels={**tags, "arm": arm},
            extra_instruction_paths=extra_instruction_paths,
            is_reporting=False,
            is_unrecorded=True,
            # The task's verifier finished for its oracle, so a verifier still running at its timeout is the agent's.
            verifier_timeout_reward=0.0,
        )
        request = RolloutRequest(runner.harness, runner.policy_model, str(task_path))
        return tuple(await runner.run_rollouts_async([request] * count, self.rollout_slots))


# ------------------------------------------------------------------ the jobs


class Job(ABC):
    """One unit of slow work: queued, running, then done with a result or failed with an error."""

    kind: str = ""

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.state = "queued"
        self.result: dict[str, object] | None = None
        self.error = ""

    @abstractmethod
    async def run(self) -> dict[str, object]: ...

    def document(self) -> dict[str, object]:
        return generator.job_document(self.id, self.kind, self.state, self.result, self.error)


class ProposalJob(Job):
    """One designer call: the reply parsed and held to the task contract; the record id beside the task or the refusal."""

    kind = "proposal"

    def __init__(
        self,
        designer: Designer,
        request: DesignerRequest,
        *,
        scenario: str,
        model: str,
        generation: int,
        index: int,
        tags: Mapping[str, str],
    ) -> None:
        super().__init__()
        self.designer = designer
        self.request = request
        self.scenario = scenario
        self.model = model
        self.generation = generation
        self.index = index
        self.tags = dict(tags)

    async def run(self) -> dict[str, object]:
        answer = await asyncio.to_thread(
            self.designer.answer,
            designer_messages(self.request),
            scenario=self.scenario,
            model=self.model,
            tags=self.tags,
        )
        try:
            reply = parse_harbor_reply(answer.text)
            task = harbor_task(
                GeneratedHarborTask(
                    reply=reply,
                    generation=self.generation,
                    index=self.index,
                    source_record_id=answer.record_id,
                    skill=self.request.skill,
                    difficulty=self.request.difficulty,
                )
            )
        except (DesignerReplyError, ValueError) as exc:
            return {"record_id": answer.record_id, "task": None, "refusal": f"reply refused: {exc}"}
        if self.request.inputs.source_records:
            source_record_ids = tuple(record.agent_record_id for record in self.request.inputs.source_records)
            # Each reconstruction has its own name, including repeated proposals from the same records.
            identity = json.dumps([self.scenario, source_record_ids, answer.record_id]).encode("utf-8")
            task = replace(
                task,
                name=f"harbor-history-{hashlib.sha256(identity).hexdigest()}",
                source_agent_record_ids=source_record_ids,
                metadata={**task.metadata, "designer_record_id": answer.record_id},
            )
        return {"record_id": answer.record_id, "task": task_document(task), "refusal": ""}


class CheckJob(Job):
    """One task check, with the Job state fields and kind fixed to check.

    checks implements TaskChecks; task_path is a Path for the task to check.
    run returns the serialized oracle result or propagates its error. On
    cancellation it requests process shutdown and awaits the synchronous check
    thread before propagating cancellation. The HTTP handler creates this job;
    JobRunner executes it and stores its result.
    """

    kind = "check"

    def __init__(self, checks: TaskChecks, task_path: Path) -> None:
        if not isinstance(checks, TaskChecks) or not isinstance(task_path, Path):
            raise ValueError("a check job needs TaskChecks and a task Path")
        super().__init__()
        self.checks = checks
        self.task_path = task_path

    async def run(self) -> dict[str, object]:
        pending = asyncio.create_task(asyncio.to_thread(self.checks.oracle, self.task_path))
        try:
            return oracle_document(await asyncio.shield(pending))
        except asyncio.CancelledError:
            scope = CURRENT_PROCESS_SCOPE.get()
            if scope is not None:
                scope.request_stop(grace_seconds=CLOSE_GRACE_S)
            with contextlib.suppress(RuntimeError):
                await pending
            raise


class RolloutJob(Job):
    kind = "rollouts"

    def __init__(
        self,
        rollouts: GeneratorRollouts,
        task_path: Path,
        *,
        scenario: str,
        model: str,
        arm: str,
        count: int,
        extra_instruction_paths: tuple[Path, ...],
        tags: Mapping[str, str],
    ) -> None:
        super().__init__()
        self.rollouts = rollouts
        self.task_path = task_path
        self.scenario = scenario
        self.model = model
        self.arm = arm
        self.count = count
        self.extra_instruction_paths = extra_instruction_paths
        self.tags = dict(tags)

    async def run(self) -> dict[str, object]:
        ran = await self.rollouts.run_rollouts(
            self.task_path,
            scenario=self.scenario,
            model=self.model,
            arm=self.arm,
            count=self.count,
            extra_instruction_paths=self.extra_instruction_paths,
            tags=self.tags,
        )
        return {"rollouts": [rollout_document(rollout) for rollout in ran]}


@dataclass(frozen=True)
class JobTicket(SupportsReceipt):
    """A job on the job worker.

    Values: ``receipt`` is the ID of a job that ``JobRunner`` holds.
    Purpose: ``JobRunner.submit`` makes it; the worker hands it to ``JobRunner.run``, which runs the job it names.
    """


class JobRunner(BackgroundJobRunner):
    """The generator's job registry and runner, with one BackgroundJobWorker.

    jobs maps each submitted Job.id to that Job, initially empty; lock protects
    registry access. worker executes at most MAX_JOBS_IN_FLIGHT
    jobs. submit returns the registered job or raises after removing a refused
    submission. run stores its result or error. get returns the matching job or
    None, translating worker cancellation into failed state. close stops
    admission and waits for cleanup, propagating an incomplete-close error.
    """

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        # A rollout job waits for rollout slots, not for job slots; the limit only bounds what one client can queue.
        self.worker = BackgroundJobWorker(self, thread_name="generator-jobs", concurrency=MAX_JOBS_IN_FLIGHT)

    def submit(self, job: Job) -> Job:
        with self.lock:
            self.jobs[job.id] = job
        if not self.worker.submit(JobTicket(job.id)):
            with self.lock:
                self.jobs.pop(job.id)
            raise RuntimeError("the job runner is closed")
        return job

    def get(self, job_id: str) -> Job | None:
        for result in self.worker.poll():
            if isinstance(result, Failed):
                with self.lock:
                    given_up = self.jobs[result.receipt]
                if given_up.state in ("queued", "running"):
                    given_up.error = "the job stopped before it finished"
                    given_up.state = "failed"
        with self.lock:
            return self.jobs.get(job_id)

    def close(self) -> None:
        self.worker.request_stop()
        self.worker.close()

    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        with self.lock:
            work = self.jobs[job.receipt]
        work.state = "running"
        try:
            work.result = await work.run()
        except Exception as exc:  # the job's own failure is its result; the other jobs go on
            logger.exception("%s job %s failed", work.kind, work.id)
            work.error = f"{type(exc).__name__}: {exc}"[:1000]
            work.state = "failed"
        else:
            work.state = "done"
        return job


# ---------------------------------------------------------------- the server


def error_response(status: int, message: str, **fields: object) -> web.Response:
    return web.json_response({"error": message, **fields}, status=status)


def checked_rollout_labels(value: object) -> dict[str, str]:
    """A rollout request's tags as the rollout runner's labels; ``arm`` comes from the request, so a tag may not name it."""
    tags = checked_tags(value)
    if any(name.strip().lower() == "arm" for name in tags):
        raise WireError("tags may not name 'arm'; the request's arm sets it")
    try:
        return checked_labels(tags)
    except TaskRolloutError as exc:
        raise WireError(str(exc)) from exc


class GeneratorServer:
    """Writes and checks Harbor tasks under one tasks root and runs their rollouts, for whoever asks over HTTP.

    Values: ``tasks_root`` is the directory of the written tasks. ``designer``, ``checks`` and ``rollouts`` do the
    designer calls, the oracle checks and the rollouts. ``designer_model`` is the model of every designer call, a
    non-empty string, or None: then each proposal asks for the request's model (``model_for``). ``jobs`` runs the
    jobs, and ``probes`` decide readiness. ``name_hashes`` is None until hydrated from ``tasks_root``, then maps
    each valid task directory name under ``tasks_root`` to its ``content_hash``. ``unread_names`` holds the names
    of the directories with a ``task.toml`` that could not be read as a task; each check of the index reads them
    again, so a task that was unreadable for a time joins the index. ``task_cache_lock`` serializes reads and
    updates to both and the associated write/delete disk operations.
    Purpose: ``reef.deploy.generator_process`` makes it from the deployment and serves ``app``; the HTTP routes of
    the module docstring are its handlers.
    """

    def __init__(
        self,
        *,
        tasks_root: Path,
        designer: Designer,
        checks: TaskChecks,
        rollouts: GeneratorRollouts,
        designer_model: str | None = None,
        jobs: JobRunner | None = None,
        probes: Sequence[ReadinessProbe] | None = None,
    ) -> None:
        self.tasks_root = Path(tasks_root)
        self.designer = designer
        self.checks = checks
        self.rollouts = rollouts
        # The deployment's generator section owns the Designer's model; a proposal's own model is the fallback.
        self.designer_model = designer_model
        self.jobs = jobs if jobs is not None else JobRunner()
        self.probes = tuple(probes) if probes is not None else readiness_probes()
        self.reported_missing: tuple[str, ...] = ()
        self.name_hashes: dict[str, str] | None = None
        self.unread_names: set[str] = set()
        self.task_cache_lock = threading.RLock()

    def app(self) -> web.Application:
        app = web.Application()
        app.add_routes(
            [
                web.route(generator.HEALTH.method, generator.HEALTH.path, self.healthz),
                web.route(generator.PROPOSE.method, generator.PROPOSE.path, self.propose),
                web.route(generator.REPORT.method, generator.REPORT.path, self.report_proposal),
                web.route(generator.WRITE.method, generator.WRITE.path, self.write_task),
                web.route(generator.DELETE.method, generator.DELETE.path, self.delete_task),
                web.route(generator.CHECK.method, generator.CHECK.path, self.check),
                web.route(generator.ROLLOUTS.method, generator.ROLLOUTS.path, self.run_rollouts),
                web.route(generator.JOB.method, generator.JOB.path, self.job),
            ]
        )
        app.on_cleanup.append(self.close)
        return app

    async def close(self, app: web.Application) -> None:
        self.jobs.close()

    # ------------------------------------------------------------- helpers

    def known_hashes(self) -> set[str]:
        """The content hashes of the tasks under the root, so one is never written twice."""
        with self.task_cache_lock:
            if self.name_hashes is None:
                self.unread_names = (
                    {entry.name for entry in self.tasks_root.iterdir() if entry.is_dir()}
                    if self.tasks_root.is_dir()
                    else set()
                )
                self.name_hashes = {}
            for name in sorted(self.unread_names):
                entry = self.tasks_root / name
                if not (entry / "task.toml").is_file():
                    self.unread_names.discard(name)
                    continue
                try:
                    self.name_hashes[name] = content_hash(read_harbor_task(entry))
                except HarborTaskError:
                    continue
                self.unread_names.discard(name)
            return set(self.name_hashes.values())

    def store_task(self, task: HarborTask) -> tuple[int, dict[str, object]]:
        """Check for an existing task or duplicate, write ``task``, and update ``name_hashes`` atomically.

        Returns ``(status, body)``: 200 when the same task is already written, 201 when it is newly written, or 409
        for a duplicate content hash or a different task under the same name.
        """
        with self.task_cache_lock:
            if self.holds_task(task):
                path = self.tasks_root / task.name
                return 200, {"path": str(path), "name": task.name, "digest": task.digest}
            digest = content_hash(task)
            if digest in self.known_hashes():
                stale = [
                    name
                    for name, cached in (self.name_hashes or {}).items()
                    if cached == digest and not (self.tasks_root / name).is_dir()
                ]
                if self.name_hashes is not None:
                    for name in stale:
                        self.name_hashes.pop(name, None)
                if digest in (self.name_hashes or {}).values():
                    return 409, {"error": "duplicate of a task already under the root", "duplicate": True}
            try:
                path = write_harbor_task(task, self.tasks_root)
            except HarborTaskConflictError as exc:
                return 409, {"error": f"a different task holds the name {task.name}: {exc}", "duplicate": False}
            if self.name_hashes is not None:
                self.name_hashes[task.name] = digest
            return 201, {"path": str(path), "name": task.name, "digest": task.digest}

    def remove_task(self, name: str) -> bool:
        """Delete task directory ``name`` under ``tasks_root`` and evict it from ``name_hashes``.

        Returns True when the directory existed and was removed, or False when no directory existed (still evicting
        any stale cached entry). Propagates ``OSError`` from ``shutil.rmtree`` and reconciles ``name_hashes`` with
        the directory's remaining state before re-raising.
        """
        path = self.tasks_root / name
        with self.task_cache_lock:
            self.unread_names.discard(name)
            if not path.is_dir():
                if self.name_hashes is not None:
                    self.name_hashes.pop(name, None)
                return False
            try:
                shutil.rmtree(path)
            except OSError:
                if self.name_hashes is not None:
                    if not path.is_dir():
                        self.name_hashes.pop(name, None)
                    else:
                        try:
                            self.name_hashes[name] = content_hash(read_harbor_task(path))
                        except HarborTaskError:
                            self.name_hashes.pop(name, None)
                            self.unread_names.add(name)
                        except OSError:
                            pass
                raise
            if self.name_hashes is not None:
                self.name_hashes.pop(name, None)
            return True

    def holds_task(self, task: HarborTask) -> bool:
        """Whether the tasks root holds this task under its name, with the same digest."""
        path = self.tasks_root / task.name
        if not (path / "task.toml").is_file():
            return False
        try:
            return read_harbor_task(path).digest == task.digest
        except HarborTaskError:
            return False

    def task_path_for(self, value: object) -> Path:
        """A task directory under the root, named by path or by name; anything else is refused."""
        if not isinstance(value, str) or not value:
            raise WireError("path must name a task directory under the tasks root")
        root = self.tasks_root.resolve()
        path = (root / value).resolve() if "/" not in value else Path(value).resolve()
        if path.parent != root or not (path / "task.toml").is_file():
            raise WireError(f"{value} is not a task directory under {self.tasks_root}")
        return path

    def model_for(self, body: Mapping[str, object]) -> str:
        """The model that ``body`` names, else ``active``, the artifact that the body's scenario serves.

        Raises ``WireError`` when ``body`` has a ``model`` that is not a non-empty string.
        """
        model = body.get("model", ACTIVE)
        if not isinstance(model, str) or not model:
            raise WireError("model must name a model that the scenario serves, or be left out for its active model")
        return model

    async def body_of(self, request: web.Request) -> dict[str, object]:
        try:
            return checked_object(await request.json(), "the request body")
        except json.JSONDecodeError as exc:
            raise WireError(f"the request body is not JSON: {exc}") from exc

    def submitted(self, job: Job) -> web.Response:
        self.jobs.submit(job)
        return web.json_response({"job": job.id}, status=202)

    def missing_needs(self) -> dict[str, str]:
        """Every probe's reason for not being met, by name; empty when the generator can check tasks and run rollouts."""
        reasons: dict[str, str] = {}
        for probe in self.probes:
            reason = probe.missing()
            if reason:
                reasons[probe.name] = reason
        return reasons

    # ------------------------------------------------------------ handlers

    async def healthz(self, request: web.Request) -> web.Response:
        reasons = await asyncio.to_thread(self.missing_needs)
        missing = tuple(reasons)
        # The readiness wait probes several times a second; the reasons go to the log once per change.
        if missing and missing != self.reported_missing:
            logger.warning(
                "the generator is not ready: %s", "; ".join(f"{name}: {reason}" for name, reason in reasons.items())
            )
        self.reported_missing = missing
        document: dict[str, object] = {"ok": not missing, "tasks_root": str(self.tasks_root)}
        if missing:
            return web.json_response({**document, "missing": list(missing), "reasons": reasons}, status=503)
        return web.json_response(document)

    async def propose(self, request: web.Request) -> web.Response:
        try:
            body = await self.body_of(request)
            scenario, designer_request = generator.designer_request(body)
            job = ProposalJob(
                self.designer,
                designer_request,
                scenario=scenario,
                model=self.designer_model or self.model_for(body),
                generation=checked_count(body.get("generation", 0), "generation"),
                index=checked_count(body.get("index", 0), "index"),
                tags=checked_tags(body.get("tags")),
            )
        except (WireError, ValueError) as exc:
            return error_response(400, str(exc))
        return self.submitted(job)

    async def report_proposal(self, request: web.Request) -> web.Response:
        record_id = request.match_info["record_id"]
        try:
            body = await self.body_of(request)
            scenario, score, metadata = generator.report_fields(body)
        except WireError as exc:
            return error_response(400, str(exc))
        try:
            report_id = await asyncio.to_thread(
                self.designer.report, record_id, scenario=scenario, score=float(score), metadata=metadata
            )
        except (DesignerError, ReefClientError, OSError) as exc:
            return error_response(502, str(exc))
        return web.json_response({"agent_record_id": report_id})

    async def write_task(self, request: web.Request) -> web.Response:
        try:
            task = task_from_document(await self.body_of(request))
        except WireError as exc:
            return error_response(400, str(exc))
        status, body = await asyncio.to_thread(self.store_task, task)
        return web.json_response(body, status=status)

    async def delete_task(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        if not TASK_NAME_PATTERN.fullmatch(name) or ".." in name:
            return error_response(400, f"{name!r} is not a task name")
        # A name absent now is answered at once: a write that takes the name before the delete runs keeps its task.
        if not (self.tasks_root / name).is_dir():
            return error_response(404, f"no task {name} under {self.tasks_root}")
        try:
            removed = await asyncio.to_thread(self.remove_task, name)
        except OSError:
            # A recipe deletes the copy it validated after the checks end. A failed delete leaves files behind but
            # must not turn that validation outcome into an error, so the route answers 204 as before.
            logger.warning("could not delete task %s under %s", name, self.tasks_root, exc_info=True)
            removed = True
        if not removed:
            return error_response(404, f"no task {name} under {self.tasks_root}")
        return web.Response(status=204)

    async def check(self, request: web.Request) -> web.Response:
        try:
            body = await self.body_of(request)
            job = CheckJob(self.checks, self.task_path_for(body.get("path")))
        except WireError as exc:
            return error_response(400, str(exc))
        return self.submitted(job)

    async def run_rollouts(self, request: web.Request) -> web.Response:
        try:
            body = await self.body_of(request)
            task_path = self.task_path_for(body.get("path"))
            extra = body.get("extra_instruction_files", [])
            if not isinstance(extra, list) or any(not isinstance(item, str) or not item for item in extra):
                raise WireError("extra_instruction_files must be a list of paths relative to the task")
            extra_paths = tuple((task_path / item).resolve() for item in extra)
            # The rollout returns the text of each file, so a file outside the task is not the caller's to read.
            outside = [
                item for item, path in zip(extra, extra_paths, strict=True) if not path.is_relative_to(task_path)
            ]
            if outside:
                raise WireError(f"extra instruction files must be inside the task: {', '.join(outside)}")
            missing = [str(path) for path in extra_paths if not path.is_file()]
            if missing:
                raise WireError(f"extra instruction files do not exist: {', '.join(missing)}")
            job = RolloutJob(
                self.rollouts,
                task_path,
                scenario=checked_string(body, "scenario", label="a rollout request"),
                model=self.model_for(body),
                arm=checked_string(body, "arm", label="a rollout request"),
                count=checked_count(body.get("count", 1), "count", minimum=1),
                extra_instruction_paths=extra_paths,
                tags=checked_rollout_labels(body.get("tags")),
            )
        except WireError as exc:
            return error_response(400, str(exc))
        return self.submitted(job)

    async def job(self, request: web.Request) -> web.Response:
        job = self.jobs.get(request.match_info["job_id"])
        if job is None:
            return error_response(404, "no such job")
        return web.json_response(job.document())
