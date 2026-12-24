"""A recipe in its own process (RFC #1861 step 2): the frames between control and the recipe, the recipe's server,
control's channel to it, and the hosts that start one.

**Frames.** Each frame is one JSON object: four bytes of its length (big-endian), then its UTF-8 text. Control sends
the first frame, ``{"start": {"stages": ..., "context": ..., "data_url": ..., "data_http_hosts":
[...], "source": ...}}``, and the recipe answers
``{"result": {}}`` once it built its classes. ``source`` is null, or the base64 of the recipe source whose classes the
stages name (``reef.control.recipe.sources``): the recipe unpacks it into a directory of its own and imports from
there, after the installed packages, so a source cannot shadow one. Then control sends one request at a time, ``{"request": <kind>, ...}``, one for each method of
``RecipeAlgorithm`` and ``describe`` for its ``facts``:

- ``describe`` → ``{"facts": RecipeFacts}``; ``progress`` → ``{"progress": RecipeProgress}``; ``status`` →
  ``{"status": object}``;
- ``handle`` with ``event`` → ``{"decisions": [decision, ...]}``;
- ``automatic_job_samples`` → ``{"sample_ids": [...]}``; ``trains_upload`` with ``sample_id`` and ``sample`` →
  ``{"trains": bool}``; ``close`` → ``{}``.

While it handles a request, the recipe can send ``{"query": <method of ControlQueries>, "arguments": {...}}`` and
gets ``{"answer": value}``, or ``{"error": {"type", "message"}}``. With a ``data_url``, which may use plain HTTP
to a host of ``data_http_hosts``, the recipe reads its scenario's
task stores and samples through that data service, and asks control for each credential: the query
``data_credential`` with ``scenario``, which control answers in any request. A request ends with ``{"result": {...}}``, or with
``{"failure": {"type", "message"}}`` when the recipe raised. While control answers a query, it can send the recipe
another request in the same thread (the answer of ``untrained_samples`` asks ``trains_upload``): the recipe answers
it, then waits for its answer again (``RecipeServer``). Control re-raises a ``KeyError``, ``TypeError`` or
``ValueError`` as that type, and any other failure as ``RecipeFailedError``.

**Connections.** The frames go over a ``RecipeConnection``: the pipes of a child process (``ProcessConnection``), or a
TCP connection to a recipe that listens on a port (``python -m reef.control.recipe.host --listen PORT``,
``SocketConnection``). ``RecipeChannel.started`` sends the start frame over either.

**Hosts.** ``SubprocessHost`` starts the recipe as a child process (``python -m reef.control.recipe.host``) with
only the variables that Python needs. It keeps a failure of the recipe out of control, not its access: it is for
installed recipes. A deployment plugs in a stronger host for code that a workspace uploads.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, Self

from reef.control.recipe.channel import (
    FRAME_TIMEOUT_SECONDS,
    FrameStream,
    ProcessConnection,
    RecipeChannel,
    RecipeConnection,
    RecipeHostError,
    context_from_json,
    error_json,
    raised,
    read_frame,
    source_json,
    stages_from_json,
    use_source,
    write_frame,
)
from reef.control.recipe.classic import ClassicRecipe
from reef.control.recipe.interface.algorithm import ControlQueries, RecipeAlgorithm, SampleSummary
from reef.control.recipe.interface.events import RecordArrived, event_from_json
from reef.control.recipe.sources import RecipeSources, recipe_sources
from reef.control.recipe.stages import PipelineSettings
from reef.core.plugins import NoSettings, Plugin, PluginConfigError, import_plugin_class
from reef.core.work.samples import MadeSamples, MadeSet, SampleWork, SetToMake
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord
from reef.protocol.reports import Report
from reef.protocol.samples import TrajectorySample, sample_from_dict
from reef.samples.base import Samples
from reef.samples.context import PipelineContext, RecordReader
from reef.samples.service.making import SampleWorkers, made_set
from reef.storage.data.tasks import ComponentTaskReads, TaskReads, TaskStoreError
from reef.storage.scenario.data_service import DataServiceCredentials, DataServiceReads

#: The variables that the child process keeps from control's environment: what Python needs to run and its locale.
#: No other variable, such as a credential, reaches the recipe. ``PYTHONPATH`` is control's import path.
CHILD_VARIABLES = (
    "PATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "HOME",
)

#: TLS certificate trust settings passed to a subprocess recipe only when it reads the data service over HTTPS.
TLS_TRUST_VARIABLES = (
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)


class RecipeHost(Plugin, ABC):
    """Where the recipe of each trainer runs.

    Operations: ``start(stages, context)`` gives the recipe of ``stages`` for the trainer of ``context`` as a
    ``RecipeAlgorithm``; it raises as the recipe raised when the recipe refuses its config. Purpose: the trainer
    builder starts each trainer's recipe with the host of the deployment (``reef.recipe-host``), and the training
    pipeline uses what it gives.
    """

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """The host of ``config``, the ``config`` of ``reef.recipe-host``. The built-in hosts take none."""
        NoSettings.parse(config, plugin_class=cls)
        return cls()

    @abstractmethod
    def start(
        self, stages: PipelineSettings, context: PipelineContext, reads: DataServiceReads | None = None
    ) -> RecipeAlgorithm:
        """The recipe of ``stages`` for ``context``. ``reads`` is the data service through which control reads the
        scenario for its recipes, or None when control reads it in its own process (the reads of ``context``)."""


class InProcessHost(RecipeHost):
    """Runs each recipe in control's process (``ClassicRecipe.from_stages``): the default. It runs no recipe of a
    source: control never imports uploaded code."""

    def start(
        self, stages: PipelineSettings, context: PipelineContext, reads: DataServiceReads | None = None
    ) -> RecipeAlgorithm:
        if stages.source is not None:
            raise PluginConfigError(
                "a recipe with pipeline.source runs in a process of its own: the deployment sets reef.recipe-host"
            )
        return ClassicRecipe.from_stages(stages, context)


class ProcessHost(RecipeHost):
    """A host that runs each recipe in a process of its own, which it reaches through a ``RecipeConnection``.

    Values: ``timeout_seconds`` bounds the wait for each frame. ``sources`` keeps the recipe sources that its
    recipes run, or is None for a host that runs installed classes only. Operations: ``connect(context)`` starts a new
    recipe process for the trainer of ``context`` and gives the connection to it, before its start frame; ``start``
    sends the recipe's start frame on a new connection (``RecipeChannel.started``), with the bytes of the stages'
    source; ``source(digest)`` gives those bytes. Purpose: control starts each trainer's recipe with one, and the
    samples service starts its sample workers with it (``HostedSampleWorkers``).
    """

    timeout_seconds: float
    sources: RecipeSources | None = None

    @abstractmethod
    def connect(self, context: PipelineContext) -> RecipeConnection:
        """A connection to a new recipe process for the trainer of ``context``. ``RecipeHostError`` when the process
        does not start."""

    def start(
        self, stages: PipelineSettings, context: PipelineContext, reads: DataServiceReads | None = None
    ) -> RecipeChannel:
        """The channel to a new recipe process of ``stages`` for ``context``. ``RecipeHostError`` when the process does
        not start; the recipe's own refusal of its config raises as the recipe raised it."""
        source = None if stages.source is None else self.source(stages.source)
        return RecipeChannel.started(
            self.connect(context), stages, context, reads, source=source, timeout_seconds=self.timeout_seconds
        )

    def source(self, digest: str) -> bytes:
        """The bytes of the recipe source ``digest``. ``PluginConfigError`` for a host that keeps no sources, and
        ``RecipeSourceNotFoundError`` for a source that it does not keep."""
        if self.sources is None:
            raise PluginConfigError(
                f"this deployment keeps no recipe sources, so it runs no recipe of source {digest}: set "
                "reef.recipe-sources"
            )
        return self.sources.get(digest)


class SubprocessHost(ProcessHost):
    """Starts each recipe as a child process of control, with only the variables that Python needs
    (``CHILD_VARIABLES``) and the frames on its stdin and stdout. It isolates a recipe's failure, not its access.
    Purpose: a deployment of installed recipes runs each recipe out of the control process with it."""

    def __init__(
        self, *, timeout_seconds: float = FRAME_TIMEOUT_SECONDS, sources: RecipeSources | None = None
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.sources = sources

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """The host of ``config``: ``timeout_seconds``, the seconds that control waits for one frame, and
        ``sources``, the store of recipe sources (``reef.control.recipe.sources.recipe_sources``); each is optional."""
        unknown = sorted(set(config) - {"timeout_seconds", "sources"})
        timeout = config.get("timeout_seconds", FRAME_TIMEOUT_SECONDS)
        if unknown or isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
            raise PluginConfigError(
                "reef.recipe-host.config takes timeout_seconds, a positive number, and sources, a store of recipe "
                "sources"
            )
        return cls(timeout_seconds=float(timeout), sources=recipe_sources(config.get("sources")))

    @staticmethod
    def child_environment(*, include_tls_trust: bool = False) -> dict[str, str]:
        """The variables of the child process: those of ``CHILD_VARIABLES`` that this process has,
        ``TLS_TRUST_VARIABLES`` when ``include_tls_trust`` is true, and ``PYTHONPATH``, the directories of this
        process's import path. So the child imports what control imports, such as the recipe package that control
        added to its path (``reef.deploy.orchestrator``)."""
        names = (*CHILD_VARIABLES, *TLS_TRUST_VARIABLES) if include_tls_trust else CHILD_VARIABLES
        environment = {name: os.environ[name] for name in names if name in os.environ}
        environment["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path and os.path.isdir(path))
        return environment

    def connect(self, context: PipelineContext, *, include_tls_trust: bool = False) -> ProcessConnection:
        environment = self.child_environment(include_tls_trust=include_tls_trust)
        # Unbuffered pipes: a frame wait (``read_frame``) sees every byte that the recipe wrote.
        process = subprocess.Popen(
            [sys.executable, "-m", "reef.control.recipe.host"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=environment,
            bufsize=0,
        )
        return ProcessConnection(process)

    def start(
        self, stages: PipelineSettings, context: PipelineContext, reads: DataServiceReads | None = None
    ) -> RecipeChannel:
        """The channel to a new child recipe process of ``stages`` for ``context``. Forwards ``TLS_TRUST_VARIABLES``
        only when ``reads`` is provided so unrelated recipes keep their default trust store."""
        source = None if stages.source is None else self.source(stages.source)
        return RecipeChannel.started(
            self.connect(context, include_tls_trust=reads is not None),
            stages,
            context,
            reads,
            source=source,
            timeout_seconds=self.timeout_seconds,
        )


#: The seconds after which ``HostedSampleWorkers`` closes a sample worker that made no samples.
WORKER_IDLE_SECONDS = 600.0


class SampleWorker:
    """A recipe process that makes the samples of one samples class, set by set (``make_samples`` requests).

    Values: ``channel`` carries its frames; the process built the class of a ``make_samples`` item with the item's
    config, for the item's scenario, trainer and report type, and with no environment. Operations: ``make`` sends each
    set of an item with its records and returns what the class made of each (``made_set``); a failure of the class
    raises as the class raised, and a failure of the process raises ``RecipeHostError`` and closes the connection.
    Purpose: ``HostedSampleWorkers`` keeps one for each samples class of a trainer.
    """

    def __init__(self, channel: RecipeChannel) -> None:
        self.channel = channel

    @classmethod
    def started(
        cls,
        connection: RecipeConnection,
        scenario: str,
        work: SampleWork,
        *,
        timeout_seconds: float,
        source: bytes | None = None,
    ) -> SampleWorker:
        """The worker at the end of ``connection``, after it built the samples class of ``work`` for ``scenario``,
        with the classes of the recipe source ``source`` when ``work`` names one."""
        channel = RecipeChannel(connection, timeout_seconds=timeout_seconds)
        try:
            start = {
                "scenario": scenario,
                "trainer": work.trainer,
                "samples": work.samples,
                "config": dict(work.samples_config),
                "report_type": work.report_type,
                "source": source_json(source),
            }
            channel.call({"start": {"samples_worker": start}})
        except Exception:
            channel.kill()
            raise
        return cls(channel)

    def make(self, work: SampleWork, records: Mapping[str, AgentRecord]) -> MadeSamples:
        """What the worker's class makes of each set of ``work``; ``records`` holds the sets' records by ID."""
        made = []
        for record_set in work.sets:
            record_ids = [*record_set.record_ids, *([record_set.next_record_id] if record_set.next_record_id else [])]
            request = {
                "request": "make_samples",
                "set": record_set.to_json(),
                "records": {
                    record_id: records[record_id].to_json() for record_id in record_ids if record_id in records
                },
            }
            made.append(MadeSet.from_json(self.channel.call(request)["made"]))
        return MadeSamples(tuple(made))

    def close(self) -> None:
        self.channel.close()


class HostedSampleWorkers(SampleWorkers):
    """The sample workers of a samples service, started by the deployment's ``ProcessHost``.

    Values: ``host`` starts each worker. A worker is kept for each scenario, trainer, samples class, config and report
    type while items come, and closed after ``idle_seconds`` without one. An item uses a worker alone: a second item
    of the same class at the same time gets a worker of its own. Operations: ``make`` makes an item's samples in its
    worker (``SampleWorker.make``); a worker whose process failed is closed and not kept, so the item's retry starts a
    new one. Purpose: the samples service of a deployment whose recipes run out of control's process makes their
    samples with it, so that it never imports a recipe's samples class (``SampleMaker``).
    """

    def __init__(self, host: ProcessHost, *, idle_seconds: float = WORKER_IDLE_SECONDS) -> None:
        self.host = host
        self.idle_seconds = idle_seconds
        self.lock = threading.Lock()
        self.idle: dict[tuple[str, ...], tuple[SampleWorker, float]] = {}

    def make(self, scenario: str, work: SampleWork, records: Mapping[str, AgentRecord]) -> MadeSamples:
        self.close_idle()
        key = (
            scenario,
            work.trainer,
            work.samples,
            json.dumps(work.samples_config, sort_keys=True),
            str(work.report_type),
            str(work.source),
        )
        with self.lock:
            kept = self.idle.pop(key, None)
        if kept is None:
            source = None if work.source is None else self.host.source(work.source)
            connection = self.host.connect(PipelineContext(scenario, trainer=work.trainer))
            worker = SampleWorker.started(
                connection, scenario, work, timeout_seconds=self.host.timeout_seconds, source=source
            )
        else:
            worker = kept[0]
        try:
            made = worker.make(work, records)
        except RecipeHostError:
            worker.channel.kill()
            raise
        except Exception:
            # The class raised: the worker still answers, so it is kept.
            self.keep(key, worker)
            raise
        self.keep(key, worker)
        return made

    def keep(self, key: tuple[str, ...], worker: SampleWorker) -> None:
        with self.lock:
            extra = self.idle.get(key)
            self.idle[key] = (worker, time.monotonic())
        if extra is not None:
            extra[0].close()

    def close_idle(self) -> None:
        """Close the workers that made no samples for ``idle_seconds``."""
        now = time.monotonic()
        with self.lock:
            ended = [key for key, (_, used) in self.idle.items() if now - used >= self.idle_seconds]
            workers = [self.idle.pop(key)[0] for key in ended]
        for worker in workers:
            worker.close()

    def close(self) -> None:
        with self.lock:
            workers = [worker for worker, _ in self.idle.values()]
            self.idle.clear()
        for worker in workers:
            worker.close()


class RemoteControl(ControlQueries):
    """The recipe's side of ``ControlQueries``: each read is one query frame to control.

    While it waits for the answer, control can ask the recipe again in the same thread (the answer of
    ``untrained_samples`` asks ``trains_upload``): ``server`` answers such a request, then the wait goes on.
    """

    def __init__(self, server: RecipeServer) -> None:
        self.server = server

    def query(self, name: str, **arguments: Any) -> Any:
        write_frame(self.server.stdout, {"query": name, "arguments": arguments})
        while True:
            frame = read_frame(self.server.stdin)
            if "request" in frame:
                self.server.respond(frame)
                continue
            if "error" in frame:
                raise raised(frame["error"])
            return frame["answer"]

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        return tuple(AgentRecord.from_json(value) for value in self.query("records", record_ids=list(record_ids)))

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Any, ...]:
        return tuple(sample_from_dict(value) for value in self.query("samples", sample_ids=list(sample_ids)))

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        return tuple(
            SampleSummary.from_json(value) for value in self.query("untrained_samples", limit=limit, after=after)
        )

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple[SampleSummary, ...]:
        found = self.query("sample_summaries", sample_ids=list(sample_ids))
        return tuple(SampleSummary.from_json(value) for value in found)

    def imported_tasks(self, split: Literal["train", "eval"]) -> tuple[SampleSummary, ...]:
        return tuple(SampleSummary.from_json(value) for value in self.query("imported_tasks", split=split))

    def running_job_ids(self) -> tuple[str, ...]:
        return tuple(self.query("running_job_ids"))

    def state(self, key: str) -> JsonValue:
        value: JsonValue = self.query("state", key=key)
        return value


class RemoteRecords(RecordReader):
    """The recipe's side of the trainer's ``RecordReader``: ``read_many`` is one ``record_reads`` query to control,
    which reads through the trainer's reader. ``given`` is set while the recipe handles a ``RecordArrived`` that
    control marked as given (``answer_request``). Purpose: a stage in a recipe process keeps only the IDs of the
    records that the trainer gives, as it does in control's process, and not each record's body.
    """

    def __init__(self, control: RemoteControl) -> None:
        super().__init__()
        self.control = control

    def read_many(self, record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        found = self.control.query("record_reads", record_ids=list(record_ids))
        return {record_id: AgentRecord.from_json(value) for record_id, value in found.items()}


class ChannelCredentials(DataServiceCredentials):
    """The recipe's credentials of its data service reads: each one is a ``data_credential`` query to control, which
    answers with its own credential of the scenario. The recipe holds no credential of its own."""

    def __init__(self, control: RemoteControl) -> None:
        self.control = control

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, environ: Mapping[str, str]) -> Self:
        raise PluginConfigError("ChannelCredentials is built by a recipe process, not by a deployment")

    def credential(self, scenario: str) -> str | None:
        try:
            credential: str | None = self.control.query("data_credential", scenario=scenario)
        except (KeyError, ValueError) as error:
            raise TaskStoreError(f"control gave no data credential of {scenario}: {error}") from error
        return credential


def with_service_reads(context: PipelineContext, reads: DataServiceReads) -> PipelineContext:
    """``context`` with the reads of its scenario through the data service ``reads``: the task stores of its trainer
    and the sample listing, as control gives them to a trainer. Records are read again through control
    (``RemoteRecords``)."""
    task_reads: TaskReads = reads.task_reads(context.scenario)
    if context.trainer:
        task_reads = ComponentTaskReads(task_reads, context.trainer)
    return replace(context, task_reads=task_reads, sample_listing=reads.sample_listing(context.scenario))


class ServedSamples:
    """The worker's side of a ``SampleWorker``: the samples class that its start frame names.

    Values: ``samples`` is the class built with the start's config for its scenario, trainer and report type, with no
    reads and no environment; ``report_type`` is that report type, or None. Operations: ``answer`` answers a
    ``make_samples`` request with what the class made of the request's set (``made_set``), and a ``close`` with
    nothing. Purpose: ``RecipeServer`` serves one when its start frame names a samples worker.
    """

    def __init__(self, samples: Samples, report_type: type[Report] | None) -> None:
        self.samples = samples
        self.report_type = report_type

    @classmethod
    def from_start(cls, start: Mapping[str, Any]) -> ServedSamples:
        """The class that the start frame ``start`` of a ``SampleWorker`` names, built, from its recipe source when it
        has one."""
        use_source(start.get("source"))
        name = start["report_type"]
        report_type = None if name is None else import_plugin_class(name, Report, setting="make_samples report_type")
        context = PipelineContext(start["scenario"], report_type, trainer=start["trainer"])
        samples_class = import_plugin_class(start["samples"], Samples, setting="make_samples samples")
        return cls(samples_class.from_config(start["config"], context=context, environ={}), report_type)

    def answer(self, kind: object, request: Mapping[str, Any]) -> dict[str, Any]:
        """The result of the request ``kind``. ``ValueError`` for another kind."""
        if kind == "make_samples":
            records = {record_id: AgentRecord.from_json(value) for record_id, value in request["records"].items()}
            made = made_set(self.samples, SetToMake.from_json(request["set"]), records, self.report_type)
            return {"made": made.to_json()}
        if kind == "close":
            return {}
        raise ValueError(f"a samples worker answers no request {kind!r}")


class RecipeServer:
    """The recipe's side of the frames: it builds the recipe, or the samples class of a sample worker, from the
    ``start`` frame, then answers each request.

    Values: ``stdin`` and ``stdout`` carry the frames; ``recipe`` is the recipe, None until the start or in a sample
    worker; ``worker`` is the samples class of a sample worker (``ServedSamples``), else None;
    ``control`` is the recipe's ``RemoteControl``; ``records`` is the recipe's ``RemoteRecords`` when control has a
    trainer's record reader, else None. Operations: ``run`` answers requests until control sends ``close``
    or the stream ends; ``respond`` answers one request, also one that comes while the recipe waits for a query
    answer. Purpose: ``serve`` runs one in a recipe process.
    """

    def __init__(self, stdin: FrameStream, stdout: FrameStream) -> None:
        self.stdin, self.stdout = stdin, stdout
        self.recipe: RecipeAlgorithm | None = None
        self.worker: ServedSamples | None = None
        self.control = RemoteControl(self)
        self.records: RemoteRecords | None = None

    def run(self) -> None:
        start = read_frame(self.stdin)["start"]
        try:
            if "samples_worker" in start:
                self.worker = ServedSamples.from_start(start["samples_worker"])
            else:
                self.start_recipe(start)
        except Exception as error:
            write_frame(self.stdout, {"failure": error_json(error)})
            return
        write_frame(self.stdout, {"result": {}})
        while True:
            try:
                request = read_frame(self.stdin)
            except RecipeHostError:
                if self.recipe is not None:
                    self.recipe.close()
                return
            self.respond(request)
            if request.get("request") == "close":
                return

    def start_recipe(self, start: Mapping[str, Any]) -> None:
        """Build the recipe that the start frame ``start`` names, with the classes of its source when it has one."""
        use_source(start.get("source"))
        context = context_from_json(start["context"])
        if start.get("records"):
            self.records = RemoteRecords(self.control)
            context = replace(context, records=self.records)
        if start.get("data_url") is not None:
            reads = DataServiceReads(
                start["data_url"],
                ChannelCredentials(self.control),
                http_hosts=frozenset(start.get("data_http_hosts", ())),
            )
            context = with_service_reads(context, reads)
        stages = stages_from_json(start["stages"])
        self.recipe = ClassicRecipe.from_stages(stages, context)

    def respond(self, request: Mapping[str, Any]) -> None:
        """Answer ``request`` with its result, or with the failure that the recipe raised."""
        try:
            if self.worker is not None:
                result = self.worker.answer(request.get("request"), request)
            elif self.recipe is not None:
                result = answer_request(self.recipe, request.get("request"), request, self.control, self.records)
            else:
                raise ValueError("the recipe has not started")
        except Exception as error:
            write_frame(self.stdout, {"failure": error_json(error)})
            return
        write_frame(self.stdout, {"result": result})


def serve(stdin: FrameStream, stdout: FrameStream) -> None:
    """Serve one recipe on ``stdin`` and ``stdout`` (``RecipeServer``)."""
    RecipeServer(stdin, stdout).run()


def answer_request(
    recipe: RecipeAlgorithm,
    kind: object,
    request: Mapping[str, Any],
    control: ControlQueries,
    records: RecordReader | None = None,
) -> dict[str, Any]:
    """The result of the request ``kind`` of ``recipe``. A ``handle`` of a record that control marked as given runs
    while ``records`` gives that record. ``ValueError`` for an unknown kind."""
    if kind == "describe":
        return {"facts": recipe.facts.to_json()}
    if kind == "handle":
        event = event_from_json(request["event"])
        if request.get("given") and isinstance(event, RecordArrived) and records is not None:
            with records.giving(event.record):
                decisions = recipe.handle(event, control)
        else:
            decisions = recipe.handle(event, control)
        return {"decisions": [decision.to_json() for decision in decisions]}
    if kind == "automatic_job_samples":
        return {"sample_ids": list(recipe.automatic_job_samples(control))}
    if kind == "trains_upload":
        sample = sample_from_dict(request["sample"])
        if not isinstance(sample, TrajectorySample):
            raise ValueError("trains_upload takes a trajectory")
        return {"trains": recipe.trains_upload(request["sample_id"], sample)}
    if kind == "progress":
        return {"progress": recipe.progress().to_json()}
    if kind == "status":
        return {"status": dict(recipe.status())}
    if kind == "close":
        recipe.close()
        return {}
    raise ValueError(f"unknown request {kind!r}")


def listen(port: int) -> None:
    """Serve one recipe to the first connection on ``port`` (all addresses), then end when that connection ends. A
    host that starts the recipe elsewhere, such as in a Pod of its own, connects to it (``SocketConnection``)."""
    with socket.create_server(("", port)) as server:
        connection, _ = server.accept()
    with connection:
        reader = connection.makefile("rb")
        writer = connection.makefile("wb")
        serve(reader, writer)


def main(argv: list[str] | None = None) -> None:
    """Serve a recipe on this process's stdin and stdout, or with ``--listen PORT`` to one connection on that port.
    What the recipe's code prints goes to stderr, so it cannot break a frame on stdout."""
    parser = argparse.ArgumentParser(prog="python -m reef.control.recipe.host")
    parser.add_argument("--listen", type=int, help="serve the recipe to the first connection on this TCP port")
    arguments = parser.parse_args(argv)
    frames = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    if arguments.listen is not None:
        listen(arguments.listen)
    else:
        serve(sys.stdin.buffer, frames)


if __name__ == "__main__":
    main()


__all__ = ["RECIPE_HOSTS", "InProcessHost", "RecipeHost", "SubprocessHost", "recipe_host", "serve"]


#: The hosts that ``reef.recipe-host`` names by a short name.
RECIPE_HOSTS: dict[str, type[RecipeHost]] = {"in_process": InProcessHost, "subprocess": SubprocessHost}


def recipe_host(setting: object, sources: RecipeSources | None = None) -> RecipeHost:
    """The host that ``reef.recipe-host`` names: None for ``InProcessHost``, a key of ``RECIPE_HOSTS``, or a
    ``package.module:ClassName`` (or module and config) of a ``RecipeHost``. ``PluginConfigError`` for another.

    ``sources`` is the store of ``reef.recipe-sources``, or None when the deployment does not set it. A
    ``ProcessHost`` runs the recipes of this store, where control puts each upload, in place of a store of its own
    ``config``."""
    if setting is None:
        return InProcessHost()
    reference = RecipeHost.reference(setting, setting="reef.recipe-host", builtins=RECIPE_HOSTS)
    host = RecipeHost.referenced_class(reference).from_config(reference.config)
    if sources is not None and isinstance(host, ProcessHost):
        host.sources = sources
    return host
