"""Frame protocol, JSON codecs, connections, and channel for recipe host processes.

Split out from ``reef.control.recipe.host`` with zero back-references.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import selectors
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

from reef.control.recipe.interface.algorithm import ControlQueries, RecipeAlgorithm, RecipeFacts, RecipeProgress
from reef.control.recipe.interface.decisions import RecipeAnswer, decision_from_json
from reef.control.recipe.interface.events import RecordArrived, ScenarioEvent
from reef.control.recipe.sources import unpack_source
from reef.control.recipe.stages import PipelineSettings, stage_class_name
from reef.core.errors import InternalError
from reef.core.plugins import class_reference, import_plugin_class
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.reports import Report
from reef.protocol.samples import TrajectorySample, sample_to_dict
from reef.samples.base import Samples
from reef.samples.context import PipelineContext, RecordReader
from reef.storage.data.tasks import TaskStoreError
from reef.storage.scenario.data_service import DataServiceCredentials, DataServiceReads
from reef.train.jobs.base import Jobs

#: A stream of frames: a pipe, or a raw socket file whose waits a selector sees.
FrameStream = IO[bytes] | io.RawIOBase


#: The seconds that control waits for one frame of the recipe before it stops the recipe.
FRAME_TIMEOUT_SECONDS = 60.0


#: The longest wait of one poll. ``poll`` counts milliseconds in a C int, so it refuses a wait above 24 days.
MAX_POLL_SECONDS = 24 * 3600.0


#: The seconds between two attempts to connect to a recipe that listens on a port, while it starts.
CONNECT_RETRY_SECONDS = 0.2


#: The most bytes of one frame, so that a broken length cannot make a side read without bound.
MAX_FRAME_BYTES = 256 * 1024 * 1024


class RecipeHostError(InternalError):
    """The recipe process broke the protocol: it exited, sent no frame in time, or sent a frame that is not one."""


class RecipeFailedError(ReefError):
    """The recipe raised an exception of a type that does not cross the boundary as itself."""


def write_frame(stream: FrameStream, value: Mapping[str, Any]) -> None:
    """Write ``value`` to ``stream`` as one frame."""
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    stream.write(struct.pack(">I", len(data)) + data)
    stream.flush()


def read_frame(stream: FrameStream, timeout_seconds: float | None = None) -> dict[str, Any]:
    """The next frame of ``stream``. ``RecipeHostError`` when the stream ends, when no frame starts within
    ``timeout_seconds`` (None waits), or when the frame is not one JSON object."""
    if timeout_seconds is not None:
        # Not select.select: it refuses a file descriptor above 1023, and control can have more files open.
        with selectors.PollSelector() as selector:
            selector.register(stream, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout_seconds
            while not selector.select(min(deadline - time.monotonic(), MAX_POLL_SECONDS)):
                if time.monotonic() >= deadline:
                    raise RecipeHostError(f"the recipe sent no frame in {timeout_seconds:g} s")
    (length,) = struct.unpack(">I", read_exactly(stream, 4))
    if length > MAX_FRAME_BYTES:
        raise RecipeHostError(f"a frame of {length} bytes is longer than {MAX_FRAME_BYTES}")
    try:
        value = json.loads(read_exactly(stream, length))
    except ValueError as error:
        raise RecipeHostError(f"a frame is not JSON: {error}") from error
    if not isinstance(value, dict):
        raise RecipeHostError("a frame is not a JSON object")
    return value


def read_exactly(stream: FrameStream, size: int) -> bytes:
    """``size`` bytes of ``stream``, read in as many reads as an unbuffered pipe needs. ``RecipeHostError`` when the
    stream ends first."""
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise RecipeHostError("the recipe's stream ended")
        data.extend(chunk)
    return bytes(data)


#: The exception types that cross the boundary as themselves.
KNOWN_ERRORS: dict[str, type[Exception]] = {"KeyError": KeyError, "TypeError": TypeError, "ValueError": ValueError}


def error_json(error: BaseException) -> dict[str, str]:
    return {"type": type(error).__name__, "message": str(error)}


def raised(error: Mapping[str, Any]) -> Exception:
    """The exception that ``error_json`` wrote: a known type as itself, else ``RecipeFailedError``."""
    known = KNOWN_ERRORS.get(str(error.get("type")))
    message = str(error.get("message", ""))
    return known(message) if known is not None else RecipeFailedError(f"{error.get('type')}: {message}")


def stages_json(stages: PipelineSettings) -> dict[str, Any]:
    """``stages`` as JSON: each class reference with its config, and the staleness bound. The environment stays in
    control: it holds the deployment's credentials, and control expanded the config's references to it when it
    loaded the recipe (``reef.control.recipe.loading``). A stage of a recipe source goes by its name, which the recipe
    imports from the source."""

    def reference(stage: Any) -> dict[str, Any]:
        return {"module": stage_class_name(stage), "config": dict(stage.config)}

    return {
        "samples": reference(stages.samples),
        "jobs": reference(stages.jobs),
        "max_artifact_lag": stages.max_artifact_lag,
    }


def stages_from_json(value: Mapping[str, Any]) -> PipelineSettings:
    """The stages that ``stages_json`` wrote, with an empty environment. It imports each class: in a recipe of a
    source, after ``use_source`` put the source on the import path."""
    return PipelineSettings(
        samples=Samples.reference(value["samples"], setting="pipeline.samples"),
        jobs=Jobs.reference(value["jobs"], setting="pipeline.jobs"),
        max_artifact_lag=value["max_artifact_lag"],
    )


def source_json(source: bytes | None) -> str | None:
    """A recipe source in a start frame: the base64 of its bytes, or None."""
    return None if source is None else base64.b64encode(source).decode("ascii")


def use_source(value: str | None) -> None:
    """Unpack the source of a start frame (``source_json``) into a new directory, and import from it after the
    installed packages. None does nothing. ``RecipeSourceError`` for a source that does not unpack."""
    if value is None:
        return
    directory = Path(tempfile.mkdtemp(prefix="reef-recipe-source-"))
    unpack_source(base64.b64decode(value, validate=True), directory)
    sys.path.append(str(directory))


def class_name(value: type | None) -> str | None:
    return None if value is None else class_reference(value)


def context_json(context: PipelineContext) -> dict[str, Any]:
    """The parts of ``context`` that cross to a recipe process: its scenario, contracts, mode, trainer and job
    parameters. The reads and the logger stay in control."""
    return {
        "scenario": context.scenario,
        "report_type": class_name(context.report_type),
        "admitted_report_type": class_name(context.admitted_report_type),
        "training_mode": context.training_mode,
        "trainer": context.trainer,
        "job_parameters": {kind: dict(parameters) for kind, parameters in context.job_parameters.items()},
    }


def context_from_json(value: Mapping[str, Any]) -> PipelineContext:
    """The context that ``context_json`` wrote, with no reads."""

    def report(name: str | None) -> type[Report] | None:
        return None if name is None else import_plugin_class(name, Report, setting="report_type")

    return PipelineContext(
        value["scenario"],
        report(value["report_type"]),
        admitted_report_type=report(value["admitted_report_type"]),
        training_mode=value["training_mode"],
        trainer=value["trainer"],
        job_parameters={kind: dict(parameters) for kind, parameters in value["job_parameters"].items()},
    )


def query_answer(control: ControlQueries, name: str, arguments: Mapping[str, Any]) -> JsonValue:
    """The JSON answer of the query ``name`` with ``arguments`` (a method of ``ControlQueries``)."""
    if name == "records":
        return [record.to_json() for record in control.records(tuple(arguments["record_ids"]))]
    if name == "samples":
        return [sample_to_dict(sample) for sample in control.samples(tuple(arguments["sample_ids"]))]
    if name == "untrained_samples":
        found = control.untrained_samples(arguments["limit"], arguments["after"])
        return [summary.to_json() for summary in found]
    if name == "sample_summaries":
        return [summary.to_json() for summary in control.sample_summaries(tuple(arguments["sample_ids"]))]
    if name == "imported_tasks":
        return [summary.to_json() for summary in control.imported_tasks(arguments["split"])]
    if name == "running_job_ids":
        return list(control.running_job_ids())
    if name == "state":
        return control.state(arguments["key"])
    raise ValueError(f"unknown query {name!r}")


class RecipeConnection(ABC):
    """The duplex stream to one recipe: the frames that control reads (``reader``) and writes (``writer``).

    Operations: ``alive()`` says whether the recipe can still answer; ``close()`` ends the recipe's side, such as its
    process or its socket, and is safe to call more than once. Purpose: ``RecipeChannel`` sends its frames over one;
    each host gives its own (``ProcessConnection``, ``SocketConnection``, or a deployment's, such as one that also
    removes the recipe's Pod).
    """

    reader: FrameStream
    writer: FrameStream

    @abstractmethod
    def alive(self) -> bool:
        """Whether the recipe can still answer."""

    @abstractmethod
    def close(self) -> None:
        """End the recipe's side. Safe to call more than once."""


class ProcessConnection(RecipeConnection):
    """The stdin and stdout of a child process that serves a recipe. ``close`` kills the process and waits for it."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        if process.stdin is None or process.stdout is None:
            raise ValueError("a recipe process has pipes on its stdin and stdout")
        self.process = process
        self.writer, self.reader = process.stdin, process.stdout

    def alive(self) -> bool:
        return self.process.poll() is None

    def close(self) -> None:
        if self.alive():
            self.process.kill()
        self.process.wait()


class SocketConnection(RecipeConnection):
    """A TCP connection to a recipe that listens on a port (``python -m reef.control.recipe.host --listen``).
    ``close`` closes the socket; the recipe's process ends when its connection ends."""

    def __init__(self, connection: socket.socket) -> None:
        self.socket = connection
        # Unbuffered: a frame wait (``read_frame``) sees every byte that the recipe wrote.
        self.reader = connection.makefile("rb", buffering=0)
        self.writer = connection.makefile("wb", buffering=0)
        self.closed = False

    @classmethod
    def connect(cls, host: str, port: int, *, timeout_seconds: float = FRAME_TIMEOUT_SECONDS) -> SocketConnection:
        """A connection to the recipe at ``host``:``port``, tried again every ``CONNECT_RETRY_SECONDS`` while the recipe
        starts. ``RecipeHostError`` when it does not connect within ``timeout_seconds``."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                connection = socket.create_connection((host, port), timeout=max(0.1, deadline - time.monotonic()))
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise RecipeHostError(f"the recipe at {host}:{port} did not connect: {error}") from error
                time.sleep(CONNECT_RETRY_SECONDS)
                continue
            connection.settimeout(None)
            return cls(connection)

    def alive(self) -> bool:
        return not self.closed

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for stream in (self.reader, self.writer):
            stream.close()
        # The peer may have closed already.
        with contextlib.suppress(OSError):
            self.socket.shutdown(socket.SHUT_RDWR)
        self.socket.close()


class RecipeChannel(RecipeAlgorithm):
    """Control's side of a recipe in another process: a ``RecipeAlgorithm`` whose every method is one request.

    Values: ``connection`` carries the frames to the recipe (``RecipeConnection``). ``timeout_seconds`` bounds the
    wait for each frame. ``facts`` are the facts that the recipe gave once, after its start (``started``); a channel
    that a ``SampleWorker`` holds reaches no recipe and has none. Operations: each method sends its request and
    returns the result. While the recipe handles a request that reads the scenario (``handle``,
    ``automatic_job_samples``), the channel answers its queries from ``control``; a query in another request gets an
    error. ``records`` is the trainer's ``RecordReader``, or None: in any request, the channel reads records again
    through it for the recipe (``RemoteRecords``), and a ``RecordArrived`` that it gives goes to the recipe marked
    as given. A broken protocol raises ``RecipeHostError`` and closes the connection. Purpose: a ``RecipeHost``
    gives one to the training pipeline, which uses it as it uses an in-process recipe.
    """

    def __init__(
        self,
        connection: RecipeConnection,
        *,
        timeout_seconds: float = FRAME_TIMEOUT_SECONDS,
        credentials: DataServiceCredentials | None = None,
        records: RecordReader | None = None,
    ) -> None:
        self.connection = connection
        self.timeout_seconds = timeout_seconds
        self.credentials = credentials
        self.records = records
        #: One request at a time: control's threads (the record selection, the training cycle, a status read) share
        #: the channel, and the frames of two requests must not interleave. It is re-entrant: while the recipe
        #: handles a request, the answer of its query can ask the recipe again in the same thread, as a recipe in this
        #: process allows (``RecipeServer``).
        self.lock = threading.RLock()

    def call(self, request: Mapping[str, Any], control: ControlQueries | None = None) -> dict[str, Any]:
        """Send ``request`` and return its result, answering the recipe's queries from ``control``. Requests of
        several threads go one at a time."""
        with self.lock:
            return self.exchange(request, control)

    def exchange(self, request: Mapping[str, Any], control: ControlQueries | None) -> dict[str, Any]:
        stdin, stdout = self.connection.writer, self.connection.reader
        try:
            write_frame(stdin, request)
            while True:
                frame = read_frame(stdout, self.timeout_seconds)
                if "query" in frame:
                    write_frame(stdin, self.answer(frame, control))
                elif "result" in frame:
                    result: dict[str, Any] = frame["result"]
                    return result
                elif "failure" in frame:
                    raise raised(frame["failure"])
                else:
                    raise RecipeHostError(f"an unknown frame: {sorted(frame)}")
        except (RecipeHostError, OSError) as error:
            self.kill()
            raise RecipeHostError(f"the recipe process failed: {error}") from error

    def answer(self, frame: Mapping[str, Any], control: ControlQueries | None) -> dict[str, Any]:
        if frame["query"] == "record_reads":
            # A stage reads again, in any request, the bodies of the records that the trainer gave it.
            if self.records is None:
                return {"error": {"type": "ValueError", "message": "the trainer gives no record to read again"}}
            record_ids = [str(record_id) for record_id in frame.get("arguments", {}).get("record_ids", [])]
            found = self.records.read_many(record_ids)
            return {"answer": {record_id: record.to_json() for record_id, record in found.items()}}
        if frame["query"] == "data_credential":
            # The recipe reads its scenario through the data service in any request, with control's credential.
            if self.credentials is None:
                return {"error": {"type": "ValueError", "message": "control reads through no data service"}}
            try:
                return {"answer": self.credentials.credential(str(frame.get("arguments", {})["scenario"]))}
            except (KeyError, TaskStoreError) as error:
                return {"error": error_json(error)}
        if control is None:
            return {"error": {"type": "ValueError", "message": "this request reads nothing of the scenario"}}
        try:
            return {"answer": query_answer(control, str(frame["query"]), frame.get("arguments", {}))}
        except (KeyError, TypeError, ValueError) as error:
            return {"error": error_json(error)}

    @classmethod
    def started(
        cls,
        connection: RecipeConnection,
        stages: PipelineSettings,
        context: PipelineContext,
        reads: DataServiceReads | None,
        *,
        source: bytes | None = None,
        timeout_seconds: float = FRAME_TIMEOUT_SECONDS,
    ) -> RecipeChannel:
        """The channel to the recipe at the end of ``connection``, after it built the recipe of ``stages`` for
        ``context`` (the ``start`` frame), reading through ``reads`` when one is given, with the classes of the recipe
        source ``source`` when the stages have one, and with the recipe's ``facts`` (the ``describe`` request). The
        recipe's refusal of its config raises as the recipe raised it, and closes the connection."""
        channel = cls(
            connection,
            timeout_seconds=timeout_seconds,
            credentials=None if reads is None else reads.credentials,
            records=context.records,
        )
        try:
            start = {
                "stages": stages_json(stages),
                "context": context_json(context),
                "data_url": None if reads is None else reads.url,
                "data_http_hosts": [] if reads is None else sorted(reads.http_hosts),
                "records": context.records is not None,
                "source": source_json(source),
            }
            channel.call({"start": start})
            channel.facts = RecipeFacts.from_json(channel.call({"request": "describe"})["facts"])
        except Exception:
            channel.kill()
            raise
        return channel

    def alive(self) -> bool:
        return self.connection.alive()

    def kill(self) -> None:
        """End the recipe's side at once, without a ``close`` request (``RecipeConnection.close``)."""
        self.connection.close()

    def handle(self, event: ScenarioEvent, control: ControlQueries) -> tuple[RecipeAnswer, ...]:
        request: dict[str, Any] = {"request": "handle", "event": event.to_json()}
        if isinstance(event, RecordArrived) and self.records is not None and self.records.gives(event.record):
            # The trainer gives the record from its stores (``Trainer``, ``RecordReader.giving``), so a stage of the
            # recipe can keep only its ID and read it again (``RemoteRecords``).
            request["given"] = True
        result = self.call(request, control)
        return tuple(decision_from_json(decision) for decision in result["decisions"])

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return tuple(self.call({"request": "automatic_job_samples"}, control)["sample_ids"])

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        request = {"request": "trains_upload", "sample_id": sample_id, "sample": sample_to_dict(sample)}
        return bool(self.call(request)["trains"])

    def progress(self) -> RecipeProgress:
        return RecipeProgress.from_json(self.call({"request": "progress"})["progress"])

    def status(self) -> Mapping[str, JsonValue]:
        status: Mapping[str, JsonValue] = self.call({"request": "status"})["status"]
        return status

    def close(self) -> None:
        """End the recipe: send ``close``, then wait for the process to exit. Safe to call more than once."""
        if self.alive():
            try:
                self.call({"request": "close"})
            except RecipeHostError:
                return
        self.kill()
