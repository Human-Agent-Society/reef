"""A recipe in its own process (``reef.control.recipe.host``): the frames, the start, and each way the process can
fail. ``test_classic_recipe.py`` runs the built-in recipes through the host."""

from __future__ import annotations

import fcntl
import io
import json
import os
import resource
import socket
import struct
import subprocess
import sys
import time
from dataclasses import replace

import pytest
from tests.support.interface_control import MemoryControl
from tests.support.recipe_host import EnvironSamples, PrintingSamples, ReadBackSamples

from reef.config.settings import ServiceSettings
from reef.control.recipe import channel
from reef.control.recipe.channel import (
    ProcessConnection,
    RecipeChannel,
    RecipeFailedError,
    RecipeHostError,
    SocketConnection,
    read_frame,
    stages_json,
    write_frame,
)
from reef.control.recipe.host import CHILD_VARIABLES, TLS_TRUST_VARIABLES, InProcessHost, SubprocessHost, recipe_host
from reef.control.recipe.interface.events import RecordArrived
from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.plugins import PluginConfigError
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.base import NoSamples, Samples
from reef.samples.context import PipelineContext, RecordReader
from reef.train.jobs.base import Jobs, NoJobData


def stages(samples: type[Samples] = NoSamples, config: dict | None = None) -> PipelineSettings:
    return PipelineSettings(
        samples=Samples.reference(
            {"module": f"{samples.__module__}:{samples.__qualname__}", "config": config or {}}, setting="samples"
        ),
        jobs=Jobs.reference({"module": f"{NoJobData.__module__}:{NoJobData.__qualname__}"}, setting="jobs"),
    )


def test_a_frame_reads_back_and_a_broken_frame_is_refused() -> None:
    stream = io.BytesIO()
    write_frame(stream, {"request": "describe"})
    stream.seek(0)
    assert read_frame(stream) == {"request": "describe"}
    for data, message in (
        (b"", "stream ended"),
        (struct.pack(">I", 10) + b"{}", "stream ended"),
        (struct.pack(">I", 3) + b"{x}", "not JSON"),
        (struct.pack(">I", 2) + b"[]", "not a JSON object"),
        (struct.pack(">I", 2**31), "longer than"),
    ):
        with pytest.raises(RecipeHostError, match=message):
            read_frame(io.BytesIO(data))


def test_a_frame_wait_accepts_a_timeout_that_one_poll_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    reader_descriptor, writer_descriptor = os.pipe()
    with open(reader_descriptor, "rb", buffering=0) as reader, open(writer_descriptor, "wb", buffering=0) as writer:
        write_frame(writer, {"answer": 1})
        assert read_frame(reader, 30 * 24 * 3600) == {"answer": 1}
        # A wait of several polls ends at its own timeout, not after the first poll.
        monkeypatch.setattr(channel, "MAX_POLL_SECONDS", 0.01)
        started_at = time.monotonic()
        with pytest.raises(RecipeHostError, match=r"sent no frame in 0\.05 s"):
            read_frame(reader, 0.05)
        assert time.monotonic() - started_at >= 0.05


def test_a_frame_wait_accepts_a_file_descriptor_above_1023() -> None:
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limits[1] != resource.RLIM_INFINITY and limits[1] < 4096:
        pytest.skip(f"the hard limit of this process is {limits[1]} open files")
    low_descriptor, writer_descriptor = os.pipe()
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (4096, limits[1]))
        reader_descriptor = fcntl.fcntl(low_descriptor, fcntl.F_DUPFD_CLOEXEC, 1024)
    finally:
        os.close(low_descriptor)
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    with open(reader_descriptor, "rb", buffering=0) as reader, open(writer_descriptor, "wb", buffering=0) as writer:
        with pytest.raises(RecipeHostError, match="sent no frame"):
            read_frame(reader, 0.01)
        write_frame(writer, {"answer": 1})
        assert read_frame(reader, 5) == {"answer": 1}


class StoredRecords(RecordReader):
    """The trainer's reader over the records in ``stored``."""

    def __init__(self, stored: dict[str, AgentRecord]) -> None:
        super().__init__()
        self.stored = stored

    def read_many(self, record_ids) -> dict[str, AgentRecord]:
        return {record_id: self.stored[record_id] for record_id in record_ids if record_id in self.stored}


@pytest.mark.parametrize("host", [InProcessHost(), SubprocessHost()], ids=["in_process", "subprocess"])
def test_a_stage_keeps_only_the_id_of_a_record_that_the_trainer_gives_and_reads_it_again(host) -> None:
    given = AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, payload={"messages": ["a" * 1000]})
    pushed = AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, payload={"messages": ["b"]})
    reader = StoredRecords({given.agent_record_id: given})
    if isinstance(host, InProcessHost):
        pipeline = TrainingPipeline.of(stages(ReadBackSamples), PipelineContext("s", records=reader))
        recipe = pipeline.recipe
    else:
        recipe = host.start(stages(ReadBackSamples), PipelineContext("s", records=reader))
    try:
        control = MemoryControl(recipe)
        # The trainer gives a record from its stores while its reader marks it (``Trainer``).
        with reader.giving(given):
            recipe.handle(RecordArrived(given), control)
        recipe.handle(RecordArrived(pushed), control)
        status = recipe.status()
    finally:
        recipe.close()
    assert status["kept_ids"] == [given.agent_record_id]
    assert status["bodies"] == [pushed.agent_record_id]
    assert status["read_back"] == {given.agent_record_id: {"messages": ["a" * 1000]}}


def test_a_recipe_in_its_own_process_without_a_trainer_reader_keeps_each_body() -> None:
    record = AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, payload={})
    channel = SubprocessHost().start(stages(ReadBackSamples), PipelineContext("s"))
    try:
        channel.handle(RecordArrived(record), MemoryControl(channel))
        status = channel.status()
    finally:
        channel.close()
    assert status == {"kept_ids": [], "bodies": [record.agent_record_id], "read_back": {}}


def test_a_recipe_in_its_own_process_gets_no_variable_of_controls_environment() -> None:
    secret = {"REEF_INTERNAL_TOKEN": "do-not-pass"}
    settings = replace(stages(EnvironSamples), environ=secret)
    assert "do-not-pass" not in json.dumps(stages_json(settings))
    channel = SubprocessHost().start(settings, PipelineContext("s"))
    try:
        assert channel.status() == {"environ_names": []}
    finally:
        channel.close()
    # In control's process the recipe keeps the deployment's environment, as before.
    pipeline = TrainingPipeline.of(settings, PipelineContext("s"))
    try:
        assert pipeline.recipe.status() == {"environ_names": ["REEF_INTERNAL_TOKEN"]}
    finally:
        pipeline.recipe.close()


def test_a_recipe_in_its_own_process_answers_and_gets_no_credential(monkeypatch) -> None:
    monkeypatch.setenv("REEF_SECRET_FOR_THE_TEST", "do-not-pass")
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/ssl/custom-ca.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/etc/ssl/custom-certs")
    channel = SubprocessHost().start(stages(PrintingSamples), PipelineContext("s"))
    try:
        # A line that the recipe's code printed went to stderr, so the frames still read.
        assert channel.facts.samples_class.endswith("PrintingSamples")
        record = AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, payload={})
        assert channel.handle(RecordArrived(record), MemoryControl(channel)) == ()
        assert channel.progress().due_in_seconds is None
    finally:
        channel.close()
    assert not channel.alive()
    environment = SubprocessHost.child_environment()
    assert "REEF_SECRET_FOR_THE_TEST" not in environment
    assert "SSL_CERT_FILE" not in environment
    assert "SSL_CERT_DIR" not in environment
    assert set(environment) <= {*CHILD_VARIABLES, "PYTHONPATH"}
    tls_environment = SubprocessHost.child_environment(include_tls_trust=True)
    assert "REEF_SECRET_FOR_THE_TEST" not in tls_environment
    assert tls_environment["SSL_CERT_FILE"] == "/etc/ssl/custom-ca.pem"
    assert tls_environment["SSL_CERT_DIR"] == "/etc/ssl/custom-certs"
    assert set(tls_environment) <= {*CHILD_VARIABLES, *TLS_TRUST_VARIABLES, "PYTHONPATH"}


def test_subprocess_host_forwards_tls_trust_only_with_data_service_reads(monkeypatch) -> None:
    from reef.storage.scenario.data_service import DataServiceReads, StaticDataServiceCredentials

    captured: list[bool] = []

    class RecordingSubprocessHost(SubprocessHost):
        def connect(self, context: PipelineContext, *, include_tls_trust: bool = False) -> ProcessConnection:
            captured.append(include_tls_trust)
            raise RecipeHostError("stop before spawning")

    host = RecordingSubprocessHost()
    reads = DataServiceReads("https://data.example.test", StaticDataServiceCredentials("token"))
    with pytest.raises(RecipeHostError, match="stop before spawning"):
        host.start(stages(NoSamples), PipelineContext("s"))
    with pytest.raises(RecipeHostError, match="stop before spawning"):
        host.start(stages(NoSamples), PipelineContext("s"), reads=reads)
    assert captured == [False, True]


def test_a_recipe_in_its_own_process_takes_the_plain_http_hosts_of_the_deployment() -> None:
    from reef.storage.scenario.data_service import DataServiceReads, StaticDataServiceCredentials

    credentials = StaticDataServiceCredentials("token")
    reads = DataServiceReads("http://cell-data.reef.svc", credentials, http_hosts=frozenset({"cell-data.reef.svc"}))
    channel = SubprocessHost().start(stages(NoSamples), PipelineContext("s"), reads=reads)
    channel.close()


def test_a_config_that_the_recipe_refuses_stops_its_start() -> None:
    with pytest.raises(RecipeFailedError, match="PluginConfigError"):
        SubprocessHost().start(stages(NoSamples, {"unknown": 1}), PipelineContext("s"))


def stand_in(code: str, timeout_seconds: float = 5.0) -> RecipeChannel:
    """A channel to a process that runs ``code`` in place of a recipe."""
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    return RecipeChannel(ProcessConnection(process), timeout_seconds=timeout_seconds)


def test_a_recipe_that_sends_no_frame_in_time_is_stopped() -> None:
    channel = stand_in("import time; time.sleep(60)", timeout_seconds=0.5)
    with pytest.raises(RecipeHostError, match=r"no frame in 0\.5 s"):
        channel.progress()
    assert not channel.alive()


def test_a_recipe_that_exits_fails_its_request() -> None:
    channel = stand_in("import sys; sys.stdin.buffer.read(4)")
    with pytest.raises(RecipeHostError, match="stream ended"):
        channel.progress()
    assert not channel.alive()


def test_a_failure_of_a_known_type_crosses_as_itself_and_a_query_outside_a_read_is_refused() -> None:
    code = (
        "import sys, json, struct\n"
        "from reef.control.recipe.channel import read_frame, write_frame\n"
        "read_frame(sys.stdin.buffer)\n"
        "write_frame(sys.stdout.buffer, {'query': 'running_job_ids', 'arguments': {}})\n"
        "answer = read_frame(sys.stdin.buffer)\n"
        "write_frame(sys.stdout.buffer, {'failure': {'type': 'ValueError', 'message': json.dumps(answer)}})\n"
    )
    channel = stand_in(code)
    with pytest.raises(ValueError, match="reads nothing of the scenario"):
        channel.progress()
    channel.kill()


def test_the_deployment_names_its_recipe_host() -> None:
    assert isinstance(recipe_host(None), InProcessHost)
    assert isinstance(recipe_host("in_process"), InProcessHost)
    assert recipe_host({"module": "subprocess", "config": {"timeout_seconds": 5}}).timeout_seconds == 5.0
    for setting, message in (
        ("elsewhere", r"unknown reef\.recipe-host 'elsewhere'"),
        ({"module": "subprocess", "config": {"timeout_seconds": 0}}, "timeout_seconds, a positive number"),
        ({"module": "in_process", "config": {"x": 1}}, "x"),
    ):
        with pytest.raises(PluginConfigError, match=message):
            recipe_host(setting)
    with pytest.raises(PluginConfigError, match=r"reef\.recipe-host"):
        ServiceSettings(recipe_host="elsewhere")


def trained_jobs(pipeline: TrainingPipeline, records: list[AgentRecord], job_samples: int) -> list[tuple]:
    """The data of each job that ``pipeline`` builds from ``records``, as control trains them one by one."""
    jobs = []
    for record in records:
        pipeline.push(record)
        pipeline.produce()
        while pipeline.ready(job_samples):
            data = pipeline.build_job_data(job_samples)
            jobs.append((data.data_id, data.samples))
            pipeline.job_data.acknowledge(data.data_id)
    return jobs


def test_a_pipeline_trains_the_same_jobs_with_its_recipe_in_another_process(monkeypatch) -> None:
    from tests.control.recipe.test_classic_recipe import ENVIRONMENT, demonstrations, recorded, sft

    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    records = recorded(sft(), demonstrations)
    base = sft()
    context = base.pipeline.context
    in_process = TrainingPipeline.of(base.recipe.stages(), context)
    remote = TrainingPipeline.of(base.recipe.stages(), context, host=SubprocessHost())
    try:
        assert isinstance(remote.recipe, RecipeChannel)
        assert remote.facts == in_process.facts
        with pytest.raises(TypeError, match="runs in another process"):
            assert remote.classic_recipe is not None
        expected = trained_jobs(in_process, records, 3)
        assert expected, "the script makes at least one job"
        assert trained_jobs(remote, records, 3) == expected
    finally:
        in_process.close()
        remote.close()
    assert not remote.recipe.alive()


class AskingControl(MemoryControl):
    """A control whose answer of ``untrained_samples`` first asks the recipe ``trains_upload``, as the training
    pipeline's answer does for an upload that it reads."""

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple:
        for sample_id, entry in self.entries.items():
            if entry.origin == "upload":
                assert self.recipe.trains_upload(sample_id, entry.sample)
        return super().untrained_samples(limit, after)


def test_control_asks_the_recipe_again_while_it_answers_the_recipes_query() -> None:
    from tests.support.interface_control import StoredEntry
    from tests.support.recipe_files import sft_recipe
    from tests.support.trajectories import recorded_trajectory

    recipe = sft_recipe({"pipeline": {"jobs": {"config": {"job_samples": 1}}}})
    channel = SubprocessHost(timeout_seconds=10).start(recipe.stages(), PipelineContext("s"))
    try:
        control = AskingControl(channel, scenario="s")
        upload = recorded_trajectory("call-1", {"messages": [{"role": "user", "content": "Hi"}]}, 1.0)
        control.entries["upload-1"] = StoredEntry(upload, None, origin="upload")
        # The free slot makes the recipe read the untrained samples; the answer asks the recipe in the same thread.
        assert control.offer_job(1)
        assert len(control.jobs) == 1
    finally:
        channel.close()


def test_a_recipe_that_listens_on_a_port_answers_over_a_socket() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", "reef.control.recipe.host", "--listen", str(port)],
        env=SubprocessHost.child_environment(),
    )
    try:
        connection = SocketConnection.connect("127.0.0.1", port, timeout_seconds=30)
        channel = RecipeChannel.started(connection, stages(), PipelineContext("s"), None, timeout_seconds=10)
        assert channel.facts.samples_class.endswith("NoSamples")
        channel.close()
        assert not channel.alive()
        # The recipe's process ends with its connection.
        assert process.wait(timeout=10) == 0
    finally:
        if process.poll() is None:
            process.kill()


def test_a_recipe_port_that_no_recipe_opens_fails_to_connect() -> None:
    # The socket holds the port without listening, so no other process can open it while the test connects.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        with pytest.raises(RecipeHostError, match="did not connect"):
            SocketConnection.connect("127.0.0.1", port, timeout_seconds=0.5)
