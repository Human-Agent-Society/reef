"""A recipe in its own process (``reef.control.recipe.host``): the frames, the start, and each way the process can
fail. ``test_classic_recipe.py`` runs the built-in recipes through the host."""

from __future__ import annotations

import io
import struct
import subprocess
import sys

import pytest
from tests.support.interface_control import MemoryControl
from tests.support.recipe_host import PrintingSamples

from reef.control.recipe.host import (
    CHILD_VARIABLES,
    RecipeChannel,
    RecipeFailedError,
    RecipeHostError,
    SubprocessHost,
    read_frame,
    write_frame,
)
from reef.control.recipe.interface import RecordArrived
from reef.control.recipe.stages import PipelineSettings
from reef.core.records_types import AgentRecord, RequestType
from reef.samples import Samples
from reef.samples.base import NoSamples
from reef.samples.context import PipelineContext
from reef.train.jobs import Jobs, NoJobData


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


def test_a_recipe_in_its_own_process_answers_and_gets_no_credential(monkeypatch) -> None:
    monkeypatch.setenv("REEF_SECRET_FOR_THE_TEST", "do-not-pass")
    channel = SubprocessHost().start(stages(PrintingSamples), PipelineContext("s"))
    try:
        # A line that the recipe's code printed went to stderr, so the frames still read.
        assert channel.describe().samples_class.endswith("PrintingSamples")
        record = AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, payload={})
        assert channel.handle(RecordArrived(record), MemoryControl(channel)) == ()
        assert channel.progress().due_in_seconds is None
    finally:
        channel.close()
    assert not channel.alive()
    environment = SubprocessHost.child_environment()
    assert "REEF_SECRET_FOR_THE_TEST" not in environment
    assert set(environment) <= {*CHILD_VARIABLES, "PYTHONPATH"}


def test_a_config_that_the_recipe_refuses_stops_its_start() -> None:
    with pytest.raises(RecipeFailedError, match="PluginConfigError"):
        SubprocessHost().start(stages(NoSamples, {"unknown": 1}), PipelineContext("s"))


def stand_in(code: str, timeout_seconds: float = 5.0) -> RecipeChannel:
    """A channel to a process that runs ``code`` in place of a recipe."""
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    return RecipeChannel(process, timeout_seconds=timeout_seconds)


def test_a_recipe_that_sends_no_frame_in_time_is_stopped() -> None:
    channel = stand_in("import time; time.sleep(60)", timeout_seconds=0.5)
    with pytest.raises(RecipeHostError, match=r"no frame in 0\.5 s"):
        channel.describe()
    assert not channel.alive()


def test_a_recipe_that_exits_fails_its_request() -> None:
    channel = stand_in("import sys; sys.stdin.buffer.read(4)")
    with pytest.raises(RecipeHostError, match="stream ended"):
        channel.describe()
    assert not channel.alive()


def test_a_failure_of_a_known_type_crosses_as_itself_and_a_query_outside_a_read_is_refused() -> None:
    code = (
        "import sys, json, struct\n"
        "from reef.control.recipe.host import read_frame, write_frame\n"
        "read_frame(sys.stdin.buffer)\n"
        "write_frame(sys.stdout.buffer, {'query': 'served', 'arguments': {}})\n"
        "answer = read_frame(sys.stdin.buffer)\n"
        "write_frame(sys.stdout.buffer, {'failure': {'type': 'ValueError', 'message': json.dumps(answer)}})\n"
    )
    channel = stand_in(code)
    with pytest.raises(ValueError, match="reads nothing of the scenario"):
        channel.describe()
    channel.kill()
