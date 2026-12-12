"""``reef serve`` starts the hinter engines from the ``hinter`` section, each on its own GPUs and port."""

from __future__ import annotations

import sys

import pytest

from reef.config.loading import DeployConfigError
from reef.deploy.execution import validate_processes
from reef.deploy.hinter import HinterSettings, attach_hinter_processes, hinter_process_definitions
from reef.deploy.inference import resolve_model_paths

pytestmark = pytest.mark.unit


def config(**hinter: object) -> dict[str, object]:
    return {
        "reef": {"host": "0.0.0.0", "port": 8900, "tokens": ["t"]},
        "hinter": {"model-path": "/models/hinter", **hinter},
        "processes": [
            {
                "name": "reef",
                "command": ["python", "-m", "reef.deploy.service_process"],
                "endpoint": "http://127.0.0.1:8900",
            }
        ],
    }


def test_one_engine_starts_for_each_tensor_parallel_group_of_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REEF_PYTHON", raising=False)
    stack = config(
        port=31000,
        options={"tool-call-parser": "qwen3_coder", "context_length": 65536},
        **{"num-gpus": 4, "tensor-parallel-size": 2, "ready-timeout": 900},
    )
    attach_hinter_processes(stack)
    first, second, http = stack["processes"]
    assert first == {
        "name": "hinter-0",
        "executor": "ray",
        "resources": {"num_gpus": 2, "num_cpus": 1},
        "endpoint": "http://{host}:31000",
        "command": [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            "${hinter.model_path}",
            "--host",
            "0.0.0.0",
            "--port",
            "31000",
            "--tp",
            "2",
            "--tool-call-parser=qwen3_coder",
            "--context-length=65536",
        ],
        "ready": first["ready"],
        "ready_timeout": 900,
    }
    assert first["ready"][-1] == "${endpoints.hinter-0}/health"
    assert (second["name"], second["endpoint"]) == ("hinter-1", "http://{host}:31001")
    assert second["command"][8] == "31001" and second["ready"][-1] == "${endpoints.hinter-1}/health"
    # The Reef server serves while the engines load.
    assert http["name"] == "reef" and "depends_on" not in http
    assert [process["name"] for process in validate_processes(stack, "stack.yaml")] == ["hinter-0", "hinter-1", "reef"]
    # Each command reads the model path of the section, which is rewritten with its field names and defaults.
    assert stack["hinter"]["model_path"] == "/models/hinter" and stack["hinter"]["tensor_parallel_size"] == 2


def test_a_deployment_without_the_section_is_unchanged() -> None:
    stack = config()
    del stack["hinter"]
    attach_hinter_processes(stack)
    assert [process["name"] for process in stack["processes"]] == ["reef"]
    assert hinter_process_definitions(stack) == []
    resolve_model_paths(stack)


def test_the_defaults_start_one_engine_on_one_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REEF_PYTHON", "/opt/serve/bin/python")
    stack = config()
    attach_hinter_processes(stack)
    engine = stack["processes"][0]
    assert engine["name"] == "hinter-0" and engine["resources"] == {"num_gpus": 1, "num_cpus": 1}
    assert engine["command"][0] == "/opt/serve/bin/python" and engine["ready"][0] == "/opt/serve/bin/python"
    assert engine["endpoint"] == "http://{host}:30100" and engine["ready_timeout"] == 1800
    assert HinterSettings(model_path="/models/hinter", num_gpus=8).engines == 8


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"bogus": 1}, "hinter: unknown config fields: bogus"),
        ({"model-path": " "}, "hinter.model-path must name a model"),
        ({"num-gpus": 0}, "hinter.num-gpus must be a positive integer"),
        ({"num-gpus": 3, "tensor-parallel-size": 2}, "multiple of hinter.tensor-parallel-size"),
        ({"port": 65535, "num-gpus": 2}, "hinter.port must leave every engine a port"),
        ({"ready-timeout": 0}, "hinter.ready-timeout must be positive"),
        ({"options": {"port": 1}}, "port"),
        ({"options": {"lora-paths": "a"}}, "lora-paths"),
        ({"port": 8899, "num-gpus": 2}, "hinter.port must leave reef.port free"),
    ],
)
def test_a_bad_section_is_a_config_error(section: dict[str, object], message: str) -> None:
    with pytest.raises(DeployConfigError, match=message):
        attach_hinter_processes(config(**section))


def test_an_engine_name_that_is_taken_is_refused() -> None:
    stack = config()
    stack["processes"].append({"name": "hinter-0", "command": ["true"]})
    with pytest.raises(DeployConfigError, match="already has a process named hinter-0"):
        attach_hinter_processes(stack)
