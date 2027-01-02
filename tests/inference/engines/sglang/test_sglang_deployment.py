"""Inference assembly owns native settings and validates them before allocation."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, make_dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.inference.engines.control import EngineExecutor
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.service import SGLangInferenceService


@pytest.mark.parametrize("executor", [None, "auto", "ray"])
def test_native_inference_factory_accepts_plain_input_without_starting_workers(monkeypatch, executor):
    from reef.execution.executor.ray import RayExecutor

    def fail_allocation(*args, **kwargs):
        raise AssertionError("factory must not allocate workers")

    monkeypatch.setattr(RayExecutor, "__init__", fail_allocation)
    options = {
        "model_path": "model",
        "num_gpus": 2,
        "gpus_per_engine": 1,
        "gpus_per_node": 2,
        "executor": executor,
        "executor_options": {"custom": "value"},
    }
    service = SGLangInferenceService.from_config(options)
    assert service.config.executor is EngineExecutor
    assert service.config.engine_count == 2
    assert service.config.executor_options == {"custom": "value"}
    assert options["executor"] == executor
    service.close()


@pytest.mark.parametrize("executor", ["mp", "uni"])
def test_native_inference_factory_rejects_non_native_executor_aliases(executor):
    with pytest.raises(ValueError, match="SGLang inference requires ray"):
        SGLangInferenceService.from_config(
            {"model_path": "model", "num_gpus": 1, "gpus_per_engine": 1, "gpus_per_node": 1, "executor": executor}
        )


@pytest.mark.parametrize(
    ("capacities", "message"),
    [
        ({"num_gpus": 3, "gpus_per_engine": 2, "gpus_per_node": 4}, "whole number of engines"),
        ({"num_gpus": 4, "gpus_per_engine": 4, "gpus_per_node": 2}, "must fit on one node"),
    ],
)
def test_native_factory_refuses_engines_that_do_not_fit_the_reservation(capacities, message):
    with pytest.raises(ValueError, match=message):
        SGLangInferenceService.from_config({"model_path": "model", **capacities})


def test_native_factory_imports_and_builds_with_training_stack_blocked():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(dict.fromkeys(('slime', 'megatron', 'torch', 'reef.train.slime_backend')))
from reef.inference.engines.sglang.service import SGLangInferenceService
service = SGLangInferenceService.from_config(dict(model_path='model', num_gpus=1, gpus_per_engine=1, gpus_per_node=1))
assert service.config.options['disable_radix_cache'] is True
service.close()
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@dataclass
class FakeServerArgs:
    """The ``ServerArgs`` fields that ``ReefSGLangEngine._server_options`` sets, and three typed options."""

    model_path: str = ""
    host: str = ""
    port: int = 0
    nccl_port: int | None = None
    dist_init_addr: str | None = None
    tp_size: int = 1
    pp_size: int = 1
    base_gpu_id: int = 0
    gpu_id_step: int = 1
    context_length: int | None = None
    mem_fraction_static: float | None = None
    enable_metrics: bool = False


def built_server_options(monkeypatch, options):
    from reef.inference.engines.sglang.config import SGLangSettings
    from reef.inference.engines.sglang.engine import ReefSGLangEngine

    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", SimpleNamespace(ServerArgs=FakeServerArgs))
    settings = SGLangSettings(model_path="model", num_gpus=1, gpus_per_engine=1, gpus_per_node=1, options=options)
    return ReefSGLangEngine(settings, rank=0)._server_options("127.0.0.1:20000", 30000, None, "127.0.0.1")


def test_engine_options_quoted_in_the_deployment_file_take_the_server_args_types(monkeypatch):
    options = built_server_options(
        monkeypatch, {"context_length": "18944", "mem_fraction_static": "0.7", "enable_metrics": "true"}
    )

    assert (options["context_length"], options["mem_fraction_static"], options["enable_metrics"]) == (18944, 0.7, True)


def test_engine_option_that_is_not_a_number_is_refused_by_name(monkeypatch):
    with pytest.raises(ValueError, match="context-length: '18k' is not int"):
        built_server_options(monkeypatch, {"context_length": "18k"})


def test_an_annotation_that_does_not_resolve_leaves_the_other_options_typed():
    from reef.inference.engines.sglang.process import typed_options

    args_type = make_dataclass("ServerArgs", [("port", int), ("parser", "OnlyForTypeCheckers"), "host"])

    options = typed_options(args_type, {"port": "30000", "parser": "7", "host": "8", "unknown": "9"})

    assert options == {"port": 30000, "parser": "7", "host": "8", "unknown": "9"}


def test_router_options_quoted_in_the_deployment_file_take_the_router_args_types():
    launch_router = pytest.importorskip("sglang_router.launch_router")
    from reef.inference.engines.sglang.process import typed_options

    options = typed_options(launch_router.RouterArgs, {"port": "23002", "host": "0.0.0.0"})

    assert options == {"port": 23002, "host": "0.0.0.0"}


@pytest.mark.parametrize(
    ("options", "fraction"),
    [
        ({}, None),
        ({"enable_hierarchical_cache": False}, None),
        ({"enable_hierarchical_cache": True}, 0.2),
        ({"enable_hierarchical_cache": True, "hicache_size": 30}, None),
        ({"enable_hierarchical_cache": True, "hicache_ratio": 3.0}, None),
        ({"enable_hierarchical_cache": True, "hicache_host_memory_fraction": 0.5}, 0.5),
    ],
)
def test_engines_share_the_memory_of_their_node(options, fraction):
    settings = SGLangSettings(model_path="model", num_gpus=16, gpus_per_engine=2, gpus_per_node=8, options=options)
    assert settings.options.get("hicache_host_memory_fraction") == fraction
