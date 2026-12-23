"""Quoted numbers in ``inference.options`` reach SGLang as the types its argument fields declare."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.engine import ReefSGLangEngine
from reef.inference.engines.sglang.option_types import coerce_option_values, option_field_types


@dataclass
class FakeServerArgs:
    model_path: str = ""
    port: int = 30000
    context_length: int | None = None
    mem_fraction_static: float = 0.9
    enable_memory_saver: bool = False
    cuda_graph_backend_prefill: str | None = None
    tp_size: int = 1
    pp_size: int = 1


class FakeStructArgs:
    """The msgspec Struct shape SGLang 0.5.21 uses: it names its fields and annotates them."""

    __struct_fields__ = ("model_path", "port", "context_length")

    model_path: str
    port: int
    context_length: int | None


def engine(options: dict[str, Any]) -> ReefSGLangEngine:
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B", num_gpus=1, gpus_per_engine=1, gpus_per_node=1, options=options
    )
    return ReefSGLangEngine(settings, rank=0)


def server_options(options: dict[str, Any]) -> dict[str, Any]:
    return engine(options)._server_options("10.0.0.1:12345", 30000, None, "10.0.0.1")


@pytest.fixture
def fake_server_args(monkeypatch):
    module = types.ModuleType("sglang.srt.server_args")
    module.ServerArgs = FakeServerArgs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", module)
    return FakeServerArgs


def test_quoted_numbers_reach_server_args_as_numbers(fake_server_args):
    options = server_options({"context-length": "18944", "mem-fraction-static": "0.5"})
    assert options["context_length"] == 18944
    assert options["mem_fraction_static"] == 0.5


def test_quoted_boolean_reaches_server_args_as_a_boolean(fake_server_args):
    assert server_options({"enable-memory-saver": "false"})["enable_memory_saver"] is False


def test_null_value_is_preserved_for_a_nullable_scalar(fake_server_args):
    assert server_options({"context-length": None})["context_length"] is None


def test_null_value_is_rejected_for_a_non_nullable_scalar(fake_server_args):
    with pytest.raises(ValueError, match="reads option 'mem_fraction_static' as a number"):
        server_options({"mem-fraction-static": None})


def test_quoted_false_memory_saver_does_not_disable_cuda_graph_prefill(fake_server_args):
    options = server_options({"enable-memory-saver": "false"})
    assert options["enable_memory_saver"] is False
    assert options.get("cuda_graph_backend_prefill") is None


def test_quoted_true_memory_saver_disables_cuda_graph_prefill(fake_server_args):
    options = server_options({"enable-memory-saver": "true"})
    assert options["enable_memory_saver"] is True
    assert options["cuda_graph_backend_prefill"] == "disabled"


def test_a_number_outside_the_float_range_names_the_option(fake_server_args):
    with pytest.raises(ValueError, match="reads option 'mem_fraction_static' as a number"):
        server_options({"mem-fraction-static": 10**400})


def test_a_value_the_field_cannot_accept_names_the_option(fake_server_args):
    with pytest.raises(ValueError, match="SGLang engine options reads option 'context_length' as an integer"):
        server_options({"context-length": "18944MB"})


def test_a_quoted_router_port_becomes_the_port_the_router_binds():
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B",
        num_gpus=1,
        gpus_per_engine=1,
        gpus_per_node=1,
        router_port="23002",
    )
    assert settings.router_port == 23002


def test_a_router_port_that_is_not_a_number_names_the_setting():
    with pytest.raises(ValueError, match="router_port must be an integer"):
        SGLangSettings(
            model_path="Qwen/Qwen3-8B",
            num_gpus=1,
            gpus_per_engine=1,
            gpus_per_node=1,
            router_port="23002/tcp",
        )


def test_router_options_use_the_same_conversion():
    field_types = {"port": int, "worker_type": str}
    assert coerce_option_values(
        {"port": "23002", "worker_type": "regular"}, field_types, source="SGLang router options"
    ) == {"port": 23002, "worker_type": "regular"}


def test_option_field_types_read_a_dataclass_and_a_msgspec_struct():
    assert option_field_types(FakeServerArgs)["context_length"] == int | None
    assert option_field_types(FakeStructArgs)["port"] is int


def test_types_that_need_no_conversion_stay_as_configured():
    field_types = {"model_path": str, "payload": list}
    assert coerce_option_values(
        {"model_path": "Qwen/Qwen3-8B", "payload": ["a"]}, field_types, source="test options"
    ) == {"model_path": "Qwen/Qwen3-8B", "payload": ["a"]}


def test_a_struct_without_annotations_keeps_its_configured_values():
    class BareStructArgs:
        __struct_fields__ = ("mem_fraction_static", "tp_size")

    types = option_field_types(BareStructArgs)

    assert coerce_option_values(
        {"mem_fraction_static": 0.5, "tp_size": "1"},
        types,
        source="SGLang engine options",
    ) == {"mem_fraction_static": 0.5, "tp_size": "1"}


def _fake_sglang_modules(monkeypatch, *, server_args: type, router_args: type):
    server_module = types.ModuleType("sglang.srt.server_args")
    server_module.ServerArgs = server_args  # type: ignore[attr-defined]
    router_module = types.ModuleType("sglang_router.launch_router")
    router_module.RouterArgs = router_args  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_module)
    monkeypatch.setitem(sys.modules, "sglang_router", types.ModuleType("sglang_router"))
    monkeypatch.setitem(sys.modules, "sglang_router.launch_router", router_module)


def test_null_tp_and_pp_sizing_are_left_to_the_engine(monkeypatch):
    """``tp-size``/``pp-size`` null is a placeholder, not an invalid int."""
    _fake_sglang_modules(monkeypatch, server_args=FakeServerArgs, router_args=FakeServerArgs)
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B",
        num_gpus=1,
        gpus_per_engine=1,
        gpus_per_node=1,
        options={"tp-size": None, "pp-size": None},
    )
    assert settings.options["tp_size"] is None
    assert settings.options["pp_size"] is None


def test_configuration_loading_understands_quoted_booleans(monkeypatch):
    _fake_sglang_modules(monkeypatch, server_args=FakeServerArgs, router_args=FakeServerArgs)
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B",
        num_gpus=1,
        gpus_per_engine=1,
        gpus_per_node=1,
        options={"incremental-streaming-output": "true"},
    )
    assert settings.options["incremental_streaming_output"] is True

    with pytest.raises(ValueError, match="incremental_streaming_output=true"):
        SGLangSettings(
            model_path="Qwen/Qwen3-8B",
            num_gpus=1,
            gpus_per_engine=1,
            gpus_per_node=1,
            options={"incremental-streaming-output": "false"},
        )


def test_configuration_loading_understands_a_quoted_disable_radix_cache(monkeypatch):
    _fake_sglang_modules(monkeypatch, server_args=FakeServerArgs, router_args=FakeServerArgs)
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B",
        num_gpus=1,
        gpus_per_engine=1,
        gpus_per_node=1,
        pause_mode="retract",
        options={"disable-radix-cache": "true"},
    )
    assert settings.options["disable_radix_cache"] is True


def test_configuration_loading_validates_engine_option_types(monkeypatch):
    """An invalid engine option fails while configuration loads, before any startup."""
    _fake_sglang_modules(monkeypatch, server_args=FakeServerArgs, router_args=FakeServerArgs)
    with pytest.raises(ValueError, match="SGLang engine options reads option 'context_length' as an integer"):
        SGLangSettings(
            model_path="Qwen/Qwen3-8B",
            num_gpus=1,
            gpus_per_engine=1,
            gpus_per_node=1,
            options={"context-length": "18944MB"},
        )


def test_configuration_loading_validates_router_option_types(monkeypatch):
    """An invalid router option fails while configuration loads, before any startup."""

    @dataclass
    class FakeRouterArgs:
        port: int = 3000

    _fake_sglang_modules(monkeypatch, server_args=FakeServerArgs, router_args=FakeRouterArgs)
    with pytest.raises(ValueError, match="SGLang router options reads option 'port' as an integer"):
        SGLangSettings(
            model_path="Qwen/Qwen3-8B",
            num_gpus=1,
            gpus_per_engine=1,
            gpus_per_node=1,
            router_options={"port": "3000/tcp"},
        )


def test_configuration_loading_without_the_sglang_runtime_still_works(monkeypatch):
    """A machine that only loads config (no SGLang installed) is not blocked."""
    for name in list(sys.modules):
        if name == "sglang" or name.startswith("sglang.") or name == "sglang_router" or name.startswith("sglang_router."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B",
        num_gpus=1,
        gpus_per_engine=1,
        gpus_per_node=1,
        options={"context-length": "18944"},
    )
    assert settings.options["context_length"] == "18944"


def test_configuration_loading_accepts_valid_typed_options(monkeypatch):
    _fake_sglang_modules(monkeypatch, server_args=FakeServerArgs, router_args=FakeServerArgs)
    settings = SGLangSettings(
        model_path="Qwen/Qwen3-8B",
        num_gpus=1,
        gpus_per_engine=1,
        gpus_per_node=1,
        options={"context-length": "18944", "mem-fraction-static": "0.5"},
    )
    assert settings.options["context_length"] == "18944"
