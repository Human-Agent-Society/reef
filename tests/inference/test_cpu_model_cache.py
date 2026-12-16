"""The CPU model cache contract for the default safetensors readers of both serving engines."""

from __future__ import annotations

import logging
import subprocess
import sys
import types
from contextlib import contextmanager

import pytest

from reef.artifact import cpu_model_cache
from reef.inference.engines.cpu_model_cache import CPU_MODEL_CACHE_HOOK_ENV
from reef.inference.engines.sglang.plugin import REEF_SGLANG_PLUGIN_ENV, install_sglang_plugin
from reef.inference.engines.vllm.plugin import install_vllm_plugin

SWITCH = "REEF_CPU_MODEL_CACHE"
STANDARD = "safetensors_weights_iterator"
ENGINE_PLUGINS = {
    "sglang": (
        install_sglang_plugin,
        "sglang.srt.model_loader",
        "loader",
        (STANDARD, "buffered_multi_thread_safetensors_weights_iterator"),
    ),
    "vllm": (
        install_vllm_plugin,
        "vllm.model_executor.model_loader",
        "default_loader",
        (STANDARD, "multi_thread_safetensors_weights_iterator"),
    ),
}


@pytest.fixture
def tmpfs_host(tmp_path, monkeypatch):
    """A host whose /dev/shm is tmpfs and whose cache switch is unset, so the CPU model cache is on."""
    monkeypatch.setattr(cpu_model_cache, "MOUNTINFO", tmp_path / "mountinfo")
    cpu_model_cache.MOUNTINFO.write_text("41 30 0:9 / /dev/shm rw - tmpfs shm rw\n")
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(REEF_SGLANG_PLUGIN_ENV, raising=False)
    monkeypatch.delenv(CPU_MODEL_CACHE_HOOK_ENV, raising=False)


@pytest.mark.unit
@pytest.mark.usefixtures("tmpfs_host")
@pytest.mark.parametrize(
    ("engine", "reader"), [(engine, reader) for engine, plugin in ENGINE_PLUGINS.items() for reader in plugin[3]]
)
def test_each_engine_reader_loads_the_cached_files_in_order_and_holds_them_until_it_ends(
    monkeypatch, tmp_path, engine, reader
):
    install, package, module, readers = ENGINE_PLUGINS[engine]
    source = tmp_path / "source"
    cached_files = tmp_path / "cache"
    cached_files.mkdir()
    names = ["model-2.safetensors", "model-1.safetensors"]
    for name in names:
        (cached_files / name).touch()
    events = []

    @contextmanager
    def cached(directory, *, backend):
        assert directory == source and backend == engine
        events.append("open")
        try:
            yield cached_files
        finally:
            events.append("close")

    def read(files, flag, *, option):
        for file in files:
            yield file, (flag, option)
            if option == "fail":
                raise RuntimeError("bad tensor")

    loader = types.SimpleNamespace(**dict.fromkeys(readers, read))
    monkeypatch.setitem(sys.modules, package, types.SimpleNamespace(**{module: loader}))
    monkeypatch.setattr(cpu_model_cache, "cpu_cached_model_weights", cached)
    monkeypatch.setenv(CPU_MODEL_CACHE_HOOK_ENV, "1")
    monkeypatch.setenv(SWITCH, "0")
    install()
    assert all(vars(loader)[name] is read for name in readers)
    monkeypatch.delenv(SWITCH)
    install()
    install()
    weights = vars(loader)[reader]
    assert weights.__wrapped__ is read, "a second install wraps no reader twice"

    files = [str(source / name) for name in names]
    iterator = weights(files, True, option=2)
    assert next(iterator) == (str(cached_files / names[0]), (True, 2))
    assert events == ["open"]
    iterator.close()
    assert events == ["open", "close"]
    assert list(weights(files, True, option=2)) == [(str(cached_files / name), (True, 2)) for name in names]
    with pytest.raises(RuntimeError, match="bad tensor"):
        list(weights(files, False, option="fail"))
    assert events == ["open", "close"] * 3
    # Files of two directories, another format and no files read as given, without the cache.
    for given in ([files[0], str(tmp_path / "other" / names[1])], [str(source / "pytorch_model.bin")], []):
        assert list(weights(given, True, option=1)) == [(file, (True, 1)) for file in given]
    assert events == ["open", "close"] * 3
    # A cache that holds no copy of a file gives the source files.
    (cached_files / names[1]).unlink()
    assert list(weights(files, True, option=1)) == [(file, (True, 1)) for file in files]
    assert events == ["open", "close"] * 4


@pytest.mark.unit
@pytest.mark.usefixtures("tmpfs_host")
@pytest.mark.parametrize("engine", ENGINE_PLUGINS)
def test_only_an_engine_that_reef_starts_installs_the_cache_and_a_missing_reader_keeps_the_engines_loader(
    monkeypatch, caplog, engine
):
    install, package, module, readers = ENGINE_PLUGINS[engine]

    def read(files):
        yield from ()

    loader = types.SimpleNamespace(**{readers[0]: read})
    monkeypatch.setitem(sys.modules, package, types.SimpleNamespace(**{module: loader}))
    install()
    assert vars(loader) == {readers[0]: read}, "an engine process that Reef did not start stays unchanged"
    caplog.set_level(logging.INFO, logger=cpu_model_cache.__name__)
    monkeypatch.setenv(CPU_MODEL_CACHE_HOOK_ENV, "1")
    install()
    assert loader.safetensors_weights_iterator.__wrapped__ is read
    assert f"CPU model cache bypass for {engine}: AttributeError" in caplog.text
    # An engine release without the loader module loads its own files.
    monkeypatch.setitem(sys.modules, package, None)
    install()
    assert f"CPU model cache bypass for {engine}: ModuleNotFoundError" in caplog.text


@pytest.mark.unit
def test_plugins_skip_artifact_and_engine_imports_outside_reef(monkeypatch) -> None:
    monkeypatch.delenv(CPU_MODEL_CACHE_HOOK_ENV, raising=False)
    monkeypatch.delenv(REEF_SGLANG_PLUGIN_ENV, raising=False)
    script = """
import sys
from reef.inference.engines.sglang.plugin import install_sglang_plugin
from reef.inference.engines.vllm.plugin import install_vllm_plugin
install_sglang_plugin()
install_vllm_plugin()
loaded = [name for name in sys.modules if name.startswith(("reef.artifact", "sglang", "vllm"))]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", script], check=True)
