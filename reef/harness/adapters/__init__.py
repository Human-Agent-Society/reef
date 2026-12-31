"""Adapter registry: bundled descriptors plus entry-point discovery.

Bundled adapters are directories beside this file, each holding an
``adapter.yaml`` and, when it names one, a ``render`` module; external
distributions add theirs through the ``reef.harness_adapters`` entry point
group (see ``reef.harness.adapters.descriptor``). Descriptors load lazily and
cache per process: loading imports the classes a descriptor names, and a
registry import must stay cheap.
"""

from __future__ import annotations

from pathlib import Path

from reef.harness.adapters.descriptor import ADAPTER_FILE, AdapterDescriptor, DescriptorError
from reef.harness.adapters.descriptor_parser import external_descriptors, load_descriptor

BUILTIN_ADAPTERS = ("claude", "codex", "dsh", "hermes", "native", "opencode", "pi", "python")

_cache: dict[str, AdapterDescriptor] = {}


def builtin_descriptor_path(name: str) -> Path:
    return Path(__file__).parent / name / ADAPTER_FILE


def get_adapter(name: str) -> AdapterDescriptor:
    """Resolve one adapter by name: bundled first, then entry points."""
    cached = _cache.get(name)
    if cached is not None:
        return cached
    if name in BUILTIN_ADAPTERS:
        descriptor = load_descriptor(builtin_descriptor_path(name))
    else:
        externals = external_descriptors()
        if name not in externals:
            known = ", ".join(sorted({*BUILTIN_ADAPTERS, *externals}))
            raise DescriptorError(f"unknown harness adapter {name!r}; known adapters: {known}")
        descriptor = externals[name]
    _cache[name] = descriptor
    return descriptor


def adapter_stream_rewrites(name: str | None) -> tuple[str, ...]:
    """The ``stream_rewrites`` of the adapter ``name``; none when ``name`` is None, for a deployment without a
    harness."""
    return () if name is None else get_adapter(name).stream_rewrites


def available_adapters() -> tuple[str, ...]:
    """Every adapter name ``get_adapter`` can serve."""
    return tuple(sorted({*BUILTIN_ADAPTERS, *external_descriptors()}))
