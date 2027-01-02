"""Native SGLang process entrypoints; address and readiness helpers come from :mod:`reef.inference.engines.process`."""

from __future__ import annotations

import logging
import multiprocessing
import os
import types
from collections.abc import Mapping
from typing import Any, Union, get_args, get_origin, get_type_hints

from reef.execution.executor.placement import OPTIONAL_HOST_CACHE_ENV

logger = logging.getLogger(__name__)


def scalar_type(hint: object) -> type | None:
    """``int``, ``float`` or ``bool`` when ``hint`` is one of them or an optional one, else ``None``."""
    if get_origin(hint) in (Union, types.UnionType):
        members = [member for member in get_args(hint) if member is not type(None)]
        hint = members[0] if len(members) == 1 else None
    return hint if hint in (int, float, bool) else None


def field_type(args_type: type, name: str) -> object:
    """The type of the field ``name`` of ``args_type``, or ``None`` when there is no such field or its annotation does
    not resolve, such as one whose name only a type checker imports. It resolves this field alone, so the annotation of
    another field cannot fail it."""
    annotations = getattr(args_type, "__annotations__", {})
    if name not in annotations:
        return None
    holder = type(args_type.__name__, (), {"__annotations__": {name: annotations[name]}})
    holder.__module__ = args_type.__module__
    try:
        return get_type_hints(holder)[name]
    except (NameError, AttributeError):
        return None


def typed_options(args_type: type, options: Mapping[str, Any]) -> dict[str, Any]:
    """``options`` with each string converted to the ``int``, ``float`` or ``bool`` type of its ``args_type`` field.

    A deployment file can quote a number (``context-length: "18944"``). SGLang's ``ServerArgs`` and
    ``RouterArgs`` keep the string and fail late, in the engine or the router, so the conversion reads
    their field types here. Raise ``ValueError`` that names the option when a string does not convert.
    """
    typed = dict(options)
    for name, value in options.items():
        if not isinstance(value, str):
            continue
        scalar = scalar_type(field_type(args_type, name))
        if scalar is None:
            continue
        text = value.strip()
        try:
            if scalar is bool:
                if text.lower() not in ("true", "false"):
                    raise ValueError(value)
                typed[name] = text.lower() == "true"
            else:
                typed[name] = scalar(text)
        except ValueError:
            raise ValueError(f"SGLang option {name.replace('_', '-')}: {value!r} is not {scalar.__name__}") from None
    return typed


def resolved_server_args(options: dict[str, Any], *, optional_host_cache: bool) -> object:
    """SGLang's ``ServerArgs`` for ``options``.

    With ``optional_host_cache`` they are resolved, without the KV cache in host memory when SGLang refuses it for this
    model. A refusal for another reason comes again when the engine starts.
    """
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(**options)
    if optional_host_cache:
        try:
            args.resolve_once()
        except (ValueError, NotImplementedError) as refusal:
            logger.warning("This engine keeps its KV cache in GPU memory only: %s", refusal)
            return ServerArgs(**{**options, "enable_hierarchical_cache": False})
    return args


def _run_engine(options: dict[str, Any], optional_host_cache: bool) -> None:
    # The inference allocator must not inherit training's expandable segments.
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    os.environ[OPTIONAL_HOST_CACHE_ENV] = str(int(optional_host_cache))
    from sglang.srt.entrypoints.http_server import launch_server

    launch_server(resolved_server_args(options, optional_host_cache=optional_host_cache))


def launch_engine(options: dict[str, Any], *, optional_host_cache: bool = False) -> Any:
    """Start SGLang with the ``ServerArgs`` fields ``options`` in a process of its own.

    ``optional_host_cache`` lets it start without ``enable_hierarchical_cache`` where SGLang cannot build that cache.
    """
    process = multiprocessing.get_context("spawn").Process(target=_run_engine, args=(options, optional_host_cache))
    process.start()
    return process


def _run_router(options: dict[str, Any]) -> None:
    from sglang_router.launch_router import RouterArgs, launch_router

    launch_router(RouterArgs(**options))


def launch_router(options: dict[str, Any]) -> Any:
    process = multiprocessing.get_context("spawn").Process(target=_run_router, args=(options,))
    process.start()
    return process


__all__ = ["launch_engine", "launch_router", "typed_options"]
