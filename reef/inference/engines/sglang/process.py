"""Native SGLang process entrypoints; address and readiness helpers come from :mod:`reef.inference.engines.process`."""

from __future__ import annotations

import multiprocessing
import os
import types
from collections.abc import Mapping
from typing import Any, Union, get_args, get_origin, get_type_hints

from reef.inference.engines.process import local_gpu_id, node_address_and_port, wait_ready


def _scalar_type(hint: Any) -> type | None:
    """``int``, ``float`` or ``bool`` when ``hint`` is one of them or an optional one, else ``None``."""
    if get_origin(hint) in (Union, types.UnionType):
        members = [member for member in get_args(hint) if member is not type(None)]
        hint = members[0] if len(members) == 1 else None
    return hint if hint in (int, float, bool) else None


def typed_options(args_type: type, options: Mapping[str, Any]) -> dict[str, Any]:
    """``options`` with each string converted to the ``int``, ``float`` or ``bool`` type of its ``args_type`` field.

    A deployment file can quote a number (``context-length: "18944"``). SGLang's ``ServerArgs`` and
    ``RouterArgs`` keep the string and fail late, in the engine or the router, so the conversion reads
    their field types here. Raise ``ValueError`` that names the option when a string does not convert.
    """
    hints = get_type_hints(args_type)
    typed = dict(options)
    for name, value in options.items():
        scalar = _scalar_type(hints.get(name))
        if scalar is None or not isinstance(value, str):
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


def _run_engine(options: dict[str, Any]) -> None:
    # The inference allocator must not inherit training's expandable segments.
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import ServerArgs

    launch_server(ServerArgs(**options))


def launch_engine(options: dict[str, Any]) -> Any:
    process = multiprocessing.get_context("spawn").Process(target=_run_engine, args=(options,))
    process.start()
    return process


def _run_router(options: dict[str, Any]) -> None:
    from sglang_router.launch_router import RouterArgs, launch_router

    launch_router(RouterArgs(**options))


def launch_router(options: dict[str, Any]) -> Any:
    process = multiprocessing.get_context("spawn").Process(target=_run_router, args=(options,))
    process.start()
    return process


__all__ = [
    "launch_engine",
    "launch_router",
    "local_gpu_id",
    "node_address_and_port",
    "typed_options",
    "wait_ready",
]
