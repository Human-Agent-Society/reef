"""Resolve Megatron's attention backend against the worker GPU and installed FlashAttention."""

from __future__ import annotations

import importlib.metadata
import logging
import re
from argparse import Namespace
from collections.abc import Mapping, MutableMapping
from enum import Enum

logger = logging.getLogger(__name__)

LEADING_DIGITS = re.compile(r"^\d+")
NVTE_FLASH_ATTN_V2_ENV = "NVTE_FLASH_ATTN_V2"
NVTE_FLASH_ATTN_V4_ENV = "NVTE_FLASH_ATTN_V4"


def major_version(version: str | None) -> int | None:
    """Return the leading numeric major version of a package version string, or None."""
    if version is None:
        return None
    match = LEADING_DIGITS.match(version.strip())
    return int(match.group(0)) if match is not None else None


def env_flag_value(environ: Mapping[str, str], name: str) -> int | None:
    """Return the parsed integer value of an environment flag, or None if unset or invalid."""
    raw = environ.get(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def installed_flash_attn_4_version() -> str | None:
    """Return the installed ``flash-attn-4`` version from package metadata, or None."""
    try:
        return importlib.metadata.version("flash-attn-4")
    except importlib.metadata.PackageNotFoundError:
        return None


def installed_flash_attn_version() -> str | None:
    """Return the installed FlashAttention version from package metadata, or None.

    Checks ``flash-attn`` first so a FlashAttention-2 (``2.x``) distribution is
    reported even when ``flash-attn-4`` is also installed; callers resolving
    SM 8.x compatibility also check :func:`installed_flash_attn_4_version`
    because Transformer Engine 2.18 prefers ``flash-attn-4`` over FA2 unless
    ``NVTE_FLASH_ATTN_V4=0`` is set. If ``flash-attn`` is absent or reports
    another major version (such as ``3.x`` or ``4.x``), checks ``flash-attn-4``
    next and falls back to the ``flash-attn`` version string. Only package
    metadata is inspected; no CUDA extensions are imported.
    """
    flash_attn_version: str | None = None
    try:
        flash_attn_version = importlib.metadata.version("flash-attn")
    except importlib.metadata.PackageNotFoundError:
        flash_attn_version = None
    if major_version(flash_attn_version) == 2:
        return flash_attn_version
    flash_attn_4_version = installed_flash_attn_4_version()
    return flash_attn_4_version if flash_attn_4_version is not None else flash_attn_version


def resolve_attention_backend_for_device(
    args: Namespace,
    compute_capability: tuple[int, int] | None,
    flash_attn_version: str | None,
    *,
    flash_attn_4_version: str | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> str | Enum | None:
    """Adjust or reject Megatron's attention backend when ``flash-attn-4`` runs on SM 8.x.

    ``flash-attn-4`` (CuTe DSL, ``4.x``) implements no backward pass for compute
    capability 8.x GPUs (only 9.x-12.x), and its grouped-query attention forward
    kernel fails MLIR compilation on SM 8.x. Transformer Engine also rejects
    ``fused`` for packed/THD bfloat16 inputs on SM 8.6, and Megatron rejects
    ``NVTE_FLASH_ATTN=0`` when ``attention_backend`` is ``"auto"``.

    In Transformer Engine 2.18, ``flash-attn-4`` takes precedence over
    FlashAttention-2 when both are eligible, and ``NVTE_FLASH_ATTN_V4=0``
    disables only FlashAttention-4 (Megatron's ``set_attention_backend`` checks
    ``NVTE_FLASH_ATTN_V2/V3/V4`` only when ``flash_attention_version`` is set).
    Both raw string backends and Megatron's ``AttnBackend`` enum members are
    supported, preserving the enum type when rewriting ``auto`` to ``unfused``.

    When ``compute_capability`` is 8.x and ``flash-attn-4`` (``4.x``) is active:

    - If ``flash_attn_version`` is ``2.x``, ``environ`` is provided,
      ``args.flash_attention_version`` is unset or ``2``, and
      ``NVTE_FLASH_ATTN_V2`` is not ``0``: if ``NVTE_FLASH_ATTN_V4`` is already
      ``0``, leave the backend unchanged without warning; if
      ``NVTE_FLASH_ATTN_V4`` is unset, set ``NVTE_FLASH_ATTN_V4="0"`` in
      ``environ``, log a warning, and leave the backend unchanged so
      Transformer Engine selects FlashAttention-2.
    - Otherwise, ``"auto"`` (or ``AttnBackend.auto``, or a missing
      ``attention_backend`` attribute) is rewritten in place to ``"unfused"``
      (preserving the enum type if given) and a warning is logged.
    - Otherwise, ``"flash"`` (or ``AttnBackend.flash``) raises ``RuntimeError``
      naming the compute capability and remediation steps.

    All other backends (including ``"unfused"`` and explicit ``None``), compute
    capabilities (such as 9.x-12.x or ``None``), and FlashAttention versions
    (such as ``2.x`` without ``flash-attn-4``, or ``None``) are left untouched.
    Returns the resulting ``args.attention_backend`` value, or ``None`` if
    absent.
    """
    if compute_capability is None or compute_capability[0] != 8:
        return getattr(args, "attention_backend", None)

    fa4_version = (
        flash_attn_4_version
        if major_version(flash_attn_4_version) == 4
        else (flash_attn_version if major_version(flash_attn_version) == 4 else None)
    )
    if fa4_version is None:
        return getattr(args, "attention_backend", None)

    backend = getattr(args, "attention_backend", "auto")
    backend_name = backend.name if isinstance(backend, Enum) else backend
    if backend_name not in ("auto", "flash"):
        return getattr(args, "attention_backend", None)

    if major_version(flash_attn_version) == 2 and environ is not None:
        fa_version_pin = getattr(args, "flash_attention_version", None)
        nvte_v2 = env_flag_value(environ, NVTE_FLASH_ATTN_V2_ENV)
        nvte_v4 = env_flag_value(environ, NVTE_FLASH_ATTN_V4_ENV)
        fa2_enabled = NVTE_FLASH_ATTN_V2_ENV not in environ or (nvte_v2 is not None and nvte_v2 != 0)
        if fa_version_pin in (None, 2) and fa2_enabled:
            if nvte_v4 == 0:
                return getattr(args, "attention_backend", None)
            if NVTE_FLASH_ATTN_V4_ENV not in environ:
                environ[NVTE_FLASH_ATTN_V4_ENV] = "0"
                logger.warning(
                    "GPU compute capability %d.%d cannot train with flash-attn-4 %s "
                    "(no compute capability 8.x backward pass; supported: 9.x-12.x); "
                    "setting %s=0 so Transformer Engine selects flash-attn %s instead of flash-attn-4. "
                    "Set %s=0 explicitly or uninstall flash-attn-4 to avoid this warning.",
                    compute_capability[0],
                    compute_capability[1],
                    fa4_version,
                    NVTE_FLASH_ATTN_V4_ENV,
                    flash_attn_version,
                    NVTE_FLASH_ATTN_V4_ENV,
                )
                return getattr(args, "attention_backend", None)

    if backend_name == "auto":
        fallback: str | Enum = type(backend)["unfused"] if isinstance(backend, Enum) else "unfused"
        args.attention_backend = fallback
        logger.warning(
            "GPU compute capability %d.%d cannot train with flash-attn-4 %s "
            "(no compute capability 8.x backward pass; supported: 9.x-12.x); "
            "falling back from attention_backend='auto' to 'unfused'. "
            "Set training.options.attention-backend: unfused to avoid this warning, "
            "or uninstall flash-attn-4 and install an sm8x FlashAttention-2 build "
            "(or set %s=0 alongside FlashAttention-2).",
            compute_capability[0],
            compute_capability[1],
            fa4_version,
            NVTE_FLASH_ATTN_V4_ENV,
        )
        return fallback

    capability = f"{compute_capability[0]}.{compute_capability[1]}"
    raise RuntimeError(
        f"attention_backend='flash' cannot train on GPU compute capability {capability} "
        f"with flash-attn-4 {fa4_version}: flash-attn-4 supports backward only "
        "on compute capability 9.x-12.x. Set training.options.attention-backend: unfused, "
        "or uninstall flash-attn-4 and install an sm8x FlashAttention-2 build "
        f"(or set {NVTE_FLASH_ATTN_V4_ENV}=0 alongside FlashAttention-2)."
    )


__all__ = [
    "installed_flash_attn_4_version",
    "installed_flash_attn_version",
    "resolve_attention_backend_for_device",
]
