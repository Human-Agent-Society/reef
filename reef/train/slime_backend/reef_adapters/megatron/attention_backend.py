"""Resolve Megatron's attention backend against the worker GPU and installed FlashAttention."""

from __future__ import annotations

import importlib.metadata
import logging
import re
from argparse import Namespace

logger = logging.getLogger(__name__)

LEADING_DIGITS = re.compile(r"^\d+")


def major_version(version: str | None) -> int | None:
    """Return the leading numeric major version of a package version string, or None."""
    if version is None:
        return None
    match = LEADING_DIGITS.match(version.strip())
    return int(match.group(0)) if match is not None else None


def installed_flash_attn_version() -> str | None:
    """Return the installed FlashAttention version from package metadata, or None.

    Checks ``flash-attn`` first so a FlashAttention-2 (``2.x``) distribution takes
    priority over a side-by-side ``flash-attn-4`` installation, because
    FlashAttention-2 supports compute capability 8.x backward passes. If
    ``flash-attn`` is absent or reports another major version (such as ``3.x`` or
    ``4.x``), checks ``flash-attn-4`` next and falls back to the ``flash-attn``
    version string. Only package metadata is inspected; no CUDA extensions are
    imported.
    """
    flash_attn_version: str | None = None
    try:
        flash_attn_version = importlib.metadata.version("flash-attn")
    except importlib.metadata.PackageNotFoundError:
        flash_attn_version = None
    if major_version(flash_attn_version) == 2:
        return flash_attn_version
    try:
        return importlib.metadata.version("flash-attn-4")
    except importlib.metadata.PackageNotFoundError:
        return flash_attn_version


def resolve_attention_backend_for_device(
    args: Namespace,
    compute_capability: tuple[int, int] | None,
    flash_attn_version: str | None,
) -> str | None:
    """Adjust or reject Megatron's attention backend when ``flash-attn-4`` runs on SM 8.x.

    ``flash-attn-4`` (CuTe DSL, ``4.x``) implements no backward pass for compute
    capability 8.x GPUs (only 9.x-12.x), and its grouped-query attention forward
    kernel fails MLIR compilation on SM 8.x. Transformer Engine also rejects
    ``fused`` for packed/THD bfloat16 inputs on SM 8.6, and Megatron rejects
    ``NVTE_FLASH_ATTN=0`` when ``attention_backend`` is ``"auto"``.

    When ``compute_capability`` is 8.x and ``flash_attn_version`` is ``4.x``:

    - ``"auto"`` (or a missing ``attention_backend`` attribute) is rewritten in
      place to ``"unfused"`` and a warning is logged.
    - ``"flash"`` raises ``RuntimeError`` naming the compute capability and
      directing the operator to set ``training.options.attention-backend: unfused``
      or install a FlashAttention-2 build for SM 8.x.

    All other backends (including ``"unfused"`` and explicit ``None``), compute
    capabilities (such as 9.x-12.x or ``None``), and FlashAttention versions
    (such as ``2.x`` or ``None``) are left untouched. Returns the resulting
    ``args.attention_backend`` value, or ``None`` if absent.
    """
    if compute_capability is not None and compute_capability[0] == 8 and major_version(flash_attn_version) == 4:
        backend = getattr(args, "attention_backend", "auto")
        if backend == "auto":
            args.attention_backend = "unfused"
            logger.warning(
                "GPU compute capability %d.%d cannot train with flash-attn-4 %s "
                "(no compute capability 8.x backward pass; supported: 9.x-12.x); "
                "falling back from attention_backend='auto' to 'unfused'. "
                "Set training.options.attention-backend: unfused to avoid this warning "
                "or install an sm8x FlashAttention-2 build.",
                compute_capability[0],
                compute_capability[1],
                flash_attn_version,
            )
            return "unfused"
        if backend == "flash":
            capability = f"{compute_capability[0]}.{compute_capability[1]}"
            raise RuntimeError(
                f"attention_backend='flash' cannot train on GPU compute capability {capability} "
                f"with flash-attn-4 {flash_attn_version}: flash-attn-4 supports backward only "
                "on compute capability 9.x-12.x. Set training.options.attention-backend: unfused "
                "(or install an sm8x FlashAttention-2 build)."
            )
    return getattr(args, "attention_backend", None)


__all__ = ["installed_flash_attn_version", "resolve_attention_backend_for_device"]
