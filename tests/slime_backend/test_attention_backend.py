"""SM 8.x FlashAttention-4 backend resolution."""

from __future__ import annotations

import importlib.metadata
from argparse import Namespace
from enum import Enum

import pytest

from reef.train.slime_backend.reef_adapters.megatron import attention_backend
from reef.train.slime_backend.reef_adapters.megatron.attention_backend import (
    installed_flash_attn_4_version,
    installed_flash_attn_version,
    resolve_attention_backend_for_device,
)


class AttnBackend(Enum):
    """Stand-in matching Megatron's ``megatron.core.transformer.enums.AttnBackend``."""

    flash = 1
    fused = 2
    unfused = 3
    local = 4
    auto = 5


def make_metadata_lookup(versions: dict[str, str]):
    def lookup(name: str) -> str:
        if name in versions:
            return versions[name]
        raise importlib.metadata.PackageNotFoundError(name)

    return lookup


@pytest.mark.property
@pytest.mark.parametrize(
    ("capability", "version", "backend"),
    [
        # Unsupported hardware, no active FA4, and explicitly different backends are independent guards.
        (None, "4.0.0b19", "auto"),
        ((7, 5), "4.0.0b19", "flash"),
        ((9, 0), "4.0.0b19", AttnBackend.flash),
        ((12, 0), "4.0.0b19", "auto"),
        ((8, 0), None, AttnBackend.auto),
        ((8, 6), "2.7.4", "flash"),
        ((8, 6), "40.0.0", "auto"),
        ((8, 6), "20.0.0", "auto"),
        ((8, 6), "4b1", None),
        ((8, 6), "4b1", AttnBackend.unfused),
        ((8, 6), "4b1", "fused"),
        ((8, 6), "4b1", AttnBackend.local),
    ],
)
def test_compatible_attention_configuration_is_untouched(caplog, capability, version, backend):
    args = Namespace(attention_backend=backend)
    environ = {"unrelated": "keep"}
    assert resolve_attention_backend_for_device(args, capability, version, environ=environ) is backend
    assert args.attention_backend is backend
    assert environ == {"unrelated": "keep"} and not caplog.records


@pytest.mark.property
@pytest.mark.parametrize(
    ("capability", "version", "automatic", "fallback", "explicit"),
    [
        ((8, 0), "4.0.0b19", "auto", "unfused", "flash"),
        ((8, 6), "4b1", AttnBackend.auto, AttnBackend.unfused, AttnBackend.flash),
    ],
)
def test_incompatible_fa4_falls_back_once_but_never_changes_an_explicit_flash_request(
    caplog, capability, version, automatic, fallback, explicit
):
    args = Namespace(attention_backend=automatic)
    assert resolve_attention_backend_for_device(args, capability, version) == fallback
    assert args.attention_backend == fallback and type(args.attention_backend) is type(automatic)
    # A second resolution on the same worker must leave the fallback in place without repeating the warning.
    assert resolve_attention_backend_for_device(args, capability, version) == fallback
    (warning,) = caplog.records
    assert "unfused" in warning.message
    args.attention_backend = explicit
    with pytest.raises(RuntimeError) as error:
        resolve_attention_backend_for_device(args, capability, version)
    assert args.attention_backend is explicit
    for message in (warning.message, str(error.value)):
        assert f"{capability[0]}.{capability[1]}" in message
        assert f"flash-attn-4 {version}" in message
        assert "9.x-12.x" in message and "NVTE_FLASH_ATTN_V4=0" in message
        assert "uninstall flash-attn-4" in message and "FlashAttention-2" in message
    assert "training.options.attention-backend: unfused" in str(error.value)


@pytest.mark.property
@pytest.mark.parametrize(
    ("backend", "environ", "flash_attention_version", "expected_backend", "expected_env_v4", "warns", "raises"),
    [
        ("auto", {}, None, "auto", "0", True, False),
        ("flash", {}, None, "flash", "0", True, False),
        (AttnBackend.auto, {}, None, AttnBackend.auto, "0", True, False),
        (AttnBackend.flash, {}, 2, AttnBackend.flash, "0", True, False),
        ("auto", {"NVTE_FLASH_ATTN_V4": "0"}, None, "auto", "0", False, False),
        ("flash", {"NVTE_FLASH_ATTN_V4": "0"}, 2, "flash", "0", False, False),
        ("unfused", {}, None, "unfused", None, False, False),
        ("auto", {"NVTE_FLASH_ATTN_V4": "1"}, None, "unfused", "1", True, False),
        ("flash", {"NVTE_FLASH_ATTN_V4": "1"}, None, "flash", "1", False, True),
        ("auto", {"NVTE_FLASH_ATTN_V4": "invalid"}, None, "unfused", "invalid", True, False),
        ("auto", {"NVTE_FLASH_ATTN_V2": "0"}, None, "unfused", None, True, False),
        ("flash", {"NVTE_FLASH_ATTN_V2": "0"}, None, "flash", None, False, True),
        ("auto", {}, 4, "unfused", None, True, False),
        ("flash", {}, 4, "flash", None, False, True),
        ("auto", {}, 3, "unfused", None, True, False),
        ("auto", None, None, "unfused", None, True, False),
        ("flash", None, None, "flash", None, False, True),
    ],
)
def test_side_by_side_fa2_and_fa4_on_sm8x(
    caplog: pytest.LogCaptureFixture,
    backend: str | AttnBackend,
    environ: dict[str, str] | None,
    flash_attention_version: int | None,
    expected_backend: str | AttnBackend,
    expected_env_v4: str | None,
    warns: bool,
    raises: bool,
) -> None:
    args = Namespace(attention_backend=backend, flash_attention_version=flash_attention_version)
    with caplog.at_level("WARNING", logger=attention_backend.__name__):
        if raises:
            with pytest.raises(RuntimeError, match="flash-attn-4"):
                resolve_attention_backend_for_device(
                    args,
                    (8, 6),
                    "2.7.4",
                    flash_attn_4_version="4.0.0b19",
                    environ=environ,
                )
        else:
            resolved = resolve_attention_backend_for_device(
                args,
                (8, 6),
                "2.7.4",
                flash_attn_4_version="4.0.0b19",
                environ=environ,
            )
            assert resolved == expected_backend
            assert type(resolved) is type(expected_backend)
    assert args.attention_backend == expected_backend
    assert type(args.attention_backend) is type(expected_backend)
    if environ is not None:
        assert environ.get("NVTE_FLASH_ATTN_V4") == expected_env_v4
    assert bool(caplog.text) is warns


@pytest.mark.property
def test_side_by_side_fa2_and_fa4_untouched_on_sm90(caplog: pytest.LogCaptureFixture) -> None:
    # Every explicit enum member, including flash, survives package coexistence on supported GPUs.
    for major in range(9, 13):
        for backend in AttnBackend:
            args = Namespace(attention_backend=backend)
            environ: dict[str, str] = {}
            resolved = resolve_attention_backend_for_device(
                args, (major, 0), "2.7.4", flash_attn_4_version="4.0.0b19", environ=environ
            )
            assert resolved is backend and args.attention_backend is backend
            assert environ == {}
    assert caplog.text == ""


@pytest.mark.property
@pytest.mark.parametrize(
    ("compute_capability", "expected_result", "sets_attribute", "warns"),
    [
        ((8, 6), "unfused", True, True),
        ((9, 0), None, False, False),
    ],
)
def test_missing_attention_backend_defaults_to_auto_on_sm8x_fa4(
    caplog: pytest.LogCaptureFixture,
    compute_capability: tuple[int, int],
    expected_result: str | None,
    sets_attribute: bool,
    warns: bool,
) -> None:
    args = Namespace()
    with caplog.at_level("WARNING", logger=attention_backend.__name__):
        resolved = resolve_attention_backend_for_device(args, compute_capability, "4.0.0b19")
    assert resolved == expected_result
    assert ("attention_backend" in vars(args)) is sets_attribute
    if sets_attribute:
        assert args.attention_backend == "unfused"
    assert bool(caplog.text) is warns


@pytest.mark.integration
@pytest.mark.parametrize(
    ("versions", "expected", "expected_fa4"),
    [
        ({"flash-attn": "2.7.4", "flash-attn-4": "4.0.0b19"}, "2.7.4", "4.0.0b19"),
        ({"flash-attn": "2.7.4"}, "2.7.4", None),
        ({"flash-attn-4": "4.0.0b19"}, "4.0.0b19", "4.0.0b19"),
        ({"flash-attn": "4.0.0b19"}, "4.0.0b19", None),
        ({"flash-attn": "3.0.0", "flash-attn-4": "4.0.0b19"}, "4.0.0b19", "4.0.0b19"),
        ({"flash-attn": "3.0.0"}, "3.0.0", None),
        ({}, None, None),
    ],
)
def test_installed_flash_attn_version_distribution_priority(
    monkeypatch: pytest.MonkeyPatch,
    versions: dict[str, str],
    expected: str | None,
    expected_fa4: str | None,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", make_metadata_lookup(versions))
    version = installed_flash_attn_version()
    fa4 = installed_flash_attn_4_version()
    assert (version, fa4) == (expected, expected_fa4)

    # Resolve the detected packages together. Two installed distributions can keep FA2 active on SM 8.x.
    args = Namespace(attention_backend="auto")
    environ = {}
    resolved = resolve_attention_backend_for_device(args, (8, 6), version, flash_attn_4_version=fa4, environ=environ)
    assert resolved == ("unfused" if expected == "4.0.0b19" else "auto")
    assert environ == ({"NVTE_FLASH_ATTN_V4": "0"} if expected == "2.7.4" and expected_fa4 else {})
