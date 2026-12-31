"""Unit tests for SM 8.x FlashAttention-4 backend resolution."""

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


@pytest.mark.unit
@pytest.mark.parametrize(
    "compute_capability",
    [(8, 0), (8, 6), (9, 0), (12, 0), None],
)
@pytest.mark.parametrize("flash_attn_version", ["4.0.0b19", "2.7.4", None])
@pytest.mark.parametrize(
    "backend",
    ["auto", "flash", "unfused", AttnBackend.auto, AttnBackend.flash, AttnBackend.unfused],
)
def test_resolve_attention_backend_matrix(
    caplog: pytest.LogCaptureFixture,
    compute_capability: tuple[int, int] | None,
    flash_attn_version: str | None,
    backend: str | AttnBackend,
) -> None:
    args = Namespace(attention_backend=backend)
    backend_name = backend.name if isinstance(backend, AttnBackend) else backend
    expected_unfused = AttnBackend.unfused if isinstance(backend, AttnBackend) else "unfused"
    is_sm8x_fa4 = compute_capability is not None and compute_capability[0] == 8 and flash_attn_version == "4.0.0b19"

    with caplog.at_level("WARNING", logger=attention_backend.__name__):
        if is_sm8x_fa4 and backend_name == "flash":
            capability = f"{compute_capability[0]}.{compute_capability[1]}"
            with pytest.raises(RuntimeError) as error:
                resolve_attention_backend_for_device(args, compute_capability, flash_attn_version)
            message = str(error.value)
            assert capability in message
            assert "flash-attn-4" in message
            assert "9.x-12.x" in message
            assert "training.options.attention-backend: unfused" in message
            assert "uninstall flash-attn-4" in message
            assert "FlashAttention-2" in message
            assert "NVTE_FLASH_ATTN_V4=0" in message
            assert args.attention_backend == backend
            return

        resolved = resolve_attention_backend_for_device(args, compute_capability, flash_attn_version)

    if is_sm8x_fa4 and backend_name == "auto":
        capability = f"{compute_capability[0]}.{compute_capability[1]}"
        assert resolved == expected_unfused
        assert type(resolved) is type(expected_unfused)
        assert args.attention_backend == expected_unfused
        assert type(args.attention_backend) is type(expected_unfused)
        assert capability in caplog.text
        assert "flash-attn-4" in caplog.text
        assert "unfused" in caplog.text
        assert "uninstall flash-attn-4" in caplog.text
        assert "NVTE_FLASH_ATTN_V4=0" in caplog.text
    else:
        assert resolved == backend
        assert args.attention_backend == backend
        assert caplog.text == ""


@pytest.mark.unit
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


@pytest.mark.unit
def test_side_by_side_fa2_and_fa4_untouched_on_sm90(caplog: pytest.LogCaptureFixture) -> None:
    args = Namespace(attention_backend=AttnBackend.auto)
    environ: dict[str, str] = {}
    with caplog.at_level("WARNING", logger=attention_backend.__name__):
        resolved = resolve_attention_backend_for_device(
            args,
            (9, 0),
            "2.7.4",
            flash_attn_4_version="4.0.0b19",
            environ=environ,
        )
    assert resolved is AttnBackend.auto
    assert args.attention_backend is AttnBackend.auto
    assert environ == {}
    assert caplog.text == ""


@pytest.mark.unit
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


@pytest.mark.unit
def test_explicit_none_attention_backend_is_left_untouched(caplog: pytest.LogCaptureFixture) -> None:
    args = Namespace(attention_backend=None)
    with caplog.at_level("WARNING", logger=attention_backend.__name__):
        resolved = resolve_attention_backend_for_device(args, (8, 6), "4.0.0b19")
    assert resolved is None
    assert args.attention_backend is None
    assert caplog.text == ""


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "backend", "rewrites"),
    [
        ("4b1", "auto", True),
        ("40.0.0", "auto", False),
        ("20.0.0", "auto", False),
    ],
)
def test_major_version_matching_boundaries(version: str, backend: str, rewrites: bool) -> None:
    args = Namespace(attention_backend=backend)
    resolved = resolve_attention_backend_for_device(args, (8, 6), version)
    expected = "unfused" if rewrites else backend
    assert resolved == expected
    assert args.attention_backend == expected


@pytest.mark.unit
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
    assert installed_flash_attn_version() == expected
    assert installed_flash_attn_4_version() == expected_fa4
