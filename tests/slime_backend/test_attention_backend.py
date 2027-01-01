"""SM 8.x FlashAttention-4 backend resolution."""

from __future__ import annotations

import importlib.metadata
from argparse import Namespace
from enum import Enum
from itertools import product

import pytest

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
@pytest.mark.parametrize("backend", ["auto", "flash", "unfused", AttnBackend.auto, AttnBackend.flash])
def test_flash_attention_policy_is_stable_for_every_environment_and_pin(caplog, backend):
    # Reject a forced flash backend only if Transformer Engine cannot select FA2.
    name = backend.name if isinstance(backend, Enum) else backend
    if name != "unfused":
        args = Namespace(attention_backend=backend)
        if name == "auto":
            result = resolve_attention_backend_for_device(args, (8, 6), "2.7.4", flash_attn_4_version="4.0.0b19")
            assert result == ("unfused" if isinstance(backend, str) else AttnBackend.unfused)
        else:
            with pytest.raises(RuntimeError, match="flash-attn-4"):
                resolve_attention_backend_for_device(args, (8, 6), "2.7.4", flash_attn_4_version="4.0.0b19")
    for v2, v4, pin in product((None, "0", "1", "invalid"), (None, "0", "1", "invalid"), (None, 2, 3, 4)):
        env = {"OTHER": "keep"}
        if v2 is not None:
            env["NVTE_FLASH_ATTN_V2"] = v2
        if v4 is not None:
            env["NVTE_FLASH_ATTN_V4"] = v4
        original = env.copy()
        args = Namespace(attention_backend=backend, flash_attention_version=pin)
        fa2 = v2 in (None, "1") and v4 in (None, "0") and pin in (None, 2)
        caplog.clear()
        for attempt in range(2):
            if not fa2 and name == "flash":
                with pytest.raises(RuntimeError, match="flash-attn-4"):
                    resolve_attention_backend_for_device(
                        args, (8, 6), "2.7.4", flash_attn_4_version="4.0.0b19", environ=env
                    )
                assert args.attention_backend is backend
            else:
                result = resolve_attention_backend_for_device(
                    args, (8, 6), "2.7.4", flash_attn_4_version="4.0.0b19", environ=env
                )
                expected = "unfused" if name == "auto" and not fa2 else name
                assert result == (AttnBackend[expected] if isinstance(backend, Enum) else expected)
                assert args.attention_backend == result
            if fa2 and name != "unfused":
                original["NVTE_FLASH_ATTN_V4"] = "0"
            assert env == original
            changed = (fa2 and name != "unfused" and v4 is None) or (not fa2 and name == "auto")
            assert len(caplog.records) == int(changed), (v2, v4, pin, attempt)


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
def test_missing_attention_backend_defaults_to_auto_on_sm8x_fa4(caplog):
    for major, minor in product(range(7, 13), range(10)):
        args = Namespace()
        caplog.clear()
        result = resolve_attention_backend_for_device(args, (major, minor), "4.0.0b19")
        assert result == ("unfused" if major == 8 else None)
        assert vars(args) == ({"attention_backend": "unfused"} if major == 8 else {})
        assert len(caplog.records) == int(major == 8)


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
