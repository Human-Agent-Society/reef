"""The settings reference page is the output of its generator, and lists every settings class."""

import dataclasses
import importlib
import sys
from itertools import product
from pathlib import Path
from types import ModuleType

import pytest

from reef.core.config import Settings, config_option


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))
    return importlib.import_module("check_settings_reference")


@dataclasses.dataclass(frozen=True)
class ExampleSettings(Settings):
    name: str = config_option(help="Name of the pool.")
    retry_seconds: float | None = config_option(None, help="Seconds between two attempts_ of *one* call.")
    workers: int = config_option(2, help="Workers of the pool.", env="EXAMPLE_WORKERS")
    delays: tuple[float, ...] = (1.0,)
    internal: int = 0


@pytest.mark.integration
def test_check_and_write_agree_with_the_shipped_settings_page(reference, tmp_path, monkeypatch, capsys) -> None:
    shipped = reference.PAGE.read_text(encoding="utf-8")
    page = tmp_path / reference.PAGE.name
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    monkeypatch.setattr(reference, "PAGE", page)
    monkeypatch.setattr(sys, "argv", ["check_settings_reference"])
    page.write_text("stale", encoding="utf-8")
    assert reference.main() == 1
    assert reference.COMMAND in capsys.readouterr().err
    assert page.read_text(encoding="utf-8") == "stale"

    monkeypatch.setattr(sys, "argv", ["check_settings_reference", "--write"])
    assert reference.main() == 0
    assert page.read_text(encoding="utf-8") == shipped, f"run: {reference.COMMAND}"
    assert not [key for key in reference.OMITTED_KEYS if f"``{key}`` : " in shipped]
    monkeypatch.setattr(sys, "argv", ["check_settings_reference"])
    assert reference.main() == 0
    assert set(reference.EXCLUDED) <= reference.declared_settings_classes(), "EXCLUDED names a class without settings"


@pytest.mark.integration
def test_documented_prefix_sharing_matches_the_runtime_default_and_explicit_overrides():
    from reef.inference.remote.runtime import RemoteServingRuntimeSettings

    page = Path(__file__).resolve().parents[2] / "docs/reference/configuration-inference.rst"
    table = " ".join(page.read_text(encoding="utf-8").split())
    assert "* - ``inference.prefix-sharing`` - boolean - ``true``" in table
    default = RemoteServingRuntimeSettings(
        remote={"components": [{"url": "http://localhost:8000"}]}, artifact_format={"layout": "full"}
    )
    assert default.prefix_sharing is True
    for setting in (False, True):
        changed = dataclasses.replace(default, prefix_sharing=setting)
        assert changed.prefix_sharing is setting
        assert default.prefix_sharing is True


@pytest.mark.property
def test_every_omission_preserves_the_complete_remaining_rows_in_declaration_order(reference: ModuleType) -> None:
    fields = ("name", "retry_seconds", "workers", "delays")
    rows = [
        "   ``example.name`` : string : required",
        "       Name of the pool.",
        "",
        "   ``example.retry-seconds`` : number : unset",
        r"       Seconds between two attempts\_ of \*one\* call.",
        "",
        "   ``example.workers`` : integer : 2",
        "       Workers of the pool. Environment fallback: ``EXAMPLE_WORKERS``.",
        "",
        "   ``example.delays`` : list : [1.0]",
        "       Seconds before each attempt.",
        "",
    ]
    for mask in product((False, True), repeat=len(fields)):
        omitted = {name: "set by service" for name, skip in zip(fields, mask, strict=True) if skip}
        table = reference.Table(
            "example", ExampleSettings, undeclared={"delays": "Seconds before each attempt."}, omitted=omitted
        )
        expected = [line for i, name in enumerate(fields) if name not in omitted for line in rows[3 * i : 3 * (i + 1)]]
        assert reference.table_rows(table) == expected, omitted


@pytest.mark.property
def test_invalid_field_overrides_are_refused(reference: ModuleType) -> None:
    for kind in ("omitted", "undeclared"):
        table = reference.Table("example", ExampleSettings, **{kind: {"gone": "removed"}})
        with pytest.raises(reference.SettingsReferenceError, match="ExampleSettings has no field gone"):
            reference.table_rows(table)
    table = reference.Table("example", ExampleSettings, undeclared={"delays": ""})
    with pytest.raises(reference.SettingsReferenceError, match=r"example\.delays has no help text"):
        reference.table_rows(table)

    for field in ("name", "workers", "retry_seconds", "delays"):
        corrected = reference.Table(
            "example", ExampleSettings, omitted={field: "managed"}, undeclared={"delays": "Delay."}
        )
        lines = reference.table_rows(corrected)
        assert len(lines) == 9
        assert not any(f"``example.{field.replace('_', '-')}``" in row for row in lines)


@pytest.mark.integration
def test_an_unknown_omission_fails_both_documentation_commands_without_overwriting_the_page(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    page = tmp_path / reference.PAGE.name
    page.write_text("last good page", encoding="utf-8")
    monkeypatch.setattr(reference, "PAGE", page)
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    monkeypatch.setitem(reference.OMITTED_KEYS, "reef.gone", "removed")
    for options in ([], ["--write"]):
        monkeypatch.setattr(sys, "argv", ["check_settings_reference", *options])
        assert reference.main() == 1
        error = capsys.readouterr().err
        assert "OMITTED_KEYS names" in error and "reef.gone" in error
        assert page.read_text(encoding="utf-8") == "last good page"
