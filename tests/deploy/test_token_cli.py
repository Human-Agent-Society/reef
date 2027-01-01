"""``reef token create``: a client token of one scenario, made without a call to Reef."""

from __future__ import annotations

import json
import time
from base64 import urlsafe_b64decode

import pytest

from reef.cli import main as cli_main
from reef.core.http.auth import ClientCredential, client_token_for


@pytest.fixture(autouse=True)
def no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REEF_TOKEN", raising=False)


def created(capsys: pytest.CaptureFixture[str], *options: str) -> tuple[str, str]:
    """The standard output and the standard error of ``reef token create demo`` with ``options``."""
    cli_main(["token", "create", "demo", *options])
    captured = capsys.readouterr()
    return captured.out, captured.err


@pytest.mark.property
def test_equivalent_durations_issue_the_same_scenario_token(capsys, monkeypatch) -> None:
    monkeypatch.setenv("REEF_TOKEN", "first")
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    for minutes in (1, 45, 60, 720, 1440, 30 * 1440):
        durations = [f"{minutes}m"]
        if minutes % 60 == 0:
            durations.append(f"{minutes // 60}h")
        if minutes % 1440 == 0:
            durations.append(f"{minutes // 1440}d")
        expires = 1000 + 60 * minutes
        for duration in durations:
            for secret, options in (("first", ()), ("second", ("--token", "second"))):
                output, note = created(capsys, "--expires-in", duration, *options)
                claims = output.split(".")[1]
                assert json.loads(urlsafe_b64decode(claims + "=" * (-len(claims) % 4))) == ["demo", expires]
                assert output == client_token_for(secret, ClientCredential("demo", expires)) + "\n"
                assert "'demo'" in note and "UTC" in note and "reef-client." not in note


@pytest.mark.property
def test_token_creation_checks_duration_boundaries_and_both_credential_sources(capsys, monkeypatch) -> None:
    monkeypatch.setattr(time, "time", lambda: 1000.0)

    def refused(reason, *options):
        with pytest.raises(SystemExit) as exited:
            created(capsys, *options)
        result = capsys.readouterr()
        assert exited.value.code == 2 and result.out == "" and reason in result.err
        assert "secret" not in result.err

    refused("needs the service token", "--expires-in", "30d")
    refused("--expires-in", "--token", "secret")
    for token in ("reef-client.a.b", "reef-round.a.b"):
        monkeypatch.setenv("REEF_TOKEN", token)
        refused("a service token must sign", "--expires-in", "30d")
        monkeypatch.setenv("REEF_TOKEN", "secret")
        refused("a service token must sign", "--expires-in", "30d", "--token", token)
    for unit, seconds in (("m", 60), ("h", 3600), ("d", 86400)):
        for amount in (1, 999999):
            output, _ = created(capsys, "--expires-in", f"{amount}{unit}")
            credential = ClientCredential("demo", 1000 + amount * seconds)
            assert output.strip() == client_token_for("secret", credential)
        for invalid in ("0", "01", "1.0", "1000000"):
            refused("is no duration", "--expires-in", invalid + unit)
    refused("is no duration", "--expires-in", "30")


@pytest.mark.property
def test_token_creation_preserves_valid_scenario_names_and_refuses_padding(capsys, monkeypatch) -> None:
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    for name in ("demo", "team/name", "two words", "計算"):
        cli_main(["token", "create", name, "--expires-in", "1d", "--token", "secret"])
        assert capsys.readouterr().out.strip() == client_token_for("secret", ClientCredential(name, 87400))
        for padding in (" ", "\t", "\n"):
            for invalid in (padding + name, name + padding):
                with pytest.raises(SystemExit) as exited:
                    cli_main(["token", "create", invalid, "--expires-in", "1d", "--token", "secret"])
                result = capsys.readouterr()
                assert exited.value.code == 2 and "names a scenario" in result.err and not result.out
