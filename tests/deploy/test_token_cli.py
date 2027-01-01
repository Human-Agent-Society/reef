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


@pytest.mark.integration
@pytest.mark.parametrize(("duration", "seconds"), [("45m", 2700), ("12h", 43200), ("30d", 2592000)])
def test_create_prints_a_token_that_the_service_token_signs(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, duration: str, seconds: int
) -> None:
    monkeypatch.setenv("REEF_TOKEN", "secret")
    before = int(time.time())
    output, note = created(capsys, "--expires-in", duration)
    claims = output.split(".")[1]
    scenario, expires_at = json.loads(urlsafe_b64decode(claims + "=" * (-len(claims) % 4)))
    assert scenario == "demo" and before + seconds <= expires_at <= time.time() + seconds
    # Only the token goes to standard output, so a script can keep it in a variable.
    assert output == client_token_for("secret", ClientCredential("demo", expires_at)) + "\n"
    assert "'demo'" in note and "UTC" in note and "reef-client." not in note


@pytest.mark.integration
def test_the_option_replaces_the_token_of_the_environment(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REEF_TOKEN", "first")
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    output, _ = created(capsys, "--expires-in", "1m", "--token", "second")
    assert output.strip() == client_token_for("second", ClientCredential("demo", 1060))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--expires-in", "30d"], "needs the service token"),
        (["--expires-in", "30d", "--token", "reef-client.a.b"], "a service token must sign"),
        (["--expires-in", "30d", "--token", "reef-round.a.b"], "a service token must sign"),
        (["--token", "secret"], "--expires-in"),
        (["--token", "secret", "--expires-in", "0d"], "is no duration"),
        (["--token", "secret", "--expires-in", "30"], "is no duration"),
        (["--token", "secret", "--expires-in", "1000000d"], "is no duration"),
    ],
)
def test_create_refuses_a_missing_service_token_or_duration(
    capsys: pytest.CaptureFixture[str], options: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as exited:
        created(capsys, *options)
    captured = capsys.readouterr()
    assert exited.value.code == 2 and captured.out == "" and message in captured.err


@pytest.mark.integration
def test_create_refuses_a_name_that_no_scenario_has(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        cli_main(["token", "create", " demo", "--expires-in", "1d", "--token", "secret"])
    assert exited.value.code == 2 and "names a scenario" in capsys.readouterr().err
