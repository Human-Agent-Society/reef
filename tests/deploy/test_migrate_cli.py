"""``reef migrate``: the recorded calls of an earlier Reef, converted with the configuration of the deployment."""

from __future__ import annotations

from contextlib import closing

import pytest

from reef.cli import main as cli_main
from reef.protocol.base import ReefError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from tests.support.conversations import calls
from tests.support.data_store import rewrite_as_version_14


def test_the_command_converts_the_data_store_of_the_deployment_once(tmp_path, capsys) -> None:
    records = tmp_path / "records"
    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        with closing(SQLiteDataStore(records / "data", files)) as store:
            store.create("acme", calls(1, 2))
            before = store.read_many("acme", ["coding/call-1", "coding/call-2"])
            rewrite_as_version_14(store)
        with pytest.raises(ReefError, match="run `reef migrate`"):
            SQLiteDataStore(records / "data", files)
        config = tmp_path / "stack.yaml"
        config.write_text("reef: {port: 0}\ninference: {upstream-url: 'http://127.0.0.1:9/v1'}\n")
        for _ in range(2):
            cli_main(["migrate", "-c", str(config), "--storage.agent-record-dir", str(records)])
            assert "The stored calls are in the format of this Reef" in capsys.readouterr().out
        with closing(SQLiteDataStore(records / "data", files)) as store:
            assert store.read_many("acme", ["coding/call-1", "coding/call-2"]) == before


def test_an_unknown_setting_is_an_error(capsys) -> None:
    with pytest.raises(SystemExit):
        cli_main(["migrate", "positional"])
    assert "positional" in capsys.readouterr().err


def test_an_empty_configuration_path_does_not_stand_for_the_default_store(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        cli_main(["migrate", "-c", "", "--provider", "ollama"])
    assert "--config" in capsys.readouterr().err and list(tmp_path.iterdir()) == []
