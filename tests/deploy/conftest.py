"""The fixtures of the deployment tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest

from reef.config.loading import load_config
from reef.deploy import orchestrator
from reef.deploy.process import ProcessWorker


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the test without the ``REEF_*`` variables and ``RAY_ADDRESS`` of this process.

    Deployment resolution writes generated tokens into ``os.environ``. The fixture restores the whole environment
    after the test, so these tokens do not reach other tests. The variables are removed through ``monkeypatch``.
    Its undo then puts an inherited value back after a ``monkeypatch.setenv`` of the test removes it.
    """
    with patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("REEF_") or key == "RAY_ADDRESS"]:
            monkeypatch.delenv(key)
        yield


@pytest.fixture
def captured_stack(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What ``reef serve`` gives the stack that it starts. A stand-in stack fills the dictionary and starts nothing.

    ``config`` is the configuration file that the child processes read, and ``path`` its path. ``parent`` is the
    configuration of the launcher, ``processes`` the processes and ``run_dir`` the absolute run directory.
    ``started`` and ``stopped`` are set by the calls of the launcher.
    """
    captured: dict[str, Any] = {}

    class Stack:
        exit_code = 0

        def __init__(self, config, processes, run_dir, ready_timeout_default, config_path, source_root=None):
            worker = ProcessWorker(config, processes, run_dir / "reef", ready_timeout_default, config_path)
            worker.prepare(config)
            captured.update(
                parent=config,
                config=load_config(worker.config_path),
                path=worker.config_path,
                processes=processes,
                run_dir=run_dir.resolve(),
            )
            # The file can hold keys and tokens.
            assert worker.config_path.stat().st_mode & 0o077 == 0

        def start(self):
            captured["started"] = True

        def block(self):
            pass

        def shutdown(self):
            captured["stopped"] = True

    monkeypatch.setattr(orchestrator, "_Stack", Stack)
    return captured
