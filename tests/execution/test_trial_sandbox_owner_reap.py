"""Unit tests for trial sandbox owner metadata and orphan reaping."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from reef.execution.sandbox.e2b.trial import (
    TRIAL_OWNER_ENV,
    TRIAL_OWNER_METADATA_KEY,
    TrialSandboxClient,
    reap_trial_sandboxes,
    trial_sandbox_metadata,
)


class _FakeSandboxClient(TrialSandboxClient):
    def __init__(
        self,
        sandboxes: list[Any],
        *,
        fail_ids: set[str] = frozenset(),
        missing_ids: set[str] = frozenset(),
    ) -> None:
        self.sandboxes = sandboxes
        self.fail_ids = fail_ids
        self.missing_ids = missing_ids
        self.killed: list[str] = []

    def list_by_owner(self, owner: str) -> list[Any]:
        return list(self.sandboxes)

    def kill(self, sandbox_id: str) -> bool:
        if sandbox_id in self.fail_ids:
            raise RuntimeError("transient error")
        if sandbox_id in self.missing_ids:
            return False
        self.killed.append(sandbox_id)
        return True


def test_trial_sandbox_metadata_attaches_owner_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TRIAL_OWNER_ENV, raising=False)
    assert trial_sandbox_metadata("env-a", "sess-1") == {
        "environment_name": "env-a",
        "session_id": "sess-1",
    }

    monkeypatch.setenv(TRIAL_OWNER_ENV, " eval-svc-1 ")
    assert trial_sandbox_metadata("env-a", "sess-1") == {
        "environment_name": "env-a",
        "session_id": "sess-1",
        TRIAL_OWNER_METADATA_KEY: "eval-svc-1",
    }

    assert trial_sandbox_metadata("env-a", "sess-1", owner="explicit") == {
        "environment_name": "env-a",
        "session_id": "sess-1",
        TRIAL_OWNER_METADATA_KEY: "explicit",
    }


def test_reap_trial_sandboxes_filters_owner_and_continues_after_error() -> None:
    empty_client = _FakeSandboxClient([])
    with pytest.raises(ValueError, match="non-empty"):
        reap_trial_sandboxes("   ", client=empty_client)

    client = _FakeSandboxClient(
        [
            SimpleNamespace(sandbox_id="sbx-1", metadata={TRIAL_OWNER_METADATA_KEY: "svc-a"}),
            SimpleNamespace(sandbox_id="sbx-other", metadata={TRIAL_OWNER_METADATA_KEY: "svc-b"}),
            SimpleNamespace(sandbox_id="sbx-2", metadata={TRIAL_OWNER_METADATA_KEY: "svc-a"}),
            SimpleNamespace(sandbox_id="sbx-missing", metadata={TRIAL_OWNER_METADATA_KEY: "svc-a"}),
            SimpleNamespace(sandbox_id="sbx-3", metadata={TRIAL_OWNER_METADATA_KEY: "svc-a"}),
        ],
        fail_ids={"sbx-2"},
        missing_ids={"sbx-missing"},
    )
    stopped = reap_trial_sandboxes("svc-a", client=client)
    assert client.killed == ["sbx-1", "sbx-3"]
    assert stopped == 2
