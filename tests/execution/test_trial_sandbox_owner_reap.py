"""Unit tests for trial sandbox owner metadata and orphan reaping."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from reef.execution.sandbox.e2b.trial import (
    TRIAL_OWNER_METADATA_KEY,
    TRIAL_ROLE_METADATA_KEY,
    TRIAL_ROLE_METADATA_VALUE,
    TrialSandboxClient,
    reap_trial_sandboxes,
    trial_sandbox_metadata,
)
from reef.execution.sandbox.task_environment import TRIAL_OWNER_ENV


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
        self.stopping: threading.Barrier | None = None

    def list_by_owner(self, owner: str) -> list[Any]:
        return list(self.sandboxes)

    def kill(self, sandbox_id: str) -> bool:
        if self.stopping is not None:
            self.stopping.wait(timeout=10)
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
        TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE,
    }

    monkeypatch.setenv(TRIAL_OWNER_ENV, " eval-svc-1 ")
    assert trial_sandbox_metadata("env-a", "sess-1") == {
        "environment_name": "env-a",
        "session_id": "sess-1",
        TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE,
        TRIAL_OWNER_METADATA_KEY: "eval-svc-1",
    }

    assert trial_sandbox_metadata("env-a", "sess-1", owner="explicit") == {
        "environment_name": "env-a",
        "session_id": "sess-1",
        TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE,
        TRIAL_OWNER_METADATA_KEY: "explicit",
    }


def test_reap_trial_sandboxes_filters_owner_and_continues_after_error() -> None:
    empty_client = _FakeSandboxClient([])
    with pytest.raises(ValueError, match="non-empty"):
        reap_trial_sandboxes("   ", client=empty_client)

    trial_meta = {TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE, TRIAL_OWNER_METADATA_KEY: "svc-a"}
    client = _FakeSandboxClient(
        [
            SimpleNamespace(sandbox_id="sbx-1", metadata=trial_meta),
            SimpleNamespace(
                sandbox_id="sbx-program",
                metadata={TRIAL_ROLE_METADATA_KEY: "sandbox", TRIAL_OWNER_METADATA_KEY: "svc-a"},
            ),
            SimpleNamespace(
                sandbox_id="sbx-other",
                metadata={TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE, TRIAL_OWNER_METADATA_KEY: "svc-b"},
            ),
            SimpleNamespace(sandbox_id="sbx-2", metadata=trial_meta),
            SimpleNamespace(sandbox_id="sbx-missing", metadata=trial_meta),
            SimpleNamespace(sandbox_id="sbx-3", metadata=trial_meta),
        ],
        fail_ids={"sbx-2"},
        missing_ids={"sbx-missing"},
    )
    # The four stops of this owner's trials wait for each other: they run at the same time.
    client.stopping = threading.Barrier(4)
    stopped = reap_trial_sandboxes("svc-a", client=client)
    assert sorted(client.killed) == ["sbx-1", "sbx-3"]
    assert stopped == 2


def test_reap_trial_sandboxes_stops_what_it_found_when_a_later_page_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    e2b = pytest.importorskip("e2b")
    trial_meta = {TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE, TRIAL_OWNER_METADATA_KEY: "svc-a"}
    killed: list[str] = []

    class Pages:
        has_next, read = True, 0

        def next_items(self) -> list[SimpleNamespace]:
            self.read += 1
            if self.read == 2:
                raise RuntimeError("the second page failed")
            return [SimpleNamespace(sandbox_id="sbx-1", metadata=trial_meta)]

    monkeypatch.setattr(e2b.Sandbox, "list", staticmethod(lambda query=None, **options: Pages()))
    monkeypatch.setattr(e2b.Sandbox, "kill", staticmethod(lambda sandbox_id, **options: killed.append(sandbox_id)))
    with pytest.raises(RuntimeError, match="the second page failed"):
        reap_trial_sandboxes("svc-a")
    assert killed == ["sbx-1"]
