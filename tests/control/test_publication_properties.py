"""Fault injection before a durable change and at a temporary admission refusal."""

import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.control.operations import harness_imports
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.core.errors import ScenarioCapacityFullError
from reef.core.http.errors import translate_error
from reef.core.work.harness import HARNESS_SYNC_KIND, HARNESS_SYNC_QUEUE
from reef.core.work.queue import DEFERRED_ATTEMPTS, WorkItem
from reef.execution.workers import ItemDeferredError
from reef.harness.tree.tree import TreePatch
from tests.support.harness_jobs import COMPONENT, PI_SEED, changed_rules, harness_jobs
from tests.support.harness_service import create_harness_scenario, harness_dispatcher, run_step


# Fixes: 94528fca0
@pytest.mark.property
@given(st.integers(0, 500), st.integers(1, 600))
def test_import_capacity_is_retryable_in_both_entry_points(count, delay):
    worker = harness_imports.HarnessSyncWorker(Mock(), Mock(), worker_id="w")
    item = WorkItem(
        HARNESS_SYNC_QUEUE,
        "job",
        "s",
        HARNESS_SYNC_KIND,
        {"files": {"rules.md": "text"}, "base_artifact_id": "a1"},
        attempt_count=count + 1,
        stopped_attempt_count=count,
        metadata={DEFERRED_ATTEMPTS: count},
    )
    error = ScenarioCapacityFullError("busy", retry_after_seconds=delay)
    with patch.object(harness_imports, "harness_import", side_effect=error), pytest.raises(ItemDeferredError):
        worker.run_item(item, Event())
    assert worker.deferral_seconds(item) == min(2**count, 30)
    response = translate_error(error)
    assert response.status == 503
    assert response.headers["Retry-After"] == str(delay)
    body = json.loads(response.text)["error"]
    assert body["retryable"] is True and body["code"] == "scenario_capacity_full"


# Fixes: e164d5058, 0f99f01d2
@pytest.mark.integration
@settings(max_examples=5, deadline=None)
@given(st.lists(st.sampled_from(["sync", "train_from"]), min_size=1, max_size=4))
def test_refused_writes_leave_no_change_before_a_successful_retry(attempts):
    """No combination of pre-append failures can change the live trainer or durable selection."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        marker = TreePatch(changed_rules("marker rules\n"))
        jobs, live = harness_jobs(root, lambda workspace, services: marker)
        with closing(harness_dispatcher(root, live, hold_local_cycles=True)) as dispatcher:
            scenario = create_harness_scenario(dispatcher, "demo")
            seed = scenario.artifact_status()[COMPONENT]["training_start"]
            run_step(scenario, jobs, "1")
            active = scenario.artifact_selection()
            history = scenario.store.history()
            state = deepcopy(scenario.trainer.state)
            snapshots = ScenarioArtifactFiles(
                name=scenario.name,
                store=scenario.store,
                repository=scenario.repository,
                components=scenario.components,
            )
            head = snapshots.head(COMPONENT)
            PI_SEED.apply(TreePatch(changed_rules("manual edit\n"))).write(root / "edit")

            def submit(action):
                if action == "sync":
                    dispatcher.artifacts.sync_artifact(
                        "demo",
                        Artifact.local(root / "edit"),
                        component=COMPONENT,
                        expected_selection=active,
                        metrics={},
                    )
                else:
                    dispatcher.artifacts.train_from("demo", seed)

            with patch.object(scenario.commits, "append", side_effect=OSError("write refused")):
                for action in attempts:
                    with pytest.raises(OSError, match="write refused"):
                        submit(action)
                    assert scenario.store.history() == history
                    assert scenario.artifact_selection() == active
                    assert scenario.trainer.state == state
                    assert snapshots.head(COMPONENT) == head
            submit(attempts[-1])
            rows = scenario.store.history()
            assert len(rows) == len(history) + 1 and rows[-1].operation == attempts[-1]
            assert snapshots.head(COMPONENT) != head
