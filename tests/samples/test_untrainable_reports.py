"""A stored report that cannot train does not stop the reports after it: the trainer reads past it, and a job starts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.polling import wait_until
from tests.support.recipe_files import SDFT_MOUNT, SFT_MOUNT, mounted_recipe
from tests.support.records import inference, report
from tests.support.runtime_stubs import RecordedJob, StubInferenceRuntime, live_objects
from tests.support.serving import wait_for_serving
from tests.support.stale_samples import trained_calls
from tests.support.trajectory_uploads import UploadComponent
from tests.support.upload_recipes import dispatcher_for

from reef.artifact.backend import DefaultStart

REPLY = {"choices": [{"message": {"role": "assistant", "content": "It is 4."}, "finish_reason": "stop"}]}


@pytest.mark.integration
@pytest.mark.parametrize("mount", [SDFT_MOUNT, SFT_MOUNT], ids=["sdft", "sft"])
def test_a_job_starts_after_a_stored_report_without_a_demonstration(
    tmp_path: Path, mount: Mapping[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    jobs: list[RecordedJob] = []
    recipe = mounted_recipe(mount, {"pipeline": {"jobs": {"config": {"job_samples": 2}}}})
    live = live_objects(UploadComponent(jobs, DefaultStart()), StubInferenceRuntime())
    dispatcher = dispatcher_for(tmp_path, recipe, live=live)
    try:
        dispatcher.lifecycle.create_scenario("s")
        wait_for_serving(dispatcher, "s")
        version = dispatcher.lifecycle.registry.require("s").serving_artifact_id()
        for name, metadata in (("bad", {}), ("good0", {"teacher_context": "4"}), ("good1", {"teacher_context": "5"})):
            messages = [{"role": "user", "content": f"Question {name}?"}]
            called = inference(f"i-{name}", scenario="s", messages=messages, response=REPLY)
            dispatcher.records.accept_record(replace(called, artifact_id=version))
            dispatcher.records.accept_record(report(f"r-{name}", f"i-{name}", scenario="s", metadata=metadata))
        wait_until(lambda: bool(jobs), timeout_seconds=20)
        assert trained_calls(jobs[0]) == ["i-good0", "i-good1"]
    finally:
        dispatcher.close()
    assert "report r-bad does not train" in caplog.text
