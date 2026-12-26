"""What Harbor writes for one trial of a round's task."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from harbor.models.task.id import LocalTaskId
from harbor.models.trial.config import TaskConfig as TrialTaskConfig
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import AgentInfo, ExceptionInfo, TrialResult
from harbor.models.verifier.result import VerifierResult


def trial_result(*, rewards=None, error=None, error_type="AgentTimeoutError") -> str:
    """A Harbor trial result as JSON, with ``rewards`` and an exception of the message ``error``."""
    exception = None
    if error is not None:
        exception = ExceptionInfo(
            exception_type=error_type,
            exception_message=error,
            exception_traceback="",
            occurred_at=datetime(2026, 12, 20, tzinfo=UTC),
        )
    return TrialResult(
        task_name="round",
        trial_name="trial",
        trial_uri="file:///trial",
        task_id=LocalTaskId(path=Path("/round")),
        task_checksum="0",
        config=TrialConfig(task=TrialTaskConfig(path=Path("/round"))),
        agent_info=AgentInfo(name="oracle", version="1"),
        verifier_result=None if rewards is None else VerifierResult(rewards=rewards),
        exception_info=exception,
    ).model_dump_json()
