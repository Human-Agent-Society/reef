"""Which task rollouts training scores: ``training_rollout`` reads the outcome of the rollout's model calls."""

from __future__ import annotations

import json
import socket
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from reef.protocol.samples.generator import TaskRollout
from reef.train.task_rollouts import ChatEndpoint, HarborSettings, RolloutChat, RolloutSettings, training_rollout


def rollout(statuses: tuple[int, ...], answered: tuple[bool, ...]) -> TaskRollout:
    """A rollout with reward 1 and no error whose calls answered ``statuses``, each ``answered`` or not."""
    return TaskRollout(
        Path("t"),
        "t",
        "r",
        1.0,
        {"reward": 1.0},
        "",
        (),
        answered.count(False),
        (),
        None,
        model_call_statuses=statuses,
        model_calls_answered=answered,
    )


@pytest.mark.parametrize(
    ("statuses", "answered", "error"),
    [
        ((200, 200), (True, True), None),
        # A stream that failed before the last call does not end the rollout.
        ((200, 200), (False, True), None),
        ((200, 200), (True, False), "the final model call ended without a complete answer"),
        ((200, 503), (True, False), "the final model call returned HTTP 503"),
    ],
)
def test_a_rollout_whose_final_call_ended_without_a_complete_answer_has_no_training_reward(
    statuses: tuple[int, ...], answered: tuple[bool, ...], error: str | None
) -> None:
    trained = training_rollout(rollout(statuses, answered))
    if error is None:
        assert (trained.reward, trained.error) == (1.0, "")
    else:
        assert (trained.reward, trained.error, trained.rewards) == (None, error, {"reward": 1.0})


def test_a_rollout_needs_one_answered_value_for_each_status_and_answers_only_on_200() -> None:
    with pytest.raises(ValueError, match="one boolean answered value"):
        rollout((200, 200), (True,))
    with pytest.raises(ValueError, match="only a call with HTTP status 200"):
        rollout((503,), (True,))


@pytest.mark.parametrize("aborted_calls", [0, 1])
def test_a_rollout_with_an_aborted_call_has_no_training_reward(aborted_calls: int) -> None:
    # The aborted call was not the final call: the agent went on, and its last call answered.
    trained = training_rollout(replace(rollout((200, 200), (False, True)), aborted_calls=aborted_calls))

    if aborted_calls:
        assert (trained.reward, trained.error) == (None, "the model aborted a response")
    else:
        assert (trained.reward, trained.error) == (1.0, "")


def test_a_rollout_needs_a_count_of_aborted_calls_of_at_least_zero() -> None:
    with pytest.raises(ValueError, match="aborted model calls"):
        replace(rollout((), ()), aborted_calls=-1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "header_lines",
    [b"Content-Length: abc\r\n", b"Content-Length: -1\r\n"],
    ids=["non-numeric", "negative"],
)
def test_chat_endpoint_rejects_invalid_content_length_with_400(header_lines: bytes) -> None:
    class EchoChat(RolloutChat):
        """Stateless RolloutChat test double for header rejection tests.

        Has no fields or mutable state. ``answer`` ignores ``path`` and ``payload`` and always returns
        ``(200, {"ok": True})``.
        """

        def answer(self, path: str, payload):
            return 200, {"ok": True}

    with ChatEndpoint(EchoChat()) as endpoint:
        parsed = urlsplit(endpoint.url)
        with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 0), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + header_lines + b"\r\n{}")
            response = b""
            while chunk := sock.recv(4096):
                response += chunk
    status_line = response.split(b"\r\n", 1)[0]
    assert b" 400 " in status_line, f"unexpected response: {response!r}"
    assert json.loads(response.split(b"\r\n\r\n", 1)[1])["error"]["message"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fraction", "valid"),
    [
        (None, True),
        (0.5, True),
        (0, False),
        (1, False),
        (float("nan"), False),
        (float("inf"), False),
        (True, False),
    ],
)
def test_harbor_and_rollout_settings_validate_max_failed_fraction(fraction: object, valid: bool) -> None:
    if valid:
        assert HarborSettings(max_failed_fraction=fraction).max_failed_fraction == fraction  # type: ignore[arg-type]
        assert (
            RolloutSettings(rollouts_per_task=2, max_failed_fraction=fraction).max_failed_fraction == fraction  # type: ignore[arg-type]
        )
    else:
        with pytest.raises(ValueError, match="max_failed_fraction must be a number between 0 and 1"):
            HarborSettings(max_failed_fraction=fraction)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_failed_fraction must be a number between 0 and 1"):
            RolloutSettings(rollouts_per_task=2, max_failed_fraction=fraction)  # type: ignore[arg-type]
