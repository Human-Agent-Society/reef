"""The recipe wire contracts can be used by an installed client without a worker or a database."""

import pytest

from reef.control.recipe.history import HistoryEntry, action_from_json, action_json
from reef.core.recipe_commands import (
    CommandReply,
    CommandStatus,
    CommandSubmission,
    DirectCommand,
    RecipeCommand,
    RecipeCommandResult,
    RecipeRevision,
    RecipeSnapshot,
)
from reef.core.work import commands
from reef.protocol.recipe import VERSION, Action, Await, Entry, JsonValue, RunRecipe, Step
from reef.storage.coordination import recipe_commands

pytestmark = pytest.mark.unit
DIGEST = "a" * 64
PAYLOAD = {
    "command": "run",
    "arguments": {"inputs": {"n": 1}},
    "component": "weights",
    "expected_version": 3,
    "expected_recipe_sha256": DIGEST,
}


def test_queue_and_legacy_imports_share_the_protocol_messages() -> None:
    assert recipe_commands.RECIPE_COMMAND_CONTRACT is commands.RECIPE_COMMAND_CONTRACT
    assert recipe_commands.RECIPE_COMMAND is commands.RECIPE_COMMAND
    assert recipe_commands.RecipeCommand is RecipeCommand
    assert recipe_commands.RecipeCommandResult is RecipeCommandResult
    assert commands.RECIPE_COMMAND_CONTRACT.work_kind("recipe_command").payload is RecipeCommand
    assert commands.RECIPE_COMMAND.result is RecipeCommandResult


def test_direct_commands_accept_the_legacy_defaults_and_share_the_applied_reply() -> None:
    command = DirectCommand.from_json({"command": "stop", "component": None})
    assert command == DirectCommand("stop")
    assert command.to_json() == {"command": "stop", "arguments": {}}
    assert DirectCommand.from_json(command.to_json()) == command
    reply = CommandReply("demo", {"procedure": {"done": True}})
    assert CommandReply.from_json(reply.to_json()) == reply
    assert RecipeCommandResult.applied(4, "demo", {"done": True}).result == reply.to_json()


@pytest.mark.parametrize("changes", [{"arguments": None}, {"expected_version": 3}, {"idempotency_key": "a"}])
def test_direct_commands_do_not_accept_null_arguments_or_queue_fields(changes: dict) -> None:
    with pytest.raises(ValueError):
        DirectCommand.from_json({"command": "stop", **changes})


def test_submission_keeps_admission_fields_out_of_the_queue_and_fingerprint() -> None:
    body = {**PAYLOAD, "idempotency_key": "client:1"}
    submission = CommandSubmission.from_json(body)
    assert submission.to_json() == body
    assert not submission.replay_only
    replay = CommandSubmission.from_json({**body, "replay_only": True})
    assert replay.to_json() == {**body, "replay_only": True}
    assert replay.payload.to_json() == submission.payload.to_json() == PAYLOAD
    with pytest.raises(ValueError, match="unknown recipe command fields"):
        RecipeCommand.from_json(body)


def test_snapshot_exposes_only_the_revision_and_staleness() -> None:
    published = {"version": 3, "updated_at": 12.25, "state": {"status": "running"}, "recipe_sha256": DIGEST}
    stored = {**published, "epoch": 3, "private": "internal"}
    revision = RecipeRevision.from_json(stored)
    assert revision.to_json() == published
    snapshot = RecipeSnapshot(revision, stale=True)
    assert snapshot.to_json() == {**published, "stale": True}
    assert RecipeSnapshot.from_json(snapshot.to_json()) == snapshot
    stored["state"]["status"] = "stopped"
    assert snapshot.revision.state == {"status": "running"}


@pytest.mark.parametrize(
    "change",
    [
        {"stale": 1},
        {"version": False},
        {"version": -1},
        {"updated_at": float("inf")},
        {"recipe_sha256": "A" * 64},
        {"state": []},
    ],
)
def test_snapshot_rejects_invalid_public_fields(change: dict) -> None:
    value = RecipeSnapshot(RecipeRevision(1, 5.0, {}, DIGEST), False).to_json()
    with pytest.raises(ValueError):
        RecipeSnapshot.from_json({**value, **change})


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "queued"},
        {"status": "processing"},
        {"status": "failed", "error": "Control could not complete the recipe command"},
        {"status": "applied", "version": 4, "result": {"scenario": "demo", "status": {"procedure": {}}}},
        {"status": "rejected", "version": 3, "error": "stale"},
    ],
)
def test_command_status_round_trip(reply: dict) -> None:
    body = {"command_id": "c1", **reply}
    response = CommandStatus.from_json(body)
    assert response.status == reply["status"]
    assert response.to_json() == body


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "queued", "arguments": {}},
        {"status": "processing", "lease": "private"},
        {"status": "failed", "error": "private exception"},
        {"status": "applied", "version": 4, "error": "rejected"},
        {"status": "rejected", "version": 3, "result": {"scenario": "demo", "status": {}}},
        {"status": "unknown"},
    ],
)
def test_command_status_rejects_contradictions_and_private_fields(reply: dict) -> None:
    with pytest.raises(ValueError):
        CommandStatus.from_json({"command_id": "c1", **reply})


@pytest.mark.parametrize("entry", [Entry("example:run"), Entry("example:Rounds.run", {"count": 2})])
def test_versioned_catalog_round_trip(entry: Entry) -> None:
    assert entry.to_json()["protocol"] == VERSION
    assert Entry.from_json(entry.to_json()) == entry


@pytest.mark.parametrize(
    "action,result",
    [
        (Step("train", {"sets": [{"name": "s"}]}), {"job_id": "j"}),
        (Await("next"), {"command": "finish", "arguments": {}}),
        (RunRecipe("child", {}), None),
        (RunRecipe("child", {}), ["one", 2]),
    ],
)
def test_history_round_trip(action: Action, result: JsonValue) -> None:
    entry = HistoryEntry(action, result)
    assert action_from_json(action_json(action)) == action
    assert HistoryEntry.from_json(entry.to_json()) == entry


@pytest.mark.parametrize(
    "action",
    [
        {"kind": "rollout", "request": {}},
        {"kind": "recipe.run", "request": {"name": "child", "inputs": {}}},
        {"kind": "recipe", "request": {"name": "child"}},
        {"kind": "command.wait", "request": {"reason": "next", "extra": True}},
        {"kind": "process", "request": []},
    ],
)
def test_replay_does_not_normalize_a_different_stored_action(action: dict) -> None:
    with pytest.raises(ValueError):
        action_from_json(action)
