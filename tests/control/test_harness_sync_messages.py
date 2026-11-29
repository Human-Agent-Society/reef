"""The messages of the ``harness_sync`` queue keep the JSON that the code stored before them."""

from __future__ import annotations

import pytest

from reef.artifact.artifact import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from reef.control.operations.harness import HarnessImportAnswer
from reef.control.operations.harness_imports import (
    HARNESS_SYNC_CONTRACT,
    HARNESS_SYNC_KIND,
    HarnessSyncRequest,
    HarnessSyncResult,
    ImportRefusal,
    import_answer,
)
from reef.core.messages import MessageError
from reef.storage.coordination.work_queue import WorkItem

ANSWER = {
    "parent_artifact_id": "a1",
    "merged": False,
    "files": ["rules.md"],
    "ignored": ["", "notes.txt"],
    "artifact_id": "a2",
    "changed": True,
}


def final(result: dict | None) -> WorkItem:
    """A final ``harness_sync`` item: finished with ``result``, or failed when it is None."""
    if result is None:
        return WorkItem("harness_sync", "s:1", "agent", HARNESS_SYNC_KIND, {}, state="failed", ended_at=1.0, error="x")
    return WorkItem(
        "harness_sync", "s:1", "agent", HARNESS_SYNC_KIND, {}, state="finished", ended_at=1.0, result=result
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        {"files": {"rules.md": "hi"}, "base_artifact_id": "a1"},
        {"files": {}},
        {"files": {"rules.md": "hi"}, "base_artifact_id": None},
        {"files": {"rules.md": "hi"}, "base_artifact_id": "a1", "discard": True, "client": {"version": "1"}},
    ],
)
def test_a_sync_request_keeps_the_whole_body_so_the_item_id_does_not_change(body: dict) -> None:
    request = HarnessSyncRequest.from_json(body)
    # The old producer stored ``dict(body)``, and the item ID hashes it.
    assert request.to_json() == body
    assert HarnessSyncRequest.from_json(request.to_json()) == request
    item = WorkItem("harness_sync", "harness_sync:x", "agent", HARNESS_SYNC_KIND, body)
    assert HARNESS_SYNC_CONTRACT.work_kind(HARNESS_SYNC_KIND).payload_of(item) == request
    assert request.base_artifact_id == body.get("base_artifact_id")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({}, "files must map each path"),
        ({"files": ["rules.md"]}, "files must map each path"),
        ({"files": {"rules.md": 5}}, "files must map each path"),
        ({"files": {}, "base_artifact_id": 5}, "artifact_id must be a non-empty string"),
        ({"files": {}, "base_artifact_id": ""}, "artifact_id must be a non-empty string"),
    ],
)
def test_a_malformed_sync_request_is_refused_with_the_old_error(body: dict, message: str) -> None:
    with pytest.raises(MessageError, match=message):
        HarnessSyncRequest.from_json(body)


@pytest.mark.unit
def test_a_sync_result_is_an_answer_or_a_refusal_as_the_worker_stored_it() -> None:
    answer = HarnessImportAnswer.from_json(ANSWER)
    assert answer == HarnessImportAnswer("a2", "a1", True, False, ("rules.md",), ("", "notes.txt"))
    assert HarnessSyncResult(answer).to_json() == {"answer": ANSWER}
    refused = {"refused": {"kind": "conflict", "message": "both changed rules.md"}}
    assert HarnessSyncResult(ImportRefusal("conflict", "both changed rules.md")).to_json() == refused
    for stored in ({"answer": ANSWER}, refused):
        assert HarnessSyncResult.from_json(stored).to_json() == stored
    with pytest.raises(MessageError, match="kind is one of"):
        HarnessSyncResult.from_json({"refused": {"kind": "busy", "message": ""}})
    with pytest.raises(MessageError, match="answer must be a JSON object"):
        HarnessSyncResult.from_json({})


@pytest.mark.unit
def test_import_answer_gives_the_answer_or_raises_the_error_of_the_refusal() -> None:
    assert import_answer(final({"answer": ANSWER})).to_json() == ANSWER
    for kind, error in (("conflict", ArtifactConflictError), ("not_found", ArtifactNotFoundError)):
        with pytest.raises(error, match="no"):
            import_answer(final({"refused": {"kind": kind, "message": "no"}}))
    with pytest.raises(ValueError, match="bad files"):
        import_answer(final({"refused": {"kind": "invalid", "message": "bad files"}}))
    with pytest.raises(ArtifactError, match="control could not commit the import"):
        import_answer(final(None))
    with pytest.raises(ArtifactError, match="control's import result holds no answer"):
        import_answer(final({}))
