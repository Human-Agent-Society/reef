"""The messages of the ``harness_sync`` queue keep the JSON that the code stored before them."""

from __future__ import annotations

from itertools import permutations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from reef.control.operations.harness_imports import import_answer
from reef.core.errors import ScenarioNotFoundError
from reef.core.work.harness import (
    HARNESS_SYNC_CONTRACT,
    HARNESS_SYNC_KIND,
    HarnessImportAnswer,
    HarnessSyncRequest,
    HarnessSyncResult,
    ImportRefusal,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import MessageError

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


@pytest.mark.property
def test_queued_sync_preserves_the_whole_body_and_distinguishes_absent_fields() -> None:
    from itertools import product

    ids = set()
    contract = HARNESS_SYNC_CONTRACT.work_kind(HARNESS_SYNC_KIND)
    for files, base, extras in product(
        ({}, {"rules.md": "hi"}),
        ({}, {"base_artifact_id": None}, {"base_artifact_id": "a1"}),
        ({}, {"discard": True, "client": {"version": "1"}}),
    ):
        body = {"files": files, **base, **extras}
        request = HarnessSyncRequest.from_json(body)
        item_id = request.base_id("agent")
        assert item_id not in ids
        ids.add(item_id)
        item = WorkItem("harness_sync", item_id, "agent", HARNESS_SYNC_KIND, body)
        restored = contract.payload_of(item)
        assert restored == request and restored.to_json() == body
        assert restored.base_artifact_id == body.get("base_artifact_id")
        assert HarnessSyncRequest.from_json(restored.to_json()).base_id("agent") == item_id


@pytest.mark.integration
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
    item = WorkItem("harness_sync", "harness_sync:x", "agent", HARNESS_SYNC_KIND, body)
    with pytest.raises(MessageError, match=message):
        HARNESS_SYNC_CONTRACT.work_kind(HARNESS_SYNC_KIND).payload_of(item)


@pytest.mark.integration
def test_a_sync_result_is_an_answer_or_a_refusal_as_the_worker_stored_it() -> None:
    answer = HarnessImportAnswer.from_json(ANSWER)
    assert answer == HarnessImportAnswer("a1", False, ("rules.md",), ("", "notes.txt"), "a2", True)
    assert HarnessSyncResult(answer).to_json() == {"answer": ANSWER}
    refused = {"refused": {"kind": "conflict", "message": "both changed rules.md"}}
    assert HarnessSyncResult(ImportRefusal("conflict", "both changed rules.md")).to_json() == refused
    for stored in ({"answer": ANSWER}, refused):
        result = HarnessSyncResult.from_json(stored)
        assert result.to_json() == stored
        assert HARNESS_SYNC_CONTRACT.work_kind(HARNESS_SYNC_KIND).result_of(final(stored)) == result
    with pytest.raises(MessageError, match="kind must be one of"):
        HarnessSyncResult.from_json({"refused": {"kind": "busy", "message": ""}})
    with pytest.raises(MessageError, match="answer must be a JSON object"):
        HarnessSyncResult.from_json({})


@pytest.mark.property
@given(st.lists(st.text(min_size=1, max_size=30), max_size=5), st.text(max_size=50), st.booleans())
@example(["rules.md"], "no", False)
@example(["rules.md"], "bad files", True)
def test_import_outcome_preserves_paths_and_the_exact_reason_for_each_refusal(paths, message, merged):
    answer = {**ANSWER, "files": paths, "merged": merged}
    assert import_answer(final({"answer": answer})).to_json() == answer
    for kind, error in (
        ("conflict", ArtifactConflictError),
        ("scenario_not_found", ScenarioNotFoundError),
        ("not_found", ArtifactNotFoundError),
        ("invalid", ValueError),
    ):
        refused = HarnessSyncResult(ImportRefusal(kind, message)).to_json()
        with pytest.raises(error) as caught:
            import_answer(final(refused))
        assert type(caught.value) is error and str(caught.value) == message
        with pytest.raises(error):
            import_answer(final({**refused, "answer": answer}))
    with pytest.raises(ArtifactError, match="control could not commit the import"):
        import_answer(final(None))
    with pytest.raises(ArtifactError, match="control's import result holds no answer"):
        import_answer(final({}))


@pytest.mark.property
def test_harness_sync_preserves_the_sync_id() -> None:
    body = {"files": {"rules.md": "café\n", "agent.py": "hi"}, "base_artifact_id": None, "version": 1}
    request = HarnessSyncRequest.from_json(body)
    assert request.base_id("agent") == "harness_sync:e1ee740c6223d55e027a2da06086a9213a85c55e2247014700512f73173152f9"
    for keys in permutations(body):
        reordered = HarnessSyncRequest.from_json({key: body[key] for key in keys})
        assert reordered.base_id("agent") == request.base_id("agent")
    assert request.base_id("other") != request.base_id("agent")
    assert HarnessSyncRequest(request.files).base_id("agent") != request.base_id("agent")


@pytest.mark.property
def test_a_stored_refusal_takes_precedence_over_an_answer() -> None:
    refusal = ImportRefusal("invalid", "bad files")
    for answer in (ANSWER, None, {}):
        stored = {"answer": answer, "refused": refusal.to_json()}
        assert HarnessSyncResult.from_json(stored).outcome == refusal
        with pytest.raises(ValueError, match="bad files"):
            import_answer(final(stored))


@pytest.mark.property
def test_direct_sync_messages_must_be_readable() -> None:
    for non_text in (None, False, 3, [], {}):
        with pytest.raises(MessageError, match="files must map"):
            HarnessSyncRequest({"rules.md": non_text})
        with pytest.raises(MessageError, match="message must be a string"):
            ImportRefusal("invalid", non_text)
        with pytest.raises(MessageError, match="answer or a refusal"):
            HarnessSyncResult(non_text)
    with pytest.raises(MessageError, match="artifact_id must be"):
        HarnessImportAnswer("a1", False, (), (), "", True)
