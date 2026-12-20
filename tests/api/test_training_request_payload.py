"""Training admission and queued requests share the same payload contract."""

from dataclasses import replace

import pytest

from reef.core import training_request as requests
from reef.core.messages import Message
from reef.core.training_request import TrainingRequest
from reef.core.work import training_requests as work_requests
from reef.core.work.queue import WorkItem
from reef.protocol.base import MessageError
from reef.protocol.training import TrainingSource
from reef.protocol.training import requests as learning
from reef.protocol.training.job_data import JobData


def test_request_normalization_preserves_text_and_cleans_optional_fields() -> None:
    payload = {
        "text": "  Improve the harness\n",
        "session": "session-1",
        "artifact_id": "artifact-1",
        "id": "untrusted-id",
        "requires": [{"name": "TOKEN", "kind": "env", "prompt": "  Set the token  ", "extra": True}],
        "client": {
            "platform": "  darwin  ",
            "release": "not; a snapshot",
            "commands": {"git": True, "node": False, "bad name": True, "python3": "yes"},
            "hostname": "not requested",
        },
    }
    expected = {
        "text": "  Improve the harness\n",
        "session": "session-1",
        "artifact_id": "artifact-1",
        "requires": [{"name": "TOKEN", "kind": "env", "prompt": "Set the token"}],
        "client": {"platform": "darwin", "commands": {"git": True, "node": False}},
    }
    request = TrainingRequest.from_json(payload, request_id="record-1")
    assert request.id == "record-1"
    assert request.to_json() == expected
    assert TrainingRequest.from_json(payload).id == ""
    assert replace(request, id="record-2").to_json() == expected
    assert TrainingRequest.from_json(request.to_json(), request_id=request.id) == request
    assert payload["requires"][0]["prompt"] == "  Set the token  "


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("text", None, "text must be a string"),
        ("text", " \n ", "text must be a non-empty string"),
        ("text", "x" * 4001, "text must not exceed 4000 characters"),
        ("session", None, "session must be a string"),
        ("artifact_id", 1, "artifact_id must be a string"),
        ("requires", "TOKEN", "requires must be a list"),
        ("samples", [], "samples must be a non-empty list"),
        ("train_from", "", "train_from must be a non-empty artifact ID"),
    ],
)
def test_admission_and_queued_requests_reject_invalid_fields(field: str, value: object, message: str) -> None:
    payload = {"text": "Improve the harness", "session": "s", "artifact_id": "r", field: value}
    with pytest.raises(MessageError, match=message):
        TrainingRequest.from_json(payload)


@pytest.mark.parametrize("client", [None, "darwin", {}, {"commands": {"bad name": True}}])
def test_absent_requirements_and_invalid_client_keep_the_existing_wire_shape(client: object) -> None:
    payload = {"text": "x" * 4000, "session": "", "artifact_id": "", "requires": None, "client": client}
    expected = {"text": "x" * 4000, "session": "", "artifact_id": "", "requires": []}
    assert TrainingRequest.from_json(payload).to_json() == expected


@pytest.mark.parametrize("field", ["text", "session", "artifact_id"])
def test_required_fields_cannot_be_omitted(field: str) -> None:
    payload = {"text": "Improve the harness", "session": "s", "artifact_id": "r"}
    payload.pop(field)
    with pytest.raises(MessageError, match=f"{field} must be a string"):
        TrainingRequest.from_json(payload)


def test_client_command_report_is_bounded() -> None:
    commands = {f"tool-{index}": True for index in range(65)}
    request = TrainingRequest.from_json(
        {"text": "Improve the harness", "session": "s", "artifact_id": "r", "client": {"commands": commands}}
    )
    assert request.to_json()["client"] == {"commands": {f"tool-{index}": True for index in range(64)}}


def test_a_request_carries_json_job_parameters_and_omits_empty_ones() -> None:
    base = {"text": "train", "session": "s", "artifact_id": "r"}
    parameters = {"objective": "provided:Objective", "learning_rate": 1e-5}
    request = TrainingRequest.from_json({**base, "parameters": parameters}, request_id="train-1")
    assert request.parameters == parameters
    assert TrainingRequest.from_json(request.to_json()) == replace(request, id="")
    assert "parameters" not in TrainingRequest.from_json({**base, "parameters": {}}).to_json()
    for bad, message in (
        (["learning_rate"], "a JSON object"),
        ({1: "x"}, "a JSON object"),
        ({"learning_rate": float("nan")}, "must be JSON"),
        ({"text": "x" * 20000}, "must not exceed"),
    ):
        with pytest.raises(MessageError, match=message):
            TrainingRequest.from_json({**base, "parameters": bad})


def test_legacy_identity_is_normalized_to_artifact_id():
    payload = {"text": "Train", "session": "s", "artifact_id": "legacy"}
    assert TrainingRequest.from_json(payload).to_json() == {
        "text": "Train",
        "session": "s",
        "artifact_id": "legacy",
        "requires": [],
    }
    assert TrainingRequest.from_json({**payload, "artifact_id": "selected"}).artifact_id == "selected"


@pytest.mark.unit
def test_queue_restores_the_envelope_id_and_lists_counts_without_private_sample_ids() -> None:
    payload = {
        "text": "train",
        "artifact_id": "a1",
        "session": "private",
        "samples": ["x", "y"],
        "sources": [
            {"kind": "set", "name": "both", "positions": [0, 1]},
            {"kind": "set", "name": "first", "positions": [0]},
        ],
    }
    with pytest.raises(MessageError, match="select training data with sets"):
        requests.TrainingRequest.from_command(payload)
    request = requests.TrainingRequest.from_json(payload, request_id="r1")
    work = work_requests.request_work("demo", request)
    assert (work.queue, work.kind, work.scenario, work.serial_key) == (
        "training_requests",
        "training_request:demo",
        "demo",
        "demo",
    )
    assert work.payload == {**payload, "requires": []}
    item = WorkItem(work.queue, work.id, work.scenario, work.kind, {**work.payload, "id": "ignored"})
    assert work_requests.request_of(item) == request
    assert requests.request_parameter(request) == {
        "id": "r1",
        "text": "train",
        "artifact_id": "a1",
        "session": "private",
        "requires": [],
    }
    assert work_requests.request_json(item) == {
        "id": "r1",
        "text": "train",
        "sample_count": 2,
        "sources": [{"kind": "set", "name": "both", "count": 2}, {"kind": "set", "name": "first", "count": 1}],
        "train_from": None,
        "created_at": "1970-01-01T00:00:00+00:00",
        "state": "queued",
        "error": None,
    }


@pytest.mark.unit
def test_a_consumed_request_keeps_the_reason_for_its_failure() -> None:
    item = WorkItem(
        "training_requests",
        "r1",
        "demo",
        "training_request:demo",
        {"text": "train", "artifact_id": "", "session": ""},
        state="finished",
        result={"consumed": True},
        ended_at=2,
    )
    assert work_requests.request_json(item)["state"] == "consumed"
    failed = replace(item, metadata={"failure": "cancelled by request"})
    summary = work_requests.request_json(failed)
    assert (summary["state"], summary["error"]) == ("failed", "cancelled by request")
    assert work_requests.RequestCancel(True, None).to_json("demo", "r1") == {
        "scenario": "demo",
        "request_id": "r1",
        "queued": True,
        "job": None,
    }


def test_direct_construction_and_replacement_keep_requests_readable() -> None:
    with pytest.raises(MessageError, match="text must be a non-empty string"):
        TrainingRequest(" ", "", "")
    request = TrainingRequest("fit", "", "", samples=("a",), client={"platform": " linux "})
    assert request == TrainingRequest.from_json(request.to_json())
    with pytest.raises(MessageError, match="isolated training requires train_from"):
        replace(request, isolated=True)
    with pytest.raises(MessageError, match="distinct non-empty sample IDs"):
        replace(request, samples=("a", "a"))
    with pytest.raises(MessageError, match="parameters must be JSON"):
        replace(request, parameters={"rate": float("nan")})
    with pytest.raises(MessageError, match="requires"):
        replace(request, requires=({"name": "bad name", "kind": "binary"},))
    selected = replace(request, sources=((TrainingSource("set", "train"), (0,)),))
    assert selected == TrainingRequest.from_json(selected.to_json())
    with pytest.raises(MessageError, match="sources must cover all samples"):
        replace(selected, samples=("a", "b"))


def test_client_context_cannot_silently_become_job_parameters() -> None:
    # Older service callers could pass the client report immediately after requires.
    with pytest.raises(TypeError):
        TrainingRequest("fit", "s", "a", "r", (), {"platform": "linux"})
    request = TrainingRequest("fit", "s", "a", "r", (), client={"platform": "linux"})
    assert request.parameters == {}
    assert request.client == {"platform": "linux"}


def test_a_learning_request_has_no_queue_or_selection_fields() -> None:
    body = {"text": "more tests", "session": "s", "artifact_id": "a", "parameters": {"epochs": 2}}
    request = learning.TrainingRequest.from_json(body, request_id="one")
    assert not isinstance(request, Message)
    assert set(request.to_json()) == {*body, "requires"}
    data = JobData("example", request=request)
    assert JobData.from_dict(data.to_dict()) == data

    resolved = TrainingRequest.from_json(
        {**body, "samples": ["a", "b"], "client": {"platform": "linux"}}, request_id="one"
    )
    assert isinstance(resolved, learning.TrainingRequest)
    assert isinstance(resolved, Message)
    assert resolved.samples == ("a", "b")
    assert resolved.client == {"platform": "linux"}
    assert resolved.to_json() == {**request.to_json(), "samples": ["a", "b"], "client": {"platform": "linux"}}
    assert (
        work_requests.request_of(
            WorkItem(
                work_requests.TRAINING_REQUESTS_QUEUE,
                "one",
                "s",
                work_requests.training_request_kind("s"),
                resolved.to_json(),
            )
        )
        == resolved
    )
