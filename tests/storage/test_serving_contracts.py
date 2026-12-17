"""The messages of the serving and inference-owner queues keep the JSON that the code stored before them."""

import hashlib
import json
from dataclasses import replace

import pytest

from reef.core.artifact_selection import ArtifactSelection
from reef.core.messages import EmptyMessage, MessageError
from reef.core.served_models import ScheduledStop, ServedArtifact, ServedBesideArtifact
from reef.core.work import inference
from reef.execution.workers import SERVICE_NAMES
from reef.protocol import artifact
from reef.protocol import inference as runtime
from reef.storage.coordination.served_models import (
    INFERENCE_OWNER_CONTRACT,
    INFERENCE_OWNER_QUEUE,
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVE_KIND_CONTRACT,
    SERVING_CONTRACT,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    STOP_SERVING_KIND_CONTRACT,
    WITHDRAWAL,
    ServeArtifactRequest,
    ServeArtifactResult,
    ServePayload,
    ServeRequest,
    ServeResult,
    StartupReport,
)
from reef.storage.coordination.work_queue import WorkItem

SERVED = ServedArtifact("artifact-1", "http://engine:8000", "math-v1")
SELECTION = ArtifactSelection({"weights": "artifact-1", "records": "records-1"})
OLDER = ServedBesideArtifact("weights", "artifact-0", ArtifactSelection({"weights": "artifact-0"}))
REQUEST = ServeRequest("artifact-1", SELECTION, ("artifact-1",), {"artifact-0": OLDER}, {"temperature": 0.6})
# The payload that ``ServedModelsPublisher.desired`` built by hand.
OLD_SERVE = {
    "artifact_id": "artifact-1",
    "selection": {"weights": "artifact-1", "records": "records-1"},
    "aliases": ["artifact-1"],
    "beside": {"artifact-0": {"selection": {"weights": "artifact-0"}, "component": "weights"}},
    "serving_config": {"temperature": 0.6},
}


def item(kind: str, payload: dict, *, result: dict | None = None, progress: tuple = ()) -> WorkItem:
    state = "queued" if result is None else "finished"
    ended_at = None if result is None else 2.0
    return WorkItem(
        SERVING_QUEUE, "i", "math", kind, payload, state=state, result=result, progress=progress, ended_at=ended_at
    )


@pytest.mark.unit
def test_a_serve_payload_keeps_the_json_of_a_request_a_redeploy_and_a_withdrawal() -> None:
    assert ServePayload(REQUEST).to_json() == OLD_SERVE
    redeploy = ServePayload(replace(REQUEST, redeploy=17))
    assert redeploy.to_json() == {**OLD_SERVE, "redeploy": 17} and redeploy.redeploy == 17
    # Recovery copies the payload without its redeploy number, as ``without_redeploy`` did.
    assert redeploy.without_redeploy().to_json() == OLD_SERVE
    assert WITHDRAWAL.to_json() == {} and WITHDRAWAL.without_redeploy() == WITHDRAWAL
    for payload in (ServePayload(REQUEST), redeploy, WITHDRAWAL):
        assert SERVE_KIND_CONTRACT.payload_of(item(SERVING_KIND, payload.to_json())) == payload
    # A request that stored no serving_config serves with the deployment's values.
    legacy = {key: value for key, value in OLD_SERVE.items() if key != "serving_config"}
    assert ServeRequest.from_json(legacy).serving_config == {}


@pytest.mark.unit
def test_serve_results_and_startup_reports_keep_their_json() -> None:
    routes = {"active": SERVED.to_json(), "artifact-1": SERVED.to_json()}
    assert ServeResult({"active": SERVED, "artifact-1": SERVED}).to_json() == routes
    assert ServeResult({}).to_json() == {}
    stored = {"startup": {"artifact_id": "a", "phase": "start", "detail": None, "estimate_seconds": 4.5, "at": 12.0}}
    finished = item(SERVING_KIND, OLD_SERVE, result=routes, progress=(stored,))
    assert SERVE_KIND_CONTRACT.result_of(finished) == ServeResult({"active": SERVED, "artifact-1": SERVED})
    assert SERVE_KIND_CONTRACT.progress_of(finished) == (StartupReport("a", "start", None, 4.5, 12.0),)
    assert StartupReport("a", "start", None, 4.5, 12.0).to_json() == stored


@pytest.mark.unit
def test_a_stop_and_a_candidate_keep_their_json() -> None:
    stop = ScheduledStop(SERVED, 30.0)
    old_stop = {"served": dict(SERVED.to_json()), "stop_after": 30.0}
    assert stop.to_json() == old_stop
    # The stop item's ID hashes the same JSON.
    assert hashlib.sha256(json.dumps(stop.to_json(), sort_keys=True).encode()).hexdigest() == (
        hashlib.sha256(json.dumps(old_stop, sort_keys=True).encode()).hexdigest()
    )
    assert STOP_SERVING_KIND_CONTRACT.payload_of(item(STOP_SERVING_KIND, old_stop)) == stop
    candidate = ServeArtifactRequest(SELECTION, "weights")
    old_candidate = {"selection": {"weights": "artifact-1", "records": "records-1"}, "component": "weights"}
    assert candidate.to_json() == old_candidate
    for fields in [{}, {"replicas": 2}]:
        pinned = ServeArtifactRequest(SELECTION, "weights", fields, "eval-1")
        assert ServeArtifactRequest.from_json(pinned.to_json()) == pinned
        assert pinned.to_json()["serving_config"] == fields
    finished = item(SERVE_ARTIFACT_KIND, old_candidate, result={"served": SERVED.to_json()})
    assert SERVE_ARTIFACT_KIND_CONTRACT.payload_of(finished) == candidate
    assert SERVE_ARTIFACT_KIND_CONTRACT.result_of(finished) == ServeArtifactResult(SERVED)
    assert ServeArtifactResult(None).to_json() == {"served": None}
    assert ServeArtifactResult.from_json({"served": None}) == ServeArtifactResult(None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("message", "stored", "error"),
    [
        (ServeRequest, {**OLD_SERVE, "artifact_id": ""}, "artifact_id must be a non-empty string"),
        (ServeRequest, {key: value for key, value in OLD_SERVE.items() if key != "aliases"}, "aliases must be"),
        (ServeRequest, {key: value for key, value in OLD_SERVE.items() if key != "beside"}, "beside must be"),
        (ServeRequest, {**OLD_SERVE, "selection": {"weights": 3}}, "selection must be an artifact selection"),
        (ServeRequest, {**OLD_SERVE, "beside": {"artifact-0": {"component": "weights"}}}, "selection must be"),
        (
            ServeRequest,
            {**OLD_SERVE, "beside": {"artifact-9": {"selection": {"weights": "artifact-0"}, "component": "weights"}}},
            "must occur in its selection",
        ),
        (ServeRequest, {**OLD_SERVE, "redeploy": "now"}, "redeploy must be an integer"),
        (ScheduledStop, {"served": SERVED.to_json(), "stop_after": True}, "stop_after must be a finite number"),
        (ScheduledStop, {"stop_after": 1.0}, "a served artifact is an object"),
        (ServeArtifactRequest, {"selection": {"weights": "a"}}, "component must be a non-empty string"),
        (ServeArtifactResult, {}, "served must be a served artifact or null"),
        (ServeResult, {"active": {"artifact_id": "a"}}, "a served artifact is an object"),
        (StartupReport, {"startup": {"artifact_id": "a", "phase": "idle", "at": 1.0}}, "phase must be one of"),
        (StartupReport, {"startup": {"artifact_id": "a", "phase": "load", "detail": 3, "at": 1}}, "detail must be"),
    ],
)
def test_a_malformed_stored_object_raises_a_message_error(message, stored, error) -> None:
    with pytest.raises(MessageError, match=error):
        message.from_json(stored)


@pytest.mark.unit
def test_the_contracts_name_each_kind_and_real_services() -> None:
    assert SERVING_CONTRACT.name == SERVING_QUEUE and INFERENCE_OWNER_CONTRACT.name == INFERENCE_OWNER_QUEUE
    for kind, contract in (
        (SERVING_KIND, SERVE_KIND_CONTRACT),
        (STOP_SERVING_KIND, STOP_SERVING_KIND_CONTRACT),
        (SERVE_ARTIFACT_KIND, SERVE_ARTIFACT_KIND_CONTRACT),
    ):
        assert SERVING_CONTRACT.work_kind(kind) is contract
    owner = INFERENCE_OWNER_CONTRACT.work_kind(INFERENCE_OWNER_QUEUE)
    assert owner.payload is EmptyMessage and owner.result is EmptyMessage
    for contract in (SERVING_CONTRACT, INFERENCE_OWNER_CONTRACT):
        assert set(contract.producers) | set(contract.consumers) <= set(SERVICE_NAMES)


@pytest.mark.unit
def test_serving_and_owner_imports_share_the_protocol_objects() -> None:
    assert ArtifactSelection is artifact.ArtifactSelection
    assert ScheduledStop is inference.ScheduledStop
    assert ServedArtifact is runtime.ServedArtifact
    assert ServedBesideArtifact is inference.ServedBesideArtifact
    assert SERVING_CONTRACT is inference.SERVING_CONTRACT
    assert INFERENCE_OWNER_CONTRACT is inference.INFERENCE_OWNER_CONTRACT
    assert ServePayload is inference.ServePayload
    assert StartupReport is inference.StartupReport
    assert WITHDRAWAL is inference.WITHDRAWAL
    assert inference.INFERENCE_OWNER_CONTRACT.work_kind("inference-owner").payload is EmptyMessage
