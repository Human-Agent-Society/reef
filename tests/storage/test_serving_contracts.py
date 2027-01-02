"""The messages of the serving and inference-owner queues keep the JSON that the code stored before them."""

import hashlib
import json
from contextlib import closing
from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.artifact_selection import ArtifactSelection
from reef.core.messages import EmptyMessage
from reef.core.serving import ServedArtifact
from reef.core.work.catalog import QUEUES, queue_index
from reef.core.work.inference import (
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
    ScheduledStop,
    ServeArtifactRequest,
    ServeArtifactResult,
    ServedBesideArtifact,
    ServePayload,
    ServeRequest,
    ServeResult,
    StartupReport,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.execution.workers import SERVICE_NAMES
from reef.protocol.base import JsonValue, MessageError
from tests.support.coordination import memory_coordination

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


@pytest.mark.integration
def test_a_serve_payload_keeps_the_json_of_a_request_a_redeploy_and_a_withdrawal() -> None:
    assert ServePayload(REQUEST).to_json() == OLD_SERVE
    for number in (1, 17, 2**32):
        for aliases in ((), ("artifact-1",), ("one", "two")):
            request = replace(REQUEST, aliases=aliases)
            redeploy = ServePayload(replace(request, redeploy=number))
            expected = {**OLD_SERVE, "aliases": list(aliases)}
            assert redeploy.to_json() == {**expected, "redeploy": number} and redeploy.redeploy == number
            saved = SERVE_KIND_CONTRACT.payload_of(item(SERVING_KIND, redeploy.to_json()))
            assert saved == redeploy
            cleared = saved.without_redeploy()
            assert cleared.to_json() == expected and cleared.without_redeploy() == cleared
    assert WITHDRAWAL.to_json() == {} and WITHDRAWAL.without_redeploy() == WITHDRAWAL
    for payload in (ServePayload(REQUEST), WITHDRAWAL):
        assert SERVE_KIND_CONTRACT.payload_of(item(SERVING_KIND, payload.to_json())) == payload
    # A request that stored no serving_config serves with the deployment's values.
    legacy = {key: value for key, value in OLD_SERVE.items() if key != "serving_config"}
    assert ServeRequest.from_json(legacy).serving_config == {}


@pytest.mark.integration
def test_startup_reports_and_final_routes_survive_the_serving_queue_in_order() -> None:
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        for count, aliases in enumerate(((), ("active",), ("active", "artifact-1"))):
            key = f"serve-{count}"
            queue.append(NewWork(SERVING_QUEUE, key, "math", SERVING_KIND, OLD_SERVE))
            claim = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
            reports = []
            for index, phase in enumerate(("prepare", "start", "load")):
                detail = None if phase == "start" else phase
                started = 11.0 + index
                report = StartupReport("a", phase, detail, 4.5, started)
                stored = {
                    "startup": {
                        "artifact_id": "a",
                        "phase": phase,
                        "detail": detail,
                        "estimate_seconds": 4.5,
                        "at": started,
                    }
                }
                assert report.to_json() == stored
                queue.append_progress(SERVING_QUEUE, key, "worker", stored, number=index)
                reports.append(report)
                assert SERVE_KIND_CONTRACT.progress_of(queue.read(SERVING_QUEUE, key)) == tuple(reports)
            result = ServeResult(dict.fromkeys(aliases, SERVED))
            routes = {alias: SERVED.to_json() for alias in aliases}
            assert result.to_json() == routes
            queue.finish(SERVING_QUEUE, key, "worker", routes, claim=claim)
            finished = queue.read(SERVING_QUEUE, key)
            assert SERVE_KIND_CONTRACT.result_of(finished) == result
            assert SERVE_KIND_CONTRACT.progress_of(finished) == tuple(reports)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(0, 3600), st.integers(1, 8))
@example(30, 2)
def test_legacy_stop_and_candidate_payloads_round_trip_through_claims_and_terminal_results(
    delay: int, replicas: int
) -> None:
    stop = ScheduledStop(SERVED, float(delay))
    old_stop: dict[str, JsonValue] = {"served": dict(SERVED.to_json()), "stop_after": float(delay)}
    assert stop.to_json() == old_stop
    # The stop item's ID hashes the same JSON.
    assert hashlib.sha256(json.dumps(stop.to_json(), sort_keys=True).encode()).hexdigest() == (
        hashlib.sha256(json.dumps(old_stop, sort_keys=True).encode()).hexdigest()
    )
    assert STOP_SERVING_KIND_CONTRACT.payload_of(item(STOP_SERVING_KIND, old_stop)) == stop
    candidate = ServeArtifactRequest(SELECTION, "weights")
    old_candidate = {"selection": {"weights": "artifact-1", "records": "records-1"}, "component": "weights"}
    assert candidate.to_json() == old_candidate
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.append(NewWork(SERVING_QUEUE, "stop", "math", STOP_SERVING_KIND, old_stop))
        claim = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND])
        assert claim is not None and STOP_SERVING_KIND_CONTRACT.payload_of(claim) == stop
        queue.finish(SERVING_QUEUE, "stop", "worker", {}, claim=claim)
        for index, fields in enumerate((None, {}, {"replicas": replicas})):
            request = (
                candidate
                if fields is None
                else ServeArtifactRequest(SELECTION, "weights", fields, evaluation_id="eval-1")
            )
            if fields is not None:
                assert ServeArtifactRequest.from_json(request.to_json()) == request
                assert request.to_json()["serving_config"] == fields
            key = f"candidate-{index}"
            queue.append(NewWork(SERVING_QUEUE, key, "math", SERVE_ARTIFACT_KIND, request.to_json()))
            claim = queue.take(SERVING_QUEUE, "worker", [SERVE_ARTIFACT_KIND])
            assert claim is not None and SERVE_ARTIFACT_KIND_CONTRACT.payload_of(claim) == request
            result = ServeArtifactResult(None if fields == {} else SERVED)
            queue.finish(SERVING_QUEUE, key, "worker", result.to_json(), claim=claim)
            finished = queue.read(SERVING_QUEUE, key)
            assert finished is not None
            assert SERVE_ARTIFACT_KIND_CONTRACT.payload_of(finished) == request
            assert SERVE_ARTIFACT_KIND_CONTRACT.result_of(finished) == result
    assert ServeArtifactResult(None).to_json() == {"served": None}
    assert ServeArtifactResult.from_json({"served": None}) == ServeArtifactResult(None)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("message", "stored", "error"),
    [
        (ServeRequest, {**OLD_SERVE, "artifact_id": ""}, "artifact_id must be a non-empty string"),
        (ServeRequest, {key: value for key, value in OLD_SERVE.items() if key != "aliases"}, "aliases must be"),
        (ServeRequest, {key: value for key, value in OLD_SERVE.items() if key != "beside"}, "beside must be"),
        (ServeRequest, {**OLD_SERVE, "selection": {"weights": 3}}, "selection: an artifact selection maps"),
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
        (ServeArtifactResult, {}, "served must be present"),
        (ServeResult, {"active": {"artifact_id": "a"}}, "a served artifact is an object"),
        (StartupReport, {"startup": {"artifact_id": "a", "phase": "idle", "at": 1.0}}, "phase must be one of"),
        (StartupReport, {"startup": {"artifact_id": "a", "phase": "load", "detail": 3, "at": 1}}, "detail must be"),
    ],
)
def test_a_bad_serving_message_fails_at_its_queue_boundary(message, stored, error) -> None:
    kind = {
        ScheduledStop: STOP_SERVING_KIND,
        ServeArtifactRequest: SERVE_ARTIFACT_KIND,
        ServeArtifactResult: SERVE_ARTIFACT_KIND,
    }.get(message, SERVING_KIND)
    contract = SERVING_CONTRACT.work_kind(kind)
    payload = stored
    reader = contract.payload_of
    if message in (ServeResult, ServeArtifactResult, StartupReport):
        payload = OLD_SERVE if kind == SERVING_KIND else ServeArtifactRequest(SELECTION, "weights").to_json()
        reader = contract.progress_of if message == StartupReport else contract.result_of
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.append(NewWork(SERVING_QUEUE, "item", "math", kind, payload))
        claim = queue.take(SERVING_QUEUE, "worker", [kind])
        if message == StartupReport:
            queue.append_progress(SERVING_QUEUE, "item", "worker", stored, number=0)
        elif message in (ServeResult, ServeArtifactResult):
            queue.finish(SERVING_QUEUE, "item", "worker", stored, claim=claim)
        saved = queue.read(SERVING_QUEUE, "item")
        with pytest.raises(MessageError, match=error) as raised:
            reader(saved)
        with pytest.raises(MessageError, match=error) as direct:
            message.from_json(stored)
        assert str(raised.value) == str(direct.value)


@pytest.mark.integration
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
    catalog = queue_index(QUEUES)
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        assert catalog[SERVING_QUEUE] is SERVING_CONTRACT
        contract = catalog[INFERENCE_OWNER_QUEUE].work_kind(INFERENCE_OWNER_QUEUE)
        assert contract is owner
        request = contract.new_work(INFERENCE_OWNER_QUEUE, "owner", "math", INFERENCE_OWNER_QUEUE, EmptyMessage())
        queue.append(request)
        claimed = queue.take(INFERENCE_OWNER_QUEUE, "worker", [INFERENCE_OWNER_QUEUE])
        assert contract.payload_of(claimed) == EmptyMessage()
        queue.finish(INFERENCE_OWNER_QUEUE, "owner", "worker", {}, claim=claimed)
        assert contract.result_of(queue.read(INFERENCE_OWNER_QUEUE, "owner")) == EmptyMessage()
