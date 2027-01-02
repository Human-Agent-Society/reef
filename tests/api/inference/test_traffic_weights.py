"""A scenario's traffic split, the weights above 0 of its ``served`` mapping, and the retry of a request: which served
artifact answers it."""

from __future__ import annotations

import asyncio
import copy
from collections import Counter
from contextlib import asynccontextmanager, closing
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import create_app
from reef.core.http.scenarios import BUCKET_COUNT, TrafficWeights
from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.served_models import conversation_bucket
from reef.inference.engine_clients import DeploymentEngineClients
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.types import full_weight_name
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.api.inference.served_artifacts import ArtifactEcho, two_artifacts
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.serving import wait_for_serving

HEADERS = {"x-reef-scenario": "math"}
#: The model name of each row of the retry tests, by (engine, artifact): the full-weight name of the runtime load that
#: serves the artifact there. An artifact that moves to the new engine has a new load there.
ROW_NAMES = {
    ("old", "artifact-a"): full_weight_name("artifact-a", "old:1"),
    ("old", "artifact-x"): full_weight_name("artifact-x", "old:2"),
    ("new", "artifact-a"): full_weight_name("artifact-a", "new:1"),
    ("new", "artifact-b"): full_weight_name("artifact-b", "new:2"),
    ("new", "artifact-x"): full_weight_name("artifact-x", "new:3"),
}
#: For each selection of a retried request: its route and its body's ``model``, then the (engine, artifact) rows of its
#: first and of its retried engine call. ``body_artifact`` names X in the body; ``body_active`` names A, which only
#: the ``active`` row serves, as in a scenario without durable records.
RETRY_CALLS = {
    "active": ("/v1/chat/completions", ACTIVE, ("old", "artifact-a"), ("new", "artifact-b")),
    "split": ("/v1/chat/completions", ACTIVE, ("old", "artifact-x"), ("new", "artifact-x")),
    "named": (
        "/reef/scenarios/math/artifacts/artifact-x/v1/chat/completions",
        ACTIVE,
        ("old", "artifact-x"),
        ("new", "artifact-x"),
    ),
    "body_artifact": ("/v1/chat/completions", "artifact-x", ("old", "artifact-x"), ("new", "artifact-x")),
    "body_active": ("/v1/chat/completions", "artifact-a", ("old", "artifact-a"), ("new", "artifact-a")),
}


def chat(user: str = "hi", *later: str) -> dict[str, object]:
    turns = [{"role": "user", "content": user}]
    for text in later:
        turns += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": text}]
    return {"model": "active", "messages": turns}


@pytest.mark.property
def test_only_whole_bucket_splits_summing_to_one_hundred_are_valid() -> None:
    assert not TrafficWeights.from_json(None).is_split
    assert not TrafficWeights.from_json({}).is_split
    for weight in range(BUCKET_COUNT + 1):
        for delta in (-1, 1, 20):
            with pytest.raises(ValueError, match="traffic weight"):
                TrafficWeights.from_json({"a": weight, "b": BUCKET_COUNT - weight + delta})
    for value in ({"a": 90}, {"a": 101, "b": -1}, {"a": 50.0, "b": 50}, {"a": True, "b": 99}, {"": 100}, [1], "a"):
        with pytest.raises(ValueError, match="traffic weight"):
            TrafficWeights.from_json(value)


@pytest.mark.property
def test_every_two_artifact_split_gives_each_artifact_its_exact_range_in_id_order() -> None:
    # Moving the boundary by one point must change exactly one bucket. The client's key order is immaterial.
    for weight in range(BUCKET_COUNT + 1):
        other = BUCKET_COUNT - weight
        for mapping in ({"a": weight, "b": other}, {"b": other, "a": weight}):
            split = TrafficWeights.from_json(mapping)
            # Editing a client's map after validation cannot change an already published assignment.
            # Refining b into adjacent buckets for b and c must leave every assignment to a intact.
            mapping.update(b=other // 2, c=other - other // 2)
            refined = TrafficWeights.from_json(mapping)
            before = [split.artifact_for(i) for i in range(BUCKET_COUNT)]
            after = [refined.artifact_for(i) for i in range(BUCKET_COUNT)]
            assert before == ["a"] * weight + ["b"] * other
            assert Counter(after) == Counter(mapping)
            assert ["b" if name == "c" else name for name in after] == before
            assert after == sorted(after)


@pytest.mark.property
def test_every_turn_of_a_conversation_gets_one_bucket_whatever_the_protocol() -> None:
    first = conversation_bucket("math", chat("hi"))
    assert first == 95  # A fixed vector: a change moves the conversations of every deployment.
    for prompt in ("hi", "other", "café", "数学"):
        bucket = conversation_bucket("math", chat(prompt))
        assert bucket is not None
        marked = {"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}
        assert conversation_bucket("math", {"messages": [{"role": "user", "content": [marked]}]}) == bucket
        assert conversation_bucket("math", {"input": prompt}) == bucket
        assert conversation_bucket("math", {"input": [{"role": "user", "content": prompt}]}) == bucket
        for turns in range(1, 10):
            assert conversation_bucket("math", chat(prompt, *["more", "and more"] * turns)) == bucket

    system = conversation_bucket("math", {"system": "be brief", "messages": [{"role": "user", "content": "hi"}]})
    assert system != first
    assert system == conversation_bucket("math", {"instructions": "be brief", "input": "hi"})
    assert conversation_bucket("other", chat("hi")) != first
    assert conversation_bucket("math", {"messages": []}) is None
    assert conversation_bucket("math", {"model": "active"}) is None


@pytest.mark.property
def test_a_session_key_keeps_a_conversation_on_one_bucket() -> None:
    for n in range(1, 101):
        key = f"session-{n}"
        keyed = conversation_bucket("math", chat("first"), key)
        assert keyed is not None
        assert conversation_bucket("math", chat("rewritten history"), key) == keyed
        assert conversation_bucket("math", {"input": "next", "previous_response_id": f"r-{n}"}, key) == keyed
    assert conversation_bucket("other", chat("first"), "session-1") != conversation_bucket(
        "math", chat("first"), "session-1"
    )
    # Without a key, a later turn holds only its new input, so Reef cannot identify the conversation.
    assert conversation_bucket("math", {"input": "next", "previous_response_id": "r-1"}) is None
    assert conversation_bucket("math", chat("first"), "") == conversation_bucket("math", chat("first"))


@pytest.mark.property
def test_billing_header_system_blocks_keep_one_bucket_without_mutating_payload() -> None:
    # Insert one or two transient blocks in every position. Removing them should recover the
    # same conversation, including when the system text came from a fallback message.
    header = "x-anthropic-billing-header: cc_version=1.0; cch="
    history = chat("hi")["messages"]
    assert isinstance(history, list)
    for system in ([], [{"type": "text", "text": "be brief"}], ["ignored", {"type": "text", "text": "be brief"}]):
        for messages in (history, [{"role": "system", "content": "fallback"}, *history]):
            plain: dict[str, object] = {"messages": messages}
            if system:
                plain["system"] = "be brief"
            expected = conversation_bucket("math", plain)
            for count in (1, 2):
                for positions in combinations(range(len(system) + count), count):
                    for suffix in ("aaaa1111", "bbbb2222"):
                        blocks = list(system)
                        for index in positions:
                            blocks.insert(index, {"type": "text", "text": f"{header}{suffix};"})
                        payload = {"system": blocks, "messages": messages}
                        original = copy.deepcopy(payload)
                        assert conversation_bucket("math", payload) == expected
                        assert payload == original

    # Match dialects.py: exact case, no whitespace trimming, string system untouched.
    for kept in (
        [{"type": "text", "text": " x-anthropic-billing-header: cch=1;"}],
        [{"type": "text", "text": "X-ANTHROPIC-BILLING-HEADER: cch=1;"}],
        "x-anthropic-billing-header: cch=1;",
    ):
        assert conversation_bucket(
            "math", {"system": kept, "messages": chat("hi")["messages"]}
        ) != conversation_bucket("math", chat("hi"))

    instructions_list = [
        {"type": "text", "text": "x-anthropic-billing-header: cc_version=1.0; cch=1;"},
        {"type": "text", "text": "be brief"},
    ]
    assert conversation_bucket("math", {"instructions": instructions_list, "input": "hi"}) != conversation_bucket(
        "math", {"instructions": "be brief", "input": "hi"}
    )


def chat_bucket(payload, key=None) -> int:
    bucket = conversation_bucket("math", payload, key)
    assert bucket is not None
    return bucket


@pytest.mark.property
def test_every_traffic_split_tracks_its_share_of_conversations() -> None:
    counts = Counter(chat_bucket(chat(f"user {n}")) for n in range(5000))
    assert set(counts) == set(range(BUCKET_COUNT))
    for percent in range(BUCKET_COUNT + 1):
        split = TrafficWeights({"a": 100 - percent, "b": percent})
        actual = sum(n for bucket, n in counts.items() if split.artifact_for(bucket) == "b")
        assert abs(actual / 5000 - percent / 100) < 0.02, percent


@asynccontextmanager
async def deployed_split(root):
    value, _, _, newest, older = two_artifacts(root)
    handler = ArtifactEcho()
    try:
        app = create_app(value, inference_handler=handler)
        async with TestClient(TestServer(app)) as client:
            yield value, client, handler, newest["artifact_id"], older["artifact_id"]
    finally:
        value.close()


async def post_chat(client, body, headers=HEADERS):
    response = await client.post("/v1/chat/completions", json=body, headers=headers)
    assert response.status == 200, await response.text()
    return response.headers


@pytest.mark.integration
def test_every_bucket_reaches_its_assigned_artifact_and_the_record_matches_the_wire_receipt(tmp_path):
    async def run():
        async with deployed_split(tmp_path) as (value, client, handler, newest, older):
            weights = {newest: 60, older: 40}
            update = await client.post("/reef/scenarios/math/update", json={"served": weights})
            assert update.status == 200 and (await update.json())["served"] == weights
            settings = await (await client.get("/reef/scenarios/math/settings")).json()
            assert settings["served"] == {"weights": weights}
            wait_for_serving(value)
            records = value.lifecycle.registry.get_or_create("math").records
            first, second = sorted(weights)
            receipts = set()

            async def check(body, key=None):
                headers = HEADERS if key is None else {**HEADERS, "x-reef-session-key": key}
                reply = await post_chat(client, body, headers)
                receipt = reply[RECORD_HEADER]
                assert receipt not in receipts
                receipts.add(receipt)
                record = records.read("math", receipt)
                bucket = chat_bucket(body, key)
                expected = first if bucket < weights[first] else second
                assert handler.artifact_ids[-1] == reply[ARTIFACT_HEADER] == record.artifact_id == expected
                assert record.payload["metadata"]["traffic"] == {"bucket": bucket, "weights": weights}
                return bucket, expected

            # Preserve the first 60 conversations and fill gaps with one prompt for every untouched bucket.
            covered = {}
            for n in range(5000):
                payload = chat(f"user {n}")
                if n < 60 or chat_bucket(payload) not in covered:
                    bucket, artifact = await check(payload)
                    covered[bucket] = artifact
                if len(covered) == BUCKET_COUNT:
                    break
            assert Counter(covered.values()) == weights and len(receipts) == len(handler.artifact_ids)
            turns = [chat("user 0"), chat("user 0", "more"), chat("user 0", "more", "again")]
            assert len({await check(turn) for turn in turns}) == 1
            assert len({await check(chat(text), "session-1") for text in ("one", "two", "three", "four")}) == 1

            # The response API lacks a stable conversation without a key. Pins and rollouts bypass the split.
            handler.artifact_ids.clear()
            for n in range(20):
                later = {"model": "active", "input": f"turn {n}", "previous_response_id": "r-1"}
                response = await client.post("/v1/responses", json=later, headers=HEADERS)
                assert response.status == 200 and response.headers[ARTIFACT_HEADER] == newest
            assert handler.artifact_ids == [newest] * 20
            pin = await post_chat(client, {**chat(), "model": older})
            assert pin[ARTIFACT_HEADER] == handler.artifact_ids[-1] == older
            for n in range(20):
                rollout = await post_chat(client, chat(f"rollout {n}"), {**HEADERS, "x-reef-rollout": "1"})
                assert RECORD_HEADER not in rollout and rollout[ARTIFACT_HEADER] == newest
            assert handler.artifact_ids[-20:] == [newest] * 20

            cleared = await client.post("/reef/scenarios/math/update", json={"served": {newest: 100, older: 0}})
            assert cleared.status == 200 and value.coordination.served_models.read_traffic_weights("math") == {}
            for n in range(20):
                reply = await post_chat(client, chat(f"user {n}"))
                assert reply[ARTIFACT_HEADER] == newest
                assert "traffic" not in records.read("math", reply[RECORD_HEADER]).payload.get("metadata", {})
            assert handler.artifact_ids[-20:] == [newest] * 20

    asyncio.run(run())


@pytest.mark.integration
def test_a_separate_inference_service_follows_a_ratio_change_without_a_restart(tmp_path) -> None:
    async def run() -> None:
        value, _, _, newest, older = two_artifacts(tmp_path)
        handler = ArtifactEcho()
        storage = SQLiteScenarioStorage(tmp_path / "agent-record")
        app = build_inference_app(value.coordination, storage, FixedEngineClients(handler), tokens=None)
        client = TestClient(TestServer(app))
        await client.start_server()

        async def answered_by() -> list[str]:
            handler.artifact_ids.clear()
            for n in range(40):
                answer = await client.post("/v1/chat/completions", json=chat(f"user {n}"), headers=HEADERS)
                assert answer.status == 200
            return list(handler.artifact_ids)

        def expected(weights: dict[str, int]) -> list[str]:
            first, second = sorted(weights)
            return [first if chat_bucket(chat(f"user {n}")) < weights[first] else second for n in range(40)]

        try:
            mostly_newest = {newest["artifact_id"]: 90, older["artifact_id"]: 10}
            mostly_older = {newest["artifact_id"]: 10, older["artifact_id"]: 90}
            assert expected(mostly_newest) != expected(mostly_older)
            for weights in (mostly_newest, mostly_older):
                value.serving.set_served("math", weights)
                wait_for_serving(value)
                assert await answered_by() == expected(weights)
        finally:
            await client.close()
            storage.close()
            value.close()

    asyncio.run(run())


@pytest.mark.integration
def test_missing_route_falls_back_until_a_valid_update_publishes_both_artifacts_and_invalid_updates_are_atomic(
    tmp_path,
):
    async def run():
        async with deployed_split(tmp_path) as (value, client, handler, newest, older):
            wait_for_serving(value)
            table = value.coordination.served_models
            scenario = value.lifecycle.registry.get_or_create("math")
            waiting = {newest: 0, older: 100}
            value.lifecycle.publisher.write_traffic_weights("math", waiting)
            assert table.read_traffic_weights("math") == waiting
            assert older not in table.read_scenario("math")

            async def answers():
                handler.artifact_ids.clear()
                for n in range(20):
                    reply = await post_chat(client, chat(f"user {n}"))
                    assert reply[ARTIFACT_HEADER] == handler.artifact_ids[-1]
                return list(handler.artifact_ids)

            assert await answers() == [newest] * 20
            route = "/reef/scenarios/math/update"
            before = table.read_scenario("math")
            refused = await client.post(route, json={"served": {newest: 50}})
            assert refused.status == 400 and table.read_traffic_weights("math") == waiting
            assert not scenario.artifact_catalog.served_beside() and table.read_scenario("math") == before

            weights = {newest: 50, older: 50}
            accepted = await client.post(route, json={"served": weights})
            assert accepted.status == 200, await accepted.text()
            assert table.read_traffic_weights("math") == weights
            assert value.settings.scenario_settings("math")["served"] == {"weights": weights}
            assert set(scenario.artifact_catalog.served_beside()) == {max(weights)}
            wait_for_serving(value)
            expected = [min(weights) if chat_bucket(chat(f"user {n}")) < 50 else max(weights) for n in range(20)]
            assert await answers() == expected and set(expected) == set(weights)
            published = table.read_scenario("math")
            assert (await client.post(route, json={"served": {newest: 50, older: 51}})).status == 400
            assert table.read_traffic_weights("math") == weights and table.read_scenario("math") == published
            assert await answers() == expected

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(activate_newest=st.booleans(), share=st.integers(51, 99), published=st.booleans())
@example(activate_newest=False, share=90, published=False)
@example(activate_newest=True, share=90, published=True)
def test_activation_keeps_weights_but_moves_all_calls_to_the_remaining_route_until_deletion(
    activate_newest, share, published
):
    async def run(root):
        async with deployed_split(root) as (value, client, handler, newest, older):
            target, retired = (newest, older) if activate_newest else (older, newest)
            weights = {retired: share, target: 100 - share}
            value.serving.set_served("math", weights)
            if published:
                wait_for_serving(value)
            value.serving.activate("math", target)
            wait_for_serving(value)
            table = value.coordination.served_models
            assert table.read_traffic_weights("math") == weights
            assert retired not in table.read_scenario("math")
            for n in range(20):
                reply = await post_chat(client, chat(f"user {n}"))
                assert reply[ARTIFACT_HEADER] == target
            assert handler.artifact_ids == [target] * 20
            settings = await (await client.get("/reef/scenarios/math/settings")).json()
            assert settings["served"] == {"weights": {target: 100}}
            assert value.settings.scenario_settings("math")["served"] == settings["served"]
            value.lifecycle.delete_scenario("math")
            assert table.read_traffic_weights("math") == {} and table.read_scenario("math") == {}
            stale = await client.post("/v1/chat/completions", json=chat(), headers=HEADERS)
            assert stale.status == 404 and handler.artifact_ids == [target] * 20

    with TemporaryDirectory() as root:
        asyncio.run(run(Path(root)))


def expected_calls(*rows: tuple[str, str]) -> list[tuple[str, str, str, str]]:
    """The engine calls that reach ``rows``, each an (engine, artifact) key of ``ROW_NAMES``: the engine, the
    ``x-reef-artifact-id`` header, and the row's name as the body's ``model`` and as the ``x-reef-served-model`` pin.
    """
    return [
        (engine, artifact_id, ROW_NAMES[engine, artifact_id], ROW_NAMES[engine, artifact_id])
        for engine, artifact_id in rows
    ]


@pytest.mark.property
@pytest.mark.parametrize(("cause", "stream"), [("refuse", False), ("refuse", True), ("abort", False)])
@settings(max_examples=6, deadline=None)
@given(
    selection=st.sampled_from(tuple(RETRY_CALLS)),
    after=st.sampled_from(["moved", "reloaded", "removed", "refused"]),
    prompt=st.text(max_size=40),
)
@example(selection="active", after="moved", prompt="hi")
@example(selection="split", after="moved", prompt="hi")
@example(selection="named", after="moved", prompt="hi")
@example(selection="body_artifact", after="moved", prompt="hi")
@example(selection="body_active", after="reloaded", prompt="hi")
@example(selection="split", after="removed", prompt="hi")
@example(selection="named", after="removed", prompt="hi")
@example(selection="body_artifact", after="removed", prompt="hi")
@example(selection="body_active", after="removed", prompt="hi")
@example(selection="split", after="refused", prompt="hi")
@example(selection="active", after="failed_again", prompt="hi")
@example(selection="body_active", after="refused", prompt="")
def test_a_retry_preserves_its_selection_across_promotion_and_the_next_request_observes_the_new_active_row(
    cause: str, stream: bool, selection: str, after: str, prompt: str
) -> None:
    active = "artifact-a" if after == "reloaded" else "artifact-b"
    route, model, first, retried = RETRY_CALLS[selection]
    if selection == "active":
        retried = ("new", active)
    pinned_gone = (selection == "body_active" and active != "artifact-a") or (
        first[1] == "artifact-x" and after == "removed"
    )
    calls: list[tuple[str, str | None, str, str | None]] = []
    urls: dict[str, str] = {}
    initial_request = True

    def serve(name: str, artifact_id: str, engine: str) -> None:
        served = ServedArtifact(artifact_id, urls[engine], ROW_NAMES[engine, artifact_id])
        table.write(ScenarioModel("math", name), served, control_lease_number=lease)

    def engine_app(engine: str) -> web.Application:
        async def chat_completions(request: web.Request) -> web.Response:
            payload = await request.json()
            artifact_header = request.headers.get("x-reef-artifact-id")
            calls.append((engine, artifact_header, payload["model"], request.headers.get("x-reef-served-model")))
            if engine == "old":
                serve(ACTIVE, active, "new")
                # A promotion also ends the split. A retry must keep its first choice and its original metadata.
                if selection == "split":
                    table.write_traffic_weights("math", {}, control_lease_number=lease)
                if after == "removed":
                    table.delete(ScenarioModel("math", "artifact-x"), control_lease_number=lease)
                else:
                    serve("artifact-x", "artifact-x", "new")
                if cause == "abort":
                    return web.json_response({"choices": [{"message": {"content": ""}, "finish_reason": "abort"}]})
            if engine == "new" and after == "failed_again" and initial_request and cause == "abort":
                return web.json_response({"choices": [{"message": {"content": ""}, "finish_reason": "abort"}]})
            if engine == "old" or (after in ("refused", "failed_again") and initial_request):
                return web.json_response({"error": {"message": "the engine does not serve this model"}}, status=421)
            if payload.get("stream") is True:
                return web.Response(
                    body=b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat_completions)
        return app

    async def run():
        nonlocal initial_request
        async with TestServer(engine_app("old")) as old, TestServer(engine_app("new")) as new:
            urls.update(old=str(old.make_url("")).rstrip("/"), new=str(new.make_url("")).rstrip("/"))
            serve(ACTIVE, "artifact-a", "old")
            serve("artifact-x", "artifact-x", "old")
            weights = {"artifact-x": 100}
            if selection == "split":
                table.write_traffic_weights("math", weights, control_lease_number=lease)
            engines = DeploymentEngineClients(None, provider_key=None, timeout_seconds=30.0)
            app = build_inference_app(coordination, storage, engines, tokens=None)
            records = store.records
            async with TestClient(TestServer(app)) as client:
                payload = {**chat(prompt), "model": model, "stream": stream}
                response = await client.post(route, json=payload, headers=HEADERS)
                body = await response.read()
                # The replica tries a refused call again for the whole hold, always with the row that it may reach.
                held = calls[2:] if after in ("refused", "failed_again") and not pinned_gone else []
                assert calls[: len(calls) - len(held)] == (
                    expected_calls(first) if pinned_gone else expected_calls(first, retried)
                )
                assert all(call in expected_calls(retried) for call in held)
                stored = list(records.replay("math"))
                if pinned_gone or after in ("refused", "failed_again"):
                    if after == "failed_again" and cause == "abort":
                        assert response.status == 409
                    else:
                        assert (response.status, response.headers.get("Retry-After")) == (503, "1")
                    assert not stored and RECORD_HEADER not in response.headers
                else:
                    assert response.status == 200
                    (record,) = stored
                    assert response.headers[ARTIFACT_HEADER] == record.artifact_id == retried[1]
                    if stream:
                        assert record.agent_record_id.encode() in body and b"data: [DONE]" in body
                    else:
                        assert response.headers[RECORD_HEADER] == record.agent_record_id
                    split = {"bucket": chat_bucket(chat(prompt)), "weights": weights}
                    assert record.payload.get("metadata", {}).get("traffic") == (
                        split if selection == "split" else None
                    )
                assert not table.read_traffic_weights("math")
                initial_request = False
                before = list(calls)
                receipt = await post_chat(client, chat(prompt))
                assert calls == before + expected_calls(("new", active))
                reread = list(records.replay("math"))
                assert len(reread) == len(stored) + 1 and reread[:-1] == stored
                latest = reread[-1]
                assert latest.agent_record_id == receipt[RECORD_HEADER]
                assert latest.artifact_id == receipt[ARTIFACT_HEADER] == active
                assert "traffic" not in latest.payload.get("metadata", {})

    with TemporaryDirectory() as root:
        storage = SQLiteScenarioStorage(Path(root) / "records")
        coordination = memory_coordination()
        table = coordination.served_models
        try:
            acquired = coordination.control_lease.acquire("control")
            assert acquired is not None
            lease = acquired.number
            with closing(storage.open("math")) as store, pytest.MonkeyPatch.context() as patch:
                patch.setattr("reef.inference.api.service.REFUSAL_HOLD_SECONDS", 0.1)
                asyncio.run(run())
        finally:
            storage.close()
            coordination.close()
