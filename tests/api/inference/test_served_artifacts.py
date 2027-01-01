"""What a scenario serves: the ``served`` mapping of artifact IDs to weights, and each artifact's own URL (RFCs #997, #1325)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from contextlib import closing

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.api.inference.served_artifacts import (
    ArtifactEcho,
    NamedComponent,
    answering_each_artifact,
    serving_dispatcher,
    two_artifacts,
)
from tests.support.artifact_versions import ImportingComponent, dispatcher, train
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import COMPONENT, MODEL, harness_jobs
from tests.support.harness_service import create_harness_scenario
from tests.support.inference_app import build_inference_app
from tests.support.runtime_stubs import live_objects
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import ArtifactNotFoundError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import DirectorySource
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.trainers.trainer import Trainer
from reef.control.workers.serving import ServingWorker
from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.work.inference import WITHDRAWAL, ScheduledStop
from reef.inference.engine_contracts import FixedEngineClients
from reef.protocol.base import ReefError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

CHAT = {"model": "reef", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.integration
def test_harness_receipts_follow_named_and_split_routes_after_withdrawal_and_republication(tmp_path) -> None:
    """A harness scenario loads no weights, so one endpoint model answers every route. The route of an artifact that
    serves beside the active one still names that artifact, at its own URL and in a traffic split."""
    _, live = harness_jobs(tmp_path, lambda workspace, services: None)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "agent-record")
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=storage,
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "staged",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    tree, imported = tmp_path / "tree", tmp_path / "imported"
    tree.mkdir()
    imported.mkdir()
    (tree / "rules.md").write_text("Harness two.\n")
    handler = ArtifactEcho()

    async def answers(beside: str) -> list[tuple[int, str, str]]:
        """The status, artifact header and record ID of a request to the artifact's URL, then of a split request."""
        app = build_inference_app(coordination, storage, FixedEngineClients(handler), tokens=None)
        async with TestClient(TestServer(app)) as client:
            named = await client.post(f"/reef/scenarios/math/artifacts/{beside}/v1/chat/completions", json=CHAT)
            split = await client.post("/v1/chat/completions", json=CHAT, headers={"x-reef-scenario": "math"})
            return [
                (answer.status, answer.headers.get(ARTIFACT_HEADER, ""), answer.headers.get(RECORD_HEADER, ""))
                for answer in (named, split)
            ]

    try:
        scenario = create_harness_scenario(control, "math")
        active = scenario.serving_artifact_id()
        beside = control.artifacts.import_artifact(
            "math",
            DirectorySource(tree, source_version="", link=False),
            COMPONENT,
            source={"uri": tree.as_uri(), "version": ""},
            directory=imported,
        ).artifact_id
        control.serving.set_served("math", {active: 100, beside: 0})
        while worker.run_once():
            pass
        rows = coordination.served_models.read_scenario("math")
        assert active != beside and rows["active"] == ServedArtifact(active, MODEL.base_url, MODEL.model)
        assert rows[beside] == ServedArtifact(beside, MODEL.base_url, MODEL.model)
        # A split that gives every conversation to the artifact beside the active one.
        publisher = control.lifecycle.publisher
        assert publisher is not None
        publisher.write_traffic_weights("math", {active: 0, beside: 100})

        answered = asyncio.run(answers(beside))
        assert [(status, artifact_id) for status, artifact_id, record_id in answered] == [(200, beside)] * 2
        assert handler.artifact_ids == [beside] * 2

        def recorded_artifact(receipt: str) -> str:
            record = scenario.records.read("math", receipt)
            assert record is not None and record.artifact_id is not None
            return record.artifact_id

        assert [recorded_artifact(rid) for _, _, rid in answered] == [beside] * 2

        # The scenario serves nothing, and the stops of its withdrawn routes come due. No engine holds weights for
        # these routes, so the same mapping activates nothing: the endpoint model answers both artifacts again.
        routes = coordination.served_models
        assert control.serving.set_served("math", {}) == {"served": {}} and routes.read_scenario("math") == {}
        for served in set(rows.values()):
            routes.schedule_stop(ScheduledStop(served, 0), control_lease_number=publisher.lease_number)
        while worker.run_once():
            pass
        assert routes.due_stops(time.time()) == ()
        assert asyncio.run(answers(beside)) == [(404, "", "")] * 2
        assert handler.artifact_ids == [beside] * 2
        control.serving.set_served("math", {active: 100, beside: 0})
        while worker.run_once():
            pass
        assert routes.read_scenario("math") == rows and worker.activated == {}
        restored = asyncio.run(answers(beside))
        assert [(status, artifact_id) for status, artifact_id, _ in restored] == [(200, beside), (200, active)]
        assert len({receipt for _, _, receipt in [*answered, *restored]}) == 4
        assert [recorded_artifact(rid) for _, _, rid in restored] == [beside, active]
        assert handler.artifact_ids == [beside, beside, beside, active]
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
def test_only_valid_mapping_changes_append_commits_and_republish_the_corresponding_routes(tmp_path) -> None:
    value, _, _, newest, older = two_artifacts(tmp_path)
    scenario = value.lifecycle.registry.get_or_create("math")
    new_id, old_id = newest["artifact_id"], older["artifact_id"]
    steps = len(scenario.store.history())
    for mapping in ({"missing": 100}, {new_id: 60, "missing": 40}, {old_id: 100, "missing": 0}):
        with pytest.raises(ArtifactNotFoundError):
            value.serving.set_served("math", mapping)
    with pytest.raises(ValueError, match="no component 'other'"):
        value.serving.set_served("math", {old_id: 100}, "other")
    assert len(scenario.store.history()) == steps
    assert scenario.serving_artifact_id() == new_id and not scenario.artifact_catalog.served_beside()
    assert value.coordination.served_models.read_traffic_weights("math") == {}
    assert value.settings.scenario_settings("math")["served"] == {"weights": {new_id: 100}}
    # The older artifact becomes active, and the artifact that was active stays loaded with weight 0.
    assert value.serving.set_served("math", {old_id: 100, new_id: 0}) == {"served": {old_id: 100, new_id: 0}}
    assert scenario.serving_artifact_id() == old_id
    assert scenario.artifact_catalog.served_beside()[new_id].selection.components == {"weights": new_id}
    rows = {row["artifact_id"]: row for row in value.artifacts.list_artifacts("math")}
    assert (rows[new_id]["served"], rows[new_id]["active"]) == (True, False)
    assert (rows[old_id]["served"], rows[old_id]["active"]) == (False, True)
    # The same mapping again changes nothing.
    steps = len(scenario.store.history())
    assert value.serving.set_served("math", {old_id: 100, new_id: 0}) == {"served": {old_id: 100, new_id: 0}}
    assert len(scenario.store.history()) == steps

    wait_for_serving(value)
    table = value.coordination.served_models
    before = table.read_scenario("math")
    with pytest.raises(ArtifactNotFoundError):
        value.serving.set_served("math", {new_id: 100, "missing": 0})
    assert table.read_scenario("math") == before and len(scenario.store.history()) == steps
    assert scenario.serving_artifact_id() == old_id and set(scenario.artifact_catalog.served_beside()) == {new_id}
    # A mapping without the artifact stops it.
    assert value.serving.set_served("math", {old_id: 100}) == {"served": {old_id: 100}}
    assert [record.operation for record in scenario.store.history()[-3:]] == ["serve", "activate", "stop_serving"]
    assert new_id not in scenario.artifact_catalog.served_beside()
    with pytest.raises(ArtifactNotFoundError):
        scenario.artifact_changes.stop_serving(new_id)
    # The active artifact still answers at its artifact's URL; the stopped artifact has no row.
    wait_for_serving(value)
    rows = value.coordination.served_models.read_scenario("math")
    assert old_id in rows and new_id not in rows

    # The artifact that was served beside becomes the only served artifact.
    value.serving.set_served("math", {old_id: 100, new_id: 0})
    assert value.serving.set_served("math", {new_id: 100}) == {"served": {new_id: 100}}
    assert scenario.serving_artifact_id() == new_id and not scenario.artifact_catalog.served_beside()
    assert value.settings.scenario_settings("math")["served"] == {"weights": {new_id: 100}}
    wait_for_serving(value)
    rows = value.coordination.served_models.read_scenario("math")
    assert new_id in rows and old_id not in rows
    value.close()


@pytest.mark.integration
def test_the_active_artifact_depends_on_weights_and_id_order_only(tmp_path) -> None:
    value, _, _, newest, older = two_artifacts(tmp_path)
    with closing(value):
        scenario = value.lifecycle.registry.get_or_create("math")
        first, last = sorted([newest["artifact_id"], older["artifact_id"]])
        for weight in (40, 49, 50, 51, 100, 0, 50):
            weights = {last: 100 - weight, first: weight}
            value.serving.set_served("math", weights)
            active = first if weight >= 50 else last
            assert scenario.serving_artifact_id() == active
            assert set(scenario.artifact_catalog.served_beside()) == set(weights) - {active}
            assert value.settings.scenario_settings("math")["served"] == {"weights": weights}
            steps = len(scenario.store.history())
            value.serving.set_served("math", dict(reversed(weights.items())))
            assert len(scenario.store.history()) == steps


@pytest.mark.integration
def test_training_while_withdrawn_does_not_revive_old_routes_or_change_earlier_receipts(tmp_path) -> None:
    async def run() -> None:
        value, _, _, newest, older = two_artifacts(tmp_path)
        new_id, old_id = newest["artifact_id"], older["artifact_id"]
        value.serving.set_served("math", {new_id: 60, old_id: 40})
        wait_for_serving(value)
        handler = ArtifactEcho()
        client = TestClient(TestServer(create_app(value, inference_handler=handler)))
        await client.start_server()
        headers = {"x-reef-scenario": "math"}
        try:
            first = await client.post("/v1/chat/completions", json=CHAT, headers=headers)
            assert first.status == 200 and first.headers[ARTIFACT_HEADER] == handler.artifact_ids[-1]
            with pytest.raises(ValueError, match="leave component out"):
                value.serving.set_served("math", {}, older["component"])

            stopped = await client.post("/reef/scenarios/math/update", json={"served": {}})
            assert (stopped.status, await stopped.json()) == (200, {"scenario": "math", "served": {}})
            scenario = value.lifecycle.registry.get_or_create("math")
            # The routes, the artifacts beside and the split go; the active selection stays.
            assert value.coordination.served_models.read_scenario("math") == {}
            assert value.coordination.served_models.read_traffic_weights("math") == {}
            assert not scenario.artifact_catalog.served_beside()
            assert scenario.serving_artifact_id() == new_id
            assert value.settings.scenario_settings("math")["served"] == {"weights": {}}
            assert (await client.post("/v1/chat/completions", json=CHAT, headers=headers)).status == 404
            beside = await client.post(f"/reef/scenarios/math/artifacts/{new_id}/v1/chat/completions", json=CHAT)
            assert beside.status == 404
            # Training still commits, and its activation starts no route.
            train(value, 3)
            assert value.lifecycle.publisher is not None
            assert value.lifecycle.publisher.desired("math") == WITHDRAWAL

            assert value.serving.set_served("math", {old_id: 100}) == {"served": {old_id: 100}}
            wait_for_serving(value)
            assert value.coordination.served_models.read_scenario("math")["active"].artifact_id == old_id
            last = await client.post("/v1/chat/completions", json=CHAT, headers=headers)
            assert last.status == 200 and last.headers[ARTIFACT_HEADER] == old_id
            assert handler.artifact_ids == [first.headers[ARTIFACT_HEADER], old_id]
            assert first.headers[RECORD_HEADER] != last.headers[RECORD_HEADER]
            assert [
                scenario.records.read("math", r.headers[RECORD_HEADER]).artifact_id for r in (first, last)
            ] == handler.artifact_ids
        finally:
            await client.close()
            value.close()

    asyncio.run(run())


def restarted_dispatcher(tmp_path, backend_factory, component: ImportingComponent) -> closing[Dispatcher]:
    """A new dispatcher over the scenario storage and the repository of a closed one."""
    return closing(
        assemble_dispatcher(
            backend_factory,
            live=live_objects(component, component.inference),
            local_artifact_dir=tmp_path / "restarted-staged",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
            coordination=memory_coordination(),
        ).start()
    )


@pytest.mark.integration
def test_disabling_a_scenario_after_opt_in_restores_its_initial_no_route_behavior(tmp_path) -> None:
    async def run() -> None:
        value, _, _ = serving_dispatcher(tmp_path)
        handler = ArtifactEcho()
        client = TestClient(TestServer(create_app(value, inference_handler=handler)))
        await client.start_server()
        headers = {"x-reef-scenario": "math"}
        try:
            refused = await client.post("/reef/scenarios", json={"name": "math", "serves": "no"})
            assert refused.status == 400
            created = await client.post("/reef/scenarios", json={"name": "math", "serves": False})
            assert created.status == 201
            start = (await created.json())["artifact_id"]
            settings = await (await client.get("/reef/scenarios/math/settings")).json()
            assert settings["served"] == {"weights": {}}
            request = value.coordination.serving_requests.current_request("math")
            assert request is not None and request.payload == {}
            assert value.coordination.served_models.read_scenario("math") == {}
            assert (await client.post("/v1/chat/completions", json=CHAT, headers=headers)).status == 404
            # A second create changes nothing.
            assert (await client.post("/reef/scenarios", json={"name": "math", "serves": True})).status == 200
            assert value.lifecycle.publisher is not None
            assert value.lifecycle.publisher.desired("math") == WITHDRAWAL

            served = await client.post("/reef/scenarios/math/update", json={"served": {start: 100}})
            assert (served.status, await served.json()) == (200, {"scenario": "math", "served": {start: 100}})
            wait_for_serving(value)
            assert (await client.post("/v1/chat/completions", json=CHAT, headers=headers)).status == 200
            assert handler.artifact_ids == [start]
            assert (await client.post("/reef/scenarios/math/update", json={"served": {}})).status == 200
            assert value.coordination.served_models.read_scenario("math") == {}
            assert (await client.post("/v1/chat/completions", json=CHAT, headers=headers)).status == 404
            assert handler.artifact_ids == [start]
        finally:
            await client.close()
            value.close()

    asyncio.run(run())


@pytest.mark.integration
def test_served_artifacts_then_their_withdrawal_survive_restarts(tmp_path) -> None:
    value, _, backend_factory, newest, older = two_artifacts(tmp_path)
    active, beside = newest["artifact_id"], older["artifact_id"]
    with closing(value):
        value.serving.set_served("math", {active: 100, beside: 0})

    component = NamedComponent(tmp_path / "restarted-export")
    answering_each_artifact(component)
    with restarted_dispatcher(tmp_path, backend_factory, component) as restarted:
        scenario = restarted.lifecycle.registry.get_or_create("math")
        assert scenario is not None and scenario.serving_artifact_id() == active
        assert scenario.artifact_catalog.served_beside()[beside].selection.components == {"weights": beside}
        assert [row["artifact_id"] for row in restarted.artifacts.list_artifacts("math") if row["served"]] == [beside]
        restarted.serving.set_served("math", {})

    with restarted_dispatcher(tmp_path, backend_factory, NamedComponent(tmp_path / "last-export")) as stopped:
        scenario = stopped.lifecycle.registry.get_or_create("math")
        assert scenario is not None
        assert not scenario.serves and not scenario.artifact_catalog.served_beside()
        assert scenario.serving_artifact_id() == active
        assert stopped.lifecycle.publisher is not None
        assert stopped.lifecycle.publisher.desired("math") == WITHDRAWAL
        assert stopped.settings.scenario_settings("math")["served"] == {"weights": {}}


@pytest.mark.integration
def test_single_artifact_capacity_rejects_parallel_loading_but_allows_either_artifact_alone(tmp_path) -> None:
    value, _, _ = dispatcher(tmp_path)
    train(value, 1)
    active, older = value.lifecycle.registry.get_or_create("math").artifact_catalog.artifacts()
    scenario = value.lifecycle.registry.get_or_create("math")
    steps = len(scenario.store.history())
    for mapping in (
        {active["artifact_id"]: 100, older["artifact_id"]: 0},
        {active["artifact_id"]: 0, older["artifact_id"]: 100},
    ):
        with pytest.raises(ReefError, match="answers only from the snapshot it has loaded"):
            value.serving.set_served("math", mapping)
    # The scenario itself refuses the artifact too, for a caller that does not pass a mapping.
    with pytest.raises(ReefError, match="answers only from the snapshot it has loaded"):
        scenario.artifact_changes.serve(older["artifact_id"], older["component"])
    assert len(scenario.store.history()) == steps
    assert scenario.serving_artifact_id() == active["artifact_id"]
    assert not scenario.artifact_catalog.served_beside()
    for artifact in (older, active):
        wanted = {artifact["artifact_id"]: 100}
        assert value.serving.set_served("math", wanted) == {"served": wanted}
        wait_for_serving(value)
        assert scenario.serving_artifact_id() == artifact["artifact_id"]
        assert not scenario.artifact_catalog.served_beside()
    value.close()


@pytest.mark.integration
def test_two_slot_updates_reject_overcommit_and_can_swap_one_member_after_recovery(tmp_path) -> None:
    async def run() -> None:
        trained = two_artifacts(tmp_path, checkpoint_slots=True)
        value, newest, older = trained[0], trained[3], trained[4]
        scenario = value.lifecycle.registry.get_or_create("math")
        new_id, old_id = newest["artifact_id"], older["artifact_id"]
        # The artifact that the scenario started with is the third one.
        root_id = scenario.artifact_catalog.artifacts()[-1]["artifact_id"]
        served_models = value.coordination.served_models
        client = TestClient(TestServer(create_app(value)))
        await client.start_server()

        async def update(mapping: dict[str, int]):
            body = {"served": mapping, "component": older["component"]}
            return await client.post("/reef/scenarios/math/update", json=body)

        async def served() -> dict[str, dict[str, int]]:
            return (await (await client.get("/reef/scenarios/math/settings")).json())["served"]

        def state() -> tuple[object, ...]:
            request = value.coordination.serving_requests.current_request("math")
            return (
                [record.operation for record in scenario.store.history()],
                scenario.serving_artifact_id(),
                sorted(scenario.artifact_catalog.served_beside()),
                served_models.read_scenario("math"),
                served_models.read_traffic_weights("math"),
                (request.id, request.state),
            )

        try:
            # The older artifact loads beside the active one with weight 0, takes a share of the traffic, becomes the
            # active one, and steps back. Each mapping names two artifacts, as many as the runtime keeps loaded.
            for mapping, active_id in (
                ({new_id: 100, old_id: 0}, new_id),
                ({new_id: 70, old_id: 30}, new_id),
                ({new_id: 0, old_id: 100}, old_id),
                ({new_id: 100, old_id: 0}, new_id),
            ):
                accepted = await update(mapping)
                assert accepted.status == 200, (mapping, await accepted.text())
                assert await accepted.json() == {"scenario": "math", "served": mapping}
                assert await served() == {"weights": mapping}
                assert scenario.serving_artifact_id() == active_id
                assert set(scenario.artifact_catalog.served_beside()) == {new_id, old_id} - {active_id}
                split = mapping if min(mapping.values()) > 0 else {}
                assert served_models.read_traffic_weights("math") == split
            # Each of the two artifacts has its own route: the runtime loaded the older one under its own model name.
            wait_for_serving(value)
            rows = served_models.read_scenario("math")
            assert rows["active"] == rows[new_id] == ServedArtifact(new_id, "http://trainer", "stub-model")
            assert rows[old_id] == ServedArtifact(old_id, "http://trainer", f"sampler:{old_id}")
            assert root_id not in rows

            # A third artifact is one more than the runtime keeps loaded, whatever its weight. The refusal comes
            # before every change: the commit history, the selection, the routes, the traffic split and the request
            # to inference stay as they were.
            before = state()
            for mapping in (
                {new_id: 100, old_id: 0, root_id: 0},
                {new_id: 50, old_id: 30, root_id: 20},
                {new_id: 0, old_id: 0, root_id: 100},
            ):
                refused = await update(mapping)
                assert refused.status == 400, mapping
                reason = await refused.text()
                assert f"keeps at most 2 artifacts of component {older['component']!r} loaded at once" in reason
                assert "cannot serve the 3 artifacts" in reason
            assert state() == before
            assert await served() == {"weights": {new_id: 100, old_id: 0}}

            # The runtime serves the artifacts that a mapping deploys. It still evaluates no candidate.
            refusal = scenario.evaluation_refusal(older["component"])
            assert refusal is not None and "serves only its current artifact" in refusal

            # A scenario that serves nothing gets the same refusal, also before every change: it still serves
            # nothing. A mapping of two artifacts then serves both again under the routes from before.
            stopped = await client.post("/reef/scenarios/math/update", json={"served": {}})
            assert (stopped.status, await served()) == (200, {"weights": {}})
            before = state()
            refused = await update({new_id: 50, old_id: 30, root_id: 20})
            assert refused.status == 400 and "cannot serve the 3 artifacts" in await refused.text()
            assert (
                state() == before and not scenario.serves and value.lifecycle.publisher.desired("math") == WITHDRAWAL
            )
            assert await served() == {"weights": {}}
            restored = await update({new_id: 100, old_id: 0})
            assert (restored.status, await served()) == (200, {"weights": {new_id: 100, old_id: 0}})
            wait_for_serving(value)
            assert served_models.read_scenario("math") == rows
            # The mapping keeps the older artifact and replaces the newest one. The test covers only how control accepts the
            # final mapping, which names two artifacts, as many as the runtime keeps loaded. ``TwoSlotInference`` is a stub
            # without slots: the test does not show that a real runtime with both slots in use can make this change before
            # the stopped artifact retires. ``EngineGroupsRuntime`` refuses the added artifact until then.
            mapping = {old_id: 100, root_id: 0}
            assert value.serving.set_served("math", mapping) == {"served": mapping}
            assert [record.operation for record in scenario.store.history()[-3:]] == [
                "serve",
                "activate",
                "stop_serving",
            ]
            assert scenario.serving_artifact_id() == old_id
            assert set(scenario.artifact_catalog.served_beside()) == {root_id}
            assert value.settings.scenario_settings("math")["served"] == {"weights": mapping}
            rows = {row["artifact_id"]: row for row in value.artifacts.list_artifacts("math")}
            assert (rows[new_id]["served"], rows[new_id]["active"]) == (False, False)
            wait_for_serving(value)
            assert await served() == {"weights": mapping}
            assert set(served_models.read_scenario("math")) == {"active", old_id, root_id}
        finally:
            await client.close()
            value.close()

    asyncio.run(run())


@pytest.mark.integration
def test_http_mapping_controls_default_and_named_calls_and_rejected_updates_leave_both_intact(
    tmp_path, monkeypatch
) -> None:
    async def run() -> None:
        value, _, _, newest, older = two_artifacts(tmp_path)
        new_id, old_id = newest["artifact_id"], older["artifact_id"]
        handler = ArtifactEcho()
        client = TestClient(TestServer(create_app(value, inference_handler=handler)))
        await client.start_server()

        async def update(body: Mapping[str, object], scenario: str = "math"):
            return await client.post(f"/reef/scenarios/{scenario}/update", json=body)

        async def served() -> dict[str, dict[str, int]]:
            return (await (await client.get("/reef/scenarios/math/settings")).json())["served"]

        try:
            assert await served() == {"weights": {new_id: 100}}
            # Weight 0 loads an artifact beside the active one.
            beside = {new_id: 100, old_id: 0}
            loaded = await update({"served": beside, "component": older["component"]})
            assert loaded.status == 200
            assert await loaded.json() == {"scenario": "math", "served": beside}
            listed = await (await client.get("/reef/scenarios/math/artifacts")).json()
            assert [row["artifact_id"] for row in listed["artifacts"] if row["served"]] == [old_id]
            assert await served() == {"weights": beside}

            assert value.serving.set_served("math", beside) == {"served": beside}
            wait_for_serving(value)
            rows = value.coordination.served_models.read_scenario("math")
            assert rows[old_id] == ServedArtifact(old_id, "http://trainer", f"sampler:{old_id}")
            assert rows["active"].model_name == "stub-model"
            headers = {"x-reef-scenario": "math"}
            assert (await client.post("/v1/chat/completions", json=CHAT, headers=headers)).status == 200
            named = await client.post(f"/reef/scenarios/math/artifacts/{old_id}/v1/chat/completions", json=CHAT)
            assert named.status == 200
            # The active artifact answers at its artifact's URL too.
            active = await client.post(f"/reef/scenarios/math/artifacts/{new_id}/v1/chat/completions", json=CHAT)
            assert active.status == 200
            assert handler.artifact_ids == [new_id, old_id, new_id]
            # The record names the snapshot that answered.
            record_id = named.headers["x-reef-agent-record-id"]
            record = value.lifecycle.registry.get_or_create("math").records.read("math", record_id)
            assert record.artifact_id == old_id

            missing = await client.post("/reef/scenarios/math/artifacts/missing/v1/chat/completions", json=CHAT)
            assert missing.status == 404
            unknown = await client.post(f"/reef/scenarios/other/artifacts/{old_id}/v1/chat/completions", json=CHAT)
            assert unknown.status == 404
            assert not value.scenarios.has("other")
            route = await client.post(f"/reef/scenarios/math/artifacts/{old_id}/v1/models", json=CHAT)
            assert route.status == 404

            # Each refused body leaves what the scenario serves.
            for body in (
                {"component": older["component"]},
                {"served": beside, "component": ""},
                {"served": beside, "component": 1},
                {"served": beside, "component": "other"},
                {"served": {}, "component": older["component"]},
                {"served": None},
                {"served": [new_id]},
                {"served": {new_id: 90}},
                {"served": {new_id: 60, old_id: 60}},
                {"served": {new_id: 100.0}},
                {"served": {new_id: 101, old_id: -1}},
                {"served": {old_id: 100}, "traffic_weights": None},
            ):
                refused = await update(body)
                assert refused.status == 400, (body, await refused.text())
            for body in ({"served": {"missing": 100}}, {"served": {new_id: 100, "missing": 0}}):
                assert (await update(body)).status == 404, body
            assert (await update({"served": beside}, scenario="other")).status == 404
            assert await served() == {"weights": beside}

            assert value.coordination.served_models.read_scenario("math") == rows
            assert handler.artifact_ids == [new_id, old_id, new_id]
            # A mapping without the artifact stops it.
            stopped = await update({"served": {new_id: 100}})
            assert stopped.status == 200
            assert await stopped.json() == {"scenario": "math", "served": {new_id: 100}}
            listed = await (await client.get("/reef/scenarios/math/artifacts")).json()
            assert not [row for row in listed["artifacts"] if row["served"]]

            monkeypatch.setattr(Trainer, "has_pending_commit", property(lambda self: True))
            waiting = await update({"served": beside})
            assert waiting.status == 409
            wait_for_serving(value)
            assert await served() == {"weights": {new_id: 100}}
            retired = await client.post(f"/reef/scenarios/math/artifacts/{old_id}/v1/chat/completions", json=CHAT)
            assert retired.status == 404 and handler.artifact_ids == [new_id, old_id, new_id]
        finally:
            await client.close()
            value.close()

    asyncio.run(run())
