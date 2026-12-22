"""Raw history contracts preserve stored facts without dashboard decisions."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.records import RecordRetention
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def test_history_reads_preserve_compacted_bodies_and_isolate_scenarios(tmp_path):
    async def run():
        # The records are record items of the data store, which retention prunes.
        data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(None))
        dispatcher = assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records", data=data),
            live=LiveObjects(data_store=data),
            coordination=memory_coordination(),
        ).start()
        scenario = dispatcher.lifecycle.registry.get_or_create("one")
        other = dispatcher.lifecycle.registry.get_or_create("two")
        for name in ("consumed", "retired", "waiting"):
            scenario.records.append(
                AgentRecord.create(
                    scenario="one",
                    request_type=RequestType.INFERENCE,
                    agent_record_id=name,
                    payload={"messages": [{"role": "user", "content": "test trace"}]},
                )
            )
        other.records.append(
            AgentRecord.create(
                scenario="two",
                request_type=RequestType.INFERENCE,
                agent_record_id="other",
                payload={"secret": "other scenario"},
            )
        )
        assert isinstance(scenario.store, CommitHistoryScenarioStore)
        log = scenario.store.commit_history
        assert log is not None
        commit = CommitRecord(
            scenario="one",
            commit_number=1,
            snapshot=scenario.repository.require_current_artifact(),
            checkpoint=False,
            algorithm_state={"private_state": "not part of the public history"},
            high_water_sequence=3,
            high_water_offset=3,
            consumed_ids=frozenset({"consumed"}),
            metrics={"selected": False, "selection": {"candidate_id": "candidate-one", "reason": "regressed"}},
        )
        log.append(commit)
        log.append(replace(commit, commit_number=2, consumed_ids=frozenset()))
        before = scenario.records.count("one")
        client = TestClient(TestServer(create_app(dispatcher, tokens="inspection-test-token")))
        await client.start_server()
        headers = {"authorization": "Bearer inspection-test-token"}
        try:
            response = await client.get("/reef/scenarios/one/records")
            assert response.status == 401
            response = await client.get("/reef/scenarios/one/records?limit=2", headers=headers)
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store"
            page = await response.json()
            assert len(page["records"]) == 2
            assert all(
                "learning_state" not in r and "reason" not in r and "learning_steps" not in r for r in page["records"]
            )
            contract = await (await client.get("/reef/scenarios/one/contract", headers=headers)).json()
            assert "historical_decisions_available" not in contract
            assert "training_mode" in contract
            # The route gives the jobs class name under ``jobs`` only: its older names were removed (RFC #1918).
            assert contract["jobs"] and "sample2job" not in contract and "processor" not in contract
            assert contract["report_schema"] is None
            commits = await (await client.get("/reef/scenarios/one/commits?limit=1", headers=headers)).json()
            assert commits["commits"][0]["consumed_ids"] == ["consumed"]
            assert commits["commits"][0]["metrics"] == commit.metrics
            assert "algorithm_state" not in commits["commits"][0]
            assert commits["next_after_commit_number"] == 1
            tail_commits = await (
                await client.get("/reef/scenarios/one/commits?after_commit_number=1&limit=1", headers=headers)
            ).json()
            assert tail_commits["commits"][0]["commit_number"] == 2
            assert tail_commits["next_after_commit_number"] is None
            for record_id, expected in (("consumed", [1]), ("retired", []), ("waiting", []), ("other", [])):
                filtered = await (
                    await client.get(f"/reef/scenarios/one/commits?record_id={record_id}", headers=headers)
                ).json()
                assert [c["commit_number"] for c in filtered["commits"]] == expected
            assert (await client.get("/reef/scenarios/one/commits")).status == 401
            assert (await client.get("/reef/scenarios/missing/commits", headers=headers)).status == 404
            assert (await (await client.get("/reef/scenarios/two/commits", headers=headers)).json())["commits"] == []
            for query in (
                "limit=0",
                "limit=101",
                "after_commit_number=-1",
                "after_commit_number=oops",
                "record_id=",
                "&".join(["record_id=x"] * 101),
            ):
                assert (await client.get(f"/reef/scenarios/one/commits?{query}", headers=headers)).status == 400
            assert "payload" not in page["records"][0]
            response = await client.get(
                f'/reef/scenarios/one/records?after_sequence={page["next_after_sequence"]}', headers=headers
            )
            tail = await response.json()
            assert [r["agent_record_id"] for r in tail["records"]] == ["waiting"]
            assert tail["next_after_sequence"] is None
            response = await client.get("/reef/scenarios/one/records/consumed", headers=headers)
            assert response.status == 200
            assert (await response.json())["payload"]["messages"][0]["content"] == "test trace"
            for route in (
                "/reef/scenarios/one/records/other",
                "/reef/scenarios/two/records/consumed",
                "/reef/scenarios/missing/records",
            ):
                assert (await client.get(route, headers=headers)).status == 404
            for query in ("limit=0", "limit=101", "after_sequence=-1", "after_sequence=oops"):
                assert (await client.get(f"/reef/scenarios/one/records?{query}", headers=headers)).status == 400
            dispatcher.lifecycle.prune_record_archives(RecordRetention(max_bytes=1))
            assert (await client.get("/reef/scenarios/one/records/consumed", headers=headers)).status == 404
            assert before == 3
            assert scenario.records.count("one") == 0
            durable = await (
                await client.get("/reef/scenarios/one/commits?record_id=consumed", headers=headers)
            ).json()
            assert durable["commits"][0]["consumed_ids"] == ["consumed"]
        finally:
            await client.close()
            dispatcher.close()

    asyncio.run(run())


def test_record_list_filters_by_request_type(tmp_path):
    async def run():
        dispatcher = assemble_dispatcher(
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
        ).start()
        scenario = dispatcher.lifecycle.registry.get_or_create("one")
        for name, request_type in (
            ("turn-1", RequestType.INFERENCE),
            ("ask-1", RequestType.REPORT),
            ("turn-2", RequestType.INFERENCE),
            ("ask-2", RequestType.REPORT),
            ("ask-3", RequestType.REPORT),
        ):
            payload = {"score": 1.0} if request_type is RequestType.REPORT else {"messages": []}
            scenario.records.append(
                AgentRecord.create(scenario="one", request_type=request_type, agent_record_id=name, payload=payload)
            )
        client = TestClient(TestServer(create_app(dispatcher, tokens="inspection-test-token")))
        await client.start_server()
        headers = {"authorization": "Bearer inspection-test-token"}
        try:
            first = await (
                await client.get("/reef/scenarios/one/records?request_type=report&limit=2", headers=headers)
            ).json()
            assert [r["agent_record_id"] for r in first["records"]] == ["ask-1", "ask-2"]
            tail = await (
                await client.get(
                    f'/reef/scenarios/one/records?request_type=report&after_sequence={first["next_after_sequence"]}',
                    headers=headers,
                )
            ).json()
            assert [r["agent_record_id"] for r in tail["records"]] == ["ask-3"]
            assert tail["next_after_sequence"] is None
            everything = await (await client.get("/reef/scenarios/one/records", headers=headers)).json()
            assert len(everything["records"]) == 5
            response = await client.get("/reef/scenarios/one/records?request_type=bogus", headers=headers)
            assert response.status == 400
        finally:
            await client.close()
            dispatcher.close()

    asyncio.run(run())
