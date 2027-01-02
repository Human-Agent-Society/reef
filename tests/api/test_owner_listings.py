"""The listings over every scenario of one owner, and the pages of the same listings of one scenario."""

from __future__ import annotations

import math
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient

from reef.control.evaluations.reads.owners import OwnerEvaluations
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.http.paging import page_cursor
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE, job_kind
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.evaluations import EvaluationPosition, EvaluationStart, KeyedEvaluationStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, served, upload_live

AUTH = {"Authorization": f"Bearer {TOKEN}"}
ACME = "/reef/namespaces/acme/jobs"
RESULT = PolicyEvaluation(
    PolicyHarness("terminus-2"),
    PolicyModel("qwen", "tinker://run/sampler"),
    RolloutScores((("t1", (RolloutScore.scored(1.0),)),)),
)


def queued_job(job_id: str, scenario: str) -> NewWork:
    job = TrainingJob(
        job_id, "other", "other:base", job_data_ref(JobData(f"{scenario}:data:1")), {"lr": 1e-5}, scenario=scenario
    )
    return NewWork(JOBS_QUEUE, job_id, scenario, job_kind("other"), JobPayload.of(job).to_json())


async def read(client: TestClient, path: str, **query: Any) -> dict[str, Any]:
    response = await client.get(path, params=query, headers=AUTH)
    body = await response.json()
    assert response.status == 200, body
    assert response.headers["Cache-Control"] == "no-store"
    return body


async def pages(client: TestClient, path: str, key: str, **query: Any) -> list[dict[str, Any]]:
    """The rows of every page of ``path``."""
    rows: list[dict[str, Any]] = []
    following = None
    while True:
        page = await read(client, path, **query, **({} if following is None else {"before": following}))
        rows += page[key]
        following = page["next"]
        if following is None:
            return rows


def test_the_jobs_of_an_owner_are_the_merge_of_the_jobs_of_its_scenarios(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    for scenario, owner in (("one", "acme"), ("two", "acme"), ("three", "rival"), ("acme", None)):
        dispatcher.lifecycle.create_scenario(scenario, owner=owner)
    queue = dispatcher.coordination.work_queue
    for number, scenario in enumerate(("one", "three", "two", "one", "acme", "two", "three")):
        # Equal creation times: the cursor does not depend on them.
        queue.append(queued_job(f"job-{number}", scenario), now=100.0)
    queue.cancel(JOBS_QUEUE, "job-2", "cancelled")

    async def check(client: TestClient) -> None:
        listed = {name: await read(client, f"/reef/scenarios/{name}/jobs") for name in ("one", "two", "acme")}
        assert all(set(body) == {"scenario", "jobs"} for body in listed.values())
        merged = [{"scenario": name, **row} for name, body in listed.items() for row in body["jobs"]]
        merged.sort(key=lambda row: row["id"], reverse=True)
        assert [row["id"] for row in merged] == ["job-5", "job-4", "job-3", "job-2", "job-0"]
        for limit in (1, 2, 5, 200):
            assert await pages(client, ACME, "jobs", limit=limit) == merged
        assert [row["id"] for row in await pages(client, ACME, "jobs", state="failed")] == ["job-2"]
        assert (await read(client, "/reef/namespaces/nobody/jobs")) == {"owner": "nobody", "jobs": [], "next": None}

        # A page of one scenario is newest first; without before and limit the list stays oldest first.
        two = [row["id"] for row in listed["two"]["jobs"]]
        assert two == ["job-2", "job-5"]
        assert [row["id"] for row in await pages(client, "/reef/scenarios/two/jobs", "jobs", limit=1)] == two[::-1]
        failed = await read(client, "/reef/scenarios/two/jobs", state="failed")
        assert failed == {"scenario": "two", "jobs": listed["two"]["jobs"][:1]}

        # A job that is added and a scenario that is deleted between two pages.
        first = await read(client, ACME, limit=2)
        assert [row["id"] for row in first["jobs"]] == ["job-5", "job-4"]
        queue.append(queued_job("job-7", "one"), now=50.0)
        assert (await client.delete("/reef/scenarios/two", headers=AUTH)).status == 200
        rest = await read(client, ACME, limit=10, before=first["next"])
        assert ([row["id"] for row in rest["jobs"]], rest["next"]) == (["job-3", "job-0"], None)

    served(dispatcher, check)


@pytest.mark.parametrize("path", ["/reef/namespaces/acme/evaluations", "/reef/scenarios/one/evaluations"])
def test_a_page_of_evaluations_refuses_a_bad_limit_state_or_cursor(tmp_path: Path, path: str) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    dispatcher.lifecycle.create_scenario("one", owner="acme")
    bad_cursors = ["x", page_cursor(1), page_cursor(1, "a"), page_cursor(1.0, ""), page_cursor(1.0, "\0")]
    bad_cursors += [page_cursor(math.nan, "a"), page_cursor(math.inf, "a"), page_cursor(1.0, "\ud800")]

    async def check(client: TestClient) -> None:
        refused = [{"limit": value} for value in ("0", "-1", "x", str(2**70))]
        refused += [{"limit": "201"}] if "namespaces" in path else []
        refused += [{"state": "assigned"}] + [{"before": cursor} for cursor in bad_cursors]
        for query in refused:
            response = await client.get(path, params=query, headers=AUTH)
            assert response.status == 400, query
        assert (await client.get(path)).status == 401

    served(dispatcher, check)


@pytest.mark.parametrize("path", [ACME, "/reef/scenarios/one/jobs"])
def test_a_page_refuses_a_bad_limit_state_or_cursor(tmp_path: Path, path: str) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    dispatcher.lifecycle.create_scenario("one", owner="acme")
    bad_cursors = ["x", "!", "é", page_cursor("1"), page_cursor(1.0), page_cursor(1, 2), page_cursor(0)]
    bad_cursors += [page_cursor(2**63), page_cursor(True), "W" * 4096]

    async def check(client: TestClient) -> None:
        refused = [{"limit": value} for value in ("0", "201", "-1", "x", str(2**70))]
        refused += [{"state": "ended"}] + [{"before": cursor} for cursor in bad_cursors]
        for query in refused:
            response = await client.get(path, params=query, headers=AUTH)
            assert response.status == 400, query
        assert (await client.get(path)).status == 401

    served(dispatcher, check)


def test_the_evaluations_of_an_owner_are_the_merge_of_its_scenarios_and_load_none(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    registry = dispatcher.lifecycle.registry
    request = ArtifactEvaluationRequest("a", "harness", {"name": "terminus-2"}, task_names=("t1", "t2"))
    for scenario, owner in (("one", "acme"), ("two", "acme"), ("three", "rival")):
        dispatcher.lifecycle.create_scenario(scenario, owner=owner)

    def add(scenario: str, evaluation_id: str, created_at: float, *, start_id: str | None = None) -> None:
        start = None if start_id is None else EvaluationStart(start_id, "0" * 64, "{}")
        with dispatcher.settings.evaluation_store(scenario) as store:
            assert isinstance(store, KeyedEvaluationStore)
            store.create(
                evaluation_id=evaluation_id, owner="service", request=request, created_at=created_at, start=start
            )

    def end(scenario: str, evaluation_id: str, *, failed: bool) -> None:
        with dispatcher.settings.evaluation_store(scenario) as store:
            if failed:
                store.fail(evaluation_id, error="stopped", finished_at=100.0)
            else:
                store.finish(evaluation_id, result=RESULT, finished_at=100.0)
            store.keep_ended_progress(evaluation_id, 100.0, None)

    # Equal creation times within a scenario and across two.
    add("one", "b", 2.0, start_id="request-1")
    add("two", "a", 2.0)
    add("one", "d", 2.0)
    add("two", "e", 1.0)
    add("three", "c", 2.0)
    # Every one ends: the service fails a running evaluation without rollouts in the background.
    for scenario, evaluation_id, failed in (
        ("one", "b", True),
        ("two", "e", True),
        ("two", "a", False),
        ("one", "d", False),
        ("three", "c", True),
    ):
        end(scenario, evaluation_id, failed=failed)
    path, one = "/reef/namespaces/acme/evaluations", "/reef/scenarios/one/evaluations"

    async def check(client: TestClient) -> None:
        merged = []
        for name in ("one", "two"):
            listed = await read(client, f"/reef/scenarios/{name}/evaluations", summary="true")
            merged += [{"scenario": name, **row} for row in listed["evaluations"]]
        merged.sort(key=lambda row: (row["created_at"], row["evaluation_id"]), reverse=True)
        assert [row["evaluation_id"] for row in merged] == ["d", "b", "a", "e"]
        assert [row["start_id"] for row in merged] == [None, "request-1", None, None]
        for name in ("one", "two", "three"):
            registry.unload(name)
        for limit in (1, 2, 4, 200):
            # The second read takes the ended evaluations from memory.
            for _ in range(2):
                assert await pages(client, path, "evaluations", limit=limit) == merged
        failed = await pages(client, path, "evaluations", state="failed", limit=1)
        assert [row["evaluation_id"] for row in failed] == ["b", "e"]
        assert registry.loaded_scenarios() == ()

        # The pages of one scenario, in both forms.
        for summary in ("true", "false"):
            rows = await pages(client, one, "evaluations", limit=1, summary=summary)
            assert [row["evaluation_id"] for row in rows] == ["d", "b"]
            rows = await pages(client, one, "evaluations", state="finished", summary=summary)
            assert [row["evaluation_id"] for row in rows] == ["d"]
        assert len((await read(client, one, limit=1000))["evaluations"]) == 2

        # An evaluation that is added and a scenario that is deleted between two pages.
        first = await read(client, path, limit=1)
        add("one", "f", 3.0)
        end("one", "f", failed=False)
        assert (await client.delete("/reef/scenarios/two", headers=AUTH)).status == 200
        rest = await read(client, path, before=first["next"])
        assert ([row["evaluation_id"] for row in rest["evaluations"]], rest["next"]) == (["b"], None)
        assert (await read(client, path, limit=1))["evaluations"][0]["evaluation_id"] == "f"

    served(dispatcher, check)


def test_a_page_leaves_out_what_changes_between_its_two_reads(tmp_path: Path) -> None:
    """The keys of a page and its rows are two reads: a scenario can go, and a state can change, between them."""
    request = ArtifactEvaluationRequest("a", "harness", {"name": "terminus-2"})
    with closing(SQLiteScenarioStorage(tmp_path)) as storage, closing(memory_coordination()) as coordination:
        for scenario, evaluation_id in (("one", "a"), ("two", "b"), ("three", "c")):
            with closing(storage.open(scenario)) as session:
                session.evaluations.create(
                    evaluation_id=evaluation_id, owner="service", request=request, created_at=1.0
                )
        read_keys = storage.newest_evaluations

        def change_after_read(*args: Any, **kwargs: Any) -> Any:
            keys = read_keys(*args, **kwargs)
            storage.archive("two")
            with closing(storage.open("three")) as session:
                session.evaluations.fail("c", error="stopped", finished_at=2.0)
            return keys

        reads = OwnerEvaluations(storage, coordination.work_queue)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(storage, "newest_evaluations", change_after_read)
            rows, following = reads.page_json(("one", "two", "three"), limit=3, state="running")
        assert [row["evaluation_id"] for row in rows] == ["a"]
        # The page was full, so the client goes on after its last key, also when that row is not in the page.
        assert following == EvaluationPosition(1.0, "a")


def test_a_deleted_scenario_does_not_go_to_the_owner_with_its_name(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        dispatcher.lifecycle.create_scenario("one", owner="acme")
        directory = dispatcher.scenarios
        assert (directory.owned("acme"), directory.owned("one")) == (("one",), ())
        # Another process deleted the scenario, and this one still holds it loaded.
        dispatcher.lifecycle.registry.archive_registration("one")
        dispatcher.storage.archive("one")
        assert "one" in directory.names()
        assert (directory.owned("acme"), directory.owned("one")) == ((), ())
    finally:
        dispatcher.close()
