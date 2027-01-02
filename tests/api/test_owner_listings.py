"""The listings over every scenario of one owner, and the pages of the same listings of one scenario."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient

from reef.core.http.paging import page_cursor
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE, job_kind
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from tests.support.job_data import job_data_ref
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, served, upload_live

AUTH = {"Authorization": f"Bearer {TOKEN}"}
ACME = "/reef/namespaces/acme/jobs"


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
