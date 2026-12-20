"""The generation service on Reef Platform's generation API: its calls, its retries, and the task downloads."""

from __future__ import annotations

import asyncio
import io
import tarfile
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from recipes.beta.continual_envs import generation_service
from recipes.beta.continual_envs.generation_service import (
    GenerationRefusedError,
    GenerationServiceError,
    PlatformGenerationService,
    PublishedTask,
)
from reef.storage.data.local_tasks import TaskDirectoryDigest

RUN = {"id": "run-1", "state": "queued", "error": None, "created_at": 1700000000.5}


def receipt(name: str, item: str, *, legacy: bool = False) -> dict:
    digest = TaskDirectoryDigest(name)
    data = b"Solve it.\n"
    digest.add_file("instruction.md", len(data), 0o644)
    digest.update(data)
    return {
        "item_id": item,
        "stage": "tasks",
        "run_id": "run-1",
        "name": name,
        "digest": digest.content.hexdigest() if legacy else digest.hexdigest(),
    }


def task_archive(name: str, data: bytes = b"Solve it.\n") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        member = tarfile.TarInfo(f"{name}/instruction.md")
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


class FakePlatform:
    """The generation routes of the Platform. ``failures`` 503 answers come before the first good one of a call.
    With ``direct``, the Platform sends a task's archive itself, else a redirect to its signed download."""

    def __init__(self, failures: int = 0, direct: bool = False) -> None:
        self.failures = failures
        self.direct = direct
        self.calls: list[tuple[str, str, dict[str, str], object]] = []

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_route("*", "/api/v1/generation/{path:.*}", self.generation)
        app.router.add_get("/downloads/{revision}/{name}", self.signed)
        return app

    async def generation(self, request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else None
        self.calls.append((request.method, request.path, dict(request.query), body))
        if request.headers.get("Authorization") != "Bearer rft_1":
            return web.Response(status=401, text="no token")
        if self.failures:
            self.failures -= 1
            return web.Response(status=503, text="the Cell restarts")
        path = request.match_info["path"]
        if path == "runs" and request.method == "POST":
            return web.json_response(RUN, status=202)
        if path == "runs/run-1/publications":
            if "after" not in request.query:
                return web.json_response(
                    {"publications": [receipt("fail-000000000002__b", "seed-2", legacy=True)], "next": "opaque-page"}
                )
            return web.json_response({"publications": [receipt("fail-000000000001__a", "seed-1")], "next": None})
        for name, item in (("fail-000000000001__a", "seed-1"), ("fail-000000000002__b", "seed-2")):
            digest = receipt(name, item, legacy=item == "seed-2")["digest"]
            if path == f"runs/run-1/items/tasks/{item}/archive/{digest}":
                if self.direct:
                    return web.Response(body=task_archive(name), content_type="application/gzip")
                raise web.HTTPFound(str(request.url.with_path(f"/downloads/{digest}/{name}").with_query({})))
        if path == "runs/run-1/cancel":
            return web.json_response(RUN | {"state": "cancelled"})
        return web.json_response(RUN)

    async def signed(self, request: web.Request) -> web.Response:
        # A signed address takes no token: the service must not send it there.
        if "Authorization" in request.headers or request.match_info["name"] == "missing":
            return web.Response(status=403)
        return web.Response(body=task_archive(request.match_info["name"]))


def served(platform: FakePlatform, work: Callable[[PlatformGenerationService], Awaitable[object]]) -> object:
    async def run() -> object:
        server = TestServer(platform.app())
        await server.start_server()
        try:
            return await work(PlatformGenerationService(str(server.make_url("")), "rft_1"))
        finally:
            await server.close()

    return asyncio.run(run())


@pytest.fixture(autouse=True)
def no_wait(monkeypatch) -> None:
    monkeypatch.setattr(generation_service, "RETRY_SECONDS", 0.0)


def test_a_run_starts_with_its_sources_and_is_read_back() -> None:
    platform = FakePlatform()

    async def work(service: PlatformGenerationService) -> object:
        sources = [{"name": "traffic", "kind": "records", "id": "generation-00000", "files": {"r/session.json": "{}"}}]
        started = await service.start(
            request_id="attempt-1", spec="terminal-failures", generator="tw", sources=sources, params={}, targets={}
        )
        return started, await service.run("run-1")

    started, read = served(platform, work)
    assert (started.run_id, started.state, started.created_at, started.ended) == (
        "run-1",
        "queued",
        1700000000.5,
        False,
    )
    assert read.state == "queued"
    method, path, _, body = platform.calls[0]
    assert (method, path) == ("POST", "/api/v1/generation/runs")
    assert body == {
        "request_id": "attempt-1",
        "spec": "terminal-failures",
        "generator": "tw",
        "sources": [
            {"name": "traffic", "kind": "records", "id": "generation-00000", "files": {"r/session.json": "{}"}}
        ],
        "params": {},
    }


def test_the_published_tasks_of_a_run_are_read_over_every_page() -> None:
    platform = FakePlatform()
    names = served(platform, lambda service: service.published_tasks("run-1", "tasks"))
    # Both tasks still belong to the first run after another run changes the current items.
    assert [task.name for task in names] == ["fail-000000000001__a", "fail-000000000002__b"]
    assert [call[2] for call in platform.calls] == [
        {"stage": "tasks", "limit": "500"},
        {"stage": "tasks", "limit": "500", "after": "opaque-page"},
    ]


@pytest.mark.parametrize(("following", "error"), [(None, False), ("z", True)])
def test_item_cursors_are_opaque_and_a_cycle_stops(following, error):
    class Pages(PlatformGenerationService):
        async def call(self, method, path, *, query):
            return {"publications": [], "next": {None: "z", "z": "a", "a": following}[query.get("after")]}

    collect = Pages("http://example.test", "token").published_tasks("run-1", "tasks")
    if error:
        with pytest.raises(GenerationServiceError, match="cursor did not advance"):
            asyncio.run(collect)
    else:
        assert asyncio.run(collect) == ()


@pytest.mark.parametrize(
    ("page", "error"),
    [
        ({"items": [], "next": None}, "incomplete publication page"),
        ({"publications": []}, "incomplete publication page"),
        ({"publications": [receipt("a", "1") | {"run_id": "other"}], "next": None}, "another run or build stage"),
        ({"publications": [receipt("a", "1") | {"stage": "other"}], "next": None}, "another run or build stage"),
        ({"publications": [receipt("a", "1"), receipt("b", "1")], "next": None}, "repeated a build item"),
    ],
)
def test_incomplete_or_misattributed_publication_pages_stop_collection(page, error):
    class Pages(PlatformGenerationService):
        async def call(self, method, path, *, query):
            return page

    with pytest.raises(GenerationServiceError, match=error):
        asyncio.run(Pages("http://example.test", "token").published_tasks("run-1", "tasks"))


def test_a_read_and_a_keyed_start_are_tried_again_after_a_failure_that_can_pass() -> None:
    platform = FakePlatform(failures=2)
    assert served(platform, lambda service: service.run("run-1")).run_id == "run-1"
    assert len(platform.calls) == 3
    platform = FakePlatform(failures=generation_service.ATTEMPTS)
    with pytest.raises(GenerationServiceError, match="answered 503: the Cell restarts"):
        served(platform, lambda service: service.run("run-1"))
    # The service gives the run of an earlier start with the same request ID, so a start is safe to send again.
    platform = FakePlatform(failures=1)
    started = served(
        platform,
        lambda service: service.start(request_id="r-1", spec="s", generator="g", sources=[], params={}, targets={}),
    )
    assert started.run_id == "run-1" and [call[3]["request_id"] for call in platform.calls] == ["r-1", "r-1"]


@pytest.mark.parametrize("status", [400, 401, 499])
def test_a_refusal_status_is_a_whole_number_in_range(status: int) -> None:
    assert GenerationRefusedError("POST", "/runs", status, "no").status == status


@pytest.mark.parametrize("status", [399, 500, 400.5, 499.5, "400", True, None])
def test_a_refusal_status_outside_the_whole_numbers_in_range_is_a_value_error(status: object) -> None:
    with pytest.raises(ValueError, match="a refusal has a status from 400 to 499"):
        GenerationRefusedError("POST", "/runs", status, "no")  # type: ignore[arg-type]


def test_an_answer_of_500_or_more_is_a_service_error_not_a_refusal() -> None:
    with pytest.raises(GenerationServiceError, match=r"failed \(503\)") as failure:
        generation_service.answer("POST", "/runs", 503, "the Cell restarts")
    assert not isinstance(failure.value, GenerationRefusedError)


def test_a_refusal_is_not_tried_again() -> None:
    async def work(service: PlatformGenerationService) -> object:
        service.headers = {"Authorization": "Bearer wrong"}
        return await service.run("run-1")

    platform = FakePlatform()
    with pytest.raises(GenerationRefusedError, match=r"was refused \(401\): no token") as refusal:
        served(platform, work)
    assert refusal.value.status == 401
    assert len(platform.calls) == 1


def test_each_publication_downloads_its_receipted_revision(tmp_path: Path) -> None:
    platform = FakePlatform()
    publications = served(platform, lambda service: service.published_tasks("run-1", "tasks"))
    for published in publications:
        path = served(platform, lambda service, item=published: service.download_task(item, tmp_path))
        assert (path / "instruction.md").read_bytes() == b"Solve it.\n"


def test_an_expired_download_leaves_no_task_directory(tmp_path: Path, monkeypatch) -> None:
    platform = FakePlatform()
    published, _ = served(platform, lambda service: service.published_tasks("run-1", "tasks"))

    async def expired(self, request):
        return web.Response(status=403)

    monkeypatch.setattr(FakePlatform, "signed", expired)
    with pytest.raises(GenerationServiceError, match="answered 403"):
        served(platform, lambda service: service.download_task(published, tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_a_signed_response_with_other_bytes_is_not_published(tmp_path: Path, monkeypatch) -> None:
    platform = FakePlatform()
    published, _ = served(platform, lambda service: service.published_tasks("run-1", "tasks"))

    async def changed(self, request):
        return web.Response(body=task_archive(published.name, b"Changed.\n"))

    monkeypatch.setattr(FakePlatform, "signed", changed)
    with pytest.raises(GenerationServiceError, match="do not match its publication"):
        served(platform, lambda service: service.download_task(published, tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_a_task_downloads_from_the_platform_itself(tmp_path: Path) -> None:
    platform = FakePlatform(direct=True)
    _, published = served(platform, lambda service: service.published_tasks("run-1", "tasks"))
    path = served(platform, lambda service: service.download_task(published, tmp_path))
    assert (path / "instruction.md").read_text() == "Solve it.\n"


def test_an_archive_with_another_directory_is_refused(tmp_path: Path, monkeypatch) -> None:
    async def other(self: FakePlatform, request: web.Request) -> web.Response:
        return web.Response(body=task_archive("other-task"))

    platform = FakePlatform()
    published, _ = served(platform, lambda service: service.published_tasks("run-1", "tasks"))
    monkeypatch.setattr(FakePlatform, "signed", other)
    with pytest.raises(GenerationServiceError, match="holds another directory"):
        served(platform, lambda service: service.download_task(published, tmp_path))


def linked_archive(name: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        link = tarfile.TarInfo(f"{name}/instruction.md")
        link.type, link.linkname = tarfile.SYMTYPE, "other.md"
        tar.addfile(link)
    return buffer.getvalue()


@pytest.mark.parametrize("archive", ["link", "unreadable"])
def test_an_archive_that_is_not_a_task_is_a_download_failure(tmp_path: Path, archive: str) -> None:
    published = PublishedTask(**receipt("fail-000000000001__a", "seed-1"))
    data = linked_archive(published.name) if archive == "link" else b"not a tar.gz"
    # The generator leaves a task whose download fails for a later collection, and goes on.
    with pytest.raises(GenerationServiceError, match="is not a task"):
        published.unpack(data, tmp_path)
    assert list(tmp_path.iterdir()) == []
