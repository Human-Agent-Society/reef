"""The script's client of the generation service: its calls, the pages of publications and the download of a task."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from recipes.beta.continual_envs.recipe.src import service as service_module
from recipes.beta.continual_envs.recipe.src.service import GenerationService, Publication, RefusedError, ServiceError
from reef.storage.data.local_tasks import TaskDirectoryDigest
from tests.support.served_app import Served

RUN = {"id": "run-1", "state": "queued", "error": None}
SIGNED = "/downloads/task"


def row(name: str, item: str, *, without_flags: bool = False) -> dict[str, str]:
    """The publication of a task that holds one ``instruction.md``, with the digest that Reef computes."""
    digest = TaskDirectoryDigest(name)
    data = b"Solve it.\n"
    digest.add_file("instruction.md", len(data), 0o644)
    digest.update(data)
    value = digest.content.hexdigest() if without_flags else digest.hexdigest()
    return {"run_id": "run-1", "stage": "tasks", "item_id": item, "name": name, "digest": value}


def archive(name: str, data: bytes = b"Solve it.\n", *, link: bool = False) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        member = tarfile.TarInfo(f"{name}/instruction.md")
        if link:
            member.type, member.linkname = tarfile.SYMTYPE, "other.md"
        else:
            member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


@pytest.fixture
def platform(monkeypatch):
    """Serve queued responses and observe the method, raw path, credentials and JSON sent over HTTP."""
    monkeypatch.setenv("no_proxy", "*")
    replies = []
    asked = []

    async def respond(request: web.Request) -> web.Response:
        payload = await request.json() if request.can_read_body else None
        asked.append((request.method, request.raw_path, request.headers.get("Authorization"), payload))
        if not replies:
            return web.Response(status=400, text="unexpected request")
        status, body = replies.pop(0)
        if status == 302:
            return web.Response(status=status, headers={"Location": body})
        if isinstance(body, bytes):
            return web.Response(status=status, body=body)
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", respond)
    server = Served(app)
    try:
        yield GenerationService(f"http://127.0.0.1:{server.port}", "rft_1"), replies, asked
    finally:
        server.close()


@pytest.mark.integration
def test_a_start_sends_its_source_and_leaves_out_empty_targets(platform) -> None:
    service, replies, asked = platform
    replies.extend([(202, RUN), (202, RUN)])
    body = {"request_id": "r", "spec": "failures", "generator": "tw", "params": {"per_failure": 2}}
    source = {"name": "traffic", "kind": "records", "id": "generation-00000", "files": {"a/session.json": "{}"}}
    run = service.start(**body, source=source, targets={})
    assert (run.run_id, run.state, run.ended) == ("run-1", "queued", False)
    service.start(**body, source=source, targets={"tasks": 4})
    (method, url, authorization, first), (_, _, _, second) = asked
    assert (method, url) == ("POST", "/api/v1/generation/runs")
    assert authorization == "Bearer rft_1"
    assert first == {**body, "sources": [source]} and second == {**first, "targets": {"tasks": 4}}


@pytest.mark.integration
def test_a_refusal_names_its_status_and_is_not_asked_again(platform) -> None:
    service, replies, asked = platform
    replies.append((401, b"no token"))
    with pytest.raises(RefusedError, match=r"was refused \(401\): no token") as refusal:
        service.run("run-1")
    assert refusal.value.status == 401 and len(asked) == 1


@pytest.mark.integration
def test_the_publications_are_read_over_every_page(platform) -> None:
    service, replies, asked = platform
    replies.extend(
        [
            (200, {"publications": [row("b", "2")], "next": "opaque page"}),
            (200, {"publications": [row("a", "1")], "next": None}),
        ]
    )
    assert [task.name for task in service.publications("run-1", "tasks")] == ["a", "b"]
    address = "/api/v1/generation/runs/run-1/publications?stage=tasks&limit=500"
    assert [request[1] for request in asked] == [address, f"{address}&after=opaque+page"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("pages", "error"),
    [
        ([{"items": [], "next": None}], "incomplete page"),
        ([{"publications": []}], "incomplete page"),
        ([{"publications": [row("a", "1") | {"run_id": "other"}], "next": None}], "another run or build stage"),
        ([{"publications": [row("a", "1") | {"stage": "other"}], "next": None}], "another run or build stage"),
        ([{"publications": [row("a", "1"), row("b", "1")], "next": None}], "repeat a build item"),
        ([{"publications": [row("a", "1") | {"name": "../a"}], "next": None}], "directory name"),
        ([{"publications": [row("a", "1") | {"digest": "1"}], "next": None}], "digest of its files"),
        ([{"publications": [], "next": following} for following in ("z", "a", "z")], "did not advance"),
    ],
)
def test_a_wrong_page_of_publications_is_a_service_error(platform, pages: list[dict[str, Any]], error: str) -> None:
    service, replies, _ = platform
    replies.extend((200, page) for page in pages)
    with pytest.raises(ServiceError, match=error):
        service.publications("run-1", "tasks")


@pytest.mark.integration
@pytest.mark.parametrize("without_flags", [False, True])
@pytest.mark.parametrize("is_signed", [False, True])
def test_a_task_downloads_its_published_files(platform, tmp_path: Path, without_flags: bool, is_signed: bool) -> None:
    task = Publication(**row("one", "seed-1", without_flags=without_flags))
    service, replies, asked = platform
    if is_signed:
        replies.append((302, SIGNED))
    replies.append((200, archive("one")))
    assert (service.download(task, tmp_path) / "instruction.md").read_bytes() == b"Solve it.\n"
    path = f"/api/v1/generation/runs/run-1/items/tasks/seed-1/archive/{task.digest}"
    assert asked[0][:3] == ("GET", path, "Bearer rft_1")
    # The access token goes to the Platform alone.
    assert [request[1:3] for request in asked[1:]] == ([(SIGNED, None)] if is_signed else [])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ((403, b""), "has no download: 403"),
        ((200, archive("one", b"Changed.\n")), "do not match its publication"),
        ((200, archive("other")), "holds another directory"),
        ((200, archive("one", link=True)), "is not a task"),
        ((200, b"not a tar.gz"), "is not a task"),
    ],
)
def test_a_download_of_other_files_leaves_no_task(
    platform, tmp_path: Path, answer: tuple[int, bytes], error: str
) -> None:
    service, replies, _ = platform
    replies.extend([(302, SIGNED), answer])
    with pytest.raises(ServiceError, match=error):
        service.download(Publication(**row("one", "seed-1")), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.integration
def test_a_call_ends_after_its_last_try(platform, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "RETRY_SECONDS", 0.0)
    service, replies, asked = platform
    replies.extend([(503, b"unavailable")] * service_module.ATTEMPTS)
    with pytest.raises(service_module.ServiceDownError, match="answered 503"):
        service.run("run-1")
    assert len(asked) == service_module.ATTEMPTS
    assert not replies
