"""The script's client of the generation service: its calls, the pages of publications and the download of a task."""

from __future__ import annotations

import http.client
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from recipes.beta.continual_envs.recipe.src import service as service_module
from recipes.beta.continual_envs.recipe.src.service import GenerationService, Publication, RefusedError, ServiceError
from reef.storage.data.local_tasks import TaskDirectoryDigest

URL = "http://platform.test"
RUN = {"id": "run-1", "state": "queued", "error": None}
SIGNED = "http://downloads.test/task"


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


class Answers(GenerationService):
    """The client over ``answers``, one ``(status, body)`` for each request in turn, in place of a connection. ``asked``
    holds the method, the URL, the headers and the body of each request."""

    def __init__(self, *answers: tuple[int, Any]) -> None:
        super().__init__(URL, "rft_1")
        self.answers = list(answers)
        self.asked: list[tuple[str, str, dict[str, str], Any]] = []

    def fetch(self, url, headers, *, method="GET", data=None):
        self.asked.append((method, url, dict(headers), None if data is None else json.loads(data)))
        status, body = self.answers.pop(0)
        found = http.client.HTTPMessage()
        if status == 302:
            found["Location"], body = body, b""
        return status, found, body if isinstance(body, bytes) else json.dumps(body).encode()


@pytest.mark.unit
def test_a_start_sends_its_source_and_leaves_out_empty_targets() -> None:
    service = Answers((202, RUN), (202, RUN))
    body = {"request_id": "r", "spec": "failures", "generator": "tw", "params": {"per_failure": 2}}
    source = {"name": "traffic", "kind": "records", "id": "generation-00000", "files": {"a/session.json": "{}"}}
    run = service.start(**body, source=source, targets={})
    assert (run.run_id, run.state, run.ended) == ("run-1", "queued", False)
    service.start(**body, source=source, targets={"tasks": 4})
    (method, url, headers, first), (_, _, _, second) = service.asked
    assert (method, url) == ("POST", f"{URL}/api/v1/generation/runs")
    assert headers["Authorization"] == "Bearer rft_1"
    assert first == {**body, "sources": [source]} and second == {**first, "targets": {"tasks": 4}}


@pytest.mark.unit
def test_a_refusal_names_its_status_and_is_not_asked_again() -> None:
    service = Answers((401, b"no token"))
    with pytest.raises(RefusedError, match=r"was refused \(401\): no token") as refusal:
        service.run("run-1")
    assert refusal.value.status == 401 and len(service.asked) == 1


@pytest.mark.unit
def test_the_publications_are_read_over_every_page() -> None:
    service = Answers(
        (200, {"publications": [row("b", "2")], "next": "opaque page"}),
        (200, {"publications": [row("a", "1")], "next": None}),
    )
    assert [task.name for task in service.publications("run-1", "tasks")] == ["a", "b"]
    address = f"{URL}/api/v1/generation/runs/run-1/publications?stage=tasks&limit=500"
    assert [asked[1] for asked in service.asked] == [address, f"{address}&after=opaque+page"]


@pytest.mark.unit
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
def test_a_wrong_page_of_publications_is_a_service_error(pages: list[dict[str, Any]], error: str) -> None:
    with pytest.raises(ServiceError, match=error):
        Answers(*((200, page) for page in pages)).publications("run-1", "tasks")


@pytest.mark.unit
@pytest.mark.parametrize("without_flags", [False, True])
@pytest.mark.parametrize("is_signed", [False, True])
def test_a_task_downloads_its_published_files(tmp_path: Path, without_flags: bool, is_signed: bool) -> None:
    task = Publication(**row("one", "seed-1", without_flags=without_flags))
    service = Answers(*([(302, SIGNED)] if is_signed else []), (200, archive("one")))
    assert (service.download(task, tmp_path) / "instruction.md").read_bytes() == b"Solve it.\n"
    path = f"/api/v1/generation/runs/run-1/items/tasks/seed-1/archive/{task.digest}"
    assert service.asked[0][:3] == ("GET", URL + path, {"Authorization": "Bearer rft_1"})
    # The access token goes to the Platform alone.
    assert [asked[1:3] for asked in service.asked[1:]] == ([(SIGNED, {})] if is_signed else [])


@pytest.mark.unit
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
def test_a_download_of_other_files_leaves_no_task(tmp_path: Path, answer: tuple[int, bytes], error: str) -> None:
    with pytest.raises(ServiceError, match=error):
        Answers((302, SIGNED), answer).download(Publication(**row("one", "seed-1")), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_a_call_ends_after_its_last_try(monkeypatch: pytest.MonkeyPatch) -> None:
    class Down(GenerationService):
        tries = 0

        def fetch(self, url, headers, *, method="GET", data=None):
            self.tries += 1
            raise service_module.ServiceDownError("answered 503")

    monkeypatch.setattr(service_module, "RETRY_SECONDS", 0.0)
    service = Down(URL, "rft_1")
    with pytest.raises(service_module.ServiceDownError):
        service.run("run-1")
    assert service.tries == service_module.ATTEMPTS
