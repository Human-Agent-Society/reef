"""The digest of an item as its ``ETag``, ``If-Match`` on a task's files, and ``digest`` on downloads (RFCs #1557,
#1559)."""

from __future__ import annotations

import io
import re
import tarfile
from pathlib import Path
from urllib.parse import urlencode

from aiohttp import ClientResponse
from aiohttp.test_utils import TestClient

from tests.support.task_uploads import AUTH, GZIP, archive, create_scenario, stored_task, tasks_url
from tests.support.trajectory_uploads import dispatcher_for, served

ITEM = "/reef/namespaces/s/data/task-a"
FILES = "/reef/namespaces/s/data/tasks/task-a"
DOWNLOAD = f"{ITEM}/archive"


def etag(response: ClientResponse) -> str:
    assert response.status == 200
    digest = re.fullmatch(r'"([0-9a-f]{64})"', response.headers["ETag"])
    assert digest is not None, response.headers["ETag"]
    return digest[1]


async def refused(response: ClientResponse) -> None:
    assert response.status == 412, await response.text()
    error = (await response.json())["error"]
    assert (error["code"], error["retryable"]) == ("precondition_failed", False)
    assert "ETag" not in response.headers


async def created_task(client: TestClient, tmp_path: Path) -> str:
    """Create ``task-a`` for the scenario ``s`` and return the digest that a read gives."""
    await create_scenario(client)
    made = await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "task-a"))
    assert made.status == 201, await made.text()
    return etag(await client.get(ITEM, headers=AUTH))


def test_a_replace_with_if_match_writes_only_over_the_version_that_was_read(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)
    second, third = (stored_task(dispatcher, tmp_path, "task-a", port) for port in (9001, 9002))

    async def check(client: TestClient) -> None:
        first = await created_task(client, tmp_path)
        assert first == (await (await client.get(ITEM, headers=AUTH)).json())["digest"]

        async def put(digest: str, match: str) -> ClientResponse:
            return await client.put(FILES, headers={**AUTH, "If-Match": match}, json={"digest": digest})

        # B, then C, then a repeat of B with its old condition: C stays.
        assert etag(await put(second, f'"{first}"')) == second
        assert etag(await put(third, f'"{second}"')) == third
        store = dispatcher.data.store
        before = [use.sequence for use in store.uses.page("s", "s", kinds=("task",))]
        await refused(await put(second, f'"{first}"'))
        body = archive(tmp_path, "task-a", port=9300)
        await refused(await client.put(FILES, headers={**GZIP, "If-Match": f'"{first}"'}, data=body))
        assert store.read("s", "task-a").digest == third
        assert [use.sequence for use in store.uses.page("s", "s", kinds=("task",))] == before

        for bad in (third, f'W/"{third}"', "*", '""', '"abc"', f'"{third}", "{first}"', f'"{third.upper()}x"'):
            assert (await put(second, bad)).status == 400, bad
        twice = [*AUTH.items(), ("If-Match", f'"{third}"'), ("If-Match", f'"{first}"')]
        assert (await client.put(FILES, headers=twice, json={"digest": second})).status == 400
        assert store.read("s", "task-a").digest == third

        uploaded = await client.put(FILES, headers={**GZIP, "If-Match": f'"{third}"'}, data=body)
        assert etag(uploaded) == store.read("s", "task-a").digest == (await uploaded.json())["item"]["digest"]

        assert (await client.delete(ITEM, headers=AUTH)).status == 200
        await refused(await put(second, f'"{etag(uploaded)}"'))
        assert (await client.put(FILES, headers=AUTH, json={"digest": second})).status == 404

    served(dispatcher, check)


def test_a_download_bound_to_a_digest_never_gives_another_version(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)
    second = stored_task(dispatcher, tmp_path, "task-a", 9001)

    async def check(client: TestClient) -> None:
        first = await created_task(client, tmp_path)
        bound = f"{DOWNLOAD}?digest={first}"
        for method in (client.head, client.get):
            assert etag(await method(bound, headers=AUTH)) == first
        link = (await (await client.get(f"{bound}&signed=1", headers=AUTH)).json())["url"]
        live = (await (await client.get(f"{DOWNLOAD}?signed=1", headers=AUTH)).json())["url"]
        assert etag(await client.get(link)) == first

        # The signature covers the digest: it cannot be dropped, changed or added.
        plain = link.replace(f"digest={first}&", "").replace(f"&digest={first}", "")
        assert plain != link
        for changed in (plain, link.replace(first, second), f"{live}&digest={first}"):
            assert (await client.get(changed)).status == 401, changed

        replaced = await client.put(FILES, headers=AUTH, json={"digest": second})
        assert etag(replaced) == second
        await refused(await client.get(link))
        await refused(await client.get(bound, headers=AUTH))
        await refused(await client.get(f"{bound}&signed=1", headers=AUTH))
        # Access comes first: a caller without it learns nothing about the digest.
        for digest in (first, second):
            assert (await client.get(f"{DOWNLOAD}?digest={digest}&signed=1")).status == 401

        # A link without a digest follows the item, and its ETag says which version came.
        response = await client.get(live)
        assert etag(response) == second
        with tarfile.open(fileobj=io.BytesIO(await response.read())) as tar:
            files = {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}
        directory = dispatcher.data.store.task_path(dispatcher.data.store.read("s", "task-a"))
        assert files == {
            f"task-a/{path.relative_to(directory)}": path.read_bytes()
            for path in directory.rglob("*")
            if path.is_file()
        }

        for query in ({"digest": ""}, {"digest": "abc"}, {"digest": "", "signed": "1"}):
            assert (await client.get(f"{DOWNLOAD}?{urlencode(query)}", headers=AUTH)).status == 400, query
        missing = f"/reef/namespaces/s/data/missing/archive?digest={first}"
        assert (await client.get(missing, headers=AUTH)).status == 404
        assert (await client.get(f"{missing}&signed=1", headers=AUTH)).status == 404

    served(dispatcher, check)
