"""Exercise the public service at its request and response boundaries."""

import asyncio
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.routes.data import archive_response
from reef.control.api.routes.evaluations import register_rollout_reads
from reef.control.api.routes.scenarios import register_scenario_changes
from reef.control.data_access import DataAccess
from reef.control.operations.data_sets import restore_items
from reef.control.operations.data_transfer import ItemArchive
from reef.core.errors import InternalError
from reef.core.http.payload import query_int, read_body, read_object
from reef.core.http.web import service_application
from reef.deploy.server.startup import StagedDirectories
from reef.storage.staging import STAGING_DIRECTORY

pytestmark = pytest.mark.property


@given(cursor=st.integers(min_value=2**63), item=st.one_of(st.just({}), st.just([])))
@example(cursor=2**63, item=[])
def test_query_integers_fit_sqlite_exactly_and_invalid_restore_ids_never_reach_storage(cursor, item):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(":memory:")) as db:
        for value in (2**63 - 1, -(2**63), cursor % (2**63), -(cursor % (2**63))):
            parsed = query_int(SimpleNamespace(query={"after": str(value)}), "after", 0)
            assert db.execute("SELECT ?", (parsed,)).fetchone() == (value,)
        for value in (cursor, -cursor - 1):
            with pytest.raises(OverflowError):
                db.execute("SELECT ?", (value,))
            with pytest.raises(web.HTTPBadRequest, match="Bad Request"):
                query_int(SimpleNamespace(query={"after": str(value)}), "after", 0)

    with pytest.raises(ValueError, match="non-empty string"):
        restore_items(None, "owner", {"ids": [item]})


@given(limit=st.integers(5, 50), failure=st.sampled_from([RuntimeError, InternalError]))
@example(limit=7, failure=InternalError)
@example(limit=5, failure=RuntimeError)
@settings(deadline=None, max_examples=8)
def test_rejected_and_failed_json_writes_preserve_the_next_request_and_never_share_error_ids(limit, failure):
    async def handle(request):
        value = await read_object(request.clone(client_max_size=limit))
        if "ok" in request.query:
            return web.json_response(value)
        raise failure("private detail")

    async def run():
        app = service_application()
        app.router.add_post("/write", handle)
        async with TestClient(TestServer(app)) as client:
            crash = await client.post("/write", json={})
            assert crash.status == 500
            body = await crash.json()
            assert body["request_id"] == crash.headers["X-Request-ID"]
            assert body["error"]["code"] == "internal_error"
            assert "private detail" not in str(body)
            large = await client.post("/write", json={"text": "a" * limit})
            assert large.status == 413
            error = await large.json()
            assert error["error"]["details"] == {"max_body_bytes": limit}
            valid = await client.post(
                "/write?ok", data=b"{}" + b" " * (limit - 2), headers={"Content-Type": "application/json"}
            )
            assert valid.status == 200 and await valid.json() == {}
            assert error["request_id"] == large.headers["X-Request-ID"] != body["request_id"]

    asyncio.run(run())


@settings(deadline=None, max_examples=6)
@given(st.binary(min_size=1, max_size=256))
@example(b"payload")
def test_head_and_download_agree_on_both_routes_across_repeated_reads(payload):
    def archive(root):
        file = root / "item"
        file.write_bytes(payload)
        return ItemArchive(file, "file", "application/octet-stream", "0" * 64)

    async def download(request):
        return await archive_response(request, data, archive)

    async def run():
        app = service_application()
        app.router.add_get("/archive", download)
        calls = []
        reads = SimpleNamespace(
            exported_rollouts=lambda *_: [1], rollout_trajectories=lambda *args, **kwargs: calls.append(args) or [{}]
        )
        register_rollout_reads(app, evaluation_reads=reads)
        async with TestClient(TestServer(app)) as client:
            for url in ("/archive", "/reef/scenarios/s/evaluations/e/trajectories") * 2:
                before = len(calls)
                head = await client.head(url)
                assert head.status == 200 and await head.read() == b""
                assert len(calls) == before
                get = await client.get(url)
                body = await get.read()
                assert get.status == 200 and body
                assert head.content_type == get.content_type
                assert head.content_length == get.content_length
                if url == "/archive":
                    assert body == payload
                else:
                    assert len(calls) > before

    with TemporaryDirectory() as work_dir:
        data = DataAccess(None, None, None, temporary=StagedDirectories(Path(work_dir)))
        asyncio.run(run())
        assert not list((Path(work_dir) / STAGING_DIRECTORY).iterdir())


@settings(deadline=None, max_examples=6)
@given(st.integers(0, 1000))
@example(0)
def test_large_repeated_filters_keep_order_duplicates_and_the_next_request_separate(offset):
    async def run():
        app = service_application()

        async def count_values(request):
            return web.json_response(list(request.query.items()))

        app.router.add_get("/filter", count_values)
        async with TestClient(TestServer(app)) as client:
            for key, count, length in (("record_id", 100, 256), ("name", 1000, 8), ("record_id", 2, 4)):
                params = [(key, str((i + offset) % count).zfill(length)) for i in range(count)]
                if offset:
                    params[-1] = params[0]
                response = await client.get("/filter", params=params)
                assert response.status == 200
                assert await response.json() == [list(pair) for pair in params]

    asyncio.run(run())


@settings(deadline=None, max_examples=4)
@given(st.text("abc", min_size=1, max_size=6))
@example("s")
def test_disconnected_update_is_applied_once_and_a_second_request_still_completes(scenario):
    updates = []
    started, release, applied = Event(), Event(), Event()

    def configure(name, changes):
        started.set()
        assert release.wait(5)
        return changes

    def serve(name, weights, component):
        updates.append(name)
        applied.set()
        return {}

    async def run():
        current = SimpleNamespace(
            artifact_catalog=SimpleNamespace(served_beside=dict), commits=SimpleNamespace(lock=nullcontext())
        )
        dispatcher = SimpleNamespace(
            serving=SimpleNamespace(set_served=serve, check_served=lambda *args, **options: None),
            lifecycle=SimpleNamespace(access=SimpleNamespace(locked=lambda name: nullcontext(current))),
        )
        app = service_application()
        register_scenario_changes(
            app,
            request_handling=SimpleNamespace(dispatcher=dispatcher),
            evaluations=SimpleNamespace(configure=configure),
            imports=None,
        )
        async with TestClient(TestServer(app, handler_cancellation=True)) as client:
            sending = asyncio.create_task(
                client.post(f"/reef/scenarios/{scenario}/update", json={"activation": {}, "served": {}})
            )
            try:
                assert await asyncio.to_thread(started.wait, 5)
                sending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await sending
            finally:
                release.set()
            assert await asyncio.to_thread(applied.wait, 5)
            following = await client.post("/reef/scenarios/next/update", json={"activation": {}, "served": {}})
            assert following.status == 200, await following.text()
            assert updates == [scenario, "next"]

    asyncio.run(run())


@settings(max_examples=10, deadline=None)
@given(data=st.binary(min_size=1, max_size=127))
def test_raw_uploads_preserve_bytes_through_exact_limit_and_streamed_overflow(data):
    from aiohttp import web

    limit = len(data) + 1

    async def handle(request):
        return web.Response(body=await read_body(request.clone(client_max_size=limit)))

    async def run():
        app = service_application()
        app.router.add_post("/raw", handle)
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/raw", data=data)
            received = await response.read()
            large = await client.post("/raw", data=data + b"xx")

            async def chunks(suffix):
                yield data
                yield suffix

            for suffix, status in ((b"x", 200), (b"xx", 413), (b"", 200)):
                streamed = await client.post("/raw", data=chunks(suffix))
                assert streamed.status == status
                if status == 200:
                    assert await streamed.read() == data + suffix
                else:
                    assert (await streamed.json())["error"]["details"] == {"max_body_bytes": limit}
            return received, large.status, await large.json()

    received, status, error = asyncio.run(run())
    assert received == data
    assert status == 413
    assert error["error"]["details"] == {"max_body_bytes": limit}
