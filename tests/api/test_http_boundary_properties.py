"""Exercise the public service at its request and response boundaries."""

import asyncio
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
from reef.control.operations.data_sets import restore_items
from reef.core.errors import InternalError
from reef.core.http.payload import query_int, read_body, read_object
from reef.core.http.web import service_application

pytestmark = pytest.mark.unit


@given(cursor=st.integers(min_value=2**63), item=st.one_of(st.just({}), st.just([])))
@example(cursor=2**63, item=[])
def test_bad_identifiers_fail_before_storage(cursor, item):
    with pytest.raises(web.HTTPBadRequest):
        query_int(SimpleNamespace(query={"after": str(cursor)}), "after", 0)
    with pytest.raises(ValueError, match="non-empty string"):
        restore_items(None, "owner", {"ids": [item]})


@given(limit=st.integers(5, 50), failure=st.sampled_from([RuntimeError, InternalError]))
@example(limit=7, failure=InternalError)
@settings(deadline=None, max_examples=8)
def test_internal_errors_hide_text_and_oversized_json_names_its_actual_limit(limit, failure):
    async def handle(request):
        await read_object(request.clone(client_max_size=limit))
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
            assert (await large.json())["error"]["details"] == {"max_body_bytes": limit}

    asyncio.run(run())


@pytest.mark.parametrize("url", ["/archive", "/reef/scenarios/s/evaluations/e/trajectories"])
def test_head_leaves_a_clean_connection_and_never_streams_payload(url):
    def archive(root):
        file = root / "item"
        file.write_bytes(b"payload")
        return file, "application/octet-stream"

    async def download(request):
        return await archive_response(request, archive)

    async def run():
        app = service_application()
        app.router.add_get("/archive", download)
        calls = []
        reads = SimpleNamespace(
            exported_rollouts=lambda *_: [1], rollout_trajectories=lambda *args, **kwargs: calls.append(args) or [{}]
        )
        register_rollout_reads(app, evaluation_reads=reads)
        async with TestClient(TestServer(app)) as client:
            head = await client.head(url)
            assert head.status == 200 and await head.read() == b""
            assert calls == []
            get = await client.get(url)
            assert get.status == 200 and await get.read()
            assert head.content_type == get.content_type
            assert head.content_length == get.content_length

    asyncio.run(run())


@pytest.mark.parametrize("key,count,length", [("record_id", 100, 256), ("name", 1000, 8)])
def test_service_accepts_documented_filter_counts(key, count, length):
    async def run():
        app = service_application()

        async def count_values(request):
            return web.json_response(len(request.query.getall(key)))

        app.router.add_get("/filter", count_values)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/filter", params=[(key, str(i).zfill(length)) for i in range(count)])
            assert response.status == 200 and await response.json() == count

    asyncio.run(run())


def test_an_accepted_update_finishes_after_a_client_disconnect():
    started, release, applied = Event(), Event(), Event()

    def configure(name, changes):
        started.set()
        assert release.wait(5)
        return changes

    def serve(name, weights, component):
        applied.set()
        return {}

    async def run():
        dispatcher = SimpleNamespace(serving=SimpleNamespace(set_served=serve))
        app = service_application()
        register_scenario_changes(
            app,
            request_handling=SimpleNamespace(dispatcher=dispatcher),
            evaluations=SimpleNamespace(configure=configure),
            imports=None,
        )
        async with TestClient(TestServer(app, handler_cancellation=True)) as client:
            sending = asyncio.create_task(
                client.post("/reef/scenarios/s/update", json={"activation": {}, "served": {}})
            )
            try:
                assert await asyncio.to_thread(started.wait, 5)
                sending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await sending
            finally:
                release.set()
            assert await asyncio.to_thread(applied.wait, 5)

    asyncio.run(run())


@settings(max_examples=10, deadline=None)
@given(data=st.binary(min_size=1, max_size=127))
def test_raw_uploads_keep_their_bytes_and_report_the_route_limit(data):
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
            return received, large.status, await large.json()

    received, status, error = asyncio.run(run())
    assert received == data
    assert status == 413
    assert error["error"]["details"] == {"max_body_bytes": limit}
