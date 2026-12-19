"""Tests verifying ArtifactEndpoint executes concurrent and streaming calls on one shared event loop."""

import asyncio
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint, OpenedStream


def _post_json(url: str, payload: dict) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, response.read()


def test_artifact_endpoint_reuses_one_event_loop_across_calls() -> None:
    runtime = SimpleNamespace(serves_any_artifact=True)
    artifact = SimpleNamespace(ref=SimpleNamespace(revision="rev-1"), artifact_id="art-1")
    endpoint = ArtifactEndpoint(runtime, artifact)  # type: ignore[arg-type]
    seen_loops: list[int] = []

    async def fake_answer(path: str, payload: dict):
        seen_loops.append(id(asyncio.get_running_loop()))
        await asyncio.sleep(0.01)
        return 200, {"loop_id": id(asyncio.get_running_loop()), "index": payload["index"]}

    endpoint.answer = fake_answer  # type: ignore[method-assign]
    with endpoint:
        loop = endpoint._loop
        assert loop is not None and not loop.is_closed()
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_post_json, endpoint.url, {"index": i}) for i in range(6)]
            results = [json.loads(future.result()[1]) for future in futures]
        assert len(seen_loops) == 6
        assert set(seen_loops) == {id(loop)}
        assert {entry["loop_id"] for entry in results} == {id(loop)}
    assert endpoint._loop is None
    assert loop.is_closed()


def test_artifact_endpoint_streams_and_closes_on_shared_loop() -> None:
    runtime = SimpleNamespace(serves_any_artifact=True)
    artifact = SimpleNamespace(ref=SimpleNamespace(revision="rev-1"), artifact_id="art-1")
    endpoint = ArtifactEndpoint(runtime, artifact)  # type: ignore[arg-type]
    events: list[tuple[str, int]] = []

    async def fake_answer(path: str, payload: dict):
        loop_id = id(asyncio.get_running_loop())
        events.append(("answer", loop_id))

        async def chunks():
            yield b"data: one\n\n"
            yield b"data: two\n\n"

        stream = SimpleNamespace(status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks())

        async def close_stream() -> None:
            events.append(("close", id(asyncio.get_running_loop())))

        stream.close = close_stream
        admission = SimpleNamespace(release=lambda: events.append(("release", 0)))
        return 200, OpenedStream(stream, admission)  # type: ignore[arg-type]

    endpoint.answer = fake_answer  # type: ignore[method-assign]
    with endpoint:
        loop = endpoint._loop
        assert loop is not None
        status, body = _post_json(endpoint.url, {"stream": True})
        assert status == 200
        assert body == b"data: one\n\ndata: two\n\n"
        assert events == [("answer", id(loop)), ("close", id(loop)), ("release", 0)]


def test_artifact_endpoint_reports_handler_runtime_error_as_502() -> None:
    import urllib.error

    runtime = SimpleNamespace(serves_any_artifact=True)
    artifact = SimpleNamespace(ref=SimpleNamespace(revision="rev-1"), artifact_id="art-1")
    endpoint = ArtifactEndpoint(runtime, artifact)  # type: ignore[arg-type]

    async def boom(path: str, payload: dict):
        raise RuntimeError("handler failed")

    endpoint.answer = boom  # type: ignore[method-assign]
    with endpoint:
        try:
            _post_json(endpoint.url, {})
            raise AssertionError("expected HTTPError")
        except urllib.error.HTTPError as exc:
            assert exc.code == 502
            body = json.loads(exc.read())
            assert "handler failed" in body["error"]["message"]


def test_artifact_endpoint_cancels_pending_future_before_stopping_loop() -> None:
    import threading

    runtime = SimpleNamespace(serves_any_artifact=True)
    artifact = SimpleNamespace(ref=SimpleNamespace(revision="rev-1"), artifact_id="art-1")
    endpoint = ArtifactEndpoint(runtime, artifact)  # type: ignore[arg-type]
    started = threading.Event()
    cleaned_up = threading.Event()

    async def stuck(path: str, payload: dict):
        started.set()
        try:
            await asyncio.sleep(60.0)
            return 200, {}
        finally:
            cleaned_up.set()
            with endpoint._inflight_lock:
                endpoint._inflight_count -= 1
                if endpoint._inflight_count == 0:
                    endpoint._inflight_done.set()

    with endpoint:
        assert endpoint._loop is not None
        with endpoint._inflight_lock:
            endpoint._inflight_count = 1
            endpoint._inflight_done.clear()
        future = asyncio.run_coroutine_threadsafe(stuck("/v1/chat/completions", {}), endpoint._loop)
        with endpoint._inflight_lock:
            endpoint._inflight_futures.add(future)
        assert started.wait(timeout=2.0)
        # _stop_loop must cancel the pending future while the loop still runs so finally runs.
        endpoint._stop_loop()
        assert cleaned_up.is_set()
        assert future.cancelled()
