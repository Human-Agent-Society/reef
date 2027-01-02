"""Waiting for work items on the event loop: what each waiter gets, and how little the wait takes."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.settings import ServiceSettings
from reef.control.operations import item_ends
from reef.control.operations.item_ends import ItemEnds
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.data.app import create_data_app
from reef.data.client import RemoteWorkQueue
from reef.deploy.server import startup
from tests.support.trajectory_uploads import TOKEN, atif

AUTH = {"Authorization": f"Bearer {TOKEN}"}


class SyncNothing(ItemSync):
    """Control without a loaded scenario."""

    def sync_items(self, owner, scenarios) -> None:
        return


@settings(max_examples=6, deadline=None)
@given(threads=st.integers(1, 3), writes=st.integers(1, 6))
@example(threads=2, writes=6)
def test_writes_that_wait_for_control_leave_it_the_threads_that_it_needs(threads: int, writes: int) -> None:
    """Control takes each sync through the REST queue of the data service, so a write that held a thread while it
    waited would keep control from the sync that it waits for."""

    async def run(directory: Path) -> tuple[list[tuple[int, bool]], float]:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(threads))
        service = ServiceSettings(
            agent_record_dir=str(directory / "records"),
            artifact_work_dir=str(directory / "work"),
            artifact_cache_dir=str(directory / "cache"),
            artifact_backend={
                "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
                "config": {"label": "m"},
            },
            tokens=(TOKEN,),
        )
        dispatcher = startup.build_dispatcher(service, environ={}, components=frozenset({"data"}))
        app = create_data_app(dispatcher, tokens=(TOKEN,), internal_api=("dep", {"control": "control-token"}))
        async with TestClient(TestServer(app)) as client:
            queue = RemoteWorkQueue(str(client.make_url("")), token="control-token", deployment="dep")
            worker = DataSyncWorker(queue, SyncNothing(), worker_id="control-sync", poll_seconds=0.02)

            async def write(number: int) -> tuple[int, bool]:
                response = await client.post(
                    "/reef/namespaces/acme/data/trajectories",
                    params={"metadata": json.dumps({"scenarios": {f"s{number}": "train"}})},
                    data=json.dumps(atif(f"t{number}")),
                    headers={**AUTH, "Content-Type": "application/x-ndjson"},
                )
                return response.status, (await response.json())["synced"]

            worker.start()
            # The worker's thread and its HTTP calls are not of the event loop's executor.
            with ThreadPoolExecutor(1) as own:
                try:
                    started = time.monotonic()
                    answers = await asyncio.gather(*(write(number) for number in range(writes)))
                    return answers, time.monotonic() - started
                finally:
                    await asyncio.get_running_loop().run_in_executor(own, worker.stop)

    with TemporaryDirectory() as directory:
        answers, seconds = asyncio.run(run(Path(directory)))
    assert answers == [(201, True)] * writes
    assert seconds < 20


class Items:
    """A queue of the items ``a`` and ``b`` and a count of its reads. ``states`` maps an item to whether it is final;
    an item without a state is gone. A read fails while ``fails``."""

    def __init__(self) -> None:
        self.states = {"a": False, "b": False}
        self.fails = False
        self.reads = 0

    def read_items(self, queue: str, item_ids: Sequence[str], *, payload: bool = True):
        assert not payload
        self.reads += 1
        if self.fails:
            raise OSError("the store is away")
        return tuple(SimpleNamespace(id=name, final=self.states[name]) for name in item_ids if name in self.states)


MOVES = ("tick", "end a", "drop b", "cancel first", "fail", "recover", "join")


@pytest.mark.property
def test_every_short_schedule_answers_each_waiter_once_and_ends_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(item_ends, "POLL_SECONDS", 0)

    async def read_inline(function, *args, **kwargs):
        # Two passes of the loop, as a thread takes: the read sees the items between them.
        await asyncio.sleep(0)
        try:
            return function(*args, **kwargs)
        finally:
            await asyncio.sleep(0)

    monkeypatch.setattr(item_ends, "asyncio", SimpleNamespace(**{**vars(asyncio), "to_thread": read_inline}))

    async def run(schedule: tuple[str, ...]) -> None:
        items = Items()
        ends = ItemEnds(items, "queue")
        calls = [(names, asyncio.create_task(ends.wait(names, 60))) for names in ({"a", "b"}, {"b"}, set())]
        cancelled = failed = False
        for move in schedule:
            if move == "tick":
                await asyncio.sleep(0)
            elif move == "end a":
                items.states["a"] = True
            elif move == "drop b":
                items.states.pop("b", None)
            elif move == "cancel first":
                cancelled |= calls[0][1].cancel()
            elif move == "join":
                calls.append(({"a"}, asyncio.create_task(ends.wait({"a"}, 60))))
            else:
                items.fails = move == "fail"
                failed |= items.fails
        items.fails = False
        for _ in range(8):
            await asyncio.sleep(0)
        for names, call in calls:
            if call.done() and not call.cancelled() and call.exception() is None:
                # No waiter returns before its items end.
                assert all(items.states.get(name, True) for name in names), schedule
        items.states = {"a": True}
        for _ in range(12):
            await asyncio.sleep(0)
        for number, (names, call) in enumerate(calls):
            assert call.done(), schedule
            if call.cancelled():
                assert number == 0 and cancelled, schedule
            elif (error := call.exception()) is not None:
                assert failed and isinstance(error, OSError), schedule
            else:
                assert call.result().keys() == names, schedule
                assert all((item is None) == (name == "b") for name, item in call.result().items()), schedule
        assert ends.reader is None and not ends.waiters, schedule

    async def run_all() -> None:
        for length in range(6):
            for schedule in product(MOVES, repeat=length):
                await run(schedule)

    asyncio.run(run_all())


def test_waiters_share_their_reads_and_a_timeout_returns_what_ended() -> None:
    items = Items()

    async def run() -> None:
        ends = ItemEnds(items, "queue")
        items.states["a"] = True
        answers = await asyncio.gather(*(ends.wait({"a", "b"}, 0.3) for _ in range(200)))
        assert all(list(answer) == ["a"] for answer in answers)
        assert items.reads <= 0.3 / item_ends.POLL_SECONDS + 1

    asyncio.run(run())
