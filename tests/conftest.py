"""Suite-wide fixtures. The objectives and loss families that tests name are in ``tests.support.objectives``."""

from __future__ import annotations

import functools
import gc
import socketserver
import sys
from collections.abc import Iterator
from contextlib import ExitStack

import pytest

#: The poll intervals that in-process tests shorten: the constant and its value in seconds, by module.
#:
#: - A trainer's worker looks at its running job every 2 s by default.
#: - An evaluation rollout looks every 1 s for the answer of inference to its serve request.
QUICK_POLL_SECONDS = {
    "reef.control.workers.training": ("POLL_SECONDS", 0.05),
    "reef.evaluation.service.worker": ("SERVE_POLL_S", 0.05),
}


def freeze_heap() -> None:
    """Free what nothing uses, and take what stays out of every later garbage collection.

    A worker of the full suite holds the 12,000 collected tests, and what earlier tests left. A full collection of that
    heap stops every thread of the worker, for seconds on a CI runner. In a test, that is longer than a lease or a
    timeout of one or two seconds. After this call, a collection in a test looks only at the newer objects.

    It takes the heap back in first: the fixtures of the test that ends are still in use here, and a later call frees
    them."""
    gc.unfreeze()
    gc.collect()
    gc.freeze()


def pytest_collection_finish() -> None:
    freeze_heap()


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Freeze the heap between two test files, where no test measures time."""
    if nextitem is not None and nextitem.path != item.path:
        freeze_heap()


@pytest.fixture(scope="session", autouse=True)
def quick_server_shutdown():
    """Make every in-process server check for shutdown every 10 ms instead of every 0.5 s.

    ``socketserver`` servers poll for ``shutdown()`` at ``poll_interval``, so each
    stopped server (a capture proxy, a fake Reef, a serve socket) otherwise
    blocks its test for up to 0.5 s. Child processes keep the default."""
    with pytest.MonkeyPatch.context() as patch:
        quick = functools.partialmethod(socketserver.BaseServer.serve_forever, poll_interval=0.01)
        patch.setattr(socketserver.BaseServer, "serve_forever", quick)
        yield


@pytest.fixture(autouse=True)
def quick_worker_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shorten waits for loaded workers without importing control in unrelated tests."""
    for name, (constant, seconds) in QUICK_POLL_SECONDS.items():
        if name in sys.modules:
            monkeypatch.setattr(sys.modules[name], constant, seconds)


@pytest.fixture
def dispatcher_stack() -> Iterator[ExitStack]:
    """Close the dispatchers that a test explicitly acquires, in reverse order, even on setup failure."""
    with ExitStack() as stack:
        yield stack


@pytest.fixture
def idle_dispatcher(tmp_path):
    """Give service tests real dependencies without starting workers or opening a network listener."""
    from reef.control.assembly import assemble_dispatcher
    from reef.storage.sql.coordination.store import memory_coordination
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

    with assemble_dispatcher(
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        local_artifact_dir=tmp_path / "artifacts",
    ) as dispatcher:
        yield dispatcher
