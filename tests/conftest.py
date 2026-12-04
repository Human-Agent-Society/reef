"""Suite-wide fixtures. The objectives and loss families that tests name are in ``tests.support.objectives``."""

from __future__ import annotations

import functools
import socketserver

import pytest

from reef.control.dispatcher import Dispatcher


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


@pytest.fixture(scope="session", autouse=True)
def quick_training_job_poll():
    """Make a trainer's worker look at its running job every 50 ms instead of every 2 s.

    A test that trains in process waits for each job to end, so with the default each job costs it up to 2 s.
    Child processes keep the default."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("reef.control.workers.training.POLL_SECONDS", 0.05)
        yield


#: The dispatchers that the running test built, in the order it built them.
BUILT_DISPATCHERS: list[Dispatcher] = []


@pytest.fixture(scope="session", autouse=True)
def record_built_dispatchers():
    """Record each ``Dispatcher`` that a test builds, so ``close_open_dispatchers`` can close it."""
    original = Dispatcher.__init__

    @functools.wraps(original)
    def record(self: Dispatcher, *args, **kwargs) -> None:
        original(self, *args, **kwargs)
        BUILT_DISPATCHERS.append(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Dispatcher, "__init__", record)
        yield


@pytest.fixture(autouse=True)
def close_open_dispatchers():
    """Close each dispatcher that the test built and left open.

    An open dispatcher keeps its service threads, which poll until the process ends. One xdist worker runs
    hundreds of tests, so the threads of unclosed dispatchers pile up and starve the timed waits of later tests.
    ``Dispatcher.close`` does nothing for a dispatcher that is closed already.
    """
    BUILT_DISPATCHERS.clear()
    yield
    while BUILT_DISPATCHERS:
        BUILT_DISPATCHERS.pop().close()
