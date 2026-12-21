"""Suite-wide fixtures. The objectives and loss families that tests name are in ``tests.support.objectives``."""

from __future__ import annotations

import functools
import socketserver
import sys
from collections.abc import Iterator
from typing import Any

import pytest

#: The module that defines ``Dispatcher``. The suite does not import it, so a run whose tests build no dispatcher
#: does not load the control packages.
DISPATCHER_MODULE = "reef.control.dispatcher"
#: The poll intervals that in-process tests shorten: the constant and its value in seconds, by module.
#:
#: - A trainer's worker looks at its running job every 2 s by default.
#: - An evaluation rollout looks every 1 s for the answer of inference to its serve request.
QUICK_POLL_SECONDS = {
    "reef.control.workers.training": ("POLL_SECONDS", 0.05),
    "reef.evaluation.service.worker": ("SERVE_POLL_S", 0.05),
}
#: The ``Dispatcher`` objects that the running test built, in the order it built them.
BUILT_DISPATCHERS: list[Any] = []


class ImportedModulePatches:
    """The suite's patches of Reef modules, each one applied once its module is imported.

    Values: ``patch`` holds the applied patches and undoes them at the end of the session. ``pending`` holds the
    names of the modules that are not patched yet, out of ``DISPATCHER_MODULE`` and the modules of
    ``QUICK_POLL_SECONDS``.

    Purpose: ``imported_module_patches`` makes one for the session, and ``close_open_dispatchers`` calls ``apply``
    around each test.
    """

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.patch = patch
        self.pending = {DISPATCHER_MODULE, *QUICK_POLL_SECONDS}

    def apply(self) -> None:
        """Patch each pending module that is imported now: the poll constants take their ``QUICK_POLL_SECONDS``
        values, and each ``Dispatcher`` built later is recorded (``record_dispatchers``)."""
        for name in sorted(self.pending.intersection(sys.modules)):
            module = sys.modules[name]
            if name == DISPATCHER_MODULE:
                self.record_dispatchers(module.Dispatcher)
            else:
                constant, seconds = QUICK_POLL_SECONDS[name]
                self.patch.setattr(module, constant, seconds)
            self.pending.discard(name)

    def record_dispatchers(self, dispatcher_class: type) -> None:
        """Make ``dispatcher_class`` append each object that it builds to ``BUILT_DISPATCHERS``."""
        original = dispatcher_class.__init__

        @functools.wraps(original)
        def record(dispatcher: Any, *args: Any, **kwargs: Any) -> None:
            original(dispatcher, *args, **kwargs)
            BUILT_DISPATCHERS.append(dispatcher)

        self.patch.setattr(dispatcher_class, "__init__", record)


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
def imported_module_patches() -> Iterator[ImportedModulePatches]:
    """The patches that make in-process control tests quick and leave no thread behind.

    - Workers look for the answers that they wait for every 50 ms (``QUICK_POLL_SECONDS``). A test that trains or
      evaluates in process waits for these answers, so with the defaults each job or rollout costs it up to 2 s.
      Child processes keep the defaults.
    - Each ``Dispatcher`` that a test builds is recorded, so ``close_open_dispatchers`` can close it.

    A module is patched once a test has imported it. Collection imports every collected test module before the first
    test runs, so a module that a test module imports at its top is patched for every test.
    """
    with pytest.MonkeyPatch.context() as patch:
        yield ImportedModulePatches(patch)


@pytest.fixture
def idle_dispatcher(tmp_path):
    """Give service tests real dependencies without starting workers or opening a network listener."""
    from reef.control.dispatcher import build_default_dispatcher
    from reef.storage.sql.coordination.store import memory_coordination
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

    dispatcher = build_default_dispatcher(
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        local_artifact_dir=tmp_path / "artifacts",
        start=False,
    )
    try:
        yield dispatcher
    finally:
        dispatcher.close()


@pytest.fixture(autouse=True)
def close_open_dispatchers(imported_module_patches: ImportedModulePatches) -> Iterator[None]:
    """Close each dispatcher that the test built and left open.

    An open dispatcher keeps its service threads, which poll until the process ends. One xdist worker runs
    hundreds of tests, so the threads of unclosed dispatchers pile up and starve the timed waits of later tests.
    ``Dispatcher.close`` does nothing for a dispatcher that is closed already.

    A test that imports a patched module only inside its own body runs once without that module's patch: the
    patches apply again after the test, for the tests that follow.
    """
    imported_module_patches.apply()
    BUILT_DISPATCHERS.clear()
    yield
    while BUILT_DISPATCHERS:
        BUILT_DISPATCHERS.pop().close()
    imported_module_patches.apply()
