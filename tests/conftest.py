"""Suite-wide fixtures. The objectives and loss families that tests name are in ``tests.support.objectives``."""

from __future__ import annotations

import functools
import gc
import socketserver
import sys
from collections.abc import Iterator
from contextlib import ExitStack

import pytest

#: The poll intervals that in-process tests shorten to ``QUICK_SECONDS``: the module and the constant.
#:
#: - A trainer's worker looks at its running job every 2 s by default.
#: - An evaluation rollout looks every 1 s for the answer of inference to its serve request.
#: - Control looks every 0.2 s for the results of rollouts.
QUICK_POLLS = (
    ("reef.control.workers.training", "POLL_SECONDS"),
    ("reef.evaluation.service.worker", "SERVE_POLL_S"),
    ("reef.control.evaluations.settlement.polling", "RESULT_POLL_SECONDS"),
)
#: The queue workers that look for an item every ``QUICK_SECONDS`` where a test gives no ``poll_seconds``: the module and
#: the class. The default is 0.2 s, and 0.5 s for rollouts and training jobs.
QUICK_WORKERS = (
    ("reef.execution.workers", "QueueWorker"),
    ("reef.evaluation.service.worker", "EvaluationRolloutWorker"),
    ("reef.train.service.worker", "TrainingJobWorker"),
)
#: The queue workers that wait before they retry a failed item, which an in-process test retries at once: the module and
#: the class. The wait is 30 s for a rollout.
QUICK_RETRIES = (("reef.evaluation.service.worker", "EvaluationRolloutWorker"),)
#: A shorter time makes a test slower: the polls of a dispatcher's ten workers then take more time than the test.
QUICK_SECONDS = 0.05


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Refuse a sandbox test that the sandbox suite of CI does not collect.

    That suite collects only the files whose text has ``mark.sandbox``, and the source suite leaves every sandbox test
    out. A test that gets the marker in another way would run in neither."""
    hidden = sorted(
        {
            item.path.as_posix()
            for item in items
            if item.get_closest_marker("sandbox") and "mark.sandbox" not in item.path.read_text(encoding="utf-8")
        }
    )
    if hidden:
        raise pytest.UsageError(f"write pytest.mark.sandbox in the file of each sandbox test: {', '.join(hidden)}")


def pytest_collection_finish() -> None:
    """Free what the collection no longer uses, and take the rest out of every later garbage collection.

    A worker of the full suite holds the 12,000 collected tests and the modules that they import until it ends. A full
    collection of that heap stops every thread of the worker, for seconds on a CI runner. In a test, that is longer than
    a lease or a timeout of one or two seconds. A collection in a test now looks only at what the tests made."""
    gc.collect()
    gc.freeze()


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
    for name, constant in QUICK_POLLS:
        if name in sys.modules:
            monkeypatch.setattr(sys.modules[name], constant, QUICK_SECONDS)
    for name, worker in QUICK_WORKERS:
        if name in sys.modules:
            defaults = vars(sys.modules[name])[worker].__init__.__kwdefaults__
            monkeypatch.setitem(defaults, "poll_seconds", QUICK_SECONDS)
    for name, worker in QUICK_RETRIES:
        if name in sys.modules:
            monkeypatch.setattr(vars(sys.modules[name])[worker], "retry_delay_seconds", 0.0)


@pytest.fixture
def dispatcher_stack() -> Iterator[ExitStack]:
    """Close the dispatchers that a test explicitly acquires, in reverse order, even on setup failure."""
    with ExitStack() as stack:
        yield stack


@pytest.fixture
def idle_dispatcher(tmp_path):
    """Give service tests real dependencies without starting workers or opening a network listener."""
    from reef.control.assembly import assemble_dispatcher
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
    from tests.support.coordination import memory_coordination

    with assemble_dispatcher(
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        local_artifact_dir=tmp_path / "artifacts",
    ) as dispatcher:
        yield dispatcher
