"""The stored state of a scenario, written for a test of a deployment's code that reads it through ``ScenarioReads``.

``scenario_session`` opens one scenario of the stores that the deployment's settings name, as control opens it. A test
writes the scenario's settings and evaluations with it (``write_settings``, ``session.evaluations``), and then runs
the code that it tests.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace

from reef.config.settings import ServiceSettings
from reef.deploy.server.startup import open_scenario_storage
from reef.storage.scenario.store import ScenarioStore


@contextmanager
def scenario_session(settings: ServiceSettings, scenario: str, *, owner: str | None = None) -> Iterator[ScenarioStore]:
    """The open store of ``scenario`` in the stores of ``settings``; with ``owner``, the scenario's settings name that
    owner first. The stores close when the block ends."""
    storage, data = open_scenario_storage(settings)
    with closing(storage), closing(data):
        if owner is not None:
            storage.write_settings(scenario, replace(storage.read_settings(scenario), owner=owner))
        with closing(storage.open(scenario)) as session:
            yield session


__all__ = ["scenario_session"]
