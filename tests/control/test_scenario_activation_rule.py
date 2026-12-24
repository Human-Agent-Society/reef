"""The activation rule of a scenario: its own setting, else ``always``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.registry import ScenarioRegistry
from reef.core.activation import ActivationRule
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

ALWAYS = {"module": "always", "config": {}}
NEVER = {"module": "never", "config": {}}


@contextmanager
def opened(repository: ArtifactBackend, records: Path) -> Iterator[ScenarioRegistry]:
    """The scenario registry of one process of a deployment that stores its artifacts in ``repository``, which keeps
    the registrations, and its records in ``records``."""
    dispatcher = assemble_dispatcher(
        repository,
        scenario_storage=SQLiteScenarioStorage(records),
        coordination=memory_coordination(),
    )
    try:
        yield dispatcher.lifecycle.registry
    finally:
        dispatcher.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("settings", "rule", "effective"),
    [
        (ScenarioSettings(), AlwaysActivate, ALWAYS),
        (ScenarioSettings(activation=NEVER), NeverActivate, NEVER),
    ],
)
def test_the_rule_of_a_scenario(
    tmp_path: Path, settings: ScenarioSettings, rule: type[ActivationRule], effective: dict[str, object]
) -> None:
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with opened(repository, tmp_path / "records") as registry:
        assert type(registry.activation_rule("s", settings)) is rule
        assert dict(registry.effective_activation("s", settings)) == effective
        # Stored settings count from the scenario's registration on, so it exists first.
        registry.get_or_create("s")
        registry.storage.write_settings("s", settings)
    with opened(repository, tmp_path / "records") as registry:
        assert type(registry.get_or_create("s").activation_rule) is rule
