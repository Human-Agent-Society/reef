"""The limit on open files that a Reef server process sets when it starts."""

from __future__ import annotations

import resource
from collections.abc import Callable, Iterator

import pytest

from reef.core.errors import DeployConfigError
from reef.deploy import orchestrator

NO_LIMIT = resource.RLIM_INFINITY


@pytest.fixture
def low_soft_limit() -> Iterator[int]:
    """Give the test process the soft limit of a common login shell, and restore its own limit at the end."""
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    expected = 65535 if limits[1] == NO_LIMIT else min(65535, limits[1])
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(1024, expected), limits[1]))
    try:
        yield expected
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)


@pytest.mark.parametrize(
    ("load_function", "start"),
    [
        ("load_deployment", lambda: orchestrator.run_one_service(None, None, "data")),
        ("load_config", lambda: orchestrator.run_service("reef.yaml")),
    ],
    ids=["one service", "all services"],
)
def test_a_server_process_raises_its_limit_before_it_loads_its_configuration(
    low_soft_limit: int, monkeypatch: pytest.MonkeyPatch, load_function: str, start: Callable[[], int]
) -> None:
    def stop_at_the_configuration(*arguments: object) -> None:
        raise DeployConfigError(f"open files: {resource.getrlimit(resource.RLIMIT_NOFILE)[0]}")

    monkeypatch.setattr(orchestrator, load_function, stop_at_the_configuration)

    with pytest.raises(DeployConfigError, match=rf"^open files: {low_soft_limit}$"):
        start()


def test_a_refused_limit_is_logged_and_the_server_starts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(kind: int, new_limits: tuple[int, int]) -> None:
        raise ValueError("current limit exceeds maximum limit")

    monkeypatch.setattr(resource, "getrlimit", lambda kind: (256, NO_LIMIT))
    monkeypatch.setattr(resource, "setrlimit", refuse)

    orchestrator.raise_open_file_limit()

    assert "the limit of 256 open files stays" in capsys.readouterr().err
