"""The fixtures of the TTT-Discover tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.recipes.tttd.served_training import ServedTraining


@pytest.fixture
def training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ServedTraining]:
    """A Reef app whose scenario runs the TTT-Discover recipe, with its files under ``tmp_path / "training"``."""
    served = ServedTraining(tmp_path / "training", monkeypatch)
    try:
        served.start_recipe()
        yield served
    finally:
        served.close()
