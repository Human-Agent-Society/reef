"""The fixtures of the cookbook tests. The terminus adapter is installed for them (``register_terminus``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.round_scripts import ServedReef
from tests.support.terminus_adapter import register_terminus

register_terminus()


@pytest.fixture
def reef(tmp_path: Path) -> Iterator[ServedReef]:
    """A Reef app with a stub trainer, served on a port of this host, with its files under ``tmp_path / "reef"``."""
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()
