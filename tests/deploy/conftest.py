"""The fixtures of the deployment tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from unittest.mock import patch

import pytest


@pytest.fixture
def clean_environment() -> Iterator[None]:
    """Run the test without the ``REEF_*`` variables and ``RAY_ADDRESS`` of this process.

    Deployment resolution writes generated tokens into ``os.environ``. The fixture restores the whole environment
    after the test, so these tokens do not reach other tests.
    """
    with patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("REEF_") or key == "RAY_ADDRESS"]:
            os.environ.pop(key)
        yield
