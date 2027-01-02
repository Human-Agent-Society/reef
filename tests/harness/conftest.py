"""Fixtures that several test modules of this directory share."""

import pytest

from tests.support.native_harness import (
    FakeModel,
)


@pytest.fixture
def fake_model():
    with FakeModel() as server:
        yield server
