"""A scenario stores once which component owns the commits and the stores that name none (``TrainerStores``)."""

from __future__ import annotations

import pytest

from reef.core.errors import ScenarioDeletedError
from reef.core.trainer_stores import TrainerStores
from reef.storage.scenario.store import ScenarioSettings


def test_the_first_value_survives_settings_changes_and_reopens_until_archive(open_storage) -> None:
    storage = open_storage()
    storage.open("math").close()
    assert storage.read_trainer_stores("math") is None
    first = TrainerStores("harness")
    assert storage.keep_trainer_stores("math", first) == first
    assert open_storage().keep_trainer_stores("math", TrainerStores("weights", "weights")) == first
    # The settings are replaced as a whole, and rolled back the same way.
    for settings in (ScenarioSettings(owner="acme"), ScenarioSettings()):
        storage.write_settings("math", settings)
        assert open_storage().read_settings("math") == settings
        assert open_storage().read_trainer_stores("math") == first
    assert storage.read_trainer_stores("code") is None
    assert storage.archive("code") == ()

    storage.archive("math")
    for later in (storage, open_storage()):
        assert later.read_trainer_stores("math") is None
        with pytest.raises(ScenarioDeletedError):
            later.keep_trainer_stores("math", TrainerStores("weights"))


def test_the_owner_has_its_own_key_and_every_other_component_its_name() -> None:
    assert [TrainerStores("harness").key_of(name) for name in ("harness", "weights")] == ["", "weights"]
    assert [TrainerStores(None).key_of(name) for name in ("harness", "weights")] == ["harness", "weights"]
    assert TrainerStores("weights", "weights").key_of("weights") == "weights"
    for owner, key in (("", ""), ("weights", "harness"), (None, "weights")):
        with pytest.raises(ValueError):
            TrainerStores(owner, key)
