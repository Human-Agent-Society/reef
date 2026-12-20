"""The input snapshot shared by recipe calls and HTTP training requests."""

import pytest

from reef.control.ingest import replay_selection, resolve_selection
from reef.control.trainers.memory_store import memory_data_store
from reef.core.training_request import TrainingRequest, request_parameter
from reef.protocol.training import request_sets
from reef.storage.data.items import NewItem
from reef.storage.scenario.records import RecordConflictError
from reef.storage.scenario.samples import memory_samples


def test_only_train_uses_of_this_scenario_contribute_and_memberships_can_overlap(tmp_path):
    samples = memory_samples("s", memory_data_store())
    for task, groups in (("x", ["a", "b", "eval"]), ("y", ["b"]), ("z", ["other"])):
        directory = tmp_path / task
        directory.mkdir()
        (directory / "instruction.md").write_text("Do the task.")
        samples.data.create("s", [NewItem(task, directory, {"kind": "task", "benchmarks": groups})])
    samples.data.holds.hold("s", "s", "benchmark", "a", "train")
    samples.data.holds.hold("s", "s", "benchmark", "b", "train")
    samples.data.holds.hold("s", "s", "benchmark", "eval", "eval")
    samples.data.holds.hold("s", "another", "benchmark", "other", "train")
    request = TrainingRequest("fit", "", "", id="fit")
    for name in ("eval", "other"):
        with pytest.raises(ValueError, match="no training samples"):
            resolve_selection(request, request_sets([{"benchmark": name}]), samples)
    sets = request_sets([{"benchmark": "a"}, {"benchmark": "b"}])
    saved = resolve_selection(request, sets, samples)
    assert saved.samples == ("x", "y")
    assert saved.to_json()["sources"] == [
        {"kind": "benchmark", "name": "a", "positions": [0]},
        {"kind": "benchmark", "name": "b", "positions": [0, 1]},
    ]
    assert TrainingRequest.from_json(saved.to_json(), request_id="fit") == saved
    assert "sources" not in request_parameter(saved)
    assert replay_selection(request, sets, saved) == saved
    with pytest.raises(RecordConflictError):
        replay_selection(request, sets[:1], saved)


@pytest.mark.parametrize("positions", [[0, 0], [True], [-1], [1], [], [0, 2]])
def test_invalid_positions_do_not_enter_a_request(positions):
    request = TrainingRequest("fit", "", "", samples=("x",)).to_json()
    with pytest.raises(ValueError, match="positions"):
        TrainingRequest.from_json({**request, "sources": [{"kind": "set", "name": "a", "positions": positions}]})


@pytest.mark.parametrize("sets", [[{"benchmark": ""}], [{"tasks": "all"}], [{"name": "a"}, {"benchmark": "b"}]])
def test_set_references_cannot_select_an_unknown_group_or_mix_kinds(sets):
    with pytest.raises(ValueError):
        request_sets(sets)
