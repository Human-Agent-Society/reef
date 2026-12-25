"""The input snapshot shared by recipe calls and HTTP training requests."""

import pytest

from reef.control.ingest import member_share, replay_selection, resolve_selection
from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.request_job_data import RequestBatches, RequestDataError
from reef.core.training_request import TrainingRequest, request_parameter
from reef.protocol.base import MessageError
from reef.protocol.samples import TrajectorySample
from reef.protocol.training import JobData, request_sets, trajectory_groups
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import repeated_sample
from reef.storage.scenario.records import RecordConflictError
from reef.storage.scenario.samples import memory_samples

TRAJECTORY = {"schema_version": "ATIF-v1.7", "agent": {"name": "a", "version": "1"}, "steps": [{"step_id": 1}]}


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
    assert replay_selection(request, sets, saved, None) == saved
    with pytest.raises(RecordConflictError):
        replay_selection(request, sets[:1], saved, None)


@pytest.mark.parametrize("positions", [[0, 0], [True], [-1], [1], [], [0, 2]])
def test_invalid_positions_do_not_enter_a_request(positions):
    request = TrainingRequest("fit", "", "", samples=("x",)).to_json()
    with pytest.raises(ValueError, match="positions"):
        TrainingRequest.from_json({**request, "sources": [{"kind": "set", "name": "a", "positions": positions}]})


@pytest.mark.parametrize("sets", [[{"benchmark": ""}], [{"tasks": "all"}], [{"name": "a"}, {"benchmark": "b"}]])
def test_set_references_cannot_select_an_unknown_group_or_mix_kinds(sets):
    with pytest.raises(ValueError):
        request_sets(sets)


def trajectory_samples(**sets):
    samples = memory_samples("s", memory_data_store())
    names = sorted({name for members in sets.values() for name in members})
    for name in names:
        held = [key for key, members in sets.items() if name in members]
        samples.data.create("s", [NewItem(name, TRAJECTORY, {"kind": "trajectory", "trajectory_sets": held})])
    return samples


def test_repeat_is_kept_with_the_selection_and_compared_on_a_retry():
    samples = trajectory_samples(short="ab", long="cd")
    request = TrainingRequest("fit", "", "", id="fit")
    sets = request_sets([{"name": "short", "repeat": 3}, {"name": "long"}])
    saved = resolve_selection(request, sets, samples)
    assert saved.samples == ("a", "b", "c", "d")
    assert saved.repeated_samples == {"a": 3, "b": 3}
    assert saved.to_json()["sources"] == [
        {"kind": "set", "name": "short", "repeat": 3, "positions": [0, 1]},
        {"kind": "set", "name": "long", "positions": [2, 3]},
    ]
    stored = TrainingRequest.from_json(saved.to_json(), request_id="fit")
    assert stored.repeated_samples == saved.repeated_samples
    assert replay_selection(request, sets, stored, None) == saved
    with pytest.raises(RecordConflictError):
        replay_selection(request, request_sets([{"name": "short", "repeat": 4}, {"name": "long"}]), stored, None)


def test_a_fraction_selects_that_share_and_the_same_one_for_the_same_request():
    samples = trajectory_samples(long="abcdefghij")
    request = TrainingRequest("fit", "", "", id="fit")
    sets = request_sets([{"name": "long", "repeat": 0.3}])
    saved = resolve_selection(request, sets, samples)
    assert len(saved.samples) == 3
    assert list(saved.samples) == sorted(saved.samples)
    assert saved.repeated_samples == {}
    assert resolve_selection(request, sets, samples) == saved
    assert len(resolve_selection(request, request_sets([{"name": "long", "repeat": 0.01}]), samples).samples) == 1


def test_a_fraction_above_one_trains_a_share_one_time_more():
    samples = trajectory_samples(long="abcdefghij", other="z")
    request = TrainingRequest("fit", "", "", id="fit")
    for repeat, base, more in ((1.3, 1, 3), (2.5, 2, 5)):
        sets = request_sets([{"name": "other"}, {"name": "long", "repeat": repeat}])
        saved = resolve_selection(request, sets, samples)
        assert saved.samples == ("z", *"abcdefghij")
        counts = [saved.repeated_samples.get(name, 1) for name in saved.samples]
        assert counts[0] == 1
        assert sorted(counts[1:]) == [base] * (10 - more) + [base + 1] * more
        stored = TrainingRequest.from_json(saved.to_json(), request_id="fit")
        assert stored == saved
        assert "extra_positions" not in request_parameter(saved)
        # A retry keeps the share that the first send chose.
        assert replay_selection(request, sets, stored, None) == saved


def test_a_repeat_has_no_upper_limit():
    samples = trajectory_samples(short="ab")
    request = TrainingRequest("fit", "", "", id="fit")
    saved = resolve_selection(request, request_sets([{"name": "short", "repeat": 5000}]), samples)
    assert saved.repeated_samples == {"a": 5000, "b": 5000}


def test_equal_fractions_choose_equal_shares():
    samples = trajectory_samples(long="abcde")
    request = TrainingRequest("fit", "", "", id="fit")
    shares = {
        resolve_selection(request, request_sets([{"name": "long", "repeat": repeat}]), samples).extra_positions
        for repeat in (1.3, 2.3, 7.3)
    }
    assert len(shares) == 1


def test_a_share_below_one_keeps_its_precision():
    samples = trajectory_samples(long="abcdefghijklmno")
    request = TrainingRequest("fit", "", "", id="fit")
    # 15 * (1 / 6) is just below 2.5, and rounds to 2.
    assert len(resolve_selection(request, request_sets([{"name": "long", "repeat": 1 / 6}]), samples).samples) == 2


def test_a_caller_cannot_send_the_extra_positions():
    with pytest.raises(MessageError, match="with sets"):
        TrainingRequest.from_command({"text": "fit", "session": "", "artifact_id": "", "extra_positions": [0]})


def test_the_extra_share_keeps_a_comparison_group_whole():
    samples = memory_samples("s", memory_data_store())
    for index in range(12):
        metadata = {"kind": "trajectory", "trajectory_sets": ["one"], "group_id": f"g{index // 3}"}
        samples.data.create("s", [NewItem(f"t{index:02}", TRAJECTORY, metadata)])
    request = TrainingRequest("fit", "", "", id="fit")
    saved = resolve_selection(request, request_sets([{"name": "one", "repeat": 1.5}]), samples)
    assert len(saved.extra_positions) == 6
    assert len({position // 3 for position in saved.extra_positions}) == 2


@pytest.mark.parametrize("extra", [[0, 0], [2], [-1], [True], ["0"], [1], None, 1])
def test_extra_positions_belong_to_a_source_with_a_fractional_repeat(extra):
    request = TrainingRequest("fit", "", "", samples=("x", "y")).to_json()
    sources = [
        {"kind": "set", "name": "a", "repeat": 1.5, "positions": [0]},
        {"kind": "set", "name": "b", "repeat": 2, "positions": [1]},
    ]
    assert TrainingRequest.from_json({**request, "sources": sources, "extra_positions": [0]}).repeated_samples == {
        "x": 2,
        "y": 2,
    }
    with pytest.raises(MessageError, match="extra"):
        TrainingRequest.from_json({**request, "sources": sources, "extra_positions": extra})


def test_a_share_keeps_a_comparison_group_whole():
    groups = {f"{group}{index}": group for group in "abcdef" for index in range(4)}
    chosen = member_share(groups, 0.5, "seed")
    assert len(chosen) == 12
    assert len({groups[item] for item in chosen}) == 3


def test_sets_that_share_a_trajectory_need_the_same_repeat():
    samples = trajectory_samples(one="ab", two="bc")
    request = TrainingRequest("fit", "", "", id="fit")
    with pytest.raises(ValueError, match="another repeat"):
        resolve_selection(request, request_sets([{"name": "one", "repeat": 2}, {"name": "two"}]), samples)
    same = request_sets([{"name": "one", "repeat": 2}, {"name": "two", "repeat": 2}])
    assert resolve_selection(request, same, samples).repeated_samples == {"a": 2, "b": 2, "c": 2}


def test_sets_cannot_split_the_copies_of_a_comparison_group():
    samples = memory_samples("s", memory_data_store())
    for name, held in (("a", "one"), ("b", "two")):
        metadata = {"kind": "trajectory", "trajectory_sets": [held], "group_id": "g"}
        samples.data.create("s", [NewItem(name, TRAJECTORY, metadata)])
    request = TrainingRequest("fit", "", "", id="fit")

    def resolved(first, second):
        sets = request_sets([{"name": "one", "repeat": first}, {"name": "two", "repeat": second}])
        return resolve_selection(request, sets, samples)

    for first, second in ((2, 1), (0.5, 0.5), (1.5, 1.5)):
        with pytest.raises(ValueError, match="group"):
            resolved(first, second)
    assert resolved(2, 2).repeated_samples == {"a": 2, "b": 2}


def test_a_group_that_a_trainer_of_an_older_reef_made_needs_one_repeat():
    samples = memory_samples("s", memory_data_store())
    origin = {"scenario": "s", "component": "", "records": []}
    for name in ("a", "b"):
        metadata = {"kind": "trajectory", "scenarios": {"s": "train"}, "origin": origin, "group": "g"}
        samples.data.create("s", [NewItem(name, TRAJECTORY, metadata)])
    trainer_samples = samples.for_trainer("")
    listed = trainer_samples.listed(["a", "b"])
    with pytest.raises(ValueError, match="same repeat"):
        RequestBatches.of(trainer_samples, listed, {"a": 2})
    batches = RequestBatches.of(trainer_samples, listed, {"a": 2, "b": 2})
    assert batches.read_repeats(0) == (2, 2)
    # The rows of the group train as one comparison set.
    assert [sample.group_id for sample in batches.read_batch(0)] == ["g", "g"]
    # A trajectory with a group of its own trains in that one, whatever group the store holds for it.
    samples.data.update("s", ["b"], {"group_id": "own"})
    listed = trainer_samples.listed(["a", "b", "gone"])
    assert [entry.training_group for entry in listed] == ["g", "own"]
    batches = RequestBatches.of(trainer_samples, listed, {"a": 2})
    assert [sample.group_id for sample in batches.read_batch(0)] == ["g", "own"]
    samples.data.update("s", ["b"], {"group_id": "g"})
    with pytest.raises(RequestDataError, match="need the same repeat"):
        RequestBatches.of(trainer_samples, trainer_samples.listed(["a", "b"]), {"a": 2})


def test_a_retry_of_a_request_without_sources_cannot_add_a_repeat():
    saved = TrainingRequest("fit", "", "", id="fit", samples=("a",))
    request = TrainingRequest("fit", "", "", id="fit")
    assert replay_selection(request, request_sets([{"name": "one"}]), saved, None) == saved
    with pytest.raises(RecordConflictError):
        replay_selection(request, request_sets([{"name": "one", "repeat": 2}]), saved, None)


def test_the_group_of_an_upload_does_not_keep_its_share_together():
    samples = memory_samples("s", memory_data_store())
    for name in "abcdef":
        metadata = {"kind": "trajectory", "trajectory_sets": ["one"], "group": "g"}
        samples.data.create("s", [NewItem(name, TRAJECTORY, metadata)])
    request = TrainingRequest("fit", "", "", id="fit")
    assert len(resolve_selection(request, request_sets([{"name": "one", "repeat": 0.5}]), samples).samples) == 3


def test_a_copied_group_never_takes_the_name_of_another_group():
    rows = [TrajectorySample(TRAJECTORY, group_id=group) for group in ("g", "g#2", "g#2", "h")]
    data = JobData("d", tuple(repeated_sample(row, copy) for copy in range(3) for row in rows))
    assert [len(group) for group in trajectory_groups(data)] == [1, 2, 1] * 3


@pytest.mark.parametrize("repeat", [0, -1, -0.5, 2.0, 0.0, float("nan"), float("inf"), True, "2", None])
def test_a_repeat_outside_its_range_is_refused(repeat):
    with pytest.raises(MessageError, match="repeat must be"):
        request_sets([{"name": "a", "repeat": repeat}])


def test_one_set_cannot_appear_with_two_repeats_and_a_benchmark_cannot_repeat():
    with pytest.raises(MessageError, match="twice"):
        request_sets([{"name": "a", "repeat": 2}, {"name": "a", "repeat": 3}])
    with pytest.raises(MessageError):
        request_sets([{"benchmark": "a", "repeat": 2}])
