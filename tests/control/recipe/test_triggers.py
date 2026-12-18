"""Idle recipe program triggers survive restarts and changes in the set of untrained samples."""

import json
from dataclasses import dataclass

import pytest
from tests.support.procedures import StateOnly

from reef.control.recipe.interface import SampleSummary
from reef.control.recipe.triggers import MAX_PENDING_SAMPLES, RunTrigger
from reef.core.plugins import PluginConfigError


@dataclass
class AvailableSamples(StateOnly):
    """A changing snapshot with short pages and a cursor valid only within the current snapshot."""

    ids: tuple[str, ...] = ()
    busy: bool = False

    def running_job_ids(self) -> tuple[str, ...]:
        return ("job",) if self.busy else ()

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        start = 0 if after is None else self.ids.index(after) + 1
        return tuple(
            SampleSummary(key, "task", None, "imported", "eval" if key == "test" else "train")
            for key in self.ids[start : start + min(2, limit)]
        )


@pytest.mark.unit
def test_interval_coalesces_missed_starts_and_keeps_the_id_until_accepted() -> None:
    config = {"name": "score", "interval_seconds": 10, "inputs": {"tasks": ["math"]}}
    trigger = RunTrigger.from_config(config)
    control = StateOnly()
    assert trigger.due_in_seconds(10, None) == 0
    first = trigger.poll(10, None, control)
    assert first and first.inputs == {"tasks": ["math"]}
    config["inputs"]["tasks"].append("another")
    first.inputs.clear()
    replay = trigger.poll(11, None, control)
    assert replay and replay.request_id == first.request_id and replay.inputs == {"tasks": ["math"]}
    cursor = json.loads(json.dumps(first.cursor))
    assert trigger.due_in_seconds(18, cursor) == 2
    assert trigger.poll(19, cursor, control) is None
    later = trigger.poll(104, cursor, control)
    assert later and later.request_id != first.request_id
    assert trigger.poll(104, later.cursor, control) is None
    assert trigger.due_in_seconds(104, later.cursor) == 10
    assert trigger.poll(114, later.cursor, control) is not None


@pytest.mark.unit
def test_new_samples_take_one_batch_per_poll_and_do_not_count_evaluation_tasks() -> None:
    config = {"name": "fit", "new_samples": 2, "inputs": {"seed": 42}}
    trigger = RunTrigger.from_config(config)
    control = AvailableSamples(ids=("a", "test"))
    assert trigger.poll(1, None, control) is None
    control.ids += ("b", "c", "d")
    first = trigger.poll(2, None, control)
    assert first and first.inputs == {"seed": 42} and first.cursor["pending"] == ["a", "b"]
    assert trigger.poll(3, None, control) == first
    restored = RunTrigger.from_config(config)
    second = restored.poll(4, json.loads(json.dumps(first.cursor)), control)
    assert second and second.inputs == {"seed": 42} and second.cursor["pending"] == ["a", "b", "c", "d"]
    assert second.request_id != first.request_id
    assert restored.poll(5, second.cursor, control) is None
    assert restored.due_in_seconds(5, second.cursor) > 0


@pytest.mark.unit
def test_a_missing_last_id_does_not_skip_older_eligible_samples_or_repeat_pending_ones() -> None:
    trigger = RunTrigger.from_config({"name": "fit", "new_samples": 2})
    control = AvailableSamples(ids=("a", "b"))
    first = trigger.poll(1, None, control)
    assert first
    control.ids = ("older", "a", "c")
    second = trigger.poll(2, first.cursor, control)
    assert second and second.inputs == {} and set(second.cursor["pending"]) == {"older", "a", "c"}
    control.ids += ("d",)
    assert trigger.poll(3, second.cursor, control) is None
    control.ids = ("d", "e")
    third = trigger.poll(4, second.cursor, control)
    assert third and third.cursor == {"starts": 3, "pending": ["d", "e"]}


@pytest.mark.unit
def test_a_job_hiding_a_sample_does_not_make_that_sample_new_on_release() -> None:
    trigger = RunTrigger.from_config({"name": "fit", "new_samples": 1})
    control = AvailableSamples(ids=("a",))
    first = trigger.poll(1, None, control)
    assert first
    control.ids, control.busy = ("b",), True
    assert trigger.poll(2, first.cursor, control) is None
    control.ids, control.busy = ("a", "b"), False
    second = trigger.poll(3, first.cursor, control)
    assert second and second.inputs == {} and second.cursor["pending"] == ["a", "b"]


@pytest.mark.unit
def test_full_cursor_waits_until_pending_ids_drain(monkeypatch) -> None:
    monkeypatch.setattr("reef.control.recipe.triggers.MAX_PENDING_SAMPLES", 2)
    trigger = RunTrigger.from_config({"name": "fit", "new_samples": 1})
    control = AvailableSamples(ids=("a", "b", "c"))
    cursor = {"starts": 2, "pending": ["a", "b"]}
    assert trigger.poll(1, cursor, control) is None
    control.ids = ("b", "c")
    fire = trigger.poll(2, cursor, control)
    assert fire and fire.inputs == {} and fire.cursor == {"starts": 3, "pending": ["b", "c"]}


@pytest.mark.unit
def test_reintroduced_batches_have_distinct_ids_after_the_original_samples_have_drained() -> None:
    trigger = RunTrigger.from_config({"name": "fit", "new_samples": 1})
    cursor = None
    requests = set()
    for key in ("a", "b", "a", "b"):
        fire = trigger.poll(1, cursor, AvailableSamples(ids=(key,)))
        assert fire and fire.request_id not in requests
        requests.add(fire.request_id)
        cursor = fire.cursor


@pytest.mark.unit
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"name": " ", "new_samples": 1},
        {"new_samples": 1, "extra": 1},
        {"new_samples": 1, "interval_seconds": 10},
        {"new_samples": 1, "inputs": {"sample_ids": []}},
        {"new_samples": 1, "inputs": {"a": float("nan")}},
        {"new_samples": 1, "inputs": []},
        {"new_samples": False},
        {"new_samples": 1.5},
        {"new_samples": MAX_PENDING_SAMPLES + 1},
        {"interval_seconds": 0},
        {"interval_seconds": True},
        {"interval_seconds": float("inf")},
    ],
)
def test_invalid_config(config) -> None:
    with pytest.raises(PluginConfigError):
        RunTrigger.from_config({"name": "fit", **config})
