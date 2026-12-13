"""Decide when to start a named recipe program from elapsed time or newly available training samples.

Control supplies the time and an untrained-sample snapshot. The caller saves the returned cursor together
with the accepted run. Polling alone changes nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Self

from reef.control.recipe.interface import ControlQueries
from reef.control.recipe.program import json_copy, object_copy
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue, canonical_json, require_integer, require_text

SAMPLE_PAGE = 1_000
MAX_PENDING_SAMPLES = 10_000
SAMPLE_POLL_SECONDS = 30.0


@dataclass(frozen=True)
class TriggerFire:
    """One start request with a nonempty ID, a JSON object of program inputs and its JSON cursor after acceptance."""

    request_id: str
    inputs: dict[str, JsonValue]
    cursor: JsonValue

    def __post_init__(self) -> None:
        require_text(self.request_id, "trigger request ID")
        object.__setattr__(self, "inputs", object_copy(self.inputs))
        object.__setattr__(self, "cursor", json_copy(self.cursor))


@dataclass(frozen=True)
class RunTrigger:
    """A named program, JSON inputs and exactly one condition for starting it.

    An interval is a finite positive number of seconds. Fire on the first poll, then at most once per
    interval from the last accepted start. A late poll coalesces all missed intervals into one start.

    A data trigger takes the first ``new_samples`` eligible IDs in storage order, between one and
    ``MAX_PENDING_SAMPLES``, as ``inputs.sample_ids``. Its cursor counts starts and tracks offered IDs still untrained.
    Wait for jobs to release their samples before pruning the cursor. At capacity wait for samples to
    drain rather than silently dropping IDs. An ID removed from the cursor and later reintroduced counts
    as newly available.
    """

    name: str
    inputs: dict[str, JsonValue]
    interval_seconds: float | None = None
    new_samples: int | None = None

    def __post_init__(self) -> None:
        require_text(self.name, "trigger name")
        object.__setattr__(self, "inputs", object_copy(self.inputs))
        if (self.interval_seconds is None) == (self.new_samples is None):
            raise ValueError("a trigger requires exactly one of interval_seconds and new_samples")
        if self.new_samples is not None:
            require_integer(self.new_samples, "new_samples", minimum=1)
            if self.new_samples > MAX_PENDING_SAMPLES:
                raise ValueError(f"new_samples cannot exceed {MAX_PENDING_SAMPLES}")
            if "sample_ids" in self.inputs:
                raise ValueError("a new_samples trigger supplies inputs.sample_ids")
        else:
            seconds = self.interval_seconds
            if (
                not isinstance(seconds, int | float)
                or isinstance(seconds, bool)
                or not math.isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError("interval_seconds must be a finite positive number")
            object.__setattr__(self, "interval_seconds", float(seconds))

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Read ``name``, optional ``inputs`` and one of ``interval_seconds`` or ``new_samples``."""
        if not isinstance(config, Mapping) or set(config) - {"name", "inputs", "interval_seconds", "new_samples"}:
            raise PluginConfigError("expected a trigger with name, inputs and interval_seconds or new_samples")
        if "interval_seconds" in config and "new_samples" in config:
            raise PluginConfigError("a trigger takes only one of interval_seconds and new_samples")
        try:
            name = require_text(config.get("name"), "trigger name")
            return cls(name, config.get("inputs", {}), config.get("interval_seconds"), config.get("new_samples"))
        except (ValueError, OverflowError) as exc:
            raise PluginConfigError(f"invalid trigger: {exc}") from exc

    def due_in_seconds(self, now: float, previous: JsonValue) -> float | None:
        """Seconds to the next interval or idle sample check, without reading control."""
        if self.interval_seconds is None:
            return SAMPLE_POLL_SECONDS
        if previous is None:
            return 0.0
        if not isinstance(previous, int | float) or isinstance(previous, bool) or not math.isfinite(previous):
            raise ValueError("an interval trigger cursor must be a finite time")
        return max(0.0, self.interval_seconds - (now - previous))

    def poll(self, now: float, previous: JsonValue, control: ControlQueries) -> TriggerFire | None:
        """One request due at this TimePassed event, or None. A replay gets the same request ID."""
        inputs = dict(self.inputs)
        cursor: JsonValue
        if self.new_samples is None:
            if self.due_in_seconds(now, previous) != 0:
                return None
            cursor = float(now)
            occurrence = previous
        else:
            if control.running_job_ids():
                return None
            if previous is None:
                previous = {"starts": 0, "pending": []}
            if not isinstance(previous, dict) or type(starts := previous.get("starts")) is not int or starts < 0:
                raise ValueError("a sample trigger cursor must have a nonnegative start count")
            selected, pending = sample_batch(control, previous.get("pending"), self.new_samples)
            if len(selected) < self.new_samples or len(pending) > MAX_PENDING_SAMPLES:
                return None
            inputs["sample_ids"] = list(selected)
            occurrence = starts + 1
            cursor = {"starts": occurrence, "pending": list(pending)}
        identity = canonical_json([self.name, self.interval_seconds, self.new_samples, inputs, occurrence])
        return TriggerFire("trigger-" + sha256(identity.encode()).hexdigest(), inputs, cursor)


def sample_batch(control: ControlQueries, previous: JsonValue, count: int) -> tuple[list[str], list[str]]:
    """Return up to count fresh training IDs and the next pending IDs in storage order.

    The previous poll's last ID may have trained. Only page within this snapshot, starting from the head
    so that a formerly held sample anywhere in the queue can become eligible.
    """
    if not isinstance(previous, list) or len(previous) > MAX_PENDING_SAMPLES:
        raise ValueError("a sample trigger cursor must be a bounded list of IDs")
    seen = {require_text(item, "sample ID") for item in previous}
    selected: list[str] = []
    pending: list[str] = []
    after = None
    while page := control.untrained_samples(SAMPLE_PAGE, after):
        for sample in page:
            if sample.split != "train":
                continue
            if sample.sample_id in seen:
                pending.append(sample.sample_id)
                seen.remove(sample.sample_id)
            elif len(selected) < count:
                selected.append(sample.sample_id)
                pending.append(sample.sample_id)
            if len(selected) == count and not seen:
                return selected, pending
        after = page[-1].sample_id
    return selected, pending


__all__ = ["RunTrigger", "TriggerFire"]
