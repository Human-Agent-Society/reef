"""Transport-independent reads of a scenario's training samples.

``list_samples`` reads the data items that the scenario uses, and ``read_next_job`` reads the samples that one trainer's
next automatic job takes. No aiohttp types appear here. ``reef.control.api.routes.samples`` adapts it to HTTP.
"""

from __future__ import annotations

from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.protocol.training.job_data import SAMPLE_KINDS, SampleKind

#: The most samples that one listing returns.
MAX_SAMPLES_PER_PAGE = 1000


def list_samples(
    dispatcher: Dispatcher, scenario: str, *, after_sequence: int, limit: int, kind: SampleKind | None = None
) -> dict[str, Any]:
    """The stored samples after ``after_sequence``, at most ``limit``, only ``kind``'s if given, as ``{scenario,
    samples, next}``.

    Each sample is ``ListedSample.to_json``: ``{sample_id, sequence, kind, digest, split, component, group, held_set,
    train_counts, stale}``, one for each use: ``held_set`` is the name of the held benchmark or trajectory set that
    gives the use, or null (RFC #1420). ``next`` is the ``after`` of the next page, or None after the last sample.
    Raise ``ValueError`` for a negative ``after_sequence``, a ``limit`` outside 1 to ``MAX_SAMPLES_PER_PAGE`` or an
    unknown ``kind``.
    """
    if after_sequence < 0 or not 1 <= limit <= MAX_SAMPLES_PER_PAGE:
        raise ValueError(f"after must be non-negative and limit between 1 and {MAX_SAMPLES_PER_PAGE}")
    if kind is not None and kind not in SAMPLE_KINDS:
        raise ValueError(f"kind is one of {SAMPLE_KINDS}")
    page = dispatcher.listed_samples(scenario, after_sequence=after_sequence, limit=limit, kind=kind)
    return {
        "scenario": scenario,
        "samples": [stored.to_json() for stored in page],
        "next": page[-1].sequence if len(page) == limit else None,
    }


def read_next_job(dispatcher: Dispatcher, scenario: str, component: str | None) -> dict[str, Any]:
    """The next automatic job of the trainer of ``component`` as ``{scenario, component, training_mode, samples}``."""
    return {"scenario": scenario, "component": component, **dispatcher.next_job(scenario, component)}
