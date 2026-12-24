"""What control's trainers judge samples against: the artifacts that a scenario served, and how far data lags."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from reef.protocol.samples import Sample, TrajectorySample


@dataclass(frozen=True)
class ServedArtifacts:
    """The artifacts that a scenario served, as its commit history holds them, and the commit that last changed them.

    Values: ``artifact_ids`` is a finite tuple of artifact IDs, oldest first, with no two neighbors equal: the
    artifacts of the served component that the scenario's creation and each activating commit bound. The last one
    is the artifact that the scenario serves now. ``beside_artifact_ids`` is the set of artifacts that the scenario
    serves beside its active selection. ``commit_number`` is a non-negative int: the number of the newest commit that
    changed what the scenario serves (an activation, a restore, a sync, a serve or a stop of serving), or 0 before
    any. A commit number never recurs, so it names one point of the served history. All are empty or 0 for a scenario
    that serves no artifact of its own. The constructor refuses equal neighbors and a negative or non-int
    ``commit_number``.
    Purpose: ``Scenario.served_artifacts`` makes it. Each trainer's record selection judges the samples against it
    (``lags_behind``) and stores ``commit_number`` when its judgment is done; control waits for that before an
    automatic job.
    """

    artifact_ids: tuple[str, ...] = ()
    beside_artifact_ids: frozenset[str] = frozenset()
    commit_number: int = 0

    def __post_init__(self) -> None:
        if any(first == second for first, second in pairwise(self.artifact_ids)):
            raise ValueError("served artifact IDs have no two neighbors equal")
        if isinstance(self.commit_number, bool) or not isinstance(self.commit_number, int) or self.commit_number < 0:
            raise ValueError(f"commit_number must be a non-negative int, got {self.commit_number!r}")

    def to_json(self) -> dict[str, Any]:
        """These served artifacts as a JSON object, which ``from_json`` reads back. ``beside_artifact_ids`` is sorted."""
        return {
            "artifact_ids": list(self.artifact_ids),
            "beside_artifact_ids": sorted(self.beside_artifact_ids),
            "commit_number": self.commit_number,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> ServedArtifacts:
        """The value that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(tuple(value["artifact_ids"]), frozenset(value["beside_artifact_ids"]), value["commit_number"])


def sampling_artifacts(samples: Iterable[Sample]) -> frozenset[str | None]:
    """The artifacts that the staleness of ``samples`` depends on: the artifact that produced each ``TrajectorySample``
    (``TrajectorySample.artifact_id``), or None for one that names none.

    A trajectory whose turns no model sampled (``TrajectorySample.policy_sampled``), such as a demonstration, adds
    nothing. Neither does a ``TaskSample``: the algorithm rolls it out with the weights that it trains. The result
    depends only on the content, so ``ClassicRecipe.judge`` keeps it until the digest of the content changes.
    """
    return frozenset(
        sample.artifact_id for sample in samples if isinstance(sample, TrajectorySample) and sample.policy_sampled
    )


def lags_behind(artifact_ids: Set[str | None], served: ServedArtifacts, max_artifact_lag: int) -> bool:
    """Whether an artifact of ``artifact_ids``, the ``sampling_artifacts`` of some samples, lags more than
    ``max_artifact_lag``, a non-negative int, artifacts behind the artifact that ``served`` serves now.

    An artifact lags when it is unknown (None), is not in ``served.artifact_ids``, or has more than
    ``max_artifact_lag`` artifacts after its last position there. An artifact that the scenario serves beside its
    active selection does not lag. With an empty ``served.artifact_ids`` none lags.
    """
    if not served.artifact_ids:
        return False
    newest = served.artifact_ids[-(max_artifact_lag + 1) :]
    return not artifact_ids <= served.beside_artifact_ids.union(newest)


__all__ = ["ServedArtifacts", "lags_behind", "sampling_artifacts"]
