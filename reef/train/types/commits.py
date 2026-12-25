from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PreparedCommit:
    """Trainer state captured before publishing a step.

    ``consumed_ids`` names the training requests and the samples that the commit
    consumes, for recovery. ``released_ids`` names the requests that the trainer
    forgets after the commit.

    ``metrics`` is the objective's step result, carried opaquely: its schema is
    owned by the backend that produced it; the trainer and commit history
    never interpret it, and the harness manifest republishes it verbatim as
    ``gate``. It rides the commit record because that is the only durable
    version-keyed store, so training metrics remain available when the
    resulting version is served.
    """

    algorithm_state: Mapping[str, Any]
    consumed_ids: frozenset[str] = frozenset()
    released_ids: frozenset[str] = frozenset()
    metrics: Mapping[str, Any] | None = None
    training_job_id: str | None = None
    #: The artifact that the step's job named as its start (``TrainingCommit.train_from``), or None.
    train_from: str | None = None
    #: True for a candidate checkpoint with an explicit start and no automatic activation.
    isolated: bool = False
