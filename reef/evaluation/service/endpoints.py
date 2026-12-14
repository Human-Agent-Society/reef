"""The endpoints that answer the model calls of an evaluation rollout from its candidate artifact.

An ``EvaluationRolloutWorker`` opens a ``CandidateEndpoints`` around each rollout. It gives the rollout's task
directory, the endpoint of the candidate's model (``CandidateEndpoint``), and keeps each call and verifier trajectory
of the rollout in the data store. ``LocalCandidateEndpoints`` answers the calls on loopback in the worker's process
(``reef.evaluation.service.artifact_endpoint``).
"""

from __future__ import annotations

import errno
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from reef.core.evaluation import EvaluationCall, EvaluationTrajectory
from reef.core.served_models import ServedArtifact
from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint, CandidateArtifacts, ProviderCooldowns
from reef.evaluation.service.messages import EvaluationRollout
from reef.execution.workers import ItemDeferredError


@dataclass(frozen=True)
class CandidateEndpoint:
    """Where one rollout reaches the candidate's model.

    Values: ``url`` is a non-empty base URL that answers the model calls of a rollout from the candidate; ``token`` is the bearer token that opens it, or None without authentication.

    Purpose: ``CandidateEndpoints.open`` makes it; the worker's rollout runner calls it.
    """

    url: str
    token: str | None


class CandidateEndpoints(ABC):
    """Opens the endpoint of a candidate artifact for the time of one rollout, and keeps the calls of the rollout.

    Purpose: an ``EvaluationRolloutWorker`` opens one around each rollout, with the value that reaches the engine
    that inference started for the candidate (``LocalCandidateEndpoints``). It keeps each call of the rollout as the
    call ends (``add_call``). A ``TaskTemplateWorker`` reads each task's directory and owner from it.
    """

    @abstractmethod
    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        """The Harbor task directory of ``rollout``'s task on this process's file system, and its stored digest.

        For a pinned rollout (``task_digest`` set) it is the directory of that digest, and that digest. Otherwise it
        is the current version, which can change between attempts, and its digest, or None when the digest is
        unknown. A returned digest identifies the directory. Scoring uses this lookup.
        """

    def stored_task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        """As ``task_version``, with the directory of the stored files (``TaskFileStore.stored_path``).

        Template preparation uses this lookup. The trials' view of a task can wait until the task's build is done,
        and the template build does that build. The default is ``task_version``: it is for endpoints whose trials
        read the stored files.
        """
        return self.task_version(rollout)

    @contextmanager
    def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
        """The value of ``task_version``, whose directory stays on disk until the block ends.

        A trial reads its task directory when it starts, and again when its verifier starts, which can be hours
        later. So the rollout worker holds the directory for the whole trial. The default holds nothing: it is for a
        resolver whose directories stay. An endpoint whose directories are in a cache that removes them overrides this
        method, and keeps the directory from removal in the block.
        """
        yield self.task_version(rollout)

    def task_owner(self, rollout: EvaluationRollout) -> str | None:
        """The owner that the record of ``rollout``'s scenario stores now, whose data holds the task's item; None when
        the record stores none. These endpoints read no scenario record, so the owner is None; endpoints that read
        one return its owner."""
        return None

    @abstractmethod
    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        """The endpoint of ``rollout``'s candidate, until the block ends."""

    @abstractmethod
    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        """Keep ``call``, a call of ``rollout``, as a record item in the data store
        (``reef.storage.scenario.record_items.evaluation_call_item``)."""

    @abstractmethod
    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        """Keep ``trajectory``, which the verifier of ``rollout`` wrote, as a trajectory item in the data store
        (``reef.storage.scenario.record_items.evaluation_trajectory_item``)."""


class LocalCandidateEndpoints(CandidateEndpoints):
    """The candidate's model, on loopback in the process of the evaluation worker: an ``ArtifactEndpoint`` that
    sends each call to the engine that inference started, or to its scenario's runtime for an engine with no address.

    Values: ``artifacts`` finds the candidate of each rollout. ``cooldowns`` holds the rate-limit waits that the
    endpoints of all its rollouts share. Purpose: the evaluation worker opens it around each rollout.
    """

    def __init__(self, artifacts: CandidateArtifacts) -> None:
        self.artifacts = artifacts
        self.cooldowns = ProviderCooldowns()

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        if rollout.task_digest is None:
            return self.artifacts.candidate_task_version(rollout.scenario, rollout.task_name)
        task_directory = self.artifacts.candidate_task_for_digest(
            rollout.scenario, rollout.task_name, rollout.task_digest
        )
        return task_directory, rollout.task_digest

    def stored_task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        if rollout.task_digest is None:
            return self.artifacts.candidate_task_version(rollout.scenario, rollout.task_name, stored=True)
        task_directory = self.artifacts.candidate_task_for_digest(
            rollout.scenario, rollout.task_name, rollout.task_digest, stored=True
        )
        return task_directory, rollout.task_digest

    def task_owner(self, rollout: EvaluationRollout) -> str | None:
        return self.artifacts.task_owner(rollout.scenario)

    @contextmanager
    def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
        """The value of ``task_version``, which the task file store holds until the block ends
        (``CandidateArtifacts.hold_task``). A store with no room for the task's files makes the rollout wait: the
        trials that hold the store's directories free the room when they end."""
        try:
            task_directory, task_digest = self.task_version(rollout)
        except OSError as error:
            if error.errno not in {errno.ENOSPC, errno.EDQUOT}:
                raise
            raise ItemDeferredError(f"waiting for task file space: {error}") from error
        with self.artifacts.hold_task(task_directory):
            yield task_directory, task_digest

    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        runtime, artifact = self.artifacts.candidate(rollout.scenario, rollout.artifact_id, rollout.component)
        # Each rollout is its own conversation, also when the tasks of an evaluation start with the same messages.
        session_key = f"evaluation:{rollout.evaluation_id}:{rollout.task_index}:{rollout.repeat}"
        with ArtifactEndpoint(
            runtime, artifact, served, log_probs=rollout.log_probs, cooldowns=self.cooldowns, session_key=session_key
        ) as endpoint:
            yield CandidateEndpoint(endpoint.url, None)

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        self.artifacts.add_evaluation_call(rollout.scenario, rollout.evaluation_id, rollout.artifact_id, call)

    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        self.artifacts.add_evaluation_trajectory(rollout.scenario, rollout.evaluation_id, trajectory)


__all__ = ["CandidateEndpoint", "CandidateEndpoints", "LocalCandidateEndpoints"]
