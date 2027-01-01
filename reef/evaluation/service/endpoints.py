"""The endpoints that answer the model calls of an evaluation rollout from its candidate artifact.

An ``EvaluationRolloutWorker`` opens a ``CandidateEndpoints`` around each rollout. It gives the rollout's task
directory, the endpoint of the candidate's model (``CandidateEndpoint``), and keeps each call and verifier trajectory
of the rollout in the data store. ``LocalCandidateEndpoints`` answers the calls on loopback in the worker's process
(``reef.evaluation.service.artifact_endpoint``), with the candidates and the stores that ``CandidateArtifacts`` gives.
"""

from __future__ import annotations

import atexit
import errno
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from reef.artifact.artifact import Artifact
from reef.artifact.files import ArtifactFiles
from reef.artifact.sources import ArtifactSources
from reef.core.evaluation.calls import EvaluationCall, EvaluationTrajectory
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import EvaluationRollout
from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint, ProviderCooldowns
from reef.evaluation.service.artifact_endpoint_server import EndpointRegistration, SharedArtifactEndpointHost
from reef.execution.workers import ItemDeferredError, ItemFailedError
from reef.inference.contracts import InferenceRuntime
from reef.protocol.base import ReefError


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

    def package_files(self, owner: str, item: str) -> ArtifactFiles:
        """Open an isolated package after checking the current item and workspace grant."""
        raise ValueError("these endpoints cannot open a Harbor package")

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


class CandidateArtifacts(ABC):
    """Finds the candidate of an evaluation rollout, and keeps the rollout's calls.

    ``candidate(scenario, artifact_id, component)`` returns the runtime of ``scenario`` and the materialized
    artifact that ``artifact_id`` names for ``component``. It raises ``ReefError`` for a scenario without a
    runtime, and as ``Scenario.resolve_artifact`` does for an unknown artifact or component.
    ``serving_runtime(scenario, served)`` returns the runtime alone, for a rollout that calls the model that the
    scenario serves. ``served`` is the route of that model when Reef accepted the evaluation. It raises ``ReefError``
    when the scenario does not serve that model at that route now, and for a scenario without a runtime.
    ``candidate_task(scenario, task_name)`` returns the directory of one of its tasks here.
    ``task_owner(scenario)`` returns the owner that the record of ``scenario`` stores, whose data holds its tasks.
    ``add_evaluation_call(scenario, evaluation_id, artifact_id, call)`` keeps one call of a rollout to the candidate
    ``artifact_id`` (None for a rollout without a candidate, whose verifier can still make calls) as a record item of the scenario's owner (``reef.storage.scenario.record_items.evaluation_call_item``).
    ``add_evaluation_trajectory(scenario, evaluation_id, trajectory)`` keeps one trajectory that a rollout's verifier
    wrote as a trajectory item of that owner (``reef.storage.scenario.record_items.evaluation_trajectory_item``).

    Purpose: the dispatcher implements it; ``LocalCandidateEndpoints`` calls it for each rollout.
    """

    @abstractmethod
    def candidate_task(self, scenario: str, task_name: str) -> Path:
        """The directory of the Harbor task ``task_name`` of ``scenario`` on this process's file system, which the task
        file store fetches when another process stored it. ``ReefError`` for a task that the scenario does not use."""

    def candidate_task_for_digest(self, scenario: str, task_name: str, digest: str, *, stored: bool = False) -> Path:
        """The directory of the pinned version of ``task_name`` in the scenario's owner's task file store. With
        ``stored``, it is the directory of the stored files (``TaskFileStore.stored_path``), for a template build."""
        raise ReefError("this candidate provider cannot read a task by files digest")

    def candidate_task_version(
        self, scenario: str, task_name: str, *, stored: bool = False
    ) -> tuple[Path, str | None]:
        """The current task directory and its stored files digest, or None when the digest is unavailable. With
        ``stored``, the directory is that of the stored files (``TaskFileStore.stored_path``); the default provider
        has one directory for both."""
        return self.candidate_task(scenario, task_name), None

    def task_owner(self, scenario: str) -> str | None:
        """The owner that the record of ``scenario`` stores (``ScenarioSettings.owner``); None when the scenario does
        not exist or its record stores no owner. It never puts the scenario's name in place of a missing owner."""
        return None

    def package_uri(self, owner: str, item: str) -> str:
        """The current source of a workspace Harbor package. Reject deleted or replaced items."""
        raise ValueError("this provider cannot read a Harbor package")

    def hold_task(self, task_directory: Path) -> AbstractContextManager[None]:
        """Keep ``task_directory``, which ``candidate_task_version`` or ``candidate_task_for_digest`` returned, on
        disk until the block ends (``TaskFileStore.hold``). The default holds nothing."""
        return nullcontext()

    @abstractmethod
    def serving_runtime(self, scenario: str, served: ServedArtifact) -> AbstractContextManager[InferenceRuntime]:
        """Hold the scenario's published runtime for the lifetime of the rollout endpoint."""

    @abstractmethod
    def candidate(
        self, scenario: str, artifact_id: str, component: str | None
    ) -> tuple[InferenceRuntime, Artifact]: ...

    @abstractmethod
    def add_evaluation_call(
        self, scenario: str, evaluation_id: str, artifact_id: str | None, call: EvaluationCall
    ) -> None: ...

    @abstractmethod
    def add_evaluation_trajectory(
        self, scenario: str, evaluation_id: str, trajectory: EvaluationTrajectory
    ) -> None: ...


class LocalCandidateEndpoints(CandidateEndpoints):
    """The candidate's model, on loopback in the process of the evaluation worker: an ``ArtifactEndpoint`` that
    sends each call to the engine that inference started, or to its scenario's runtime for an engine with no address.

    Values: ``artifacts`` finds the candidate of each rollout. ``cooldowns`` holds the rate-limit waits that the
    endpoints of all its rollouts share. Purpose: the evaluation worker opens it around each rollout.
    """

    def __init__(
        self,
        artifacts: CandidateArtifacts,
        *,
        sources: ArtifactSources | None = None,
        require_pinned_inputs: bool = False,
    ) -> None:
        self.require_pinned_inputs = require_pinned_inputs
        self.artifacts = artifacts
        self.sources = sources
        self.cooldowns = ProviderCooldowns()
        self.host_lock = threading.Lock()
        self.shared_host: SharedArtifactEndpointHost | None = None

    def ensure_shared_host(self) -> SharedArtifactEndpointHost:
        with self.host_lock:
            if self.shared_host is None:
                host = SharedArtifactEndpointHost()
                host.start()
                self.shared_host = host
                atexit.register(self.close)
            return self.shared_host

    def close(self) -> None:
        with self.host_lock:
            host, self.shared_host = self.shared_host, None
        if host is not None:
            atexit.unregister(self.close)
            host.close()

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        return self.read_version(rollout, stored=False)

    def stored_task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        return self.read_version(rollout, stored=True)

    def read_version(self, rollout: EvaluationRollout, *, stored: bool) -> tuple[Path, str | None]:
        """Apply the same version policy to a template build and its trial."""
        if rollout.task_digest is None:
            if self.require_pinned_inputs:
                raise ItemFailedError(f"Task {rollout.task_name!r} has no saved version. Start a new evaluation.")
            return self.artifacts.candidate_task_version(rollout.scenario, rollout.task_name, stored=stored)
        task_directory = self.artifacts.candidate_task_for_digest(
            rollout.scenario, rollout.task_name, rollout.task_digest, stored=stored
        )
        return task_directory, rollout.task_digest

    def package_files(self, owner: str, item: str) -> ArtifactFiles:
        if self.sources is None:
            raise ValueError("no source reader for isolated Harbor packages")
        uri = self.artifacts.package_uri(owner, item)
        return self.sources.reader(uri).open_harbor_package(uri, owner)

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
        artifact = None
        if rollout.served is not None:
            # The calls go to the model that the scenario serves, also those of a harness artifact.
            held = self.artifacts.serving_runtime(rollout.scenario, rollout.served)
        elif rollout.artifact_id is not None:
            runtime, artifact = self.artifacts.candidate(rollout.scenario, rollout.artifact_id, rollout.component)
            held = nullcontext(runtime)
        else:
            raise ValueError("a rollout without a model has no candidate to open")
        # Each rollout is its own conversation, also when the tasks of an evaluation start with the same messages.
        session_key = f"evaluation:{rollout.evaluation_id}:{rollout.task_index}:{rollout.repeat}"
        with ExitStack() as stack:
            runtime = stack.enter_context(held)
            endpoint = ArtifactEndpoint(
                runtime,
                artifact,
                served,
                log_probs=rollout.log_probs,
                cooldowns=self.cooldowns,
                session_key=session_key,
                serving_config=rollout.serving_config,
            )
            host = self.ensure_shared_host()
            entry = EndpointRegistration(endpoint)
            endpoint_id, url = host.register_entry(entry)
            try:
                yield CandidateEndpoint(url, None)
            finally:
                try:
                    host.unregister(endpoint_id)
                finally:
                    if rollout.served is not None:
                        entry.hold_until_idle(stack)

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        self.artifacts.add_evaluation_call(rollout.scenario, rollout.evaluation_id, rollout.artifact_id, call)

    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        self.artifacts.add_evaluation_trajectory(rollout.scenario, rollout.evaluation_id, trajectory)


__all__ = ["CandidateArtifacts", "CandidateEndpoint", "CandidateEndpoints", "LocalCandidateEndpoints"]
