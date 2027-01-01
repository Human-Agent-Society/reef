"""The candidate artifacts and tasks of an evaluation, and the evaluation data that its rollouts keep.

``ScenarioCandidates`` answers the evaluation service's reads of a scenario (``CandidateArtifacts``): the runtime and
the artifact that a rollout evaluates, and the task directories that it runs. It also keeps each model call and
verifier trajectory of a rollout as an item of the scenario owner's data store.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Lock

from reef.artifact.artifact import Artifact
from reef.control.scenario.access import ScenarioAccess
from reef.core.evaluation.calls import EvaluationCall, EvaluationTrajectory
from reef.core.records_types import (
    FALLBACK_RECORD_KEY,
    UNENCODABLE_RECORD_ERRORS,
    fallback_record_payload,
    is_utf8_json,
)
from reef.core.serving import ServedArtifact
from reef.evaluation.service.endpoints import CandidateArtifacts
from reef.inference.contracts import InferenceRuntime
from reef.protocol.base import ReefError
from reef.storage.coordination.served_models import ServedModels
from reef.storage.data.items import NewItem, ScenarioArchivedError
from reef.storage.data.store import DataStore
from reef.storage.scenario.record_items import evaluation_call_item, evaluation_trajectory_item

logger = logging.getLogger(__name__)


class ScenarioCandidates(CandidateArtifacts):
    """The evaluation service's reads of the loaded scenarios of a process, and the writes of its evaluation data.

    Values: ``access`` holds each scenario under its lock. Its registry stores each
    scenario's settings and samples. ``data_store`` is the deployment's data store, or None in a deployment without
    one, which keeps no evaluation data. ``served_models`` gives the routes of each scenario.
    ``evaluation_data_known`` maps each scenario whose owner is not its own name
    to the data store, owner and generation of its evaluation data (``evaluation_data``); ``lock`` guards it.

    Purpose: the dispatcher makes one, and the evaluation service's ``LocalCandidateEndpoints`` reads it. The
    dispatcher calls ``forget`` when it deletes a scenario.
    """

    def __init__(self, access: ScenarioAccess, data_store: DataStore | None, served_models: ServedModels) -> None:
        self.access = access
        self.served_models = served_models
        self.data_store = data_store
        self.evaluation_data_known: dict[str, tuple[DataStore, str, str]] = {}
        self.lock = Lock()

    def forget(self, scenario: str) -> None:
        """Drop what ``evaluation_data`` remembered of ``scenario``, which was deleted."""
        with self.lock:
            self.evaluation_data_known.pop(scenario, None)

    @contextmanager
    def serving_runtime(self, scenario: str, served: ServedArtifact) -> Iterator[InferenceRuntime]:
        """The runtime of ``scenario``, which serves the model of ``served`` now (``CandidateArtifacts``).

        ``served`` is a route of ``scenario`` still when one of its routes, active or beside, has the same URL and
        model name. With a weight component, the route also has the same artifact ID, since the artifact is the
        weights. Without one, the artifact ID names a snapshot, such as a harness, and says nothing of the model."""
        with self.access.locked(scenario) as current:
            runtime, has_weights = current.runtime, current.components.loaded_component is not None
        if runtime is None:
            raise ReefError(f"scenario {scenario!r} has no runtime")
        handler = runtime.handler_for(served.url)
        if handler is not None and handler.tracks_requests:
            # One rollout can make several calls through its loopback endpoint.
            request_id = self.served_models.begin_request(scenario, served, require_artifact=has_weights)
            if request_id is None:
                raise ReefError(f"scenario {scenario!r} no longer serves the model that this evaluation started with")
            try:
                yield runtime
            finally:
                self.served_models.end_request(request_id)
            return
        for route in self.served_models.read_scenario(scenario).values():
            if (route.url, route.model_name) == (served.url, served.model_name) and (
                not has_weights or route.artifact_id == served.artifact_id
            ):
                yield runtime
                return
        raise ReefError(f"scenario {scenario!r} no longer serves the model that this evaluation started with")

    def candidate(self, scenario: str, artifact_id: str, component: str | None) -> tuple[InferenceRuntime, Artifact]:
        """The runtime of ``scenario`` and the materialized artifact ``artifact_id`` (``CandidateArtifacts``)."""
        with self.access.locked(scenario) as current:
            runtime = current.runtime
            if runtime is None:
                raise ReefError(f"scenario {scenario!r} has no runtime")
            # The candidate's own component is made local outside the scenario lock.
            selected, snapshot = current.resolve_artifact(artifact_id, component)
            components = current.components
        return runtime, components.component_artifact(snapshot, selected.component).materialize()

    def hold_task(self, task_directory: Path) -> AbstractContextManager[None]:
        """Keep a task directory of the deployment's task file store on disk until the block ends
        (``CandidateArtifacts``)."""
        return nullcontext() if self.data_store is None else self.data_store.task_files.hold(task_directory)

    def candidate_task(self, scenario: str, task_name: str) -> Path:
        """The directory of the Harbor task ``task_name`` of ``scenario`` here (``CandidateArtifacts``)."""
        return self.candidate_task_version(scenario, task_name)[0]

    def candidate_task_version(
        self, scenario: str, task_name: str, *, stored: bool = False
    ) -> tuple[Path, str | None]:
        """The directory and stored digest of the current task used by ``scenario``; with ``stored``, the directory
        of the stored files (``TaskFileStore.stored_path``). A managed archive keeps the last version of a task
        that belonged to this scenario's eval split.

        The scenario's lock covers the read of the task's item, not the read of its directory. The task file store
        can wait for a long time before it gives a directory, and every lookup of the scenario in this process waits
        for the lock."""
        with self.access.locked(scenario) as current:
            samples = self.access.registry.storage.sample_store(scenario, current.store)
            item = None if samples is None else samples.task_item(task_name)
            # An unpinned evaluation has only a name. Archival withdraws its live use, but the
            # retained metadata still records which scenario could evaluate that task.
            if samples is not None and item is None and samples.data.deleted_items.lifecycle is not None:
                retained = samples.data.read_reference(samples.owner, task_name)
                if retained is not None and retained.kind == "task" and retained.scenarios.get(scenario) == "eval":
                    item = retained
        if samples is None or item is None:
            raise ReefError(f"scenario {scenario!r} uses no task {task_name!r}")
        if stored:
            path = samples.data.stored_task_path_for_digest(item.owner, item.digest)
        else:
            path = samples.data.task_path(item)
        return path, item.digest

    def candidate_task_for_digest(self, scenario: str, task_name: str, digest: str, *, stored: bool = False) -> Path:
        """The directory of the version of ``task_name`` with ``digest`` in the scenario owner's task file store;
        with ``stored``, the directory of the stored files (``TaskFileStore.stored_path``)."""
        with self.access.locked(scenario) as current:
            samples = self.access.registry.storage.sample_store(scenario, current.store)
        if samples is None:
            raise ReefError(f"scenario {scenario!r} has no sample store")
        if stored:
            path = samples.data.stored_task_path_for_digest(samples.owner, digest)
        else:
            path = samples.data.task_path_for_digest(samples.owner, digest)
        if path.name != task_name:
            raise ReefError(f"the files with digest {digest} do not belong to task {task_name!r}")
        return path

    def package_uri(self, owner: str, item: str) -> str:
        current = self.data_store.read_reference(owner, item) if self.data_store is not None else None
        if (
            current is None
            or current.kind != "artifact"
            or not current.content
            or current.content.get("kind") != "harness"
            or "harbor_package" not in current.metadata
            or current.metadata.get("adapter") not in (None, "harbor")
        ):
            raise ValueError("the Harbor package is no longer available to this workspace")
        uri = current.content.get("source_uri")
        if not isinstance(uri, str) or not uri:
            raise ValueError("the Harbor package has no source")
        return uri

    def task_owner(self, scenario: str) -> str | None:
        """The owner that the record of ``scenario`` stores, or None (``CandidateArtifacts``). Unlike
        ``scenario_owner``, it does not give the scenario's own name for a record without an owner."""
        if not self.access.registry.directory.has(scenario):
            return None
        return self.access.registry.storage.read_settings(scenario).owner

    def write_evaluation_call(
        self,
        data: DataStore,
        owner: str,
        generation: str,
        item: NewItem,
        scenario: str,
        artifact_id: str | None,
        evaluation_id: str,
        call: EvaluationCall,
    ) -> None:
        """Persist ``item``, falling back to an ASCII-JSON payload if the call body cannot be linked or encoded."""
        try:
            data.create(owner, [item], generation=generation)
        except UNENCODABLE_RECORD_ERRORS as exc:
            fallback_payload = fallback_record_payload(
                call.request or {},
                call.response,
                exc,
                artifact_id=artifact_id,
                include_response=False,
            )
            summary = call.summary
            if summary.finish_reason is not None and (
                "\0" in summary.finish_reason or not is_utf8_json(summary.finish_reason)
            ):
                summary = replace(summary, finish_reason=None)
            fallback = evaluation_call_item(
                scenario,
                artifact_id,
                evaluation_id,
                replace(call, summary=summary, request=fallback_payload, response={}),
            )
            data.create(owner, [fallback], generation=generation)
            logger.warning(
                "stored fallback record %s for evaluation %s in %s: %s",
                fallback.item_id,
                evaluation_id,
                scenario,
                fallback_payload[FALLBACK_RECORD_KEY]["reason"],
            )

    def add_evaluation_call(
        self, scenario: str, evaluation_id: str, artifact_id: str | None, call: EvaluationCall
    ) -> None:
        """Keep ``call`` of evaluation ``evaluation_id`` as a record item of the owner of ``scenario``, for the current
        generation of the scenario (``CandidateArtifacts``). ``ReefError`` without a data store;
        ``ScenarioArchivedError`` when the scenario was archived meanwhile. An unencodable or unlinkable request or
        response body is stored as a fallback record.

        The create checks the generation under the data store's lock, so a generation that ``evaluation_data``
        remembered and that ended meanwhile refuses the call. Then the call is written once more, with the
        scenario's data read again, as a call that came after the end."""
        item = evaluation_call_item(scenario, artifact_id, evaluation_id, call)
        data, owner, generation = self.evaluation_data(scenario)
        try:
            self.write_evaluation_call(data, owner, generation, item, scenario, artifact_id, evaluation_id, call)
        except ScenarioArchivedError:
            with self.lock:
                if self.evaluation_data_known.get(scenario) == (data, owner, generation):
                    self.evaluation_data_known.pop(scenario)
            data, owner, generation = self.evaluation_data(scenario)
            self.write_evaluation_call(data, owner, generation, item, scenario, artifact_id, evaluation_id, call)

    def add_evaluation_trajectory(self, scenario: str, evaluation_id: str, trajectory: EvaluationTrajectory) -> None:
        """Keep ``trajectory``, which a verifier of evaluation ``evaluation_id`` wrote, as a trajectory item of the
        owner of ``scenario`` (``CandidateArtifacts``). Only a create of record items checks a generation, so this
        one does not. ``ReefError`` without a data store."""
        data, owner, _ = self.evaluation_data(scenario)
        data.create(owner, [evaluation_trajectory_item(scenario, evaluation_id, trajectory)])

    def evaluation_data(self, scenario: str) -> tuple[DataStore, str, str]:
        """The data store that keeps the evaluation data of ``scenario``, the scenario's owner and its current
        generation. ``ReefError`` without a data store.

        The first read takes the scenario's lock and the data store's lock of the scenario. Each model call of an
        evaluation is kept with these values, so all calls of a scenario waited for both locks, one call at a time
        in each process and in the Cell. The values are remembered (``evaluation_data_known``) once the scenario
        has an owner other than its own name: such an owner is set at creation and does not change
        (``set_scenario_owner``), and a create checks the generation itself. A scenario with the default owner
        can still take another one, so each of its reads takes the locks."""
        if self.data_store is None:
            raise ReefError("this deployment has no data store, so it keeps no evaluation data")
        with self.lock:
            known = self.evaluation_data_known.get(scenario)
        if known is not None:
            return known
        with self.access.locked(scenario):
            owner = self.access.registry.storage.read_settings(scenario).owner or scenario
            known = (self.data_store, owner, self.data_store.scenario_generation(owner, scenario))
        if owner != scenario:
            with self.lock:
                self.evaluation_data_known[scenario] = known
        return known


__all__ = ["ScenarioCandidates"]
