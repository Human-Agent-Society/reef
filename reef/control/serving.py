"""What each scenario serves: its active artifact, the artifacts it serves beside it and their traffic weights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from reef.artifact.artifact import ArtifactNotFoundError, SnapshotNotRestorableError
from reef.control.recipe.rounds.loop import RoundActivation, RoundChoiceError, RoundKeepsActiveError
from reef.control.scenario.commit_artifacts import ComponentArtifact
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.workers.served_models import ServedModelsPublisher
from reef.core.serving import ServedArtifact
from reef.protocol.base import ReefError
from reef.storage.coordination.served_models import ServedModels


class ScenarioServing(RoundActivation):
    """Read and change what the loaded scenarios of a process serve.

    Values: ``registry`` holds the loaded scenarios and their locks. The ServedModels in routes supplies
    each scenario's traffic weights. The optional ServedModelsPublisher (publisher) writes changes.
    It is absent in processes that do not run control. They can only read the routes. Each commit
    notifies the registry's lifecycle owner.

    Purpose: the dispatcher makes one. The scenario API routes, and the activation of an evaluated candidate, call it.
    """

    def __init__(
        self,
        registry: ScenarioRegistry,
        routes: ServedModels,
        publisher: ServedModelsPublisher | None,
    ) -> None:
        self.registry = registry
        self.routes = routes
        self.publisher = publisher

    def published_routes(self, scenario: str) -> tuple[ServedArtifact, ...] | None:
        """Read the published routes without loading the scenario or allocating a per-name lock.

        An unknown or deleted scenario has no selection. A registered scenario waiting for
        its first deployment has an empty tuple. Check deletion after reading the route snapshot.
        """
        if not self.registry.directory.has(scenario):
            return None
        rows = self.routes.read_scenario(scenario)
        if self.registry.was_deleted(scenario):
            return None
        return tuple(rows.values())

    def activate_round_artifact(
        self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
    ) -> None:
        """Serve the candidate that a round of the scenario's recipe run chose (``RoundLoop``).

        The errors of ``Scenario.resolve_artifact`` for the choice become ``RoundChoiceError``. The checks and the
        activation are in one hold of the scenario's lock and of its operation lock, so neither a person nor a
        training commit activates an artifact in between.
        """
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            with current.commits.lock:
                status = current.artifact_status()
                name = component if component is not None else next(iter(status))
                active = status[name]["active"]
                if active not in (replaces, artifact_id):
                    raise RoundKeepsActiveError(f"another artifact, {active}, was activated while the round was open")
                try:
                    current.resolve_artifact(artifact_id, name)
                except (ValueError, ArtifactNotFoundError, SnapshotNotRestorableError) as exc:
                    raise RoundChoiceError(str(exc)) from exc
                current.artifact_changes.activate(artifact_id, name)
            self.publish_selection(current)

    def activate(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Make ``artifact_id`` the active artifact of ``component`` in ``scenario``; no training start moves."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            changed = current.artifact_changes.activate(artifact_id, component)
            self.publish_selection(current)
            return changed

    def publish_selection(self, current: Scenario) -> None:
        """Publish the active selection of ``current`` after a commit that can have changed it, while the caller holds
        the scenario's lock."""
        if self.publisher is not None:
            self.publisher.publish(current, retry_failed=True)
        self.registry.lifecycle.scenario_committed(current, publish_served=False)

    def redeploy(self, scenario: str) -> None:
        """Deploy the engines of what ``scenario`` serves again, also when they run its current settings (RFC #1299):
        a new serving request replaces the current one, and stops its work. A scenario that serves nothing, or a
        dispatcher without serving, changes nothing."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            if current.serving_config_refusal is not None:
                raise ValueError(
                    f"scenario {scenario!r} cannot redeploy: its stored serving config is refused "
                    f"({current.serving_config_refusal})"
                )
            if self.publisher is not None:
                self.publisher.publish(current, redeploy=True)

    def set_serves(self, current: Scenario, serves: bool) -> None:
        """Persist and apply the serving flag while the caller holds the scenario lock."""
        settings = self.registry.storage.read_settings(current.name)
        if settings.serves != serves:
            self.registry.storage.write_settings(current.name, replace(settings, serves=serves))
        current.set_serves(serves)

    def set_served(self, scenario: str, served: Mapping[str, int], component: str | None = None) -> dict[str, Any]:
        """Make ``served`` what ``scenario`` serves of ``component``, and return the mapping (RFC #1325).

        ``served`` maps the artifact IDs of one component to traffic weights: integers from 0 to 100 that sum to
        100, or it is empty.

        An empty ``served`` makes the scenario serve nothing, of every component, so ``component`` must be None.
        The scenario stops serving the artifacts beside its active selection, its traffic split goes, and control
        withdraws its routes: no artifact answers its inference requests. The active selection and every training
        start stay, and the scenario still trains. The result is ``{"served": {}}``.

        With one or more artifacts, the scenario serves again if it served nothing, and it serves exactly these
        artifacts of the component; the other components serve the artifacts of the active selection. The artifact with
        the largest weight, the first in sorted order among equals, is the active one: it answers every request
        that names no artifact and gets no bucket. With more than one weight above 0, the weights are the traffic
        split, and an artifact whose route does not exist yet leaves its requests to the active artifact. An
        artifact with weight 0 answers only the requests that name it. ``component`` may be left out when the
        scenario has one component.

        Raise ``ScenarioNotFoundError`` for an unknown scenario, the errors of ``Scenario.resolve_artifact`` for an
        artifact that is not one of the component, and ``ValueError`` when this service does not run control or when
        an empty ``served`` comes with a ``component``. Raise ``ReefError`` when ``served`` names more artifacts than
        the runtime keeps loaded at once (``require_served_capacity``). These checks (``check_served``) precede every
        change, so the scenario then serves what it served, or still serves nothing, with the same commit history,
        routes and traffic split.
        """
        if self.publisher is None:
            raise ValueError("this service does not run control, so it cannot change what a scenario serves")
        if not served:
            with self.registry.lock_for(scenario):
                current = self.registry.require(scenario)
                self.check_served(current, served, component)
                for artifact_id in sorted(current.artifact_catalog.served_beside()):
                    current.artifact_changes.stop_serving(artifact_id)
                self.set_serves(current, False)
                self.publisher.publish(current)
                self.publisher.write_traffic_weights(scenario, {})
                self.registry.lifecycle.scenario_committed(current, publish_served=False)
                return {"served": {}}
        active_id = self.active_of(served)
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            self.check_served(current, served, component)
            name = current.artifact_snapshot(active_id, component)[0]
            beside = self.beside_of(current, name)
            others = set(served) - {active_id}
            # The artifact that is active now keeps its route while the new one starts.
            for artifact_id in sorted(others - beside):
                current.artifact_changes.serve(artifact_id, name)
            current.artifact_changes.activate(active_id, name)
            for artifact_id in sorted(beside - others):
                current.artifact_changes.stop_serving(artifact_id)
            split = dict(served) if sum(weight > 0 for weight in served.values()) > 1 else {}
            self.set_serves(current, True)
            self.publisher.publish(current, retry_failed=True)
            self.publisher.write_traffic_weights(scenario, split)
            self.registry.lifecycle.scenario_committed(current, publish_served=False)
            return {"served": self.served_mapping(current)[name]}

    @staticmethod
    def active_of(served: Mapping[str, int]) -> str:
        """The artifact that a non-empty ``served`` makes active: the one with the largest weight, the first in
        sorted order among equals."""
        return min(served, key=lambda artifact_id: (-served[artifact_id], artifact_id))

    @staticmethod
    def beside_of(current: Scenario, component: str) -> set[str]:
        """The artifacts of ``component`` that ``current`` serves beside its active selection."""
        return {
            artifact_id
            for artifact_id, entry in current.artifact_catalog.served_beside().items()
            if entry.component == component
        }

    def check_served(
        self,
        current: Scenario,
        served: Mapping[str, int],
        component: str | None = None,
        *,
        sets_serving_config: bool = False,
    ) -> None:
        """Raise the error with which ``set_served`` would refuse ``served`` and ``component``, and change nothing.

        The caller holds the scenario's lock. ``sets_serving_config`` says that the caller stores a checked serving
        config before it changes what ``current`` serves, so a refused stored one does not count. A training result
        can still start to wait for its commit after this check, and ``set_served`` then raises
        ``CommitPendingError``.
        """
        if self.publisher is None:
            raise ValueError("this service does not run control, so it cannot change what a scenario serves")
        artifacts = current.commit_artifacts
        if not served:
            if component is not None:
                raise ValueError("an empty served mapping stops the whole scenario: leave component out")
            if current.artifact_catalog.served_beside():
                artifacts.require_no_pending_commit("stop serving an artifact")
            return
        if current.serving_config_refusal is not None and not sets_serving_config:
            raise ValueError(
                f"scenario {current.name!r} cannot change served artifacts: its stored serving config is refused "
                f"({current.serving_config_refusal})"
            )
        active_id = self.active_of(served)
        name = current.artifact_snapshot(active_id, component)[0]
        for artifact_id in served:
            current.artifact_snapshot(artifact_id, name)
        if name != "weights" and current.missing_weights():
            raise ReefError("select weights before serving another component")
        self.require_served_capacity(current, name, sorted(served))
        beside, others = self.beside_of(current, name), set(served) - {active_id}
        for artifact_id in sorted({active_id} | (others - beside)):
            selected, _ = current.resolve_artifact(artifact_id, name)
            if artifact_id != active_id:
                current.artifact_changes.require_serves_beside(selected)
        if beside != others or current.artifact_status()[name]["active"] != active_id:
            artifacts.require_no_pending_commit("change the served artifacts")

    def require_served_capacity(self, current: Scenario, component: str, artifact_ids: Sequence[str]) -> None:
        """Raise ``ReefError`` when the runtime of ``current`` cannot keep ``artifact_ids`` loaded at once.

        ``artifact_ids`` are all the artifacts of ``component`` that the scenario shall serve, in sorted order: one
        or more. They are more than the runtime keeps loaded when ``component`` is the one that the runtime loads
        (``ScenarioComponents.loaded_component``) and their count exceeds
        ``InferenceRuntime.served_artifact_capacity``. An artifact of any other component loads nothing: the active
        weights answer for it. The same holds for every artifact of a scenario without a runtime or without a loaded
        component.

        The count is that of the mapping alone. An artifact that the mapping stops takes no part in it, though it
        can hold its engine for a while after the change; the runtime refuses a load that finds no free engine.
        """
        runtime = current.runtime
        if runtime is None or component != current.components.loaded_component:
            return
        capacity = runtime.served_artifact_capacity
        if capacity is None or len(artifact_ids) <= capacity:
            return
        limit = (
            "answers only from the snapshot it has loaded"
            if capacity == 1
            else f"keeps at most {capacity} artifacts of component {component!r} loaded at once"
        )
        raise ReefError(
            f"scenario {current.name!r}'s runtime {limit}, so it cannot serve the {len(artifact_ids)} artifacts "
            f"that the mapping names: {', '.join(artifact_ids)}"
        )

    def served_mapping(self, current: Scenario) -> dict[str, dict[str, int]]:
        """What ``current`` serves, by component: each served artifact of the component with its traffic weight.

        The served artifacts are the active one and those that the scenario serves beside it. Without a traffic
        split the active artifact has 100 and the others 0. With a split, each has its weight, and the active
        artifact also has the weights of the artifacts that the scenario does not serve, since it answers their
        requests. A scenario that serves nothing (``ScenarioSettings.serves`` is false) has an empty mapping for
        each component.
        """
        if not self.registry.storage.read_settings(current.name).serves or current.missing_weights():
            return {name: {} for name in current.artifact_status()}
        weights = dict(self.routes.read_traffic_weights(current.name))
        beside = current.artifact_catalog.served_beside()
        mapping: dict[str, dict[str, int]] = {}
        for name, status in current.artifact_status().items():
            active_id = status["active"]
            if active_id is None:
                mapping[name] = {}
                continue
            served = {active_id, *(artifact_id for artifact_id, entry in beside.items() if entry.component == name)}
            if set(weights) & served:
                unserved = sum(weight for artifact_id, weight in weights.items() if artifact_id not in served)
                mapping[name] = {artifact_id: weights.get(artifact_id, 0) for artifact_id in sorted(served)}
                mapping[name][active_id] += unserved
            else:
                mapping[name] = {artifact_id: 100 if artifact_id == active_id else 0 for artifact_id in sorted(served)}
        return mapping

    def restore(self, scenario: str, commit_number: int) -> Mapping[str, str]:
        """Restore the complete selection at a recorded commit number and queue its serving startup."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            selection = current.artifact_changes.restore(commit_number)
            self.publish_selection(current)
            return selection


__all__ = ["ScenarioServing"]
