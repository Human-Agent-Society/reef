"""Serve the weights of every scenario in engine groups that start when they are needed, each with its model.

An engine group is the engines that run one model with one engine input on GPUs of their own. Its name carries its
model (``engine_group_name``), so a process that never starts a group still knows the model of a group's URL.

- Full weights: a group's engines hold one checkpoint at a time, so each served checkpoint needs a group: a
  scenario's active checkpoint, and each checkpoint that a scenario serves beside it. ``EngineGroupsRuntime`` starts
  a group of the scenario's model when a checkpoint needs one and stops it when no route names the checkpoint any
  more, which frees its GPUs for another scenario.
- Adapters: a group of one base model serves the adapters of every scenario of that model.
  ``AdapterGroupsRuntime`` starts the group of a model at the first activation of a scenario of that model.

A scenario's model is the one that it names (``InferenceRuntime.set_scenario_model``), else the deployment's.
``EngineGroupLauncher`` starts and stops the groups on the deployment's GPUs. This module starts no engine and
imports no engine library.
"""

from __future__ import annotations

import base64
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from reef.artifact.artifact import Artifact
from reef.core.errors import ReefError
from reef.core.evaluation import ArtifactKind
from reef.core.served_models import ServedArtifact
from reef.core.values import JsonValue
from reef.inference.interfaces import InferenceHandler, InferenceRuntime, full_weight_name
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime, SavedWeightServingRuntime

logger = logging.getLogger(__name__)

#: The longest name of an engine group: a URL path segment of the component (``ENGINE_GROUP_NAME``).
MAX_ENGINE_GROUP_NAME = 255


def engine_group_name(kind: str, number: int, model: str) -> str:
    """The name of the engine group ``number`` of ``kind`` whose engines run ``model``: ``<kind>-<number>-<model>``,
    with ``model`` in unpadded base64url, so ``engine_group_model`` reads the model back from the name alone.

    ``kind`` is ``full`` or ``adapter``, ``number`` a positive int and ``model`` non-empty. Raise ``ValueError`` for
    any other value, and for a model whose name would be longer than ``MAX_ENGINE_GROUP_NAME``.
    """
    if kind not in ("full", "adapter") or isinstance(number, bool) or not isinstance(number, int) or number <= 0:
        raise ValueError("an engine group name has the kind full or adapter and a positive number")
    if not model:
        raise ValueError("an engine group runs a non-empty model")
    name = f"{kind}-{number}-{base64.urlsafe_b64encode(model.encode()).decode().rstrip('=')}"
    if len(name) > MAX_ENGINE_GROUP_NAME:
        raise ValueError(f"the model {model!r} is too long to name an engine group")
    return name


def engine_group_model(name: str) -> str | None:
    """The model of the engine group named ``name`` (``engine_group_name``), or None for a name of another form."""
    kind, _, rest = name.partition("-")
    number, _, encoded = rest.partition("-")
    if kind not in ("full", "adapter") or not number.isdecimal() or not encoded:
        return None
    try:
        model = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode()
        # The name is the model's only when the model names the group again: no other encoding names it.
        return model if engine_group_name(kind, int(number), model) == name else None
    except ValueError:
        # Not base64url (binascii.Error), not UTF-8 (UnicodeDecodeError), or an empty or too long model.
        return None


class EngineGroupLauncher(ABC):
    """Start and stop the engine groups of one ``EngineGroupsRuntime`` on its deployment's GPUs.

    Values: ``capacity`` is the positive number of engine groups that the GPUs hold at once. ``model_path`` is the
    non-empty model of a scenario that names none, and ``inference_timeout_s`` the positive request timeout of
    every group. ``base_url`` is an HTTP(S) URL of the deployment's engines, which names no group.

    ``start_group`` starts the engines of a new group of a model, opened, on GPUs that no other group of this
    launcher holds: a ``FullWeightServingRuntime`` whose engines are paused for full-weight snapshots, an
    ``AdapterServingRuntime`` for adapter snapshots. ``stop_group`` shuts a group down and stops its engines, which
    frees its GPUs. ``stop_all``
    stops every group that runs on the deployment's GPUs, also one that an earlier serving owner started.
    ``handler_for`` gives the request handler of a group's URL in any process, also one that never opens the
    runtime. Every operation that reaches the engines carries the serving-owner sequence of
    ``set_owner_sequence``.

    Purpose: a runtime factory makes one for the deployment's components; ``EngineGroupsRuntime`` holds it and is
    its only caller.
    """

    @property
    @abstractmethod
    def capacity(self) -> int: ...

    @property
    @abstractmethod
    def model_path(self) -> str: ...

    @property
    @abstractmethod
    def inference_timeout_s(self) -> float: ...

    @property
    @abstractmethod
    def base_url(self) -> str: ...

    @property
    @abstractmethod
    def inference_handler(self) -> InferenceHandler:
        """A handler of the engines' requests, whose serving fields every group's handler has."""

    @abstractmethod
    def handler_for(self, url: str) -> InferenceHandler | None:
        """The handler of the group at ``url``, for the model that the group's name carries, or None when ``url``
        names no group of the launcher's GPUs."""

    @abstractmethod
    def set_owner_sequence(self, sequence: int) -> None:
        """Set the serving-owner sequence that every later operation on the engines carries."""

    @abstractmethod
    def stop_all(self) -> None:
        """Stop every engine group that runs on the launcher's GPUs, the groups of an earlier owner included."""

    @abstractmethod
    def start_group(self, name: str, model: str) -> SavedWeightServingRuntime:
        """Start the group ``name``, whose engines run ``model``, on free GPUs and return its opened runtime.

        Raise ``ReefError`` when no GPUs are free for one more group. A start that fails stops what it started.
        """

    @abstractmethod
    def stop_group(self, name: str, group: SavedWeightServingRuntime) -> None:
        """Shut ``group``, which ``start_group(name)`` returned, down and stop its engines, which frees its GPUs.

        The engines stop also when the shutdown raises; then the call raises that error after the stop.
        """


@dataclass(frozen=True)
class GroupBinding:
    """The checkpoint that one engine group serves.

    Values: ``scenario`` and ``artifact_id`` are non-empty and name the scenario's checkpoint. ``route`` is the
    route of the group's last verified load of the checkpoint: its ``artifact_id`` is ``artifact_id``, its URL is
    the group's URL, and its model name is the load's ``full_weight_name``.

    Purpose: ``EngineGroupsRuntime`` records one for each group after a verified load, and finds a checkpoint's
    group, and a route's group, by it.
    """

    scenario: str
    artifact_id: str
    route: ServedArtifact

    def __post_init__(self) -> None:
        if not self.scenario or not self.artifact_id:
            raise ValueError("a group binding names a scenario and an artifact")
        if self.route.artifact_id != self.artifact_id:
            raise ValueError("a group binding's route names the binding's artifact")


class EngineGroupsRuntime(InferenceRuntime):
    """Serve the full-weight checkpoints of every scenario, each in the engines of its own engine group.

    Values: ``launcher`` starts and stops the groups. ``models`` maps each scenario that names a model to that
    model (``set_scenario_model``); any other scenario's model is ``launcher.model_path`` (``model_of``). ``groups``
    maps the name of each running group to its ``FullWeightServingRuntime``, and ``bindings`` maps the name of each group that holds a verified checkpoint
    to its ``GroupBinding``; no two bindings name the same checkpoint of one scenario. ``active`` maps each
    scenario that has an active checkpoint to the name of its group, which ``bindings`` holds with that scenario.
    ``opened`` is whether ``open`` succeeded. ``stopped`` is whether ``shutdown`` ran; from then on the runtime
    starts no group and loads no checkpoint. ``lock`` serializes ``open``, each load, each release and
    ``shutdown``.

    Each served checkpoint has its own group of its scenario's model, on GPUs that no other group holds. A scenario's
    first activation starts a group. A later activation of another checkpoint of the scenario loads into the group of its active
    checkpoint, in place, as one full-weight runtime does; the other groups keep their checkpoints. A checkpoint
    that the scenario serves beside the active one (``serve_artifact``) gets a group of its own. A group stops when
    ``stop_serving`` releases its checkpoint, which frees its GPUs. When no GPUs are free for a new group, the load
    raises ``ReefError`` and changes no binding.

    The runtime binds each scenario separately (``binds_per_scenario``), with its own model
    (``serves_scenario_models``), so scenarios that train full weights share it (``shared_by_training_scenarios``). It answers only from the checkpoints that it has loaded
    (``serves_any_artifact`` is False). A new serving owner takes over no group: ``open`` stops every group of the
    deployment's GPUs, and each scenario loads into new groups.

    Purpose: the remote serving factory builds one for full-weight snapshots. The inference worker opens and drives
    it. Other processes build it without opening it and read ``handler_for``. Building it touches no engine.
    """

    def __init__(self, launcher: EngineGroupLauncher) -> None:
        super().__init__(base_url=launcher.base_url, inference_timeout_s=launcher.inference_timeout_s)
        self.launcher = launcher
        self.models: dict[str, str] = {}
        self.groups: dict[str, FullWeightServingRuntime] = {}
        self.bindings: dict[str, GroupBinding] = {}
        self.active: dict[str, str] = {}
        self.opened = False
        self.stopped = False
        self.lock = threading.RLock()
        self.next_group_number = 1

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.launcher.inference_handler

    @property
    def model_path(self) -> str:
        return self.launcher.model_path

    @property
    def served_artifact_capacity(self) -> int:
        """The number of groups that the GPUs hold at once, which bounds the checkpoints of one scenario."""
        return self.launcher.capacity

    @property
    def binds_per_scenario(self) -> bool:
        return True

    @property
    def shared_by_training_scenarios(self) -> bool:
        return True

    @property
    def serves_scenario_models(self) -> bool:
        return True

    def set_scenario_model(self, scenario: str, model: str | None) -> None:
        with self.lock:
            if model is None:
                self.models.pop(scenario, None)
            else:
                self.models[scenario] = model

    def model_of(self, scenario: str) -> str:
        """The model of ``scenario``: the one that it names, else the launcher's."""
        return self.models.get(scenario, self.launcher.model_path)

    def handler_for(self, url: str) -> InferenceHandler | None:
        return self.launcher.handler_for(url)

    def set_owner_sequence(self, sequence: int) -> None:
        self.launcher.set_owner_sequence(sequence)

    def open(self) -> None:
        """Stop every group that runs on the GPUs, so that the scenarios load into groups of this owner.

        A second call after a successful one does nothing. ``ReefError`` after ``shutdown``.
        """
        with self.lock:
            if self.stopped:
                raise ReefError("the engine groups shut down, so they start no engines any more")
            if self.opened:
                return
            self.launcher.stop_all()
            self.opened = True

    def group_of(self, scenario: str, artifact_id: str) -> str | None:
        """The name of the group that holds ``artifact_id`` of ``scenario``, or None."""
        for name, binding in self.bindings.items():
            if (binding.scenario, binding.artifact_id) == (scenario, artifact_id):
                return name
        return None

    def load(self, artifact: Artifact, scenario: str, *, in_active_group: bool) -> str:
        """Make a group serve ``artifact`` of ``scenario``; return the name of the group.

        The group is the one that holds the checkpoint already, which loads nothing while its binding holds; else
        with ``in_active_group`` the group of the scenario's active checkpoint, which loads in place; else a new
        group. A load that fails raises: a new group then stops, and a group that held a checkpoint keeps it as its
        recovery target, with no new binding. ``ReefError`` when the runtime is not open or shut down, and when no
        GPUs are free for a new group.
        """
        if self.stopped:
            raise ReefError("the engine groups shut down, so they load no checkpoint any more")
        if not self.opened:
            raise ReefError(
                "the engine groups are not open: only the inference worker, which opens them, changes the engines"
            )
        artifact_id = artifact.artifact_id
        name = self.group_of(scenario, artifact_id)
        if name is None and in_active_group:
            name = self.active.get(scenario)
        started = name is None
        if name is None:
            if len(self.groups) >= self.launcher.capacity:
                raise ReefError(
                    f"each of the {self.launcher.capacity} engine groups that the GPUs hold serves another "
                    f"checkpoint, so artifact {artifact_id!r} of scenario {scenario!r} has no group; a group stops "
                    "when no route names its checkpoint any more"
                )
            name = engine_group_name("full", self.next_group_number, self.model_of(scenario))
            self.next_group_number += 1
            started_group = self.launcher.start_group(name, self.model_of(scenario))
            if not isinstance(started_group, FullWeightServingRuntime):
                raise TypeError(f"engine group {name} serves no full weights, but {type(started_group).__name__}")
            self.groups[name] = started_group
        group = self.groups[name]
        try:
            version = group.activate_checkpoint(artifact)
        except BaseException:
            if started:
                self.release(name)
            raise
        self.bindings[name] = GroupBinding(
            scenario,
            artifact_id,
            ServedArtifact(artifact_id, group.base_url, full_weight_name(group.model_path, version)),
        )
        return name

    def activate_checkpoint(self, artifact: Artifact, *, scenario: str | None = None) -> str:
        """Serve ``artifact`` as the active checkpoint of ``scenario`` (``load``); return its runtime load ID.

        The checkpoints that the scenario serves beside it keep their groups. A raise leaves the active checkpoint
        as it was. ``ReefError`` without ``scenario``.
        """
        if scenario is None:
            raise ReefError("engine groups bind each scenario's checkpoint, so an activation names its scenario")
        with self.lock:
            name = self.load(artifact, scenario, in_active_group=True)
            self.active[scenario] = name
            return self.groups[name].loaded_version

    def serve_artifact(
        self, artifact: Artifact, *, scenario: str, serving_config: Mapping[str, JsonValue]
    ) -> ServedArtifact | None:
        """Serve ``artifact`` beside the active checkpoint of ``scenario``, in a group of its own; return its route.

        ``serving_config`` applies to the scenario's groups first (``apply_serving_config``). None when the binding
        became uncertain after the load, as ``served_artifact`` says.
        """
        self.apply_serving_config(scenario, serving_config)
        with self.lock:
            self.load(artifact, scenario, in_active_group=False)
            return self.served_artifact(artifact.artifact_id, scenario)

    def apply_serving_config(self, scenario: str, override: Mapping[str, JsonValue]) -> None:
        """Apply ``override`` to each group of ``scenario``, so that its checkpoints serve with the same fields."""
        with self.lock:
            for name, binding in self.bindings.items():
                if binding.scenario == scenario:
                    self.groups[name].apply_serving_config(scenario, override)

    def served_model_name(self, scenario: str) -> str:
        """The route name of the scenario's active checkpoint, or the scenario's model while it has none."""
        with self.lock:
            name = self.active.get(scenario)
            if name is None:
                return self.model_of(scenario)
            return self.groups[name].served_model_name(scenario)

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        """The route that the group of ``artifact_id`` of ``scenario`` gives it now. None for a checkpoint without a
        group, and while its group must restore its binding."""
        with self.lock:
            name = self.group_of(scenario, artifact_id)
            if name is None:
                return None
            return self.groups[name].served_artifact(artifact_id, scenario)

    def release(self, name: str) -> None:
        """Stop the group ``name`` and forget its binding, also when the stop raises; then raise that error."""
        group = self.groups.pop(name)
        binding = self.bindings.pop(name, None)
        if binding is not None and self.active.get(binding.scenario) == name:
            self.active.pop(binding.scenario)
        self.launcher.stop_group(name, group)

    def stop_serving(self, served: ServedArtifact) -> None:
        """Stop the group of ``served`` when ``served`` is the route of a group's last verified load.

        Any other value changes nothing: the route of an earlier load, or of a checkpoint without a group. The
        caller knows that no published route uses ``served`` (``InferenceRuntime.stop_serving``), so the group of an
        active checkpoint stops like any other one, and its scenario then has no active checkpoint. The group's
        engines stop, which frees its GPUs.
        """
        with self.lock:
            for name, binding in tuple(self.bindings.items()):
                if binding.route == served:
                    self.release(name)
                    return

    def release_unreferenced_artifacts(self, retained: Collection[ServedArtifact]) -> None:
        """Stop each group whose route has a URL and model name that no route of ``retained`` has (``stop_serving``).

        A group that a route of ``retained`` uses stays, also one that waits for its scheduled stop. A stop that
        raises ends the call after the group is forgotten; the next call stops the groups after it.
        """
        used = {(route.url, route.model_name) for route in retained}
        with self.lock:
            for name, binding in tuple(self.bindings.items()):
                if (binding.route.url, binding.route.model_name) not in used:
                    self.release(name)

    def shutdown(self) -> None:
        """Close admission and shut every group down; the groups' engines keep running for the next owner to stop.

        The call waits for an ``open``, a load or a release that runs. Each group's shutdown runs, also after
        another one raised. The first failure is raised after the last group, and each later failure is logged. A
        second call does nothing.
        """
        self.close_admission()
        failure: Exception | None = None
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            for name, group in self.groups.items():
                try:
                    group.shutdown()
                except Exception as error:
                    if failure is None:
                        failure = error
                    else:
                        logger.exception("the engine group %s did not shut down either", name)
        if failure is not None:
            raise failure


class AdapterGroupsRuntime(InferenceRuntime):
    """Serve each scenario's PEFT adapters in the adapter engine group of its base model.

    Values: ``launcher`` starts and stops the groups. ``models`` maps each scenario that names a model to that model
    (``set_scenario_model``); any other scenario's model is ``launcher.model_path`` (``model_of``). ``groups`` maps
    each model with a running group to the group's name and its ``AdapterServingRuntime``. ``opened``, ``stopped``
    and ``lock`` are as in ``EngineGroupsRuntime``.

    A scenario's first activation starts the group of its model when none runs; the group then serves the adapters
    of every scenario of that model, under the residency rules of ``AdapterServingRuntime``. A group runs until
    ``shutdown``. Every other call goes to the group of the scenario's model, and a scenario whose model has no
    group yet has no route. When no GPUs are free for a new group, the activation raises ``ReefError``.

    The runtime serves each scenario its own adapter (``per_scenario_adapters``) with its own base model
    (``serves_scenario_models``), so scenarios that train adapters share it (``shared_by_training_scenarios``). A
    new serving owner takes over no group: ``open`` stops every group of the deployment's GPUs.

    Purpose: the remote serving factory builds one for adapter snapshots. The inference worker opens and drives it.
    Other processes build it without opening it and read ``handler_for``. Building it touches no engine.
    """

    def __init__(self, launcher: EngineGroupLauncher) -> None:
        super().__init__(base_url=launcher.base_url, inference_timeout_s=launcher.inference_timeout_s)
        self.launcher = launcher
        self.models: dict[str, str] = {}
        self.groups: dict[str, tuple[str, AdapterServingRuntime]] = {}
        self.opened = False
        self.stopped = False
        self.lock = threading.RLock()
        self.next_group_number = 1

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.launcher.inference_handler

    @property
    def model_path(self) -> str:
        return self.launcher.model_path

    @property
    def per_scenario_adapters(self) -> bool:
        return True

    @property
    def shared_by_training_scenarios(self) -> bool:
        return True

    @property
    def serves_scenario_models(self) -> bool:
        return True

    @property
    def served_weight_kind(self) -> ArtifactKind:
        return "model_adapter"

    def set_scenario_model(self, scenario: str, model: str | None) -> None:
        with self.lock:
            if model is None:
                self.models.pop(scenario, None)
            else:
                self.models[scenario] = model

    def model_of(self, scenario: str) -> str:
        """The base model of ``scenario``: the one that it names, else the launcher's."""
        return self.models.get(scenario, self.launcher.model_path)

    def handler_for(self, url: str) -> InferenceHandler | None:
        return self.launcher.handler_for(url)

    def set_owner_sequence(self, sequence: int) -> None:
        self.launcher.set_owner_sequence(sequence)

    def open(self) -> None:
        """Stop every group that runs on the GPUs, so that the scenarios load into groups of this owner. A second
        call after a successful one does nothing. ``ReefError`` after ``shutdown``."""
        with self.lock:
            if self.stopped:
                raise ReefError("the adapter groups shut down, so they start no engines any more")
            if self.opened:
                return
            self.launcher.stop_all()
            self.opened = True

    def group_of(self, scenario: str) -> AdapterServingRuntime | None:
        """The group of the base model of ``scenario``, or None while none runs."""
        found = self.groups.get(self.model_of(scenario))
        return None if found is None else found[1]

    def activate_checkpoint(self, artifact: Artifact, *, scenario: str | None = None) -> str:
        """Serve ``artifact`` as the adapter of ``scenario`` in the group of its base model, which starts when none
        runs; return its runtime load ID. ``ReefError`` without ``scenario``, before ``open``, after ``shutdown``
        and when no GPUs are free for the group. A group whose start fails is not kept."""
        if scenario is None:
            raise ReefError("per-scenario adapters are served for a named scenario")
        with self.lock:
            if self.stopped:
                raise ReefError("the adapter groups shut down, so they load no adapter any more")
            if not self.opened:
                raise ReefError(
                    "the adapter groups are not open: only the inference worker, which opens them, changes the engines"
                )
            group = self.group_of(scenario)
            if group is None:
                model = self.model_of(scenario)
                if len(self.groups) >= self.launcher.capacity:
                    raise ReefError(
                        f"each of the {self.launcher.capacity} engine groups that the GPUs hold serves another base "
                        f"model, so scenario {scenario!r} of {model!r} has no group"
                    )
                name = engine_group_name("adapter", self.next_group_number, model)
                self.next_group_number += 1
                started = self.launcher.start_group(name, model)
                if not isinstance(started, AdapterServingRuntime):
                    raise TypeError(f"engine group {name} serves no adapters, but {type(started).__name__}")
                self.groups[model] = (name, started)
                group = started
            return group.activate_checkpoint(artifact, scenario=scenario)

    def served_model_name(self, scenario: str) -> str:
        """The name that the group of the scenario's model gives it, or the scenario's model while none runs."""
        with self.lock:
            group = self.group_of(scenario)
            return self.model_of(scenario) if group is None else group.served_model_name(scenario)

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        with self.lock:
            group = self.group_of(scenario)
            return None if group is None else group.served_artifact(artifact_id, scenario)

    def serving_adapter_runtime_load_id(self, scenario: str) -> str | None:
        with self.lock:
            group = self.group_of(scenario)
            return None if group is None else group.serving_adapter_runtime_load_id(scenario)

    def adapter_residency_status(self) -> Mapping[str, Any]:
        """The residency of each group (``AdapterResidencyManager.status``), by the group's base model."""
        with self.lock:
            return {model: group.adapter_residency_status() for model, (_, group) in self.groups.items()}

    def apply_serving_config(self, scenario: str, override: Mapping[str, JsonValue]) -> None:
        with self.lock:
            group = self.group_of(scenario)
            if group is not None:
                group.apply_serving_config(scenario, override)

    def stop_serving(self, served: ServedArtifact) -> None:
        """Unload the adapter of ``served`` in the group at its URL; a URL of no group changes nothing."""
        with self.lock:
            for _, group in self.groups.values():
                if group.base_url == served.url:
                    group.stop_serving(served)

    def shutdown(self) -> None:
        """Close admission and shut every group down; the groups' engines keep running for the next owner to stop.
        Each group's shutdown runs, also after another one raised; the first failure is raised after the last
        group. A second call does nothing."""
        self.close_admission()
        failure: Exception | None = None
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            for name, group in self.groups.values():
                try:
                    group.shutdown()
                except Exception as error:
                    if failure is None:
                        failure = error
                    else:
                        logger.exception("the adapter group %s did not shut down either", name)
        if failure is not None:
            raise failure


__all__ = [
    "AdapterGroupsRuntime",
    "EngineGroupLauncher",
    "EngineGroupsRuntime",
    "GroupBinding",
    "engine_group_model",
    "engine_group_name",
]
