"""Serve the weights of every scenario in engine groups that start when they are needed, each with its model.

An engine group is the engines that run one model with one engine input on GPUs of their own. Its name carries its
model (``engine_group_name``), so a process that never starts a group still knows the model of a group's URL.

- Full weights: a group's engines hold one checkpoint at a time, so each served checkpoint needs a group: a
  scenario's active checkpoint, and each checkpoint that a scenario serves beside it. ``EngineGroupsRuntime`` starts
  a group of the scenario's model when a checkpoint needs one. When no route names the checkpoint any more, the
  group's engines stay paused for the next checkpoint of that model, and stop when a group of another model needs
  their GPUs.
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
from typing import Any, Generic, TypeVar

from reef.artifact.artifact import Artifact
from reef.core.evaluation.policy import ArtifactKind
from reef.core.serving import ServedArtifact
from reef.inference.contracts import (
    ArtifactServingConfigurer,
    InferenceHandler,
    InferenceRuntime,
    apply_startup_config,
)
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime, SavedWeightServingRuntime
from reef.inference.types import InferenceOwnerLostError, converted_apis, full_weight_name
from reef.protocol.base import JsonValue, ReefError

logger = logging.getLogger(__name__)

GroupT = TypeVar("GroupT", bound=SavedWeightServingRuntime)

#: The longest name of an engine group: a URL path segment of the component (``ENGINE_GROUP_NAME``).
MAX_ENGINE_GROUP_NAME = 255

#: The errors of a request to an engine group's component that failed: no answer, a refusal, or an answer that is not
#: JSON. ``InferenceOwnerLostError`` is one of them, so a caller that must stop serving then catches it first.
ENGINE_CONTROL_ERRORS = (ReefError, RuntimeError, OSError, ValueError)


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
    def unstarted_group_count(self) -> int:
        """The number of groups whose start failed and whose engines may still hold GPUs, because their stop failed
        too. No caller of ``start_group`` got them, so the launcher stops them itself."""
        return 0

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

    def stop_unstarted(self) -> None:
        """Stop again the groups that ``unstarted_group_count`` counts, until one stopped, which is enough for one more
        group; each other one stays counted.
        ``InferenceOwnerLostError`` when another owner took the engines. The default has no such group."""
        return

    @abstractmethod
    def stop_group(self, name: str, group: SavedWeightServingRuntime) -> None:
        """Shut ``group``, which ``start_group(name)`` returned, down and stop its engines, which frees its GPUs.

        The engines stop also when the shutdown raises; then the call raises that error after the stop. After a call
        that raised, the caller can call it again, and the group's GPUs count as taken until a stop succeeds.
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


class LaunchedGroupsRuntime(InferenceRuntime, ArtifactServingConfigurer, Generic[GroupT]):
    """An inference runtime whose engine groups ``launcher`` starts and stops, each group with one model.

    Values: the class attributes describe the groups of a subclass. ``group_runtime_type`` is the runtime class of
    each group, and ``served_weights`` names its weights in errors. ``group_kind`` is the kind in each group's name
    (``engine_group_name``). ``loaded_item`` names one load in errors. ``group_label`` names the groups in errors and
    logs: ``engine`` or ``adapter``. ``models`` maps each
    scenario that names a model to that model (``set_scenario_model``); any other scenario's model is
    ``launcher.model_path`` (``model_of``). ``overrides`` maps each scenario to the last serving
    config that no running group of it refused, which a group that starts for the scenario's activation gets before
    it loads. ``retiring`` maps the name of each group whose stop failed to its runtime: its engines may still hold
    their GPUs, and it serves nothing again.
    ``opened`` is whether ``open`` succeeded. ``stopped`` is whether
    ``shutdown`` ran; from then on the runtime starts no group and loads nothing. ``lock`` serializes ``open``, each
    load, each release and ``shutdown``. ``next_group_number`` is the number of the next group's name
    (``engine_group_name``).

    Each scenario is served with its own model (``serves_scenario_models``), so the scenarios that train on the
    runtime share it (``shared_by_training_scenarios``). A new serving owner takes over no group: ``open`` stops every
    group of the deployment's GPUs.

    Purpose: ``EngineGroupsRuntime`` and ``AdapterGroupsRuntime`` subclass it and give the running groups
    (``named_groups``).
    """

    group_runtime_type: type[GroupT]
    served_weights: str
    group_kind: str
    loaded_item: str
    group_label: str

    def __init__(self, launcher: EngineGroupLauncher) -> None:
        super().__init__(base_url=launcher.base_url, inference_timeout_s=launcher.inference_timeout_s)
        self.launcher = launcher
        self.models: dict[str, str] = {}
        self.overrides: dict[str, Mapping[str, JsonValue]] = {}
        self.retiring: dict[str, GroupT] = {}
        self.opened = False
        self.stopped = False
        self.lock = threading.RLock()
        self.next_group_number = 1

    @abstractmethod
    def named_groups(self) -> tuple[tuple[str, SavedWeightServingRuntime], ...]:
        """The name and the runtime of each running group."""

    def held_group_count(self) -> int:
        """The number of groups whose engines hold GPUs or may still hold them."""
        return len(self.named_groups()) + self.launcher.unstarted_group_count

    def retire(self, name: str, group: GroupT) -> None:
        """Stop ``group``, which no collection holds. When the stop raises, log the error and keep the group in
        ``retiring``, because its engines may still hold their GPUs; ``reclaim_failed_groups`` stops it again. An
        ``InferenceOwnerLostError`` also reaches the caller, because this process must then serve no more."""
        self.retiring[name] = group
        try:
            self.launcher.stop_group(name, group)
        except InferenceOwnerLostError:
            raise
        except ENGINE_CONTROL_ERRORS:
            logger.exception(
                "the %s group %s did not stop; its GPUs stay reserved until a stop succeeds", self.group_label, name
            )
        else:
            self.retiring.pop(name)

    def reclaim_failed_groups(self) -> None:
        """When the GPUs hold no further group, stop the groups of ``retiring`` again until one stopped, then the
        launcher's failed starts. With free GPUs a load does not wait for a component that may not answer.
        ``ReefError`` when the GPUs hold no further group because a group of ``retiring`` did not stop."""
        for name in tuple(self.retiring):
            if self.held_group_count() < self.launcher.capacity:
                return
            self.retire(name, self.retiring.pop(name))
        if self.held_group_count() >= self.launcher.capacity:
            self.launcher.stop_unstarted()
        if self.retiring and self.held_group_count() >= self.launcher.capacity:
            raise ReefError(f"no GPUs are free: the engine groups {', '.join(self.retiring)} did not stop")

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.launcher.inference_handler

    @property
    def client_apis(self) -> tuple[str, ...]:
        native = self.launcher.inference_handler.native_apis
        return self.apis if native is None else converted_apis(native)

    @property
    def model_path(self) -> str:
        return self.launcher.model_path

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

    def check_loadable(self) -> None:
        """Return when the runtime may load weights: it is open and not shut down. Else raise ``ReefError``."""
        if self.stopped:
            raise ReefError(f"the {self.group_label} groups shut down, so they load no {self.loaded_item} any more")
        if not self.opened:
            raise ReefError(
                f"the {self.group_label} groups are not open: only the inference worker, which opens them, changes "
                "the engines"
            )

    def start_group(self, model: str, refusal: str) -> tuple[str, GroupT]:
        """Start a new group of ``model`` with the next group name; return the name and the group's runtime.

        ``ReefError`` when ``launcher.capacity`` groups run already: the message says that each of them serves
        another ``refusal``. ``TypeError`` when the launcher starts a runtime that is no ``group_runtime_type``.
        """
        if len(self.named_groups()) >= self.launcher.capacity:
            raise ReefError(
                f"each of the {self.launcher.capacity} engine groups that the GPUs hold serves another {refusal}"
            )
        name = engine_group_name(self.group_kind, self.next_group_number, model)
        self.next_group_number += 1
        started = self.launcher.start_group(name, model)
        if not isinstance(started, self.group_runtime_type):
            raise TypeError(f"engine group {name} serves no {self.served_weights}, but {type(started).__name__}")
        return name, started

    def open(self) -> None:
        """Stop every group that runs on the GPUs, so that the scenarios load into groups of this owner.

        A second call after a successful one does nothing. ``ReefError`` after ``shutdown``.
        """
        with self.lock:
            if self.stopped:
                raise ReefError(f"the {self.group_label} groups shut down, so they start no engines any more")
            if self.opened:
                return
            self.launcher.stop_all()
            self.opened = True

    def shutdown(self) -> None:
        """Close admission and shut every group down; the groups' engines keep running for the next owner to stop.

        The call waits for an ``open``, a load or a release that runs. Each group's shutdown runs, also after
        another one raised. The first failure is raised after the last group, and each later failure is logged.
        A retry visits every group. Each group closes only engines whose close has not succeeded.
        """
        self.close_admission()
        failure: Exception | None = None
        with self.lock:
            self.stopped = True
            for name, group in self.named_groups():
                try:
                    group.shutdown()
                except Exception as error:
                    if failure is None:
                        failure = error
                    else:
                        logger.exception("the %s group %s did not shut down either", self.group_label, name)
        if failure is not None:
            raise failure


class EngineGroupsRuntime(LaunchedGroupsRuntime[FullWeightServingRuntime]):
    """Serve the full-weight checkpoints of every scenario, each in the engines of its own engine group.

    Values: as in ``LaunchedGroupsRuntime``, and: ``groups`` maps the name of each running group to its
    ``FullWeightServingRuntime``, and ``bindings`` maps the name of each group that holds a verified checkpoint to its
    ``GroupBinding``; no two bindings name the same checkpoint of one scenario. ``idle`` maps the name of each
    released group to its runtime, the earliest release first: its engines run paused and serve no checkpoint.
    A name is in at most one of ``groups``, ``idle`` and ``retiring``, and together they are at most
    ``launcher.capacity``. ``unconfirmed`` maps the name of each group of ``retiring`` whose engines did not pause
    either to the route of its last checkpoint, which may still answer. ``active`` maps each scenario that has an active checkpoint to the name of its group,
    which ``bindings`` holds with that scenario. ``kept_beside`` holds each scenario whose current startup serves its
    active checkpoint beside the next one (``serve_artifact``). A startup begins with ``set_scenario_model``, which
    removes the scenario, and so does a successful activation.

    Each served checkpoint has its own group of its scenario's model, on GPUs that no other group holds. A scenario's
    first activation takes a group (``take_group``): an idle one of the model, else a new one. A later activation of
    another checkpoint of the scenario loads into the group of its active checkpoint, in place, as one full-weight
    runtime does; the other groups keep their checkpoints. A scenario of ``kept_beside`` loads into another group instead. A checkpoint that the scenario serves beside the active one
    (``serve_artifact``) gets a group of its own. A group becomes idle when ``stop_serving`` releases its checkpoint. Its GPUs stay taken until a group of another model needs them, so
    the next checkpoint of the same model needs no engine start. When every group that the GPUs hold serves a
    checkpoint, a load that needs one more raises ``ReefError`` and changes no binding.

    The runtime binds each scenario separately (``binds_per_scenario``). It answers only from the checkpoints that it
    has loaded (``serves_any_artifact`` is False).

    Purpose: the remote serving factory builds one for full-weight snapshots. The inference worker opens and drives
    it. Other processes build it without opening it and read ``handler_for``. Building it touches no engine.
    """

    group_runtime_type = FullWeightServingRuntime
    served_weights = "full weights"
    group_kind = "full"
    loaded_item = "checkpoint"
    group_label = "engine"

    def __init__(self, launcher: EngineGroupLauncher) -> None:
        super().__init__(launcher)
        self.groups: dict[str, FullWeightServingRuntime] = {}
        self.idle: dict[str, FullWeightServingRuntime] = {}
        self.unconfirmed: dict[str, ServedArtifact] = {}
        self.bindings: dict[str, GroupBinding] = {}
        self.active: dict[str, str] = {}
        self.kept_beside: set[str] = set()

    def named_groups(self) -> tuple[tuple[str, SavedWeightServingRuntime], ...]:
        return (*self.groups.items(), *self.idle.items(), *self.retiring.items())

    def take_group(self, model: str, refusal: str) -> tuple[str, FullWeightServingRuntime]:
        """An idle group of ``model``, the latest one released, else a new one (``start_group``), with its name.

        When the GPUs hold no further group (``held_group_count``), groups stop until one stopped: the idle ones, the
        earliest release first, then the ones of ``retiring``, then the launcher's failed starts. The last two failed
        to stop before, so a component that may not answer delays the load only when no idle group gives its GPUs.
        The result is in none of the collections. Raise as ``start_group`` does, and ``ReefError`` when the GPUs
        hold no further group because a group of ``retiring`` did not stop.
        """
        for name in reversed(self.idle):
            if self.idle[name].model_path == model:
                return name, self.idle.pop(name)
        for name in tuple(self.idle):
            if self.held_group_count() < self.launcher.capacity:
                break
            self.retire(name, self.idle.pop(name))
        self.reclaim_failed_groups()
        return self.start_group(model, refusal)

    def retire(self, name: str, group: FullWeightServingRuntime) -> None:
        super().retire(name, group)
        if name not in self.retiring:
            self.unconfirmed.pop(name, None)

    @property
    def served_artifact_capacity(self) -> int:
        """The number of groups that the GPUs hold at once, which bounds the checkpoints of one scenario."""
        return self.launcher.capacity

    @property
    def binds_per_scenario(self) -> bool:
        return True

    def set_scenario_model(self, scenario: str, model: str | None) -> None:
        with self.lock:
            super().set_scenario_model(scenario, model)
            self.kept_beside.discard(scenario)

    def group_of(self, scenario: str, artifact_id: str) -> str | None:
        """The name of the group that holds ``artifact_id`` of ``scenario``, or None."""
        for name, binding in self.bindings.items():
            if (binding.scenario, binding.artifact_id) == (scenario, artifact_id):
                return name
        return None

    def load(
        self, artifact: Artifact, scenario: str, *, in_active_group: bool, override: Mapping[str, JsonValue] | None
    ) -> str:
        """Make a group serve ``artifact`` of ``scenario``; return the name of the group.

        A group that held no checkpoint gets the serving config ``override`` before it loads, unless it is None. The
        caller applied it to the other groups.

        The group is the one that holds the checkpoint already, which loads nothing while its binding holds; else
        with ``in_active_group`` the group of the scenario's active checkpoint, which loads in place; else another
        group (``take_group``). A load that fails raises: a group that held no checkpoint then stops, and a group that
        held one keeps it as its recovery target, with no new binding. ``ReefError`` when the runtime is not open or
        shut down, and when no GPUs are free for a new group.
        """
        self.check_loadable()
        artifact_id = artifact.artifact_id
        name = self.group_of(scenario, artifact_id)
        if name is None and in_active_group:
            name = self.active.get(scenario)
        taken = name is None
        if name is None:
            name, taken_group = self.take_group(
                self.model_of(scenario),
                f"checkpoint, so artifact {artifact_id!r} of scenario {scenario!r} has no group; a group stops "
                "when no route names its checkpoint any more",
            )
            self.groups[name] = taken_group
        group = self.groups[name]
        try:
            if taken and override is not None:
                apply_startup_config(group, scenario, artifact, override)
            version = group.activate_checkpoint(artifact)
        except BaseException:
            if taken:
                # Its engines may be the cause of the failure, so a retry gets new engines.
                self.retire(name, self.groups.pop(name))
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
            name = self.load(
                artifact,
                scenario,
                in_active_group=scenario not in self.kept_beside,
                override=self.overrides.get(scenario),
            )
            self.active[scenario] = name
            self.kept_beside.discard(scenario)
            return self.groups[name].loaded_version

    def serve_artifact(
        self, artifact: Artifact, *, scenario: str, serving_config: Mapping[str, JsonValue]
    ) -> ServedArtifact | None:
        """Serve ``artifact`` beside the active checkpoint of ``scenario``, in a group of its own; return its route.

        ``serving_config`` applies first: to the group that holds ``artifact`` already, and to each other group of the
        scenario that is no ``ArtifactServingConfigurer``. One that is keeps its fields, which are for the checkpoint
        that it holds. A group that starts for ``artifact`` gets it before it loads. None when the binding
        became uncertain after the load, as ``served_artifact`` says.

        When ``artifact`` is the active checkpoint, the activation of the same startup loads into another group and
        leaves this one as it is (``kept_beside``).
        """
        with self.lock:
            holder = self.group_of(scenario, artifact.artifact_id)
            for name, binding in self.bindings.items():
                group = self.groups[name]
                if binding.scenario == scenario and (
                    name == holder or not isinstance(group, ArtifactServingConfigurer)
                ):
                    apply_startup_config(group, scenario, artifact, serving_config)
            name = self.load(artifact, scenario, in_active_group=False, override=serving_config)
            if self.active.get(scenario) == name:
                self.kept_beside.add(scenario)
            return self.served_artifact(artifact.artifact_id, scenario)

    def apply_serving_config(self, scenario: str, override: Mapping[str, JsonValue]) -> None:
        """Apply ``override`` to each group of ``scenario``, so that its checkpoints serve with the same fields."""
        with self.lock:
            for name, binding in self.bindings.items():
                if binding.scenario == scenario:
                    self.groups[name].apply_serving_config(scenario, override)
            self.overrides[scenario] = override

    def apply_artifact_serving_config(
        self, scenario: str, artifact: Artifact, override: Mapping[str, JsonValue]
    ) -> None:
        """Apply ``override`` for ``artifact`` to the running group that its activation uses (``load``): the one that
        holds it, else the one of the scenario's active checkpoint. Without such a group, the one that starts for
        the activation gets it before it loads.

        The scenario's other groups keep their fields: the switch must not fail on a checkpoint that it leaves, and
        ``serve_artifact`` applies the override for each checkpoint that stays beside ``artifact``."""
        with self.lock:
            name = self.group_of(scenario, artifact.artifact_id) or self.active.get(scenario)
            if name is not None:
                apply_startup_config(self.groups[name], scenario, artifact, override)
            self.overrides[scenario] = override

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
        """Forget the binding of the group ``name`` and make the group idle, with its engines paused.

        A component that lost track of a request has quarantined the group: it admits no request, and it pauses
        nothing. The group becomes idle too. The next load into it replaces its engines first, which ends the requests
        that still run.

        A group whose engines do not pause stops instead (``retire``). ``ReefError`` when they did not stop either:
        the group's route may still answer, so the caller must not count it as stopped. The group is then in
        ``retiring`` and its route in ``unconfirmed``. ``InferenceOwnerLostError`` when another owner
        took the engines: the group then goes to ``retiring``, and this process must serve no more.
        """
        group = self.groups.pop(name)
        binding = self.bindings.pop(name, None)
        if binding is not None and self.active.get(binding.scenario) == name:
            self.active.pop(binding.scenario)
        try:
            group.release_checkpoint()
        except InferenceOwnerLostError:
            self.retiring[name] = group
            raise
        except ENGINE_CONTROL_ERRORS as error:
            logger.exception("the engine group %s did not pause after its release, so it stops", name)
            self.retire(name, group)
            if name in self.retiring:
                if binding is not None:
                    self.unconfirmed[name] = binding.route
                raise ReefError(
                    f"the engine group {name} neither paused nor stopped, so its route may still answer"
                ) from error
        else:
            self.idle[name] = group

    def stop_serving(self, served: ServedArtifact) -> None:
        """Release the group of ``served`` when ``served`` is the route of a group's last verified load (``release``).

        For a route of ``unconfirmed``, stop its group again; ``ReefError`` when that fails too, so a caller that
        retries gets no success while the route may still answer.

        Any other value changes nothing: the route of an earlier load, or of a checkpoint without a group. The
        caller knows that no published route uses ``served`` (``InferenceRuntime.stop_serving``), so the group of an
        active checkpoint is released like any other one, and its scenario then has no active checkpoint.
        """
        with self.lock:
            for name, binding in tuple(self.bindings.items()):
                if binding.route == served:
                    self.release(name)
                    return
            for name, route in tuple(self.unconfirmed.items()):
                if route == served:
                    self.retire(name, self.retiring.pop(name))
                    if name in self.retiring:
                        raise ReefError(f"the engine group {name} did not stop, so its route may still answer")
                    return

    def release_unreferenced_artifacts(self, retained: Collection[ServedArtifact]) -> None:
        """Release each group whose route has a URL and model name that no route of ``retained`` has (``release``).

        A group that a route of ``retained`` uses stays, also one that waits for its scheduled stop. A group of
        ``retiring`` is not tried again here, because a component that does not answer would delay the caller's other
        work each time.
        """
        used = {(route.url, route.model_name) for route in retained}
        with self.lock:
            for name, binding in tuple(self.bindings.items()):
                if (binding.route.url, binding.route.model_name) not in used:
                    self.release(name)


class AdapterGroupsRuntime(LaunchedGroupsRuntime[AdapterServingRuntime]):
    """Serve each scenario's PEFT adapters in the adapter engine group of its base model.

    Values: as in ``LaunchedGroupsRuntime``, and: ``groups`` maps each base model with a running group to the group's
    name and its ``AdapterServingRuntime``.

    A scenario's first activation starts the group of its model when none runs; the group then serves the adapters
    of every scenario of that model, under the residency rules of ``AdapterServingRuntime``. A group runs until
    ``shutdown``. Every other call goes to the group of the scenario's model, and a scenario whose model has no
    group yet has no route. When no GPUs are free for a new group, the activation raises ``ReefError``.

    The runtime serves each scenario its own adapter (``per_scenario_adapters``).

    Purpose: the remote serving factory builds one for adapter snapshots. The inference worker opens and drives it.
    Other processes build it without opening it and read ``handler_for``. Building it touches no engine.
    """

    group_runtime_type = AdapterServingRuntime
    served_weights = "adapters"
    group_kind = "adapter"
    loaded_item = "adapter"
    group_label = "adapter"

    def __init__(self, launcher: EngineGroupLauncher) -> None:
        super().__init__(launcher)
        self.groups: dict[str, tuple[str, AdapterServingRuntime]] = {}

    def named_groups(self) -> tuple[tuple[str, SavedWeightServingRuntime], ...]:
        return (*self.groups.values(), *self.retiring.items())

    @property
    def per_scenario_adapters(self) -> bool:
        return True

    @property
    def served_weight_kind(self) -> ArtifactKind:
        return "model_adapter"

    def group_of(self, scenario: str) -> AdapterServingRuntime | None:
        """The group of the base model of ``scenario``, or None while none runs."""
        found = self.groups.get(self.model_of(scenario))
        return None if found is None else found[1]

    def activate_checkpoint(self, artifact: Artifact, *, scenario: str | None = None) -> str:
        """Serve ``artifact`` as the adapter of ``scenario`` in the group of its base model, which starts when none
        runs; return its runtime load ID. ``ReefError`` without ``scenario``, before ``open``, after ``shutdown``
        and when no GPUs are free for the group. A group whose start fails, or that refuses the scenario's
        serving config, is not kept."""
        if scenario is None:
            raise ReefError("per-scenario adapters are served for a named scenario")
        with self.lock:
            self.check_loadable()
            group = self.group_of(scenario)
            if group is None:
                model = self.model_of(scenario)
                self.reclaim_failed_groups()
                name, group = self.start_group(
                    model, f"base model, so scenario {scenario!r} of {model!r} has no group"
                )
                if scenario in self.overrides:
                    try:
                        apply_startup_config(group, scenario, artifact, self.overrides[scenario])
                    except BaseException:
                        # It serves no scenario yet, so its GPUs go to the next group.
                        self.retire(name, group)
                        raise
                self.groups[model] = (name, group)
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

    def dropped_scenarios(self) -> Mapping[str, int]:
        """Snapshot the dropped scenarios of every running adapter group, mapped to each group's drop generation."""
        with self.lock:
            dropped: dict[str, int] = {}
            for _, group in self.groups.values():
                dropped.update(group.dropped_scenarios())
            return dropped

    def acknowledge_dropped_scenarios(self, acknowledged: Mapping[str, int]) -> None:
        """Forward dropped-scenario acknowledgements to each scenario's adapter group."""
        with self.lock:
            for scenario, generation in acknowledged.items():
                group = self.group_of(scenario)
                if group is not None:
                    group.acknowledge_dropped_scenarios({scenario: generation})

    def apply_serving_config(self, scenario: str, override: Mapping[str, JsonValue]) -> None:
        with self.lock:
            group = self.group_of(scenario)
            if group is not None:
                group.apply_serving_config(scenario, override)
            self.overrides[scenario] = override

    def apply_artifact_serving_config(
        self, scenario: str, artifact: Artifact, override: Mapping[str, JsonValue]
    ) -> None:
        """Apply ``override`` for ``artifact`` to the group of the scenario's model. While none runs, the one that
        starts for the activation gets it before it loads."""
        with self.lock:
            group = self.group_of(scenario)
            if group is not None:
                apply_startup_config(group, scenario, artifact, override)
            self.overrides[scenario] = override

    def stop_serving(self, served: ServedArtifact) -> None:
        """Unload the adapter of ``served`` in the group at its URL; a URL of no group changes nothing."""
        with self.lock:
            for _, group in self.groups.values():
                if group.base_url == served.url:
                    group.stop_serving(served)


__all__ = [
    "AdapterGroupsRuntime",
    "EngineGroupLauncher",
    "EngineGroupsRuntime",
    "GroupBinding",
    "LaunchedGroupsRuntime",
    "engine_group_model",
    "engine_group_name",
]
