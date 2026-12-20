"""Scenario settings mutation and lookup collaborator for ``ScenarioRegistry``.

Split out from ``reef.control.scenario.registry`` with zero back-references.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Any

from reef.control.recipe.errors import RecipeConfigError
from reef.control.scenario.factory import ItemStart, ModelStart, ScenarioFactory
from reef.control.scenario.live_objects import check_source_recipes
from reef.control.scenario.scenario import Scenario
from reef.core.activation import ActivationRule
from reef.core.errors import ScenarioNotFoundError
from reef.core.plugins import PluginConfigError
from reef.evaluation.activation import activation_setting, scenario_activation_reference
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, checked_recipe, recipe_sha256

logger = logging.getLogger(__name__)


class ScenarioRegistrySettingsHost(ABC):
    """Host attributes and hooks that ``ScenarioRegistrySettings`` reads and calls.

    Purpose: decouples stored-settings mutations and activation or recipe lookups from
    ``ScenarioRegistry`` without a mixin or ``TYPE_CHECKING`` import cycle.
    """

    _storage: ScenarioStorage
    _scenario_factory: ScenarioFactory

    @abstractmethod
    def lock_for(self, scenario: str, *, blocking: bool = True) -> AbstractContextManager[bool]:
        """Return the per-scenario lock context manager."""

    @abstractmethod
    def has(self, scenario: str) -> bool:
        """Return whether ``scenario`` exists."""

    @abstractmethod
    def require(self, scenario: str) -> Scenario:
        """Return the loaded instance of ``scenario``, loading it if needed."""

    @abstractmethod
    def get_optional(self, scenario: str | None) -> Scenario | None:
        """Return the loaded instance of ``scenario``, or None when absent."""

    @abstractmethod
    def reload(self, scenario: str) -> Scenario:
        """Reload ``scenario`` from stored settings."""

    @abstractmethod
    def remove(self, scenario: str) -> Scenario | None:
        """Remove ``scenario`` and return its instance if loaded."""

    @abstractmethod
    def unload(self, scenario: str) -> Scenario | None:
        """Unload ``scenario`` while keeping its training reservation."""

    @abstractmethod
    def close_replaced(self, instance: Scenario) -> None:
        """Close a replaced or rolled-back scenario instance once no local cycle uses it."""

    @abstractmethod
    def _resolve(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None,
        serves: bool,
        recipe: Mapping[str, Any] | None = None,
    ) -> Scenario:
        """Resolve and publish ``scenario``."""


class ScenarioRegistrySettings:
    """Stored-settings updates and activation/recipe lookups for ``ScenarioRegistry``.

    Purpose: validates and persists scenario settings updates, rolls back failed
    reloads, and computes effective activation rules on behalf of its host registry.
    """

    def __init__(self, host: ScenarioRegistrySettingsHost) -> None:
        self._host = host

    def set_evaluation_and_activation(
        self,
        scenario: str,
        *,
        artifact_evaluation: Mapping[str, object] | None,
        activation: object,
    ) -> Mapping[str, object] | None:
        """Store how Reef evaluates and activates each new artifact of an existing scenario, together.

        ``artifact_evaluation`` is the checked ``ArtifactEvaluationSettings`` as JSON, or None to evaluate none.
        ``activation`` is the scenario's own rule, a built-in rule in the mapping form, or None to follow the
        deployment's rule. Return the rule as stored. Raise ``PluginConfigError`` for an ``activation`` that names
        no built-in rule. Raise ``ValueError`` when the rule that would apply is ``evaluated`` and
        ``artifact_evaluation`` is None, because then no new artifact activates. A refused pair stores nothing.
        The loaded instance applies the rule to the artifacts that training makes from now on.
        """
        stored_activation = (
            None if activation is None else activation_setting(scenario_activation_reference(activation))
        )
        with self._host.lock_for(scenario):
            current = self._host.require(scenario)
            settings = replace(
                self._host._storage.read_settings(scenario),
                artifact_evaluation=artifact_evaluation,
                activation=stored_activation,
            )
            rule = self.activation_rule(scenario, settings)
            if artifact_evaluation is None and rule.reads_scores():
                raise ValueError(
                    "the evaluated activation activates an artifact only after its evaluation: "
                    "set artifact_evaluation, or select another activation"
                )
            self._host._storage.write_settings(scenario, settings)
            current.set_activation_rule(rule)
        return stored_activation

    def set_serving_config(self, scenario: str, update: Mapping[str, object]) -> Scenario:
        """Change the stored serving config of an existing scenario by ``update`` (``ServingConfig.updated``),
        check it with the scenario's runtime, and serve with it from the next serving request on.

        ``ValueError`` for an update that the config or the runtime refuses; then nothing is stored.
        """
        with self._host.lock_for(scenario):
            current = self._host.require(scenario)
            settings = self._host._storage.read_settings(scenario)
            config = settings.serving_config.updated(update)
            current.effective_serving_config(config)
            self._host._storage.write_settings(scenario, replace(settings, serving_config=config))
            current.set_serving_config(config)
            return current

    def rollback_settings(
        self,
        scenario: str,
        settings: ScenarioSettings,
        previous: Scenario | None,
    ) -> None:
        """Restore ``settings`` and unload any newly published scenario instance that replaced ``previous``.
        Unloading keeps the scenario's training reservation."""
        try:
            self._host._storage.write_settings(scenario, settings)
        finally:
            # _resolve and reload publish before lifecycle hooks run; unload keeps the training binding.
            if self._host.get_optional(scenario) is not previous:
                dropped = self._host.unload(scenario)
                if dropped is not None:
                    try:
                        # Defer close until any local cycle that saw the published instance finishes.
                        self._host.close_replaced(dropped)
                    except Exception:
                        logger.exception("failed to close rolled-back scenario %r", scenario)

    def set_samples_config(self, scenario: str, config: Mapping[str, Mapping[str, Any]]) -> Scenario:
        """Store ``config`` as the ``ScenarioSettings.samples_config`` of an existing scenario, and load the
        scenario again, so that its trainers build their samples classes with it.

        The new instance recovers as a restart does: each trainer reads the records after its committed progress
        again. ``config`` replaces the stored mapping as a whole; an empty mapping goes back to the deployment's
        config. Raise ``ValueError`` when ``config`` names a component that has no trainer, or when a stage refuses
        its config; then the stored setting and the loaded instance stay as they were.

        A scenario whose stored config no longer loads, such as one that sets a removed key, loads with ``config``
        in its place, so this call repairs it.
        """
        with self._host.lock_for(scenario):
            settings = self._host._storage.read_settings(scenario)
            changed = replace(settings, samples_config=config)
            try:
                current = self._host.require(scenario)
            except (PluginConfigError, RecipeConfigError):
                return self.replace_refused_samples_config(scenario, settings, changed)
            trainers = {component_trainer.component for component_trainer in current.trainers}
            unknown = sorted(set(changed.samples_config) - trainers)
            if unknown:
                raise ValueError(
                    f"samples_config names {unknown}; scenario {scenario!r} has trainers for {sorted(trainers)}"
                )
            if changed.samples_config == current.samples_config:
                return current
            self._host._storage.write_settings(scenario, changed)
            try:
                return self._host.reload(scenario)
            except BaseException as exc:
                # Keep the previous instance if reload failed before publishing; otherwise unload the new one so
                # storage and the registry stay consistent.
                self.rollback_settings(scenario, settings, previous=current)
                if isinstance(exc, RecipeConfigError):
                    raise ValueError(f"scenario {scenario!r} refused samples_config: {exc}") from exc
                raise

    def replace_refused_samples_config(
        self, scenario: str, settings: ScenarioSettings, changed: ScenarioSettings
    ) -> Scenario:
        """Store ``changed`` in place of ``settings``, whose samples config the scenario refuses to load
        with, and load the scenario with it. Restore ``settings`` and unload any published instance when
        loading fails, keeping the scenario's training reservation. Restore ``settings`` and remove the
        instance when ``changed`` names a component that has no trainer. Raise ``ValueError`` when the
        scenario refuses ``changed`` or names an unknown component. The caller holds the scenario's
        lock."""
        self._host._storage.write_settings(scenario, changed)
        try:
            current = self._host.require(scenario)
        except BaseException as exc:
            self.rollback_settings(scenario, settings, previous=None)
            if isinstance(exc, PluginConfigError | RecipeConfigError):
                raise ValueError(f"scenario {scenario!r} refused samples_config: {exc}") from exc
            raise
        trainers = {component_trainer.component for component_trainer in current.trainers}
        unknown = sorted(set(changed.samples_config) - trainers)
        if unknown:
            self._host._storage.write_settings(scenario, settings)
            dropped = self._host.remove(scenario)
            if dropped is not None:
                dropped.close()
            raise ValueError(
                f"samples_config names {unknown}; scenario {scenario!r} has trainers for {sorted(trainers)}"
            )
        return current

    def check_recipe(self, scenario: str, recipe: Mapping[str, Any]) -> None:
        """Check that ``scenario`` can mount ``recipe`` as its ``ScenarioSettings.recipe``
        (``ScenarioFactory.mounted_recipe``), and a recipe of a recipe source starts once in a recipe process
        (``check_source_recipes``); the scenario need not exist. Raise ``ValueError`` for a recipe of another shape,
        or one that the checks refuse."""
        try:
            mounted = self._host._scenario_factory.mounted_recipe(scenario, checked_recipe(recipe))
            check_source_recipes(mounted, self._host._scenario_factory.live, scenario)
        except RecipeConfigError as exc:
            raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc

    def set_recipe(self, scenario: str, recipe: Mapping[str, Any] | None) -> Scenario:
        """Store ``recipe`` as the ``ScenarioSettings.recipe`` of an existing scenario, and load the scenario again,
        so that it runs that recipe; None unmounts the scenario's recipe, and the scenario runs the recipe of a
        scenario that mounts none (``RecipeLoader.unmounted``).

        The recipe is checked first (``check_recipe``). The new instance recovers as a restart does: a running job
        goes on, and each trainer reads the records after its committed progress again, so the new recipe makes the
        samples of the records that no job consumed. The training start stays. Raise ``ScenarioNotFoundError`` for an
        unknown scenario, and ``ValueError`` for a recipe that the checks or the load refuse, such as a recipe whose
        stages do not implement its training mode; then the stored setting and the loaded instance stay as they
        were.

        A scenario whose stored recipe no longer loads, such as after a change of the deployment, is not loaded: it
        loads with ``recipe`` in its place, so this call repairs it.

        The new instance runs the training mode of ``recipe`` (``Recipe.training_mode``), so a mount is the one way
        to change a scenario's mode. The job data that a job holds stays valid. A switch to ``manual`` starts no job
        from the samples that wait.
        """
        with self._host.lock_for(scenario):
            if not self._host.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            if recipe is not None:
                self.check_recipe(scenario, recipe)
            settings = self._host._storage.read_settings(scenario)
            changed = replace(settings, recipe=recipe)
            current = self._host.get_optional(scenario)
            if current is not None and recipe_sha256(changed.recipe) == current.recipe_sha256:
                return current
            self._host._storage.write_settings(scenario, changed)
            try:
                if current is None:
                    return self._host._resolve(scenario, None, True)
                return self._host.reload(scenario)
            except BaseException as exc:
                # Keep the previous instance if reload failed before publishing; otherwise unload the new one so
                # storage and the registry stay consistent.
                self.rollback_settings(scenario, settings, previous=current)
                if isinstance(exc, PluginConfigError | RecipeConfigError | NotImplementedError):
                    # NotImplementedError: the recipe's stages do not implement its training_mode.
                    raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc
                raise

    def set_serves(self, scenario: str, serves: bool) -> Scenario:
        """Store ``serves`` for an existing scenario (``ScenarioSettings.serves``) and apply it to the loaded
        instance, so reloads and restarts apply it again."""
        with self._host.lock_for(scenario):
            current = self._host.require(scenario)
            settings = self._host._storage.read_settings(scenario)
            if settings.serves != serves:
                self._host._storage.write_settings(scenario, replace(settings, serves=serves))
            current.set_serves(serves)
            return current

    def stored_settings(self, scenario: str) -> ScenarioSettings:
        """The settings stored for ``scenario``; defaults when none are stored."""
        return self._host._storage.read_settings(scenario)

    def activation_rule(self, scenario: str, settings: ScenarioSettings) -> ActivationRule:
        """The rule that applies to ``scenario`` with ``settings``: its own rule, else the rule of the recipe that
        it runs (``ScenarioFactory.scenario_recipe``, ``Recipe.activation_rule``)."""
        recipe = self._host._scenario_factory.scenario_recipe(scenario, settings)
        if settings.activation is None:
            return recipe.activation_rule()
        return recipe.activation_rule(scenario_activation_reference(settings.activation))

    def effective_activation(self, scenario: str, settings: ScenarioSettings) -> Mapping[str, object]:
        """The JSON form of the rule that applies to ``scenario`` with ``settings``: its own ``activation``, else the
        ``activation`` section of the recipe that it runs (``ScenarioFactory.scenario_recipe``)."""
        if settings.activation is not None:
            return settings.activation
        return activation_setting(self._host._scenario_factory.scenario_recipe(scenario, settings).activation)
