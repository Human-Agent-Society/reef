"""The recipe contract and its machinery — what a method implements.

A recipe is *how records and their feedback become a new version of the
weights or the harness*. This package holds everything a method binds to:

- ``base`` — ``Recipe`` (the default record-only recipe and base contract:
  its stages, its report type and ``build_components``) and
  ``WeightTrainingRecipe``, with its default job parameters.
- ``stages`` — ``PipelineSettings``, the samples class and the jobs class of a
  recipe with their configs, read from the deployment's ``pipeline`` section.
- ``harness`` — ``HarnessEvolutionRecipe``, the configuration of every harness
  evolution method; ``reef.train.harness_backend`` builds itself from it.
- ``composite`` — ``CompositeRecipe`` maps each snapshot component's name to
  its recipe, and ``component_recipes`` gives the recipes of any deployment;
  the scenario runs their trainers side by side.
- ``deployment`` — what the recipes of a deployment answer from configuration
  alone: the harness recipe, its adapter and its state directory, and the
  directories of a scenario.
- ``loading`` — the one loader: ``load_recipe`` makes the recipe value of a
  class from its config, ``build_recipe`` from a class reference, and
  ``named_recipe_config`` reads the config of a deployment preset. A recipe
  class declares its configuration and does not load itself.
- ``registry`` — dotted class resolution (``recipe_class_for``).
- ``config_fields`` — one dataclass field as the whole configuration surface
  for one setting (YAML key, env fallback, shared typed parser),
  ``section_field`` for a field that holds a parsed config section, and
  ``reader_field`` for a field that a ``ConfigReader`` reads from the config.
- ``config`` — recipe-config YAML loading; ``errors`` — the error family.
- ``classic`` — ``ClassicRecipe``: a recipe of the classes ``Samples``, ``Jobs`` and ``ActivationRule`` through the
  decision interface, with the samples and jobs that control's training pipeline makes of the same records.
- ``interface`` — the decision interface of RFC #1861: the events that control gives a recipe, the decisions
  that a recipe gives control, and the job plan. A recipe that implements ``RecipeAlgorithm`` acts only through it.

The package also gives the base class of each class that a weight recipe names, so that one import holds the whole
contract: ``Report`` (``report``), ``ReportSamples`` (``samples``), ``Jobs`` (``jobs``), ``WeightAlgorithm`` or
``HarnessAlgorithm`` (``algorithm``) and ``Evaluation`` (``evaluation``), with the ``VersionScores`` that an
evaluation reads.

The activation rule is part of this contract, not a separate subsystem:
every ``Recipe`` carries ``activation``, built from the top-level
``activation`` section of its config, and the scenario asks it whether an
artifact that training makes serves. The contract lives in
``reef.core.activation``; the built-in rules live in ``reef.evaluation``.

The built-in recipes are the modules ``sft``, ``dataset`` and ``generated_tasks``; their samples classes live in
``reef.samples`` and their jobs classes in ``reef.train.sample2job``. Other learning methods live outside the core
package. The repository's sibling
``recipes`` tree contains cookbook implementations, but Reef neither imports
them at boot nor ships them in its wheel. Deployments select one explicitly by
its dotted ``package.module:ClassName`` reference.

The recipe decides; it does not execute or deliver. A recipe is configuration
(RFC #1390): it has no runtime, no training component and no store, and it
builds none. The process that runs a service builds those objects and holds
them in ``reef.control.scenario.live_objects.LiveObjects``; the service assembly
(``reef.api.assembly.server``) makes that value. The scenario factory builds each
scenario's trainers from the recipe's values and those objects
(``reef.control.scenario.factory.read_trainer_specs``). ``build_components`` declares
the snapshot's components with their kinds, admission checks and client file
trees from the configuration, and
``reef.control.scenario.live_objects.scenario_components`` adds what the runtime and
the training component know about the weight component. Scenario coordination
consumes recipes. Recipes depend on ``train``, ``harness``, ``artifact`` and
``storage`` for the types of their values; none imports this package.
"""

from reef.core.activation import ActivationRule
from reef.core.evaluation import Evaluation, VersionScores
from reef.core.reports import Report
from reef.recipe.base import Recipe, WeightTrainingRecipe
from reef.recipe.composite import CompositeRecipe
from reef.recipe.config import load_recipe_config
from reef.recipe.config_fields import config_field
from reef.recipe.errors import RecipeConfigError
from reef.recipe.loading import build_recipe, load_recipe, named_recipe_config
from reef.recipe.registry import recipe_class_for
from reef.samples import ReportSamples
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.objectives import WeightAlgorithm
from reef.train.sample2job import Jobs

__all__ = [
    "ActivationRule",
    "CompositeRecipe",
    "Evaluation",
    "HarnessAlgorithm",
    "Jobs",
    "Recipe",
    "RecipeConfigError",
    "Report",
    "ReportSamples",
    "VersionScores",
    "WeightAlgorithm",
    "WeightTrainingRecipe",
    "build_recipe",
    "config_field",
    "load_recipe",
    "load_recipe_config",
    "named_recipe_config",
    "recipe_class_for",
]
