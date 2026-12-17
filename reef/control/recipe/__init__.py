"""The recipe contract and its machinery — what a method implements and control runs.

A recipe is *how records and their feedback become a new version of the
weights or the harness*. This package holds everything a method binds to:

- ``history`` encodes the completed actions and replies that Control replays.
- ``base`` — ``Recipe`` (the record-only recipe of a scenario that mounts none, and the base contract:
  its stages, its report type and ``trained_component``) and
  ``WeightTrainingRecipe``, with its default job parameters.
- ``stages`` — ``PipelineSettings``, the samples class and the jobs class of a
  recipe with their configs, read from the recipe file's ``pipeline`` section.
- ``harness`` — ``HarnessEvolutionRecipe``, the configuration of every harness
  evolution method; ``reef.train.harness_backend`` builds itself from it.
- ``composite`` — ``CompositeRecipe`` maps each snapshot component's name to
  its recipe, and ``component_recipes`` gives the recipes of any recipe;
  the scenario runs their trainers side by side.
- ``loading`` — the one loader: ``load_recipe`` makes the recipe value of a
  class from its config, and ``build_recipe`` from a class reference. A recipe
  class declares its configuration and does not load itself.
- ``registry`` — dotted class resolution (``recipe_class_for``).
- ``config_fields`` — one dataclass field as the whole configuration surface
  for one setting (YAML key, env fallback, shared typed parser),
  ``section_field`` for a field that holds a parsed config section, and
  ``reader_field`` for a field that a ``ConfigReader`` reads from the config.
- ``config`` — recipe-config YAML loading; ``errors`` — the error family.
- ``classic`` — ``ClassicRecipe``: a recipe of the classes ``Samples``, ``Jobs`` and ``ActivationRule`` through the
  decision interface. Control's training pipeline runs every recipe through it.
- ``activation`` — ``ScenarioActivation``: the activation of a scenario's recipe, which answers ``ArtifactMade``
  and ``ArtifactEvaluated`` with ``Activate`` or ``KeepInactive``. The committer and the evaluation results act on
  its answer.
- ``context`` — holds the private inputs and progress of one invocation.
- ``program`` — deterministic replay and ``Sequence``, a recipe with a fixed list of calls.
- ``runs`` — ``StepRunner`` runs all recipes on one trainer. It checks permissions and stores run history.
  ``triggers`` chooses when a runtime starts a configured recipe. ``procedure`` keeps existing imports working.
- ``training`` — a weight recipe trains one job with its configured objective and parameters.
- ``research`` — ``AutoResearcher`` compares candidates from one start on the same evaluation tasks.
- ``rounds`` — ``Rounds`` improves an artifact in rounds of rollouts, processing, training and scoring.
- ``directed`` — ``Directed`` waits for an agent or a person to choose each step within configured limits.
- ``host`` — a recipe in its own process: the frames between control and the recipe, the recipe's server,
  control's ``RecipeChannel`` and the ``SubprocessHost`` that starts one.
- ``interface`` — the decision interface of RFC #1861: the events that control gives a recipe, the decisions
  that a recipe gives control, and the job plan. A recipe that implements ``RecipeAlgorithm`` acts only through it.

The package also gives the base class of each class that a weight recipe names, so that one import holds the whole
contract: ``Report`` (``report``), ``ReportSamples`` (``samples``), ``Jobs`` (``jobs``), ``WeightAlgorithm`` or
``HarnessAlgorithm`` (``algorithm``) and ``Evaluation`` (``evaluation``), with the ``VersionScores`` that an
evaluation reads.

The activation rule is part of this contract, not a separate subsystem:
every ``Recipe`` carries ``activation``, built from the top-level
``activation`` section of its config, and the scenario asks it, through
events (``activation``), whether an artifact serves. The contract lives in
``reef.core.activation``; the built-in rules live in ``reef.evaluation``.

A recipe file can make a method of the classes that Reef ships, with no class of its own: it mounts
``reef.control.recipe:WeightTrainingRecipe`` and names the report type, the samples class of ``reef.samples``, the
jobs class of ``reef.train.jobs`` and the job parameters, such as the ``objective``. Other learning methods live
outside the core package. The repository's sibling
``recipes`` tree contains cookbook implementations, but Reef neither imports
them at boot nor ships them in its wheel. A scenario mounts one by its dotted
``package.module:ClassName`` reference.

The recipe decides; it does not execute or deliver. A recipe is configuration
(RFC #1390): it has no runtime, no training component and no store, and it
builds none. The process that runs a service builds those objects and holds
them in ``reef.control.scenario.live_objects.LiveObjects``; the service assembly
(``reef.deploy.server.startup``) makes that value. The scenario factory builds each
scenario's trainers from the recipe's values and those objects
(``reef.control.scenario.factory.read_trainer_specs``). The deployment declares
the snapshot's components with their kinds, import layouts and client file trees
(``reef.control.scenario.live_objects.scenario_components``); a recipe names the
one it trains (``Recipe.trained_component``). Scenario coordination
consumes recipes. Recipes depend on ``train``, ``harness``, ``artifact`` and
``storage`` for the types of their values; none imports this package.
"""

from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.config import load_recipe_config
from reef.control.recipe.config_fields import config_field
from reef.control.recipe.context import Checkpoint
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import build_recipe, load_recipe
from reef.control.recipe.registry import recipe_class_for
from reef.core.activation import ActivationRule
from reef.core.evaluation import Evaluation, VersionScores
from reef.core.reports import Report
from reef.samples import ReportSamples
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.jobs import Jobs
from reef.train.objectives import WeightAlgorithm

__all__ = [
    "ActivationRule",
    "Checkpoint",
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
    "recipe_class_for",
]
