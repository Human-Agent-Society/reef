"""The recipe contract and its machinery — what a method implements and control runs.

A recipe is *how records and their feedback become a new version of the
weights or the harness*. This package holds everything a method binds to:

- ``base`` — ``Recipe`` (the recipe value of a scenario that mounts none, and the base contract:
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
  and ``ArtifactEvaluated`` with ``Activate`` or ``KeepInactive`` (``reef.core.activation``). The committer and the evaluation results act on
  its answer.
- ``host`` — a recipe in its own process: the frames between control and the recipe, the recipe's server,
  control's ``RecipeChannel`` and the ``SubprocessHost`` that starts one.
- ``interface`` — the decision interface of RFC #1861: the events that control gives a recipe, the decisions
  that a recipe gives control, and the job plan. A recipe that implements ``RecipeAlgorithm`` acts only through it.

A recipe directory (RFC #2370) is the other kind of recipe: a scenario runs it in rounds, and control imports nothing
from it.

- ``sources`` keeps the uploaded recipe directories by digest, and ``directory`` reads and checks the manifest of one
  when a run starts.
- ``rounds/`` holds the rounds of the recipe runs. ``rounds.models`` and ``rounds.store`` keep each scenario's recipe
  runs, their rounds, the state of their scripts, the fingerprint of each training request that a run filed, the
  summary of each decided round and the files that the last one carried. ``rounds.access`` checks in that store that
  the round of a round token is open, for control's round routes and for the inference service. ``rounds.training``
  reads where the training request of a round's ``train`` action stands, and the metrics of its ended job.
  ``rounds.loop`` holds ``RoundLoop``, control's loop that opens each round, queues its trial (``recipe_rounds``),
  decides it, tries a failed round again, and opens the next round when its condition holds or ends a finished run.
  ``rounds.worker`` holds ``RoundTrialWorker``, the evaluation service's worker that runs each round as a Harbor
  trial.

The activation rule is not part of this contract: a scenario without a recipe has its own rule, or ``always``. While a
scenario mounts a recipe and sets no rule of its own, the recipe's applies: ``Recipe.activation``, built from the
top-level ``activation`` section of its config. The rule's contract, with its events and answers, lives in
``reef.core.activation``; the built-in rules live in ``reef.evaluation``.

A recipe file can make a method of the classes that Reef ships, with no class of its own: it mounts
``reef.plugins.samples:WeightTrainingRecipe`` and names the report type, the samples class of ``reef.samples``, the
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
