"""Upgrade stored class selections in scenario recipes and queued harness jobs.

SQL upgrades mount and pipeline references. Control and training resolve harness selections on
private copies so retries keep the original job parameters. No operation here imports a plugin.
"""

from __future__ import annotations

from reef.protocol.base import JsonValue

#: The module prefix of a recipe class reference before the recipe package moved into ``reef.control``, and after.
OLDER_RECIPE_MODULE_PREFIX = "reef.recipe."
RECIPE_MODULE_PREFIX = "reef.control.recipe."

# Stored recipe files can name a class through a package that no longer imports it.
OLDER_RECIPE_CLASSES = {
    "reef.control.recipe:CompositeRecipe": "reef.plugins.recipe_host:CompositeRecipe",
    "reef.control.recipe:Recipe": "reef.control.recipe.base:Recipe",
    "reef.control.recipe:WeightTrainingRecipe": "reef.plugins.samples:WeightTrainingRecipe",
    "reef.core.reports:ScoredRolloutReport": "reef.plugins.samples:ScoredRolloutReport",
    "reef.core.reports:TeacherContextReport": "reef.plugins.samples:TeacherContextReport",
    "reef.evaluation.harness:ComparePolicy": "reef.evaluation.harness.policy:ComparePolicy",
    "reef.evaluation.harness:FloorPolicy": "reef.evaluation.harness.policy:FloorPolicy",
    "reef.evaluation.harness:NoEvaluationPolicy": "reef.evaluation.harness.policy:NoEvaluationPolicy",
    "reef.evaluation.harness:EvaluationPolicy": "reef.evaluation.harness.policy:EvaluationPolicy",
    "reef.evaluation.harness:VerifierRewardScorer": "reef.plugins.evaluation:VerifierRewardScorer",
    "reef.samples.generated_tasks:GeneratedTaskSamples": "reef.plugins.samples:GeneratedTaskSamples",
    "reef.samples:NoSamples": "reef.plugins.samples:NoSamples",
    "reef.samples:ReportSamples": "reef.plugins.samples:ReportSamples",
    "reef.samples:TrajectorySamples": "reef.samples.trajectories:TrajectorySamples",
    "reef.train.harness_backend.methods.ace:ACE": "reef.train.harness_backend.methods.ace.algorithm:ACE",
    "reef.train.harness_backend.methods.gepa:GEPA": "reef.train.harness_backend.methods.gepa.algorithm:GEPA",
    "reef.train.harness_backend.methods.gepa:ScoreFeedback": "reef.train.harness_backend.methods.gepa.feedback:ScoreFeedback",
    "reef.train.harness_backend.methods.meta_harness:MetaHarness": "reef.train.harness_backend.methods.meta_harness.algorithm:MetaHarness",
    "reef.train.harness_backend.methods.reasoning_bank:ReasoningBank": "reef.train.harness_backend.methods.reasoning_bank.algorithm:ReasoningBank",
    "reef.train.harness_backend.methods.reefine:ReefineMethod": "reef.train.harness_backend.methods.reefine.algorithm:ReefineMethod",
    "reef.train.harness_backend:AgentMethod": "reef.plugins.training_backend:AgentMethod",
    "reef.train.jobs:DistillJobData": "reef.plugins.samples:DistillJobData",
    "reef.train.jobs:NoJobData": "reef.plugins.samples:NoJobData",
}


def current_class(reference: str) -> str:
    """Return the class path that replaces a retired reference, leaving other names unchanged."""
    if reference.startswith(OLDER_RECIPE_MODULE_PREFIX):
        reference = RECIPE_MODULE_PREFIX + reference.removeprefix(OLDER_RECIPE_MODULE_PREFIX)
    return OLDER_RECIPE_CLASSES.get(reference, reference)


def move_class(section: JsonValue, key: str) -> None:
    """Update one class setting, either a direct reference or the module of a plugin setting."""
    if not isinstance(section, dict):
        return
    value = section.get(key)
    if isinstance(value, dict):
        section, key = value, "module"
        value = section.get(key)
    if isinstance(value, str):
        section[key] = current_class(value)


def move_harness_method(method: str | dict[str, JsonValue]) -> str | dict[str, JsonValue]:
    """Upgrade a method reference and, for GEPA, its feedback setting in a private copy of the job or mount."""
    if isinstance(method, str):
        return current_class(method)
    move_class(method, "module")
    if method.get("module") in ("gepa", "reef.train.harness_backend.methods.gepa.algorithm:GEPA"):
        move_class(method.get("config"), "feedback")
    return method


def move_harness_classes(settings: dict[str, JsonValue]) -> None:
    """Upgrade only the method, scorer, policy and built-in GEPA feedback selections in place."""
    method = settings.get("method")
    if isinstance(method, (str, dict)):
        settings["method"] = move_harness_method(method)
    move_class(settings, "evaluation_class")
    move_class(settings.get("evaluation"), "scorer")
