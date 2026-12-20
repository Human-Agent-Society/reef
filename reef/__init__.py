"""Reef: continual learning infra for self-improving agents.

``reef`` holds every shared mechanism
(records and their storage, the services and their deployment, scenario control,
inference, artifacts and their components, the training
loop with the candidate evaluation a recipe configures, and the recipe
contract a method implements). Learning methods are separate packages selected
through dotted class references; importing ``reef`` never imports method code.
The repository's sibling ``recipes`` tree is a cookbook and is not part of the
installed Reef package.
"""

from importlib import import_module

export_modules = {
    "ActivationRule": "reef.core.activation",
    "AgentRecord": "reef.protocol.records",
    "CandidateEvaluationPlugin": "reef.core.evaluation.selection",
    "CandidateEvaluator": "reef.core.evaluation.selection",
    "CandidateSelector": "reef.core.evaluation.selection",
    "Dispatcher": "reef.control.dispatcher",
    "EvaluationResult": "reef.core.evaluation.selection",
    "InferenceRuntime": "reef.inference.contracts",
    "MadeArtifact": "reef.core.activation",
    "Recipe": "reef.control.recipe",
    "RecipeConfigError": "reef.control.recipe",
    "RecordStore": "reef.storage.scenario.records",
    "ReefError": "reef.protocol.base",
    "Report": "reef.protocol.reports",
    "ReportPayload": "reef.core.http.wire",
    "ReportValidationError": "reef.protocol.reports",
    "RequestHeaders": "reef.core.http.wire",
    "RequestType": "reef.protocol.records",
    "SCENARIO_METADATA_KEY": "reef.core.snapshot",
    "Jobs": "reef.train.jobs",
    "Scenario": "reef.control.scenario.scenario",
    "SelectionDecision": "reef.core.evaluation.selection",
    "Trainer": "reef.control.trainers.trainer",
    "TrainingComponent": "reef.train.component",
    "TrainingJob": "reef.storage.data.training_job",
    "TrainingPipeline": "reef.control.trainers.pipeline",
    "UpdateCandidate": "reef.core.evaluation.selection",
    "build_default_dispatcher": "reef.control.dispatcher",
    "parse_request_headers": "reef.core.http.wire",
    "__version__": "reef.core.version",
}


def __getattr__(name: str) -> object:
    """Resolve a public name on first access and retain the original object."""
    if name not in export_modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = vars(import_module(export_modules[name]))[name]
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))


__all__ = list(export_modules)
