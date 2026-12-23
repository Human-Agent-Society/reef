"""An activation rule: whether a version that training made serves at once, after its evaluation, or never.

Control asks the scenario's ``ActivationRule`` twice: ``activates`` when a training step publishes a version, and
``activates_evaluated`` when an evaluation of a version finishes. A rule that names a side in ``sides`` waits for the
evaluation, so it overrides ``activates_evaluated``: Reef refuses one that does not. The ``activation`` section of a
recipe file names the rule and its config. A decision that needs no config, or that reads only the scores, can be a
plain ``Evaluation`` of ``reef.protocol.evaluation.selection``, which a recipe class names.

The base classes of this kind: ``ActivationRule``.
"""

from reef.core.activation import ActivationRule, MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate

__all__ = [
    "ActivationRule",
    "AlwaysActivate",
    "ConfiguredPlugin",
    "EvaluatedActivation",
    "MadeArtifact",
    "NeverActivate",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
]
