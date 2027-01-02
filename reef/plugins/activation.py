"""An activation rule: whether a version that training made serves at once, after its evaluation, or never.

Control asks the scenario's ``ActivationRule`` twice: ``activates`` when a training step publishes a version, and
``activates_evaluated`` when an evaluation of a version finishes. The scenario setting ``activation`` names a built-in
rule and its config: ``always``, ``never`` or ``evaluated``. It takes no other class. A recipe round decides about its
own versions without the rule.

The base classes of this kind: ``ActivationRule``.
"""

from reef.core.activation import ActivationRule, MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginReference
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
