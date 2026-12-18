"""The names of ``reef.train`` for code outside Reef that implements a training backend.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.train.component import ScenarioRoot, TrainingBackendFacts, TrainingComponent, TrainingComponentFactory
from reef.train.deployment import InProcessTrainingDeployment

__all__ = [
    "InProcessTrainingDeployment",
    "ScenarioRoot",
    "TrainingBackendFacts",
    "TrainingComponent",
    "TrainingComponentFactory",
]
