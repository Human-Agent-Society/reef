"""The names of ``reef.integration.tinker`` for code outside Reef that reads Tinker checkpoints and sampler weights.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.integration.tinker.checkpoint import MANIFEST, TinkerArtifact
from reef.integration.tinker.weights import TinkerSamplerWeights

__all__ = [
    "MANIFEST",
    "TinkerArtifact",
    "TinkerSamplerWeights",
]
