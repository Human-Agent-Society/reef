"""The names of ``reef.inference.api`` for code outside Reef that answers model requests with the frames of the model routes.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.inference.api.service import InferenceReplica, NotServedError, StaleServedModelsError
from reef.inference.api.streaming import sse_failure

__all__ = [
    "InferenceReplica",
    "NotServedError",
    "StaleServedModelsError",
    "sse_failure",
]
