"""The names of ``reef.control.api`` for code outside Reef that adds routes to the Control application.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.control.api.app import get_dispatcher, get_recipe_calls, own_dispatcher
from reef.control.api.routes.data import download_seconds

__all__ = [
    "download_seconds",
    "get_dispatcher",
    "get_recipe_calls",
    "own_dispatcher",
]
