"""The names of ``reef.config`` for code outside Reef that reads the deployment configuration.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.config.parsing import mounted_recipe_settings
from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for

__all__ = [
    "ServiceSettings",
    "mounted_recipe_settings",
    "training_deployment_for",
]
