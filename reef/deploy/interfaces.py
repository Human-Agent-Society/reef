"""The names of ``reef.deploy`` for code outside Reef that assembles and starts the Reef services.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.deploy import build_app, build_dispatcher
from reef.deploy.orchestrator import DeployStartupError, load_service_settings
from reef.deploy.scenario_cli import recipe_object
from reef.deploy.server.serving import configured_engine_settings
from reef.deploy.server.startup import (
    TEMPLATE_BUILD_SLOTS,
    build_artifact_backend,
    build_data_store,
    build_task_files,
    open_scenario_storage,
)

__all__ = [
    "TEMPLATE_BUILD_SLOTS",
    "DeployStartupError",
    "build_app",
    "build_artifact_backend",
    "build_data_store",
    "build_dispatcher",
    "build_task_files",
    "configured_engine_settings",
    "load_service_settings",
    "open_scenario_storage",
    "recipe_object",
]
