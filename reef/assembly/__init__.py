"""The parts that build a Reef service: what a deployment calls to host Reef in a process of its own.

``reef serve`` builds its services from these parts, and a deployment that adds routes, workers or stores of its
own builds them the same way. A plugin does not need this module: it needs the module of its kind in
``reef.plugins``.

- The settings: ``load_service_settings`` reads a deployment file into ``ServiceSettings``. ``config_option`` and
  ``config_metadata`` declare a setting of a plugin, ``PluginSettings`` is the base of a plugin's settings, and
  ``RESERVED_CONFIG_KEYS`` are the keys that Reef keeps for itself.
- The stores: ``build_data_store``, ``build_task_files``, ``build_artifact_backend`` and ``open_coordination`` open
  the stores that the settings name. ``ScenarioReads`` lists registered scenarios and reads their owners and
  stored evaluations (``StoredEvaluation``), either by opening the settings' stores or by borrowing a live
  dispatcher's stores (``from_dispatcher``). ``postgres_url`` gives the
  URL of a PostgreSQL database in the form that the stores take.
- The application: ``build_app`` gives the HTTP application of the services that a process runs, and
  ``build_dispatcher`` the dispatcher behind it (``Dispatcher`` in ``reef.plugins.data_store``).
  Use ``assemble_dispatcher`` with open stores to get an idle dispatcher. Call ``start()`` before serving.
  ``service_application`` is an application with Reef's middleware for routes of the deployment. ``get_dispatcher`` reads the dispatcher of an application.
  ``own_dispatcher`` makes an application close a dispatcher when the application cleans up, also after a start
  that failed.
- Request authorization: ``RequestAuthorizer`` authorizes incoming HTTP requests and returns a ``Caller``;
  ``BearerTokenAuthorizer`` is the default token-based authorizer. An authorizer raises ``RequestStatusError`` to
  refuse a request. Handlers read the authorized caller with
  ``authorized_caller``. ``PublicRoute``, ``Route``, and ``RouteTarget`` describe the route and target passed to
  ``RequestAuthorizer.authorize``. A deployment with a check of its own in front of Reef's can let the scoped
  credentials through, which Reef checks itself: ``EVALUATION_ROUTES``, ``PAGE_ROUTES``, ``ROUND_ROUTES`` and
  ``ROUND_MODEL_ROUTES`` match the raw paths that they open, and ``ROUND_TOKEN_PREFIX`` starts each round token.
- The services and their workers: ``SERVICE_NAMES``, ``ServiceSet`` and ``ServiceWorkers`` say which services a
  process runs and hold their background workers. ``ServiceWorkers.drain`` lets the workers begin to stop
  and waits a limited time for their running work, before ``stop``. ``DataExport`` is the export of the data queue, whose worker is
  ``DataWorker`` in ``reef.plugins.work_queue``. A deployment that adds the evaluation workers itself also adds the
  worker of the recipe rounds, which ``build_round_worker`` makes from ``RoundTrialWorker`` or a subclass of it.
- The backends from the settings: ``RuntimeRegistry`` builds the serving runtime, ``training_deployment_for``,
  ``training_backend_facts`` and ``build_training_component`` the training backend, and
  ``recipe_sources`` the store of the recipe sources.
"""

from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for
from reef.control.api.app import get_dispatcher, own_dispatcher
from reef.control.api.routes.data import download_seconds
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.sources import recipe_sources
from reef.core.config import config_metadata, config_option
from reef.core.errors import RequestStatusError
from reef.core.http.auth import (
    EVALUATION_ROUTES,
    PAGE_ROUTES,
    ROUND_MODEL_ROUTES,
    ROUND_ROUTES,
    ROUND_TOKEN_PREFIX,
    BearerTokenAuthorizer,
    Caller,
    RequestAuthorizer,
    authorized_caller,
)
from reef.core.http.routes import PublicRoute, Route, RouteTarget
from reef.core.http.web import service_application
from reef.core.plugins import PluginSettings
from reef.core.tasks.harbor import RESERVED_CONFIG_KEYS
from reef.data.worker import DataExport
from reef.deploy.configuration import load_service_settings
from reef.deploy.server.scenario_reads import ScenarioReads
from reef.deploy.server.services import build_app
from reef.deploy.server.startup import (
    build_artifact_backend,
    build_data_store,
    build_dispatcher,
    build_round_worker,
    build_task_files,
)
from reef.execution.workers import SERVICE_NAMES, ServiceSet, ServiceWorkers
from reef.inference.registry import RuntimeRegistry
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.setup import postgres_url
from reef.train.component import build_training_component, training_backend_facts

__all__ = [
    "EVALUATION_ROUTES",
    "PAGE_ROUTES",
    "RESERVED_CONFIG_KEYS",
    "ROUND_MODEL_ROUTES",
    "ROUND_ROUTES",
    "ROUND_TOKEN_PREFIX",
    "SERVICE_NAMES",
    "BearerTokenAuthorizer",
    "Caller",
    "DataExport",
    "PluginSettings",
    "PublicRoute",
    "RequestAuthorizer",
    "RequestStatusError",
    "Route",
    "RouteTarget",
    "RuntimeRegistry",
    "ScenarioReads",
    "ServiceSet",
    "ServiceSettings",
    "ServiceWorkers",
    "StoredEvaluation",
    "assemble_dispatcher",
    "authorized_caller",
    "build_app",
    "build_artifact_backend",
    "build_data_store",
    "build_dispatcher",
    "build_round_worker",
    "build_task_files",
    "build_training_component",
    "config_metadata",
    "config_option",
    "download_seconds",
    "get_dispatcher",
    "load_service_settings",
    "open_coordination",
    "own_dispatcher",
    "postgres_url",
    "recipe_sources",
    "service_application",
    "training_backend_facts",
    "training_deployment_for",
]
