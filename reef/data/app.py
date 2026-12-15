"""The Data Service HTTP application for ``reef serve --service data``.

The server supplies an initialized dispatcher. This module registers shared
public reads, Data's internal REST APIs and cleanup for the split process.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping

from aiohttp import web

from reef.control.api.app import REQUEST_HANDLING_KEY, maintain_data_store
from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.data import register_data_routes
from reef.control.api.routes.evaluations import register_evaluation_reads
from reef.control.api.routes.recipe_commands import register_recipe_command_routes
from reef.control.api.routes.samples import register_sample_reads
from reef.control.api.routes.scenario_files import register_scenario_file_routes
from reef.control.api.routes.scenarios import register_scenario_reads
from reef.control.api.routes.tasks import register_task_routes
from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_results import EvaluationResults
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.core.http.cors import configure_browser_access
from reef.core.http.web import service_application
from reef.data.routes import register_internal_routes


def create_data_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    internal_api: tuple[str, Mapping[str, str]] | None = None,
    console_origins: Iterable[str] = (),
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
) -> web.Application:
    """The HTTP app of the data service: the data routes and the reads of what each scenario stores.

    ``dispatcher`` runs the data service and no control (``reef serve --service data``): it loads each scenario
    on demand, for the checks of a data write and for the reads. The app closes it on cleanup.
    With ``internal_api``, a deployment name and a map of roles to tokens, the app also hosts the
    authenticated REST protocol that Control and the split workers call.
    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes``: the most bytes of the body of a task archive.
    """
    if not dispatcher.services.runs_data:
        raise ValueError("the data app runs the data service: build its dispatcher with the data service")
    request_handling = RequestHandling(dispatcher)
    app = service_application(tokens)
    configure_browser_access(app, console_origins)
    app[REQUEST_HANDLING_KEY] = request_handling
    register_data_service_routes(
        app,
        request_handling=request_handling,
        evaluation_reads=EvaluationReads(dispatcher, EvaluationResults(dispatcher)),
        max_task_archive_bytes=max_task_archive_bytes,
    )
    if internal_api is not None:
        deployment, roles = internal_api
        register_internal_routes(app, dispatcher.queue, deployment=deployment, tokens=roles, dispatcher=dispatcher)
    maintain_data_store(app, dispatcher)

    async def cleanup(app: web.Application) -> None:
        await asyncio.to_thread(dispatcher.close)

    app.on_cleanup.append(cleanup)
    return app


def register_data_service_routes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    evaluation_reads: EvaluationReads,
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
) -> None:
    """The routes of the data service's app: the data routes and the reads of what each scenario stores.

    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes`` (``register_data_routes``).
    """
    register_data_routes(app, request_handling=request_handling, max_task_archive_bytes=max_task_archive_bytes)
    register_recipe_command_routes(app, request_handling=request_handling)
    register_scenario_file_routes(app, request_handling=request_handling)
    register_scenario_reads(app, request_handling=request_handling)
    register_task_routes(app, request_handling=request_handling)
    register_sample_reads(app, request_handling=request_handling)
    register_evaluation_reads(app, evaluation_reads=evaluation_reads)
