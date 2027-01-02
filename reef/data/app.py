"""The Data Service HTTP application for ``reef serve --service data``.

The server supplies an initialized dispatcher. This module registers shared
public reads, Data's internal REST APIs and cleanup for the split process.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from aiohttp import web

from reef.control.api.app import REQUEST_HANDLING_KEY, maintain_data_store, own_dispatcher
from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.data import register_data_routes
from reef.control.api.routes.evaluations import register_evaluation_reads, register_owner_evaluation_reads
from reef.control.api.routes.samples import register_sample_reads
from reef.control.api.routes.scenario_files import register_scenario_file_routes
from reef.control.api.routes.scenarios import register_scenario_reads
from reef.control.api.routes.tasks import register_task_routes
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.core.http.auth import RequestAuthorizer
from reef.core.http.cors import configure_browser_access
from reef.core.http.drain import finish_requests_on_stop
from reef.core.http.web import service_application
from reef.data.routes import register_internal_routes


def create_data_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    internal_api: tuple[str, Mapping[str, str]] | None = None,
    console_origins: Iterable[str] = (),
    allowed_hosts: Iterable[str] = (),
    bind_host: str | None = None,
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """The HTTP app of the data service: the data routes and the reads of what each scenario stores.

    ``dispatcher`` runs the data service and no control (``reef serve --service data``): it loads each scenario
    on demand, for the checks of a data write and for the reads. The app closes it on cleanup.
    With ``internal_api``, a deployment name and a map of roles to tokens, the app also hosts the
    authenticated REST protocol that Control and the split workers call.
    ``allowed_hosts`` and ``bind_host`` extend the ``Host`` headers accepted when authentication is disabled.
    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes``: the most bytes of the body of a task archive.
    ``authorizer`` replaces the default bearer-token authorizer when given.
    """
    if not dispatcher.services.runs_data:
        raise ValueError("the data app runs the data service: build its dispatcher with the data service")
    request_handling = RequestHandling(dispatcher)
    app = service_application(tokens, authorizer=authorizer)
    configure_browser_access(app, console_origins, allowed_hosts=allowed_hosts, bind_host=bind_host)
    app[REQUEST_HANDLING_KEY] = request_handling
    register_data_service_routes(
        app,
        request_handling=request_handling,
        evaluation_reads=dispatcher.evaluation_reads,
        max_task_archive_bytes=max_task_archive_bytes,
    )
    if internal_api is not None:
        deployment, roles = internal_api
        register_internal_routes(
            app, dispatcher.coordination.work_queue, deployment=deployment, tokens=roles, dispatcher=dispatcher
        )
    maintain_data_store(app, dispatcher)
    own_dispatcher(app, dispatcher)
    finish_requests_on_stop(app)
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
    register_scenario_file_routes(app, request_handling=request_handling)
    register_scenario_reads(app, request_handling=request_handling)
    register_task_routes(app, request_handling=request_handling)
    dispatcher = request_handling.dispatcher
    register_sample_reads(app, records=dispatcher.records)
    register_evaluation_reads(app, evaluation_reads=evaluation_reads)
    register_owner_evaluation_reads(app, request_handling=request_handling)
