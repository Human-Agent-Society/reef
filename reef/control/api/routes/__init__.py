"""HTTP routes for Control, including the shared reads used by the Data Service.

The route templates live in ``reef.core.http.public``. A route parses the request and calls ``reef.control.api.request_handling`` or an operation of ``reef.control.operations``.
``register_routes`` installs the combined or Control routes. See ``reef.data.app`` for the split Data app.
"""

from __future__ import annotations

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.artifact_imports import register_artifact_import_routes
from reef.control.api.routes.data import register_data_routes
from reef.control.api.routes.evaluations import register_evaluation_reads, register_evaluation_writes
from reef.control.api.routes.harness import register_harness_routes
from reef.control.api.routes.recipe_rounds import register_recipe_round_routes
from reef.control.api.routes.records import register_record_routes
from reef.control.api.routes.samples import register_next_job_route, register_sample_reads
from reef.control.api.routes.scenario_files import register_scenario_file_routes
from reef.control.api.routes.scenarios import register_scenario_reads, register_scenario_writes
from reef.control.api.routes.system import register_system_routes
from reef.control.api.routes.tasks import register_task_routes
from reef.control.evaluation_reads import EvaluationReads
from reef.control.evaluations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.harness_imports import DirectImports
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.inference.api.app import add_inference_routes
from reef.inference.api.service import InferenceReplica


def register_routes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    replica: InferenceReplica | None,
    evaluations: ArtifactEvaluations,
    evaluation_reads: EvaluationReads,
    imports: ArtifactImports,
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
) -> None:
    """The routes of control's app, and the routes of the inference and data services when its process runs them.

    ``replica`` answers the model routes; it is None when the process does not run the inference service.
    ``evaluations`` answers the evaluation writes and ``evaluation_reads`` the evaluation reads.
    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes`` (``register_data_routes``).
    """
    if replica is not None:
        add_inference_routes(app, replica)
    register_scenario_reads(app, request_handling=request_handling)
    register_scenario_writes(app, request_handling=request_handling, evaluations=evaluations, imports=imports)
    register_system_routes(app, request_handling=request_handling)
    # Control commits a harness import itself.
    register_harness_routes(app, request_handling=request_handling, imports=DirectImports(request_handling.dispatcher))
    register_record_routes(app, request_handling=request_handling)
    # Control keeps the rounds, so it alone answers the round routes.
    register_recipe_round_routes(
        app, request_handling=request_handling, evaluations=evaluations, evaluation_reads=evaluation_reads
    )
    if request_handling.dispatcher.services.runs_data:
        register_data_routes(app, request_handling=request_handling, max_task_archive_bytes=max_task_archive_bytes)
        register_scenario_file_routes(app, request_handling=request_handling)
    register_task_routes(app, request_handling=request_handling)
    dispatcher = request_handling.dispatcher
    register_sample_reads(
        app,
        records=dispatcher.records,
        access=dispatcher.lifecycle.access,
        queue=dispatcher.coordination.work_queue,
        retention_seconds=dispatcher.work_retention_seconds,
    )
    register_next_job_route(app, access=dispatcher.lifecycle.access)
    register_artifact_import_routes(app, request_handling=request_handling, imports=imports)
    register_evaluation_reads(app, evaluation_reads=evaluation_reads)
    register_evaluation_writes(app, evaluations=evaluations)


__all__ = ["register_routes"]
