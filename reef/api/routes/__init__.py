"""The aiohttp routes of the services: each module registers the routes of one resource.

A route parses the request and calls ``reef.api.request_handling`` or an operation of ``reef.control.operations``.
``register_routes`` registers the routes of control's app, and ``register_data_service_routes`` those of the data
service's app. On a split Data app, ``queues.add_queue_routes`` can also install internal, role-authenticated
operations for producers (``queue_tasks``), workers (``queue_workers``), serving transactions (``queue_serving``)
and record appends and reads (``domain_records``).
"""

from __future__ import annotations

from aiohttp import web

from reef.api.inference.service import InferenceReplica, add_inference_routes
from reef.api.request_handling import RequestHandling
from reef.api.routes.artifact_imports import register_artifact_import_routes
from reef.api.routes.data import register_data_routes
from reef.api.routes.evaluations import register_evaluation_reads, register_evaluation_writes
from reef.api.routes.harness import register_harness_routes
from reef.api.routes.records import register_record_routes
from reef.api.routes.samples import register_next_job_route, register_sample_reads
from reef.api.routes.scenario_files import register_scenario_file_routes
from reef.api.routes.scenarios import register_scenario_reads, register_scenario_writes
from reef.api.routes.system import register_system_routes
from reef.api.routes.tasks import register_task_routes
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.harness_imports import DirectImports
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES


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
    if request_handling.dispatcher.services.runs_data:
        register_data_routes(app, request_handling=request_handling, max_task_archive_bytes=max_task_archive_bytes)
        register_scenario_file_routes(app, request_handling=request_handling)
    register_task_routes(app, request_handling=request_handling)
    register_sample_reads(app, request_handling=request_handling)
    register_next_job_route(app, request_handling=request_handling)
    register_artifact_import_routes(app, request_handling=request_handling, imports=imports)
    register_evaluation_reads(app, evaluation_reads=evaluation_reads)
    register_evaluation_writes(app, evaluations=evaluations)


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
    register_sample_reads(app, request_handling=request_handling)
    register_evaluation_reads(app, evaluation_reads=evaluation_reads)


__all__ = ["register_data_service_routes", "register_routes"]
