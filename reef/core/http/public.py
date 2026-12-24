"""Public Reef operations shared by service registration, authentication and the HTTP reference.

The keys identify operations within Reef. Each route gives the HTTP method,
the exact server template, who may call it, and the credentials other than a
service token that open it (``PublicRoute``). The service supplies the handler
and request limits. The unprefixed model paths, such as
``/v1/chat/completions``, follow the API of their model provider.
"""

from types import MappingProxyType

from reef.core.http.routes import PublicRoute, ScopedCredential, check_routes
from reef.core.work.data import DATA_EXPORT_KIND, DATA_IMPORT_KIND

TRANSFER_KINDS = {"imports": DATA_IMPORT_KIND, "exports": DATA_EXPORT_KIND}
HOLD_ROUTES = {"benchmarks": "benchmark", "trajectory-sets": "trajectory_set", "collections": "collection"}

DATA = "/reef/namespaces/{owner}/data"
TRANSFER = DATA + "/{transfer:" + "|".join(TRANSFER_KINDS) + "}"
DELETED = "/reef/namespaces/{owner}/deleted-items"
COLLECTIONS = "/reef/namespaces/{owner}/collections"
HOLDS = "/reef/namespaces/{owner}/scenarios/{scenario}/{sets:" + "|".join(HOLD_ROUTES) + "}"
#: The recipe runs of a scenario (RFC #2370).
RECIPE_RUNS = "/reef/scenarios/{scenario}/recipe-runs"
#: The unrecorded calls to the model that a scenario serves, below this path. An evaluation token opens them, and a
#: round token of the ``src`` script of a round.
EVALUATION = "/reef/scenarios/{scenario}/evaluation"
#: The calls to the models outside Reef that ``inference.models`` names, below this path and the model's name.
#: ``reef.core.http.auth.ROUND_MODEL_ROUTES`` matches them for the ``src`` script of a round.
NAMED_MODELS = "/reef/scenarios/{scenario}/models"
#: The routes of the scripts of a recipe's rounds (RFC #2370); ``reef.core.http.auth.ROUND_ROUTES`` matches them.
ROUND = "/reef/scenarios/{scenario}/rounds/v1"
ROUND_STATE = ROUND + "/state/{owner}"

#: The credentials of a route of the scripts of a recipe's rounds.
ROUND_SCRIPT: frozenset[ScopedCredential] = frozenset({"round_token"})
#: The credentials of a call that a recipe's evaluation makes to the model.
EVALUATION_CALL: frozenset[ScopedCredential] = frozenset({"evaluation_token"})
#: The credentials of a call that the ``src`` script of a round makes to the model that its scenario serves.
SRC_SCRIPT_CALL: frozenset[ScopedCredential] = frozenset({"src_round_token"})
#: The credentials of a route that a client of one scenario needs: recorded model calls, reports and reads (RFC #2797).
CLIENT_ROUTE: frozenset[ScopedCredential] = frozenset({"client_token"})
#: The credentials of a harness page that a person opens by a link.
PAGE_LINK: frozenset[ScopedCredential] = frozenset({"page_key"})
#: The credentials of a download that a signed URL opens.
DOWNLOAD_LINK: frozenset[ScopedCredential] = frozenset({"signed_download"})

ROUTES = MappingProxyType(
    {
        "service.get_health": PublicRoute("GET", "/healthz", access="public"),
        "artifact_imports.post_import_artifact": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/artifacts", access="manage"
        ),
        "data.post_create": PublicRoute("POST", DATA, access="manage"),
        "data.get_query": PublicRoute("GET", DATA, access="read"),
        "data.post_read": PublicRoute("POST", DATA + "/read", access="read"),
        "data.post_count": PublicRoute("POST", DATA + "/count", access="read"),
        "data.post_create_trajectories": PublicRoute("POST", DATA + "/trajectories", access="manage"),
        "data.post_create_tasks": PublicRoute("POST", DATA + "/tasks", access="manage"),
        "data.put_replace_task": PublicRoute("PUT", DATA + "/tasks/{item_id}", access="manage"),
        "data.post_update": PublicRoute("POST", DATA + "/metadata", access="manage"),
        "data.post_update_lists": PublicRoute("POST", DATA + "/metadata/lists", access="manage"),
        "data.post_delete": PublicRoute("POST", DATA + "/delete", access="manage"),
        "data.post_start": PublicRoute("POST", TRANSFER, access="manage"),
        "data.get_transfer": PublicRoute("GET", TRANSFER + "/{transfer_id}", access="read"),
        "data.get_groups": PublicRoute("GET", DATA + "/groups/{key}", access="read"),
        "data.get_sets": PublicRoute("GET", DATA + "/sets/{kind}", access="read"),
        "data.post_sets": PublicRoute("POST", DATA + "/sets/{kind}", access="manage"),
        "data.get_stored_set": PublicRoute("GET", DATA + "/sets/{kind}/{name:.+}", access="read"),
        "data.put_stored_set": PublicRoute("PUT", DATA + "/sets/{kind}/{name:.+}", access="manage"),
        "data.delete_stored_set": PublicRoute("DELETE", DATA + "/sets/{kind}/{name:.+}", access="manage"),
        "data.get_archive": PublicRoute(
            "GET", DATA + "/{item_id:.+}/archive", access="read", credentials=DOWNLOAD_LINK
        ),
        "data.get_item": PublicRoute("GET", DATA + "/{item_id:.+}", access="read"),
        "data.delete_item": PublicRoute("DELETE", DATA + "/{item_id:.+}", access="manage"),
        "data.get_deleted": PublicRoute("GET", DELETED, access="read"),
        "data.post_restore": PublicRoute("POST", DELETED + "/restore", access="manage"),
        "data.delete_purge": PublicRoute("DELETE", DELETED + "/{item_id:.+}", access="manage"),
        "data.get_collections": PublicRoute("GET", COLLECTIONS, access="read"),
        "data.put_collection": PublicRoute("PUT", COLLECTIONS + "/{name}", access="manage"),
        "data.get_collection": PublicRoute("GET", COLLECTIONS + "/{name}", access="read"),
        "data.delete_collection": PublicRoute("DELETE", COLLECTIONS + "/{name}", access="manage"),
        "data.post_collection_scenarios": PublicRoute("POST", COLLECTIONS + "/{name}/scenarios", access="manage"),
        "data.get_holds": PublicRoute("GET", HOLDS, access="read"),
        "data.put_hold": PublicRoute("PUT", HOLDS + "/{name}", access="manage"),
        "data.delete_hold": PublicRoute("DELETE", HOLDS + "/{name}", access="manage"),
        "data.get_set_holds": PublicRoute("GET", "/reef/namespaces/{owner}/holds", access="read"),
        "evaluations.get_newest": PublicRoute("GET", "/reef/scenarios/{scenario}/evaluations", access="read"),
        "evaluations.get_evaluation": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}", access="read"
        ),
        "evaluations.get_rollouts": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts", access="read"
        ),
        "evaluations.get_calls": PublicRoute(
            "GET",
            "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls",
            access="read",
        ),
        "evaluations.get_call": PublicRoute(
            "GET",
            "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls/{attempt}/{index}",
            access="read",
        ),
        "evaluations.get_trajectories": PublicRoute(
            "GET",
            "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/trajectories",
            access="read",
        ),
        "evaluations.get_export": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/trajectories", access="read"
        ),
        "evaluations.get_capabilities": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/evaluation-capabilities", access="read"
        ),
        "evaluations.post_start": PublicRoute("POST", "/reef/scenarios/{scenario}/evaluations", access="manage"),
        "evaluations.post_cancel": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/cancel", access="manage"
        ),
        "evaluations.post_retry": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/retry", access="manage"
        ),
        "evaluations.post_resume": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/resume", access="manage"
        ),
        "harness.get_manifest": PublicRoute("GET", "/reef/harness", access="read", scenario_header=True),
        "harness.post_import_files": PublicRoute(
            "POST", "/reef/harness/import", access="manage", scenario_header=True
        ),
        "harness.get_artifacts": PublicRoute("GET", "/reef/harness/artifacts", access="read", scenario_header=True),
        "harness.get_adapters": PublicRoute("GET", "/reef/harness/adapters", access="read"),
        "recipe_runs.post_start": PublicRoute("POST", RECIPE_RUNS, access="manage"),
        "recipe_runs.get_runs": PublicRoute("GET", RECIPE_RUNS, access="read"),
        "recipe_runs.get_run": PublicRoute("GET", RECIPE_RUNS + "/{run_id}", access="read"),
        "recipe_runs.post_stop": PublicRoute("POST", RECIPE_RUNS + "/{run_id}/stop", access="manage"),
        "recipe_rounds.get_round": PublicRoute("GET", ROUND + "/round", access="read", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_state_keys": PublicRoute("GET", ROUND_STATE, access="read", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_state": PublicRoute("GET", ROUND_STATE + "/{key}", access="read", credentials=ROUND_SCRIPT),
        "recipe_rounds.put_state": PublicRoute(
            "PUT", ROUND_STATE + "/{key}", access="manage", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.delete_state": PublicRoute(
            "DELETE", ROUND_STATE + "/{key}", access="manage", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.post_propose": PublicRoute(
            "POST", ROUND + "/propose", access="manage", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.get_records": PublicRoute("GET", ROUND + "/records", access="read", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_record": PublicRoute(
            "GET", ROUND + "/records/{record_id}", access="read", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.post_set": PublicRoute("POST", ROUND + "/sets", access="manage", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_set": PublicRoute("GET", ROUND + "/sets/{key}", access="read", credentials=ROUND_SCRIPT),
        "recipe_rounds.post_tasks": PublicRoute("POST", ROUND + "/tasks", access="manage", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_tasks": PublicRoute("GET", ROUND + "/tasks", access="read", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_task_archive": PublicRoute(
            "GET", ROUND + "/tasks/{item_id:.+}/archive", access="read", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.post_train": PublicRoute("POST", ROUND + "/train", access="manage", credentials=ROUND_SCRIPT),
        "recipe_rounds.get_training": PublicRoute(
            "GET", ROUND + "/train/{key}", access="read", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.get_artifact_tree": PublicRoute(
            "GET", ROUND + "/artifacts/{artifact_id}/tree", access="read", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.post_artifact": PublicRoute(
            "POST", ROUND + "/artifacts", access="manage", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.post_evaluation": PublicRoute(
            "POST", ROUND + "/evaluations", access="manage", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.get_evaluation": PublicRoute(
            "GET", ROUND + "/evaluations/{key}", access="read", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.get_evaluation_rollout": PublicRoute(
            "GET", ROUND + "/evaluations/{key}/rollouts/{task_index}/{repeat}", access="read", credentials=ROUND_SCRIPT
        ),
        "recipe_rounds.post_resume": PublicRoute("POST", ROUND + "/resume", access="manage", credentials=ROUND_SCRIPT),
        "recipe_rounds.post_finish": PublicRoute("POST", ROUND + "/finish", access="manage", credentials=ROUND_SCRIPT),
        "records.post_import_record": PublicRoute("POST", "/reef/records", access="use", scenario_header=True),
        "records.post_import_records": PublicRoute("POST", "/reef/records/batch", access="use", scenario_header=True),
        "records.post_report": PublicRoute(
            "POST", "/reef/report", access="use", scenario_header=True, credentials=CLIENT_ROUTE
        ),
        "records.post_train": PublicRoute("POST", "/reef/train", access="use", scenario_header=True),
        "samples.get_samples": PublicRoute("GET", "/reef/scenarios/{scenario}/samples", access="read"),
        "samples.get_processing": PublicRoute("GET", "/reef/scenarios/{scenario}/sample-processing", access="read"),
        "samples.get_processing_detail": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/sample-processing/{task_id}", access="read"
        ),
        "samples.get_processing_log": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/sample-processing/{task_id}/logs", access="read"
        ),
        "samples.get_next_job": PublicRoute("GET", "/reef/scenarios/{scenario}/next-job", access="read"),
        "scenario_files.get_files": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/artifacts/{artifact_id}/files", access="read", credentials=DOWNLOAD_LINK
        ),
        "scenario_files.get_jobs": PublicRoute("GET", "/reef/scenarios/{scenario}/jobs", access="read"),
        "scenario_files.get_job": PublicRoute("GET", "/reef/scenarios/{scenario}/jobs/{job_id}", access="read"),
        "scenario_files.get_requests": PublicRoute("GET", "/reef/scenarios/{scenario}/requests", access="read"),
        "scenarios.get_scenarios": PublicRoute("GET", "/reef/scenarios", access="read"),
        "scenarios.get_scenario_settings": PublicRoute("GET", "/reef/scenarios/{scenario}/settings", access="read"),
        "scenarios.get_scenario_contract": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/contract", access="read", credentials=CLIENT_ROUTE
        ),
        "scenarios.get_record_list": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/records", access="read", credentials=CLIENT_ROUTE
        ),
        "scenarios.get_commit_list": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/commits", access="read", credentials=CLIENT_ROUTE
        ),
        "scenarios.get_operation_list": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/operations", access="read", credentials=CLIENT_ROUTE
        ),
        "scenarios.get_record_detail": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/records/{record_id}", access="read", credentials=CLIENT_ROUTE
        ),
        "scenarios.get_artifacts": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/artifacts", access="read", credentials=CLIENT_ROUTE
        ),
        "scenarios.put_recipe_source": PublicRoute("PUT", "/reef/recipe-sources/{sha256}", access="manage"),
        "scenarios.get_recipe_source": PublicRoute("GET", "/reef/recipe-sources/{sha256}", access="read"),
        "scenarios.post_create_scenario": PublicRoute("POST", "/reef/scenarios", access="manage"),
        "scenarios.post_update_scenario": PublicRoute("POST", "/reef/scenarios/{scenario}/update", access="manage"),
        "scenarios.delete_scenario": PublicRoute("DELETE", "/reef/scenarios/{scenario}", access="manage"),
        "scenarios.post_restore_selection": PublicRoute("POST", "/reef/scenarios/{scenario}/restore", access="manage"),
        "scenarios.post_train_from_artifact": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/train-from", access="manage"
        ),
        "scenarios.post_redeploy_scenario": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/redeploy", access="manage"
        ),
        "scenarios.post_cancel_job": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/jobs/{job_id}/cancel", access="manage"
        ),
        "scenarios.post_cancel_request": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/requests/{request_id}/cancel", access="manage"
        ),
        "system.get_artifact_page": PublicRoute(
            "GET",
            r"/reef/harness/artifacts/{step:\d{1,9}}/page",
            access="read",
            credentials=PAGE_LINK,
            scenario_header=True,
        ),
        "system.get_step_records": PublicRoute(
            "GET", r"/reef/harness/artifacts/{step:\d{1,9}}/records", access="read", scenario_header=True
        ),
        "system.get_request_page": PublicRoute(
            "GET",
            "/reef/harness/requests/{record_id}/page",
            access="read",
            credentials=PAGE_LINK,
            scenario_header=True,
        ),
        "system.get_request_progress": PublicRoute(
            "GET", "/reef/harness/requests/{record_id}/progress", access="read", scenario_header=True
        ),
        "system.get_status": PublicRoute("GET", "/reef/status", access="read"),
        "tasks.get_tasks": PublicRoute("GET", "/reef/scenarios/{scenario}/tasks", access="read"),
        "tasks.get_record_reads": PublicRoute("GET", "/reef/scenarios/{scenario}/record-reads", access="read"),
        "tasks.get_task_store": PublicRoute("GET", "/reef/scenarios/{scenario}/task-store", access="read"),
        "tasks.get_store_documents": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/task-store/documents", access="read"
        ),
        "tasks.get_state_documents": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/task-store/state-documents", access="read"
        ),
        "inference.post_chat_completions": PublicRoute(
            "POST", "/v1/chat/completions", access="use", scenario_header=True, credentials=CLIENT_ROUTE
        ),
        "inference.post_responses": PublicRoute(
            "POST", "/v1/responses", access="use", scenario_header=True, credentials=CLIENT_ROUTE
        ),
        "inference.post_messages": PublicRoute(
            "POST", "/v1/messages", access="use", scenario_header=True, credentials=CLIENT_ROUTE
        ),
        "inference.post_count_tokens": PublicRoute(
            "POST", "/v1/messages/count_tokens", access="use", scenario_header=True, credentials=CLIENT_ROUTE
        ),
        "inference.get_startup_status": PublicRoute(
            "GET", "/reef/scenarios/{scenario}/inference/status", access="read", credentials=CLIENT_ROUTE
        ),
        "inference.get_target": PublicRoute("GET", "/reef/scenarios/{scenario}/inference/target", access="read"),
        "inference.post_scenario_inference": PublicRoute(
            "POST", "/reef/scenarios/{scenario}/v1/{route:.+}", access="use", credentials=CLIENT_ROUTE
        ),
        "inference.post_evaluation": PublicRoute(
            "POST", EVALUATION + "/v1/{route:.+}", access="use", credentials=EVALUATION_CALL | SRC_SCRIPT_CALL
        ),
        "inference.post_named_model": PublicRoute(
            "POST", NAMED_MODELS + "/{model}/v1/{route:.+}", access="use", credentials=SRC_SCRIPT_CALL
        ),
        "inference.post_component_evaluation": PublicRoute(
            "POST",
            "/reef/scenarios/{scenario}/components/{component}/evaluation/v1/{route:.+}",
            access="use",
            credentials=EVALUATION_CALL,
        ),
        "inference.post_artifact_attempt": PublicRoute(
            "POST",
            "/reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route:chat/completions}/{attempt:attempt}",
            access="use",
        ),
        "inference.post_artifact_evaluation_attempt": PublicRoute(
            "POST",
            "/reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route:chat/completions}/{attempt:attempt}",
            access="use",
            credentials=EVALUATION_CALL,
        ),
        "inference.post_artifact": PublicRoute(
            "POST",
            "/reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route:.+}",
            access="use",
            credentials=CLIENT_ROUTE,
        ),
        "inference.post_artifact_evaluation": PublicRoute(
            "POST",
            "/reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route:.+}",
            access="use",
            credentials=EVALUATION_CALL,
        ),
        "inference.get_readiness": PublicRoute("GET", "/readyz", access="public"),
    }
)

check_routes(ROUTES.values())
