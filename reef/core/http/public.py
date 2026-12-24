"""Public Reef operations shared by service registration and the HTTP reference.

The keys identify operations within Reef. Each route gives the HTTP method
and exact server template. The service supplies the handler, authentication
and request limits. Model providers own the unprefixed model API paths.
"""

from types import MappingProxyType

from reef.core.http.routes import Route, check_routes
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
#: The unrecorded calls to the model that a scenario serves, below this path. ``reef.core.http.auth.EVALUATION_ROUTES``
#: matches them, and ``ROUND_MODEL_ROUTES`` for the ``src`` script of a round.
EVALUATION = "/reef/scenarios/{scenario}/evaluation"
#: The calls to the models outside Reef that ``inference.models`` names, below this path and the model's name.
#: ``reef.core.http.auth.ROUND_MODEL_ROUTES`` matches them for the ``src`` script of a round.
NAMED_MODELS = "/reef/scenarios/{scenario}/models"
#: The routes of the scripts of a recipe's rounds (RFC #2370); ``reef.core.http.auth.ROUND_ROUTES`` matches them.
ROUND = "/reef/scenarios/{scenario}/rounds/v1"
ROUND_STATE = ROUND + "/state/{owner}"

ROUTES = MappingProxyType(
    {
        "service.get_health": Route("GET", "/healthz"),
        "artifact_imports.post_import_artifact": Route("POST", "/reef/scenarios/{scenario}/artifacts"),
        "data.post_create": Route("POST", DATA),
        "data.get_query": Route("GET", DATA),
        "data.post_read": Route("POST", DATA + "/read"),
        "data.post_count": Route("POST", DATA + "/count"),
        "data.post_create_trajectories": Route("POST", DATA + "/trajectories"),
        "data.post_create_tasks": Route("POST", DATA + "/tasks"),
        "data.put_replace_task": Route("PUT", DATA + "/tasks/{item_id}"),
        "data.post_update": Route("POST", DATA + "/metadata"),
        "data.post_update_lists": Route("POST", DATA + "/metadata/lists"),
        "data.post_delete": Route("POST", DATA + "/delete"),
        "data.post_start": Route("POST", TRANSFER),
        "data.get_transfer": Route("GET", TRANSFER + "/{transfer_id}"),
        "data.get_groups": Route("GET", DATA + "/groups/{key}"),
        "data.get_sets": Route("GET", DATA + "/sets/{kind}"),
        "data.post_sets": Route("POST", DATA + "/sets/{kind}"),
        "data.get_stored_set": Route("GET", DATA + "/sets/{kind}/{name:.+}"),
        "data.put_stored_set": Route("PUT", DATA + "/sets/{kind}/{name:.+}"),
        "data.get_archive": Route("GET", DATA + "/{item_id:.+}/archive"),
        "data.get_item": Route("GET", DATA + "/{item_id:.+}"),
        "data.delete_item": Route("DELETE", DATA + "/{item_id:.+}"),
        "data.get_deleted": Route("GET", DELETED),
        "data.post_restore": Route("POST", DELETED + "/restore"),
        "data.delete_purge": Route("DELETE", DELETED + "/{item_id:.+}"),
        "data.get_collections": Route("GET", COLLECTIONS),
        "data.put_collection": Route("PUT", COLLECTIONS + "/{name}"),
        "data.get_collection": Route("GET", COLLECTIONS + "/{name}"),
        "data.delete_collection": Route("DELETE", COLLECTIONS + "/{name}"),
        "data.post_collection_scenarios": Route("POST", COLLECTIONS + "/{name}/scenarios"),
        "data.get_holds": Route("GET", HOLDS),
        "data.put_hold": Route("PUT", HOLDS + "/{name}"),
        "data.delete_hold": Route("DELETE", HOLDS + "/{name}"),
        "data.get_set_holds": Route("GET", "/reef/namespaces/{owner}/holds"),
        "evaluations.get_newest": Route("GET", "/reef/scenarios/{scenario}/evaluations"),
        "evaluations.get_evaluation": Route("GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}"),
        "evaluations.get_rollouts": Route("GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts"),
        "evaluations.get_calls": Route(
            "GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls"
        ),
        "evaluations.get_call": Route(
            "GET",
            "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls/{attempt}/{index}",
        ),
        "evaluations.get_trajectories": Route(
            "GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/trajectories"
        ),
        "evaluations.get_export": Route("GET", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/trajectories"),
        "evaluations.get_capabilities": Route("GET", "/reef/scenarios/{scenario}/evaluation-capabilities"),
        "evaluations.post_start": Route("POST", "/reef/scenarios/{scenario}/evaluations"),
        "evaluations.post_cancel": Route("POST", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/cancel"),
        "evaluations.post_retry": Route("POST", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/retry"),
        "evaluations.post_resume": Route("POST", "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/resume"),
        "harness.get_manifest": Route("GET", "/reef/harness"),
        "harness.post_import_files": Route("POST", "/reef/harness/import"),
        "harness.get_artifacts": Route("GET", "/reef/harness/artifacts"),
        "harness.get_adapters": Route("GET", "/reef/harness/adapters"),
        "recipe_runs.post_start": Route("POST", RECIPE_RUNS),
        "recipe_runs.get_runs": Route("GET", RECIPE_RUNS),
        "recipe_runs.get_run": Route("GET", RECIPE_RUNS + "/{run_id}"),
        "recipe_runs.post_stop": Route("POST", RECIPE_RUNS + "/{run_id}/stop"),
        "recipe_rounds.get_round": Route("GET", ROUND + "/round"),
        "recipe_rounds.get_state_keys": Route("GET", ROUND_STATE),
        "recipe_rounds.get_state": Route("GET", ROUND_STATE + "/{key}"),
        "recipe_rounds.put_state": Route("PUT", ROUND_STATE + "/{key}"),
        "recipe_rounds.delete_state": Route("DELETE", ROUND_STATE + "/{key}"),
        "recipe_rounds.post_propose": Route("POST", ROUND + "/propose"),
        "recipe_rounds.get_records": Route("GET", ROUND + "/records"),
        "recipe_rounds.get_record": Route("GET", ROUND + "/records/{record_id}"),
        "recipe_rounds.post_set": Route("POST", ROUND + "/sets"),
        "recipe_rounds.get_set": Route("GET", ROUND + "/sets/{key}"),
        "recipe_rounds.post_tasks": Route("POST", ROUND + "/tasks"),
        "recipe_rounds.get_tasks": Route("GET", ROUND + "/tasks"),
        "recipe_rounds.get_task_archive": Route("GET", ROUND + "/tasks/{item_id:.+}/archive"),
        "recipe_rounds.post_train": Route("POST", ROUND + "/train"),
        "recipe_rounds.get_training": Route("GET", ROUND + "/train/{key}"),
        "recipe_rounds.get_artifact_tree": Route("GET", ROUND + "/artifacts/{artifact_id}/tree"),
        "recipe_rounds.post_artifact": Route("POST", ROUND + "/artifacts"),
        "recipe_rounds.post_evaluation": Route("POST", ROUND + "/evaluations"),
        "recipe_rounds.get_evaluation": Route("GET", ROUND + "/evaluations/{key}"),
        "recipe_rounds.get_evaluation_rollout": Route(
            "GET", ROUND + "/evaluations/{key}/rollouts/{task_index}/{repeat}"
        ),
        "recipe_rounds.post_resume": Route("POST", ROUND + "/resume"),
        "recipe_rounds.post_finish": Route("POST", ROUND + "/finish"),
        "records.post_import_record": Route("POST", "/reef/records"),
        "records.post_import_records": Route("POST", "/reef/records/batch"),
        "records.post_report": Route("POST", "/reef/report"),
        "records.post_train": Route("POST", "/reef/train"),
        "samples.get_samples": Route("GET", "/reef/scenarios/{scenario}/samples"),
        "samples.get_processing": Route("GET", "/reef/scenarios/{scenario}/sample-processing"),
        "samples.get_processing_detail": Route("GET", "/reef/scenarios/{scenario}/sample-processing/{task_id}"),
        "samples.get_processing_log": Route("GET", "/reef/scenarios/{scenario}/sample-processing/{task_id}/logs"),
        "samples.get_next_job": Route("GET", "/reef/scenarios/{scenario}/next-job"),
        "scenario_files.get_files": Route("GET", "/reef/scenarios/{scenario}/artifacts/{artifact_id}/files"),
        "scenario_files.get_jobs": Route("GET", "/reef/scenarios/{scenario}/jobs"),
        "scenario_files.get_requests": Route("GET", "/reef/scenarios/{scenario}/requests"),
        "scenarios.get_scenarios": Route("GET", "/reef/scenarios"),
        "scenarios.get_scenario_settings": Route("GET", "/reef/scenarios/{scenario}/settings"),
        "scenarios.get_scenario_contract": Route("GET", "/reef/scenarios/{scenario}/contract"),
        "scenarios.get_record_list": Route("GET", "/reef/scenarios/{scenario}/records"),
        "scenarios.get_commit_list": Route("GET", "/reef/scenarios/{scenario}/commits"),
        "scenarios.get_operation_list": Route("GET", "/reef/scenarios/{scenario}/operations"),
        "scenarios.get_record_detail": Route("GET", "/reef/scenarios/{scenario}/records/{record_id}"),
        "scenarios.get_artifacts": Route("GET", "/reef/scenarios/{scenario}/artifacts"),
        "scenarios.put_recipe_source": Route("PUT", "/reef/recipe-sources/{sha256}"),
        "scenarios.get_recipe_source": Route("GET", "/reef/recipe-sources/{sha256}"),
        "scenarios.post_create_scenario": Route("POST", "/reef/scenarios"),
        "scenarios.post_update_scenario": Route("POST", "/reef/scenarios/{scenario}/update"),
        "scenarios.delete_scenario": Route("DELETE", "/reef/scenarios/{scenario}"),
        "scenarios.post_restore_selection": Route("POST", "/reef/scenarios/{scenario}/restore"),
        "scenarios.post_train_from_artifact": Route("POST", "/reef/scenarios/{scenario}/train-from"),
        "scenarios.post_redeploy_scenario": Route("POST", "/reef/scenarios/{scenario}/redeploy"),
        "scenarios.post_cancel_job": Route("POST", "/reef/scenarios/{scenario}/jobs/{job_id}/cancel"),
        "scenarios.post_cancel_request": Route("POST", "/reef/scenarios/{scenario}/requests/{request_id}/cancel"),
        "system.get_artifact_page": Route("GET", r"/reef/harness/artifacts/{step:\d{1,9}}/page"),
        "system.get_step_records": Route("GET", r"/reef/harness/artifacts/{step:\d{1,9}}/records"),
        "system.get_request_page": Route("GET", "/reef/harness/requests/{record_id}/page"),
        "system.get_request_progress": Route("GET", "/reef/harness/requests/{record_id}/progress"),
        "system.get_status": Route("GET", "/reef/status"),
        "tasks.get_tasks": Route("GET", "/reef/scenarios/{scenario}/tasks"),
        "tasks.get_record_reads": Route("GET", "/reef/scenarios/{scenario}/record-reads"),
        "tasks.get_task_store": Route("GET", "/reef/scenarios/{scenario}/task-store"),
        "tasks.get_store_documents": Route("GET", "/reef/scenarios/{scenario}/task-store/documents"),
        "tasks.get_state_documents": Route("GET", "/reef/scenarios/{scenario}/task-store/state-documents"),
        "inference.get_startup_status": Route("GET", "/reef/scenarios/{scenario}/inference/status"),
        "inference.get_target": Route("GET", "/reef/scenarios/{scenario}/inference/target"),
        "inference.post_scenario_inference": Route("POST", "/reef/scenarios/{scenario}/v1/{route:.+}"),
        "inference.post_evaluation": Route("POST", EVALUATION + "/v1/{route:.+}"),
        "inference.post_named_model": Route("POST", NAMED_MODELS + "/{model}/v1/{route:.+}"),
        "inference.post_component_evaluation": Route(
            "POST", "/reef/scenarios/{scenario}/components/{component}/evaluation/v1/{route:.+}"
        ),
        "inference.post_artifact_attempt": Route(
            "POST", "/reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route:chat/completions}/{attempt:attempt}"
        ),
        "inference.post_artifact_evaluation_attempt": Route(
            "POST",
            "/reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route:chat/completions}/{attempt:attempt}",
        ),
        "inference.post_artifact": Route("POST", "/reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route:.+}"),
        "inference.post_artifact_evaluation": Route(
            "POST", "/reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route:.+}"
        ),
        "inference.get_readiness": Route("GET", "/readyz"),
    }
)

check_routes(ROUTES.values())
