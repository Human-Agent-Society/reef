"""Business resources exchanged by split services through Data's internal REST API.

The URL selects a resource. Training uses a backend, training requests use a scenario,
and resources with several operations use a short business name to select their message.
The mapping to a store and its work kinds stays inside Reef.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType

from reef.core.http.commands import INTERNAL_COMMANDS_PATH
from reef.core.http.routes import Route, check_routes
from reef.core.messages import read_texts
from reef.core.work.catalog import CONTRACTS
from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS
from reef.core.work.data import (
    ARTIFACT_COPY_KIND,
    DATA_EXPORT_KIND,
    DATA_IMPORT_KIND,
    DATA_QUEUE,
    DATA_SYNC_KIND,
    DATA_SYNC_QUEUE,
    OWNER_SCOPED_KINDS,
)
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND
from reef.core.work.harness import HARNESS_SYNC_KIND, HARNESS_SYNC_QUEUE
from reef.core.work.inference import (
    INFERENCE_OWNER_QUEUE,
    SERVE_ARTIFACT_KIND,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
)
from reef.core.work.samples import GENERATE_TASKS_KIND, MAKE_SAMPLES_KIND, RECORD_SELECTION_KIND, SAMPLES_QUEUE
from reef.core.work.scenario import DELETE_KIND, DELETES_QUEUE
from reef.core.work.training import CHECK_PREFIX, CHECKS_QUEUE, JOB_PREFIX, JOBS_QUEUE
from reef.core.work.training_requests import REQUEST_KIND_PREFIX, TRAINING_REQUESTS_QUEUE
from reef.protocol.base import JsonValue, require_text


@dataclass(frozen=True)
class Resource:
    """One collection in the versioned Data API.

    Values: ``path`` is its literal path below /internal/v1. ``id_field`` uniquely identifies the
    resource type in a mixed response. ``input_field`` holds its typed input in a read or claim.
    ``operations`` maps public operation names to stored kinds. For an open family, ``prefix``
    instead precedes each nonempty operation name and ``selector`` names the field that selects it.
    """

    path: str
    id_field: str
    input_field: str
    operations: Mapping[str, str]
    prefix: str = ""
    selector: str = "operation"

    @property
    def filter_field(self) -> str:
        """The plural form of the selector used in a claim."""
        return self.selector + "s"

    def kind(self, operation: str) -> str:
        """Resolve a public operation within this resource only."""
        require_text(operation, self.selector)
        if self.prefix:
            return self.prefix + operation
        if operation not in self.operations:
            raise ValueError(f"unsupported operation for {self.path}")
        return self.operations[operation]

    def operation(self, kind: str) -> str:
        """Resolve a stored kind, rejecting a kind belonging to another resource."""
        if self.prefix and kind.startswith(self.prefix):
            return require_text(kind[len(self.prefix) :], self.selector)
        for operation, stored in self.operations.items():
            if kind == stored:
                return operation
        raise ValueError(f"unknown work kind for {self.path}")

    def submission(
        self,
        kind: str,
        scenario: str,
        payload: Mapping[str, JsonValue],
        *,
        item_id: str | None,
        serial_key: str | None,
        available_at: float | None,
        max_attempts: int,
    ) -> dict[str, JsonValue]:
        """Build a flat request from the domain message and the producer's scheduling constraints."""
        operation = self.operation(kind)
        body = dict(payload)
        if body.keys() & {self.id_field, "ordering_key", "available_at", "max_attempts"}:
            raise ValueError("message contains reserved resource fields")
        # An export's optional scenario filter is independent of the transfer's data owner.
        scope = "owner" if kind in OWNER_SCOPED_KINDS else "scenario"
        if body.get(scope, scenario) != scenario:
            raise ValueError(f"message and resource {scope} disagree")
        body[scope] = scenario
        if self.prefix or len(self.operations) > 1:
            if body.get(self.selector, operation) != operation:
                raise ValueError(f"message and resource {self.selector} disagree")
            body[self.selector] = operation
        if item_id is not None:
            body[self.id_field] = item_id
        if serial_key is not None:
            body["ordering_key"] = serial_key
        if available_at is not None:
            body["available_at"] = (
                datetime.fromtimestamp(available_at, UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
            )
        body["max_attempts"] = max_attempts
        return body


RESOURCES = {
    JOBS_QUEUE: Resource("/training/jobs", "job_id", "job", {}, JOB_PREFIX, "backend"),
    CHECKS_QUEUE: Resource("/training/checks", "check_id", "check", {}, CHECK_PREFIX, "backend"),
    TRAINING_REQUESTS_QUEUE: Resource(
        "/training/requests", "request_id", "request", {}, REQUEST_KIND_PREFIX, "scenario"
    ),
    EVALUATIONS_QUEUE: Resource(
        "/evaluations",
        "rollout_id",
        "rollout",
        {"rollout": EVALUATION_ROLLOUT_KIND, "template": TASK_TEMPLATE_KIND},
    ),
    SAMPLES_QUEUE: Resource(
        "/samples/generations",
        "generation_id",
        "generation",
        {kind: kind for kind in (RECORD_SELECTION_KIND, MAKE_SAMPLES_KIND, GENERATE_TASKS_KIND)},
    ),
    SERVING_QUEUE: Resource(
        "/serving/requests",
        "serving_request_id",
        "configuration",
        {"serve": SERVING_KIND, "stop": STOP_SERVING_KIND, "candidate": SERVE_ARTIFACT_KIND},
    ),
    INFERENCE_OWNER_QUEUE: Resource("/serving/owners", "owner_id", "ownership", {"acquire": INFERENCE_OWNER_QUEUE}),
    DATA_QUEUE: Resource(
        "/data/transfers",
        "transfer_id",
        "transfer",
        {"import": DATA_IMPORT_KIND, "export": DATA_EXPORT_KIND, "copy_artifacts": ARTIFACT_COPY_KIND},
    ),
    DATA_SYNC_QUEUE: Resource("/data/syncs", "sync_id", "sync", {"sync": DATA_SYNC_KIND}),
    HARNESS_SYNC_QUEUE: Resource("/harness/imports", "import_id", "harness", {"import": HARNESS_SYNC_KIND}),
    RECIPE_COMMANDS: Resource(INTERNAL_COMMANDS_PATH, "command_id", "request", {"command": RECIPE_COMMAND.kind}),
    DELETES_QUEUE: Resource("/scenarios/deletions", "deletion_id", "deletion", {"delete": DELETE_KIND}),
}


WORKER_ACTIONS = ("claims", "start", "heartbeat", "progress", "complete", "fail", "release", "logs")
PRODUCER_ACTIONS = ("cancel", "retry", "failure-annotation", "metadata")
SERVING_ACTIONS = ("request", "current-request", "publish", "complete-stop", "recover")
ROOT = "/internal/v1"
RESOURCE_READS = ("read", "read-logs", "read-progress", "read-results")


READS = ("read-batch", "changes", "search", "counts", "prefix-state-counts", "page")


def operations() -> Iterator[tuple[Route, str, str]]:
    """Yield each internal route with its collection name and dispatch action."""
    for name, resource in RESOURCES.items():
        collection = resource.path
        item = collection + "/{" + resource.id_field + "}"
        yield Route("POST", ROOT + collection), name, "submit"
        yield Route("POST", ROOT + collection + "/claim"), name, "claims"
        yield Route("GET", ROOT + item), name, "read"
        for suffix in ("logs", "progress", "results"):
            path = collection + "/{evaluation_id}" if name == EVALUATIONS_QUEUE and suffix == "results" else item
            yield Route("GET", ROOT + path + "/" + suffix), name, "read-" + suffix
        for action in (*READS, "cancel-batch"):
            yield Route("POST", ROOT + collection + "/" + action), name, action
        for action in (*WORKER_ACTIONS[1:], *PRODUCER_ACTIONS):
            yield Route("POST", ROOT + item + "/" + action), name, action
    for action in ("retention", "requeue-expired"):
        yield Route("POST", ROOT + "/maintenance/" + action), "maintenance", action
    for action in SERVING_ACTIONS:
        yield Route("POST", ROOT + "/serving/" + action), "serving", action
    yield Route("POST", ROOT + "/records"), "records", "append"
    yield Route("POST", ROOT + "/records/batch"), "records", "append-batch"
    yield Route("GET", ROOT + "/records"), "records", "list"
    yield Route("GET", ROOT + "/records/{record_id}"), "records", "read"


DATA_ROUTES = tuple(operations())
check_routes(route for route, _, _ in DATA_ROUTES)

DATA_PATHS = MappingProxyType({(name, action): route.path.removeprefix(ROOT) for route, name, action in DATA_ROUTES})
if len(DATA_PATHS) != len(DATA_ROUTES):
    raise ValueError("duplicate Data resource action")


def data_path(name: str, action: str, encoded_id: str | None = None) -> str:
    """Return the client path below the Data API root. Item actions require one escaped identifier."""
    path = DATA_PATHS.get((name, action))
    if path is None:
        raise ValueError(f"unknown Data operation {name}/{action}")
    if "{" not in path:
        if encoded_id is not None:
            raise ValueError("collection operations have no item identifier")
        return path
    if not encoded_id or "/" in encoded_id or encoded_id in (".", ".."):
        raise ValueError("an item operation needs an escaped identifier")
    start = path.index("{")
    return path[:start] + encoded_id + path[path.index("}") + 1 :]


def check_resources(resources: Mapping[str, Resource]) -> None:
    """Require one REST collection per queue and a reversible operation for every kind."""
    if resources.keys() != CONTRACTS.keys():
        raise ValueError("Data collections must cover exactly the registered queues")
    identifiers: set[str] = set()
    for name, resource in resources.items():
        if resource.id_field in identifiers:
            raise ValueError(f"duplicate resource identifier {resource.id_field}")
        identifiers.add(resource.id_field)
        kinds = CONTRACTS[name].kinds
        if resource.prefix:
            if resource.operations or len(kinds) != 1 or kinds[0].prefix != resource.prefix:
                raise ValueError(f"wrong operation family for {name}")
        elif len(resource.operations) != len(kinds) or set(resource.operations.values()) != {k.kind for k in kinds}:
            raise ValueError(f"wrong operations for {name}")


check_resources(RESOURCES)


def data_access(role: str, name: str, action: str, body: Mapping[str, JsonValue]) -> bool:
    """Whether the authenticated service role may request this Data operation.

    Data validates the deployment and credentials. Writes can also depend on
    the stored item, current attempt, lease and revision inside the transaction.
    """
    if (name, action) not in DATA_PATHS:
        return False
    if name == "records":
        return role == "control"
    if name == "maintenance":
        return action == "requeue-expired" or role == "control"
    if action in SERVING_ACTIONS:
        return (
            action == "current-request"
            or (action == "request" and role == "control")
            or (action in ("publish", "complete-stop", "recover") and role == "inference")
        )
    if name == RECIPE_COMMANDS and action == "submit":
        # Only the public scenario route checks the snapshot and assigns the ordering key.
        return False
    contract = CONTRACTS[name]
    if action in (*READS, *RESOURCE_READS):
        return role in ("control", *contract.producers, *contract.consumers) or name == DELETES_QUEUE
    if action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
        if role not in contract.consumers:
            return False
        if name == SAMPLES_QUEUE and action == "claims":
            return all(
                (kind == RECORD_SELECTION_KIND) == (role == "control") for kind in read_texts(body, "operations")
            )
        return True
    return (
        (action == "submit" and role in contract.producers)
        or (action == "metadata" and role == "evaluation" and name == EVALUATIONS_QUEUE)
        or (action == "cancel" and role == "evaluation" and name == SERVING_QUEUE)
        or (action in ("cancel", "retry") and role == "control" and name == SERVING_QUEUE)
        or (role == "control" and role in contract.producers and name != SERVING_QUEUE)
        or (role == "samples" and action == "metadata" and name == SAMPLES_QUEUE)
    )
