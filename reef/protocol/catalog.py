"""The work queues shared by Reef services, in the order used by the services reference.

Each domain declares its own messages and queue objects. Data uses the same
objects by name for dispatch and the ordered tuple for documentation.
"""

from collections.abc import Mapping
from types import MappingProxyType

from reef.protocol.base import JsonValue
from reef.protocol.data import DATA_CONTRACT, DATA_SYNC_CONTRACT
from reef.protocol.evaluation.queues import EVALUATIONS_CONTRACT
from reef.protocol.harness import HARNESS_SYNC_CONTRACT
from reef.protocol.http.resources import DATA_ROUTES, RESOURCES, Resource, permitted
from reef.protocol.inference import INFERENCE_OWNER_CONTRACT, SERVING_CONTRACT
from reef.protocol.queue import QueueContract
from reef.protocol.recipe.commands import RECIPE_COMMAND_CONTRACT
from reef.protocol.samples.queues import SAMPLES_CONTRACT
from reef.protocol.scenario import SCENARIO_DELETES_CONTRACT
from reef.protocol.training.queues import CHECKS_CONTRACT, JOBS_CONTRACT
from reef.protocol.training.requests import TRAINING_REQUESTS_CONTRACT

QUEUES: tuple[QueueContract, ...] = (
    SERVING_CONTRACT,
    INFERENCE_OWNER_CONTRACT,
    SAMPLES_CONTRACT,
    TRAINING_REQUESTS_CONTRACT,
    JOBS_CONTRACT,
    CHECKS_CONTRACT,
    EVALUATIONS_CONTRACT,
    DATA_CONTRACT,
    DATA_SYNC_CONTRACT,
    RECIPE_COMMAND_CONTRACT,
    HARNESS_SYNC_CONTRACT,
    SCENARIO_DELETES_CONTRACT,
)


def queue_index(queues: tuple[QueueContract, ...]) -> Mapping[str, QueueContract]:
    """Index the declared contracts by queue name and refuse duplicate registrations."""
    index: dict[str, QueueContract] = {}
    for queue in queues:
        if queue.name in index:
            raise ValueError(f"duplicate queue {queue.name!r}")
        index[queue.name] = queue
    return MappingProxyType(index)


CONTRACTS = queue_index(QUEUES)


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
    """Look up the queue grants for a Data action before the service checks the stored item."""
    return permitted(CONTRACTS, role, name, action, body)


__all__ = ["CONTRACTS", "DATA_ROUTES", "QUEUES", "check_resources", "data_access", "queue_index"]
