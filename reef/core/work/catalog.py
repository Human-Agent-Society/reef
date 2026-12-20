"""The work queues shared by Reef services, in the order used by the services reference.

Each domain declares its own messages and queue objects. Data uses the same
objects by name for dispatch and the ordered tuple for documentation.
"""

from collections.abc import Mapping
from types import MappingProxyType

from reef.core.work.commands import RECIPE_COMMAND_CONTRACT
from reef.core.work.data import DATA_CONTRACT, DATA_SYNC_CONTRACT
from reef.core.work.evaluation import EVALUATIONS_CONTRACT
from reef.core.work.harness import HARNESS_SYNC_CONTRACT
from reef.core.work.inference import INFERENCE_OWNER_CONTRACT, SERVING_CONTRACT
from reef.core.work.queue import QueueContract
from reef.core.work.samples import SAMPLES_CONTRACT
from reef.core.work.scenario import SCENARIO_DELETES_CONTRACT
from reef.core.work.training import CHECKS_CONTRACT, JOBS_CONTRACT
from reef.core.work.training_requests import TRAINING_REQUESTS_CONTRACT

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
