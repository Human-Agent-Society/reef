"""Training requests from admission through the commit that consumes them.

Control resolves public selectors to sample IDs before enqueueing. The queue item
carries the request ID and orders work within one scenario. Public summaries
report counts without disclosing the stored sample IDs or their positions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Self

from reef.core.messages import EmptyMessage, Message
from reef.core.training_request import TrainingRequest, source_fields, utc_time
from reef.core.work.queue import NewWork, QueueContract, WorkItem, WorkKind
from reef.protocol.base import JsonValue, MessageError

TRAINING_REQUESTS_QUEUE = "training_requests"
REQUEST_KIND_PREFIX = "training_request:"
#: The ``WorkItem.metadata`` key that holds what the failed step of a request said.
REQUEST_FAILURE_KEY = "failure"
#: The failure of a request that a client cancelled (``ScenarioTrainingRequests.cancel``).
REQUEST_CANCELLED_ERROR = "cancelled by request"


def training_request_kind(scenario: str) -> str:
    """The work-item kind of the requests of ``scenario``."""
    return REQUEST_KIND_PREFIX + scenario


@dataclass(frozen=True)
class RequestConsumed(Message):
    """The result of a ``training_requests`` item whose request a training commit consumed.

    JSON keys:

    - ``consumed`` (boolean): always true. No code reads it; the item's state ``finished`` says the same.

    Purpose: control's ``ScenarioTrainingRequests.settle`` stores it when it finishes the item of a consumed request;
    no code reads it.
    """

    def to_json(self) -> dict[str, JsonValue]:
        return {"consumed": True}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if value.get("consumed") is not True:
            raise MessageError("consumed must be true")
        return cls()


#: The one kind of item of the training request queue: a request of one scenario.
TRAINING_REQUEST_KIND_CONTRACT = WorkKind(
    REQUEST_KIND_PREFIX + "{scenario}",
    "Train once on what the person asked for; the item ID is the request ID, and the item waits until a training "
    "commit consumes the request.",
    TrainingRequest,
    RequestConsumed,
    EmptyMessage,
)

#: The training request queue: control files each ``POST /reef/train`` request and gives it to the trainers.
TRAINING_REQUESTS_CONTRACT = QueueContract(
    TRAINING_REQUESTS_QUEUE,
    "The training requests that wait for a commit, in the order they came. The serial key is the scenario, with "
    "``/<component>`` for a request that names its component.",
    producers=("control",),
    consumers=("control",),
    kinds=(TRAINING_REQUEST_KIND_CONTRACT,),
    metadata={
        REQUEST_FAILURE_KEY: "A string: what the failed step of the request said, or REQUEST_CANCELLED_ERROR when a "
        "client cancelled it. Control writes it; the trainers then consume the request with a skip row and no job, "
        "and a job of the request that control submits later is cancelled.",
    },
)


def request_work(scenario: str, request: TrainingRequest) -> NewWork:
    """The work of ``request``: its kind names the scenario, and its serial key the requests that settle in order.

    The requests of one component settle in the order they came, apart from those of another component. The serial key
    is ``<scenario>/<component>``, or the scenario for a request that names no component. A scenario name has no ``/``.
    """
    serial_key = scenario if request.component is None else f"{scenario}/{request.component}"
    return TRAINING_REQUEST_KIND_CONTRACT.new_work(
        TRAINING_REQUESTS_QUEUE, request.id, scenario, training_request_kind(scenario), request, serial_key=serial_key
    )


def request_of(item: WorkItem) -> TrainingRequest:
    """The training request of the queue item ``item``, with the item ID as its ID.

    Raises:
        MessageError: ``item`` is not a training request item, or its payload is not a valid request.
    """
    return replace(TRAINING_REQUEST_KIND_CONTRACT.payload_of(item), id=item.id)


def request_failure(item: WorkItem) -> str | None:
    """What the failed step of the request ``item`` said (``metadata["failure"]``), or None while no step failed."""
    if REQUEST_FAILURE_KEY not in item.metadata:
        return None
    return str(item.metadata[REQUEST_FAILURE_KEY])


@dataclass(frozen=True)
class RequestCancel:
    """The result of one cancel of a training request.

    Values: ``queued`` is whether no commit had consumed the request, so the cancel made it fail and it trains no
    job. ``job`` is the newest training job of the request after the cancel, as ``job_json`` gives it, or None for a
    request with no job.
    Purpose: ``DispatcherRecords.cancel_request`` makes it, and the cancel route answers with it.
    """

    queued: bool
    job: dict[str, JsonValue] | None

    def to_json(self, scenario: str, request_id: str) -> dict[str, JsonValue]:
        """Include the request identity and the latest job, if the request started one."""
        return {"scenario": scenario, "request_id": request_id, "queued": self.queued, "job": self.job}


def request_json(item: WorkItem) -> dict[str, JsonValue]:
    """The training request of the ``training_requests`` item ``item`` as ``GET /reef/scenarios/{scenario}/requests``
    lists it.

    JSON keys:

    - ``id``: the request's ID, which the ``request.id`` of its job repeats.
    - ``text``: what the person asked.
    - ``sources``: the selectors and counts at admission, when known.
    - ``sample_count``: the number of samples that the request names, 0 or more.
    - ``parameters``: the JSON object that the request gave, ``{}`` when it gave none, without the backend's defaults.
      The ``request.parameters`` of its job repeats it.
    - ``train_from``: the artifact that the job starts from, or None.
    - ``created_at``: the ISO 8601 UTC time at which control stored the request.
    - ``state``: ``queued`` while no commit consumed the request and its step did not fail; ``failed`` when its step
      failed or a person cancelled it, before or after a commit consumed it; ``consumed`` when a commit consumed it
      otherwise, so its job is in the scenario's jobs.
    - ``error``: what the failed step said, ``REQUEST_CANCELLED_ERROR`` for a cancelled request; None unless
      ``state`` is ``failed``.
    """
    request = request_of(item)
    failure = request_failure(item)
    return {
        "id": request.id,
        "text": request.text,
        "sample_count": len(request.samples),
        **source_fields(request.source_counts),
        "parameters": dict(request.parameters),
        "train_from": request.train_from,
        "created_at": utc_time(item.created_at),
        "state": "failed" if failure is not None else "consumed" if item.final else "queued",
        "error": failure,
    }
