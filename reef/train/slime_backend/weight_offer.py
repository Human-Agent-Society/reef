"""A Slime job's offer of the weights that its workers hold, for the NCCL weight push (``reef.core.weight_push``).

With ``inference.nccl-weight-push``, a job's driver runs a ``JobWeightOffer`` from the start of the job. After the
job's last checkpoint, the driver names that checkpoint's export in the offer (``offer_held_weights``) before it
writes the job's result, which lets the component publish the checkpoint. It then waits up to ``WEIGHT_OFFER_WAIT_S``
for an inference component to ask for it (``serve_weight_offer``). The driver itself runs the push, on its workers;
the offer only passes the request and its result. The offer ends with the driver, after the first push or the
wait.
"""

from __future__ import annotations

import itertools
import queue
import signal
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

import ray
from ray.actor import ActorHandle

from reef.core.weight_push import WEIGHT_OFFER_NAMESPACE, WeightOffer
from reef.train.slime_backend.component import SlimeJobRunner

#: Seconds that a driver waits after its job's last checkpoint for a push of that checkpoint's weights.
WEIGHT_OFFER_WAIT_S = 180.0
#: Seconds between two looks of a waiting driver for a push.
OFFER_POLL_S = 5.0


@dataclass
class PushRequest:
    """One push that an inference component asked for, until the driver ends it.

    Values: ``engines``, ``engine_gpu_counts`` and ``runtime_load_id`` are the arguments of ``WeightOffer.push``. ``done`` is set when the driver ended the push, with ``error`` None for a push that
    succeeded and the failure's text otherwise. Purpose: ``JobWeightOffer`` keeps one for each push call.
    """

    engines: list[object]
    engine_gpu_counts: list[int]
    runtime_load_id: str
    done: threading.Event = field(default_factory=threading.Event)
    error: str | None = None


class JobWeightOffer(WeightOffer):
    """A job driver's ``WeightOffer``: a threaded Ray actor that passes each push to the driver.

    Values: ``export`` is the absolute path of the export that the driver names, or the empty string before it
    names one. ``requests`` maps the ID of each push that the driver has not ended to its ``PushRequest``, and
    ``waiting`` holds the IDs that the driver has not taken yet, in order. Purpose: the driver makes it
    (``start_weight_offer``), names the export (``hold``), takes each push (``next_push``) and ends it
    (``finish``); an inference component's SGLang worker calls ``export_directory`` and ``push``.
    """

    def __init__(self) -> None:
        self.export = ""
        self.requests: dict[int, PushRequest] = {}
        self.waiting: queue.Queue[int] = queue.Queue()
        self.request_ids = itertools.count(1)
        self.lock = threading.Lock()

    def export_directory(self) -> str:
        return self.export

    def hold(self, export: str) -> None:
        """Name ``export``, the absolute path of the export whose weights the workers now hold."""
        self.export = export

    def push(self, engines: Sequence[object], engine_gpu_counts: Sequence[int], runtime_load_id: str) -> None:
        request = PushRequest(list(engines), list(engine_gpu_counts), runtime_load_id)
        with self.lock:
            request_id = next(self.request_ids)
            self.requests[request_id] = request
        self.waiting.put(request_id)
        request.done.wait()
        if request.error is not None:
            raise RuntimeError(f"the training job did not push its weights: {request.error}")

    def next_push(self, timeout_s: float) -> tuple[int, list[object], list[int], str] | None:
        """The ID and the arguments of the next push to run, or None when none comes within ``timeout_s``."""
        try:
            request_id = self.waiting.get(timeout=timeout_s)
        except queue.Empty:
            return None
        request = self.requests[request_id]
        return request_id, request.engines, request.engine_gpu_counts, request.runtime_load_id

    def finish(self, request_id: int, error: str | None) -> None:
        """End the push ``request_id``: it succeeded when ``error`` is None, else it failed with ``error``."""
        with self.lock:
            request = self.requests.pop(request_id)
        request.error = error
        request.done.set()


def start_weight_offer(job_id: str) -> ActorHandle:
    """Start the weight offer of a driver of ``job_id``, a named Ray actor that ends with the driver.

    Return its Ray handle. The actor starts now, before the job trains, so that it runs when the job's last
    checkpoint is published. Its name is the job ID and a random suffix, so the offer of a driver that a restart
    replaced never blocks the next one.
    """
    name = f"{job_id}:{uuid.uuid4().hex[:8]}"
    offer = (
        ray.remote(JobWeightOffer)
        .options(name=name, namespace=WEIGHT_OFFER_NAMESPACE, max_concurrency=8, num_cpus=0)
        .remote()
    )
    ray.get(offer.export_directory.remote())
    return offer


def offer_held_weights(runner: SlimeJobRunner, offer: ActorHandle) -> bool:
    """Name the runner's ``held_export`` in ``offer``, the driver's ``JobWeightOffer``, and return whether it did.

    An inference component that activates that checkpoint then asks for a push. False, and nothing named, when the
    actor holds no saved weights (``held_export`` is None), or adapter weights, or weights that it offloads from
    the GPUs.
    """
    export = runner.held_export
    if export is None or runner.lora or runner.args.offload_train:
        return False
    ray.get(offer.hold.remote(str(export.resolve())))
    return True


def serve_weight_offer(runner: SlimeJobRunner, offer: ActorHandle, wait_s: float) -> None:
    """Run the first push that an inference component asks ``offer`` for within ``wait_s`` seconds.

    ``offer`` names the runner's export (``offer_held_weights``). The call returns after the first push, failed or
    not, or after ``wait_s``. It runs in the driver's main thread, which handles SIGTERM.
    """
    deadline = time.monotonic() + wait_s
    request = None
    while request is None and (remaining := deadline - time.monotonic()) > 0:
        request = ray.get(offer.next_push.remote(min(remaining, OFFER_POLL_S)))
    if request is None:
        return
    request_id, engines, engine_gpu_counts, runtime_load_id = request
    error = None
    # A stop in the middle of a push would leave the engines in the broadcast until NCCL's timeout, so a SIGTERM
    # waits for the push to end.
    stops: list[int] = []
    handler = signal.signal(signal.SIGTERM, lambda signum, frame: stops.append(signum))
    try:
        runner.group.push_weights(engines, engine_gpu_counts, runtime_load_id)
    except Exception as exc:
        # The job's checkpoint is already published: the inference component gets the failure and reads the
        # checkpoint's files.
        error = f"{type(exc).__name__}: {exc}"
    finally:
        signal.signal(signal.SIGTERM, handler)
    ray.get(offer.finish.remote(request_id, error))
    if stops:
        signal.raise_signal(signal.SIGTERM)
