"""The samples worker's step, for tests that drive trainers and scenarios without a samples worker.

In Reef, the samples service makes a trainer's samples from its new records (``TrainerData.produce_samples``); a
trainer's own cycle only reads the sample store. A test that steps a trainer or a scenario by hand stops the worker
(``without_samples_worker``) and calls ``make_samples`` before the cycle, as the samples worker would.
"""

from __future__ import annotations

from reef.control.dispatcher import Dispatcher
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer import Trainer
from reef.samples.service.worker import SamplesWorker
from reef.samples.staleness import ServedArtifacts


def make_samples(owner: Scenario | Trainer, served: ServedArtifacts | None = None) -> bool:
    """Make the samples of every new record of ``owner``'s trainers, and judge them as the samples worker does;
    return whether background work still runs. A trainer's samples are judged against ``served`` (none is stale
    without it); a scenario's against the artifacts that its commit history served."""
    if isinstance(owner, Trainer):
        return owner.data.produce_samples(served=served).background
    running = False
    for component_trainer in owner.trainers:
        running = owner.produce_samples(component_trainer.component).background or running
    return running


def without_samples_worker(dispatcher: Dispatcher) -> Dispatcher:
    """Stop the samples worker of ``dispatcher``, a dispatcher that runs control, and return the dispatcher: from now
    on only the test makes samples (``make_samples``). Call it before a scenario loads, or while no selection is due.
    """
    with dispatcher.workers.lock:
        workers = [worker for worker in dispatcher.workers.workers if isinstance(worker, SamplesWorker)]
        for worker in workers:
            dispatcher.workers.workers.remove(worker)
    for worker in workers:
        worker.stop()
    return dispatcher
