"""Control's record selections: each runs one step of a trainer of a loaded scenario.

``LocalSampleProducers`` runs the step of a trainer with control's loaded scenario: the trainer's stage reads the new
records, forms record sets, and takes in their samples, which the samples service makes when it runs in another
process (``reef.samples.service.QueuedSampleSets``). Then it wakes the trainer's worker, which builds the next job
from the sample store.
"""

from __future__ import annotations

from reef.control.recipe.channel import RecipeHostError
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.trainers.procedure import StaleProcedureError
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.work.samples import ProducedSamples
from reef.execution.workers import ItemFailedError
from reef.samples.service import SampleProducers, Selection
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR


class UndeletedSelection(Selection):
    """``selection`` of a trainer of ``scenario``, whose check before each write also checks that a delete did not
    mark the scenario (``ScenarioRegistry.was_deleted``).

    Values: ``selection`` is the attempt that runs; ``registry`` reads the mark; ``scenario`` is the selection's
    scenario. ``task_id`` is the task ID of ``selection``.

    Purpose: ``LocalSampleProducers`` gives it to the trainer, so a selection that runs past a delete's mark writes
    nothing after it: ``check_lease`` raises ``ItemFailedError`` with ``SCENARIO_DELETED_ERROR``, and the item fails
    for good. A write that passed its check before the mark lands before control archives the storage, because
    control's cleanup waits for its ``delete`` selection, which runs after this one.
    """

    def __init__(self, selection: Selection, registry: ScenarioRegistry, scenario: str) -> None:
        super().__init__(selection.task_id)
        self.selection = selection
        self.registry = registry
        self.scenario = scenario

    def progress(self, records_read: int, samples_created: int) -> None:
        self.selection.progress(records_read, samples_created)

    def check_lease(self) -> None:
        self.selection.check_lease()
        if self.registry.was_deleted(self.scenario):
            raise ItemFailedError(SCENARIO_DELETED_ERROR)

    def requested_by(self, trigger: str) -> bool:
        return self.selection.requested_by(trigger)


class LocalSampleProducers(SampleProducers):
    """Runs the steps of the trainers of the scenarios that ``registry`` holds loaded in this control process.

    Values: ``registry`` holds the scenarios; ``local_workers`` runs the trainers' workers, which it wakes after a step
    stores samples.

    Purpose: the dispatcher of a control process gives it to its samples worker.
    """

    def __init__(self, registry: ScenarioRegistry, local_workers: LocalTrainingWorkers) -> None:
        self.registry = registry
        self.local_workers = local_workers

    def produce(self, scenario: str, component: str, selection: Selection) -> ProducedSamples:
        current = self.registry.get_loaded(scenario)
        if current is None:
            # Control asks again when the scenario loads; a scenario that does not exist has no samples.
            return ProducedSamples(changed=False, background=False)
        produced = ProducedSamples(changed=False, background=False)
        for component_trainer in current.trainers:
            if component_trainer.component == component and component_trainer.trainer.trains:
                try:
                    produced = current.produce_samples(
                        component, UndeletedSelection(selection, self.registry, scenario)
                    )
                except StaleProcedureError as exc:
                    if self.registry.was_deleted(scenario):
                        raise ItemFailedError(SCENARIO_DELETED_ERROR) from None
                    if exc.samples_created > 0 or exc.judged:
                        replacement = self.registry.get_loaded(scenario)
                        if replacement is not None:
                            self.local_workers.wake(replacement)
                        return ProducedSamples(
                            changed=True,
                            background=False,
                            samples_created=exc.samples_created,
                        )
                    return ProducedSamples(changed=False, background=False)
                except Exception as error:
                    # The next selection must restore a failed host or an uncertain commit from storage.
                    if isinstance(error, RecipeHostError) or component_trainer.trainer.pipeline.decisions.needs_reload:
                        self.local_workers.reload_after_local_failure(current)
                    raise
        # Only new input gives the trainer's worker something to build; a selection that brought none leaves it.
        if produced.changed:
            self.local_workers.wake(current)
        return produced


__all__ = ["LocalSampleProducers"]
