"""Round lifecycle, metrics, status, and job-end handling for ``GeneratedTaskStage``."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from reef.execution.jobs import Failed
from reef.protocol.records import AgentRecord
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobOutcome
from reef.samples.generated_tasks.generation import (
    DELIVERY_RECEIPT,
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
    LaterGenerations,
    completed_source_record_ids,
    ended_generations,
    generation_receipt,
    newest_incomplete_generation,
    next_generation,
    task_counts,
)
from reef.samples.generated_tasks.results import TaskRolloutResult, rollout_results
from reef.samples.generated_tasks.settings import RoundResult, SourceSession, TaskGenerationRound
from reef.samples.generated_tasks.training import TaskItem, TaskToStore, sample_name
from reef.samples.reports import ReportStage
from reef.storage.data.tasks import TaskStoreError, TaskStoreReads
from reef.storage.scenario.samples import SampleListing

logger = logging.getLogger(__name__)


class _GeneratedTaskStageRoundsBase(ReportStage):
    """Host attributes and hooks required by ``GeneratedTaskStageRoundsMixin``."""

    completed_rounds: int
    ended_generations: dict[int, str]
    ended_rounds: list[RoundResult]
    generation_in_flight: int | None
    generations: LaterGenerations | None
    generator_name: str | None
    has_incomplete_generation: bool
    last_error: str
    made: list[TaskSample]
    next_round: int
    published_to_store: list[TaskToStore]
    results_to_save: list[TaskRolloutResult]
    retry_after: float | None
    rounds: int
    rounds_stopped: bool
    running_round: TaskGenerationRound | None
    sample_listing: SampleListing | None
    samples_to_remove: list[str]
    scenario: str
    started: bool
    task_store: TaskStoreReads | None
    task_training: Any
    trainer: str
    unfinished: set[str]
    waiting_job_ends: list[JobOutcome]
    waiting_sources: list[SourceSession]

    def session_calls(self, record_ids: Sequence[str]) -> dict[str, AgentRecord] | None:
        raise NotImplementedError

    def start(self) -> bool:
        raise NotImplementedError

    def task_items(self) -> dict[str, tuple[TaskItem, ...]]:
        raise NotImplementedError

    def task_job_ended(self, *, finished: bool) -> None:
        raise NotImplementedError


class GeneratedTaskStageRoundsMixin(_GeneratedTaskStageRoundsBase):
    """Round scheduling, completion, metrics, status, and shutdown for ``GeneratedTaskStage``."""

    def stop_rounds(self) -> None:
        """No round runs again, so no session waits for one."""
        self.rounds_stopped = True
        self.waiting_sources = []

    def releasable_record_ids(self) -> frozenset[str]:
        held = {record_id for source in self.waiting_sources for record_id in source.record_ids()}
        if self.running_round is not None:
            held |= self.running_round.record_ids()
        return super().releasable_record_ids() - held

    def background_jobs_running(self) -> bool:
        """Return True while a round runs: its end can start the next round without a new record."""
        return self.running_round is not None or super().background_jobs_running()

    def next_due(self) -> float | None:
        """The time at which a round may try an incomplete generation again, while no round runs; else None."""
        if self.rounds_stopped or self.running_round is not None:
            return None
        return self.retry_after

    def made_samples(self) -> tuple[tuple[str, TaskSample], ...]:
        """The samples of published train tasks that the pipeline has not stored, each named by ``sample_name``:
        ``generated-tasks/<task name>``, or ``generated-tasks/<task name>@<k>`` for use ``k`` of a training pool.
        """
        made, self.made = self.made, []
        return tuple((sample_name(task), task) for task in made)

    def unfinished_task_count(self) -> int:
        """The number of published train tasks without a result: each waits for a job, or for its job's end. A stage
        that has not started tries to start first (``start``)."""
        if not self.started:
            self.start()
        return len(self.unfinished)

    def start_round(self, generation_round: TaskGenerationRound) -> bool:
        """Submit the round's generation (``generations``).

        The generator gets the records of the round's sessions that no complete generation used, in the order of
        ``session_records``. The round reads only those calls (``session_calls``), and leaves out a session whose
        calls are no longer stored. A round with none of them, such as a round of sessions that a complete generation
        already used, ends at once and makes nothing new. A ``GenerationRequests`` that refuses the round is closed,
        so no round runs again: the result is False.

        A round that finishes an incomplete generation always runs it, under its number. It reads no call when the
        generation's candidates are saved, and otherwise gives the generator the records of the generation's saved
        sources that its sessions still hold, in the saved order.
        """
        if self.task_store is None:
            raise RuntimeError("a round needs the task storage of a scenario session")
        incomplete = generation_round.incomplete_generation
        found: dict[str, AgentRecord] = {}
        if incomplete is None or incomplete.candidates is None:
            completed = completed_source_record_ids(self.task_store)
            for source in generation_round.sources:
                calls = self.session_calls(
                    [call for call in source.calls if call not in completed and call not in found]
                )
                if calls is None:
                    continue
                found.update(calls)
                if source.report.agent_record_id not in completed:
                    found.setdefault(source.report.agent_record_id, source.report)
        if incomplete is None:
            remaining = tuple(found.values())
            # A restart replays sessions that a complete generation already used: their tasks are saved, and the
            # round reads none of their calls. Sessions whose calls retention deleted give the generator nothing
            # either.
            if generation_round.sources and not remaining:
                self.ended_rounds.append(RoundResult(counts=False))
                return True
            generation = next_generation(self.task_store)
        else:
            remaining = tuple(found[record_id] for record_id in incomplete.source_record_ids if record_id in found)
            generation = incomplete.generation
        job = GenerationJob(receipt=generation_receipt(generation), generation=generation, source_records=remaining)
        if self.generations is None or not self.generations.submit(job):
            self.last_error = "the generation jobs are closed; no further round runs"
            return False
        self.generation_in_flight = generation
        return True

    def finished_rounds(self) -> tuple[RoundResult, ...]:
        """Return each round that ended since the last call."""
        finished, self.ended_rounds = list(self.ended_rounds), []
        if self.generations is None:
            return tuple(finished)
        for outcome in self.generations.poll():
            if outcome.receipt == DELIVERY_RECEIPT:
                self.last_error = (
                    outcome.error if isinstance(outcome, DeliveryOutcome) else "the delivery did not finish"
                )
                continue
            self.generation_in_flight = None
            if self.task_store is not None:
                self.has_incomplete_generation = newest_incomplete_generation(self.task_store) is not None
                self.ended_generations = ended_generations(self.task_store)
            if isinstance(outcome, Failed):
                self.last_error = f"{outcome.receipt} did not finish; see the service log"
                logger.error("generated-task %s failed on scenario %r", outcome.receipt, self.scenario)
                # The job did not run, so no attempt of the generation failed: the round does not count.
                finished.append(RoundResult(counts=False, retry=True))
                continue
            if not isinstance(outcome, GenerationOutcome):
                raise TypeError("the generation jobs must hand back a GenerationOutcome")
            self.last_error = outcome.error
            logger.info(
                "generated-task generation %d on scenario %r: %d train tasks",
                outcome.generation,
                self.scenario,
                len(outcome.tasks),
            )
            finished.append(RoundResult(made_train_tasks=bool(outcome.tasks), retry=not outcome.is_complete))
            self.made.extend(outcome.tasks)
            self.unfinished.update(task.metadata["task"]["name"] for task in outcome.tasks)
            if outcome.tasks:
                self.task_training.tasks_published()
        return tuple(finished)

    def close(self) -> None:
        if self.generations is not None:
            self.generations.close()

    def operational_metrics(self) -> Mapping[str, float | int]:
        return {
            **super().operational_metrics(),
            "waiting_source_sessions": len(self.waiting_sources),
            "generation_in_flight": 0 if self.generation_in_flight is None else 1,
        }

    def status(self) -> Mapping[str, Any]:
        """The stage's status. A stage that has not started tries to start first (``start``), so the status shows
        what the store holds; a start that fails shows its error in ``task_generation.last_error``."""
        if not self.started:
            self.start()
        store = self.task_store
        counts: dict[str, int] = {}
        if store is not None:
            try:
                trained = frozenset(
                    name
                    for name, samples in self.task_items().items()
                    if any(sample.train_count(self.trainer) > 0 for sample in samples)
                )
                counts = task_counts(store, trained)
            except TaskStoreError as exc:
                logger.warning("scenario %r: the status cannot read the task store: %s", self.scenario, exc)
        return {
            **super().status(),
            "task_store": counts,
            "task_generation": {
                "generator": self.generator_name,
                "in_flight": self.generation_in_flight,
                "next": self.next_round,
                "completed": self.completed_rounds,
                "of": self.rounds,
                "last_error": self.last_error,
                "ended": self.ended_generations,
            },
            **self.task_training.status(),
        }

    def job_ended(self, outcome: JobOutcome) -> None:
        """End the job of ``outcome`` (``end_job``). While the stage cannot read its task store, the end waits, and
        the next ``advance`` that reads the store ends it."""
        if not self.started and not self.start():
            self.waiting_job_ends.append(outcome)
            return
        try:
            self.end_job(outcome)
        except TaskStoreError as exc:
            self.started = False
            self.last_error = f"the stage cannot read its task store: {exc}"
            logger.warning("scenario %r: %s", self.scenario, self.last_error)
            self.waiting_job_ends.append(outcome)

    def end_job(self, outcome: JobOutcome) -> None:
        """Give a result for each task of the uses that the end ends (``TaskTraining.ended_uses``) and that has none:
        its rewards in the job's ``rollout_rewards``, or why no rollout ran (``take_task_results``). Then name the
        samples that the ``TaskTraining`` gives next (``reuse_tasks``, ``take_published_tasks``), drop the samples of
        the tasks that it withdrew, and name their stored samples that no job trained (``take_removed_samples``).

        A second call for the same end saves nothing new. Then the stage sends the finished generations' results to
        the generator.
        """
        rewards = outcome.metrics.get("rollout_rewards", {})
        if not isinstance(rewards, Mapping):
            raise TypeError("a task job's rollout_rewards metric must map task names to rewards")
        error = outcome.error or "no rollout of the task ran"
        store = self.task_store
        if store is not None and self.sample_listing is not None:
            items = self.task_items()
            uses = self.task_training.ended_uses(outcome.job_id, rewards, items, self.trainer)
            saved = rollout_results(store)
            for use in uses:
                if use.task_name in saved:
                    continue
                if use.rewards:
                    self.results_to_save.append(TaskRolloutResult(use.task_name, use.rewards))
                else:
                    self.results_to_save.append(
                        TaskRolloutResult(use.task_name, error=error, infrastructure_failure=True)
                    )
                self.unfinished.discard(use.task_name)
            following = self.task_training.reuse_tasks(uses, items, self.trainer)
            # A sample that an earlier end made and the pipeline has not stored yet waits too.
            self.made = [task for task in self.made if task.metadata["task"]["name"] not in following.withdrawn]
            self.published_to_store = [
                task for task in self.published_to_store if task.task.name not in following.withdrawn
            ]
            self.published_to_store.extend(following.tasks)
            self.samples_to_remove.extend(following.removed)
        self.task_job_ended(finished=outcome.event == "finished")
        self.deliver_later()

    def deliver_later(self) -> None:
        """Send the generator the results that it has not received, after the jobs before it (``generations``).
        Control saves the results that the stage gave before it runs the delivery."""
        if self.generations is not None:
            self.generations.submit(DeliveryJob(receipt=DELIVERY_RECEIPT))
