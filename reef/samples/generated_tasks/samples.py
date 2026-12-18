"""Samples: the generated-task stage, which starts each round of task generation and hands out its train tasks.

The trainer's record selection, in control, feeds ``GeneratedTaskSamples`` the records, the time (``advance``) and the
end of each job (``job_ended``). When a round is due, the stage makes a ``TaskGenerationRound`` and submits it as one
generation job through its ``GenerationRequests``: control queues it as a ``generate_tasks`` item, which the samples
service runs (``reef.samples.service.generating``), so the stage owns no thread. The job generates the tasks,
validates them, and publishes each valid task with its train/eval split in the scenario's task store
(``generation.py``).

The stage hands each train task of a complete generation to the pipeline
(``made_samples``), which saves it as a task item that the scenario uses (``stage_item_id``). The
tasks then train like any other sample: ``GeneratedTaskJobData`` (``reef.train.jobs.generated_tasks``) makes
one task job of the next job's tasks, and the commit that submits the job counts them trained. The training
component rolls the tasks out on its own sampler and trains on their rollouts; Reef runs no rollout of them. When
the job's end commits, the stage saves the result of each task of that job, and of an earlier job that a new training start
cancelled, that has none, from the job's metrics; a task of a later job gets its result at that job's end. When
every train task of a generation has a result, the next job sends the generation's results to the generator.

A train task waits until a committed job trains it, and is unfinished until it has a result. The first round
starts when the pipeline first looks for job data. The next round starts after ``jobs_per_round`` task jobs
ended since the previous round started, and only while fewer than ``refill_tasks`` train tasks wait; with
``jobs_per_round`` 0 it starts when the previous round ends, so generation runs ahead of training. A round
that made no train task, a failed task job, and no unfinished task are followed at once. A restart continues from
the task store and the scenario's items: the scenario still uses the train tasks that did not train, and a later job takes
them again.

With ``pool_capacity`` above 0 (``GeneratedTaskSettings``), each train task trains again: when its job ends, the stage
makes the task's sample of the next use, which waits after the samples that wait already. Rounds then start only
while fewer train tasks than ``pool_capacity`` are active. Every ``review_interval`` jobs, a review retires the tasks
whose recent rewards are outside the band or do not spread (:mod:`reef.samples.generated_tasks.pool`), and the
scenario stops using the sample of a retired task that waits. The task store and the scenario's items hold the pool,
so a restart continues it.

The stage trains on no report. It holds the reports that are source sessions for the rounds, and releases the
others, such as a generator's own reports.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

from reef.core import AgentRecord, RequestType
from reef.core.config import config_option
from reef.core.job_data import JobOutcome, TaskSample
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.core.trajectory.index import RecordLink
from reef.execution.jobs import Failed
from reef.samples import ReportContext, ReportGrouping, ReportSamples, ReportStage, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    DELIVERY_RECEIPT,
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
    GenerationRunner,
    LaterGenerations,
    complete_generation_count,
    completed_source_record_ids,
    deliverable_generations,
    ended_generations,
    generation_receipt,
    newest_incomplete_generation,
    next_generation,
    task_counts,
)
from reef.samples.generated_tasks.generator import GeneratorState, TaskGenerator
from reef.samples.generated_tasks.pool import PoolReviewRule, TrainingPool
from reef.samples.generated_tasks.results import TaskRolloutResult, rollout_results
from reef.samples.generated_tasks.training import (
    TASK_STORE_NAME,
    SingleUseTraining,
    TaskItem,
    TaskToStore,
    TaskTraining,
    published_train_tasks,
    sample_name,
    task_items,
)
from reef.samples.generator.client import Generator, HttpGenerator
from reef.storage.data.tasks import GenerationState, TaskStore, TaskStoreError, TaskStoreReads

logger = logging.getLogger(__name__)

DEFAULT_JOBS_PER_ROUND = 1
#: Without a training pool, a round has room only while fewer train tasks than this wait for a job.
DEFAULT_REFILL_TASKS = 1
DEFAULT_EVAL_FRACTION = 0.0
DEFAULT_SPLIT_SEED = 0
DEFAULT_GENERATION_ATTEMPTS = 3
#: The failed attempts that end a generation: three rounds of the default attempts, with a retry wait between them.
DEFAULT_GENERATION_FAILURE_LIMIT = 9
#: The wait before a round retries an incomplete generation, so that a short outage does not use up its attempts.
DEFAULT_GENERATION_RETRY_SECONDS = 300.0
DEFAULT_GENERATION_DEADLINE_SECONDS = 1800.0


def source_tag_of(setting: str) -> tuple[str, str] | None:
    """Read ``source_tag`` as a tag name and value: ``"source=session"`` is the tag ``x-reef-tag-source: session``.

    An empty setting selects no source sessions.
    """
    if not setting:
        return None
    name, separator, value = setting.partition("=")
    if not separator or not name.strip() or not value:
        raise ValueError("source_tag must be name=value, the x-reef-tag-<name> header that marks a source session")
    # The inference service keeps tag names in lower case.
    return name.strip().lower(), value


def inference_tags(record: AgentRecord) -> Mapping[str, object]:
    """The ``x-reef-tag-*`` pairs that the inference service keeps under an inference record's ``metadata.tags``."""
    metadata = record.payload.get("metadata")
    tags = metadata.get("tags") if isinstance(metadata, Mapping) else None
    return tags if isinstance(tags, Mapping) else {}


class SourceSessionGrouping(ReportGrouping):
    """No report trains; a source session carries ``source_tag``.

    A recipe that trains on generated tasks trains on their rollouts, which are not records. A report is either a
    source session for the rounds, whose inference records all carry ``source_tag``, or released.
    """

    def __init__(self, source_tag: tuple[str, str] | None = None) -> None:
        self.source_tag = source_tag

    def is_training_report(self, report: AgentRecord) -> bool:
        return False

    def is_source_call(self, inference: AgentRecord) -> bool:
        """Whether an inference record carries ``source_tag``, as each call of a source session does."""
        if self.source_tag is None:
            return False
        name, value = self.source_tag
        return inference_tags(inference).get(name) == value

    def is_source_report(self, context: ReportContext) -> bool:
        """Whether a report that does not train is a recorded session to generate tasks from."""
        return bool(context.inferences) and all(self.is_source_call(inference) for inference in context.inferences)


@dataclass(frozen=True)
class GeneratedTaskSettings(PluginSettings):
    """The config of ``GeneratedTaskSamples``: the rounds, their pace, the source sessions, and the generations.

    Values:

    * ``rounds`` is a non-negative int; above 0 it needs a ``description``.
    * ``jobs_per_round`` is a non-negative int, and ``validation_concurrency`` a positive int.
    * ``refill_tasks`` is a positive int, or None for ``DEFAULT_REFILL_TASKS``; it needs ``pool_capacity`` 0.
    * ``source_records_per_round`` is a non-negative int; above 0 it needs a ``source_tag`` of the form
      ``name=value``.
    * ``min_source_records_per_round`` is an int from 0 to ``source_records_per_round``.
    * ``collect_interval_seconds`` is a non-negative number; 0 turns collection rounds off.
    * ``generation_retry_seconds`` is a non-negative number.
    * ``generator`` is ``None`` or a ``TaskGenerator`` reference ``{module, config}``.
    * ``eval_fraction`` is a number in [0, 1]; ``split_seed`` an int.
    * ``generation_attempts``, ``generation_failure_limit`` and ``generation_deadline_seconds`` are positive.
    * ``pool_capacity`` is a non-negative int; 0 trains each train task once, and above 0 each one trains again until
      a review retires it.
    * Each ``review_*`` value is None, for the default of its ``PoolReviewRule`` field, or a value of that field. A
      value that is not None needs ``pool_capacity`` above 0.

    None stands for a key that the config leaves out. The constructor refuses other values.
    Purpose: ``GeneratedTaskSamples.from_config`` parses it from ``recipe.samples``, and
    ``GeneratedTaskSamples`` takes its ``TaskTraining`` from it (``task_training``).
    """

    rounds: int = config_option(
        0,
        help=(
            "The rounds of task generation; 0 generates nothing. A round counts when its generation "
            "finishes or runs out of attempts."
        ),
    )
    jobs_per_round: int = config_option(
        DEFAULT_JOBS_PER_ROUND,
        help="The finished task jobs after which the next round starts; 0 starts it when the last round ends.",
    )
    source_records_per_round: int = config_option(
        0, help="The source sessions that each round takes, at most; 0 generates from the description only."
    )
    min_source_records_per_round: int = config_option(
        0,
        help=(
            "A round starts only when at least this many source sessions wait; 0 starts it with the sessions "
            "that wait, or with none. At most source-records-per-round."
        ),
    )
    collect_interval_seconds: float = config_option(
        0.0,
        help=(
            "Above 0, a round also starts this many seconds after the last round ended, with the source sessions "
            "that wait, also fewer than min-source-records-per-round or none. So the tasks that the generator made "
            "since then train without new source sessions. 0 turns this off."
        ),
    )
    source_tag: str = config_option(
        "",
        help=(
            "The name=value tag that marks a source session: each of its model calls carries the header "
            "x-reef-tag-<name>: <value>. Required when source-records-per-round is above 0."
        ),
    )
    refill_tasks: int | None = config_option(
        None,
        help=(
            "Without a training pool, the next round starts only while fewer saved tasks than this "
            "wait to train; default 1. Startup refuses it when pool-capacity is above 0."
        ),
    )

    generator: Mapping[str, Any] | None = config_option(
        None, help="The TaskGenerator class (module) and its config. Required with rounds."
    )
    description: str = config_option(
        "", help="What the tasks are about; every generation request carries it. Required when rounds is above 0."
    )
    generator_url: str = config_option(
        "", help="The URL of the generator process, such as http://127.0.0.1:8910. Required when rounds is above 0."
    )
    eval_fraction: float = config_option(
        DEFAULT_EVAL_FRACTION, help="The fraction of new source groups that go to the eval split, from 0 to 1."
    )
    split_seed: int = config_option(DEFAULT_SPLIT_SEED, help="The fixed seed of the task store's train/eval split.")
    generation_attempts: int = config_option(
        DEFAULT_GENERATION_ATTEMPTS, help="The attempts of a generation whose generator or checks fail to run."
    )
    generation_failure_limit: int = config_option(
        DEFAULT_GENERATION_FAILURE_LIMIT,
        help=(
            "The failed attempts of one generation, over all its rounds and restarts, that end it as failed: its "
            "pending candidates are rejected, and the next round starts a new generation."
        ),
    )
    generation_retry_seconds: float = config_option(
        DEFAULT_GENERATION_RETRY_SECONDS,
        help=(
            "The seconds that a round waits, after a round whose generation stayed incomplete, before it tries the "
            "generation again; a restart tries it at once."
        ),
    )
    generation_deadline_seconds: float = config_option(
        DEFAULT_GENERATION_DEADLINE_SECONDS, help="The seconds that all attempts of one generation may take."
    )
    validation_concurrency: int = config_option(1, help="The candidates that one generation checks at once.")
    pool_capacity: int = config_option(
        0, help="Above 0, tasks train again, and rounds start only while fewer tasks than this are active."
    )
    review_interval: int | None = config_option(
        None,
        help=(
            "The task jobs between two pool reviews; 0 reviews nothing; default 0. Every review key "
            "needs pool-capacity above 0."
        ),
    )
    review_window: int | None = config_option(
        None, help="The most recent rewards of a task that a review reads, at least 2; default 2."
    )
    review_band_low: float | None = config_option(
        None, help="A review retires a task whose pass rate is below this; from 0 to review-band-high; default 0."
    )
    review_band_high: float | None = config_option(
        None, help="A review retires a task whose pass rate is above this; from review-band-low to 1; default 1."
    )
    review_min_reward_std: float | None = config_option(
        None,
        help=(
            "A review retires a task whose rewards have a smaller population standard deviation; 0 "
            "turns this off; default 0."
        ),
    )

    def __post_init__(self) -> None:
        if self.jobs_per_round < 0:
            raise ValueError("jobs_per_round must be non-negative")
        if self.refill_tasks is not None and self.refill_tasks < 1:
            raise ValueError("refill_tasks must be positive")
        if self.validation_concurrency < 1:
            raise ValueError("validation_concurrency must be positive")
        if self.source_records_per_round < 0:
            raise ValueError("source_records_per_round must be non-negative")
        if self.source_records_per_round > 0 and not self.source_tag:
            raise ValueError("source_records_per_round needs a source_tag that marks the source sessions")
        if not 0 <= self.min_source_records_per_round <= self.source_records_per_round:
            raise ValueError("min_source_records_per_round must be from 0 to source_records_per_round")
        if self.collect_interval_seconds < 0:
            raise ValueError("collect_interval_seconds must be non-negative")
        source_tag_of(self.source_tag)
        if self.rounds < 0:
            raise ValueError("rounds must be non-negative")
        if self.generation_attempts < 1 or self.generation_deadline_seconds <= 0:
            raise ValueError("generation_attempts and generation_deadline_seconds must be positive")
        if self.generation_failure_limit < 1:
            raise ValueError("generation_failure_limit must be positive")
        if self.generation_retry_seconds < 0:
            raise ValueError("generation_retry_seconds must be non-negative")
        if isinstance(self.eval_fraction, bool) or not 0 <= self.eval_fraction <= 1:
            raise ValueError("eval_fraction must be between 0 and 1")
        if isinstance(self.split_seed, bool) or not isinstance(self.split_seed, int):
            raise ValueError("split_seed must be an integer")
        if self.rounds > 0 and not self.description.strip():
            raise ValueError("rounds need a description (what the tasks are about)")
        if self.generator is not None:
            TaskGenerator.reference(self.generator, setting="recipe.samples.generator")
        if self.pool_capacity < 0:
            raise ValueError("pool_capacity must be non-negative")
        if self.pool_capacity > 0:
            if self.refill_tasks is not None:
                raise ValueError(
                    "refill_tasks needs pool_capacity 0: with a training pool, pool_capacity paces the rounds"
                )
            self.review_rule()
        else:
            review_settings = (
                self.review_interval,
                self.review_window,
                self.review_band_low,
                self.review_band_high,
                self.review_min_reward_std,
            )
            if any(value is not None for value in review_settings):
                raise ValueError("the review_* settings need a pool_capacity above 0")

    def review_rule(self) -> PoolReviewRule:
        """The rule of the pool reviews: each ``review_*`` value that the config sets, and the rule's default for each
        other. Raises ``ValueError`` for a review setting out of its range."""
        default = PoolReviewRule()
        return PoolReviewRule(
            interval=default.interval if self.review_interval is None else self.review_interval,
            window=default.window if self.review_window is None else self.review_window,
            band_low=default.band_low if self.review_band_low is None else self.review_band_low,
            band_high=default.band_high if self.review_band_high is None else self.review_band_high,
            min_reward_std=(
                default.min_reward_std if self.review_min_reward_std is None else self.review_min_reward_std
            ),
        )

    def task_training(self, scenario: str, store: TaskStoreReads | None) -> TaskTraining:
        """How the stage of ``scenario``, with the reads of its task store ``store``, trains its tasks: once each with
        ``pool_capacity`` 0, else from a ``TrainingPool``. Raises ``ValueError`` for a training pool without a task
        store."""
        if self.pool_capacity == 0:
            return SingleUseTraining(DEFAULT_REFILL_TASKS if self.refill_tasks is None else self.refill_tasks)
        if store is None:
            raise ValueError("a training pool needs the task storage of a scenario session")
        return TrainingPool(scenario, store, self.pool_capacity, self.review_rule())


class StoredGeneratorState(GeneratorState):
    """The generator state ``(S, F)`` of one scenario in the task store of the generated-task stage.

    Values: ``store`` is a ``TaskStore``. ``S`` is the state documents of the
    store, and ``F`` is the directories that the store saved in the task
    files of the scenario.
    Purpose: ``GeneratedTaskSamples.from_config`` makes it for the generator of
    the scenario. The stage's own generations and documents are not in
    ``S``, so the generator does not read or change them.
    """

    def __init__(self, store: TaskStore) -> None:
        if not isinstance(store, TaskStore):
            raise TypeError("store must be a TaskStore")
        self.store = store

    def read(self, key: str) -> str | None:
        return self.store.state_document(key)

    def write(self, key: str, document: str) -> None:
        self.store.write_state_document(key=key, document=document)

    def remove(self, key: str) -> None:
        self.store.delete_state_document(key=key)

    def keys(self, prefix: str = "") -> tuple[str, ...]:
        return self.store.state_document_keys(prefix=prefix)

    def save_files(self, directory: Path) -> str:
        return self.store.write_files(directory)

    def files(self, digest: str) -> Path:
        return self.store.path(digest)


def session_records(sessions: tuple[ReportContext, ...]) -> tuple[AgentRecord, ...]:
    """The records of the source sessions for the generator: each session's inference records, then its report.

    Sessions that share an inference record send it once.
    """
    records: dict[str, AgentRecord] = {}
    for session in sessions:
        for record in (*session.inferences, session.report):
            records.setdefault(record.agent_record_id, record)
    return tuple(records.values())


@dataclass(frozen=True)
class SourceSession:
    """A source session that the stage holds for a round, without the bodies of its calls.

    Values: ``report`` is a report record. ``calls`` is the non-empty tuple of the IDs of the calls of its
    trajectories, in the order of ``ReportContext.references``, each once; each call carries the source tag
    (``SourceSessionGrouping.is_source_call``). The constructor checks the report's type and the form of ``calls``.
    Purpose: ``GeneratedTaskStage.handle_other_report`` makes it. The stage holds its records while it waits for a
    round and while the round runs. The round reads the calls again when it starts (``start_round``).
    """

    report: AgentRecord
    calls: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.report.request_type is not RequestType.REPORT:
            raise ValueError("a source session holds a report record")
        if not self.calls or len(set(self.calls)) != len(self.calls):
            raise ValueError("a source session holds one or more calls, each once")

    def record_ids(self) -> tuple[str, ...]:
        """The IDs of the session's records: its calls, then its report."""
        return (*self.calls, self.report.agent_record_id)


@dataclass(frozen=True)
class TaskGenerationRound:
    """One task-generation round.

    Values: ``incomplete_generation`` is None for a round that starts a new
    generation, and ``sources`` then holds at most
    ``source_records_per_round`` source sessions, in arrival order.
    ``incomplete_generation`` is otherwise the incomplete generation of the
    task store that the round finishes (``newest_incomplete_generation``), and
    each session of ``sources`` has its report among the generation's source
    record IDs; ``sources`` can hold fewer sessions than the generation began
    with, or none. The constructor checks that condition.
    Purpose: ``GeneratedTaskStage`` makes it when a round is due.
    ``GeneratedTaskStage`` runs it.
    """

    sources: tuple[SourceSession, ...]
    incomplete_generation: GenerationState | None = None

    def __post_init__(self) -> None:
        generation = self.incomplete_generation
        if generation is not None and any(
            source.report.agent_record_id not in generation.source_record_ids for source in self.sources
        ):
            raise ValueError("a round that finishes a generation takes only sessions of that generation")

    def record_ids(self) -> frozenset[str]:
        """Return the IDs of the records of the sources, which the stage holds while the round runs."""
        return frozenset(record_id for source in self.sources for record_id in source.record_ids())


@dataclass(frozen=True)
class RoundResult:
    """How a round ended.

    Values: ``made_train_tasks`` says whether the round's generation published
    a train task. ``counts`` is False for a
    round that made nothing new, because a complete generation already used
    its sessions or they are no longer stored; such a round does not count
    toward the round limit.
    ``retry`` is True when the generation is incomplete, so the round's
    sessions wait again and the next round finishes the generation.
    Purpose: ``GeneratedTaskStage.finished_rounds`` makes it when a round ends.
    ``GeneratedTaskStage.advance`` reads it.
    """

    made_train_tasks: bool = False
    counts: bool = True
    retry: bool = False


@dataclass(frozen=True)
class GenerationSettings:
    """The settings of the runner of a generated-task recipe's generations, which service code builds.

    Values: ``generator`` is None or the ``TaskGenerator`` reference of the recipe: a mapping with ``module`` and an
    optional ``config``. ``description`` is text. ``generation_attempts``, ``generation_failure_limit`` and
    ``validation_concurrency`` are positive integers. ``generation_deadline_seconds`` is a positive number, infinity
    for no time limit. ``eval_fraction`` is a number in [0, 1], and ``split_seed`` an integer; the runner checks these
    (``GenerationRunner``). Purpose: ``GeneratedTaskSamples.generation_settings`` gives them, the recipe's facts carry
    them (``RecipeFacts.generation``), and ``generation_runner_of`` builds the runner from them, so that no service
    asks the recipe's samples object for a runner (RFC #1861 step 2).
    """

    generator: Mapping[str, Any] | None
    description: str
    generation_attempts: int
    generation_failure_limit: int
    generation_deadline_seconds: float
    eval_fraction: float
    split_seed: int
    validation_concurrency: int

    def to_json(self) -> dict[str, Any]:
        """These settings as a JSON object, which ``from_json`` reads back; a deadline of infinity is null."""
        deadline = self.generation_deadline_seconds
        return {
            "generator": None if self.generator is None else dict(self.generator),
            "description": self.description,
            "generation_attempts": self.generation_attempts,
            "generation_failure_limit": self.generation_failure_limit,
            "generation_deadline_seconds": None if math.isinf(deadline) else deadline,
            "eval_fraction": self.eval_fraction,
            "split_seed": self.split_seed,
            "validation_concurrency": self.validation_concurrency,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> GenerationSettings:
        """The settings that ``to_json`` wrote. ``KeyError`` or ``TypeError`` for a malformed value."""
        deadline = value["generation_deadline_seconds"]
        return cls(
            generator=None if value["generator"] is None else dict(value["generator"]),
            description=value["description"],
            generation_attempts=value["generation_attempts"],
            generation_failure_limit=value["generation_failure_limit"],
            generation_deadline_seconds=math.inf if deadline is None else float(deadline),
            eval_fraction=value["eval_fraction"],
            split_seed=value["split_seed"],
            validation_concurrency=value["validation_concurrency"],
        )


def generation_runner_of(
    scenario: str,
    task_store: TaskStore | None,
    settings: GenerationSettings,
    *,
    environ: Mapping[str, str] | None = None,
    task_generator: TaskGenerator | None = None,
) -> GenerationRunner:
    """The runner of ``scenario``'s generations in ``task_store`` with ``settings``.

    The runner's generator is ``task_generator`` when one is given. Else, with ``environ``, it is built from
    ``settings.generator`` with its state in ``task_store`` (``StoredGeneratorState``). Without either, the runner has
    no generator: it saves results and reads tasks, as control does, so control builds no generator.
    """
    generator = task_generator
    if generator is None and environ is not None and settings.generator is not None and task_store is not None:
        reference = TaskGenerator.reference(settings.generator, setting="recipe.samples.generator")
        generator = TaskGenerator.referenced_class(reference).from_config(
            reference.config, scenario=scenario, environ=environ, state=StoredGeneratorState(task_store)
        )
    return GenerationRunner(
        scenario,
        task_store,
        generator,
        description=settings.description,
        generation_attempts=settings.generation_attempts,
        generation_failure_limit=settings.generation_failure_limit,
        generation_deadline_seconds=settings.generation_deadline_seconds,
        eval_fraction=settings.eval_fraction,
        split_seed=settings.split_seed,
        validation_concurrency=settings.validation_concurrency,
    )


class GeneratedTaskSamples(ReportSamples):
    """The generated-task samples class: the config of the rounds, the task generator and the source sessions.

    Its stage (``GeneratedTaskStage``) holds the source sessions, paces the rounds and hands back their tasks.

    Values: ``settings`` is the class's ``GeneratedTaskSettings``, and ``source_grouping`` its
    ``SourceSessionGrouping``, which is also its ``grouping``. ``task_generator`` is the deployment's
    ``TaskGenerator`` that a caller gives, or None; ``generator_class`` is the class that ``settings.generator``
    names, checked and not built: ``generation_runner`` builds the generator only where generations run, the samples
    service or control without a samples queue, with its state in that runner's task store, so control builds none
    for a stage whose generations run in the samples service. ``environ`` is the environment that the generator is
    built with. ``generator_client`` is the generator process that it calls or None. The constructor refuses
    rounds without a task generator, without the generator's address, or without the task storage of a scenario
    session (``ValueError``). Its stage also needs the samples of the session; the samples service, which only runs
    the jobs, needs none.

    Purpose: control builds it for the trainer's stage, and the samples service builds it again from the same config
    for each ``generate_tasks`` item and runs the job with its ``generation_runner``.
    """

    settings_type = GeneratedTaskSettings
    settings: GeneratedTaskSettings
    # A terminal report owns its sources.
    exclusive_sources = True

    # The class has a constructor and a ``from_config`` of its own, because it needs more than its settings: the
    # deployment's task generator, the scenario's task store, and the runner of the generations.
    def __init__(
        self,
        context: PipelineContext,
        settings: GeneratedTaskSettings,
        *,
        task_generator: TaskGenerator | None = None,
        generator_client: Generator | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.source_grouping = SourceSessionGrouping(source_tag_of(settings.source_tag))
        super().__init__(context, settings, grouping=self.source_grouping)
        #: The class that ``settings.generator`` names, checked here and built only where generations run
        #: (``generation_runner``); None without one.
        self.generator_class: type[TaskGenerator] | None = None
        if settings.generator is not None and task_generator is None:
            reference = TaskGenerator.reference(settings.generator, setting="recipe.samples.generator")
            self.generator_class = TaskGenerator.referenced_class(reference)
        if settings.rounds > 0:
            if task_generator is None and self.generator_class is None:
                raise ValueError("rounds need a task generator: set recipe.samples.generator")
            if generator_client is None:
                generator_url = settings.generator_url
                if not generator_url or "${" in generator_url:
                    raise ValueError(
                        "rounds need generator_url: the generator's address, such as http://127.0.0.1:8910 "
                        "when the deployment has a generator section"
                    )
                generator_client = HttpGenerator(generator_url)
            if context.task_reads is None:
                raise ValueError("rounds need the task storage of a scenario session")
        self.task_generator = task_generator
        self.generator_client = generator_client
        self.environ = {} if environ is None else dict(environ)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        """Build the rounds of one scenario, with the ``TaskGenerator`` class that ``generator`` names.

        The class is checked, not built: ``generation_runner`` builds the generator where generations run, with its
        state in that runner's task store. Raises ``PluginConfigError`` if the config names a generator and the
        context reads no task stores.
        """
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if settings.generator is not None and context.task_reads is None:
            raise PluginConfigError(
                "recipe.samples.generator needs the task storage of a scenario session: "
                "the generator keeps its state in the task store"
            )
        return cls(context, settings, environ=environ)

    @property
    def generator_name(self) -> str | None:
        """The name of the class of the task generator, or None without one."""
        if self.task_generator is not None:
            return type(self.task_generator).__name__
        return None if self.generator_class is None else self.generator_class.__name__

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return GeneratedTaskStage(self, context)

    def generation_settings(self) -> GenerationSettings:
        """The settings of this class's generation runner (``GenerationSettings``)."""
        settings = self.settings
        return GenerationSettings(
            generator=None if settings.generator is None else dict(settings.generator),
            description=settings.description,
            generation_attempts=settings.generation_attempts,
            generation_failure_limit=settings.generation_failure_limit,
            generation_deadline_seconds=settings.generation_deadline_seconds,
            eval_fraction=settings.eval_fraction,
            split_seed=settings.split_seed,
            validation_concurrency=settings.validation_concurrency,
        )

    def generation_runner(
        self, scenario: str, task_store: TaskStore | None, *, runs_generations: bool = True
    ) -> GenerationRunner:
        """The runner of the generations of ``scenario``'s rounds in ``task_store``, with this class's settings
        (``generation_runner_of``).

        With ``runs_generations``, the runner has the task generator: the one given to the constructor, else one that
        the runner builds from ``settings.generator``. Without it, the runner has no generator.
        """
        return generation_runner_of(
            scenario,
            task_store,
            self.generation_settings(),
            environ=self.environ if runs_generations else None,
            task_generator=self.task_generator if runs_generations else None,
        )


class GeneratedTaskStage(ReportStage):
    """The stage of ``GeneratedTaskSamples``: the source sessions, the pace of the rounds, and the source of their tasks.

    ``GenerationRunner`` owns generation execution, publication and result delivery. The stage runs no job: it keeps
    each one (``generations``, a ``LaterGenerations``), the recipe asks control to run it (``take_generation_jobs``),
    and control gives back how it ended (``generations_ended``).

    Config: ``GeneratedTaskSettings``. No report trains: the training component trains on the rollouts of the task
    jobs, which are not records, so the stage makes no sample from records. A terminal report owns its sources.

    **Rounds.** The round limit is ``rounds``. It counts the rounds that finished a generation and the rounds whose
    generation ran out of attempts; a round of sessions that a complete generation already used does not count, nor
    a round whose job did not run (``Failed``), such as a ``generate_tasks`` item that the samples service failed. A
    start reads the next round number and the complete generations from the task store. A restart counts complete
    generations only, so a generation that ran out of attempts gets new attempts after a restart. A round is due
    when no round is running, the limit is not reached, the stage's ``TaskTraining`` has room for more train tasks
    (``has_room``), and one of these is true:

    * it is the first round after a start;
    * the last round made no train task, or the last task job failed, so no job data comes;
    * ``jobs_per_round`` task jobs finished since the last round started (always, with ``jobs_per_round`` 0);
    * no train task waits for a job or trains in one (``is_idle``), so no job end can come.

    A round also needs ``min_source_records_per_round`` source sessions that wait, except a round that finishes an
    incomplete generation, and a collection round: ``collect_interval_seconds`` passed since the last round ended.
    A collection round takes the sessions that wait, or none, so the tasks that the generator made
    since the last round train without new sessions.

    At the limit, the stage stops the rounds and holds no more source sessions.

    **Source sessions.** A source session is a report that ``SourceSessionGrouping.is_source_report`` accepts, with
    its inference records. The stage holds source sessions in arrival order, and each round takes at most
    ``source_records_per_round`` of them. The sessions of a round whose generation is incomplete wait again, for the
    round that finishes it. The stage holds the records of a round's sources until the round ends. The stage notes
    which calls carry the source tag when it reads them, and a session keeps only the IDs of its calls
    (``SourceSession``). The stage keeps no body of a call that the trainer gives from its stores
    (``RecordReader.gives``): the round reads it again when it starts (``session_calls``), and only when no complete
    generation used it.

    **Generations.** The stage submits a due round's generation (``start_round``), which the samples service runs: it
    generates tasks
    from the round's description and source sessions, validates them and saves them in the task store
    ``generated-tasks`` of the scenario session; it runs no rollouts. A generator or check that fails to run is
    retried up to ``generation_attempts`` times within ``generation_deadline_seconds``. ``finished_rounds`` hands
    back each round with its published train tasks.

    No generation starts while the task store holds an incomplete one: each round finishes it first, also after a
    restart, whatever sessions wait. The store, not the stage, says which generation that is. A store that older Reef
    wrote can hold several; the newest goes first. A generation whose candidates are saved finishes from them and
    needs no source session. A generation without saved candidates is generated again, under its number, from the
    records of its saved sources that the stage still holds and that no complete generation used. There can be fewer
    of them, or none: after retention, after the rounds limit released them, or in a store of older Reef. So after a
    ``generate`` call for a generation, the generator gets no call for another generation until the store saved the
    candidates of that generation. After a round that left its generation incomplete, the next round waits
    ``generation_retry_seconds`` (``next_due``), so a short outage does not use up the generation's attempts; a
    restart tries at once. Each round of an incomplete generation counts toward ``rounds``. After
    ``generation_failure_limit`` failed attempts, over all its rounds and restarts, a generation ends as failed: its
    pending candidates are rejected, its sessions are released, and the status shows the reason
    (``task_generation.ended``). The next round starts a new generation.

    **Tasks.** The stage hands each published train task of a complete generation to the pipeline
    (``made_samples``), which saves it as a task item; at a start, it names each one that the scenario's items do
    not hold (``take_published_tasks``), and control reads its files and stores it. A train task is unfinished until
    it has a result. When a job's end commits (``job_ended``), the stage asks its ``TaskTraining`` for the task uses
    that the end ends, and gives ``rollout(n)`` of :mod:`reef.samples.generated_tasks.results` for each of their
    tasks that has no result (``take_task_results``), which control saves.

    **Reads and writes.** The stage reads its task store through ``PipelineContext.task_reads``: the data service's
    reads, or the store in one process. Control saves its results, stores its tasks' samples and runs its jobs. A
    training pool (``TrainingPool``) still writes its documents to the store itself. When every train task of
    a generation has a result, the next job sends the generation's results to the generator. A restart sends the
    results that the generator did not receive. A task never goes stale: the algorithm rolls it out with the weights
    that it trains.

    **Task training.** ``GeneratedTaskSettings.task_training`` gives the stage its ``TaskTraining``.
    ``SingleUseTraining`` (``pool_capacity`` 0) trains each train task once: a round has room while fewer than
    ``refill_tasks`` unfinished tasks wait for a job. ``TrainingPool`` (``pool_capacity`` above 0) trains each task
    again until a review retires it, and a round has room while fewer tasks than its capacity are active. After the
    stage saved the results of a job's end, the ``TaskTraining`` gives the samples that come next, and the tasks that
    no longer train (``reuse_tasks``).
    """

    samples: GeneratedTaskSamples

    def __init__(self, samples: GeneratedTaskSamples, context: PipelineContext) -> None:
        super().__init__(samples, context)
        settings = samples.settings
        self.source_grouping = samples.source_grouping
        self.jobs_per_round = settings.jobs_per_round
        self.sources_per_round = settings.source_records_per_round
        self.min_sources_per_round = settings.min_source_records_per_round
        self.collect_interval_seconds = settings.collect_interval_seconds
        # The monotonic time of the last round's end, or of the first advance; a collection round counts from it.
        self.last_round_ended_at: float | None = None
        self.retry_seconds = settings.generation_retry_seconds
        #: The monotonic time before which no round tries an incomplete generation again, after a round left it
        #: incomplete; None when no round waits so.
        self.retry_after: float | None = None
        self.running_round: TaskGenerationRound | None = None
        # The first round after a start is due at once.
        self.follow_at_once = True
        self.rounds_stopped = False
        # Task jobs that finished since the last round started; the next round is due at jobs_per_round.
        self.trained_jobs = 0
        #: Reads again the records that the trainer gives from its stores (``PipelineContext.records``), or None.
        self.trainer_records = context.records
        #: The inference records that carry the source tag (``SourceSessionGrouping.is_source_call``), until their
        #: release, each with whether ``trainer_records`` reads it again. A report reads these IDs, not the calls'
        #: bodies, to tell whether it is a source session.
        self.source_calls: dict[str, bool] = {}
        self.waiting_sources: list[SourceSession] = []
        self.rounds = settings.rounds
        if self.rounds > 0 and context.sample_listing is None:
            raise ValueError("rounds need the samples of a scenario session: the stage stores their tasks there")
        #: The name of the class of the task generator, or None; the generator itself runs where the generations run.
        self.generator_name = samples.generator_name
        self.generator_client = samples.generator_client
        if self.generator_name is not None:
            logger.info("scenario %r generates tasks with %s", self.scenario, self.generator_name)
        # With no rounds, the stage still trains the train tasks that earlier generations saved.
        #: The reads of the stage's task store (``PipelineContext.task_reads``): the stage writes nothing to it.
        self.task_store: TaskStoreReads | None = (
            None if context.task_reads is None else context.task_reads.open(TASK_STORE_NAME)
        )
        #: The results of task jobs that the stage asks control to save (``take_task_results``), in order.
        self.results_to_save: list[TaskRolloutResult] = []
        #: The samples of published train tasks that the stage asks control to store (``take_published_tasks``):
        #: control reads their files.
        self.published_to_store: list[TaskToStore] = []
        #: The stored samples of withdrawn tasks that no job trained, which the stage asks control to remove
        #: (``take_removed_samples``).
        self.samples_to_remove: list[str] = []
        #: Keeps the generation and delivery jobs for control to run, or None for a stage without rounds.
        self.generations = LaterGenerations() if self.rounds > 0 else None
        #: Rounds that ended without a job, such as a round of sessions that a complete generation already used.
        self.ended_rounds: list[RoundResult] = []
        #: Lists the scenario's samples (``PipelineContext.sample_listing``), where the published train tasks train
        #: from; None without a scenario session.
        self.sample_listing = context.sample_listing
        #: The trainer's ``train_counts`` key: its component, or ``""`` for the only trainer of a scenario.
        self.trainer = context.trainer
        #: The published train tasks that the pipeline has not stored yet (``made_samples``).
        self.made: list[TaskSample] = []
        #: The names of the published train tasks without a result.
        self.unfinished: set[str] = set()
        #: The generation that runs. One generation runs at a time.
        self.generation_in_flight: int | None = None
        #: How often each train task trains, and when a round has room (``GeneratedTaskSettings.task_training``).
        self.task_training = settings.task_training(self.scenario, self.task_store)
        self.last_error = ""
        self.next_round = 0
        self.completed_rounds = 0
        #: Whether the task store holds an incomplete generation, which the next round finishes. The stage reads it
        #: from the store at its start and after each generation job.
        self.has_incomplete_generation = False
        #: The generations that ended after their failed attempts, with the reason, read from the store at its start
        #: and after each generation job.
        self.ended_generations: dict[int, str] = {}
        #: Whether the results that a stop kept from the generator go out at the first ``advance``, even when no
        #: other job is due.
        self.deliver_at_first_advance = False
        #: Whether the stage read what it needs from its task store (``start``). It reads nothing when it is built, so a
        #: read that fails does not fail the pipeline: the next ``advance`` tries again. A stage without a store starts
        #: at once.
        self.started = self.task_store is None
        #: The job ends that came while the stage could not read its store, in order; ``advance`` ends them once it
        #: reads again.
        self.waiting_job_ends: list[JobOutcome] = []

    def start(self) -> bool:
        """Read what the stage needs from its task store, as at a process start: the next generation, the complete
        and incomplete generations, the published train tasks without a result or a stored sample, and the results
        that the generator did not receive. Return whether the reads succeeded; a read that fails
        (``TaskStoreError``, such as a data service that does not answer) leaves the stage not started, with the error
        in ``last_error``, and the next ``advance`` reads again."""
        store = self.task_store
        if store is None:
            self.started = True
            return True
        try:
            self.task_training.refresh()
            next_round = next_generation(store)
            completed_rounds = complete_generation_count(store)
            has_incomplete = newest_incomplete_generation(store) is not None
            ended = ended_generations(store)
            saved = rollout_results(store)
            stored = self.task_items()
            published = published_train_tasks(store)
            start_samples = self.task_training.start_samples(stored, frozenset(saved))
            deliverable = bool(deliverable_generations(store))
        except TaskStoreError as exc:
            self.last_error = f"the stage cannot read its task store: {exc}"
            logger.warning("scenario %r: %s", self.scenario, self.last_error)
            return False
        self.next_round, self.completed_rounds = next_round, completed_rounds
        self.has_incomplete_generation, self.ended_generations = has_incomplete, ended
        for generation, task in published:
            if task.name not in saved:
                self.unfinished.add(task.name)
            # A stop can fall between the generation's end and the pipeline storing its tasks.
            if task.name not in stored:
                self.published_to_store.append(TaskToStore(generation, task))
        self.published_to_store.extend(start_samples)
        # A trained task without a result waits for the end of its task job (job_ended).
        self.deliver_at_first_advance = self.deliver_at_first_advance or deliverable
        self.started = True
        self.last_error = ""
        return True

    def take_task_results(self) -> tuple[TaskRolloutResult, ...]:
        """The results of task jobs that the stage saved since the last call, in order, for control to write to the
        task store; they are not given again."""
        results = tuple(self.results_to_save)
        self.results_to_save.clear()
        return results

    def take_published_tasks(self) -> tuple[TaskToStore, ...]:
        """The samples of published train tasks that the stage named since the last call: of the tasks whose samples
        the pipeline does not hold at a start, and of the next uses of a training pool. Control reads their files and
        stores them (``sample_name``)."""
        # A restart can name a use twice: at the start, and at the end of the last job that the trainer gives again.
        published = tuple({(task.task.name, task.use_index): task for task in self.published_to_store}.values())
        self.published_to_store.clear()
        return published

    def take_task_documents(self) -> tuple[tuple[str, str], ...]:
        """The documents that the stage's ``TaskTraining`` kept since the last call, for control to write to the task
        store (``TaskTraining.take_documents``)."""
        return self.task_training.take_documents()

    def take_removed_samples(self) -> tuple[str, ...]:
        """The stored samples of withdrawn tasks that no job trained, named since the last call, for control to
        remove."""
        removed = tuple(dict.fromkeys(self.samples_to_remove))
        self.samples_to_remove.clear()
        return removed

    def task_items(self) -> dict[str, tuple[TaskItem, ...]]:
        """The trainer's samples of generated tasks, by task name (``task_items``); none without a scenario session."""
        if self.sample_listing is None:
            return {}
        return task_items(self.sample_listing, self.scenario, self.trainer)

    def take_generation_jobs(self) -> tuple[GenerationJob | DeliveryJob, ...]:
        """The generation and delivery jobs that the stage submitted since the last call, in order, for control to
        run; none for a stage without rounds."""
        return () if self.generations is None else self.generations.take_submitted()

    def generations_ended(self, outcomes: tuple[GenerationOutcome | DeliveryOutcome | Failed, ...]) -> None:
        """Take how jobs that ``take_generation_jobs`` gave ended; ``advance`` reads them (``finished_rounds``).
        Raise ``ValueError`` for a stage without rounds, which submits no job."""
        if self.generations is None:
            raise ValueError("a generated-task stage without rounds runs no generation job")
        self.generations.deliver(outcomes)

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        super().push(record)
        if record.request_type is not RequestType.INFERENCE:
            return
        # No report of this stage trains: it reads only a call's ID until a round takes the call's session. A call
        # that the trainer gives from its stores stays in ``inferences`` without its payload.
        stored = self.trainer_records is not None and self.trainer_records.gives(record)
        if stored:
            self.inferences[record.agent_record_id] = replace(record, payload={})
        if self.source_grouping.is_source_call(record):
            self.source_calls[record.agent_record_id] = stored

    def handle_other_report(self, report: AgentRecord) -> None:
        # The report ends here. releasable_record_ids holds back a session's records until its round ends.
        super().handle_other_report(report)
        if self.sources_per_round == 0 or self.rounds_stopped:
            return
        if any(reference not in self.inferences for reference in report.references):
            return
        calls = self.report_calls(report)
        # A session is a source when each of its calls carries the source tag (is_source_report). It waits with the
        # IDs of its calls only; its round reads the calls that it needs (start_round).
        if calls is not None and all(call in self.source_calls for call in calls):
            self.waiting_sources.append(SourceSession(report, calls))

    def release_records(self, agent_record_ids: frozenset[str]) -> None:
        super().release_records(agent_record_ids)
        for record_id in agent_record_ids:
            self.source_calls.pop(record_id, None)

    def session_calls(self, calls: Sequence[str]) -> dict[str, AgentRecord] | None:
        """The source calls ``calls`` by ID, in order: the body that the stage kept, or the one that
        ``trainer_records`` reads in batches. None, with a warning, when the trainer's stores no longer hold one."""
        stored = [call for call in calls if self.source_calls[call]]
        read = {} if self.trainer_records is None or not stored else self.trainer_records.read_many(stored)
        bodies = {call: read.get(call) if self.source_calls[call] else self.inferences[call] for call in calls}
        missing = [call for call, body in bodies.items() if body is None]
        if missing:
            logger.warning(
                "scenario %r leaves a source session out of its round: %d of its calls, such as %r, are no longer "
                "stored",
                self.scenario,
                len(missing),
                missing[0],
            )
            return None
        return {call: body for call, body in bodies.items() if body is not None}

    def round_due(self, now: float) -> bool:
        """Whether the next round should start at the monotonic time ``now``."""
        if self.rounds_stopped or self.running_round is not None:
            return False
        if self.retry_after is not None and now < self.retry_after:
            return False
        # A round that finishes an incomplete generation does not wait for new sessions. A collection round does not
        # either: it takes the tasks that the generator made since the last round.
        collection_due = (
            self.collect_interval_seconds > 0
            and self.last_round_ended_at is not None
            and now - self.last_round_ended_at >= self.collect_interval_seconds
        )
        if (
            not self.has_incomplete_generation
            and len(self.waiting_sources) < self.min_sources_per_round
            and not collection_due
        ):
            return False
        training = self.task_training
        # With no task that waits or trains, no job end comes to count toward the next round.
        if not (self.follow_at_once or self.trained_jobs >= self.jobs_per_round or training.is_idle(self.unfinished)):
            return False
        return training.has_room(self.unfinished, self.task_items(), self.trainer)

    def advance(self, now: float) -> None:
        """Start the stage when it has not (``start``), end the job ends that waited for it, end the rounds that
        finished, then start the next round when it is due, or stop the rounds at the limit. A read of the task store
        that fails stops the step and leaves the stage not started, so the next step reads everything again."""
        super().advance(now)
        if not self.started and not self.start():
            return
        try:
            self.advance_started(now)
        except TaskStoreError as exc:
            self.started = False
            self.last_error = f"the stage cannot read its task store: {exc}"
            logger.warning("scenario %r: %s", self.scenario, self.last_error)

    def advance_started(self, now: float) -> None:
        """The step of ``advance`` once the stage started."""
        waiting, self.waiting_job_ends = self.waiting_job_ends, []
        for outcome in waiting:
            self.end_job(outcome)
        if self.deliver_at_first_advance:
            self.deliver_at_first_advance = False
            self.deliver_later()
        if self.last_round_ended_at is None:
            self.last_round_ended_at = now
        for result in self.finished_rounds():
            finished = self.running_round
            self.running_round = None
            self.last_round_ended_at = now
            self.follow_at_once = not result.made_train_tasks
            if result.counts:
                self.completed_rounds += 1
            if result.retry:
                self.retry_after = now + self.retry_seconds
            if result.retry and finished is not None and not self.rounds_stopped:
                # The sessions wait again, before the later ones, for the round that finishes the generation.
                self.waiting_sources = [*finished.sources, *self.waiting_sources]
        # A wait that passed holds nothing back, and next_due must not name a past time.
        if self.retry_after is not None and now >= self.retry_after:
            self.retry_after = None
        if not self.round_due(now):
            return
        if self.completed_rounds >= self.rounds:
            self.stop_rounds()
            return
        incomplete = (
            newest_incomplete_generation(self.task_store)
            if self.has_incomplete_generation and self.task_store is not None
            else None
        )
        if incomplete is None:
            sources = tuple(self.waiting_sources[: self.sources_per_round])
        else:
            record_ids = frozenset(incomplete.source_record_ids)
            sources = tuple(source for source in self.waiting_sources if source.report.agent_record_id in record_ids)
        generation_round = TaskGenerationRound(sources=sources, incomplete_generation=incomplete)
        if not self.start_round(generation_round):
            self.stop_rounds()
            return
        self.waiting_sources = [source for source in self.waiting_sources if source not in sources]
        self.running_round = generation_round
        self.retry_after = None
        self.next_round += 1
        self.follow_at_once = False
        # The task jobs of the round's tasks count toward the next one.
        self.trained_jobs = 0

    def task_job_ended(self, *, finished: bool) -> None:
        """A task job ended: one that finished counts toward the next round; after one that failed, no job
        data comes to wait for, so the next round may follow."""
        if finished:
            self.trained_jobs += 1
        else:
            self.follow_at_once = True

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
