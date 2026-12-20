"""Settings, source-session grouping, and round models for generated-task sampling."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.protocol.records import AgentRecord, RequestType
from reef.samples import ReportContext, ReportGrouping
from reef.samples.generated_tasks.generation import GenerationRunner
from reef.samples.generated_tasks.generator import GeneratorState, TaskGenerator
from reef.samples.generated_tasks.pool import PoolReviewRule, TrainingPool
from reef.samples.generated_tasks.training import SingleUseTraining, TaskTraining
from reef.storage.data.tasks import GenerationState, TaskStore, TaskStoreReads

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
