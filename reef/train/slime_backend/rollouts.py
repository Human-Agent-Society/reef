"""Harbor tasks as a source of samples of Slime's own training loop.

A task job runs as a dataset job (``reef.train.slime_backend.dataset``) whose generate step differs. The job's driver
records the job in the save root's ``DATASET_FILE`` (``TaskJobSource``), and ``ReefDatasetSource`` serves the job's
tasks as prompts. Each prompt names ``generate_task_rollout`` as its Slime generate function. That function runs in
Slime's rollout manager: it runs one Harbor rollout of the prompt's task, and the agent's model calls reach Slime's
own engines through ``EngineChat``. The assembled rollout becomes one or more of Slime's ``Sample`` values, one for
each training row, which share one ``rollout_id`` and the verifier's reward (``apply_rollout``). Slime then computes
the advantages and trains its loss as for any other sample. Nothing here depends on an objective.

A job that names no agent runs ``TRAINING_AGENT``. When a call's prompt fills the context (``rollout_context_tokens``),
the chat refuses it, the agent's run ends, and the verifier scores the workspace. The answered calls before it train,
and the last row is ``truncated``; a rollout without an answered call is a removed sample.

Each rollout runs on an event loop of its own, on a thread of the session, because Harbor runs in the calling process
and a blocking agent must not stop Slime's event loop. The session's thread count is ``harbor.concurrency``.

A rollout that fails in the infrastructure, or that does not assemble, becomes a removed sample
(``RolloutFields.removed``).
This module imports no Ray, torch or Slime.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from reef.core.cancellation import await_shared, run_to_end
from reef.core.errors import ReefError
from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE, TRIAL_EXCEPTION_CAUSES
from reef.core.tasks.harbor import primary_reward
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS, SANDBOX_REQUEST_ERRORS
from reef.execution.slots import SlotLimit
from reef.harness.harbor.rollouts import CONTEXT_ENDED_TERMINUS, TaskLab, trial_exception_type
from reef.observability.wandb import release_console_writes
from reef.protocol.samples.generator import TaskRollout
from reef.storage.durable_files import read_json
from reef.train import task_rollouts
from reef.train.slime_backend.dataset import DATASET_FILE, save_root
from reef.train.slime_backend.engine_chat import EngineChat, PromptReuse, TrialEngineChat
from reef.train.slime_backend.objectives.native import (
    DATASET_SOURCE_PATH,
    SLIME_DEFAULT_SOURCE_PATH,
    SLIME_SYNC_ROLLOUT_PATH,
    TASK_ASYNC_ROLLOUT_PATH,
)
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    RolloutFields,
    SlimeSample,
    TaskJobSource,
    TaskRolloutResult,
    append_rollout_row,
    apply_rollout,
    assembled_fields,
)
from reef.train.task_rollouts import (
    NO_VERIFIER_REWARD_ERROR,
    ChatEndpoint,
    TrainingRolloutRunner,
    rollout_assembly,
    rollout_rows,
)

logger = logging.getLogger(__name__)

#: The Slime generate function of a task job's prompts.
GENERATE_FUNCTION_PATH = "reef.train.slime_backend.rollouts.generate_task_rollout"
#: The estimators for which Slime subtracts each prompt group's mean reward (``BatchBuilder._post_process_rewards``).
GROUP_BASELINE_ESTIMATORS = ("grpo", "gspo", "cispo", "reinforce_plus_plus_baseline")
#: The Harbor agent of a task job that names none: Terminus 2 without summarization, whose run ends for the verifier
#: when its context is full. A summary rewrites the history, so the calls after it start another training row, and
#: Harbor's summary of a model that it does not know may not shorten the history.
TRAINING_AGENT: Mapping[str, object] = {
    "import_path": CONTEXT_ENDED_TERMINUS,
    "model_name": "openai/{model}",
    "kwargs": {"api_base": "{base_url}/v1", "enable_summarize": False, "llm_kwargs": {"api_key": "{api_key}"}},
}

ResultT = TypeVar("ResultT")


def has_group_baseline(args: SlimeArguments) -> bool:
    """Whether Slime centers each reward on its prompt group, so a group of one sample has advantage 0."""
    return args.advantage_estimator in GROUP_BASELINE_ESTIMATORS and args.rewards_normalization


def head_count(args: SlimeArguments) -> int:
    """The sampler log-probs that Slime's score centering reads per response token, or 0 when it is off."""
    return args.score_centering_top_k if args.use_score_centering else 0


def overlaps_training(args: SlimeArguments) -> bool:
    """Whether a task job's rollouts go on while the workers train (``TASK_ASYNC_ROLLOUT_PATH``)."""
    return args.rollout_function_path == TASK_ASYNC_ROLLOUT_PATH


def action_discount(args: SlimeArguments) -> float:
    """The discount of the reward per later sampled token in a task job: ``--gamma`` with Slime's own
    ``reinforce_plus_plus`` returns, and 1 with every other estimator, which gives each token the whole reward."""
    discounts = args.advantage_estimator == "reinforce_plus_plus" and args.custom_advantage_function_path is None
    return args.gamma if discounts else 1.0


def check_task_job_options(args: SlimeArguments) -> None:
    """Raise ``ValueError`` for each option of Slime's parsed ``args`` that a task job cannot work with.

    The slime family's startup check refuses a ``--global-batch-size`` that would drop trials
    (``check_rollout_fills_steps``).
    """
    if args.loss_family != "slime":
        raise ValueError("a task job needs the 'slime' loss family: Slime computes its advantages and trains its loss")
    for refused, message in (
        (args.group_rm, "--group-rm: the verifier rewards each rollout"),
        (args.reward_key, "--reward-key: the verifier's reward is one number"),
        (args.custom_generate_function_path, "--custom-generate-function-path: a Harbor rollout is the generate step"),
        (
            args.data_source_path not in (None, SLIME_DEFAULT_SOURCE_PATH, DATASET_SOURCE_PATH),
            "--data-source-path: Reef's data source serves the tasks",
        ),
        (
            args.rollout_function_path not in (SLIME_SYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH),
            f"--rollout-function-path other than {SLIME_SYNC_ROLLOUT_PATH} or {TASK_ASYNC_ROLLOUT_PATH}",
        ),
        (
            overlaps_training(args) and (args.colocate or args.offload_rollout),
            f"--colocate or --offload-rollout and {TASK_ASYNC_ROLLOUT_PATH}: overlapping rollouts need --rollout-num-gpus",
        ),
        (
            overlaps_training(args) and args.flush_cache_interval != 1,
            "--flush-cache-interval other than 1: the engines would change weights inside a model call without a record",
        ),
        (args.partial_rollout, "--partial-rollout: a Harbor rollout cannot continue later"),
        (
            args.over_sampling_batch_size not in (None, args.rollout_batch_size),
            "--over-sampling-batch-size other than --rollout-batch-size: extra rollouts would run and be aborted",
        ),
        (args.dynamic_sampling_filter_path, "--dynamic-sampling-filter-path: a dropped group shifts the resume point"),
        (args.rollout_top_p != 1, "--rollout-top-p other than 1: the engines' answers carry no top-p replay"),
        (
            args.use_rollout_routing_replay,
            "--use-rollout-routing-replay: the engines' answers carry no routed experts",
        ),
        (
            args.log_passrate,
            "--log-passrate: Slime counts one reward per rollout, and a rollout can train as several rows",
        ),
        (
            not args.use_dynamic_batch_size,
            "a fixed --micro-batch-size, because the training rows of a step vary: set --use-dynamic-batch-size",
        ),
    ):
        if refused:
            raise ValueError(f"a task job cannot run with {message}")
    if has_group_baseline(args) and args.n_samples_per_prompt < 2:
        raise ValueError(
            f"a task job with --advantage-estimator {args.advantage_estimator} needs --n-samples-per-prompt of at "
            "least 2: Slime centers each reward on its group, so a group of one sample trains nothing"
        )


def check_weights_age_limit(args: SlimeArguments, limit: int | None) -> None:
    """Raise ``ValueError`` when a task job with Slime's parsed ``args`` cannot keep its ``max_weights_age``.

    ``1 + --fully-async-group-prefetch-factor`` batches of groups can start with the same weights, and each step trains
    one batch, so the last of them is that many steps old.
    """
    if limit is None:
        return
    if not overlaps_training(args):
        raise ValueError(f"max_weights_age needs --rollout-function-path {TASK_ASYNC_ROLLOUT_PATH}")
    least = 1 + args.fully_async_group_prefetch_factor
    if limit < least:
        raise ValueError(
            f"max_weights_age must be at least {least} with --fully-async-group-prefetch-factor "
            f"{args.fully_async_group_prefetch_factor}, got {limit}"
        )


def sandbox_exception_cause(exc: Exception) -> str:
    """Return the ``ROLLOUT_FAILURE_CAUSES`` name for a raised sandbox or rollout exception."""
    exception_name = type(exc).__name__
    if exception_name in SANDBOX_CAPACITY_ERRORS:
        return "sandbox_capacity"
    if exception_name in SANDBOX_REQUEST_ERRORS:
        return "sandbox_start_failed"
    return OTHER_FAILURE_CAUSE


def training_rollout_failure_cause(rollout: TaskRollout) -> str:
    """Return the ``ROLLOUT_FAILURE_CAUSES`` name explaining why an unscored ``TaskRollout`` failed.

    Checks captured model call failures in the order of ``training_rollout``, then the Harbor trial exception
    recorded in ``rollout.trial_uri``, then missing verifier rewards, and otherwise returns ``OTHER_FAILURE_CAUSE``.
    """
    statuses = rollout.model_call_statuses
    for status in reversed(statuses):
        if status == 402:
            return "provider_credit"
        if status == 401:
            return "provider_access"
    if statuses and statuses[-1] == 403:
        return "provider_access"
    if statuses and statuses[-1] == 429:
        return "provider_throttled"
    if statuses and statuses[-1] >= 500:
        return "provider_unavailable"
    if rollout.aborted_calls:
        return "provider_unavailable"
    if statuses and statuses[-1] == 200 and not rollout.model_calls_answered[-1]:
        return "provider_unavailable"
    try:
        exception_type = trial_exception_type(rollout.trial_uri)
    except (OSError, ValueError, KeyError, TypeError):
        exception_type = None
    if exception_type in SANDBOX_CAPACITY_ERRORS:
        return "sandbox_capacity"
    if exception_type in SANDBOX_REQUEST_ERRORS:
        return "sandbox_start_failed"
    if exception_type in TRIAL_EXCEPTION_CAUSES:
        return TRIAL_EXCEPTION_CAUSES[exception_type]
    if rollout.error == NO_VERIFIER_REWARD_ERROR or (rollout.rewards and primary_reward(rollout.rewards) is None):
        return "verifier_failed"
    return OTHER_FAILURE_CAUSE


#: The longest wait of a rollout without a slot before it looks again, in seconds.
SLOT_LOOK_S = 1.0
DRIVER_REPLACED_ERROR = "a newer driver of the job replaced this rollout's driver"


class SessionClosedError(ReefError):
    """The session closed before the work had a slot, so the work never started."""


class HarborRolloutSession:
    """The Harbor rollouts of one driver of one task job, in Slime's rollout manager.

    ``source`` is the recorded job, ``chat`` answers the agent's model calls, and ``model`` is the model name the agent
    sends. The agent is the job's ``harbor.agent``, or ``TRAINING_AGENT`` when the job names none. ``top_k`` is the
    sampler log-probs per response token, or 0. ``lab`` runs each rollout; None is reef-eval's Harbor lab. Each rollout
    answers its calls with a ``TrialEngineChat`` of its own over ``chat``. ``run`` gives the Slime fields of one
    rollout and appends its result; a failed rollout gives ``RolloutFields.removed``, and cancelling ``run`` cancels the
    rollout and waits for its cleanup. At most ``harbor.concurrency`` rollouts and environment builds run at a time, and
    fewer while the sandbox provider refuses more (``slot_limit``): the others wait for a slot in the order of their calls.
    ``close`` closes the chat endpoint and lets the threads end when their work ends.

    ``builds`` maps each remote task path to the current build attempt on Slime's event loop. Each entry holds
    the nonnegative index of the prompt group that started the attempt and its future. The future returns ``("", None)``
    on success or ``(error, cause)`` on failure. ``built`` starts an attempt for a new path and shares
    every pending attempt. It keeps successful attempts for the session. After a failed or cancelled attempt, only a
    group with a larger index can replace it. Cancelling a waiter leaves the shared attempt running.

    When the deployment supplies prepared task images, rollouts use them without building an environment.
    """

    def __init__(
        self, source: TaskJobSource, *, chat: EngineChat, model: str, top_k: int, lab: TaskLab | None = None
    ) -> None:
        # Job validation also imports this module. Only a live Harbor session needs the LiteLLM workers.
        from reef.harness.harbor.event_loops import use_rollout_loops

        settings = source.harbor
        # Each rollout runs on a loop of its own, and the loops of the session's threads run at the same time. A lab of
        # the deployment that runs Harbor's trials itself needs this as much as reef-eval's lab, which also installs it.
        use_rollout_loops()
        release_console_writes()  # and logs from a thread of its own
        self.source = source
        self.chat = chat
        self.top_k = top_k
        self.assembly = rollout_assembly(settings)
        self.results_directory = Path(source.job_directory)
        self.results_lock = threading.Lock()
        self.threads = ThreadPoolExecutor(max_workers=settings.concurrency, thread_name_prefix="task-rollout")
        self.slot_limit = SlotLimit(settings.concurrency)
        #: The calls that wait for a slot, first come first served. Only Slime's event loop uses these two.
        self.next_slot = asyncio.Lock()
        self.slot_freed = asyncio.Event()
        self.closed = False
        self.builds: dict[Path, tuple[int, asyncio.Future[tuple[str, str | None]]]] = {}
        self.endpoint = ChatEndpoint(chat)
        self.endpoint.__enter__()
        self.runner = TrainingRolloutRunner(
            settings,
            self.endpoint,
            model=model,
            work_dir=rollout_directory(source),
            lab=lab,
            agent=TRAINING_AGENT,
        )

    def close(self) -> None:
        # A rollout that still waits for a slot would otherwise start on threads that take no more work.
        self.closed = True
        self.slot_freed.set()
        self.endpoint.__exit__()
        self.threads.shutdown(wait=False)

    async def run(
        self, task: str, task_path: Path, group_index: int, sampling_params: Mapping[str, Any] | None = None
    ) -> RolloutFields:
        """One rollout of ``task``, called on Slime's event loop. A rollout or build without a slot when the session
        closes gives ``RolloutFields.removed`` and no result."""
        try:
            return await self.built_rollout(task, task_path, group_index, sampling_params)
        except SessionClosedError:
            return RolloutFields.removed(DRIVER_REPLACED_ERROR, self.top_k)

    async def built_rollout(
        self, task: str, task_path: Path, group_index: int, sampling_params: Mapping[str, Any] | None
    ) -> RolloutFields:
        build_error, build_cause = await self.built(task_path, group_index)
        if build_error:
            return self.finish(
                task,
                group_index,
                RolloutFields.removed(f"the environment of {task} did not start: {build_error}", self.top_k),
                None,
                cause=build_cause or "sandbox_start_failed",
            )
        return await self.on_own_loop(self.rollout(task, task_path, group_index, sampling_params))

    async def built(self, task_path: Path, group_index: int) -> tuple[str, str | None]:
        """Wait for the shared build of the task's remote environment: ``("", None)``, or ``(error, cause)``.

        Two concurrent rollouts of one task must not build its environment together, which E2B refuses. A task with
        prepared images has nothing to build (``TaskRolloutRunner.builds_environment_first``). A group with a larger
        index than the group that started a failed or cancelled build starts a new build.
        """
        if not self.runner.builds_environment_first(task_path):
            return "", None
        attempt = self.builds.get(task_path)
        if attempt is None or (
            group_index > attempt[0] and attempt[1].done() and (attempt[1].cancelled() or attempt[1].result()[0])
        ):
            attempt = group_index, asyncio.ensure_future(self.on_own_loop(self.build(task_path)))
            self.builds[task_path] = attempt
        # An aborted rollout must not cancel a build that other rollouts wait for.
        return await await_shared(attempt[1])

    async def build(self, task_path: Path) -> tuple[str, str | None]:
        try:
            error = await self.runner.build_task_environment(task_path, asyncio.Semaphore(1))
        # Harbor and the provider's SDK raise their own types, and one task's build must not stop the other tasks.
        except Exception as exc:
            return str(exc) or type(exc).__name__, self.noted_cause(sandbox_exception_cause(exc))
        if error:
            return error, "sandbox_start_failed"
        return "", None

    async def rollout(
        self, task: str, task_path: Path, group_index: int, sampling_params: Mapping[str, Any] | None
    ) -> RolloutFields:
        """Run and assemble one rollout on this thread's own loop."""
        reuse = PromptReuse()
        try:
            # The trial's own chat records how the rollout's last call ended, apart from the session's other rollouts.
            trial = TrialEngineChat(self.chat, sampling_params or {}, reuse)
            with ChatEndpoint(trial, self.endpoint.captures) as endpoint:
                rollout = await self.runner.run_async(task_path, inference_url=endpoint.url)
        # Harbor and the agent raise their own types, and one rollout must not stop the Slime rollout's other samples.
        except Exception as exc:
            logger.warning("a rollout of task %s failed", task, exc_info=True)
            return self.finish(
                task,
                group_index,
                RolloutFields.removed(f"the rollout raised: {exc!r}", self.top_k),
                None,
                cause=self.noted_cause(sandbox_exception_cause(exc)),
                reuse=reuse,
            )
        rollout = task_rollouts.training_rollout(rollout)
        if rollout.reward is None:
            return self.finish(
                task,
                group_index,
                RolloutFields.removed(rollout.error, self.top_k),
                None,
                cause=self.noted_cause(training_rollout_failure_cause(rollout)),
                reuse=reuse,
            )
        reward = rollout.reward
        rows = rollout_rows(rollout, task, self.assembly, self.source.job_id)
        fields = assembled_fields(rollout, rows, self.top_k, context_refused=trial.context_refused)
        if fields is None:
            if reward is None:
                error = NO_VERIFIER_REWARD_ERROR
            else:
                error = rollout.error or "the rollout's model calls do not assemble into a sample"
            return self.finish(task, group_index, RolloutFields.removed(error, self.top_k), reward, reuse=reuse)
        return self.finish(task, group_index, fields, reward, reuse=reuse)

    def finish(
        self,
        task: str,
        group_index: int,
        fields: RolloutFields,
        reward: float | None,
        cause: str | None = None,
        reuse: PromptReuse | None = None,
    ) -> RolloutFields:
        """Append the rollout's result and return ``fields`` unchanged.

        Store None for a failed trial or a completed trial without a verifier score. A scored trial retains its
        numeric reward even when its tokens could not be assembled into a sample. When ``fields.is_removed`` is
        False, ``cause`` must be None. ``reuse`` is that of the rollout's calls, or None for one that made none.
        """
        result = TaskRolloutResult(
            self.source.token,
            task,
            group_index,
            reward,
            not fields.is_removed,
            fields.error,
            cause,
            len(fields.rows),
            reusable_tokens=0 if reuse is None else reuse.reusable_tokens,
            recomputed_tokens=0 if reuse is None else reuse.recomputed_tokens,
        )
        with self.results_lock:
            append_rollout_row(self.results_directory, result.to_record())
        return fields

    def noted_cause(self, cause: str) -> str:
        """Return ``cause``, and lower the session's slots when it is a refusal for want of capacity. The work that met
        the refusal calls it, while it still holds its slot."""
        if cause == "sandbox_capacity":
            limit = self.slot_limit.refused()
            logger.info("the task job runs at most %d of %d rollouts now", limit, self.slot_limit.maximum)
        return cause

    async def take_slot(self) -> None:
        async with self.next_slot:
            while True:
                if self.closed:
                    raise SessionClosedError("the session closed before the work had a slot")
                if self.slot_limit.take():
                    break
                self.slot_freed.clear()
                # A limit that is due to rise frees a slot without an event.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.slot_freed.wait(), SLOT_LOOK_S)
            self.slot_limit.start()

    async def on_own_loop(self, work: Coroutine[Any, Any, ResultT]) -> ResultT:
        """Await ``work`` in a slot, on a new event loop on one of the session's threads, without blocking the calling
        loop.

        A cancel of this call cancels ``work`` and waits for its cleanup. Without a slot yet, ``work`` never starts.
        """
        try:
            await self.take_slot()
        except BaseException:
            work.close()
            raise
        try:
            return await self.on_a_thread(work)
        finally:
            self.slot_limit.free()
            self.slot_freed.set()

    async def on_a_thread(self, work: Coroutine[Any, Any, ResultT]) -> ResultT:
        from reef.harness.harbor.event_loops import end_rollout_loop

        loop = asyncio.new_event_loop()
        task = loop.create_task(work)

        def run() -> ResultT:
            try:
                return loop.run_until_complete(task)
            finally:
                end_rollout_loop(loop)

        finished = asyncio.get_running_loop().run_in_executor(self.threads, run)

        def cancel_work() -> None:
            # The loop ended meanwhile when the rollout has just finished, and there is nothing to cancel.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

        return await run_to_end(finished, on_cancel=cancel_work)


def rollout_context_tokens(args: SlimeArguments) -> int | None:
    """The tokens of one rollout call's prompt and reply together, or None when neither limit below is set.

    It is the smaller of Slime's ``--rollout-max-context-len`` and the engines' ``--sglang-context-length``, each
    when set, as Slime's own agent adapters bound a call. An engine limit that neither names stays unknown here; the
    engine chat turns the engine's refusal into the same context refusal.
    """
    limits = [limit for limit in (args.rollout_max_context_len, args.sglang_context_length) if limit is not None]
    return min(limits, default=None)


#: The session of the job run that the save root's record names, by its token: at most one, in the rollout manager.
SESSIONS: dict[str, HarborRolloutSession] = {}
#: The job directories whose trials this process has run. It stops those itself, so only the trials that a directory
#: held before belong to a killed process.
OWN_JOB_DIRECTORIES: set[str] = set()


def remove_killed_trials(source: TaskJobSource) -> None:
    """Remove the Docker sandboxes that an earlier rollout manager of the job left running when it was killed.

    Only one driver of a job runs at a time, so no live process runs the trials that the job's directory already holds.
    """
    if source.harbor.sandbox != "docker" or source.job_directory in OWN_JOB_DIRECTORIES:
        return
    OWN_JOB_DIRECTORIES.add(source.job_directory)
    trials = rollout_directory(source) / "lab" / "trials"
    if trials.is_dir():
        # Imported here: only a live Harbor session needs Harbor's Docker environment.
        from reef.execution.sandbox.docker_leftovers import remove_leftover_trials

        remove_leftover_trials([trial.name for trial in trials.iterdir()])


def rollout_directory(source: TaskJobSource) -> Path:
    """The work directory of the job's rollouts."""
    return Path(source.job_directory) / "rollouts"


def task_session(args: SlimeArguments, token: str) -> HarborRolloutSession | None:
    """The session of the job run ``token``, or None when a newer run replaced its record.

    A new token closes the previous run's session. Slime calls the generate function on one event loop, so this
    function has one caller at a time.
    """
    session = SESSIONS.get(token)
    if session is not None:
        return session
    record = read_json(save_root(args.save_hf) / DATASET_FILE)
    if record is None or record["token"] != token:
        return None
    for previous in SESSIONS.values():
        previous.close()
    SESSIONS.clear()
    model = args.hf_checkpoint
    if model is None:
        raise RuntimeError("a task job's rollouts need the --hf-checkpoint of the scenario's model")
    source = TaskJobSource.from_record(record)
    remove_killed_trials(source)
    top_k = head_count(args)
    chat = EngineChat(
        f"http://{args.sglang_router_ip}:{args.sglang_router_port}",
        model_path=model,
        timeout_s=source.timeout_seconds,
        runtime_load_id=f"slime:{source.job_id}",
        distribution={
            "temperature": args.rollout_temperature,
            "top_p": args.rollout_top_p,
            "top_k": args.rollout_top_k,
        },
        max_response_tokens=args.rollout_max_response_len,
        max_context_tokens=rollout_context_tokens(args),
        topk_logprobs=top_k,
        template_kwargs=args.apply_chat_template_kwargs,
        continue_aborted=overlaps_training(args),
    )
    SESSIONS[token] = HarborRolloutSession(source, chat=chat, model=model, top_k=top_k)
    return SESSIONS[token]


async def generate_task_rollout(
    args: SlimeArguments, sample: Any, sampling_params: dict[str, Any]
) -> list[SlimeSample]:
    """Slime's generate function of a task job's prompt: run one Harbor rollout of its task, and give its samples.

    Use sampling_params for this trial's model calls. The result holds one sample for each training row of the rollout,
    made from ``sample`` (``apply_rollout``). Each has its reward, so Slime calls no reward model.
    """
    session = task_session(args, sample.metadata["token"])
    if session is None:
        fields = RolloutFields.removed(DRIVER_REPLACED_ERROR, head_count(args))
    else:
        fields = await session.run(
            sample.metadata["task"], Path(sample.metadata["path"]), sample.group_index, sampling_params
        )
    return apply_rollout(sample, fields, action_discount=action_discount(args))


# Slime cancels the task of a request-abortable generate function on abort, instead of aborting the engines' requests:
# Harbor's agent would retry a request that the engines abort.
generate_task_rollout.abort_mode = "request"  # type: ignore[attr-defined]


__all__ = [
    "GENERATE_FUNCTION_PATH",
    "HarborRolloutSession",
    "check_task_job_options",
    "check_weights_age_limit",
    "generate_task_rollout",
    "overlaps_training",
]
