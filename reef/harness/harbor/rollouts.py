"""Run rollouts of Harbor task directories with a Harbor agent through Reef, and report each scored rollout.

The agent's model calls go through Reef's capture proxy, so every inference is a record on the service
and its receipt comes back here. When the verifier scores the rollout, one report goes to
``/reef/report``: the reward as the score, the receipts as the references, and the task's name, path
and digest under ``metadata.task``. A recipe's round registers those records as training
samples the way it does for any report. The agent is the caller's choice: any name Harbor knows
(``terminus-2`` unless told otherwise) or an import path, with the served model and the proxy filled
into the ``{model}``, ``{base_url}`` and ``{api_key}`` placeholders of its configuration. The base URL
includes the trial's private route. The proxy listens on the host's loopback, which an agent running
in the host process reaches; an agent that runs
inside the task container (Harbor's installed agents) needs ``agent_host``, an address of this host the
container can reach, and the proxy then listens on every interface.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import sys
import threading
import urllib.parse
import urllib.request
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from reef_client.client import ReefClient, ReefClientError

from reef.core.cancellation import await_shared
from reef.core.errors import InternalError, inference_aborted
from reef.core.evaluation.policy import PolicyHarness, PolicyModel, RolloutRequest, RolloutRunner
from reef.core.plain_files import read_plain_text
from reef.core.tasks.harbor import HarborTaskError, primary_reward, read_harbor_task
from reef.core.tasks.split import TaskSplitError, manifest_task_paths
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.remote import REMOTE_TASK_ENVIRONMENTS
from reef.execution.sandbox.task_environment import HarborEnvironmentConfig, environment_config
from reef.harness.capture import CaptureObserver, SharedCaptureProxy
from reef.protocol.base import finite_float
from reef.protocol.evaluation.scores import RolloutScore
from reef.protocol.samples.generator import RolloutTurn, TaskRollout

#: Terminus 2 with its model and endpoint left to the binding, the same placeholders the adapter descriptors use.
#: LiteLLM routes to api_base only under a provider prefix and strips it before the call, so Reef sees the model name.
DEFAULT_AGENT: Mapping[str, object] = {
    "name": "terminus-2",
    "model_name": "openai/{model}",
    "kwargs": {"api_base": "{base_url}/v1", "llm_kwargs": {"api_key": "{api_key}"}},
}
#: The import path of Terminus 2 whose run ends for the verifier when its context is full, instead of failing
#: (``ContextEndedTerminus2``). It takes the configuration of ``DEFAULT_AGENT``.
CONTEXT_ENDED_TERMINUS = "reef.harness.harbor.terminus:ContextEndedTerminus2"
#: A placeholder for SDKs that require a key. The trial's private URL authorizes access to the proxy.
PLACEHOLDER_API_KEY = "reef"
#: The file of a task directory that holds the task's own extra instructions.
TASK_EXTRA_INSTRUCTIONS_FILE = "extra_instructions.md"
#: A label rides every call as an ``x-reef-tag-<name>`` header; the service keeps the name in lower case.
LABEL_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
RESERVED_LABELS = ("task", "rollout")

ResultT = TypeVar("ResultT")


class TaskRolloutError(InternalError, RuntimeError):
    """A task's rollout could not run, or could not be reported."""


@dataclass(frozen=True)
class RolloutRow:
    """What one rollout came back with: the verifier's rewards, an error text, and where the trial is."""

    rewards: Mapping[str, float]
    error: str = ""
    trial_uri: str | None = None


class TaskLab(ABC):
    """What runs one rollout of a Harbor task under one agent: reef-eval's Lab, behind an interface a test can stand in for.

    ``run`` runs one rollout of a task. ``build_environment`` starts the task's environment and stops it, with no
    agent run and no verifier, so the environment's build (an image, a template) exists before the task's
    rollouts start; it returns the error that stopped the start, or "" when the environment started.
    """

    @abstractmethod
    async def run(
        self,
        task_path: Path,
        agent: Mapping[str, object],
        *,
        key: str,
        tags: Mapping[str, str],
        overrides: Mapping[str, object],
    ) -> RolloutRow: ...

    @abstractmethod
    async def build_environment(self, task_path: Path, *, overrides: Mapping[str, object]) -> str: ...


class ReefEvalLab(TaskLab):
    """reef-eval's Lab under ``work_dir``: Harbor trials under ``trials/``, results in ``results.sqlite``.

    ``build_environment`` runs Harbor's ``install_only`` trial of its nop agent: Harbor starts the task's
    environment, sets up the agent, which does nothing, and stops the environment.
    Several threads of one process can run trials at the same time, each on its own event loop.
    """

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = Path(work_dir)

    async def run(
        self,
        task_path: Path,
        agent: Mapping[str, object],
        *,
        key: str,
        tags: Mapping[str, str],
        overrides: Mapping[str, object],
    ) -> RolloutRow:
        try:
            from reef_eval import Lab
        except ImportError as exc:
            raise TaskRolloutError(
                "running rollouts needs reef-eval, a dependency of reef-infra; reinstall reef-infra"
            ) from exc
        # litellm takes a second or more to import, so a process imports it with its first trial.
        from reef.harness.harbor.event_loops import use_rollout_loops

        use_rollout_loops()
        # A Lab binds its asyncio primitives to the loop of its first use, so every rollout gets its own Lab.
        # reef-eval types each override by name; the caller's mapping passes through as it is.
        options: dict[str, Any] = dict(overrides)
        row = await Lab(self.work_dir).run(str(task_path), dict(agent), tags=dict(tags), key=key, **options)
        row_tags = dict(row.tags)
        rewards = {str(name): float(value) for name, value in dict(row.rewards).items()}
        return RolloutRow(rewards=rewards, error=str(row_tags.get("error") or ""), trial_uri=row.uri)

    async def build_environment(self, task_path: Path, *, overrides: Mapping[str, object]) -> str:
        row = await self.run(
            task_path, {"name": "nop"}, key=uuid.uuid4().hex, tags={}, overrides={**overrides, "install_only": True}
        )
        return row.error


async def stop_tasks(tasks: Sequence[asyncio.Task[Any]]) -> None:
    """Cancel those of ``tasks`` that still run and wait for their cleanup. A task that a cancel has already reached,
    such as the cancel of a ``gather`` that awaits it, gets no second one, which would interrupt its cleanup. A cancel
    of this call raises after that cleanup, so it does not interrupt a trial that stops its sandbox; a second cancel
    does."""
    for task in tasks:
        if not task.cancelling():
            task.cancel()
    cleanup = asyncio.gather(*tasks, return_exceptions=True)
    try:
        await await_shared(cleanup)
    except asyncio.CancelledError:
        await cleanup
        raise


async def with_logging_flushed(work: Awaitable[ResultT]) -> ResultT:
    """Await ``work``, the trials of a loop, and then their logging callbacks, also when ``work`` raises
    (``flush_logging_callbacks``). Return what ``work`` returned. The loops are made ready first
    (``use_rollout_loops``), so the wait also covers the callbacks of a lab that does not make them ready itself."""
    # Imported here for the same reason as in ``ReefEvalLab.run``.
    from reef.harness.harbor.event_loops import flush_logging_callbacks, use_rollout_loops

    use_rollout_loops()
    try:
        return await work
    finally:
        await flush_logging_callbacks()


#: The file under the agent's log directory that holds the command's exit code and output. ``AdapterAgent`` writes it.
#: The exit code is None for a command that did not end, such as one that a time limit stopped.
COMMAND_FILE = "command.json"


def trial_exception_type(trial_uri: str | None) -> str | None:
    """The class name of the error that ended a local trial, as Harbor's result file records it; None for a trial
    that ended without an error, for a trial that is not local, and for a trial with no result file."""
    if not trial_uri or not trial_uri.startswith("file://"):
        return None
    # The URI is percent-encoded (Path.as_uri), so a work dir with a space or a non-ASCII name needs decoding.
    result_path = Path(urllib.request.url2pathname(urllib.parse.urlparse(trial_uri).path)) / "result.json"
    # A trial whose harbor process was killed has no result file.
    if not result_path.is_file():
        return None
    exception = json.loads(result_path.read_text(encoding="utf-8"))["exception_info"]
    return None if exception is None else str(exception["exception_type"])


def verifier_timed_out(trial_uri: str | None) -> bool:
    """Whether Harbor's result file for a local trial records that its verifier ran past its timeout. A trial with no
    result file stays unscored."""
    return trial_exception_type(trial_uri) == "VerifierTimeoutError"


def agent_command_exit(trial_uri: str | None) -> str:
    """How the agent's command of a local trial ended: its exit code and the end of its output, or "" for a trial
    that is not local, whose agent wrote no ``COMMAND_FILE`` or whose command did not end."""
    if not trial_uri or not trial_uri.startswith("file://"):
        return ""
    command_path = Path(urllib.request.url2pathname(urllib.parse.urlparse(trial_uri).path)) / "agent" / COMMAND_FILE
    text = read_plain_text(command_path)
    if text is None:
        return ""
    command = json.loads(text)
    if command["exit_code"] is None:
        return ""
    output = str(command["stderr"] or command["stdout"]).strip()
    return f"its command exited {command['exit_code']}: {output[-500:] or 'no output'}"


def bound_agent(agent: Mapping[str, object], *, model: str, base_url: str, api_key: str) -> dict[str, object]:
    """The agent configuration with ``{model}``, ``{base_url}`` and ``{api_key}`` filled in wherever they sit."""
    values = {"{model}": model, "{base_url}": base_url, "{api_key}": api_key}

    def fill(value: object) -> object:
        if isinstance(value, str):
            for placeholder, replacement in values.items():
                value = value.replace(placeholder, replacement)
            return value
        if isinstance(value, Mapping):
            return {str(name): fill(item) for name, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [fill(item) for item in value]
        return value

    return {str(name): fill(item) for name, item in agent.items()}


def checked_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """Labels as the service stores them: lower case names of header token characters, printable ASCII values."""
    checked: dict[str, str] = {}
    for raw_name, raw_value in labels.items():
        name = str(raw_name).strip().lower()
        value = str(raw_value).strip()
        if LABEL_NAME.fullmatch(name) is None:
            raise TaskRolloutError(
                f"label name {raw_name!r} must be letters, digits, '_', '.' or '-' (it rides as a header)"
            )
        if name in RESERVED_LABELS:
            raise TaskRolloutError(f"label {name!r} is the rollout runner's own tag; choose another name")
        if not value or not value.isascii() or not value.isprintable():
            raise TaskRolloutError(f"label {name!r} needs a non-empty printable ASCII value, not {raw_value!r}")
        checked[name] = value
    return checked


def rollout_reward(rewards: Mapping[str, float]) -> float | None:
    """The verifier's primary reward (``primary_reward``); None when it names none or wrote nothing finite."""
    return finite_float(primary_reward(rewards))


def missing_reward_error(rewards: Mapping[str, object]) -> str | None:
    """The error when ``rewards`` has entries without Harbor's primary ``reward`` entry, else None."""
    if rewards and primary_reward(rewards) is None:
        return f"the verifier wrote {', '.join(sorted(rewards))} and no reward entry"
    return None


def task_identity(task_path: Path) -> dict[str, str]:
    """What names the task in a report: its directory name and path, plus the reef digest when it carries one."""
    identity = {"name": task_path.name, "path": str(task_path)}
    # A task that reef.core.tasks did not write has no digest; the name and the path still identify it.
    with contextlib.suppress(HarborTaskError):
        identity["digest"] = read_harbor_task(task_path).digest
    return identity


def call_aborted(response: Mapping[str, object]) -> bool:
    """Whether the captured ``response`` of a model call reports an engine abort: ``inference_aborted``, or an OpenAI
    response (``object`` ``response``) with ``status`` ``cancelled``, which is how vLLM ends an aborted one."""
    return inference_aborted(response) or (
        response.get("object") == "response" and response.get("status") == "cancelled"
    )


def unanswered_ending(turn: Mapping[str, object]) -> str:
    """How a captured call that answered 200 but is not ``answered`` ended: an engine abort, or no complete answer."""
    response = turn.get("response")
    if isinstance(response, Mapping) and call_aborted(response):
        return "answered 200 and the engine aborted it"
    return "answered 200 and ended without a complete answer"


def call_failure(turns: Sequence[Mapping[str, object]]) -> str:
    """Why no model call got a receipt: the count of failed calls and what the service answered the first one.

    A failed call is one without a receipt or not ``answered`` (``call_answered``).
    """
    failed = [turn for turn in turns if not turn["answered"] or not turn.get("receipt")]
    if not failed:
        return ""
    first = failed[0]
    if first.get("status") == 200 and not first["answered"]:
        return f"{len(failed)} model calls failed; the first {unanswered_ending(first)}"
    response = first.get("response")
    if isinstance(response, Mapping):
        error = response.get("error")
        message = error.get("message") if isinstance(error, Mapping) else error
        detail = str(message) if message else json.dumps(response)[:200]
    else:
        detail = str(response or "no body")[:200]
    return f"{len(failed)} model calls failed; the first answered {first.get('status')}: {detail}"


def unrecorded_call_failure(turns: Sequence[Mapping[str, object]]) -> str:
    """Why no model call of a rollout answered: the count of calls not ``answered`` and the first answer."""
    failed = [turn for turn in turns if not turn["answered"]]
    if not failed:
        return "the agent made no model call"
    first = failed[0]
    if first.get("status") == 200:
        return f"{len(failed)} model calls failed; the first {unanswered_ending(first)}"
    response = first.get("response")
    detail = json.dumps(response)[:200] if isinstance(response, Mapping) else str(response or "no body")[:200]
    return f"{len(failed)} model calls failed; the first answered {first.get('status')}: {detail}"


def task_directory_stamp(task_path: Path) -> tuple[tuple[str, int, int], ...] | None:
    """Sorted ``(relative_path, mtime_ns, size)`` entries for all files and directories in ``task_path``, or ``None`` if unreadable."""
    if not (task_path / "task.toml").is_file():
        return None
    entries: list[tuple[str, int, int]] = []
    pending: list[Path] = [task_path]
    try:
        while pending:
            current = pending.pop()
            with os.scandir(current) as children:
                for child in children:
                    child_path = Path(child.path)
                    if child.is_dir(follow_symlinks=False):
                        entries.append((f"{child_path.relative_to(task_path).as_posix()}/", -1, 0))
                        pending.append(child_path)
                    else:
                        info = child.stat(follow_symlinks=False)
                        entries.append((child_path.relative_to(task_path).as_posix(), info.st_mtime_ns, info.st_size))
    except OSError:
        return None
    entries.sort()
    return tuple(entries)


class TaskRolloutRunner(RolloutRunner[TaskRollout]):
    """Runs rollouts of task directories with one agent against one Reef scenario, and reports every scored rollout.

    This is the Harbor agent runner of ``RolloutRunner``. It runs the harness ``harness``, the Harbor agent with
    no plugin, and the model ``policy_model``, which ``reef_url`` serves: ``model``, with the LoRA adapter
    ``model_adapter`` when it is given. A request names a task directory, and ``run_rollouts`` runs up to
    ``concurrency`` rollouts at a time. ``capture_observer``, when set, gets each model call of each rollout as it
    lands, failed calls too (``CaptureObserver``).

    ``reef_url`` and ``model`` are None together, for an agent that calls no model, such as Harbor's ``oracle`` and
    ``nop``. Then the runner starts no capture proxy, a rollout without a model call is no failure, and
    ``is_unrecorded`` must be True: no record exists that a report could name.

    An unrecorded rollout (``is_unrecorded``) keeps the bodies of its answered calls as its ``turns`` while
    ``keeps_turns``. Without ``keeps_turns``, its proxy keeps no request body and no answered response body, and its
    ``turns`` are empty. ``keeps_turns`` changes nothing for a recorded rollout. In every mode, a call is answered
    when ``call_answered`` is true for it: HTTP 200 and a reply that reached its terminal event.

    ``builds_templates`` false makes each trial and each environment build of an ``e2b`` runner start only from
    templates that exist (``environment_config``); a runner on another environment refuses it. ``task_images`` gives
    each trial of an ``e2b`` runner the prepared images of its task (``TaskImages.for_task``), which only a trusted
    caller gives; a runner on another environment refuses it.

    Each trial's agent gets the task's instruction, then the content of each file of ``extra_instruction_paths``,
    then the content of the task's own ``extra_instructions.md`` when the task directory has one, with a blank line
    between them. The runner reads each file once for a rollout and gives the texts to Harbor, so the rollout holds
    the texts that its agent received (``TaskRollout.extra_instructions``). A file that is empty or is not UTF-8
    text fails the rollout's run with ``TaskRolloutError``.
    """

    def __init__(
        self,
        *,
        reef_url: str | None,
        scenario: str,
        model: str | None,
        work_dir: Path,
        model_adapter: str | None = None,
        token: str | None = None,
        agent: Mapping[str, object] | None = None,
        agent_host: str | None = None,
        environment: str = "docker",
        labels: Mapping[str, str] | None = None,
        extra_instruction_paths: Sequence[Path] = (),
        is_reporting: bool = True,
        is_unrecorded: bool = False,
        lab: TaskLab | None = None,
        verifier_timeout_reward: float | None = None,
        concurrency: int = 1,
        capture_observer: CaptureObserver | None = None,
        keeps_turns: bool = True,
        builds_templates: bool = True,
        task_images: TaskImages | None = None,
    ) -> None:
        calls_model = reef_url is not None or model is not None
        for label, value in (
            ("scenario", scenario),
            ("environment", environment),
            *((("reef_url", reef_url), ("model", model)) if calls_model else ()),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TaskRolloutError(f"{label} must be a non-empty string")
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise TaskRolloutError("concurrency must be an integer of at least 1")
        if is_unrecorded and is_reporting:
            raise TaskRolloutError("an unrecorded rollout reports nothing")
        if not calls_model and (not is_unrecorded or model_adapter is not None):
            raise TaskRolloutError("a rollout without a model is unrecorded and names no model adapter")
        if agent_host is not None and (not isinstance(agent_host, str) or not agent_host.strip()):
            raise TaskRolloutError("agent_host must be a non-empty host name or address")
        if not builds_templates and environment != "e2b":
            raise TaskRolloutError(f"only an e2b runner can refuse to build templates, not a {environment!r} runner")
        if task_images is not None and environment != "e2b":
            raise TaskRolloutError(f"only an e2b runner starts prepared images, not a {environment!r} runner")
        self.reef_url = "" if reef_url is None else reef_url.rstrip("/")
        self.scenario = scenario
        self.model = model
        # The model that reef_url serves, which every request must name; None for an agent that calls no model.
        self.policy_model = None if model is None else PolicyModel(model, model_adapter)
        self.token = token
        self.work_dir = Path(work_dir)
        self.agent: dict[str, object] = dict(agent) if agent is not None else dict(DEFAULT_AGENT)
        if not (self.agent.get("name") or self.agent.get("import_path")):
            raise TaskRolloutError("agent must carry a Harbor agent name or an import_path")
        self.agent_host = agent_host
        self.application_overlay: Path | None = None
        self.offline_agent = False
        self.environment = environment
        self.labels = checked_labels(dict(labels or {}))
        for path in extra_instruction_paths:
            if not Path(path).is_file():
                raise TaskRolloutError(f"extra instruction file {path} does not exist")
        self.extra_instruction_paths = tuple(Path(path) for path in extra_instruction_paths)
        # A measurement run (an arm run for its reward alone) keeps its rollouts out of the training data.
        self.is_reporting = is_reporting
        # An unrecorded rollout: Reef keeps no record of its calls, and the rollout keeps their turns.
        self.is_unrecorded = is_unrecorded
        self.keeps_turns = keeps_turns
        # The reward for a rollout whose verifier ran past its timeout; None leaves such a rollout unscored.
        self.verifier_timeout_reward = verifier_timeout_reward
        self.concurrency = concurrency
        self.capture_observer = capture_observer
        self.builds_templates = builds_templates
        self.task_images = task_images
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.lab: TaskLab = lab if lab is not None else ReefEvalLab(self.work_dir / "lab")
        self.client = ReefClient(self.reef_url, token=token)
        self.task_identities: dict[str, tuple[tuple[tuple[str, int, int], ...], dict[str, str]]] = {}
        self.task_identities_lock = threading.Lock()
        self.shared_proxy: SharedCaptureProxy | None = None
        self.shared_proxy_lock = threading.Lock()
        self.shared_proxy_users = 0

    def cached_task_identity(self, task_path: Path) -> dict[str, str]:
        """``task_identity``, whose digest is read again only when the task directory changed. The name and the path are
        always the ones of ``task_path`` itself."""
        cache_key = os.path.abspath(task_path)
        stamp = task_directory_stamp(task_path)
        with self.task_identities_lock:
            cached = self.task_identities.get(cache_key)
            if cached is not None and stamp is not None and cached[0] == stamp:
                return {**cached[1], "name": task_path.name, "path": str(task_path)}
        identity = task_identity(task_path)
        # A read that failed gives no digest and can succeed later, also when the directory stays as it is.
        if stamp is not None and "digest" in identity:
            with self.task_identities_lock:
                self.task_identities[cache_key] = (stamp, identity)
        return dict(identity)

    @contextlib.contextmanager
    def shared_capture_proxy(self) -> Iterator[SharedCaptureProxy]:
        """Keep one ``SharedCaptureProxy`` running while one or more trials or batches share it."""
        with self.shared_proxy_lock:
            if self.shared_proxy is None:
                proxy = SharedCaptureProxy(listen_host="0.0.0.0" if self.agent_host else "127.0.0.1")
                proxy.start()
                self.shared_proxy = proxy
            else:
                proxy = self.shared_proxy
            self.shared_proxy_users += 1
        try:
            yield proxy
        finally:
            to_stop: SharedCaptureProxy | None = None
            with self.shared_proxy_lock:
                self.shared_proxy_users -= 1
                if self.shared_proxy_users == 0 and self.shared_proxy is not None:
                    to_stop = self.shared_proxy
                    self.shared_proxy = None
            if to_stop is not None:
                to_stop.stop()

    def close(self) -> None:
        """Stop the shared capture proxy if it is still running."""
        with self.shared_proxy_lock:
            to_stop = self.shared_proxy
            self.shared_proxy = None
            self.shared_proxy_users = 0
        if to_stop is not None:
            to_stop.stop()

    def __enter__(self) -> TaskRolloutRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def agent_name(self) -> str:
        return str(self.agent.get("name") or self.agent.get("import_path"))

    @property
    def harness(self) -> PolicyHarness:
        """The harness that every request must name: the Harbor agent, with no plugin."""
        return PolicyHarness(self.agent_name)

    def run(self, task_path: Path) -> TaskRollout:
        """Run one rollout of a task directory and report it when the verifier scored it."""
        return asyncio.run(with_logging_flushed(self.run_async(task_path)))

    def run_rollouts(
        self, requests: Sequence[RolloutRequest], *, group_size: int = 1, admit_next: Callable[[], bool] | None = None
    ) -> list[TaskRollout]:
        """Run one rollout of each request's task directory, ``concurrency`` at a time, in request order.

        When supplied, check ``admit_next`` in a free slot before starting each group of ``group_size`` requests
        after the first. A false result closes admission. All admitted groups finish in full.
        """

        async def run_all() -> list[TaskRollout]:
            return await self.run_rollouts_async(
                requests, asyncio.Semaphore(self.concurrency), group_size=group_size, admit_next=admit_next
            )

        return asyncio.run(with_logging_flushed(run_all()))

    async def run_rollouts_async(
        self,
        requests: Sequence[RolloutRequest],
        slots: asyncio.Semaphore,
        *,
        group_size: int = 1,
        admit_next: Callable[[], bool] | None = None,
    ) -> list[TaskRollout]:
        """``run_rollouts`` in a running event loop: each rollout holds one of ``slots`` while it runs.

        On a remote environment (``REMOTE_TASK_ENVIRONMENTS``), a task directory that two or more requests name
        gets one ``TaskLab.build_environment`` first, which holds one slot, and the task's rollouts start when it
        ends. So they never build the task's environment at the same time, which E2B refuses: it cancels all but one
        build of a template. Without an admission cutoff, other tasks can use slots while copies wait for a build.
        With a cutoff, admitted requests reserve their slots through the build so later groups cannot jump the queue.
        A failed build is tried once more, since a
        sandbox create can fail for a moment while the template is fine. When the second build fails too, no rollout
        of the task runs: each comes back as an infrastructure failure with the build's error. Docker needs no build
        first: Harbor builds one Docker image at a time. Two calls that run the same task at once can still build its
        template together. A task with prepared images gets no build first (``builds_environment_first``).

        Raise ``ValueError`` before any rollout runs when a request names another harness or model than this
        runner's, a record directory, or a task that ``task_images`` does not list: Harbor keeps each trial under
        ``work_dir``. Raise ``TaskRolloutError`` before any rollout runs when a request's task directory has no
        ``task.toml``. When a rollout raises, cancel the other rollouts and builds, wait for their cleanup, and raise
        its error.
        """
        if group_size <= 0 or len(requests) % group_size:
            raise ValueError("rollout requests must form whole groups of a positive size")
        for request in requests:
            if request.harness != self.harness:
                raise ValueError(f"this runner runs the Harbor agent {self.agent_name!r} with no plugin")
            if request.model != self.policy_model:
                raise ValueError(f"this runner serves {self.policy_model or 'no model'}, not {request.model}")
            if request.record_dir is not None:
                raise ValueError("this runner keeps each trial under its work_dir, not in a request's record_dir")
            if not (Path(request.task) / "task.toml").is_file():
                raise TaskRolloutError(f"{request.task} is not a Harbor task directory: no task.toml")
            if self.task_images is not None:
                # The lookup raises for a task that the images do not list, before any rollout or build starts.
                self.task_images.for_task(Path(request.task))
        task_paths = [Path(request.task) for request in requests]
        build_task_paths = {
            task_path: count
            for task_path, count in Counter(task_paths).items()
            if count > 1 and self.builds_environment_first(task_path)
        }
        builds: dict[Path, asyncio.Task[str]] = {}

        pending = iter(enumerate(task_paths))
        results: list[TaskRollout | None] = [None] * len(task_paths)
        closed = False

        async def run_one() -> None:
            nonlocal closed
            # Take the next request only after acquiring a slot. No await separates the admission check
            # and the decision to launch. A slow rollout therefore holds just its own slot.
            async with slots:
                if closed:
                    return
                index, task_path = next(pending)
                if admit_next is not None and index and index % group_size == 0 and not admit_next():
                    closed = True
                    return
                if task_path not in build_task_paths:
                    results[index] = await self.run_async(task_path)
                    return
                if admit_next is not None:
                    # Every admitted request keeps its slot until completion, even when another request
                    # owns the build. The shared build runs in its owner's slot, so it never waits for us.
                    if task_path not in builds:
                        builds[task_path] = asyncio.create_task(
                            self.build_task_environment(task_path, asyncio.Semaphore(1))
                        )
                    results[index] = await run_built(task_path, await builds[task_path])
                    return

            # Eager builds use the shared semaphore themselves, so wait for them outside the pool.
            build_error = await builds[task_path]
            async with slots:
                results[index] = await run_built(task_path, build_error)

        async def run_built(task_path: Path, build_error: str) -> TaskRollout:
            if build_error:
                return TaskRollout(
                    task_path=task_path,
                    name=task_path.name,
                    rollout_id=uuid.uuid4().hex,
                    reward=None,
                    rewards={},
                    error=f"the environment of {task_path.name} did not start: {build_error}",
                    receipts=(),
                    failed_calls=0,
                    report_agent_record_ids=(),
                    trial_uri=None,
                )
            return await self.run_async(task_path)

        with contextlib.nullcontext() if self.policy_model is None else self.shared_capture_proxy():
            # The builds start once the capture proxy runs, so a proxy that does not start leaves no build behind.
            if admit_next is None:
                for task_path in build_task_paths:
                    builds[task_path] = asyncio.create_task(self.build_task_environment(task_path, slots))
            rollouts = [asyncio.create_task(run_one()) for _ in task_paths]
            try:
                await asyncio.gather(*rollouts)
                return [result for result in results if result is not None]
            finally:
                # When one rollout raises, the batch has no result: the others stop before the caller goes on.
                await stop_tasks([*rollouts, *builds.values()])

    def trial_environment(self, task_path: Path) -> HarborEnvironmentConfig:
        """The environment config of each trial and environment build of the task at ``task_path``: the time limits
        of this runner's agent, its template rule, and the task's prepared images (``environment_config``)."""
        return environment_config(
            self.environment,
            task_path,
            self.agent,
            builds_templates=self.builds_templates,
            offline_agent=self.offline_agent,
            prepared_images=() if self.task_images is None else self.task_images.for_task(task_path),
        )

    def builds_environment_first(self, task_path: Path) -> bool:
        """Whether the rollouts of the task at ``task_path`` wait for one environment build first
        (``build_task_environment``): on a remote environment, for a task without prepared images. A prepared image
        needs no build, and a rollout does not wait for an optional start of its environment. A task that
        ``task_images`` does not list builds first, and its build fails (``trial_environment``)."""
        if self.environment not in REMOTE_TASK_ENVIRONMENTS:
            return False
        return self.task_images is None or not self.task_images.has_images(task_path)

    async def build_task_environment(self, task_path: Path, slots: asyncio.Semaphore) -> str:
        """Start and stop the task's environment, holding one of ``slots``: "", or the error of the second failed try.

        The build gets the environment config of the task's rollouts (``trial_environment``).
        """
        error = ""
        environment = self.trial_environment(task_path)
        for _ in range(2):
            async with slots:
                error = await self.lab.build_environment(task_path, overrides={"environment": environment})
            if not error:
                break
        return error

    def rollout_score(self, rollout: TaskRollout) -> RolloutScore:
        """Failed when the environment could not run the rollout, else its reward, 0 when it ran without one."""
        if rollout.is_infrastructure_failure:
            return RolloutScore.failed()
        return RolloutScore.scored(0.0 if rollout.reward is None else rollout.reward)

    async def run_async(self, task_path: Path, *, inference_url: str | None = None) -> TaskRollout:
        """Run a trial. Route its model calls to inference_url when supplied."""
        task_path = Path(task_path)
        if not (task_path / "task.toml").is_file():
            raise TaskRolloutError(f"{task_path} is not a Harbor task directory: no task.toml")
        extra_instruction_paths = list(self.extra_instruction_paths)
        if (task_path / TASK_EXTRA_INSTRUCTIONS_FILE).is_file():
            extra_instruction_paths.append(task_path / TASK_EXTRA_INSTRUCTIONS_FILE)
        try:
            extra_instructions = tuple(path.read_text(encoding="utf-8") for path in extra_instruction_paths)
        except (OSError, UnicodeDecodeError) as exc:
            raise TaskRolloutError(f"cannot read the extra instructions of {task_path.name}: {exc}") from exc
        if not all(extra_instructions):
            raise TaskRolloutError(f"an extra instruction file of {task_path.name} is empty")
        rollout_id = uuid.uuid4().hex
        tags = {**self.labels, "task": task_path.name, "rollout": rollout_id}
        # The environment config reads the agent's own time limits, so a cloud sandbox lives for them. They are
        # numbers, which bound_agent leaves as they are, so the task's build gets the same config.
        environment = self.trial_environment(task_path)
        overrides: dict[str, object] = {"environment": environment}
        if self.application_overlay is not None:
            overrides["environment"] = {**environment, "extra_docker_compose": [str(self.application_overlay)]}
        # Harbor gets the texts that this read, not the paths: the rollout records what the agent received, also
        # when a file changes after the read.
        if extra_instructions:
            overrides["extra_instructions"] = list(extra_instructions)
        if self.policy_model is None:
            row = await self.lab.run(task_path, self.agent, key=rollout_id, tags=tags, overrides=overrides)
            turns: list[dict[str, Any]] = []
        else:
            row, turns = await self.captured_trial(
                task_path, self.policy_model.name, rollout_id, tags, overrides, inference_url
            )
        receipts: tuple[str, ...] = ()
        answered: tuple[RolloutTurn, ...] = ()
        if self.policy_model is None:
            failed_calls, error = 0, row.error
        elif self.is_unrecorded and self.keeps_turns:
            answered = tuple(
                RolloutTurn(turn["request"], turn["response"])
                for turn in turns
                if turn["answered"]
                and isinstance(turn.get("request"), Mapping)
                and isinstance(turn.get("response"), Mapping)
            )
            failed_calls = len(turns) - len(answered)
            error = row.error or ("" if answered else unrecorded_call_failure(turns))
        elif self.is_unrecorded:
            failed_calls = sum(not turn["answered"] for turn in turns)
            error = row.error or ("" if failed_calls < len(turns) else unrecorded_call_failure(turns))
        else:
            receipts = tuple(str(turn["receipt"]) for turn in turns if turn.get("receipt") and turn["answered"])
            failed_calls = len(turns) - len(receipts)
            error = row.error or ("" if receipts else call_failure(turns))
        if self.policy_model is not None and not turns and not row.error:
            # An agent that ends before its first call leaves the reason in its own output.
            exited = agent_command_exit(row.trial_uri)
            if exited:
                error = f"the agent made no model call: {exited}"
        reward = rollout_reward(row.rewards)
        missing_reward = missing_reward_error(row.rewards)
        if missing_reward is not None and not error:
            error = missing_reward
        if reward is None and self.verifier_timeout_reward is not None and verifier_timed_out(row.trial_uri):
            reward = self.verifier_timeout_reward
        report_ids: tuple[str, ...] = ()
        if self.is_reporting and reward is not None and receipts:
            try:
                report_ids = await asyncio.to_thread(
                    self.report, task_path, rollout_id, reward, row, receipts, extra_instructions
                )
            except TaskRolloutError as exc:
                # A refused report is this rollout's failure, not the caller's: the rollout comes back unreported
                # with the reason, and the other rollouts in flight go on.
                error = str(exc)
        if self.is_unrecorded and self.keeps_turns and turns:
            tool_calls = [
                turn for turn in turns if isinstance(turn.get("request"), Mapping) and turn["request"].get("tools")
            ]
            if tool_calls and row.error and tool_calls[-1] is not turns[-1]:
                tool_calls.append(turns[-1])
            statuses = tuple(turn["status"] for turn in (tool_calls or turns))
            calls_answered = tuple(turn["answered"] for turn in (tool_calls or turns))
        else:
            statuses, calls_answered = (), ()
        aborted_calls = sum(
            isinstance(turn.get("response"), Mapping) and call_aborted(turn["response"]) for turn in turns
        )
        return TaskRollout(
            task_path=task_path,
            name=task_path.name,
            rollout_id=rollout_id,
            reward=reward,
            rewards=dict(row.rewards),
            error=error,
            receipts=receipts,
            failed_calls=failed_calls,
            report_agent_record_ids=report_ids,
            trial_uri=row.trial_uri,
            turns=answered,
            model_call_statuses=statuses,
            model_calls_answered=calls_answered,
            aborted_calls=aborted_calls,
            extra_instructions=extra_instructions,
        )

    async def captured_trial(
        self,
        task_path: Path,
        model: str,
        rollout_id: str,
        tags: Mapping[str, str],
        overrides: Mapping[str, object],
        inference_url: str | None,
    ) -> tuple[RolloutRow, list[dict[str, Any]]]:
        """Run the trial ``rollout_id`` through the shared capture proxy that sends calls to ``model`` on to
        ``inference_url``, or to ``reef_url`` when it is None; return its row and the captured calls."""
        with self.shared_capture_proxy() as proxy:
            proxy_path = proxy.register_trial(
                rollout_id,
                upstream=inference_url if inference_url is not None else self.reef_url,
                scenario=self.scenario,
                token=self.token,
                tags=tags,
                is_unrecorded=self.is_unrecorded,
                observer=self.capture_observer,
                keeps_bodies=self.keeps_turns or not self.is_unrecorded,
            )
            try:
                base_url = f"http://{self.agent_host or '127.0.0.1'}:{proxy.port}{proxy_path}"
                agent = bound_agent(self.agent, model=model, base_url=base_url, api_key=PLACEHOLDER_API_KEY)
                row = await self.lab.run(task_path, agent, key=rollout_id, tags=tags, overrides=overrides)
            finally:
                turns = proxy.unregister_trial(rollout_id)
        return row, turns

    def report(
        self,
        task_path: Path,
        rollout_id: str,
        reward: float,
        row: RolloutRow,
        receipts: Sequence[str],
        extra_instructions: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Post the rollout's reward in one report against its last receipt, which ends its trajectory; the record id.
        ``metadata.rollout.extra_instructions`` holds ``extra_instructions`` when the rollout added any."""
        rollout: dict[str, object] = {
            "id": rollout_id,
            "agent": self.agent_name,
            "labels": dict(self.labels),
            "rewards": dict(row.rewards),
            "trial_uri": row.trial_uri,
        }
        if extra_instructions:
            rollout["extra_instructions"] = list(extra_instructions)
        payload: dict[str, object] = {
            "score": reward,
            "feedback": f"verifier reward {reward} on {task_path.name}",
            "metadata": {
                "task": self.cached_task_identity(task_path),
                "rollout": rollout,
            },
        }
        # The rollout's last call ends its trajectory; Reef expands it to the rollout's calls (RFC #1054).
        try:
            answer = self.client.report(self.scenario, payload, references=[receipts[-1]])
        except ReefClientError as exc:
            raise TaskRolloutError(
                f"the report for {task_path.name} was refused ({exc.status}): {exc.body[:300]}"
            ) from exc
        except OSError as exc:
            raise TaskRolloutError(f"the report for {task_path.name} did not reach {self.reef_url}: {exc}") from exc
        return (str(answer.get("agent_record_id", "")),)


def rollout_line(rollout: TaskRollout) -> dict[str, object]:
    """The JSON line the command prints for this task."""
    return {
        "task": rollout.name,
        "reward": rollout.reward,
        "receipts": len(rollout.receipts),
        "failed_calls": rollout.failed_calls,
        "reports": list(rollout.report_agent_record_ids),
        "error": rollout.error,
    }


def parsed_labels(pairs: Sequence[str]) -> dict[str, str]:
    labels = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name:
            raise TaskRolloutError(f"a label is NAME=VALUE, not {pair!r}")
        labels[name] = value
    return labels


def main(argv: Sequence[str] | None = None, *, lab: TaskLab | None = None) -> int:
    """Run a rollout of each task directory, or of one side of a split manifest, and print one JSON line per task as it finishes."""
    parser = argparse.ArgumentParser(
        prog="python -m reef.harness.harbor.rollouts",
        description="Run a rollout of each Harbor task directory through Reef and report each scored rollout.",
    )
    parser.add_argument("tasks", nargs="*", type=Path, help="task directories; or --manifest with --tasks-root")
    parser.add_argument("--manifest", type=Path, help="a split manifest written by reef.core.tasks")
    parser.add_argument("--tasks-root", type=Path, help="the directory the manifest's task names live under")
    parser.add_argument("--side", choices=("train", "eval"), default="train", help="which side of the manifest")
    parser.add_argument("--reef-url", required=True, help="the Reef server, e.g. http://127.0.0.1:8900")
    parser.add_argument("--scenario", required=True, help="the scenario the records and reports belong to")
    parser.add_argument("--model", required=True, help="the served model name the agent asks for")
    parser.add_argument("--token", default=os.environ.get("REEF_TOKEN") or None, help="defaults to REEF_TOKEN")
    parser.add_argument("--work-dir", type=Path, default=Path("work/rollouts"), help="trials and results land here")
    parser.add_argument(
        "--agent-json",
        default=None,
        help="Harbor AgentConfig fields as JSON with {model}, {base_url} and {api_key} placeholders; terminus-2 by default",
    )
    parser.add_argument(
        "--agent-host",
        default=None,
        help="an address of this host the task container can reach, for an agent that runs inside the container "
        "(host.docker.internal on Docker Desktop); the proxy then listens on every interface",
    )
    parser.add_argument("--environment", default="docker", help="the Harbor environment type")
    parser.add_argument(
        "--label", action="append", default=[], metavar="NAME=VALUE", help="tags every call and report"
    )
    parser.add_argument(
        "--instructions", action="append", type=Path, default=[], help="a file appended to every task's instruction"
    )
    arguments = parser.parse_args(argv)
    try:
        if arguments.manifest is not None:
            if arguments.tasks or arguments.tasks_root is None:
                raise TaskRolloutError("--manifest goes with --tasks-root and no task directories")
            task_paths: tuple[Path, ...] = manifest_task_paths(
                arguments.manifest, arguments.tasks_root, arguments.side
            )
            if not task_paths:
                raise TaskRolloutError(f"the manifest's {arguments.side} side names no task")
        elif arguments.tasks:
            task_paths = tuple(arguments.tasks)
        else:
            raise TaskRolloutError("name task directories or a --manifest")
        for task_path in task_paths:
            if not (task_path / "task.toml").is_file():
                raise TaskRolloutError(f"{task_path} is not a Harbor task directory: no task.toml")
        agent = json.loads(arguments.agent_json) if arguments.agent_json else None
        if agent is not None and not isinstance(agent, dict):
            raise TaskRolloutError("--agent-json must hold an object")
        runner = TaskRolloutRunner(
            reef_url=arguments.reef_url,
            scenario=arguments.scenario,
            model=arguments.model,
            work_dir=arguments.work_dir,
            token=arguments.token,
            agent=agent,
            agent_host=arguments.agent_host,
            environment=arguments.environment,
            labels=parsed_labels(arguments.label),
            extra_instruction_paths=arguments.instructions,
            lab=lab,
        )
    except (TaskRolloutError, TaskSplitError, HarborTaskError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    is_complete = True
    for task_path in task_paths:
        try:
            line = rollout_line(runner.run(task_path))
        except TaskRolloutError as exc:
            line = {"task": task_path.name, "error": str(exc)}
        print(json.dumps(line), flush=True)
        is_complete = is_complete and bool(line.get("reports"))
    return 0 if is_complete else 1


if __name__ == "__main__":
    sys.exit(main())
