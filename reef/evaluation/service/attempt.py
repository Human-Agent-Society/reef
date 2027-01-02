"""Prepare one rollout and hold its package, task pins and harness through verifier capture."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reef.core.evaluation.policy import RolloutRequest
from reef.core.work.evaluation import (
    TASK_TEMPLATE_KIND_CONTRACT,
    EvaluationRollout,
)
from reef.core.work.images import PreparedImage
from reef.core.work.queue import WorkItem
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.harnesses import release_pin, resolve_package
from reef.evaluation.service.rollout_preparer import PreparedRollout, RolloutPreparer
from reef.execution.sandbox.task_environment import package_source
from reef.execution.workers import (
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    WorkerStoppedError,
)
from reef.harness.adapters import get_adapter
from reef.harness.harbor.releases import PACKAGE, bind_release, scope_of
from reef.harness.harbor.rollouts import TaskRolloutRunner
from reef.harness.harbor.runner import task_agent_tools
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkLeaseLostError

logger = logging.getLogger(__name__)


def prepared_task_images(template: WorkItem | None, task_digest: str | None) -> tuple[PreparedImage, ...]:
    """The prepared images that the template item ``template`` gives a trial of the task files ``task_digest``.

    They are the images of the item's result (``TaskTemplateResult``) when the item finished and its builder made
    them for ``task_digest``, which is not None. Every other case gives none: no item, an item that did not finish,
    an item whose builder gave none or that an older Reef finished, and images of another or an unknown version of
    the task. Raise ``MessageError`` for a finished item whose result is not valid."""
    if template is None or template.state != "finished" or task_digest is None:
        return ()
    result = TASK_TEMPLATE_KIND_CONTRACT.result_of(template)
    if result is None or result.prepared_images is None:
        return ()
    if result.task_digest != task_digest:
        logger.info("the prepared images of %s are for other task files; its trials do not start them", template.id)
        return ()
    return result.prepared_images


#: The ends of an attempt that do not fail it: the rollout goes back to the queue, or waits, and the attempt does not
#: count (``QueueWorker``).
UNCOUNTED_ENDS = (WorkerStoppedError, ItemHandedBackError, WorkLeaseLostError, ItemDeferredError)


@contextlib.contextmanager
def preparation_of(preparer: RolloutPreparer, rollout: EvaluationRollout, attempt: int) -> Iterator[PreparedRollout]:
    """Open ``preparer.prepare(rollout, attempt)`` and give its ``PreparedRollout``; close it with the end of the
    attempt.

    ``QueueWorker`` catches no ``BaseException`` that is no ``Exception``, so an ``asyncio.CancelledError`` of the
    preparer counts as an error of the preparer here: one of the opening block fails the attempt as a ``ReefError``,
    and one of the close is an error of the close. An error of the close does one of two things, by the end of the
    attempt:

    - After a score or a wait for capacity (``ItemDeferredError``), it replaces that end, and the attempt fails. A
      close error that would not fail the attempt (``UNCOUNTED_ENDS``, or a cancellation) fails it as a
      ``ReefError``: a close never makes an attempt wait or go back without a count.
    - After any other end, the attempt keeps it, with its cause, and the worker logs the close error. A failure keeps
      its cause, such as a provider that refused the calls. A stop, a hand-back or a lost lease does not become a
      counted failure, which could end the rollout for good while a record of sandboxes to stop stays in it.

    Any other ``BaseException`` of the preparer, such as ``KeyboardInterrupt``, replaces each end, as it does at every
    other step of the attempt."""
    with contextlib.ExitStack() as opened:
        try:
            prepared = opened.enter_context(preparer.prepare(rollout, attempt))
        except asyncio.CancelledError as exc:
            raise ReefError("the rollout preparer was cancelled while it opened") from exc
        replaced: BaseException | None = None
        try:
            yield prepared
        except ItemDeferredError as end:
            replaced = end
        except Exception as end:
            cause = end.__cause__
            try:
                opened.__exit__(type(end), end, end.__traceback__)
            except (Exception, asyncio.CancelledError) as close_error:
                if close_error is end:
                    raise
                logger.exception("the rollout preparation did not close; the attempt keeps its end: %s", end)
                raise end from cause
            raise
        try:
            if replaced is None:
                opened.close()
            else:
                opened.__exit__(type(replaced), replaced, replaced.__traceback__)
        except (*UNCOUNTED_ENDS, asyncio.CancelledError) as close_error:
            if close_error is replaced:
                raise
            raise ReefError(
                f"the rollout preparation raised {type(close_error).__name__} while it closed: {close_error}"
            ) from close_error
        if replaced is not None:
            raise replaced


@dataclass(frozen=True)
class PreparedAttempt:
    """Inputs held for the duration of a single trial. Only the runner uses the resolved package agent."""

    prepared: PreparedRollout
    effective: EvaluationRollout
    task_directory: Path
    images: tuple[PreparedImage, ...]
    services: dict[str, Any] | None

    def prepare_runner(self, runner: TaskRolloutRunner, work_dir: Path) -> RolloutRequest:
        """Wrap the lab once and apply this attempt's package settings before starting its trial."""
        try:
            runner.lab = self.prepared.wrap_lab(runner.lab)
        except asyncio.CancelledError as exc:
            # As in ``preparation_of``, QueueWorker catches no cancellation.
            raise ReefError("the rollout preparation was cancelled while it wrapped the lab") from exc
        agent = self.prepared.rollout.agent
        if self.services is not None:
            overlay_path = work_dir / "services.yaml"
            overlay_path.write_text(json.dumps(self.services), encoding="utf-8")
            runner.application_overlay = overlay_path
        elif agent is not None and agent.get("name") == PACKAGE:
            runner.offline_agent = True
        return RolloutRequest(runner.harness, runner.policy_model, str(self.task_directory))


@contextlib.contextmanager
def prepare_attempt(
    rollout: EvaluationRollout,
    attempt: int,
    template: WorkItem | None,
    endpoints: CandidateEndpoints,
    preparer: RolloutPreparer | None,
) -> Iterator[PreparedAttempt]:
    """Release resources in reverse order after reading the trial outputs."""
    with contextlib.ExitStack() as resources:
        if preparer is None:
            prepared = PreparedRollout(rollout)
        else:
            no_harness = {"agent": None, "tree": None}
            # A JSON text: the preparer can change the rollout's mappings in place, and 1 == True in Python.
            queued_fields = json.dumps({**rollout.to_json(), **no_harness}, sort_keys=True)
            prepared = resources.enter_context(preparation_of(preparer, rollout, attempt))
            if json.dumps({**prepared.rollout.to_json(), **no_harness}, sort_keys=True) != queued_fields:
                raise ItemFailedError("the rollout preparer changed more than the harness of the rollout")
        rollout = prepared.rollout
        # The trial reads the task directory again when its verifier starts, so the directory stays until it ends.
        task_directory, task_digest = resources.enter_context(endpoints.held_task_version(rollout))
        if rollout.task_digest is not None and task_digest != rollout.task_digest:
            raise ItemFailedError("the task resolver returned different files from the pinned version")
        prepared_images = prepared_task_images(template, task_digest)
        effective, services = rollout, None
        if rollout.agent is not None and rollout.agent.get("name") == PACKAGE:
            try:
                owner = endpoints.task_owner(rollout)
                if package_source(rollout.sandbox) == "workspace":
                    args = rollout.agent.get("kwargs")
                    if (
                        not owner
                        or owner != rollout.owner
                        or not isinstance(args, dict)
                        or args.get("scope") != scope_of(owner)
                    ):
                        raise ValueError("the application workspace changed")
                    item = args.get("item")
                    digest, _ = release_pin(args.get("release"))
                    if not isinstance(item, str):
                        raise ValueError("a managed package requires a pinned item")
                    files = endpoints.package_files(owner, item)
                    resources.enter_context(bind_release(owner, digest, files))
                agent, services = resolve_package(rollout.agent, owner, rollout.sandbox, task_directory)
                effective = replace(rollout, agent=agent)
            except (ValueError, OSError) as exc:
                if isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                    raise ItemDeferredError(f"waiting for Harbor package space: {exc}") from exc
                raise ItemFailedError(str(exc)) from exc
        if rollout.tree is not None:
            # A retry runs the same task with the same tree, so a task that asks for what the tree's agent cannot
            # give fails for good, before its candidate is served.
            tools = task_agent_tools(get_adapter(rollout.tree.adapter), task_directory)
            if tools:
                raise ItemFailedError(
                    f"task {rollout.task_name!r} needs {', '.join(tools)}, which adapter {rollout.tree.adapter!r} "
                    "does not give its agent"
                )
        yield PreparedAttempt(prepared, effective, task_directory, prepared_images, services)
