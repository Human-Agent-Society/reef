"""The builder of the sandbox templates of a task, which an evaluation on e2b calls before it adds the task's rollouts.

The evaluation service gives each task of an evaluation on e2b one template item (``TaskTemplateWorker`` of
``reef.evaluation.service.worker``). The item calls the deployment's ``TaskTemplateBuilder``, which the setting
``evaluation.task_template_builder`` names. Without the setting, ``DockerfileTemplateBuilder`` builds the templates from
the task's Dockerfiles, as a trial would. A deployment that keeps task images elsewhere, such as in a registry, names
its own builder, so that the templates come from those images. A builder can select an image by the owner of the
scenario's items, the task's name, and its stored files digest (``build_for_version``).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path

from reef.core.errors import InternalError
from reef.core.plugins import ConfiguredPlugin
from reef.core.work.images import PreparedImage


class TemplatePendingError(InternalError):
    """The templates of a task are not ready, and work outside this process makes them: ask again later.

    Values: ``retry_after_seconds`` is the wait before the next check, a finite number from 0; the constructor raises
    ``ValueError`` for another value. ``reason`` says what the templates wait for; the template item shows it.

    Purpose: ``TaskTemplateBuilder.build_for_version`` raises it, and ``TaskTemplateWorker`` frees its slot."""

    def __init__(self, retry_after_seconds: float, reason: str = "the build runs elsewhere") -> None:
        if (
            isinstance(retry_after_seconds, bool)
            or not isinstance(retry_after_seconds, (int, float))
            or not math.isfinite(retry_after_seconds)
            or retry_after_seconds < 0
        ):
            raise ValueError(f"retry_after_seconds is a finite number from 0, not {retry_after_seconds!r}")
        super().__init__(reason)
        self.retry_after_seconds = float(retry_after_seconds)


class TaskTemplateBuilder(ConfiguredPlugin, ABC):
    """Makes the sandbox templates of one task ready, so that the task's trials only start sandboxes.

    ``build_for_version(owner, scenario, task_name, task_directory, task_digest=...)`` gets the owner that the
    dispatcher's record of the scenario stores (``ScenarioSettings.owner``), whose data holds the task's item, or None
    when the worker knows no owner; the scenario of the evaluation; the name of the task, which is the ID of the
    task's item in the data of the owner; the task's Harbor directory on this process; and the stored files digest of
    that directory, or None when it is unknown. For a pinned task the directory is the admitted version, and the
    digest is its digest. It returns when the templates that a trial of the task starts from are ready: None, or the
    ``PreparedImage`` values that it verified for the owner and the digest, as a tuple in which no two have the same
    ``directory`` and ``source_image``. A builder that finds templates by owner must raise for an owner that it cannot
    use, None too, and never choose another owner.

    It raises ``TimeoutError`` when it found no free builder in the task's build time limit: the worker then calls it
    again, within its wait limit, and holds its slot meanwhile.

    It raises ``TemplatePendingError`` when a service outside this process builds the templates. The worker then takes
    other items, and a worker, maybe in another process, calls the builder again with the same arguments after
    about ``retry_after_seconds`` and before the wait limit of the attempt. So the builder must start the work once for
    an owner and a task digest, and find it again by them. A call that only checks should be short. A cancelled item
    gets no further call: give the outside work an expiry of its own if it must not run on.

    Any other error fails the attempt of the template item, and the item is tried
    again until it uses up its attempts. Unless the evaluation requires prepared templates
    (``evaluation.require_prepared_templates``), a trial builds a template that is still missing itself.

    Purpose: the evaluation service's ``TaskTemplateWorker`` calls ``build_for_version`` for each template item.
    """

    @abstractmethod
    async def build_for_version(
        self,
        owner: str | None,
        scenario: str,
        task_name: str,
        task_directory: Path,
        *,
        task_digest: str | None,
    ) -> tuple[PreparedImage, ...] | None: ...


class DockerfileTemplateBuilder(TaskTemplateBuilder):
    """Builds a task's templates from its Dockerfiles in this process, with the aliases, resources and build time
    limits of its trials (``build_task_template`` of Reef's e2b sandbox). It waits for a build of the same template
    that another process started. It needs no owner, and the directory is already the version to build."""

    async def build_for_version(
        self,
        owner: str | None,
        scenario: str,
        task_name: str,
        task_directory: Path,
        *,
        task_digest: str | None,
    ) -> tuple[PreparedImage, ...] | None:
        # The e2b extra is optional, and only an evaluation on e2b needs it.
        from reef.execution.sandbox.e2b.trial import build_task_template

        await build_task_template(task_directory)
        return None


__all__ = ["DockerfileTemplateBuilder", "TaskTemplateBuilder"]
