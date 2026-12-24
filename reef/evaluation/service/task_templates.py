"""The builder of the sandbox templates of a task, which an evaluation on e2b calls before it adds the task's rollouts.

The evaluation service gives each task of an evaluation on e2b one template item (``TaskTemplateWorker`` of
``reef.evaluation.service.worker``). The item calls the deployment's ``TaskTemplateBuilder``, which the setting
``evaluation.task_template_builder`` names. Without the setting, ``DockerfileTemplateBuilder`` builds the templates from
the task's Dockerfiles, as a trial would. A deployment that keeps task images elsewhere, such as in a registry, names
its own builder, so that the templates come from those images. A builder can select an image by the owner of the
scenario's items, the task's name, and its stored files digest (``build_for_version``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from reef.core.plugins import ConfiguredPlugin
from reef.core.work.images import PreparedImage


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
    again, within its wait limit. Any other error fails the attempt of the template item, and the item is tried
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
