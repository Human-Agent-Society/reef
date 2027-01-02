"""Reef's Harbor environment for E2B task trials, and the builds of their templates.

``E2BTrialEnvironment`` reuses Harbor's E2B environment for task trials. It requests deletion at timeout, so the
service deletes an abandoned sandbox instead of pausing it. It also keeps the file modes of a task's
``COPY --chmod``, which E2B's Dockerfile parser ignores (:func:`dockerfile_with_copy_modes`). A subclass changes how
the template is built and how the sandbox is created through the methods that the class names as its extension
points, and a deployment selects its subclass with ``REEF_E2B_TRIAL_ENVIRONMENT`` (``e2b_trial_environment``). The
shared ``environment_config`` puts the class in the config of Reef's Harbor rollouts and generator checks. A
standalone Harbor trial that selects only ``e2b`` uses Harbor's own class.

This module can load without the optional E2B SDK. Opening a sandbox requires the SDK; the Harbor subclass also
requires Harbor 0.30.0, installed through ``reef-infra[e2b]``.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import shlex
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, override

from harbor.environments.definition import SNAPSHOT_HASH_LEN
from harbor.environments.e2b import E2BEnvironment, E2BOptions
from harbor.models.task.config import EnvironmentConfig, NetworkMode
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.paths import TrialPaths
from tenacity import retry, retry_if_exception_type, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from reef.core.errors import InternalError
from reef.core.work.images import PreparedImage, PreparedImageJson, prepared_images_from_json
from reef.execution.sandbox.prepared_images import select_prepared_image
from reef.execution.sandbox.process import SandboxCapacityError, SandboxCreateError, SandboxRequestError
from reef.execution.sandbox.remote import PROVIDER_CALL_THREADS
from reef.execution.sandbox.trial_settings import SANDBOX_LIFETIME_MAX_S, TRIAL_OWNER_ENV, e2b_trial_environment

logger = logging.getLogger(__package__)

#: The end of the template alias of a task whose Dockerfile has ``--chmod``. Harbor's class builds that template
#: without the modes, so Reef's class does not use a template that Harbor's class built.
COPY_MODES_TEMPLATE_SUFFIX = "__copy-modes"
#: A character that a template alias on AgentENV must not hold. AgentENV answers every call of such an alias with
#: HTTP 400 ("snapshot alias only supports ASCII letters, digits, hyphens, and underscores"). Harbor's template name
#: replaces only ``/`` and ``.``, and a generated task that a training pool uses again is named
#: ``<task name>@<use index>``, so an environment name can hold one.
TEMPLATE_ALIAS_OTHER_CHARACTER = re.compile(r"[^A-Za-z0-9_-]")
#: The hexadecimal digits of the digest that ``task_template_alias`` adds to an alias whose name it changed.
TEMPLATE_ALIAS_DIGEST_LENGTH = 8
#: The shell command that waits, for at most about 130 s, until a task image whose first process is systemd emptied
#: ``/tmp`` at boot (``systemd-tmpfiles-setup.service``), or until the boot ended. A trial uploads its agent's files to
#: ``/tmp`` after the start, and that boot step deletes them. An image whose first process is not systemd returns at
#: once. Each ``systemctl`` call gets 5 s. When systemd does not answer in that time, the wait stops: in such an image
#: ``systemctl`` hangs, and the boot does not empty ``/tmp``. An image without ``timeout`` does not wait.
SYSTEMD_TMP_CLEANUP_WAIT = (
    'if [ "$(cat /proc/1/comm 2>/dev/null)" = systemd ] && command -v timeout >/dev/null 2>&1; then '
    "end=$(($(date +%s) + 120)); while :; do "
    "timeout 5 systemctl is-active --quiet systemd-tmpfiles-setup.service; code=$?; "
    "[ $code -eq 0 ] || [ $code -eq 124 ] && break; "
    "state=$(timeout 5 systemctl is-system-running 2>/dev/null); [ $? -eq 124 ] && break; "
    'case "$state" in running|degraded) break;; esac; '
    '[ "$(date +%s)" -ge "$end" ] && break; sleep 1; done; fi'
)
#: The seconds that ``E2BTrialEnvironment.start`` gives ``SYSTEMD_TMP_CLEANUP_WAIT``.
SYSTEMD_TMP_CLEANUP_WAIT_SECONDS = 150


def task_template_alias(name: str) -> str:
    """``name`` as a template alias that AgentENV accepts.

    A ``name`` without ``TEMPLATE_ALIAS_OTHER_CHARACTER`` is the alias. Else each such character becomes a hyphen, and
    the alias ends with a hyphen and the first ``TEMPLATE_ALIAS_DIGEST_LENGTH`` hexadecimal digits of the SHA-256
    digest of ``name``. The digest keeps two names that differ only in those characters apart: ``a@1`` and ``a-1``
    get two aliases.
    """
    if TEMPLATE_ALIAS_OTHER_CHARACTER.search(name) is None:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:TEMPLATE_ALIAS_DIGEST_LENGTH]
    return f"{TEMPLATE_ALIAS_OTHER_CHARACTER.sub('-', name)}-{digest}"


def template_spec_hash(
    environment_id: str,
    docker_image: str | None,
    cpus: int | float | None,
    memory_mb: int | None,
) -> str:
    """Truncated SHA-256 digest of the inputs that determine an E2B template build.

    Harbor's ``environment_id`` hashes only the files in ``environment_dir`` (or ``docker_image`` when that directory
    is empty). Hashing ``environment_id``, ``docker_image``, normalized ``cpus``, and ``memory_mb`` together ensures
    that changing any input passed to ``AsyncTemplate.build`` yields a distinct template alias.
    """
    spec = json.dumps(
        {
            "environment_id": environment_id,
            "docker_image": docker_image or None,
            "cpus": None if cpus is None else int(cpus),
            "memory_mb": memory_mb,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(spec.encode()).hexdigest()[:SNAPSHOT_HASH_LEN]


def dockerfile_with_copy_modes(dockerfile: str, context_dir: Path) -> str:
    """``dockerfile`` with each ``--chmod`` of a COPY or ADD done by a ``chmod`` after it.

    E2B's Dockerfile parser ignores ``--chmod``, so a copied file keeps the mode that it has in the build context.
    In a task, that can make a root-only file readable, or remove the setuid bit of a wrapper. In the result, each
    COPY or ADD with ``--chmod=MODE`` has no ``--chmod``, and a RUN after it sets MODE as Docker does. It sets MODE
    on each copied file. For a copied directory, it runs ``chmod -R`` on the destination, which also changes files
    that were in that destination before. The RUN runs as root. When an earlier USER names another user, the result
    sets ``USER root`` before the RUN and that user again after it.

    ``context_dir`` is the build context: it tells a file source from a directory source. A source with a glob
    pattern is each path that matches it. All other lines keep their text. A Dockerfile without ``--chmod`` is
    returned unchanged.
    """
    # Harbor's e2b extra installs dockerfile-parse, which E2B's own parser also uses.
    from dockerfile_parse import DockerfileParser

    lines = dockerfile.splitlines(keepends=True)
    user = "root"
    for instruction in DockerfileParser(fileobj=io.BytesIO(dockerfile.encode())).structure:
        if instruction["instruction"] == "USER":
            user = instruction["value"].strip()
            continue
        mode_flag = re.search(r"(?:^|\s)--chmod=(\S+)", instruction["value"])
        if instruction["instruction"] not in ("COPY", "ADD") or mode_flag is None:
            continue
        arguments = " ".join(
            (instruction["value"][: mode_flag.start()] + instruction["value"][mode_flag.end() :]).split()
        )
        paths = [argument for argument in shlex.split(arguments) if not argument.startswith("--")]
        destination = paths[-1]
        sources: list[Path] = []
        for pattern in paths[:-1]:
            if any(character in pattern for character in "*?["):
                sources.extend(sorted(context_dir.glob(pattern)))
            else:
                sources.append(context_dir / pattern)
        into_directory = destination.endswith("/") or len(sources) > 1
        mode = shlex.quote(mode_flag.group(1))
        commands = []
        for source in sources:
            if source.is_dir():
                commands.append(f"chmod -R {mode} {shlex.quote(destination)}")
            elif into_directory:
                commands.append(f"chmod {mode} {shlex.quote(posixpath.join(destination, source.name))}")
            else:
                commands.append(f"chmod {mode} {shlex.quote(destination)}")
        chmod_run = f"RUN {' && '.join(commands)}\n"
        as_root = user.split(":")[0] in ("root", "0")
        chmod_lines = chmod_run if as_root else f"USER root\n{chmod_run}USER {user}\n"
        # The instruction's lines become the new text; the later lines keep their places in ``lines``.
        lines[instruction["startline"]] = f"{instruction['instruction']} {arguments}\n{chmod_lines}"
        for index in range(instruction["startline"] + 1, instruction["endline"] + 1):
            lines[index] = ""
    return "".join(lines)


#: The part of a session ID that Harbor gives a separate verifier environment of a trial
#: (``Trial._separate_verifier_session_id`` in Harbor 0.30.0).
VERIFIER_SESSION_MARKER = "__verifier__"
#: The share of startup time available for placement. Leave the rest for attach and readiness.
CAPACITY_WAIT_SHARE = 0.8
#: The first and the longest pause between two create calls of a verifier environment that waits for capacity.
VERIFIER_CAPACITY_FIRST_PAUSE_SECONDS = 15.0
VERIFIER_CAPACITY_MAX_PAUSE_SECONDS = 120.0
#: The first and the longest pause before a hosted create call is sent again while an earlier one still runs.
IN_PROGRESS_FIRST_PAUSE_SECONDS = 1.0
IN_PROGRESS_MAX_PAUSE_SECONDS = 15.0


def sandbox_create_key(session_id: str) -> str:
    """The idempotency key of each E2B create call for the sandbox of the session ``session_id``: the lowercase hex
    SHA-256 of ``session_id``. E2B accepts 1 to 255 characters of ``[a-z0-9-]``; the digest has 64."""
    return hashlib.sha256(session_id.encode()).hexdigest()


class TemplateNotPreparedError(InternalError):
    """A trial that builds no template (``E2BTrialEnvironment.builds_templates`` false) found its template missing or
    not ready; or the prepared images of a task have no image of one of its environments; or the environment has a
    prepared image and its sandbox service starts none."""


@dataclass(frozen=True)
class TemplatePlan:
    """What Reef builds the template of one trial environment from, and the alias that the trial starts.

    Values: ``alias`` is the final template alias. ``cpu_count`` and ``memory_mb`` are None when the task sets none,
    and the service then uses its default. The source is either ``image``, an image reference, or ``dockerfile`` with
    its build context ``context_directory``; the values of the other source are None. ``dockerfile`` is the text that
    Reef builds, with each ``--chmod`` done by a ``chmod`` (``dockerfile_with_copy_modes``). It can differ from the
    file in ``context_directory``, and building that file instead gives another image under the same alias. The text is
    not in the ``repr``; do not log it.
    Purpose: ``E2BTrialEnvironment.template_plan`` makes one, for the environment's own build and for a plugin that
    prepares templates separately.
    """

    alias: str
    cpu_count: int | None
    memory_mb: int | None
    image: str | None = None
    dockerfile: str | None = field(default=None, repr=False)
    context_directory: Path | None = None


class E2BTrialOptions(E2BOptions):
    """The kwargs of ``E2BTrialEnvironment``: Harbor's ``E2BOptions`` and the three that ``environment_config`` adds.

    Values: ``builds_templates``, ``prepared_images`` and ``task_directory`` as ``E2BTrialEnvironment`` reads them.
    Purpose: Harbor 0.30 checks the environment kwargs of a job against the class's ``options_model`` before the first
    trial (``EnvironmentFactory.validate_options``), and a ``harbor run`` child exits 1 for an option that the model does
    not declare.
    """

    builds_templates: bool = True
    prepared_images: list[PreparedImageJson] | None = None
    task_directory: str | None = None


class E2BTrialEnvironment(E2BEnvironment):
    """Harbor's ``E2BEnvironment`` whose sandbox is created with ``lifecycle={"on_timeout": "kill"}``, and whose
    template keeps the modes of ``COPY --chmod``.

    Values: those of ``E2BEnvironment``. Harbor makes one from a trial's environment config, so the sandbox's lifetime
    (``sandbox_timeout_secs``), its startup environment and its network options are the parent's, and
    ``type()`` is ``e2b``. The template alias uses the task name and ``template_spec_hash`` (the environment hash,
    image, CPUs, and memory) in the grammar of ``task_template_alias``, and then ``template_alias_suffix``: for a task
    that builds its image from a Dockerfile with ``--chmod``, the template is built from ``dockerfile_with_copy_modes``
    of it, and its alias ends with ``COPY_MODES_TEMPLATE_SUFFIX``.

    ``builds_templates`` is the bool of the environment config's ``kwargs.builds_templates``, True when the config
    has none. When it is false, the environment builds no template: ``_create_template`` raises
    ``TemplateNotPreparedError``.

    ``prepared_image`` is the descriptor of the config's ``kwargs.prepared_images`` for this environment: the one
    whose directory is this environment's in the task at ``kwargs.task_directory``, and whose source image is the
    task config's ``docker_image`` (``select_prepared_image``). The constructor raises ``ValueError`` for an invalid
    list and ``TemplateNotPreparedError`` for a missing environment. With a descriptor, the environment builds no
    template, also with ``force_build``, and ``_create_sandbox`` starts the image with ``start_prepared``. Hosted
    E2B starts no prepared image, so that method refuses here, and a subclass for a service that does overrides it.

    The SDK sends the sandbox's create call, as Harbor's class does, with the idempotency key
    ``sandbox_create_key(session_id)``. Each create call of the environment has this key, also after a refusal: E2B
    runs a call again after a refusal that it marks retryable, and gives the sandbox of an earlier call with the key
    to each later call. So a later call cannot make a second sandbox. No create call follows a bad request.

    ``template_plan`` gives the alias, the resources and the source of the template without a call to the service.

    Extension points, each a method that a subclass for another E2B-compatible service overrides:
    ``template_alias_suffix``, ``_does_template_exist``, ``build_template``, ``missing_template_text``,
    ``start_sandbox``, ``discard_failed_start``, ``create_from_template`` and ``start_prepared``. A subclass that adds
    an error which must end a build or a create at once also overrides ``_create_template`` or ``_create_sandbox``
    with its own retry rule, and calls ``create_template_once`` or ``create_sandbox_with_capacity_wait``.

    Purpose: Harbor's ``EnvironmentFactory`` makes one for an ``e2b`` trial whose environment config names the class
    as its ``import_path``, and one for each separate verifier environment of the trial, from the same config.
    ``start`` builds a missing template with ``_create_template``, creates the sandbox with ``_create_sandbox``, and
    ``stop`` deletes it, as before. Then ``start`` waits until the sandbox's systemd, if its first process is systemd,
    emptied ``/tmp`` (``SYSTEMD_TMP_CLEANUP_WAIT``).
    """

    options_model = E2BTrialOptions

    #: The alias shared by template preparation and trial startup.
    _template_name: str

    def __init__(
        self,
        *args: Any,
        builds_templates: bool = True,
        prepared_images: list[PreparedImageJson] | None = None,
        task_directory: str | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(builds_templates, bool):
            raise TypeError("builds_templates is a bool")
        if (prepared_images is None) != (task_directory is None):
            raise ValueError("prepared_images and task_directory are given together")
        # Keep the fixed lifetime of saved trials. Harbor 0.30 defaults to a renewable one-hour lease.
        if "sandbox_timeout_secs" in kwargs:
            kwargs["sandbox_timeout_sec"] = kwargs.pop("sandbox_timeout_secs")
        kwargs.setdefault("sandbox_timeout_sec", SANDBOX_LIFETIME_MAX_S)
        super().__init__(*args, renew_interval_sec=0, **kwargs)
        # Include every build input in the untagged alias; Harbor's environment_id omits task.toml resources and
        # ignores docker_image when environment_dir is non-empty, and Harbor's tagged templates have a separate
        # lifecycle.
        spec_hash = template_spec_hash(
            self.environment_id,
            self.task_env_config.docker_image,
            self._effective_cpus,
            self._effective_memory_mb,
        )
        alias = f"{self.environment_name}__{spec_hash}"
        self._template_name = task_template_alias(alias.replace("/", "__").replace(".", "-"))
        self.builds_templates = builds_templates
        #: The ``time.monotonic()`` value when ``start`` began, or None before it.
        self.started_at: float | None = None
        self.prepared_image: PreparedImage | None = None
        if prepared_images is not None and task_directory is not None:
            images = prepared_images_from_json(prepared_images)
            task_path = Path(task_directory)
            missing = [
                f"{directory} (source image {config.docker_image or None})"
                for directory, config in task_environments(Task(task_path))
                if select_prepared_image(images, task_path, directory, config.docker_image or None) is None
            ]
            if missing:
                raise TemplateNotPreparedError(
                    f"the prepared images of {self.environment_name} have no image of {', '.join(missing)}, and a "
                    "task with prepared images builds none"
                )
            self.prepared_image = select_prepared_image(
                images, task_path, self.environment_dir, self.task_env_config.docker_image or None
            )
            if self.prepared_image is None:
                raise TemplateNotPreparedError(f"no prepared image for the environment at {self.environment_dir}")
        self._template_name += self.template_alias_suffix()

    @classmethod
    def validate_harbor_package(cls, *, compose: bool) -> None:
        """The prepared-template path starts a single image. Compose deployments override this check."""
        if compose:
            raise ValueError("this environment requires a single-container Harbor package")

    def template_alias_suffix(self) -> str:
        """What the template alias of this environment ends with, after Harbor's template name. Harbor builds the
        template from the task's image when it has one; then the Dockerfile is not read, and the suffix is empty."""
        if self.task_env_config.docker_image:
            return ""
        dockerfile = self._environment_definition_path.read_text()
        if dockerfile_with_copy_modes(dockerfile, self.environment_dir) != dockerfile:
            return COPY_MODES_TEMPLATE_SUFFIX
        return ""

    @property
    def template_plan(self) -> TemplatePlan:
        """The template of this environment, as ``build_template`` builds it and a trial starts it.

        Reading it contacts no service and needs no credentials. Each read takes the Dockerfile from the task
        directory, so it is valid only while the caller keeps that directory. An environment with a
        ``prepared_image`` builds and starts no template: its plan says what a build without that image would use."""
        # Harbor leaves out a resource that the task does not set.
        cpus = self._effective_cpus
        cpu_count = None if cpus is None else int(cpus)
        memory_mb = self._effective_memory_mb
        image = self.task_env_config.docker_image
        if image:
            return TemplatePlan(self._template_name, cpu_count, memory_mb, image=image)
        return TemplatePlan(
            self._template_name,
            cpu_count,
            memory_mb,
            dockerfile=dockerfile_with_copy_modes(self._environment_definition_path.read_text(), self.environment_dir),
            context_directory=self.environment_dir,
        )

    @override
    async def start(self, force_build: bool) -> None:
        self.started_at = time.monotonic()
        try:
            await self.start_sandbox(force_build)
        except BaseException:
            await self.discard_failed_start()
            raise

    async def start_sandbox(self, force_build: bool) -> None:
        """Use the same template policy as prebuilding, including for separate verifiers."""
        if self._compose_mode:
            raise ValueError("this E2B environment requires a single-container task")
        if force_build or not await self._does_template_exist():
            await self._create_template()
        await self._create_sandbox()
        if self._sandbox is None:
            raise RuntimeError("the E2B service returned no sandbox")
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()
        # A task image can boot systemd, which empties /tmp some seconds after the start. The agent's install
        # uploads its archives there next, so it waits for that step. The wait is a best effort: its result is not
        # checked.
        await self.exec(SYSTEMD_TMP_CLEANUP_WAIT, timeout_sec=SYSTEMD_TMP_CLEANUP_WAIT_SECONDS, user="root")

    async def discard_failed_start(self) -> None:
        """Release what a start that failed or was cancelled left, and that Harbor's ``stop`` does not delete.
        Harbor's own start leaves nothing."""

    async def _does_template_exist(self) -> bool:
        if self.prepared_image is not None:
            # A prepared image needs no template build; ``start_prepared`` checks what it starts from.
            return True
        from e2b import AsyncTemplate

        return await AsyncTemplate.alias_exists(self.template_plan.alias)

    # A permanent refusal to build must reach the caller on the first attempt.
    @retry(
        # tenacity gives every BaseException to the condition. A cancelled build must end, not build again.
        retry=retry_if_exception_type(Exception) & retry_if_not_exception_type(TemplateNotPreparedError),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _create_template(self) -> None:
        await self.create_template_once()

    async def create_template_once(self) -> None:
        """One try of the template build: nothing with a prepared image, a refusal for an environment that builds no
        template, else ``build_template``."""
        if self.prepared_image is not None:
            # Also for ``force_build``: the deployment prepared the image, so the task's Dockerfile is not built.
            return
        if not self.builds_templates:
            raise TemplateNotPreparedError(
                f"{self.missing_template_text()} of {self.environment_name} is not ready, and this trial "
                "builds no template: prepare the task's templates before its trials"
            )
        await self.build_template()

    def missing_template_text(self) -> str:
        """What a trial that builds no template lacks, for the error of ``create_template_once``."""
        return f"the template {self._template_name}"

    async def build_template(self) -> None:
        """Build the template of ``template_plan`` with E2B's template API."""
        # Keep this optional SDK import inside template creation.
        from e2b import AsyncTemplate, Template

        plan = self.template_plan
        if plan.image is not None:
            template = Template().from_image(image=plan.image)
        elif plan.dockerfile is not None:
            template = Template(file_context_path=str(plan.context_directory)).from_dockerfile(
                dockerfile_content_or_path=plan.dockerfile
            )
        else:
            raise ValueError(f"the plan of the template {plan.alias} has no source")
        # None is E2B's default for both resources.
        await AsyncTemplate.build(
            template=template, alias=plan.alias, cpu_count=plan.cpu_count, memory_mb=plan.memory_mb
        )

    # Retry transient failures only; each call has the session's idempotency key, so that a retry
    # cannot make a second sandbox. Bad requests and capacity refusals fail immediately: verifiers already wait for
    # capacity inside this method, and agent rollouts defer in the queue. An answer that can leave a sandbox
    # (``SandboxCreateError``) fails immediately too.
    # Keep Harbor's startup environment and network policy. A refusal for want of capacity becomes
    # ``SandboxCapacityError``, so that an evaluation waits for capacity instead of failing, and a bad request becomes
    # ``SandboxRequestError``.
    @retry(
        retry=retry_if_exception_type(Exception)
        & retry_if_not_exception_type((SandboxCapacityError, SandboxRequestError, SandboxCreateError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    @override
    async def _create_sandbox(self) -> None:
        await self.create_sandbox_with_capacity_wait()

    async def create_sandbox_with_capacity_wait(self) -> None:
        """Create the sandbox. A separate verifier may try again after a capacity refusal, within its original
        startup budget."""
        verifier = VERIFIER_SESSION_MARKER in self.session_id
        started_at = time.monotonic() if self.started_at is None else self.started_at
        wait_ends_at = started_at + CAPACITY_WAIT_SHARE * self.task_env_config.build_timeout_sec
        pause_seconds = VERIFIER_CAPACITY_FIRST_PAUSE_SECONDS
        while True:
            try:
                await self.create_sandbox_once(wait_ends_at)
                return
            except SandboxCapacityError as exc:
                if not verifier or time.monotonic() + pause_seconds > wait_ends_at:
                    raise
                logger.info("verifier sandbox %s waits %.0f s for capacity: %s", self.session_id, pause_seconds, exc)
                await asyncio.sleep(pause_seconds)
                if time.monotonic() > wait_ends_at:
                    raise
                pause_seconds = min(2 * pause_seconds, VERIFIER_CAPACITY_MAX_PAUSE_SECONDS)

    async def create_sandbox_once(self, create_deadline: float) -> None:
        """Ask the sandbox service for the sandbox once: from the prepared image when the environment has one, by the
        end of the start time limit (``build_timeout_sec``) counted from ``start``, or from now before it
        (``start_prepared``); else from the environment's template (``create_from_template``). A create call waits
        until ``create_deadline``, a ``time.monotonic()`` time, for an earlier call with its key that still runs."""
        if self.prepared_image is None:
            await self.create_from_template(self.template_plan.alias, create_deadline)
            return
        started_at = time.monotonic() if self.started_at is None else self.started_at
        deadline = started_at + self.task_env_config.build_timeout_sec
        await self.start_prepared(self.prepared_image, deadline, create_deadline)

    async def start_prepared(self, image: PreparedImage, deadline: float, create_deadline: float) -> None:
        """Start the sandbox from the prepared image ``image`` by ``deadline``, with its create call by
        ``create_deadline``; both are ``time.monotonic()`` times. Hosted E2B starts a sandbox only from a template,
        so this class refuses with ``TemplateNotPreparedError``."""
        raise TemplateNotPreparedError(
            f"{self.environment_name} has the prepared image {image.image}, and this environment starts a sandbox "
            "only from a template"
        )

    async def create_from_template(self, template: str, create_deadline: float) -> None:
        """Create the sandbox from the template ``template`` once. Raise ``SandboxCapacityError`` when the service
        refused it for want of capacity, and ``SandboxRequestError`` with the service's reason when it answered that
        the request is bad (HTTP 400).

        The SDK sends the call, with its own request timeout and retries. Each call carries the session's
        idempotency key (``sandbox_create_key``). While E2B answers that an earlier call with the key still runs
        (HTTP 409), the call is sent again with the key after a growing pause, until ``create_deadline``. When E2B
        answers that the outcome of an earlier call with the key is unknown (HTTP 422), or still answers 409 at
        ``create_deadline``, the environment takes the running sandbox whose metadata names this session, as if the
        call had made it, or raises ``SandboxCreateError`` without one: a sandbox can still start, so the call is not
        sent again."""
        # Keep these optional SDK imports inside sandbox creation.
        import httpx
        from e2b import (
            AsyncSandbox,
            RateLimitException,
            SandboxException,
            SandboxQuery,
            SandboxState,
            ServiceBusyException,
        )

        pause_seconds = IN_PROGRESS_FIRST_PAUSE_SECONDS
        while True:
            try:
                self._sandbox: AsyncSandbox | None = await AsyncSandbox.create(
                    template=template,
                    metadata=trial_sandbox_metadata(self.environment_name, self.session_id),
                    envs=self._startup_env(),
                    timeout=self._sandbox_timeout_sec,
                    allow_internet_access=self.network_policy.network_mode != NetworkMode.NO_NETWORK,
                    network=self._sandbox_create_network_options(),
                    lifecycle={"on_timeout": "kill"},
                    idempotency_key=sandbox_create_key(self.session_id),
                )
                return
            except (ServiceBusyException, RateLimitException) as exc:
                # A later call keeps the key: an earlier call with it can have made the sandbox, as one whose reply a
                # gateway lost before a 503 of E2B's idempotency store. E2B runs a retryable refusal again.
                raise SandboxCapacityError(f"the sandbox service has no capacity now: {exc}") from exc
            except httpx.TimeoutException as exc:
                # The service holds the create call while it places the sandbox. A service that adds workers can
                # place it later than the SDK waits.
                raise SandboxCapacityError(f"the sandbox service did not place the sandbox in time: {exc}") from exc
            except json.JSONDecodeError as exc:
                # The SDK reads each answer of the create call as JSON. A gateway that timed out before the service
                # placed the sandbox answers 504 with an HTML body, and the SDK then fails here.
                raise SandboxCapacityError(
                    "the sandbox service gave no JSON answer, as its gateway does when it times out"
                ) from exc
            except SandboxException as exc:
                # The SDK keeps the HTTP status of the service's answer. A bad request is definite and final. A 409
                # says that an earlier call with the key still runs: the call waits for its outcome, which E2B then
                # gives to a call with the key. A 422 says that an earlier call with the key has no recorded outcome,
                # and that E2B did not run this call. After either, the earlier call can have made the sandbox, with
                # this session's metadata. The other answers, such as a credential error, stay the SDK's.
                if exc.status_code == 409 and time.monotonic() + pause_seconds < create_deadline:
                    logger.info(
                        "sandbox %s waits %.0f s for an earlier create call that still runs: %s",
                        self.session_id,
                        pause_seconds,
                        exc,
                    )
                    await asyncio.sleep(pause_seconds)
                    pause_seconds = min(2 * pause_seconds, IN_PROGRESS_MAX_PAUSE_SECONDS)
                    continue
                if exc.status_code in (409, 422):
                    query = SandboxQuery(metadata={"session_id": self.session_id}, state=[SandboxState.RUNNING])
                    sandboxes = await AsyncSandbox.list(query=query).next_items()
                    if not sandboxes:
                        raise SandboxCreateError(
                            f"the sandbox service gave no outcome of the create call, and has no running sandbox of "
                            f"the session {self.session_id}: {exc}",
                            exc.status_code,
                        ) from exc
                    await self.attach_sandbox(sandboxes[0].sandbox_id)
                    return
                if exc.status_code != 400:
                    raise
                raise SandboxRequestError(f"the sandbox service refused the sandbox's request: {exc}") from exc

    async def attach_sandbox(self, sandbox_id: str) -> None:
        """Make the running sandbox ``sandbox_id`` this environment's."""
        # Keep this optional SDK import inside sandbox creation.
        from e2b import AsyncSandbox

        self._sandbox = await AsyncSandbox.connect(sandbox_id, timeout=self._sandbox_timeout_sec)


def task_environments(task: Task) -> list[tuple[Path, EnvironmentConfig]]:
    """The environments of a trial of ``task``, each as the directory and the config that Harbor starts it from: the
    task's environment, then each separate verifier environment of the task or of its steps. A verifier that runs in
    the task's environment has no environment of its own."""
    environments = [(task.paths.environment_dir, task.config.environment)]
    for step in task.config.steps or [None]:
        verifier = resolve_verifier_environment_definition(task.config, task.paths, step)
        if verifier is not None:
            environments.append((verifier.directory, verifier.config))
    return environments


async def build_task_templates(environment_class: type[E2BTrialEnvironment], task_path: Path) -> str:
    """Build each template of the trials of the task directory ``task_path`` that does not exist, with the
    environment class ``environment_class``, and return the alias of the template of the task's environment.

    The templates are the ones that a trial of the task builds: the template of the task's environment, which
    ``start`` builds before the agent, and the template of each separate verifier environment of the task or of its
    steps, which the trial builds after the agent. Each has the alias, the resources and the build time limit that it
    has in a trial. A trial after this call finds the templates and does not build them. Raise what a build raises.
    """
    task = Task(task_path)
    aliases: list[str] = []
    with tempfile.TemporaryDirectory(prefix="reef-template-") as trial_directory:
        for environment_dir, environment_config in task_environments(task):
            environment = environment_class(
                environment_dir=environment_dir,
                environment_name=task.short_name,
                session_id=f"{task.short_name}__template",
                trial_paths=TrialPaths(Path(trial_directory)),
                task_env_config=environment_config,
            )
            # A verifier environment that is the task's environment has the task environment's template.
            alias = environment.template_plan.alias
            if alias in aliases:
                continue
            # Trial startup checks the same untagged alias before it builds.
            if not await environment._does_template_exist():
                await environment._create_template()
            aliases.append(alias)
    return aliases[0]


async def build_task_template(task_path: Path) -> str:
    """Build each template of the ``e2b`` trials of the task directory ``task_path`` that does not exist, and return
    the alias of the template of the task's environment (``build_task_templates``).

    The environment class is the one of the process's trials (``e2b_trial_environment``), so a trial after this call
    finds the templates under its own aliases and does not build them. A caller that builds each task's templates
    before its trials keeps the builds out of the trials' environment start limits. Raise what a build raises.
    """
    # Keep the optional Harbor import, and the import of the class, inside the call.
    from harbor.utils.import_path import import_class

    return await build_task_templates(import_class(e2b_trial_environment(os.environ)), task_path)


#: Metadata keys separating trial sandboxes from ``ProgramExecutor`` sandboxes (``reef="sandbox"``).
TRIAL_OWNER_METADATA_KEY = "reef_owner"
TRIAL_ROLE_METADATA_KEY = "reef"
TRIAL_ROLE_METADATA_VALUE = "trial"


def trial_sandbox_metadata(environment_name: str, session_id: str, owner: str | None = None) -> dict[str, str]:
    """Build E2B trial sandbox metadata, attaching ``reef="trial"`` and ``reef_owner`` when configured."""
    resolved = os.environ.get(TRIAL_OWNER_ENV, "").strip() if owner is None else owner.strip()
    metadata = {
        "environment_name": environment_name,
        "session_id": session_id,
        TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE,
    }
    if resolved:
        metadata[TRIAL_OWNER_METADATA_KEY] = resolved
    return metadata


class TrialSandboxClient(ABC):
    """Lists and stops trial sandboxes for orphan reaping."""

    @abstractmethod
    def list_by_owner(self, owner: str) -> Iterable[Any]:
        """Give the running or paused sandboxes tagged with ``reef_owner == owner``. The reaper stops each sandbox
        when it comes, so a listing that reads pages gives each page when it reads it."""

    @abstractmethod
    def kill(self, sandbox_id: str) -> bool:
        """Stop the sandbox ``sandbox_id`` and return whether it existed and was stopped. Several threads call it."""


class _E2BTrialSandboxClient(TrialSandboxClient):
    def list_by_owner(self, owner: str) -> Iterator[Any]:
        from e2b import Sandbox, SandboxQuery, SandboxState

        query = SandboxQuery(
            metadata={
                TRIAL_ROLE_METADATA_KEY: TRIAL_ROLE_METADATA_VALUE,
                TRIAL_OWNER_METADATA_KEY: owner,
            },
            state=[SandboxState.RUNNING, SandboxState.PAUSED],
        )
        paginator = Sandbox.list(query=query)
        while paginator.has_next:
            yield from paginator.next_items()

    def kill(self, sandbox_id: str) -> bool:
        from e2b import Sandbox

        return bool(Sandbox.kill(sandbox_id))


def reap_trial_sandboxes(owner: str, *, client: TrialSandboxClient | None = None) -> int:
    """Stop leftover trial sandboxes tagged with ``reef_owner == owner``.

    Logs and continues when stopping one sandbox fails so one bad item never blocks reaping the rest.
    """
    resolved_owner = owner.strip()
    if not resolved_owner:
        raise ValueError("owner must be a non-empty string")
    active_client = _E2BTrialSandboxClient() if client is None else client

    def _kill(sandbox_id: str) -> bool:
        try:
            return active_client.kill(sandbox_id)
        except Exception as exc:
            logger.warning(
                "could not stop leftover trial sandbox %s for owner %s: %s", sandbox_id, resolved_owner, exc
            )
            return False

    # Each stop starts when the listing gives its sandbox, and the pool waits for the stops also when the listing
    # fails later.
    with ThreadPoolExecutor(PROVIDER_CALL_THREADS, thread_name_prefix="reef-reap") as pool:
        stops = []
        for sandbox in active_client.list_by_owner(resolved_owner):
            metadata = getattr(sandbox, "metadata", None)
            if not isinstance(metadata, dict) or (
                metadata.get(TRIAL_OWNER_METADATA_KEY) != resolved_owner
                or metadata.get(TRIAL_ROLE_METADATA_KEY) != TRIAL_ROLE_METADATA_VALUE
            ):
                continue
            sandbox_id = getattr(sandbox, "sandbox_id", None)
            if not isinstance(sandbox_id, str) or not sandbox_id:
                continue
            stops.append(pool.submit(_kill, sandbox_id))
        stopped = sum(stop.result() for stop in stops)
    if stopped:
        logger.warning("stopped %d leftover trial sandbox(es) for owner %s", stopped, resolved_owner)
    return stopped


__all__ = [
    "COPY_MODES_TEMPLATE_SUFFIX",
    "TRIAL_OWNER_METADATA_KEY",
    "E2BTrialEnvironment",
    "TemplateNotPreparedError",
    "TemplatePlan",
    "TrialSandboxClient",
    "build_task_template",
    "build_task_templates",
    "dockerfile_with_copy_modes",
    "reap_trial_sandboxes",
    "task_environments",
    "task_template_alias",
    "template_spec_hash",
    "trial_sandbox_metadata",
]
