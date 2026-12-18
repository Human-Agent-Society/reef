"""Reef's Harbor environment for task trials on an AgentENV deployment.

``KillOnTimeoutE2BEnvironment`` is ``E2BTrialEnvironment`` (:mod:`reef.execution.sandbox.e2b.trial`) for AgentENV,
whose E2B template builds take no files. ``REEF_E2B_DOCKERFILE_BUILD=aenv`` makes it build a task's Dockerfile with
``aenv build`` (:mod:`reef.execution.sandbox.agentenv.build`). There, ``REEF_E2B_COMPOSE=aenv`` also makes it run the
Compose project of a task that has one in one sandbox, so that the agent reaches the task's other services
(:mod:`reef.execution.sandbox.agentenv.compose`). When a deployment supplies verified images for the task, AgentENV
can start each environment from its image (:mod:`reef.execution.sandbox.agentenv.images`). Without these variables
and without prepared images, the class behaves as its base does.

The shared ``environment_config`` selects this class for Reef's Harbor rollouts and generator checks through the
``import_path`` that saved trial configs keep, ``reef.execution.sandbox.e2b:KillOnTimeoutE2BEnvironment``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, override

import aiohttp
from harbor.environments.base import ExecResult
from harbor.environments.definition import effective_exec_cwd
from harbor.models.task.config import NetworkMode
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from tenacity import retry, retry_if_exception_type, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from reef.execution.sandbox.agentenv.attempts import current_attempt
from reef.execution.sandbox.agentenv.build import (
    DOCKERFILE_BUILD_VARIABLE,
    AgentEnvTemplates,
    DockerfileBuild,
    TemplateBuildDeferredError,
    dockerfile_build,
    dockerfile_sets_start_command,
)
from reef.execution.sandbox.agentenv.compose import (
    COMPOSE_FILE,
    COMPOSE_VARIABLE,
    AgentEnvComposeOps,
    ComposeHost,
    ComposeSandbox,
    ImageNotFoundError,
    compose_mode,
    compose_project,
    main_image,
)
from reef.execution.sandbox.agentenv.images import (
    ColdSandbox,
    ColdSandboxError,
    PreparedImageHost,
    create_sandbox,
    is_missing_snapshot,
    network_body,
    start_prepared_image,
)
from reef.execution.sandbox.e2b.trial import (
    CAPACITY_WAIT_SHARE,
    E2BTrialEnvironment,
    TemplateNotPreparedError,
    build_task_templates,
)
from reef.execution.sandbox.prepared_images import PreparedImage
from reef.execution.sandbox.process import SandboxCapacityError, SandboxCreateError, SandboxRequestError

logger = logging.getLogger("reef.execution.sandbox.e2b")

#: The end of the template alias that ``aenv build`` builds, so that it never names a template of E2B's template API,
#: which AgentENV builds without the task's files.
AENV_TEMPLATE_SUFFIX = "__aenv"
#: The longest wait for the deletion of a sandbox whose start failed, in seconds.
DELETE_WAIT_SECONDS = 30.0


class KillOnTimeoutE2BEnvironment(E2BTrialEnvironment, ComposeHost, PreparedImageHost):
    """``E2BTrialEnvironment`` on an AgentENV deployment.

    Values: those of ``E2BTrialEnvironment``. ``dockerfile_build`` is the value of ``REEF_E2B_DOCKERFILE_BUILD``
    when it was made. With ``dockerfile_build`` ``aenv``, ``aenv build`` builds the template of a task that builds
    its image from a Dockerfile on the AgentENV deployment (``reef.execution.sandbox.agentenv.build``), and its alias
    ends with ``AENV_TEMPLATE_SUFFIX``. When ``builds_templates`` is false, ``_does_template_exist`` is true only for
    a ready template.

    ``compose_ops`` is not None if and only if ``REEF_E2B_COMPOSE`` was ``aenv`` when the environment was made and
    the environment directory has ``docker-compose.yaml``. ``REEF_E2B_COMPOSE=aenv`` needs ``dockerfile_build``
    ``aenv``: the constructor raises ``ValueError`` without it. The environment then runs the task's Compose project
    in one AgentENV sandbox (``start_compose``), and it differs from the above in these points:

    - The sandbox is the guest of the project, and each command and file transfer of the trial goes to the ``main``
      service. The project's services reach one another by name.
    - The environment uses no template. ``aenv build --image`` builds the task's Dockerfile into the image of
      ``main`` (``main_image`` of the template alias); a task with a ``docker_image`` runs that image.
      ``_create_template`` builds the image, and ``_does_template_exist`` is false, because AgentENV does not tell
      whether it has an image. A start builds the image only after AgentENV refused the project for a missing image.
    - AgentENV pauses the sandbox at its timeout, and does not delete it: ``aenv compose up`` sets no other policy.
    - The start does not wait for systemd: the first process of ``main`` is the project's command.

    With a ``prepared_image``, a Compose project uses the verified digest for its main service, and
    ``_create_sandbox`` starts the image on AgentENV (``start_prepared_image`` of
    ``reef.execution.sandbox.agentenv.images``), through this class's ``PreparedImageHost`` operations. When a later
    step of its ``start`` fails or is cancelled, the start deletes that sandbox.

    When ``creates_on_agentenv`` holds, Reef sends the sandbox's create call to AgentENV itself (``create_sandbox`` of
    ``reef.execution.sandbox.agentenv.images``), with the E2B SDK's body, and then connects the SDK to the sandbox.
    The call waits for capacity for ``CAPACITY_WAIT_SHARE`` of the start time limit, and is not sent again after an
    answer that can leave a sandbox. Else the SDK sends it, as the base class does.

    Purpose: as ``E2BTrialEnvironment``. ``build_task_template`` makes one that builds templates.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # The base constructor reads the suffix of the template alias, which depends on the build mode.
        self.dockerfile_build = dockerfile_build(os.environ)
        runs_compose = compose_mode(os.environ) == "aenv"
        if runs_compose and self.dockerfile_build != "aenv":
            raise ValueError(f"{COMPOSE_VARIABLE}=aenv needs {DOCKERFILE_BUILD_VARIABLE}=aenv")
        super().__init__(*args, **kwargs)
        self.compose_ops: AgentEnvComposeOps | None = (
            AgentEnvComposeOps(self) if runs_compose and (self.environment_dir / COMPOSE_FILE).is_file() else None
        )

    @override
    def template_alias_suffix(self) -> str:
        if not self.task_env_config.docker_image and self.dockerfile_build == "aenv":
            return AENV_TEMPLATE_SUFFIX
        return super().template_alias_suffix()

    @override
    async def start_sandbox(self, force_build: bool) -> None:
        if self.compose_ops is not None:
            await self.start_compose(force_build)
        else:
            await super().start_sandbox(force_build)

    @override
    async def discard_failed_start(self) -> None:
        # The sandbox of a prepared image that a later step of the start did not finish, such as Harbor's
        # directories or uploads, is this start's own.
        if self.prepared_image is not None and self._sandbox is not None:
            await self.discard_sandbox(self._sandbox.sandbox_id)

    async def start_compose(self, force_build: bool) -> None:
        """Start the task's Compose project in one AgentENV sandbox, and make that sandbox this environment's.

        The project is ``compose_project`` of the task's Compose file, with the image of ``main`` and this
        environment's startup variables. The sandbox has the task's CPU and memory for all services, and this
        environment's lifetime; the start has the task's build time limit. ``force_build`` builds the image of
        ``main`` first. Else the image is built only when AgentENV has none, and then the start runs once more. A
        network policy other than ``public`` is applied to the sandbox after the start. A start that fails after
        AgentENV made the sandbox deletes it.

        Raise ``TemplateNotPreparedError`` when the image of ``main`` is missing and this environment builds no
        template, and ``ComposeStartError`` when AgentENV cannot start the project.
        """
        # Keep this optional SDK import inside sandbox creation.
        from e2b import AsyncSandbox

        from reef.execution.sandbox.e2b import delete_sandbox, prepare_guest

        templates = AgentEnvTemplates.from_environ(os.environ)
        image = (
            self.prepared_image.image if self.prepared_image else self.task_env_config.docker_image
        ) or main_image(self._template_name)[1]
        cpus = self._effective_cpus
        sandbox = ComposeSandbox(
            project=compose_project((self.environment_dir / COMPOSE_FILE).read_text(), image, self._startup_env()),
            cpu_count=None if cpus is None else int(cpus),
            memory_mb=self._effective_memory_mb,
            lifetime_seconds=self._sandbox_timeout,
            startup_seconds=min(max(math.ceil(self.task_env_config.build_timeout_sec), 1), 86400),
        )
        if self.prepared_image is not None:
            sandbox_id = await sandbox.start(templates)
        elif force_build:
            await self._create_template()
            sandbox_id = await sandbox.start(templates)
        else:
            try:
                sandbox_id = await sandbox.start(templates)
            except ImageNotFoundError:
                await self._create_template()
                sandbox_id = await sandbox.start(templates)
        try:
            await prepare_guest(templates, sandbox_id)
            self._sandbox = await AsyncSandbox.connect(sandbox_id, timeout=self._sandbox_timeout)
        finally:
            # Harbor's stop deletes only the sandbox that this environment holds.
            if self._sandbox is None:
                await delete_sandbox(templates, sandbox_id)
        if self.network_policy.network_mode != NetworkMode.PUBLIC:
            await self._apply_network_policy(self.network_policy)
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()

    @override
    async def host_exec(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        # Keep this optional SDK import inside the command.
        from e2b.sandbox.commands.command_handle import CommandExitException

        handle = await self._dispatch_command(command, cwd=None, env=None, timeout_sec=timeout_sec, user="root")
        try:
            result = await handle.wait()
        except CommandExitException as error:
            # A non-zero exit is a result, as in Harbor's exec.
            result = error
        return ExecResult(stdout=result.stdout, stderr=result.stderr, return_code=result.exit_code)

    @override
    async def host_write(self, path: str, data: bytes) -> None:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        await self._sandbox.files.write(path, data)

    @override
    async def host_read(self, path: str) -> bytes:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        return bytes(await self._sandbox.files.read(path, format="bytes"))

    # With a Compose project, the trial's commands and files go to the main service. Else they are Harbor's.
    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self.compose_ops is None:
            return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
        return await self.compose_ops.exec(
            command,
            cwd=effective_exec_cwd(cwd, self.task_env_config.workdir, self._workdir),
            env=self._merge_env(env),
            timeout_sec=timeout_sec,
            user=self._resolve_user(user),
        )

    @override
    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        if self.compose_ops is None:
            await super().upload_file(source_path, target_path)
        else:
            await self.compose_ops.upload_file(source_path, target_path)

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        if self.compose_ops is None:
            await super().upload_dir(source_dir, target_dir)
        else:
            await self.compose_ops.upload_dir(source_dir, target_dir)

    @override
    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        if self.compose_ops is None:
            await super().download_file(source_path, target_path)
        else:
            await self.compose_ops.download_file(source_path, target_path)

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        if self.compose_ops is None:
            await super().download_dir(source_dir, target_dir)
        else:
            await self.compose_ops.download_dir(source_dir, target_dir)

    @override
    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        if self.compose_ops is None:
            return await super().is_dir(path, user=user)
        return await self.compose_ops.is_dir(path, user=self._resolve_user(user))

    @override
    async def is_file(self, path: str, user: str | int | None = None) -> bool:
        if self.compose_ops is None:
            return await super().is_file(path, user=user)
        return await self.compose_ops.is_file(path, user=self._resolve_user(user))

    @property
    def builds_with_aenv(self) -> bool:
        """Whether ``aenv build`` builds this trial's template: the task builds from a Dockerfile, and
        ``REEF_E2B_DOCKERFILE_BUILD`` is ``aenv``."""
        return self.dockerfile_build == "aenv" and not self.task_env_config.docker_image

    @property
    def creates_on_agentenv(self) -> bool:
        """Whether AgentENV's own create call (``create_sandbox``) creates this environment's sandbox: the environment
        has a prepared image, or ``dockerfile_build`` is ``aenv``. Either needs an AgentENV deployment at
        ``E2B_API_URL`` (``AgentEnvTemplates.from_environ``), which is the only address that gets the call and its
        ``Prefer`` header."""
        return self.prepared_image is not None or self.dockerfile_build == "aenv"

    @override
    async def _does_template_exist(self) -> bool:
        if self.prepared_image is not None:
            # A prepared image needs no template build; ``start_prepared_image`` (AgentENV) checks its template.
            return True
        if self.compose_ops is not None:
            return False
        if not self.builds_with_aenv:
            return await super()._does_template_exist()
        if self.builds_templates:
            # An AgentENV alias can name a template that is still building or that failed. ``ensure_aenv_template``
            # in ``build_template`` reads its status and returns at once for a ready template.
            return False
        state = await AgentEnvTemplates.from_environ(os.environ).state(self._template_name)
        return state is not None and state.status == "ready"

    # The base class's rule, with one more error that ends a build at once: an AgentENV deployment that defers new
    # template builds.
    @retry(
        # tenacity gives every BaseException to the condition. A cancelled build must end, not build again.
        retry=retry_if_exception_type(Exception)
        & retry_if_not_exception_type((TemplateNotPreparedError, TemplateBuildDeferredError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    @override
    async def _create_template(self) -> None:
        await self.create_template_once()

    @override
    def missing_template_text(self) -> str:
        if self.compose_ops is None:
            return super().missing_template_text()
        return f"the image {main_image(self._template_name)[1]} of the main service"

    @override
    async def build_template(self) -> None:
        """With a Compose project, ``aenv build --image`` builds the image of the main service; with
        ``builds_with_aenv``, ``aenv build`` builds the template; else the base class builds it."""
        from reef.execution.sandbox.e2b import build_image, ensure_aenv_template

        if self.compose_ops is not None:
            if not self.task_env_config.docker_image:
                image_build = DockerfileBuild(
                    context_dir=self.environment_dir,
                    dockerfile=self._environment_definition_path,
                    alias=main_image(self._template_name)[0],
                    cpu_count=None,
                    memory_mb=None,
                    timeout_seconds=min(max(math.ceil(self.task_env_config.build_timeout_sec), 1), 86400),
                    start_command=True,
                    image=True,
                )
                await build_image(AgentEnvTemplates.from_environ(os.environ), image_build)
            return
        if self.builds_with_aenv:
            dockerfile = self._environment_definition_path.read_text()
            cpus = self._effective_cpus
            build = DockerfileBuild(
                context_dir=self.environment_dir,
                dockerfile=self._environment_definition_path,
                alias=self._template_name,
                cpu_count=None if cpus is None else int(cpus),
                memory_mb=self._effective_memory_mb,
                timeout_seconds=min(max(math.ceil(self.task_env_config.build_timeout_sec), 1), 86400),
                start_command=dockerfile_sets_start_command(dockerfile),
            )
            await ensure_aenv_template(AgentEnvTemplates.from_environ(os.environ), build)
            return
        await super().build_template()

    # The base class's rule, with one more error that ends a create at once: a failed cold start. On AgentENV each
    # create call is sent once (``create_sandbox``), because a sandbox can still start after an unreadable,
    # unstructured or gateway-timed-out answer. The parity test in tests/sandbox/test_agentenv_trial.py compares the
    # body of the call with the SDK's.
    @retry(
        retry=retry_if_exception_type(Exception)
        & retry_if_not_exception_type(
            (SandboxCapacityError, SandboxRequestError, SandboxCreateError, ColdSandboxError)
        ),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    @override
    async def _create_sandbox(self) -> None:
        """AgentENV handles placement within a single create request. On hosted E2B, a separate verifier may
        retry a capacity refusal within its original startup budget."""
        if self.creates_on_agentenv:
            await self.create_sandbox_once(self.agentenv_create_deadline())
            return
        await self.create_sandbox_with_capacity_wait()

    def agentenv_create_deadline(self) -> float:
        """Reserve a share of the remaining startup time for attach and readiness after placement."""
        now = time.monotonic()
        started = now if self.started_at is None else self.started_at
        return now + CAPACITY_WAIT_SHARE * max(0.0, started + self.task_env_config.build_timeout_sec - now)

    @override
    async def start_prepared(self, image: PreparedImage, deadline: float, create_deadline: float) -> None:
        await start_prepared_image(self, AgentEnvTemplates.from_environ(os.environ), image, deadline, create_deadline)

    @override
    async def create_from_template(self, template: str, create_deadline: float) -> None:
        """As the base class, but with ``creates_on_agentenv``, ``create_sandbox`` sends E2B's create call with the
        body that the SDK sends, by ``create_deadline``, and the SDK then connects to the new sandbox. That raises
        what ``create_sandbox`` raises, and ``SandboxCreateError`` when the connect fails, after it deleted the
        sandbox."""
        if self.creates_on_agentenv:
            body: dict[str, object] = {
                "templateID": template,
                "timeout": self._sandbox_timeout,
                # The SDK's lifecycle {"on_timeout": "kill"}: AgentENV deletes the sandbox at its timeout.
                "autoPause": False,
                "secure": True,
                "allow_internet_access": self.network_policy.network_mode != NetworkMode.NO_NETWORK,
                "metadata": {"environment_name": self.environment_name, "session_id": self.session_id},
                "envVars": self._startup_env(),
            }
            network = self._sandbox_create_network_options()
            if network is not None:
                body["network"] = network_body(network)
            templates = AgentEnvTemplates.from_environ(os.environ)
            sandbox_id = await create_sandbox(templates, "/sandboxes", body, create_deadline)
            try:
                await self.attach_sandbox(sandbox_id)
            except BaseException as error:
                # Harbor's stop deletes only a sandbox that the environment holds.
                await self.discard_sandbox(sandbox_id)
                if not isinstance(error, Exception):
                    raise
                raise SandboxCreateError(f"could not connect to the new sandbox {sandbox_id}: {error}", 201) from error
            return
        # The open attempt cannot name a sandbox of the SDK's create, so it stays where it is.
        attempt = current_attempt()
        if attempt is not None:
            attempt.pinned = True
        await super().create_from_template(template, create_deadline)

    @override
    async def start_from_template(self, template_id: str) -> bool:
        # An environment with a prepared image creates on AgentENV (``creates_on_agentenv``).
        create_deadline = self.agentenv_create_deadline()
        try:
            await self.create_from_template(template_id, create_deadline)
        except (SandboxRequestError, SandboxCreateError) as error:
            # create_sandbox keeps AgentENV's answer of a bad request as the cause of its error. Only the answer's
            # status and the ``message`` of its JSON body are read.
            answer = error.__cause__ if isinstance(error, SandboxRequestError) else error
            if not isinstance(answer, SandboxCreateError) or not is_missing_snapshot(
                answer.status, answer.detail, template_id
            ):
                raise
            return False
        return True

    @override
    def cold_sandbox(self, image: str) -> ColdSandbox:
        # The values of the create call in create_from_template, and the task's CPU and memory of a template build.
        cpus = self._effective_cpus
        return ColdSandbox(
            image=image,
            timeout_seconds=self._sandbox_timeout,
            allow_internet_access=self.network_policy.network_mode != NetworkMode.NO_NETWORK,
            network=self._sandbox_create_network_options(),
            metadata={"environment_name": self.environment_name, "session_id": self.session_id},
            env_vars=self._startup_env(),
            cpu_count=None if cpus is None else int(cpus),
            memory_mb=self._effective_memory_mb,
        )

    @override
    async def discard_sandbox(self, sandbox_id: str) -> None:
        """Delete the sandbox ``sandbox_id``, which a start from a prepared image made and did not finish, and hold no
        sandbox: Harbor's ``stop`` deletes only a sandbox that the environment holds. The delete waits at most
        ``DELETE_WAIT_SECONDS``. A delete that fails is logged, and AgentENV deletes the sandbox at the end of its
        lifetime."""
        from reef.execution.sandbox.e2b import delete_sandbox

        self._sandbox = None
        try:
            await asyncio.wait_for(
                delete_sandbox(AgentEnvTemplates.from_environ(os.environ), sandbox_id), DELETE_WAIT_SECONDS
            )
        except (TimeoutError, aiohttp.ClientError) as error:
            logger.warning("could not delete the sandbox %s of a failed start: %s", sandbox_id, error)

    @override
    @asynccontextmanager
    async def start_command(self, command: str) -> AsyncIterator[asyncio.Future[None]]:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        # No user, directory or variable: the command runs as the image's own. A timeout of 0 sets no limit on it.
        handle = await self._sandbox.commands.run(cmd=command, background=True, timeout=0)

        async def end() -> None:
            await handle.wait()

        ended = asyncio.ensure_future(end())
        try:
            yield ended
        finally:
            if not ended.done():
                ended.cancel()
            elif not ended.cancelled():
                # The command's error, if it had one, counts as read.
                ended.exception()
            # This runs also when the end was never awaited. The command keeps running after the disconnect.
            await handle.disconnect()

    @override
    async def command_passes(self, command: str, timeout_seconds: int) -> bool:
        # Keep this optional SDK import inside sandbox creation.
        from e2b.sandbox.commands.command_handle import CommandExitException

        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        try:
            await self._sandbox.commands.run(cmd=command, timeout=timeout_seconds)
        except CommandExitException:
            return False
        return True


async def build_task_template(task_path: Path) -> str:
    """Build each template of the ``e2b`` trials of the task directory ``task_path`` that does not exist, and return
    the alias of the template of the task's environment.

    The templates are the ones that a trial of the task builds: the template of the task's environment, which
    ``KillOnTimeoutE2BEnvironment.start`` builds before the agent, and the template of each separate verifier
    environment of the task or of its steps, which the trial builds after the agent. Each has the alias, the
    resources and the build time limit that it has in a trial. A trial after this call finds the templates and does
    not build them. So a caller that builds each task's templates before its trials keeps the builds out of the
    trials' environment start limits. With ``REEF_E2B_DOCKERFILE_BUILD`` ``aenv``, a build waits for a free AgentENV
    builder until its build time limit (``ensure_aenv_template``). Raise what a build raises, such as
    ``TimeoutError`` at that limit.

    A task environment that runs a Compose project has no template: the call builds the image of its ``main``
    service, on every call, and still returns the alias (``build_task_main_image``).
    """
    return await build_task_templates(KillOnTimeoutE2BEnvironment, task_path)


async def build_task_main_image(task_path: Path) -> str | None:
    """Build the image of the ``main`` service of the Compose project of the task directory ``task_path``, and return
    its reference. Return None, and build nothing, when a trial of the task runs no Compose project
    (``KillOnTimeoutE2BEnvironment.compose_ops`` is None) or runs the task's ``docker_image`` as ``main``.

    A trial of the task after this call finds the image, and does not build it. A caller that makes the task's
    templates without ``build_task_template`` calls this for the image. The build waits for a free AgentENV builder
    until the task's build time limit, and raises what the build raises.
    """
    task = Task(task_path)
    with tempfile.TemporaryDirectory(prefix="reef-template-") as trial_directory:
        environment = KillOnTimeoutE2BEnvironment(
            environment_dir=task.paths.environment_dir,
            environment_name=task.short_name,
            session_id=f"{task.short_name}__template",
            trial_paths=TrialPaths(Path(trial_directory)),
            task_env_config=task.config.environment,
        )
        if environment.compose_ops is None or environment.task_env_config.docker_image:
            return None
        await environment._create_template()
        return main_image(environment._template_name)[1]


__all__ = [
    "AENV_TEMPLATE_SUFFIX",
    "KillOnTimeoutE2BEnvironment",
    "build_task_main_image",
    "build_task_template",
]
