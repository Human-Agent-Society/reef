"""Harbor task environments: where Harbor builds a task's ``environment/Dockerfile`` and runs its agent and verifier.

A Harbor task environment is the ``-e`` type of ``harbor run``, or the ``environment.type`` of a trial. Harbor starts
it, builds the task's image in it, runs the agent and the verifier there, and stops it. This module names the
environment types, and gives the Harbor environment config of a task's trial in
each (``environment_config``), with the prepared images that a training process's deployment names for its tasks
(``task_images_from_environ``); it starts nothing.

An executor is a different thing: a ``ProgramExecutor`` (:mod:`reef.execution.sandbox.process`) launches one program, such as
a harness's pinned binary, and ``ExecutorEnvironment`` (:mod:`reef.execution.sandbox.environment`) adapts one to Harbor's
``BaseEnvironment`` without building a task image, so neither builds or runs a Harbor task. A caller that runs
Harbor tasks selects an environment by name, instead of naming a provider's package.
"""

from __future__ import annotations

import logging
import math
import os
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import NotRequired, TypedDict

from reef.core.values import strict_json_object
from reef.core.work.images import PreparedImage, PreparedImageJson
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.remote import REMOTE_TASK_ENVIRONMENTS, deployment_owner

#: Every Harbor task environment type Reef passes to Harbor: local Docker, and each cloud type in
#: ``REMOTE_TASK_ENVIRONMENTS``.
HARBOR_TASK_ENVIRONMENTS: tuple[str, ...] = ("docker", *REMOTE_TASK_ENVIRONMENTS)
#: Harbor's time limits for a task whose ``task.toml`` names none, in seconds.
HARBOR_BUILD_TIMEOUT_S = 600
HARBOR_VERIFIER_TIMEOUT_S = 600
#: What a cloud sandbox of a trial lives beyond the time limits that ``environment_config`` adds up: the agent's setup
#: within Harbor's default limit, and the file transfers.
SANDBOX_LIFETIME_MARGIN_S = 3600
#: Reef's maximum lifetime of an E2B or Modal sandbox, in seconds; a lifetime Reef computes is never longer.
SANDBOX_LIFETIME_MAX_S = 24 * 60 * 60
#: The lifetime of the Modal sandbox of a trial whose agent has no time limit, in seconds.
MODAL_SANDBOX_DEFAULT_S = 2 * 60 * 60
#: Docker trial environment. It gives Harbor's default Linux command an init process.
HARBOR_DOCKER_ENVIRONMENT = "reef.execution.sandbox.docker_trial:DockerTrialEnvironment"
#: E2B trial environment stored in Harbor configurations. It deletes the sandbox at its timeout.
HARBOR_E2B_ENVIRONMENT = "reef.execution.sandbox.e2b.trial:E2BTrialEnvironment"
#: The variable that names the E2B trial environment of a process, as ``module:Class``, in place of
#: ``HARBOR_E2B_ENVIRONMENT`` (``e2b_trial_environment``).
E2B_TRIAL_ENVIRONMENT_VARIABLE = "REEF_E2B_TRIAL_ENVIRONMENT"
#: The deployment owner inherited by Harbor trial processes.
TRIAL_OWNER_ENV = "REEF_TRIAL_SANDBOX_OWNER"
#: Modal trial environment stored in Harbor configurations. It reports capacity refusals as Reef sandbox errors.
HARBOR_MODAL_ENVIRONMENT = "reef.execution.sandbox.modal.trial:ModalTrialEnvironment"
#: The variable of a training process that names the manifest of its tasks' prepared images
#: (``task_images_from_environ``).
TASK_IMAGES_VARIABLE = "REEF_TASK_IMAGES"


@contextmanager
def service_trial_sandboxes(provider: str, work_directory: Path) -> Iterator[None]:
    """Own the configured trial sandboxes for the life of a service process.

    Harbor trials and their child processes inherit one stable owner. A startup can sweep leftovers only
    while it has exclusive use of the deployment directory. Overlapping replicas share the lock while
    they serve, so a peer can neither reap live trials nor start trials during an earlier startup sweep.
    """
    # The provider is only a default. An evaluation can request E2B on a Docker or Modal deployment.
    previous = os.environ.get(TRIAL_OWNER_ENV)
    if provider != "e2b" and not (
        (previous or "").strip()
        or os.environ.get(E2B_TRIAL_ENVIRONMENT_VARIABLE, "").strip()
        or all(os.environ.get(name, "").strip() for name in REMOTE_TASK_ENVIRONMENTS["e2b"])
    ):
        yield
        return

    from fcntl import LOCK_EX, LOCK_NB, LOCK_SH, flock

    owner = (previous or "").strip() or deployment_owner(work_directory)
    work_directory.mkdir(parents=True, exist_ok=True)
    with (work_directory / ".trial-owner.lock").open("a") as lease:
        try:
            flock(lease, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            pass
        else:
            reap_service_trial_sandboxes(owner)
        flock(lease, LOCK_SH)
        os.environ[TRIAL_OWNER_ENV] = owner
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(TRIAL_OWNER_ENV, None)
            else:
                os.environ[TRIAL_OWNER_ENV] = previous


def reap_service_trial_sandboxes(owner: str) -> None:
    """Try the optional provider only when a service has exclusive use of the deployment directory."""
    try:
        import httpx
        from e2b import AuthenticationException, SandboxException, ServiceBusyException

        from reef.execution.sandbox.e2b.trial import reap_trial_sandboxes
    except ImportError as error:
        logging.getLogger(__name__).warning("Cannot check E2B trial sandboxes without the provider: %s", error)
        return
    # The SDK maps 401 and 503 to independent exceptions outside the SandboxException hierarchy.
    try:
        reap_trial_sandboxes(owner)
    except (
        AuthenticationException,
        ServiceBusyException,
        SandboxException,
        httpx.HTTPError,
        OSError,
        ValueError,
    ) as exc:
        logging.getLogger(__name__).warning("Could not list E2B trial sandboxes for %s: %s", owner, exc)


def checked_task_environment(environment: object, label: str = "the Harbor environment") -> str:
    """``environment`` as one of ``HARBOR_TASK_ENVIRONMENTS``.

    Raise ``ValueError`` that names ``label`` for a value outside them, or one that is not a ``str``.
    """
    if not isinstance(environment, str) or environment not in HARBOR_TASK_ENVIRONMENTS:
        raise ValueError(f"{label} must be {' or '.join(HARBOR_TASK_ENVIRONMENTS)}, not {environment!r}")
    return environment


class HarborEnvironmentConfig(TypedDict):
    """The ``environment`` section of a Harbor trial config, as ``environment_config`` makes it.

    Values: ``type`` is the selected environment and ``import_path`` names its Reef subclass.
    ``kwargs`` is present if and only if it is not empty. Its keys are ``sandbox_timeout_secs``, on
    ``e2b`` and ``modal``, an integer number of seconds at most ``SANDBOX_LIFETIME_MAX_S``; ``modal_vm_runtime``, on
    ``modal`` only, True; ``builds_templates``, on ``e2b`` only, False; and, on ``e2b`` only and together,
    ``prepared_images``, a non-empty JSON list of ``PreparedImage`` objects, and ``task_directory``, the absolute
    path of the task. A ``modal`` value always has ``sandbox_timeout_secs``. An ``e2b`` value has it if and only if
    the trial's agent has a time limit.
    Purpose: ``environment_config`` makes one, and two callers read it. The task rollout runner gives the whole value
    to an in-process Harbor trial as its environment config, through reef-eval's overrides. Harbor then makes the
    class of ``import_path`` when the value has one, and the class of ``type`` otherwise. The generator's check on
    ``e2b`` reads ``import_path`` and ``kwargs`` for the ``-e`` and ``--ek`` options of its ``harbor run`` child. The
    config that Harbor's command line makes from those options has the import path and no ``type``.
    """

    type: str
    import_path: NotRequired[str]
    kwargs: NotRequired[dict[str, bool | int | str | list[PreparedImageJson]]]


def trial_import_path(environment: str) -> str | None:
    """The trusted environment override used for both preflight and Harbor trials."""
    if environment == "docker":
        return HARBOR_DOCKER_ENVIRONMENT
    if environment == "e2b":
        return e2b_trial_environment(os.environ)
    if environment == "modal":
        return HARBOR_MODAL_ENVIRONMENT
    return None


def package_source(environment: str) -> str:
    """Deployment grant for this environment. A missing grant disables packages, including retries."""
    grants = strict_json_object(os.environ.get("REEF_HARBOR_PACKAGE_SOURCES", '{"docker":"catalog"}').encode())
    source = grants.get(checked_task_environment(environment))
    if not isinstance(source, str) or source not in ("workspace", "catalog"):
        raise ValueError(f"this deployment does not authorize Harbor packages on {environment}")
    return source


def package_capabilities(environment: str) -> dict[str, str | bool]:
    """Static deployment checks for the default task environment. No package, trial or model is opened."""
    try:
        source = package_source(environment)
    except ValueError:
        source = "disabled"

    def accepts(*, compose: bool, task: bool = False) -> bool:
        if source == "disabled":
            return False
        try:
            package_needs_overlay(environment, compose=compose, task_compose=task)
        except ValueError:
            return False
        return True

    return {
        "source": source,
        "standalone": accepts(compose=False),
        "services": accepts(compose=True),
        "task_services": accepts(compose=True, task=True),
    }


def package_needs_overlay(environment: str, *, compose: bool, task_compose: bool = False) -> bool:
    """Check provider restrictions before startup and return whether the agent needs a Compose file.

    Harbor validates instance capabilities when it constructs the actual environment. For a standalone
    ACP agent Docker still needs the internal network definition, since it cannot switch a public
    container to offline mode. Other providers must enforce the offline policy through BaseEnvironment.
    """
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType

    try:
        provider = EnvironmentFactory.get_environment_class(
            EnvironmentType(environment), trial_import_path(environment)
        )
    except (ImportError, AttributeError, TypeError) as exc:
        raise ValueError(f"the Harbor environment for {environment} is unavailable") from exc
    check = getattr(provider, "validate_harbor_package", None)
    if check is not None:
        check(compose=compose or task_compose)
    if task_compose:
        # Native Compose support alone does not tell Harbor to use the checked project in place of the raw task.
        supports = getattr(provider, "supports_harbor_task_services", None)
        if not callable(supports) or supports() is not True:
            raise ValueError("this environment cannot combine a Harbor package with task services")
    return compose or task_compose or environment == "docker"


def environment_config(
    environment: str,
    task_path: Path,
    agent: Mapping[str, object] | None = None,
    *,
    builds_templates: bool = True,
    offline_agent: bool = False,
    prepared_images: Sequence[PreparedImage] = (),
) -> HarborEnvironmentConfig:
    """The Harbor environment config of a trial of the task ``task_path`` in the Harbor environment type
    ``environment``, with the Harbor agent config ``agent``.

    ``agent`` has the field names of Harbor's ``AgentConfig``. None is an agent that sets no time limit of its own,
    such as the ``oracle`` and ``nop`` agents of the generator's checks. ``builds_templates`` false makes an ``e2b``
    trial start only from templates that exist: it fails instead of building a missing one. ``prepared_images`` are
    the images that a deployment verified for this version of the task; only a trusted caller gives them, never the
    task's files. An ``e2b`` trial starts each environment that has one from it, and builds nothing for it. Raise
    ``ValueError`` for ``builds_templates`` false or for prepared images on any other type.

    It includes the type of the environment and the following overrides.

    - ``import_path`` on ``docker`` selects ``HARBOR_DOCKER_ENVIRONMENT``, which enables Docker's init for
      Harbor's default Linux command so that Compose can stop it gracefully.

    - ``import_path`` on ``e2b``: ``HARBOR_E2B_ENVIRONMENT``, Harbor's E2B environment with its sandbox deleted at its
      timeout (:mod:`reef.execution.sandbox.e2b.trial`). Harbor's own class leaves the timeout to the
      service, and a self-hosted service can pause the sandbox instead. Harbor makes the class of ``import_path`` and
      does not read ``type`` then. That class is an ``e2b`` environment too.
    - ``import_path`` on ``modal``: ``HARBOR_MODAL_ENVIRONMENT``, Harbor's Modal environment whose sandbox creation
      raises Reef's sandbox errors for Modal's refusals (:mod:`reef.execution.sandbox.modal.trial`). That
      class is a ``modal`` environment too.
    - ``kwargs.offline_agent`` on ``modal`` enables network policy changes for standalone ACP.
    - ``kwargs.builds_templates`` on ``e2b``: False when ``builds_templates`` is false. Harbor gives it to the class of
      the trial's environment and of each of its separate verifier environments.
    - ``kwargs.prepared_images`` and ``kwargs.task_directory`` on ``e2b``, when ``prepared_images`` is not empty: the
      JSON list of the images, and the absolute path of ``task_path``. Harbor gives both to the same classes, and
      each one selects the image of its own directory and ``docker_image``.
    - ``kwargs.modal_vm_runtime`` on ``modal``: True when the task has ``environment/docker-compose.yaml`` and its
      ``task.toml`` asks for no GPU. Modal's default runtime puts each Compose service on the host network, and
      Compose refuses that for a service that names its networks. The VM runtime keeps the task's networks and their
      DNS aliases, but it has no GPUs.
    - ``kwargs.sandbox_timeout_secs`` on both, when the agent has a time limit: the lifetime of the sandbox. As in
      Harbor's trial, the agent's time limit is ``agent["override_timeout_sec"]``, or the task's when that override
      is absent, None or 0. The task's is the ``timeout_sec`` of the ``[agent]`` table of ``task.toml``. The lifetime
      is the sum of the task's build time limit, ``agent["override_setup_timeout_sec"]`` when the agent config sets
      it, the agent's time limit and the task's verifier time limit, plus ``SANDBOX_LIFETIME_MARGIN_S``. Harbor stops
      the sandbox when the trial ends. This lifetime ends the sandbox of a trial whose process was killed, which no
      one stops.
    - When the agent has no time limit, no other time limit counts. On ``modal``, ``kwargs.sandbox_timeout_secs`` is
      ``MODAL_SANDBOX_DEFAULT_S``. On ``e2b``, the config holds no lifetime, and Reef sets a fixed one-day lifetime.

    The lifetime has two limits. First, it is at most ``SANDBOX_LIFETIME_MAX_S``. A trial whose time
    limits add up to more than that loses its sandbox at one day. Second, the
    lifetime reads no other trial setting. It ignores ``agent["max_timeout_sec"]``, which only shortens the trial. It
    does not read Harbor's timeout multipliers or a verifier override, because no caller of this function passes one
    to Harbor.

    The config holds no task resource: Harbor reads the task's CPU, memory and time limits from its ``task.toml``.

    On ``e2b`` and ``modal``, Harbor's ``AgentConfig`` reads the two agent time limits, as it does for the trial. So
    a value that Harbor accepts counts here, such as a numeric string, and a value that Harbor refuses raises that
    model's ``ValueError``. No other field of ``agent`` is read or checked, and ``agent`` is not changed.
    """
    if not builds_templates and environment != "e2b":
        raise ValueError(f"only an e2b trial can refuse to build its templates, not a {environment!r} trial")
    if prepared_images and environment != "e2b":
        raise ValueError(f"only an e2b trial starts from prepared images, not a {environment!r} trial")
    if environment == "docker":
        return {"type": environment, "import_path": HARBOR_DOCKER_ENVIRONMENT}
    if environment not in ("e2b", "modal"):
        return {"type": environment}
    # Imported here: only a cloud trial needs Harbor's trial models. Only the two time limits go to the model. The
    # trial validates the other fields itself, after the caller has filled their placeholders.
    from harbor.models.trial.config import AgentConfig

    agent_fields = agent or {}
    agent_limits = AgentConfig.model_validate(
        {
            name: agent_fields[name]
            for name in ("override_timeout_sec", "override_setup_timeout_sec")
            if name in agent_fields
        }
    )
    task = tomllib.loads((task_path / "task.toml").read_text())
    task_environment = task.get("environment", {})
    config: HarborEnvironmentConfig = {"type": environment}
    kwargs: dict[str, bool | int | str | list[PreparedImageJson]] = {}
    if path := trial_import_path(environment):
        config["import_path"] = path
    if environment == "e2b":
        if not builds_templates:
            kwargs["builds_templates"] = False
        if prepared_images:
            kwargs["prepared_images"] = [image.to_json() for image in prepared_images]
            kwargs["task_directory"] = os.path.abspath(task_path)
    else:
        if offline_agent:
            kwargs["offline_agent"] = True
        if (task_path / "environment" / "docker-compose.yaml").is_file() and task_environment.get("gpus", 0) == 0:
            kwargs["modal_vm_runtime"] = True
    # Harbor 0.30.0 (``Trial._compute_agent_timeout_sec``): the override, or the task's limit; None is no limit.
    agent_timeout_seconds = agent_limits.override_timeout_sec or task.get("agent", {}).get("timeout_sec")
    if agent_timeout_seconds is None:
        # Reef's E2B trial class supplies the fixed one-day default.
        if environment == "modal":
            kwargs["sandbox_timeout_secs"] = MODAL_SANDBOX_DEFAULT_S
    else:
        trial_seconds = (
            task_environment.get("build_timeout_sec", HARBOR_BUILD_TIMEOUT_S)
            # Without a setup time limit of the agent config, the margin covers Harbor's default.
            + (agent_limits.override_setup_timeout_sec or 0)
            + agent_timeout_seconds
            + task.get("verifier", {}).get("timeout_sec", HARBOR_VERIFIER_TIMEOUT_S)
        )
        # The one-day limit applies before the rounding: Harbor accepts an agent time limit of infinity, and
        # math.ceil refuses infinity.
        kwargs["sandbox_timeout_secs"] = math.ceil(
            min(trial_seconds + SANDBOX_LIFETIME_MARGIN_S, SANDBOX_LIFETIME_MAX_S)
        )
    if kwargs:
        config["kwargs"] = kwargs
    return config


def e2b_trial_environment(environ: Mapping[str, str]) -> str:
    """The ``import_path`` of the environment class of an ``e2b`` trial of a process with the environment ``environ``.

    ``E2B_TRIAL_ENVIRONMENT_VARIABLE`` names the class as ``module:Class`` when it is set and not empty. Else the
    class is ``HARBOR_E2B_ENVIRONMENT``. A deployment on an E2B-compatible service sets the variable to its subclass
    of ``E2BTrialEnvironment`` in each process that makes trial configs or builds templates: a service of Reef, a
    training process, and a process that generates tasks. The class must import in each process that runs a trial.
    Raise ``ValueError``, which names the variable, for a value that is not ``module:Class``.
    """
    value = environ.get(E2B_TRIAL_ENVIRONMENT_VARIABLE, "").strip()
    if not value:
        return HARBOR_E2B_ENVIRONMENT
    module, separator, name = value.partition(":")
    if not separator or not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError(f"{E2B_TRIAL_ENVIRONMENT_VARIABLE} must be 'package.module:ClassName', not {value!r}")
    return value


def task_images_from_environ(environment: str, environ: Mapping[str, str]) -> TaskImages | None:
    """The prepared images of the tasks of a training process whose trials run in the Harbor environment type
    ``environment``: the manifest that ``TASK_IMAGES_VARIABLE`` names in ``environ`` (``TaskImages.from_manifest``).

    None on any type but ``e2b``, the only type that starts prepared images (``environment_config``), and when the
    variable is unset or empty. Raise ``OSError`` for a manifest that cannot be read, and ``ValueError``, which names
    the variable, for a manifest that is not valid.
    """
    if environment != "e2b":
        return None
    path = environ.get(TASK_IMAGES_VARIABLE, "").strip()
    if not path:
        return None
    try:
        return TaskImages.from_manifest(Path(path))
    except ValueError as error:
        raise ValueError(f"{TASK_IMAGES_VARIABLE}: {error}") from error


__all__ = [
    "E2B_TRIAL_ENVIRONMENT_VARIABLE",
    "HARBOR_BUILD_TIMEOUT_S",
    "HARBOR_DOCKER_ENVIRONMENT",
    "HARBOR_E2B_ENVIRONMENT",
    "HARBOR_MODAL_ENVIRONMENT",
    "HARBOR_TASK_ENVIRONMENTS",
    "HARBOR_VERIFIER_TIMEOUT_S",
    "MODAL_SANDBOX_DEFAULT_S",
    "SANDBOX_LIFETIME_MARGIN_S",
    "SANDBOX_LIFETIME_MAX_S",
    "TASK_IMAGES_VARIABLE",
    "TRIAL_OWNER_ENV",
    "HarborEnvironmentConfig",
    "checked_task_environment",
    "e2b_trial_environment",
    "environment_config",
    "package_needs_overlay",
    "package_source",
    "service_trial_sandboxes",
    "task_images_from_environ",
]
