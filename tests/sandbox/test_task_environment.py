"""The Harbor task environments that ``reef.execution.sandbox.task_environment`` owns: their readiness probes, and
the environment config of a trial with Reef's E2B environment class."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TypedDict

import httpx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.images import PreparedImage
from reef.execution.sandbox.process import (
    SANDBOX_CAPACITY_ERRORS,
    SANDBOX_REQUEST_ERRORS,
    SandboxCapacityError,
    SandboxRequestError,
)
from reef.execution.sandbox.task_environment import (
    HARBOR_DOCKER_ENVIRONMENT,
    HARBOR_MODAL_ENVIRONMENT,
    checked_task_environment,
    environment_config,
)
from reef.execution.sandbox.trial_settings import HARBOR_E2B_ENVIRONMENT
from tests.support.e2b_api import API_KEY as E2B_API_KEY
from tests.support.e2b_api import CreateRun, FakeE2BApi
from tests.support.e2b_api import serving as serving_e2b
from tests.support.e2b_trials import E2B_TASK_TOML, VERIFIER_IMAGE, harbor_e2b_environments, prepared_image


@pytest.mark.integration
def test_only_a_harbor_task_environment_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "task.toml").write_text("")
    for name in ("docker", "e2b", "modal"):
        assert environment_config(checked_task_environment(name), tmp_path)["type"] == name
    for value in ("podman", "Docker", "", None, 3):
        with pytest.raises(ValueError, match=r"^the Harbor environment must be docker or e2b or modal, not "):
            checked_task_environment(value)

    class EqualsDocker:
        """Not a str, but equal to one of the names."""

        def __eq__(self, other: object) -> bool:
            return other == "docker"

        def __hash__(self) -> int:
            return hash("docker")

    with pytest.raises(ValueError, match="must be docker or e2b or modal"):
        checked_task_environment(EqualsDocker())
    with pytest.raises(ValueError, match=r"^sandbox.tasks.provider must be docker or e2b or modal, not 'podman'$"):
        checked_task_environment("podman", "sandbox.tasks.provider")


E2B_CONFIG = {"type": "e2b", "import_path": HARBOR_E2B_ENVIRONMENT}
MODAL_CONFIG = {
    "type": "modal",
    "import_path": HARBOR_MODAL_ENVIRONMENT,
    "kwargs": {"sandbox_timeout_secs": 2 * 60 * 60},
}


@pytest.mark.property
def test_modal_vm_policy_follows_the_current_compose_and_gpu_requirements(tmp_path: Path) -> None:
    directory = tmp_path / "environment"
    directory.mkdir()
    (directory / "Dockerfile").write_text("FROM python:3.12-slim\n")
    compose = directory / "docker-compose.yaml"
    for gpus in range(4):
        (tmp_path / "task.toml").write_text(f'[environment]\ngpus = {gpus}\nnetwork_mode = "no-network"\n')
        assert environment_config("modal", tmp_path) == MODAL_CONFIG
        compose.write_text("services:\n  main: {}\n")
        expected = (
            {**MODAL_CONFIG, "kwargs": {"modal_vm_runtime": True, "sandbox_timeout_secs": 7200}}
            if gpus == 0
            else MODAL_CONFIG
        )
        assert environment_config("modal", tmp_path) == expected
        assert environment_config("e2b", tmp_path) == E2B_CONFIG
        compose.unlink()
        assert environment_config("modal", tmp_path) == MODAL_CONFIG


@pytest.mark.property
@pytest.mark.parametrize("custom_limits", [False, True])
@settings(max_examples=36, deadline=None)
@given(st.sampled_from([None, 900, 28800.0]), st.one_of(st.none(), st.integers(0, 90000)), st.integers(0, 4000))
@example(900, float("inf"), 0)
@example(None, None, 1800)
@example(28800.0, None, 0)
@example(None, None, 0)
@example(900, 0, 1800)
@example(900, 81599, 0)
@example(900, 81600, 0)
@example(900, 81601, 0)
def test_cloud_defaults_and_the_lifetime_cap_agree_for_numeric_and_text_overrides(
    custom_limits, task, override, setup
):
    # Harbor's default build and verifier each take 600 seconds, and cleanup adds one hour.
    build, verifier = (300, 1200) if custom_limits else (600, 600)
    effective = override or task
    lifetime = min(86400, 3600 + build + verifier + effective + setup) if effective else None
    expected = {} if lifetime is None else {"kwargs": {"sandbox_timeout_secs": lifetime}}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = f"[agent]\ntimeout_sec = {task}\n" if task else ""
        if custom_limits:
            config += f"[verifier]\ntimeout_sec = {verifier}\n[environment]\nbuild_timeout_sec = {build}\n"
        (root / "task.toml").write_text(config)
        limits = {"override_timeout_sec": override, "override_setup_timeout_sec": setup}
        as_text = {key: str(value) if value else value for key, value in limits.items()}
        for agent in (limits, as_text):
            assert environment_config("modal", root, agent) == {**MODAL_CONFIG, **expected}
            assert environment_config("e2b", root, agent) == {**E2B_CONFIG, **expected}
            assert environment_config("docker", root, agent) == {
                "type": "docker",
                "import_path": HARBOR_DOCKER_ENVIRONMENT,
            }
        if not override and not setup:
            for kind in ("modal", "e2b"):
                assert environment_config(kind, root) == environment_config(kind, root, limits)


def skip_retry_pause(retry: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the retry policy of ``environment._create_sandbox`` try again at once."""

    async def no_pause(seconds: float) -> None:
        return None

    monkeypatch.setattr(retry, "sleep", no_pause)


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.one_of(st.none(), st.integers(1, 60000)))
@example(None)
@example(7200)
def test_harbor_and_reef_create_the_same_task_with_one_fixed_lease_across_retries(override) -> None:
    e2b = pytest.importorskip("e2b")
    from harbor.environments.e2b import E2BEnvironment
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.config import EnvironmentConfig

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment, sandbox_create_key, template_spec_hash

    agent = {"override_timeout_sec": override} if override else None
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.delenv("REEF_TRIAL_SANDBOX_OWNER", raising=False)
        root = Path(directory)
        environments = harbor_e2b_environments(root, agent)
        reef, harbor = environments["reef"], environments["harbor"]
        assert isinstance(reef, E2BTrialEnvironment)
        assert isinstance(harbor, E2BEnvironment)
        assert type(reef) is E2BTrialEnvironment and type(harbor) is E2BEnvironment
        assert reef.type() == harbor.type() == "e2b" and reef.environment_id == harbor.environment_id
        identity = template_spec_hash(reef.environment_id, None, 2, 4096)
        assert reef._template_name == f"task__{identity}" and re.fullmatch(r"[A-Za-z0-9_-]+", reef._template_name)
        assert (reef.task_env_config.cpus, reef.task_env_config.memory_mb) == (2, 4096)
        lifetime = 120 + (override or 900) + 300 + 3600
        assert reef._renew_interval_sec == 0 and reef._sandbox_timeout_sec == harbor._sandbox_timeout_sec == lifetime
        config = EnvironmentConfig.model_validate(environment_config("e2b", root / "task", agent))
        assert (
            EnvironmentFactory.resource_capabilities(config.type, config.import_path)
            == E2BEnvironment.resource_capabilities()
        )
        EnvironmentFactory.validate_resource_policies(config)
        calls = []
        created = object()

        async def create(**options):
            calls.append(options)
            if len(calls) == 2:
                raise RuntimeError("the service did not answer")
            return created

        patch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
        for environment in (harbor, reef):
            skip_retry_pause(environment._create_sandbox.retry, patch)
            asyncio.run(environment._create_sandbox())
            assert environment._sandbox is created
        original, first, retry = calls
        assert original["envs"] == {"TASK_SETTING": "from-the-task", "TRIAL_SETTING": "from-the-trial"}
        assert original["network"] == {"allow_out": ["pypi.org"], "deny_out": [e2b.ALL_TRAFFIC]}
        assert original["timeout"] == lifetime
        key = sandbox_create_key("t__env")
        assert re.fullmatch(r"[a-z0-9-]{1,255}", key)
        assert (
            first
            == retry
            == {
                **{k: original[k] for k in ("envs", "network", "timeout", "allow_internet_access")},
                "template": reef._template_name,
                "metadata": {"environment_name": "task", "session_id": "t__env", "reef": "trial"},
                "lifecycle": {"on_timeout": "kill"},
                "idempotency_key": key,
            }
        )


@pytest.mark.integration
@pytest.mark.parametrize("environment", ["e2b", "modal"])
def test_harbor_validates_the_saved_options_and_resource_policy_for_each_job_configuration(
    environment: str, tmp_path: Path
) -> None:
    """A ``harbor run`` child and a Harbor job check the config's kwargs against the class's ``options_model`` before
    the first trial. Each kwarg that ``environment_config`` can give must be an option of Reef's class."""
    pytest.importorskip(environment)
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.config import EnvironmentConfig

    task_path = tmp_path / "task"
    (task_path / "environment").mkdir(parents=True)
    (task_path / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task_path / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    (task_path / "tests").mkdir()
    (task_path / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    (task_path / "instruction.md").write_text("Write nothing.\n")
    (task_path / "task.toml").write_text(E2B_TASK_TOML)
    images = (prepared_image(), prepared_image("tests", VERIFIER_IMAGE))

    class Options(TypedDict, total=False):
        builds_templates: bool
        prepared_images: Sequence[PreparedImage]
        offline_agent: bool

    variants: list[Options] = [{}]
    if environment == "e2b":
        variants += [{"builds_templates": False}, {"prepared_images": images}]
        variants += [{"builds_templates": False, "prepared_images": images}]
    else:
        variants += [{"offline_agent": True}]
    for agent in (None, {"override_timeout_sec": 7200}):
        for options in variants:
            config = environment_config(environment, task_path, agent, **options)
            original = EnvironmentConfig.model_validate(config)
            saved = EnvironmentConfig.model_validate_json(original.model_dump_json())
            assert saved == original
            EnvironmentFactory.validate_options(saved)
            EnvironmentFactory.validate_resource_policies(saved)
            assert saved.import_path == (HARBOR_E2B_ENVIRONMENT if environment == "e2b" else HARBOR_MODAL_ENVIRONMENT)
            assert saved.kwargs["sandbox_timeout_secs"] == 120 + (7200 if agent else 900) + 300 + 3600
            for key, value in options.items():
                expected = [image.to_json() for image in images] if key == "prepared_images" else value
                assert saved.kwargs[key] == expected


@pytest.mark.integration
def test_saved_e2b_trial_paths_still_load_in_harbor() -> None:
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.utils.import_path import import_class

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment

    for path in (
        "reef.execution.sandbox.e2b:E2BTrialEnvironment",
        "reef.execution.sandbox.e2b:KillOnTimeoutE2BEnvironment",
    ):
        saved = EnvironmentConfig.model_validate(
            {"type": "e2b", "import_path": path, "kwargs": {"builds_templates": False}}
        )
        restored = EnvironmentConfig.model_validate_json(saved.model_dump_json())
        assert import_class(restored.import_path) is E2BTrialEnvironment
        EnvironmentFactory.validate_options(restored)
        EnvironmentFactory.validate_resource_policies(restored)
        assert (
            EnvironmentFactory.resource_capabilities(restored.type, restored.import_path)
            == E2BTrialEnvironment.resource_capabilities()
        )


@pytest.mark.integration
def test_e2b_create_failures_keep_the_sdk_cause_and_allow_a_clean_retry(tmp_path, monkeypatch) -> None:
    e2b = pytest.importorskip("e2b")
    from e2b.api import handle_api_exception
    from e2b.api.client.types import Response

    from reef.execution.sandbox.e2b.trial import sandbox_create_key

    def refusal(status):
        body = json.dumps({"code": status, "message": "the template needs 64 vCPUs"}).encode()
        return handle_api_exception(Response(status_code=HTTPStatus(status), content=body, headers={}, parsed=None))

    errors = [
        (
            e2b.ServiceBusyException("503: Service temporarily unavailable, please retry. - no nodes available"),
            SandboxCapacityError,
        ),
        (e2b.RateLimitException("429: too many requests"), SandboxCapacityError),
        (json.JSONDecodeError("Expecting value", "<html>504 Gateway Time-out</html>", 0), SandboxCapacityError),
        (httpx.ReadTimeout("timed out"), SandboxCapacityError),
        (refusal(400), SandboxRequestError),
        (refusal(401), None),
    ]
    calls = []
    sandbox = object()

    async def create(**options):
        calls.append(options)
        if current is not None:
            raise current
        return sandbox

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment

    environment = harbor_e2b_environments(tmp_path)["reef"]
    assert isinstance(environment, E2BTrialEnvironment)
    skip_retry_pause(environment._create_sandbox.retry, monkeypatch)
    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
    for index, (error, wrapped) in enumerate(errors):
        current = error
        environment._sandbox = None
        calls.clear()
        environment.session_id = f"agent-{index}__env"
        with pytest.raises(wrapped or type(error)) as raised:
            asyncio.run(environment._create_sandbox())
        if wrapped is None:
            assert raised.value is error and len(calls) == 2
        else:
            assert raised.value.__cause__ is error and len(calls) == 1
            if wrapped is SandboxRequestError:
                assert isinstance(error, e2b.SandboxException) and error.status_code == 400
                assert type(raised.value).__name__ in SANDBOX_REQUEST_ERRORS and "the template needs 64 vCPUs" in str(
                    raised.value
                )
            else:
                assert type(raised.value).__name__ in SANDBOX_CAPACITY_ERRORS
        assert environment._sandbox is None
        current = None
        asyncio.run(environment._create_sandbox())
        assert environment._sandbox is sandbox and all(call == calls[0] for call in calls)
        assert calls[-1]["idempotency_key"] == sandbox_create_key(environment.session_id)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.booleans(), st.integers(0, 100), st.integers(0, 10), st.sampled_from([120, 600]))
@example(True, 0, 2, 120)
@example(True, 0, 99, 120)
@example(False, 0, 99, 120)
@example(True, 81, 1, 120)
@example(True, 82, 1, 120)
@example(True, 0, 99, 600)
def test_only_verifiers_wait_for_capacity_within_the_remaining_startup_budget(
    verifier, elapsed, refusals, build
) -> None:
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        environment = harbor_e2b_environments(Path(directory))["reef"]
        assert isinstance(environment, trial.E2BTrialEnvironment)
        environment.session_id = "t__verifier__tests" if verifier else "t__env"
        environment.task_env_config = environment.task_env_config.model_copy(update={"build_timeout_sec": build})
        now = elapsed
        environment.started_at = 0.0
        calls = []

        async def sleep(seconds):
            nonlocal now
            now += seconds

        async def create(**options):
            calls.append((now, options["idempotency_key"]))
            if len(calls) <= refusals:
                raise e2b.ServiceBusyException("no nodes available")
            return "sandbox"

        patch.setattr(trial, "asyncio", SimpleNamespace(sleep=sleep))
        patch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))
        patch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
        # Scheduled attempts after initial placement, including the 120-second backoff cap.
        attempts = [elapsed] + [
            elapsed + t for t in (15, 45, 105, 225, 345, 465) if verifier and elapsed + t <= build * 4 // 5
        ]
        if len(attempts) > refusals:
            asyncio.run(environment._create_sandbox())
            assert environment._sandbox == "sandbox"
        else:
            with pytest.raises(SandboxCapacityError):
                asyncio.run(environment._create_sandbox())
        assert calls == [(at, trial.sandbox_create_key(environment.session_id)) for at in attempts[: refusals + 1]]


@pytest.mark.integration
def test_one_local_e2b_service_keeps_sandbox_ownership_across_retries_and_unknown_outcomes(
    tmp_path, monkeypatch
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial
    from reef.execution.sandbox.process import SandboxCreateError

    api = FakeE2BApi([])
    now = 1000.0
    pauses = []

    async def sleep(seconds):
        nonlocal now
        pauses.append(seconds)
        now += seconds

    monkeypatch.setattr(trial, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.delenv("REEF_TRIAL_SANDBOX_OWNER", raising=False)

    async def create(session: str, runs: list[CreateRun], *, progress=0, elapsed=0, lookup=False):
        environment = harbor_e2b_environments(tmp_path / session)["reef"]
        assert isinstance(environment, trial.E2BTrialEnvironment)
        environment.session_id = session
        environment.started_at = now - elapsed
        skip_retry_pause(environment._create_sandbox.retry, monkeypatch)
        api.runs = [*runs, "create"]
        api.in_progress_calls = progress
        pauses.clear()
        previous = dict(api.sandboxes)
        before = len(api.keys)
        listings = len(api.listed)
        if runs == ["unknown-nothing"]:
            with pytest.raises(SandboxCreateError):
                await environment._create_sandbox()
            assert api.sandboxes == previous
        else:
            await environment._create_sandbox()
            sandbox = f"sandbox-{len(previous) + 1}"
            assert environment._sandbox is not None
            assert environment._sandbox.sandbox_id == sandbox
            assert api.sandboxes == {
                **previous,
                sandbox: {"environment_name": "task", "session_id": session, "reef": "trial"},
            }
        key = trial.sandbox_create_key(session)
        assert key not in api.keys[:before]
        assert api.keys[before:] and set(api.keys[before:]) == {key}
        assert api.listed[listings:] == ([{"session_id": session}] if lookup else [])
        if progress:
            assert pauses[0] == 1 and sum(pauses) < 96 - elapsed
        elif "verifier" in session:
            assert pauses == [15] and len(api.keys) - before == 5
        else:
            assert not pauses and len(api.keys) - before == 2

    async def exercise():
        async with serving_e2b(api) as url:
            monkeypatch.setenv("E2B_API_URL", url)
            monkeypatch.setenv("E2B_API_KEY", E2B_API_KEY)
            await create("one__env", ["lost-reply"])
            await create("two__env", ["dropped-reply"])
            await create("one__verifier__tests", ["capacity"] * 4)
            await create("two__verifier__tests", ["lost-reply", *(["unavailable"] * 3)])
            await create("fast__env", ["in-progress"], progress=6)
            await create("slow__env", ["in-progress"], progress=10**6, elapsed=80, lookup=True)
            await create("uncertain__env", ["unknown"], lookup=True)
            await create("empty__env", ["unknown-nothing"], lookup=True)

    asyncio.run(exercise())


def harbor_modal_environment(
    tmp_path: Path, *, offline_agent: bool = False, services: bool = False, gpus: int = 0
) -> object:
    """Reef's Modal environment, made by Harbor's factory as a trial makes it, from the config of
    ``environment_config`` for one task with a Dockerfile."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.config import NetworkMode, NetworkPolicy
    from harbor.models.task.task import Task
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    task_path = tmp_path / "task"
    (task_path / "environment").mkdir(parents=True)
    (task_path / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task_path / "tests").mkdir()
    (task_path / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    (task_path / "instruction.md").write_text("Write nothing.\n")
    (task_path / "task.toml").write_text(E2B_TASK_TOML)
    task = Task(task_path)
    config = EnvironmentConfig.model_validate(environment_config("modal", task_path, offline_agent=offline_agent))
    if services:
        overlay = tmp_path / "services.yaml"
        overlay.write_text("services: {index: {image: example}}")
        config.extra_docker_compose = [overlay]
    return EnvironmentFactory.create_environment_from_config(
        config=config,
        environment_dir=task.paths.environment_dir,
        environment_name=task.short_name,
        session_id="t__env",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=task.config.environment.model_copy(update={"gpus": gpus}),
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC if offline_agent else NetworkMode.NO_NETWORK),
    )


@pytest.mark.integration
@pytest.mark.parametrize("offline", [False, True])
def test_harbor_resolves_modal_network_policy_for_each_task_topology(tmp_path: Path, offline: bool) -> None:
    pytest.importorskip("modal")
    from harbor.environments.modal import ModalEnvironment
    from harbor.utils.import_path import import_class

    from reef.execution.sandbox.modal.trial import ModalTrialEnvironment

    selected = import_class(HARBOR_MODAL_ENVIRONMENT)
    assert selected is ModalTrialEnvironment
    for services in (False, True):
        for gpus in (0, 1):
            root = tmp_path / f"services-{services}-gpu-{gpus}"
            if services and gpus:
                with pytest.raises(ValueError, match="VM network isolation"):
                    harbor_modal_environment(root, offline_agent=offline, services=services, gpus=gpus)
                continue
            env = harbor_modal_environment(root, offline_agent=offline, services=services, gpus=gpus)
            assert type(env) is selected and isinstance(env, ModalEnvironment)
            assert env.type() == ModalEnvironment.type() == "modal"
            assert bool(env.extra_docker_compose_paths) == services
            if services:
                assert env.capabilities.docker_compose
            if offline:
                assert env.capabilities.dynamic_network_policy


def modal_errors() -> dict[str, Exception]:
    """One Modal error of each kind that the tests of Reef's Modal class raise, by name."""
    modal = pytest.importorskip("modal")
    return {
        "no-resources": modal.exception.ResourceExhaustedError("no machine has 64 CPUs free"),
        "invalid-request": modal.exception.InvalidError("a sandbox has at most 64 CPUs"),
        "credentials": modal.exception.AuthError("the token was refused"),
    }


@pytest.mark.integration
def test_modal_classifies_only_creation_errors_and_preserves_later_failures_of_the_same_type(
    tmp_path, monkeypatch
) -> None:
    modal = pytest.importorskip("modal")
    from harbor.environments.modal import ModalEnvironment

    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    skip_retry_pause(ModalEnvironment._create_sandbox.retry, monkeypatch)
    from reef.execution.sandbox.modal.trial import ModalTrialEnvironment

    environment = harbor_modal_environment(tmp_path)
    assert isinstance(environment, ModalTrialEnvironment)
    created = object()
    calls = []

    async def create(*entrypoint, **options):
        calls.append((entrypoint, options))
        if refused:
            raise error
        return created

    async def start_strategy(force_build):
        assert (
            await environment._create_sandbox(entrypoint=["sleep", "60"], experimental_options={"probe": 1}) is created
        )
        if setup_failed:
            raise error

    monkeypatch.setattr(modal.Sandbox, "create", SimpleNamespace(aio=create))
    monkeypatch.setattr(environment._strategy, "start", start_strategy)
    for reason, error in modal_errors().items():
        calls.clear()
        refused, setup_failed = True, False
        wrapper = {"no-resources": SandboxCapacityError, "invalid-request": SandboxRequestError}.get(reason)
        with pytest.raises(wrapper or type(error)) as result:
            asyncio.run(environment.start(force_build=False))
        assert len(calls) == 2
        if wrapper is None:
            assert (
                result.value is error and type(error).__name__ not in SANDBOX_CAPACITY_ERRORS | SANDBOX_REQUEST_ERRORS
            )
        else:
            names = SANDBOX_CAPACITY_ERRORS if wrapper is SandboxCapacityError else SANDBOX_REQUEST_ERRORS
            assert (
                type(result.value).__name__ in names
                and result.value.__cause__ is error
                and str(error) in str(result.value)
            )
        refused, setup_failed = False, True
        with pytest.raises(type(error)) as later:
            asyncio.run(environment.start(force_build=False))
        assert later.value is error
        setup_failed = False
        asyncio.run(environment.start(force_build=False))
        assert len(calls) == 4
        for entrypoint, options in calls:
            assert entrypoint == ("sleep", "60")
            assert options["block_network"] is True and options["experimental_options"] == {"probe": 1}


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.sampled_from(["systemd", "bash"]),
    st.integers(1, 5),
    st.sampled_from(["starting", "timeout", "running", "degraded"]),
)
@example("systemd", 2, "starting")
@example("systemd", 2, "timeout")
@example("bash", 2, "starting")
@example("systemd", 5, "degraded")
@example("systemd", 4, "running")
def test_boot_wait_runs_after_upload_and_stops_at_the_first_terminal_answer(first_process, active_at, state):
    pytest.importorskip("e2b")
    from unittest.mock import AsyncMock

    from harbor.environments.base import ExecResult

    from reef.execution.sandbox.e2b import trial

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        asked = root / "questions"
        # Substitute only the remote host's tools. Run the actual command dispatched by start().
        tools = {
            "cat": f'[ "$1" = /proc/1/comm ] && echo {first_process}',
            "systemctl": (
                'echo "$1" >> "$ASKED"\n'
                f'if [ "$1" = is-active ]; then [ "$(grep -c is-active "$ASKED")" -ge {active_at} ]; '
                f"else echo {state}; fi"
            ),
            "timeout": 'echo "$3" >> "$ASKED"; exit 124' if state == "timeout" else 'shift; exec "$@"',
            "sleep": "true",
        }
        for name, body in tools.items():
            (root / name).write_text("#!/bin/sh\n" + body + "\n")
            (root / name).chmod(0o755)

        steps = []
        environment = harbor_e2b_environments(root)["reef"]

        async def create():
            steps.append("create")
            environment._sandbox = object()

        async def ensure_dirs(paths):
            steps.append("directories")

        async def upload():
            steps.append("upload")

        async def run(command, **options):
            steps.append((command, options))
            subprocess.run(
                ["sh", "-c", command],
                check=True,
                timeout=10,
                env={**os.environ, "PATH": f"{root}:{os.environ['PATH']}", "ASKED": str(asked)},
            )
            return ExecResult(stdout="", stderr="", return_code=0)

        patch.setattr(environment, "_does_template_exist", AsyncMock(return_value=True))
        patch.setattr(environment, "_create_sandbox", create)
        patch.setattr(environment, "ensure_dirs", ensure_dirs)
        patch.setattr(environment, "_upload_environment_dir_after_start", upload)
        patch.setattr(environment, "exec", run)
        asyncio.run(environment.start(force_build=False))
        assert steps == [
            "create",
            "directories",
            "upload",
            (trial.SYSTEMD_TMP_CLEANUP_WAIT, {"timeout_sec": 150, "user": "root"}),
        ]
        expected = []
        if first_process == "systemd":
            if state == "timeout" or active_at == 1:
                expected = ["is-active"]
            elif state == "starting":
                expected = ["is-active", "is-system-running"] * (active_at - 1) + ["is-active"]
            else:
                expected = ["is-active", "is-system-running"]
        assert (asked.read_text().split() if asked.exists() else []) == expected


@pytest.mark.integration
def test_a_dockerfile_for_e2b_sets_the_modes_of_copy_chmod_with_chmod(tmp_path: Path) -> None:
    pytest.importorskip("dockerfile_parse")
    from reef.execution.sandbox.e2b.trial import dockerfile_with_copy_modes

    (tmp_path / "target" / "samples").mkdir(parents=True)
    for name in ("real", "a.bin", "b.bin", "samples/one"):
        (tmp_path / "target" / name).write_text("")
    dockerfile = (
        "# syntax=docker/dockerfile:1\n"
        "FROM ubuntu:24.04\n"
        "COPY --chmod=0500 target/real /opt/target/.real\n"
        "COPY --chmod=0644 target/samples/ /opt/target/samples/\n"
        "USER solver:solver\n"
        "COPY --chown=solver --chmod=4755 \\\n"
        "    target/*.bin /opt/bin/\n"
        "COPY target/real /app/real\n"
    )
    assert dockerfile_with_copy_modes(dockerfile, tmp_path) == (
        "# syntax=docker/dockerfile:1\n"
        "FROM ubuntu:24.04\n"
        "COPY target/real /opt/target/.real\n"
        "RUN chmod 0500 /opt/target/.real\n"
        # A copied directory gets the mode with everything in it, as Docker's BuildKit sets it.
        "COPY target/samples/ /opt/target/samples/\n"
        "RUN chmod -R 0644 /opt/target/samples/\n"
        "USER solver:solver\n"
        # Each file of the pattern is in the destination directory. Only root can set the setuid bit.
        "COPY --chown=solver target/*.bin /opt/bin/\n"
        "USER root\n"
        "RUN chmod 4755 /opt/bin/a.bin && chmod 4755 /opt/bin/b.bin\n"
        "USER solver:solver\n"
        "COPY target/real /app/real\n"
    )
    # A Dockerfile without --chmod is the same text.
    plain = "FROM ubuntu:24.04\n\nCOPY target/real /app/real\nUSER solver\n"
    assert dockerfile_with_copy_modes(plain, tmp_path) == plain
    for count in range(1, 5):
        copies = "".join(f"COPY --chmod=0500 target/real /app/file-{i}\n" for i in range(count))
        rewritten = dockerfile_with_copy_modes(plain + copies, tmp_path)
        assert rewritten.count("RUN chmod 0500") == count
        assert rewritten.startswith(plain)
        assert dockerfile_with_copy_modes(rewritten, tmp_path) == rewritten


class TemplateCache:
    """Retain the real SDK's serialized build requests. A start must use a currently resident alias."""

    def __init__(self, patch):
        e2b = pytest.importorskip("e2b")
        from harbor.environments.base import ExecResult

        from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment

        self.templates = {}
        self.built = []
        self.started = []

        async def exists(alias):
            return alias in self.templates

        async def build(*, alias, template, cpu_count, memory_mb):
            self.built.append(alias)
            self.templates[alias] = (cpu_count, memory_mb, json.loads(e2b.Template.to_json(template)))

        async def create(*, template, **options):
            assert template in self.templates
            self.started.append(template)
            return object()

        async def noop(*args, **kwargs):
            return ExecResult(stdout="", stderr="", return_code=0)

        patch.setattr(e2b.AsyncTemplate, "alias_exists", staticmethod(exists))
        patch.setattr(e2b.AsyncTemplate, "build", staticmethod(build))
        patch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
        for name in ("ensure_dirs", "_upload_environment_dir_after_start", "exec"):
            patch.setattr(E2BTrialEnvironment, name, noop)


@pytest.mark.integration
def test_template_preparation_uses_the_configured_class_and_reuses_each_built_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2b = pytest.importorskip("e2b")
    import sys

    from reef.execution.sandbox.e2b import trial as reef_e2b

    write_separate_verifier_task(tmp_path)
    checked = []
    built = []

    class OtherE2BEnvironment(reef_e2b.E2BTrialEnvironment):
        def template_alias_suffix(self) -> str:
            return "-custom"

    async def alias_exists(alias: str, **options: object) -> bool:
        checked.append(alias)
        return alias in built

    async def build(**options: object) -> None:
        built.append(str(options["alias"]))

    monkeypatch.setattr(e2b.AsyncTemplate, "alias_exists", staticmethod(alias_exists))
    monkeypatch.setattr(e2b.AsyncTemplate, "build", staticmethod(build))

    monkeypatch.setattr(sys.modules[__name__], "OtherE2BEnvironment", OtherE2BEnvironment, raising=False)
    monkeypatch.setenv("REEF_E2B_TRIAL_ENVIRONMENT", f"{__name__}:OtherE2BEnvironment")
    first = asyncio.run(reef_e2b.build_task_template(tmp_path / "task"))
    assert len(set(built)) == len(built) == 2 and built[0] == first
    assert all(alias.endswith("-custom") for alias in built)
    assert asyncio.run(reef_e2b.build_task_template(tmp_path / "task")) == first
    assert checked == built * 2


@pytest.mark.integration
@pytest.mark.parametrize("resources", ["", "cpus = 2\nmemory_mb = 4096\n"], ids=["unset", "set"])
@pytest.mark.parametrize("source", ["image", "plain", "copy-modes"])
@pytest.mark.parametrize("suffix", [None, "-custom"])
def test_the_template_plan_is_what_each_environment_builds_and_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resources: str, source: str, suffix: str | None
) -> None:
    cache = TemplateCache(monkeypatch)
    import e2b

    from reef.plugins.sandbox import E2BTrialEnvironment, TemplatePlan

    monkeypatch.delenv("E2B_API_KEY", raising=False)
    write_separate_verifier_task(tmp_path)
    task = tmp_path / "task"
    image = "registry.example/app:1"
    image_line = f'docker_image = "{image}"\n' if source == "image" else ""
    (task / "task.toml").write_text(
        f'[verifier]\nenvironment_mode = "separate"\n\n[environment]\nbuild_timeout_sec = 120\n{image_line}{resources}'
    )
    copied = "COPY --chmod=0500 tool /opt/tool\n" if source == "copy-modes" else "COPY tool /opt/tool\n"
    (task / "environment" / "Dockerfile").write_text(f"FROM python:3.12-slim\n{copied}")
    if suffix is not None:
        monkeypatch.setattr(E2BTrialEnvironment, "template_alias_suffix", lambda env: suffix)

    environments = trial_environments(tmp_path, builds_templates=True)
    plans = []
    for environment in environments:
        assert isinstance(environment, E2BTrialEnvironment)
        plans.append(environment.template_plan)
    assert cache.built == cache.started == []
    plan, verifier = plans
    assert isinstance(plan, TemplatePlan) and plan.alias != verifier.alias
    assert (plan.cpu_count, plan.memory_mb) == ((2, 4096) if resources else (None, None))
    if source == "image":
        assert (plan.image, plan.dockerfile, plan.context_directory) == (image, None, None)
    else:
        expected = "COPY tool /opt/tool\n" + ("RUN chmod 0500 /opt/tool\n" if source == "copy-modes" else "")
        assert plan.dockerfile == f"FROM python:3.12-slim\n{expected}"
        assert (plan.image, plan.context_directory) == (None, task / "environment")
        assert "/opt/tool" not in repr(plan)
    assert verifier.context_directory == task / "tests"
    assert plan.alias.endswith(suffix or ("__copy-modes" if source == "copy-modes" else ""))
    for environment in environments:
        asyncio.run(environment.start(force_build=False))
    assert cache.built == cache.started == [plan.alias, verifier.alias]
    for each in plans:
        if each.image is not None:
            template = e2b.Template().from_image(each.image)
        else:
            template = e2b.Template(file_context_path=str(each.context_directory)).from_dockerfile(each.dockerfile)
        assert cache.templates[each.alias] == (
            each.cpu_count,
            each.memory_mb,
            json.loads(e2b.Template.to_json(template)),
        )


@pytest.mark.integration
def test_only_an_e2b_trial_can_be_told_to_build_no_template(tmp_path: Path) -> None:
    task_path = tmp_path / "task"
    task_path.mkdir()
    (task_path / "task.toml").write_text(E2B_TASK_TOML)
    assert "builds_templates" not in environment_config("e2b", task_path).get("kwargs", {})
    assert environment_config("e2b", task_path, builds_templates=False)["kwargs"]["builds_templates"] is False
    for provider in ("docker", "modal"):
        before = environment_config(provider, task_path)
        with pytest.raises(ValueError, match="only an e2b trial can refuse to build its templates"):
            environment_config(provider, task_path, builds_templates=False)
        assert environment_config(provider, task_path, builds_templates=True) == before
    assert (task_path / "task.toml").read_text() == E2B_TASK_TOML


def trial_environments(
    tmp_path: Path, *, builds_templates: bool, prepared_images: Sequence[PreparedImage] = ()
) -> list[object]:
    """The environment of a trial of the task under ``tmp_path`` and its separate verifier environment, made by
    Harbor's factory from one config of ``environment_config`` with ``prepared_images``, as Harbor's trial makes
    them."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.task import Task
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    task_path = tmp_path / "task"
    task = Task(task_path)
    verifier = resolve_verifier_environment_definition(task.config, task.paths)
    assert verifier is not None
    config = EnvironmentConfig.model_validate(
        environment_config("e2b", task_path, builds_templates=builds_templates, prepared_images=prepared_images)
    )
    return [
        EnvironmentFactory.create_environment_from_config(
            config=config,
            environment_dir=directory,
            environment_name=task.short_name,
            session_id=session,
            trial_paths=TrialPaths(tmp_path / session),
            task_env_config=task_env_config,
        )
        for directory, task_env_config, session in (
            (task.paths.environment_dir, task.config.environment, "t__env"),
            (verifier.directory, verifier.config, "t__verifier"),
        )
    ]


def write_separate_verifier_task(tmp_path: Path) -> None:
    """The task of ``harbor_e2b_environments`` under ``tmp_path``, with a separate verifier environment of its own."""
    harbor_e2b_environments(tmp_path)
    task_path = tmp_path / "task"
    (task_path / "task.toml").write_text(
        E2B_TASK_TOML.replace("[verifier]\n", '[verifier]\nenvironment_mode = "separate"\n')
    )
    (task_path / "tests" / "Dockerfile").write_text("FROM python:3.12-slim\nCOPY test.sh /tests/test.sh\n")


@pytest.mark.integration
def test_only_build_enabled_trials_restore_either_evicted_template(tmp_path, monkeypatch):
    cache = TemplateCache(monkeypatch)
    from reef.execution.sandbox.e2b.trial import TemplateNotPreparedError, build_task_template

    write_separate_verifier_task(tmp_path)
    prepared = asyncio.run(build_task_template(tmp_path / "task"))
    trials = trial_environments(tmp_path, builds_templates=False)
    aliases = [env._template_name for env in trials]
    assert cache.built == aliases and aliases[0] == prepared != aliases[1]
    for env in trials:
        asyncio.run(env.start(force_build=False))
    assert cache.started == aliases

    for missing, alias in enumerate(aliases):
        before = list(cache.started)
        removed = cache.templates.pop(alias)
        trials = trial_environments(tmp_path, builds_templates=False)
        with pytest.raises(TemplateNotPreparedError, match="this trial builds no template"):
            asyncio.run(trials[missing].start(force_build=False))
        assert cache.started == before and alias not in cache.templates
        asyncio.run(trials[1 - missing].start(force_build=False))
        asyncio.run(trial_environments(tmp_path, builds_templates=True)[missing].start(force_build=False))
        asyncio.run(trial_environments(tmp_path, builds_templates=False)[missing].start(force_build=False))
        assert cache.built == aliases + aliases[: missing + 1]
        assert cache.templates[alias] == removed
        assert cache.started == [*before, aliases[1 - missing], alias, alias]


@pytest.mark.integration
def test_image_selection_follows_the_directory_and_never_falls_back_to_a_build(tmp_path, monkeypatch) -> None:
    pytest.importorskip("e2b")
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment, TemplateNotPreparedError

    harbor_e2b_environments(tmp_path)
    task_path = tmp_path / "task"
    image = prepared_image()
    kwargs = environment_config("e2b", task_path, prepared_images=[image])["kwargs"]
    assert (kwargs["prepared_images"], kwargs["task_directory"]) == ([image.to_json()], str(task_path))
    assert "prepared_images" not in environment_config("e2b", task_path).get("kwargs", {})
    for other in ("docker", "modal"):
        with pytest.raises(ValueError, match="only an e2b trial starts from prepared images"):
            environment_config(other, task_path, prepared_images=[image])
    # A forged list, or a list without its task, fails the environment before it starts.
    task = Task(task_path)
    options = {
        "environment_dir": task.paths.environment_dir,
        "environment_name": task.short_name,
        "session_id": "t__env",
        "trial_paths": TrialPaths(tmp_path / "forged"),
        "task_env_config": task.config.environment,
    }
    for forged_image in ("registry.example/tasks/task:latest", "aenv/task@sha256:" + "c" * 64):
        forged = {**image.to_json(), "image": forged_image}
        with pytest.raises(ValueError, match="host/repository@sha256"):
            E2BTrialEnvironment(**options, prepared_images=[forged], task_directory=str(task_path))
    with pytest.raises(ValueError, match="given together"):
        E2BTrialEnvironment(**options, prepared_images=[image.to_json()])
    # A list without the image of the task's environment fails it, and the environment builds nothing instead.
    verifier_only = prepared_image("tests", VERIFIER_IMAGE).to_json()
    with pytest.raises(TemplateNotPreparedError, match=r"have no image of .*environment \(source image None\)"):
        E2BTrialEnvironment(**options, prepared_images=[verifier_only], task_directory=str(task_path))

    cache = TemplateCache(monkeypatch)
    pair = tmp_path / "paired"
    write_separate_verifier_task(pair)
    images = (image, prepared_image("tests", VERIFIER_IMAGE))
    for order in (images, images[::-1]):
        trials = trial_environments(pair, builds_templates=False, prepared_images=order)
        for env, image_spec in zip(trials, images, strict=True):
            assert isinstance(env, E2BTrialEnvironment)
            assert env.prepared_image == image_spec
            # The plan of a prepared environment is that of a build, which it does not make.
            assert env.template_plan.image is None
            assert env.template_plan.context_directory == pair / "task" / image_spec.directory
            skip_retry_pause(env._create_sandbox.retry, monkeypatch)
            with pytest.raises(TemplateNotPreparedError, match="only from a template"):
                asyncio.run(env.start(force_build=True))
    assert cache.built == cache.started == []


def test_a_process_names_the_e2b_trial_environment_of_its_deployment(tmp_path: Path, monkeypatch) -> None:
    from reef.execution.sandbox.trial_settings import E2B_TRIAL_ENVIRONMENT_VARIABLE, e2b_trial_environment

    assert e2b_trial_environment({}) == HARBOR_E2B_ENVIRONMENT
    assert e2b_trial_environment({E2B_TRIAL_ENVIRONMENT_VARIABLE: "  "}) == HARBOR_E2B_ENVIRONMENT
    named = "deployment.sandbox.trial:OwnEnvironment"
    assert e2b_trial_environment({E2B_TRIAL_ENVIRONMENT_VARIABLE: named}) == named
    for value in ("deployment.sandbox.trial", "deployment.trial:Own Environment", ":Own", "a..b:Own"):
        with pytest.raises(ValueError, match=E2B_TRIAL_ENVIRONMENT_VARIABLE):
            e2b_trial_environment({E2B_TRIAL_ENVIRONMENT_VARIABLE: value})
    # A trial config of the process names that class, and a process without the variable names Reef's class.
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    monkeypatch.delenv(E2B_TRIAL_ENVIRONMENT_VARIABLE, raising=False)
    assert environment_config("e2b", task)["import_path"] == HARBOR_E2B_ENVIRONMENT
    monkeypatch.setenv(E2B_TRIAL_ENVIRONMENT_VARIABLE, named)
    assert environment_config("e2b", task)["import_path"] == named
    assert environment_config("modal", task)["import_path"] != named


def write_e2b_task_toml(
    task_path: Path,
    *,
    cpus: int | float,
    memory_mb: int,
    docker_image: str | None = None,
    verifier: str = "[verifier]\ntimeout_sec = 300\n",
) -> None:
    """Write ``task.toml`` under ``task_path`` with the given E2B environment settings."""
    image_line = "" if docker_image is None else f'docker_image = "{docker_image}"\n'
    (task_path / "task.toml").write_text(
        "[agent]\ntimeout_sec = 900\n\n"
        f"{verifier}\n"
        "[environment]\nbuild_timeout_sec = 120\n"
        f"{image_line}cpus = {cpus}\nmemory_mb = {memory_mb}\n"
    )


def create_e2b_trial_environment(task_path: Path, trial_dir: Path, session_id: str = "t__env") -> object:
    """Build ``E2BTrialEnvironment`` for ``task_path`` through Harbor's factory."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.task import Task
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    task = Task(task_path)
    return EnvironmentFactory.create_environment_from_config(
        config=EnvironmentConfig.model_validate(environment_config("e2b", task_path)),
        environment_dir=task.paths.environment_dir,
        environment_name=task.short_name,
        session_id=session_id,
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.environment.model_copy(deep=True),
    )


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from([1, 2, 4]),
            st.sampled_from([1024, 4096, 8192]),
            st.one_of(
                st.none(), st.sampled_from(["app:1", "app:2"]), st.integers(0, 0o777).map(lambda mode: f"{mode:04o}")
            ),
        ),
        min_size=1,
        max_size=5,
    )
)
@example([(2, 4096, None), (2, 4096, "0500")])
@example([(1, 1024, "app:1"), (4, 1024, "app:1"), (1, 1024, "app:1"), (1, 8192, "app:1"), (1, 1024, "app:2")])
def test_prebuild_and_trial_reuse_exactly_the_templates_matching_each_task_revision(revisions):
    from reef.evaluation.service.task_templates import DockerfileTemplateBuilder

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        cache = TemplateCache(patch)
        root = Path(directory)
        harbor_e2b_environments(root)
        task = root / "task"
        builder = DockerfileTemplateBuilder()
        aliases = {}
        for step, revision in enumerate([*revisions, revisions[0]]):
            cpus, memory, source = revision
            mode = source if source and source.isdigit() else None
            image = f"registry.example/{source}" if source and not mode else None
            body = f"USER solver\nCOPY --chmod={mode} tool /opt/tool" if mode else "WORKDIR /app"
            (task / "environment" / "Dockerfile").write_text(f"FROM python:3.12-slim\n{body}\n")
            write_e2b_task_toml(task, cpus=cpus, memory_mb=memory, docker_image=image)
            asyncio.run(builder.build_for_version(None, "scenario", "task", task, task_digest=None))
            environment = create_e2b_trial_environment(task, root / f"trial-{step}")
            alias = environment._template_name
            assert re.fullmatch(r"[A-Za-z0-9_-]+", alias)
            assert alias == aliases.setdefault(revision, alias)
            assert cache.built == list(aliases.values()) and len(cache.templates) == len(aliases)
            asyncio.run(environment.start(force_build=False))
            assert cache.started == [aliases[rev] for rev in revisions[:step]] + [alias]
            assert cache.built == list(aliases.values())
            cores, mb, template = cache.templates[alias]
            assert (cores, mb) == (cpus, memory)
            assert alias.endswith("__copy-modes") == bool(mode)
            if image:
                assert template["fromImage"] == image
                continue
            steps = [(s["type"], s["args"]) for s in template["steps"]]
            if not mode:
                assert ("WORKDIR", ["/app"]) in steps
            else:
                assert steps[steps.index(("USER", ["solver"])) + 1 :] == [
                    ("COPY", ["tool", "/opt/tool", "", ""]),
                    ("USER", ["root"]),
                    ("RUN", [f"chmod {mode} /opt/tool"]),
                    ("USER", ["solver"]),
                    ("WORKDIR", ["/home/user"]),
                ]


@pytest.mark.property
@pytest.mark.parametrize("copy_chmod", [False, True], ids=["plain", "copy-modes"])
def test_template_aliases_partition_resources_but_ignore_numeric_representation(
    tmp_path: Path, copy_chmod: bool
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b.trial import COPY_MODES_TEMPLATE_SUFFIX, E2BTrialEnvironment, template_spec_hash

    dockerfile = "FROM python:3.12-slim\nWORKDIR /app\n"
    if copy_chmod:
        dockerfile += "COPY --chmod=0500 tool /opt/tool\n"
    harbor_e2b_environments(tmp_path, dockerfile=dockerfile)
    task = tmp_path / "task"
    aliases = set()
    for cores in (1, 2, 4):
        for memory in (1024, 4096, 8192):
            assert template_spec_hash("env-id", None, cores, memory) == template_spec_hash(
                "env-id", "", float(cores), memory
            )
            pair = []
            for cpus in (cores, float(cores)):
                write_e2b_task_toml(task, cpus=cpus, memory_mb=memory)
                environment = create_e2b_trial_environment(task, tmp_path / f"trial-{cpus}-{memory}")

                assert isinstance(environment, E2BTrialEnvironment)
                pair.append(environment._template_name)
            alias, equivalent = pair
            assert alias == equivalent and alias not in aliases
            assert re.fullmatch(r"[A-Za-z0-9_-]+", alias)
            assert alias.endswith(COPY_MODES_TEMPLATE_SUFFIX) is copy_chmod
            aliases.add(alias)


@pytest.mark.integration
def test_a_shared_directory_reuses_a_task_template_only_for_identical_verifier_resources(tmp_path, monkeypatch):
    cache = TemplateCache(monkeypatch)
    from harbor.models.task.task import Task

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment, build_task_templates, task_environments

    harbor_e2b_environments(tmp_path)
    task = tmp_path / "task"
    aliases = {}
    for cpus, memory in [(4, 8192), (2, 4096), (4, 4096), (2, 8192), (4, 8192)]:
        write_e2b_task_toml(
            task,
            cpus=2,
            memory_mb=4096,
            verifier=(
                '[verifier]\ntimeout_sec = 300\nenvironment_mode = "separate"\n\n'
                f"[verifier.environment]\ncpus = {cpus}\nmemory_mb = {memory}\n"
            ),
        )
        task_env, verifier = task_environments(Task(task))
        assert task_env[0] == verifier[0]
        prepared = asyncio.run(build_task_templates(E2BTrialEnvironment, task))
        envs = trial_environments(tmp_path, builds_templates=False)
        assert envs[0]._template_name == prepared
        for env, resources in zip(envs, [(2, 4096), (cpus, memory)], strict=True):
            alias = env._template_name
            assert alias == aliases.setdefault(resources, alias)
            asyncio.run(env.start(force_build=False))
            assert cache.started[-1] == alias and cache.templates[alias][:2] == resources
        assert cache.built == list(aliases.values())


@pytest.mark.parametrize("compose", [None, "task", "run"])
@pytest.mark.parametrize("prebuilt", [False, True])
def test_only_default_docker_trials_get_an_init_process(
    monkeypatch, tmp_path: Path, compose: str | None, prebuilt: bool
) -> None:
    import yaml
    from harbor.environments.docker.docker import DockerEnvironment
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    project = tmp_path / "docker-compose.yaml"
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    extra = tmp_path / "extra.yaml"
    if compose:
        (project if compose == "task" else extra).write_text("services:\n  main: {}\n")
    config = environment_config("docker", tmp_path)
    provider = EnvironmentFactory.get_environment_class(EnvironmentType.DOCKER, config["import_path"])
    env = provider(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=EnvironmentConfig(),
        extra_docker_compose=[extra] if compose == "run" else [],
    )
    paths = []

    async def start(self, force_build):
        monkeypatch.setattr(self, "_use_prebuilt", not force_build)
        paths.extend(self._docker_compose_paths)

    monkeypatch.setattr(DockerEnvironment, "start", start)
    monkeypatch.setattr(provider, "_engine_cmd", lambda *args: ["echo", "Up 1 second"])
    asyncio.run(env.start(force_build=not prebuilt))
    assert env._uses_compose == bool(compose)
    assert [yaml.safe_load(path.read_text()) for path in paths if path.name == "docker-init.yaml"] == (
        [] if compose else [{"services": {"main": {"init": True}}}]
    )


@pytest.mark.parametrize("status", ["Up Less than a second", "Up 1 second (health: starting)", ""])
@pytest.mark.parametrize("setup", ["alone", "compose", "network-control"])
@pytest.mark.parametrize("uploads", [False, True])
def test_only_a_lone_container_without_a_health_check_starts_without_the_compose_wait(
    monkeypatch, tmp_path: Path, status: str, setup: str, uploads: bool
) -> None:
    """The wait, where there is one, comes before the task's files: the image's start may write to their directory."""
    from harbor.environments.docker.docker import DockerEnvironment
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    if setup == "compose":
        (tmp_path / "docker-compose.yaml").write_text("services:\n  main: {}\n")
    config = environment_config("docker", tmp_path)
    provider = EnvironmentFactory.get_environment_class(EnvironmentType.DOCKER, config["import_path"])
    env = provider(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=EnvironmentConfig(),
    )
    env._enable_egress_control = setup == "network-control"
    commands: list[list[str]] = []

    async def run(self, command, *args, **kwargs):
        commands.append(command)

    async def start(self, force_build):
        await asyncio.gather(self._run_docker_compose_command(["up", *type(self).runtime().up_args]))
        if uploads:
            await self.upload_dir(tmp_path, "/app")
        await self.ensure_dirs([])

    async def upload_dir(self, source_dir, target_dir):
        commands.append(["files", target_dir])

    async def no_container(self):
        return ""

    monkeypatch.setattr(provider, "main_container", no_container)

    monkeypatch.setattr(DockerEnvironment, "upload_dir", upload_dir)
    monkeypatch.setattr(DockerEnvironment, "_run_docker_compose_command", run)
    monkeypatch.setattr(DockerEnvironment, "start", start)
    later = {"Up 1 second (health: starting)": "Up 2 seconds (healthy)"}.get(status, status)
    statuses = iter([status, later])
    monkeypatch.setattr(provider, "_engine_cmd", lambda *args: ["printf", "%s", next(statuses)])
    plain, waiting = ["up", "--detach"], ["up", "--detach", "--wait"]
    files = [["files", "/app"]] if uploads else []
    if setup == "alone" and not status:
        with pytest.raises(RuntimeError, match="ended while it started"):
            asyncio.run(env.start(force_build=False))
    else:
        asyncio.run(env.start(force_build=False))
    if setup != "alone":
        assert commands == [waiting, *files]
    elif not status:
        assert commands == [plain, waiting]
    else:
        assert commands == [plain, *([] if status == "Up Less than a second" else [waiting]), *files]
    assert provider.runtime().up_args == ["--detach", "--wait"]


def test_a_container_that_ends_during_the_start_fails_it(monkeypatch, tmp_path: Path) -> None:
    from harbor.environments.docker.docker import DockerEnvironment
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    from reef.execution.sandbox.docker_trial import DockerTrialEnvironment

    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    env = DockerTrialEnvironment(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=EnvironmentConfig(),
    )
    statuses = iter(["Up Less than a second", ""])

    async def start(self, force_build):
        await self.ensure_dirs([])

    async def run(self, command, *args, **kwargs):
        raise RuntimeError("main exited (3)")

    monkeypatch.setattr(DockerEnvironment, "start", start)
    monkeypatch.setattr(DockerEnvironment, "_run_docker_compose_command", run)
    monkeypatch.setattr(DockerTrialEnvironment, "_engine_cmd", lambda *args: ["printf", "%s", next(statuses)])
    with pytest.raises(RuntimeError, match=r"exited \(3\)"):
        asyncio.run(env.start(force_build=False))


@pytest.mark.parametrize("failing", ["", "cp", "lookup"])
def test_commands_and_copies_reach_the_container_by_its_id_or_as_harbor_sends_them(
    monkeypatch, tmp_path: Path, failing: str
) -> None:
    """``failing`` is what fails: a copy that the engine refuses, or the lookup of the container."""
    from harbor.environments.docker.docker import DockerEnvironment
    from harbor.environments.docker.docker_unix import UnixOps
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.config import ServiceVolumeConfig
    from harbor.models.trial.paths import TrialPaths

    from reef.execution.sandbox.docker_trial import SWAP_EXIT_CODES, DockerTrialEnvironment

    shared = tmp_path / "shared"
    shared.mkdir()
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    mount: ServiceVolumeConfig = {"type": "bind", "source": str(shared), "target": "/shared"}
    env = DockerTrialEnvironment(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=EnvironmentConfig(workdir="/work"),
        persistent_env={"SET": "by the trial"},
        mounts=[mount],
    )
    engine: list[list[str]] = []
    compose: list[str] = []
    lookups: list[str] = []

    def engine_command(*arguments: str) -> list[str]:
        engine.append(list(arguments))
        if arguments[0] == failing:
            return ["false"]
        return ["printf", "%s", {"exec": "out\n", "cp": "Successfully copied"}[arguments[0]]]

    async def containers(self, project, *filters):
        lookups.append(project)
        return [] if failing == "lookup" else [("c0ffee", "trial-main-1")]

    async def run(self, command, *args, **kwargs):
        compose.append(command[0])
        return SimpleNamespace(return_code=0, stdout="from compose", stderr=None)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(UnixOps, "_project_containers", containers)
    monkeypatch.setattr(env, "_engine_cmd", engine_command)
    monkeypatch.setattr(DockerEnvironment, "_run_docker_compose_command", run)
    lines: list[str] = []

    async def keep(line: str, *rest: object) -> None:
        lines.append(line)

    async def trial() -> str | None:
        with env.scoped_output_callback(keep):
            result = await env.exec("make it", env={"A": "x y=$z"}, user=1000)
            await env.upload_file(tmp_path / "Dockerfile", "/work/Dockerfile")
            await env.upload_dir(tmp_path, "/work")
            await env.upload_dir("assets", "/work")
            await env.upload_dir(shared, "/work")
        return result.stdout

    output = asyncio.run(trial())
    if failing == "lookup":
        assert output == "from compose" and not engine and compose == ["exec", "cp", "cp", "cp", "cp"]
        return
    variables = ["-e", "SET=by the trial", "-e", "A=x y=$z"]
    assert output == "out\n" and "".join(lines) == "out\n"
    assert engine == [
        ["exec", "-w", "/work", *variables, "-u", "1000", "c0ffee", *SWAP_EXIT_CODES, "bash", "-c", "make it"],
        ["cp", str(tmp_path / "Dockerfile"), "c0ffee:/work/Dockerfile"],
        ["cp", f"{tmp_path}/.", "c0ffee:/work"],
        ["cp", f"{tmp_path}/assets/.", "c0ffee:/work"],
    ]
    assert lookups == ["trial"]
    # The directory that the container can change always goes Harbor's way.
    assert compose == (["cp", "cp", "cp", "cp"] if failing == "cp" else ["cp"])


@settings(deadline=None, max_examples=25)
@given(st.integers(0, 255), st.sampled_from(["exit {}", "echo out; sleep 0.01; echo err >&2; exit {}"]))
@example(0, "exit {}")
@example(143, "exit {}")
@example(0, "kill -TERM $$")
@example(0, "kill -KILL $$")
def test_a_command_keeps_its_exit_code_and_a_stopped_client_is_no_success(code: int, script: str) -> None:
    """The command runs in this host's shell, as the engine would run it in a container."""
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    from reef.execution.sandbox.docker_trial import TERMINATED, DockerTrialEnvironment

    command = script.format(code)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "Dockerfile").write_text("FROM scratch\n")
        env = DockerTrialEnvironment(
            environment_dir=root,
            environment_name="test",
            session_id="trial",
            trial_paths=TrialPaths(root),
            task_env_config=EnvironmentConfig(),
        )
        env.container_id = "c0ffee"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(env, "_engine_cmd", lambda *arguments: list(arguments[arguments.index("c0ffee") + 1 :]))
            result = asyncio.run(env.exec(command))
            direct = subprocess.run(["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            expected = direct.returncode if direct.returncode >= 0 else 128 - direct.returncode
            assert (result.return_code, (result.stdout or "").encode()) == (expected, direct.stdout)
            # The engine's client ends with 0 when a signal stops it.
            patch.setattr(env, "_engine_cmd", lambda *arguments: ["true"])
            assert asyncio.run(env.exec(command)).return_code == TERMINATED


@pytest.mark.parametrize("options", ["", "errexit"])
@pytest.mark.parametrize("command", ["kill 0", "trap 'kill 0' EXIT", "kill $PPID; exit 143"])
def test_a_command_that_stops_its_process_group_is_no_success(command: str, options: str) -> None:
    from reef.execution.sandbox.docker_trial import SWAP_EXIT_CODES

    # A session of its own keeps the signal away from the test run.
    ended = subprocess.run(
        [*SWAP_EXIT_CODES, "bash", "-c", command],
        env={**os.environ, "SHELLOPTS": options},
        start_new_session=True,
    )
    assert ended.returncode == 0, "the swapped code of a command that SIGTERM ended"


def test_the_swap_of_exit_codes_keeps_the_environment_of_the_command(tmp_path: Path) -> None:
    from reef.execution.sandbox.docker_trial import SWAP_EXIT_CODES

    (tmp_path / "profile").write_text("echo read once\n")
    env = {"PATH": os.environ["PATH"], "a.b": "1", "x-y": "2", "BASH_ENV": str(tmp_path / "profile")}
    command = ["bash", "-c", "env; exit 7"]
    direct = subprocess.run(command, env=env, capture_output=True, text=True)
    swapped = subprocess.run([*SWAP_EXIT_CODES, *command], env=env, capture_output=True, text=True)
    assert {"a.b=1", "x-y=2"} <= set(direct.stdout.split("\n"))
    assert sorted(swapped.stdout.split("\n")) == sorted(direct.stdout.split("\n"))


def test_a_windows_container_gets_its_files_as_harbor_sends_them(monkeypatch, tmp_path: Path) -> None:
    from harbor.environments.docker.docker_windows import WindowsOps
    from harbor.models.task.config import EnvironmentConfig, TaskOS
    from harbor.models.trial.paths import TrialPaths

    from reef.execution.sandbox.docker_trial import DockerTrialEnvironment

    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    env = DockerTrialEnvironment(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=EnvironmentConfig(os=TaskOS.WINDOWS),
    )
    sent: list[str] = []

    async def upload(self, source, target: str) -> None:
        sent.append(target)

    monkeypatch.setattr(WindowsOps, "upload_file", upload)
    monkeypatch.setattr(WindowsOps, "upload_dir", upload)

    async def copies() -> None:
        await env.upload_file(tmp_path / "Dockerfile", "C:/work/Dockerfile")
        await env.upload_dir(tmp_path, "C:/work")

    asyncio.run(copies())
    assert sent == ["C:/work/Dockerfile", "C:/work"]
