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
from types import SimpleNamespace

import httpx
import pytest
from tests.support.e2b_api import API_KEY as E2B_API_KEY
from tests.support.e2b_api import CreateRun, FakeE2BApi
from tests.support.e2b_api import serving as serving_e2b
from tests.support.e2b_trials import E2B_TASK_TOML, VERIFIER_IMAGE, harbor_e2b_environments, prepared_image

from reef.core.work.images import PreparedImage
from reef.execution.sandbox.process import (
    SANDBOX_CAPACITY_ERRORS,
    SANDBOX_REQUEST_ERRORS,
    SandboxCapacityError,
    SandboxRequestError,
)
from reef.execution.sandbox.task_environment import (
    HARBOR_DOCKER_ENVIRONMENT,
    HARBOR_E2B_ENVIRONMENT,
    HARBOR_MODAL_ENVIRONMENT,
    checked_task_environment,
    environment_config,
)


@pytest.mark.unit
def test_only_a_harbor_task_environment_is_accepted() -> None:
    for name in ("docker", "e2b", "modal"):
        assert checked_task_environment(name) == name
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("environment", "has_compose", "gpu_count", "config"),
    [
        ("modal", True, 0, {**MODAL_CONFIG, "kwargs": {"modal_vm_runtime": True, "sandbox_timeout_secs": 7200}}),
        ("modal", False, 0, MODAL_CONFIG),
        ("modal", True, 1, MODAL_CONFIG),
        ("e2b", True, 0, E2B_CONFIG),
    ],
    ids=["modal-compose", "modal-dockerfile", "modal-compose-gpu", "e2b-compose"],
)
def test_only_a_modal_compose_task_with_no_gpu_runs_on_the_vm_runtime(
    tmp_path: Path, environment: str, has_compose: bool, gpu_count: int, config: dict[str, object]
) -> None:
    (tmp_path / "environment").mkdir()
    (tmp_path / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    if has_compose:
        (tmp_path / "environment" / "docker-compose.yaml").write_text("services:\n  main: {}\n")
    (tmp_path / "task.toml").write_text(f'[environment]\ngpus = {gpu_count}\nnetwork_mode = "no-network"\n')
    assert environment_config(environment, tmp_path) == config


#: The table of a task whose agent has 900 s.
AGENT_900 = "[agent]\ntimeout_sec = 900\n"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("task_toml", "agent_limits", "lifetime_seconds"),
    [
        pytest.param("[agent]\ntimeout_sec = 28800.0\n", None, 600 + 28800 + 600 + 3600, id="task-agent-limit"),
        pytest.param(
            f"{AGENT_900}[verifier]\ntimeout_sec = 1200\n[environment]\nbuild_timeout_sec = 300\n",
            None,
            300 + 900 + 1200 + 3600,
            id="task-all-limits",
        ),
        pytest.param("[agent]\ntimeout_sec = 86400\n", None, 86400, id="one-day-at-most"),
        pytest.param("[verifier]\ntimeout_sec = 1200\n", None, None, id="task-no-agent-limit"),
        pytest.param(AGENT_900, {"override_timeout_sec": 7200}, 600 + 7200 + 600 + 3600, id="longer"),
        pytest.param("", {"override_timeout_sec": 7200}, 600 + 7200 + 600 + 3600, id="no-task-limit"),
        pytest.param(AGENT_900, {"override_timeout_sec": 0}, 600 + 900 + 600 + 3600, id="zero"),
        pytest.param(AGENT_900, {"override_timeout_sec": None}, 600 + 900 + 600 + 3600, id="none"),
        pytest.param(AGENT_900, {"override_setup_timeout_sec": 1800}, 600 + 1800 + 900 + 600 + 3600, id="setup"),
        pytest.param(AGENT_900, {"override_timeout_sec": float("inf")}, 86400, id="infinite"),
        pytest.param(AGENT_900, {}, 600 + 900 + 600 + 3600, id="no-override"),
        pytest.param("", {"override_setup_timeout_sec": 1800}, None, id="no-agent-limit"),
        pytest.param("", {"override_timeout_sec": 0}, None, id="no-task-limit-zero"),
        pytest.param("", {"override_timeout_sec": None}, None, id="no-task-limit-none"),
        pytest.param(AGENT_900, {"override_timeout_sec": "7200"}, 600 + 7200 + 600 + 3600, id="numeric-string"),
        pytest.param(
            AGENT_900, {"override_setup_timeout_sec": "1800"}, 600 + 1800 + 900 + 600 + 3600, id="setup-numeric-string"
        ),
    ],
)
def test_a_cloud_sandbox_lives_for_the_time_limits_of_the_task_and_agent(
    tmp_path: Path, task_toml: str, agent_limits: dict[str, object] | None, lifetime_seconds: int | None
) -> None:
    """Harbor's trial runs the agent for its ``override_timeout_sec``, or for the task's limit when that is None or
    0, and sets it up for its ``override_setup_timeout_sec`` (Harbor 0.30.0, ``Trial._compute_agent_timeout_sec``
    and ``Trial._compute_agent_setup_timeout_sec``)."""
    (tmp_path / "task.toml").write_text(task_toml)
    # Without an agent limit, a Modal sandbox gets two hours, and the config of an E2B sandbox names no lifetime.
    lifetime = {} if lifetime_seconds is None else {"kwargs": {"sandbox_timeout_secs": lifetime_seconds}}
    assert environment_config("modal", tmp_path, agent_limits) == {**MODAL_CONFIG, **lifetime}
    assert environment_config("e2b", tmp_path, agent_limits) == {**E2B_CONFIG, **lifetime}
    assert environment_config("docker", tmp_path, agent_limits) == {
        "type": "docker",
        "import_path": HARBOR_DOCKER_ENVIRONMENT,
    }


def skip_retry_pause(environment: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the retry policy of ``environment._create_sandbox`` try again at once."""

    async def no_pause(seconds: float) -> None:
        return None

    monkeypatch.setattr(environment._create_sandbox.retry, "sleep", no_pause)


@pytest.mark.unit
def test_an_e2b_trial_gets_reefs_class_on_harbors_template_with_the_tasks_limits(tmp_path: Path) -> None:
    pytest.importorskip("e2b")
    from harbor.environments.e2b import E2BEnvironment
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.config import EnvironmentConfig

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment, template_spec_hash

    environments = harbor_e2b_environments(tmp_path)
    reef, harbor = environments["reef"], environments["harbor"]
    assert type(reef) is E2BTrialEnvironment and type(harbor) is E2BEnvironment
    assert reef.type() == harbor.type() == "e2b"
    # Template preparation must find the untagged spec-scoped alias.
    assert reef.environment_id == harbor.environment_id
    expected_hash = template_spec_hash(
        reef.environment_id,
        reef.task_env_config.docker_image,
        reef._effective_cpus,
        reef._effective_memory_mb,
    )
    assert reef._template_name == f"task__{expected_hash}"
    assert re.fullmatch(r"[A-Za-z0-9_-]+", reef._template_name)
    assert reef._renew_interval_sec == 0
    # The lifetime is the task's build, agent and verifier limits plus an hour. The task's resources stay its own.
    assert reef._sandbox_timeout_sec == harbor._sandbox_timeout_sec == 120 + 900 + 300 + 3600
    assert (reef.task_env_config.cpus, reef.task_env_config.memory_mb) == (2, 4096)
    # A time limit of the trial's own agent config replaces the task's 900 s in the lifetime that the class gets.
    longer = harbor_e2b_environments(tmp_path / "longer", {"override_timeout_sec": 7200})["reef"]
    assert type(longer) is E2BTrialEnvironment and longer._sandbox_timeout_sec == 120 + 7200 + 300 + 3600
    # Harbor's job checks read the class's resource capabilities through the import path: E2B's.
    config = EnvironmentConfig.model_validate(environment_config("e2b", tmp_path / "task"))
    resources = EnvironmentFactory.resource_capabilities(config.type, config.import_path)
    assert resources == E2BEnvironment.resource_capabilities()
    EnvironmentFactory.validate_resource_policies(config)


@pytest.mark.unit
@pytest.mark.parametrize("environment", ["e2b", "modal"])
def test_harbors_job_accepts_each_environment_config_that_reef_makes(environment: str, tmp_path: Path) -> None:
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
    variants: list[dict[str, object]] = [{}]
    if environment == "e2b":
        variants += [{"builds_templates": False}, {"prepared_images": images}]
        variants += [{"builds_templates": False, "prepared_images": images}]
    else:
        variants += [{"offline_agent": True}]
    for agent in (None, {"override_timeout_sec": 7200}):
        for options in variants:
            config = environment_config(environment, task_path, agent, **options)
            EnvironmentFactory.validate_options(EnvironmentConfig.model_validate(config))


@pytest.mark.unit
def test_saved_e2b_trial_paths_still_load_in_harbor() -> None:
    from harbor.utils.import_path import import_class

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment

    for path in (
        "reef.execution.sandbox.e2b:E2BTrialEnvironment",
        "reef.execution.sandbox.e2b:KillOnTimeoutE2BEnvironment",
    ):
        assert import_class(path) is E2BTrialEnvironment


@pytest.mark.unit
def test_reefs_e2b_sandbox_is_created_as_harbors_and_asks_to_be_deleted_at_its_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2b = pytest.importorskip("e2b")
    monkeypatch.delenv("REEF_TRIAL_SANDBOX_OWNER", raising=False)
    environments = harbor_e2b_environments(tmp_path)
    calls: dict[str, list[dict[str, object]]] = {name: [] for name in environments}
    created = object()

    def recording(made: list[dict[str, object]]) -> staticmethod:
        async def create(**options: object) -> object:
            made.append(options)
            # The first try fails, as a create can for a moment, and the retry policy tries once more.
            if made is calls["reef"] and len(made) == 1:
                raise RuntimeError("the service did not answer")
            return created

        return staticmethod(create)

    for name, environment in environments.items():
        monkeypatch.setattr(e2b.AsyncSandbox, "create", recording(calls[name]))
        skip_retry_pause(environment, monkeypatch)
        # The private Harbor method that Reef's class overrides; ``start`` calls it.
        asyncio.run(environment._create_sandbox())
        assert environment._sandbox is created
    assert len(calls["reef"]) == 2
    harbor_call = calls["harbor"][-1]
    assert harbor_call["envs"] == {"TASK_SETTING": "from-the-task", "TRIAL_SETTING": "from-the-trial"}
    assert harbor_call["network"] == {"allow_out": ["pypi.org"], "deny_out": [e2b.ALL_TRAFFIC]}
    assert harbor_call["timeout"] == 120 + 900 + 300 + 3600
    from reef.execution.sandbox.e2b.trial import sandbox_create_key

    key = sandbox_create_key("t__env")
    assert calls["reef"][0]["idempotency_key"] == key and re.fullmatch(r"[a-z0-9-]{1,255}", key)
    assert calls["reef"][-1] == {
        **{k: harbor_call[k] for k in ("envs", "network", "timeout", "allow_internet_access")},
        "template": environments["reef"]._template_name,
        "metadata": {"environment_name": "task", "session_id": "t__env", "reef": "trial"},
        "lifecycle": {"on_timeout": "kill"},
        "idempotency_key": key,
    }


@pytest.mark.unit
@pytest.mark.parametrize("refusal", ["busy", "rate", "gateway", "client"])
def test_reefs_e2b_sandbox_that_the_service_refuses_for_want_of_capacity_raises_sandbox_capacity_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    e2b = pytest.importorskip("e2b")
    environment = harbor_e2b_environments(tmp_path)["reef"]
    errors = {
        # A generic "no nodes available" says nothing of the sandbox's size: it is a refusal for want of capacity.
        "busy": e2b.ServiceBusyException("503: Service temporarily unavailable, please retry. - no nodes available"),
        "rate": e2b.RateLimitException("429: too many requests"),
        # A gateway's 504 answer has an HTML body, which the SDK cannot read as JSON.
        "gateway": json.JSONDecodeError("Expecting value", "<html>504 Gateway Time-out</html>", 0),
        "client": httpx.ReadTimeout("timed out"),
    }
    calls: list[dict[str, object]] = []

    async def create(**options: object) -> object:
        calls.append(options)
        raise errors[refusal]

    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
    with pytest.raises(SandboxCapacityError) as raised:
        asyncio.run(environment._create_sandbox())
    assert raised.value.__cause__ is errors[refusal] and len(calls) == 1
    # Harbor keeps the class name of the error that ended a trial, and an evaluation reads it.
    assert type(raised.value).__name__ in SANDBOX_CAPACITY_ERRORS


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "raised", "creates"),
    [
        # A bad request fails at once, with the service's reason, and is not sent again.
        (400, SandboxRequestError, 1),
        # A credential error stays the SDK's, with Harbor's one more try.
        (401, None, 2),
    ],
    ids=["bad-request", "credentials"],
)
def test_reefs_e2b_create_reads_the_status_of_the_services_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, raised: type[Exception] | None, creates: int
) -> None:
    e2b = pytest.importorskip("e2b")
    from e2b.api import handle_api_exception
    from e2b.api.client.types import Response

    environment = harbor_e2b_environments(tmp_path)["reef"]
    # The SDK's own error of the create call's answer.
    body = json.dumps({"code": status, "message": "the template needs 64 vCPUs"}).encode()
    error = handle_api_exception(Response(status_code=HTTPStatus(status), content=body, headers={}, parsed=None))
    calls: list[dict[str, object]] = []

    async def create(**options: object) -> object:
        calls.append(options)
        raise error

    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
    skip_retry_pause(environment, monkeypatch)
    with pytest.raises(type(error) if raised is None else raised) as created:
        asyncio.run(environment._create_sandbox())
    assert len(calls) == creates
    if raised is None:
        assert created.value is error
    else:
        assert isinstance(error, e2b.SandboxException) and error.status_code == 400
        assert created.value.__cause__ is error and "the template needs 64 vCPUs" in str(created.value)
        assert type(created.value).__name__ in SANDBOX_REQUEST_ERRORS


@pytest.mark.unit
@pytest.mark.parametrize(
    ("session", "refusals", "pauses", "created"),
    [
        # A separate verifier waits for capacity, so the agent's work is kept.
        ("t__verifier__tests", 2, [15, 30], True),
        # Its wait ends before 80% of its start time limit (96 of 120 s), without repeating the wait loop.
        ("t__verifier__tests", 99, [15, 30], False),
        # The agent's environment does not wait: its rollout goes back to the queue (EvaluationRolloutWorker).
        ("t__env", 99, [], False),
    ],
    ids=["verifier-gets-capacity", "verifier-gives-up", "agent-environment"],
)
def test_reefs_e2b_verifier_sandbox_waits_for_capacity_within_its_start_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session: str, refusals: int, pauses: list[int], created: bool
) -> None:
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial as reef_e2b

    environment = harbor_e2b_environments(tmp_path)["reef"]
    environment.session_id = session
    clock = {"seconds": 1000.0}
    environment.started_at = clock["seconds"]
    slept: list[float] = []
    calls: list[int] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock["seconds"] += seconds

    async def create(**options: object) -> object:
        calls.append(1)
        if len(calls) <= refusals:
            raise e2b.ServiceBusyException("503: Service temporarily unavailable, please retry. - no nodes available")
        return "sandbox"

    monkeypatch.setattr(reef_e2b, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(reef_e2b, "time", SimpleNamespace(monotonic=lambda: clock["seconds"]))
    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
    if created:
        asyncio.run(environment._create_sandbox())
        assert environment._sandbox == "sandbox"
    else:
        with pytest.raises(SandboxCapacityError):
            asyncio.run(environment._create_sandbox())
    assert slept == pauses


def created_on_e2b(environment: object, api: FakeE2BApi, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run ``_create_sandbox()``, the method that Harbor's ``start`` calls, of ``environment`` against ``api``, which
    ``E2B_API_URL`` names on a free local port."""

    async def run() -> None:
        async with serving_e2b(api) as api_url:
            monkeypatch.setenv("E2B_API_URL", api_url)
            monkeypatch.setenv("E2B_API_KEY", E2B_API_KEY)
            await environment._create_sandbox()

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("run", ["lost-reply", "dropped-reply"])
def test_a_reefs_e2b_create_whose_reply_is_lost_gets_the_sandbox_of_the_first_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: CreateRun
) -> None:
    pytest.importorskip("e2b")
    environment = harbor_e2b_environments(tmp_path)["reef"]
    skip_retry_pause(environment, monkeypatch)
    api = FakeE2BApi([run, "create"])
    # The SDK sends the call again after a 502; Reef's own retry sends it again after a lost connection.
    created_on_e2b(environment, api, monkeypatch)
    assert list(api.sandboxes) == ["sandbox-1"] and environment._sandbox.sandbox_id == "sandbox-1"
    assert len(api.keys) == 2 and api.keys[0] is not None and api.keys[0] == api.keys[1]


@pytest.mark.unit
@pytest.mark.parametrize(
    "runs",
    [
        # The SDK sends a refused call 3 more times; then the verifier waits for capacity and sends it again.
        ["capacity"] * 4 + ["create"],
        # The first call made the sandbox, but a gateway lost its reply; E2B's idempotency store then fails for each
        # retry of the SDK. The call after the verifier's wait gets the sandbox of the first call.
        ["lost-reply"] + ["unavailable"] * 3 + ["create"],
    ],
    ids=["capacity", "lost-reply-then-store-unavailable"],
)
def test_a_reefs_e2b_verifier_refused_with_a_retryable_answer_keeps_its_key_and_makes_one_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: list[CreateRun]
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial as reef_e2b

    environment = harbor_e2b_environments(tmp_path)["reef"]
    environment.session_id = "t__verifier__tests"
    environment.started_at = 1000.0
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(reef_e2b, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(reef_e2b, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    api = FakeE2BApi(runs)
    created_on_e2b(environment, api, monkeypatch)
    assert list(api.sandboxes) == ["sandbox-1"] and environment._sandbox.sandbox_id == "sandbox-1"
    assert slept == [reef_e2b.VERIFIER_CAPACITY_FIRST_PAUSE_SECONDS]
    # E2B keeps no outcome for a retryable refusal, so each call has the session's key.
    assert api.keys == [reef_e2b.sandbox_create_key("t__verifier__tests")] * 5


@pytest.mark.unit
@pytest.mark.parametrize(
    # The second environment started 80 s ago, so 16 s of its wait for a sandbox remain.
    ("in_progress_calls", "seconds_since_start"),
    [(6, 0.0), (10**6, 80.0)],
    ids=["ends-in-time", "outlasts-the-wait"],
)
def test_a_reefs_e2b_create_whose_first_call_still_runs_waits_and_gets_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_progress_calls: int, seconds_since_start: float
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial as reef_e2b

    environment = harbor_e2b_environments(tmp_path)["reef"]
    clock = {"seconds": 1000.0}
    environment.started_at = clock["seconds"] - seconds_since_start
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock["seconds"] += seconds

    monkeypatch.setattr(reef_e2b, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(reef_e2b, "time", SimpleNamespace(monotonic=lambda: clock["seconds"]))
    # The gateway timed out (504) while E2B still placed the sandbox; the SDK's retries get 409 in progress.
    api = FakeE2BApi(["in-progress"], in_progress_calls=in_progress_calls)
    created_on_e2b(environment, api, monkeypatch)
    # One sandbox, and every call with one key. A wait that outlasts the start time limit takes the session's
    # running sandbox.
    assert list(api.sandboxes) == ["sandbox-1"] and environment._sandbox.sandbox_id == "sandbox-1"
    assert len(set(api.keys)) == 1 and slept[0] == reef_e2b.IN_PROGRESS_FIRST_PAUSE_SECONDS
    assert api.listed == ([] if in_progress_calls < 10 else [{"session_id": "t__env"}])


@pytest.mark.unit
@pytest.mark.parametrize("run", ["unknown", "unknown-nothing"])
def test_a_reefs_e2b_create_with_an_unknown_outcome_takes_the_sessions_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: CreateRun
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.process import SandboxCreateError

    environment = harbor_e2b_environments(tmp_path)["reef"]
    api = FakeE2BApi([run, "create"])
    if run == "unknown":
        created_on_e2b(environment, api, monkeypatch)
        assert list(api.sandboxes) == ["sandbox-1"] and environment._sandbox.sandbox_id == "sandbox-1"
    else:
        # The first call can still make a sandbox, so no call is sent after the 422.
        with pytest.raises(SandboxCreateError):
            created_on_e2b(environment, api, monkeypatch)
        assert api.sandboxes == {}
    # The SDK's retry of the 502 gets E2B's 422, and E2B runs it not; the environment looks the session's sandbox up.
    assert len(api.keys) == 2 and api.keys[0] == api.keys[1]
    assert api.listed == [{"session_id": "t__env"}]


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


@pytest.mark.unit
def test_a_modal_trial_gets_reefs_class_on_harbors_modal_environment(tmp_path: Path) -> None:
    pytest.importorskip("modal")
    from harbor.environments.modal import ModalEnvironment
    from harbor.utils.import_path import import_class

    from reef.execution.sandbox.modal.trial import ModalTrialEnvironment

    environment = harbor_modal_environment(tmp_path)
    assert type(environment) is ModalTrialEnvironment and isinstance(environment, ModalEnvironment)
    assert environment.type() == ModalEnvironment.type() == "modal"
    # A trial config names the class by its module, and Harbor resolves that path.
    assert import_class(HARBOR_MODAL_ENVIRONMENT) is ModalTrialEnvironment


@pytest.mark.unit
def test_a_standalone_acp_agent_can_switch_a_public_modal_sandbox_offline(tmp_path: Path) -> None:
    pytest.importorskip("modal")
    environment = harbor_modal_environment(tmp_path, offline_agent=True)
    assert environment.capabilities.dynamic_network_policy
    assert not environment.extra_docker_compose_paths


@pytest.mark.unit
def test_modal_services_require_network_namespace_isolation(tmp_path: Path) -> None:
    pytest.importorskip("modal")
    assert harbor_modal_environment(tmp_path / "cpu", services=True).capabilities.docker_compose
    with pytest.raises(ValueError, match="VM network isolation"):
        harbor_modal_environment(tmp_path / "gpu", services=True, gpus=1)


def modal_errors() -> dict[str, Exception]:
    """One Modal error of each kind that the tests of Reef's Modal class raise, by name."""
    modal = pytest.importorskip("modal")
    return {
        "no-resources": modal.exception.ResourceExhaustedError("no machine has 64 CPUs free"),
        "invalid-request": modal.exception.InvalidError("a sandbox has at most 64 CPUs"),
        "credentials": modal.exception.AuthError("the token was refused"),
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("refusal", "raised", "names"),
    [
        ("no-resources", SandboxCapacityError, SANDBOX_CAPACITY_ERRORS),
        ("invalid-request", SandboxRequestError, SANDBOX_REQUEST_ERRORS),
        # Any other error of the creation stays Modal's, and an evaluation counts it as an ordinary failed attempt.
        ("credentials", None, frozenset()),
    ],
    ids=["no-resources", "invalid-request", "credentials"],
)
def test_reefs_modal_sandbox_creation_raises_reefs_error_for_modals_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refusal: str,
    raised: type[Exception] | None,
    names: frozenset[str],
) -> None:
    modal = pytest.importorskip("modal")

    error = modal_errors()[refusal]
    created = object()
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    async def create_sandbox(*entrypoint: str, **options: object) -> object:
        calls.append((entrypoint, options))
        if len(calls) > 1:
            raise error
        return created

    monkeypatch.setattr(modal.Sandbox, "create", SimpleNamespace(aio=create_sandbox))
    environment = harbor_modal_environment(tmp_path)
    creation = environment._create_sandbox(entrypoint=["sleep", "60"], experimental_options={"probe": 1})
    assert asyncio.run(creation) is created
    entrypoint, options = calls[0]
    assert entrypoint == ("sleep", "60")
    assert options["block_network"] is True and options["experimental_options"] == {"probe": 1}
    with pytest.raises(type(error) if raised is None else raised) as refused:
        asyncio.run(environment._create_sandbox())
    assert len(calls) == 3  # Harbor retries the failed create once.
    if raised is None:
        assert refused.value is error
        assert type(error).__name__ not in SANDBOX_CAPACITY_ERRORS | SANDBOX_REQUEST_ERRORS
    else:
        # Harbor keeps the class name of the error that ended a trial, and an evaluation reads it; the message keeps
        # Modal's reason.
        assert type(refused.value).__name__ in names
        assert refused.value.__cause__ is error and str(error) in str(refused.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "refusal",
    ["invalid-request", "no-resources"],
)
def test_reefs_modal_start_keeps_modals_error_of_a_step_after_the_sandbox_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """A step such as the image's stream or the setup fails with Modal's error: a rollout whose sandbox exists does not
    fail for good or wait for capacity."""
    pytest.importorskip("modal")
    from harbor.environments.modal import ModalEnvironment

    error = modal_errors()[refusal]

    async def create_sandbox(environment: ModalEnvironment, **options: object) -> object:
        return object()

    environment = harbor_modal_environment(tmp_path)

    async def start_strategy(*arguments: object, **options: object) -> None:
        # Harbor's start strategy creates the sandbox, then runs its later steps.
        await environment._create_sandbox()
        raise error

    monkeypatch.setattr(ModalEnvironment, "_create_sandbox", create_sandbox)
    # Harbor's own start runs, and calls its strategy.
    monkeypatch.setattr(environment._strategy, "start", start_strategy)
    with pytest.raises(type(error)) as started:
        asyncio.run(environment.start(force_build=False))
    assert started.value is error


@pytest.mark.unit
def test_reefs_e2b_start_waits_for_the_tmp_cleanup_of_systemd_after_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("e2b")
    from harbor.environments.base import ExecResult
    from harbor.environments.e2b import E2BEnvironment

    from reef.execution.sandbox.e2b import trial as reef_e2b

    steps: list[tuple[object, ...]] = []

    async def create() -> None:
        steps.append(("create",))
        environment._sandbox = object()

    async def ensure_dirs(paths: object) -> None:
        steps.append(("directories",))

    async def upload() -> None:
        steps.append(("upload",))

    async def run(environment: E2BEnvironment, command: str, **options: object) -> ExecResult:
        steps.append((command, options))
        return ExecResult(stdout="", stderr="", return_code=0)

    from unittest.mock import AsyncMock

    environment = harbor_e2b_environments(tmp_path)["reef"]
    monkeypatch.setattr(environment, "_does_template_exist", AsyncMock(return_value=True))
    monkeypatch.setattr(environment, "_create_sandbox", create)
    monkeypatch.setattr(environment, "ensure_dirs", ensure_dirs)
    monkeypatch.setattr(environment, "_upload_environment_dir_after_start", upload)
    monkeypatch.setattr(reef_e2b.E2BTrialEnvironment, "exec", run)
    asyncio.run(environment.start(force_build=False))
    assert steps == [
        ("create",),
        ("directories",),
        ("upload",),
        (
            reef_e2b.SYSTEMD_TMP_CLEANUP_WAIT,
            {"timeout_sec": reef_e2b.SYSTEMD_TMP_CLEANUP_WAIT_SECONDS, "user": "root"},
        ),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first_process", "systemctl_answers", "questions"),
    [
        ("systemd", True, ["is-active", "is-system-running", "is-active"]),
        # systemctl hangs, so timeout stops it after the first question, and the wait ends.
        ("systemd", False, ["is-active"]),
        ("bash", True, []),
    ],
)
def test_the_systemd_tmp_cleanup_wait_waits_only_for_a_systemd_that_answers(
    tmp_path: Path, first_process: str, systemctl_answers: bool, questions: list[str]
) -> None:

    from reef.execution.sandbox.e2b.trial import SYSTEMD_TMP_CLEANUP_WAIT

    tools = tmp_path / "bin"
    tools.mkdir()
    asked = tmp_path / "systemctl-questions"
    hang = "" if systemctl_answers else f'[ "$2" = systemctl ] && echo "$3" >> {asked} && exit 124\n'
    stand_ins = {
        # The first process of the image.
        "cat": f'[ "$1" = /proc/1/comm ] && echo {first_process}\n',
        # The cleanup step is active at the second is-active; the boot does not end.
        "systemctl": f'echo "$1" >> {asked}\n[ "$1" = is-active ] && [ "$(grep -c is-active {asked})" -ge 2 ]\n',
        # coreutils timeout exits with 124 when it stops the command.
        "timeout": f'{hang}shift\nexec "$@"\n',
        "sleep": "true\n",
    }
    for name, body in stand_ins.items():
        (tools / name).write_text("#!/bin/sh\n" + body)
        (tools / name).chmod(0o755)
    path = f"{tools}:{os.environ['PATH']}"
    subprocess.run(["sh", "-c", SYSTEMD_TMP_CLEANUP_WAIT], check=True, env={**os.environ, "PATH": path}, timeout=30)
    assert (asked.read_text().split() if asked.exists() else []) == questions


@pytest.mark.unit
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


@pytest.mark.unit
def test_reefs_e2b_template_keeps_task_resources_and_the_modes_of_copy_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2b = pytest.importorskip("e2b")

    def recording(builds: dict[str, dict[str, object]], name: str) -> staticmethod:
        async def build(**options: object) -> None:
            template = options.pop("template")
            builds[name] = {**options, "steps": json.loads(e2b.Template.to_json(template))["steps"]}

        return staticmethod(build)

    def built(environments: dict[str, object]) -> dict[str, dict[str, object]]:
        builds: dict[str, dict[str, object]] = {}
        monkeypatch.setattr(e2b.AsyncTemplate, "build", recording(builds, "reef"))
        asyncio.run(environments["reef"]._create_template())
        return builds

    plain = built(harbor_e2b_environments(tmp_path / "plain"))
    assert ("WORKDIR", ["/app"]) in [(step["type"], step["args"]) for step in plain["reef"]["steps"]]
    assert (plain["reef"]["cpu_count"], plain["reef"]["memory_mb"]) == (2, 4096)

    dockerfile = "FROM python:3.12-slim\nUSER solver\nCOPY --chmod=0500 tool /opt/tool\n"
    environments = harbor_e2b_environments(tmp_path / "modes", dockerfile=dockerfile)
    modes = built(environments)
    # A template with corrected COPY modes must use its own alias.
    assert modes["reef"]["alias"].endswith("__copy-modes")
    assert environments["reef"]._template_name == modes["reef"]["alias"]
    steps = [(step["type"], step["args"]) for step in modes["reef"]["steps"]]
    assert steps[steps.index(("USER", ["solver"])) + 1 :] == [
        ("COPY", ["tool", "/opt/tool", "", ""]),
        ("USER", ["root"]),
        ("RUN", ["chmod 0500 /opt/tool"]),
        ("USER", ["solver"]),
        # E2B's default directory for a Dockerfile without WORKDIR.
        ("WORKDIR", ["/home/user"]),
    ]


@pytest.mark.unit
def test_a_task_template_that_exists_is_not_built_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial as reef_e2b

    trial = harbor_e2b_environments(tmp_path)["reef"]
    built: list[str] = []

    async def exists(environment: reef_e2b.E2BTrialEnvironment) -> bool:
        return True

    async def create(environment: reef_e2b.E2BTrialEnvironment) -> None:
        built.append(environment._template_name)

    monkeypatch.setattr(reef_e2b.E2BTrialEnvironment, "_does_template_exist", exists)
    monkeypatch.setattr(reef_e2b.E2BTrialEnvironment, "_create_template", create)
    assert asyncio.run(reef_e2b.build_task_template(tmp_path / "task")) == trial._template_name
    assert built == []


class OtherE2BEnvironment:
    """An environment class that a deployment names for its ``e2b`` trials."""


@pytest.mark.unit
def test_a_task_template_is_built_with_the_environment_class_of_the_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial as reef_e2b

    classes: list[type] = []

    async def build(environment_class: type, task_path: Path) -> str:
        classes.append(environment_class)
        return "alias"

    monkeypatch.setattr(reef_e2b, "build_task_templates", build)
    monkeypatch.setenv("REEF_E2B_TRIAL_ENVIRONMENT", f"{__name__}:OtherE2BEnvironment")
    assert asyncio.run(reef_e2b.build_task_template(tmp_path / "task")) == "alias"
    assert [environment_class.__name__ for environment_class in classes] == ["OtherE2BEnvironment"]


@pytest.mark.unit
def test_only_an_e2b_trial_can_be_told_to_build_no_template(tmp_path: Path) -> None:
    task_path = tmp_path / "task"
    task_path.mkdir()
    (task_path / "task.toml").write_text(E2B_TASK_TOML)
    assert "builds_templates" not in environment_config("e2b", task_path).get("kwargs", {})
    assert environment_config("e2b", task_path, builds_templates=False)["kwargs"]["builds_templates"] is False
    with pytest.raises(ValueError, match="only an e2b trial can refuse to build its templates"):
        environment_config("docker", task_path, builds_templates=False)


class SandboxCreatedError(Exception):
    """A stand-in ``_create_sandbox`` raises it: the template part of ``start`` passed, and the sandbox starts."""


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


@pytest.mark.unit
def test_a_trial_that_builds_no_template_starts_only_from_the_prepared_task_and_verifier_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import trial as reef_e2b

    write_separate_verifier_task(tmp_path)
    aliases: set[str] = set()
    built: list[str] = []
    started: list[str] = []

    async def alias_exists(alias: str, **options: object) -> bool:
        return alias in aliases

    async def build(**options: object) -> None:
        built.append(str(options["alias"]))
        aliases.add(str(options["alias"]))

    async def create_sandbox(environment: reef_e2b.E2BTrialEnvironment) -> None:
        started.append(environment._template_name)
        raise SandboxCreatedError

    monkeypatch.setattr(e2b.AsyncTemplate, "alias_exists", staticmethod(alias_exists))
    monkeypatch.setattr(e2b.AsyncTemplate, "build", staticmethod(build))
    monkeypatch.setattr(reef_e2b.E2BTrialEnvironment, "_create_sandbox", create_sandbox)

    # The preparation builds both templates, as before; a trial that builds no template starts from each one.
    prepared = asyncio.run(reef_e2b.build_task_template(tmp_path / "task"))
    environment, verifier_environment = trial_environments(tmp_path, builds_templates=False)
    assert built == [prepared, verifier_environment._template_name]
    assert prepared == environment._template_name != verifier_environment._template_name
    for trial_environment in (environment, verifier_environment):
        with pytest.raises(SandboxCreatedError):
            asyncio.run(trial_environment.start(force_build=False))
    assert started == built

    # A template that went away after the preparation fails the start: nothing builds it and no sandbox starts.
    aliases.remove(verifier_environment._template_name)
    with pytest.raises(reef_e2b.TemplateNotPreparedError, match="this trial builds no template"):
        asyncio.run(trial_environments(tmp_path, builds_templates=False)[1].start(force_build=False))
    assert (len(built), len(started)) == (2, 2)
    # A trial that builds templates, the default, builds the missing one as before.
    with pytest.raises(SandboxCreatedError):
        asyncio.run(trial_environments(tmp_path, builds_templates=True)[1].start(force_build=False))
    assert built[2:] == [verifier_environment._template_name]


@pytest.mark.unit
def test_only_an_e2b_config_carries_prepared_images(tmp_path: Path) -> None:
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
    other = prepared_image("tests", VERIFIER_IMAGE).to_json()
    with pytest.raises(TemplateNotPreparedError, match=r"have no image of .*environment \(source image None\)"):
        E2BTrialEnvironment(**options, prepared_images=[other], task_directory=str(task_path))


def test_a_process_names_the_e2b_trial_environment_of_its_deployment(tmp_path: Path, monkeypatch) -> None:
    from reef.execution.sandbox.task_environment import E2B_TRIAL_ENVIRONMENT_VARIABLE, e2b_trial_environment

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


@pytest.mark.unit
@pytest.mark.parametrize(
    "change",
    [
        {"memory_mb": 8192},
        {"cpus": 4},
        {"image": "registry.example/app:2"},
    ],
    ids=["memory", "cpus", "image"],
)
def test_an_e2b_trial_rebuilds_and_starts_with_updated_memory_cpus_and_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]
) -> None:
    e2b = pytest.importorskip("e2b")
    from harbor.environments.base import ExecResult

    from reef.evaluation.service.task_templates import DockerfileTemplateBuilder
    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment

    harbor_e2b_environments(tmp_path)
    task_path = tmp_path / "task"
    first: dict[str, object] = {"image": "registry.example/app:1", "cpus": 1, "memory_mb": 1024}
    updated = {**first, **change}

    built: dict[str, dict[str, object]] = {}
    started: list[str] = []

    async def alias_exists(alias: str, **options: object) -> bool:
        return alias in built

    async def build(**options: object) -> None:
        template = options["template"]
        alias = str(options["alias"])
        built[alias] = {
            "image": json.loads(e2b.Template.to_json(template))["fromImage"],
            "cpus": options["cpu_count"],
            "memory_mb": options["memory_mb"],
        }

    async def create_sandbox(**options: object) -> object:
        started.append(str(options["template"]))
        return object()

    async def noop(*args: object, **kwargs: object) -> None:
        return None

    async def noop_exec(*args: object, **kwargs: object) -> ExecResult:
        return ExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(e2b.AsyncTemplate, "alias_exists", staticmethod(alias_exists))
    monkeypatch.setattr(e2b.AsyncTemplate, "build", staticmethod(build))
    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create_sandbox))
    monkeypatch.setattr(E2BTrialEnvironment, "ensure_dirs", noop)
    monkeypatch.setattr(E2BTrialEnvironment, "_upload_environment_dir_after_start", noop)
    monkeypatch.setattr(E2BTrialEnvironment, "exec", noop_exec)

    builder = DockerfileTemplateBuilder()
    for step, spec in enumerate((first, updated)):
        write_e2b_task_toml(
            task_path,
            cpus=int(spec["cpus"]),
            memory_mb=int(spec["memory_mb"]),
            docker_image=str(spec["image"]),
        )
        asyncio.run(builder.build_for_version(None, "scenario", "task", task_path, task_digest=None))
        environment = create_e2b_trial_environment(task_path, tmp_path / f"trial-{step}")
        asyncio.run(environment.start(force_build=False))

    assert len(built) == 2 and len(started) == 2
    assert started[0] != started[1]
    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", alias) for alias in started)
    assert built[started[0]] == first
    assert built[started[1]] == updated


@pytest.mark.unit
@pytest.mark.parametrize("copy_chmod", [False, True], ids=["plain", "copy-modes"])
@pytest.mark.parametrize("change", [{"memory_mb": 8192}, {"cpus": 4}], ids=["memory", "cpus"])
def test_dockerfile_only_e2b_alias_tracks_resources_and_preserves_copy_modes(
    tmp_path: Path, copy_chmod: bool, change: dict[str, int]
) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b.trial import COPY_MODES_TEMPLATE_SUFFIX

    dockerfile = "FROM python:3.12-slim\nWORKDIR /app\n"
    if copy_chmod:
        dockerfile += "COPY --chmod=0500 tool /opt/tool\n"
    harbor_e2b_environments(tmp_path, dockerfile=dockerfile)
    task_path = tmp_path / "task"

    first_env = create_e2b_trial_environment(task_path, tmp_path / "trial-0")
    write_e2b_task_toml(
        task_path,
        cpus=change.get("cpus", 2),
        memory_mb=change.get("memory_mb", 4096),
    )
    second_env = create_e2b_trial_environment(task_path, tmp_path / "trial-1")

    assert first_env._template_name != second_env._template_name
    for alias in (first_env._template_name, second_env._template_name):
        assert re.fullmatch(r"[A-Za-z0-9_-]+", alias)
        assert alias.endswith(COPY_MODES_TEMPLATE_SUFFIX) is copy_chmod


@pytest.mark.unit
def test_equivalent_cpu_specs_and_empty_image_share_one_e2b_template_alias(tmp_path: Path) -> None:
    pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b.trial import template_spec_hash

    assert template_spec_hash("env-id", None, 2, 4096) == template_spec_hash("env-id", "", 2.0, 4096)
    harbor_e2b_environments(tmp_path)
    task_path = tmp_path / "task"
    int_env = create_e2b_trial_environment(task_path, tmp_path / "trial-int")
    write_e2b_task_toml(task_path, cpus=2.0, memory_mb=4096)
    float_env = create_e2b_trial_environment(task_path, tmp_path / "trial-float")
    assert int_env._template_name == float_env._template_name


@pytest.mark.unit
def test_separate_verifier_sharing_environment_dir_with_different_resources_builds_both_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2b = pytest.importorskip("e2b")
    from harbor.models.task.task import Task

    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment, build_task_templates, task_environments

    harbor_e2b_environments(tmp_path)
    task_path = tmp_path / "task"
    write_e2b_task_toml(
        task_path,
        cpus=2,
        memory_mb=4096,
        verifier=(
            '[verifier]\ntimeout_sec = 300\nenvironment_mode = "separate"\n\n'
            "[verifier.environment]\ncpus = 4\nmemory_mb = 8192\n"
        ),
    )
    environments = task_environments(Task(task_path))
    assert len(environments) == 2 and environments[0][0] == environments[1][0]

    built: dict[str, tuple[object, object]] = {}

    async def alias_exists(alias: str, **options: object) -> bool:
        return alias in built

    async def build(**options: object) -> None:
        built[str(options["alias"])] = (options["cpu_count"], options["memory_mb"])

    monkeypatch.setattr(e2b.AsyncTemplate, "alias_exists", staticmethod(alias_exists))
    monkeypatch.setattr(e2b.AsyncTemplate, "build", staticmethod(build))

    task_alias = asyncio.run(build_task_templates(E2BTrialEnvironment, task_path))
    assert len(built) == 2
    assert built[task_alias] == (2, 4096)
    other_aliases = [alias for alias in built if alias != task_alias]
    assert len(other_aliases) == 1 and built[other_aliases[0]] == (4, 8192)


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
    asyncio.run(env.start(force_build=not prebuilt))
    assert env._uses_compose == bool(compose)
    assert [yaml.safe_load(path.read_text()) for path in paths if path.name == "docker-init.yaml"] == (
        [] if compose else [{"services": {"main": {"init": True}}}]
    )
