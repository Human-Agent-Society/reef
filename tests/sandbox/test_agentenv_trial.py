"""Reef's E2B trial class creating its sandboxes on AgentENV: from a template with AgentENV's create call, and from
prepared images (``reef.execution.sandbox.agentenv.images``): a ready template or a cold start, the create's request,
its wait for capacity and its failures, the image's start and readiness, and the deletion of a sandbox whose start
failed. A local stand-in serves the AgentENV API, and stand-ins take the place of the E2B SDK's sandbox."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from tests.support.agentenv import CAPACITY_REFUSAL, TEMPLATE_SANDBOX, ColdAnswer, FakeAgentEnvApi, serving
from tests.support.e2b_trials import TASK_IMAGE, harbor_e2b_environments, prepared_image

from reef.execution.sandbox.agentenv.images import NETWORK_FIELDS, ColdSandboxError, SandboxCreateError
from reef.execution.sandbox.prepared_images import PreparedImage
from reef.execution.sandbox.process import SandboxCapacityError, SandboxRequestError
from reef.execution.sandbox.task_environment import environment_config


def prepared_environment(tmp_path: Path, images: Sequence[PreparedImage], *, network: str = "allowlist") -> object:
    """Reef's E2B environment of a trial of the task of ``harbor_e2b_environments``, made by Harbor's factory from
    the config of ``environment_config`` with ``images``. Its network is an allowlist of pypi.org, or no network for
    ``network`` ``none``."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.config import NetworkMode, NetworkPolicy
    from harbor.models.task.task import Task
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    harbor_e2b_environments(tmp_path)
    task_path = tmp_path / "task"
    task = Task(task_path)
    policy = (
        NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["pypi.org"])
        if network == "allowlist"
        else NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    )
    config = {
        **environment_config("e2b", task_path, prepared_images=images),
        "env": {"TRIAL_SETTING": "from-the-trial"},
    }
    return EnvironmentFactory.create_environment_from_config(
        config=EnvironmentConfig.model_validate(config),
        environment_dir=task.paths.environment_dir,
        environment_name=task.short_name,
        session_id="t__env",
        trial_paths=TrialPaths(tmp_path / "prepared"),
        task_env_config=task.config.environment.model_copy(deep=True),
        network_policy=policy,
    )


class ColdGuest:
    """A stand-in for the E2B SDK's sandbox ``sandbox-1`` of a cold start, which is also the handle of its start
    command.

    Each command that runs in it is added to ``steps`` with its options. A command in the background is the start
    command: it runs until the test ends, or ends at once with ``start_code`` when that is not None. Any other
    command is the ready command. It exits with each code of ``ready_codes`` in order, then with 0, and adds
    ``ready_seconds`` to ``clock``; with ``ready_hangs``, it sets ``ready_started`` and never ends. ``disconnected``
    counts the disconnects from the start command.
    """

    def __init__(self, steps: list[tuple[object, ...]], ready_codes: list[int]) -> None:
        self.sandbox_id = "sandbox-1"
        self.commands = self
        self.steps = steps
        self.ready_codes = ready_codes
        self.start_code: int | None = None
        self.clock = 1000.0
        self.ready_seconds = 0.0
        self.ready_hangs = False
        self.ready_started = asyncio.Event()
        self.disconnected = 0

    async def run(self, **options: object) -> object:
        from e2b.sandbox.commands.command_handle import CommandExitException

        if options.get("background"):
            self.steps.append(("start", options))
            return self
        self.steps.append(("ready", options))
        self.ready_started.set()
        if self.ready_hangs:
            await asyncio.Event().wait()
        self.clock += self.ready_seconds
        code = self.ready_codes.pop(0) if self.ready_codes else 0
        if code:
            raise CommandExitException(stderr="not ready", stdout="", exit_code=code, error=None)
        return SimpleNamespace(stdout="", stderr="", exit_code=0, error=None)

    async def wait(self) -> object:
        from e2b.sandbox.commands.command_handle import CommandExitException

        if self.start_code is None:
            await asyncio.Event().wait()
        if self.start_code:
            raise CommandExitException(stderr="no config", stdout="", exit_code=self.start_code, error=None)
        return SimpleNamespace(stdout="", stderr="", exit_code=0, error=None)

    async def disconnect(self) -> None:
        self.disconnected += 1


def created_sandbox(
    environments: object | list[object], api: FakeAgentEnvApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run ``_create_sandbox()``, the method that Harbor's ``start`` calls, of each of ``environments`` (one
    environment, or a list), in order, against ``api``, which ``E2B_API_URL`` names on a free local port."""

    async def run() -> None:
        async with serving(api) as templates:
            monkeypatch.setenv("E2B_API_URL", templates.api_url)
            monkeypatch.setenv("E2B_API_KEY", templates.api_key)
            for environment in environments if isinstance(environments, list) else [environments]:
                await environment._create_sandbox()

    asyncio.run(run())


def no_sdk_create(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for the E2B SDK's create call that fails the test: on AgentENV, the trial sends its own."""
    e2b = pytest.importorskip("e2b")

    async def create(**options: object) -> object:
        raise AssertionError("the E2B SDK creates no sandbox on AgentENV")

    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))


def stopped_clock(monkeypatch: pytest.MonkeyPatch, environment: object) -> list[float]:
    """A clock of the trial module and of ``reef.execution.sandbox.agentenv.images`` that moves only when the trial
    sleeps, from 1000 s, when ``environment`` started. Return the clock's time, as its only item."""
    from reef.execution.sandbox.agentenv import images as agentenv_images
    from reef.execution.sandbox.agentenv import trial as agentenv_trial
    from reef.execution.sandbox.e2b import trial as reef_trial

    clock = [1000.0]

    async def sleep(seconds: float) -> None:
        clock[0] += seconds

    monotonic = SimpleNamespace(monotonic=lambda: clock[0])
    # The AgentENV class and its base read the clock, each in its own module.
    for module in (reef_trial, agentenv_trial):
        monkeypatch.setattr(module, "time", monotonic)
    monkeypatch.setattr(agentenv_images, "time", monotonic)
    monkeypatch.setattr(reef_trial, "asyncio", SimpleNamespace(sleep=sleep))
    environment.started_at = clock[0]
    return clock


def cold_stand_ins(
    monkeypatch: pytest.MonkeyPatch, ready_codes: list[int]
) -> tuple[list[tuple[object, ...]], ColdGuest]:
    """Stand-ins for a cold start's connect, which gives a ``ColdGuest`` with ``ready_codes``, and for every build,
    which fails the test. Return the steps of the start, in order, and the guest. The ready command runs again at
    once after a failure."""
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox import e2b as reef_e2b
    from reef.execution.sandbox.agentenv import images as agentenv_images

    steps: list[tuple[object, ...]] = []
    guest = ColdGuest(steps, ready_codes)

    async def connect(sandbox_id: str, timeout: int) -> ColdGuest:
        steps.append(("connect", sandbox_id, timeout))
        return guest

    async def no_build(*arguments: object, **options: object) -> None:
        raise AssertionError("a prepared image is never built")

    monkeypatch.setattr(e2b.AsyncSandbox, "connect", staticmethod(connect))
    monkeypatch.setattr(reef_e2b, "ensure_aenv_template", no_build)
    monkeypatch.setattr(e2b.AsyncTemplate, "build", staticmethod(no_build))
    monkeypatch.setattr(agentenv_images, "READY_POLL_SECONDS", 0.0)
    return steps, guest


@pytest.mark.unit
def test_a_prepared_image_starts_from_its_ready_template_with_the_body_of_the_sdks_create_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = prepared_environment(tmp_path, [prepared_image(start="/usr/local/bin/serve", ready="true")])
    # The same trial elsewhere than on AgentENV: the E2B SDK itself sends its create call to the stand-in.
    plain = harbor_e2b_environments(tmp_path / "plain")["reef"]
    steps, guest = cold_stand_ins(monkeypatch, [])
    api = FakeAgentEnvApi(statuses={"template-1": "ready"})
    created_sandbox([environment, plain], api, monkeypatch)
    # The create call of the trial's own template, from the verified template and not from the task's alias, has the
    # body that the SDK sends. Its snapshot already ran the start command, so nothing runs again, and no cold start
    # follows.
    managed, sdk = api.template_bodies
    # v1 accepts an explicit secure flag. v2 enforces secure access and omits it.
    # Both wire formats default allowPublicTraffic to true when the option is omitted.
    sdk.setdefault("secure", True)
    for body in (managed, sdk):
        body["network"].setdefault("allowPublicTraffic", True)
    assert managed == {**sdk, "templateID": "template-1"} and sdk["templateID"] == plain._template_name
    assert environment._sandbox is guest and steps == [("connect", "sandbox-1", environment._sandbox_timeout)]
    # Only the trial's own call asks AgentENV to hold it for capacity.
    assert api.waits[0] is not None and api.waits[0].startswith("wait=") and api.waits[1] is None
    assert api.cold_bodies == []


@pytest.mark.unit
def test_a_launch_can_use_the_time_left_after_template_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = prepared_environment(tmp_path, [prepared_image(template_id="template-1")])
    cold_stand_ins(monkeypatch, [])
    clock = stopped_clock(monkeypatch, environment)
    clock[0] += 100  # 20 seconds remain of the 120-second start deadline.
    api = FakeAgentEnvApi(statuses={"template-1": "ready"})
    created_sandbox(environment, api, monkeypatch)
    assert api.waits == ["wait=6"]  # 16 seconds for creation, including 10 for the reply.
    assert len(api.template_bodies) == 1


@pytest.mark.unit
def test_on_agentenv_an_ordinary_template_start_waits_for_capacity_in_agentenvs_create_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2b = pytest.importorskip("e2b")
    elsewhere = harbor_e2b_environments(tmp_path / "elsewhere")["reef"]
    monkeypatch.setenv("REEF_E2B_DOCKERFILE_BUILD", "aenv")
    environment = harbor_e2b_environments(tmp_path / "agentenv")["reef"]
    steps, guest = cold_stand_ins(monkeypatch, [])
    no_sdk_create(monkeypatch)
    stopped_clock(monkeypatch, environment)
    api = FakeAgentEnvApi()
    created_sandbox(environment, api, monkeypatch)
    [body] = api.template_bodies
    assert body["templateID"] == environment._template_name
    # The call stays open for 80% of the start time limit of 120 s, and AgentENV holds it for capacity until 10 s
    # before. The sandbox keeps its own lifetime.
    assert api.waits == ["wait=86"] and body["timeout"] == environment._sandbox_timeout == 120 + 900 + 300 + 3600
    assert environment._sandbox is guest and steps == [("connect", "sandbox-1", environment._sandbox_timeout)]

    # Elsewhere than on AgentENV, the E2B SDK creates the sandbox as in Harbor's class, without the header.
    created: list[dict[str, object]] = []

    async def create(**options: object) -> object:
        created.append(options)
        return "sandbox"

    monkeypatch.setattr(e2b.AsyncSandbox, "create", staticmethod(create))
    created_sandbox(elsewhere, api, monkeypatch)
    assert elsewhere._sandbox == "sandbox" and len(created) == 1 and len(api.template_bodies) == 1
    assert "headers" not in created[0] and "request_timeout" not in created[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("template_id", "status", "answer"),
    [
        (None, None, None),
        ("template-1", None, None),
        ("template-1", "building", None),
        ("template-1", "error", None),
        # The read of the template's state allocates nothing, so a read without an answer starts the image cold.
        ("template-1", "slow", None),
        ("template-1", 429, None),
        ("template-1", 500, None),
        ("template-1", 503, None),
        ("template-1", "invalid-json", None),
        ("template-1", "missing-status", None),
        # AgentENV's answers that the worker has no snapshot of the template, which it gives before it allocates.
        ("template-1", "ready", (400, {"message": "template template-1 not found"})),
        ("template-1", "ready", (400, {"message": "worker error: template template-1 not found"})),
        ("template-1", "ready", (500, {"message": "worker error: snapshot 'template-1' is not ready"})),
    ],
    ids=[
        "no-template",
        "missing",
        "building",
        "failed",
        "stalled",
        "status-rate-limited",
        "status-error",
        "cache-unavailable",
        "unreadable-status",
        "missing-status-field",
        "not-found",
        "worker-not-found",
        "not-ready",
    ],
)
def test_a_prepared_image_starts_cold_when_its_template_cannot_start_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    template_id: str | None,
    status: str | int | None,
    answer: ColdAnswer | None,
) -> None:
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.agentenv import images as agentenv_images

    monkeypatch.setenv("REEF_E2B_DOCKERFILE_BUILD", "aenv")
    monkeypatch.setattr(agentenv_images, "TEMPLATE_STATUS_WAIT_SECONDS", 0.2)
    image = prepared_image(template_id=template_id, start="/usr/local/bin/serve --port 8080", ready="test -f /ready")
    environment = prepared_environment(tmp_path, [image])
    # The ready command fails once, as a server that is still starting, and then passes.
    steps, guest = cold_stand_ins(monkeypatch, [1])
    no_sdk_create(monkeypatch)
    api = FakeAgentEnvApi(
        statuses={} if status is None else {"template-1": status},
        # A template that is not ready is never started: its create would fail the test.
        template_answers=[answer or (418, {"message": "a template that is not ready is not started"})],
    )
    created_sandbox(environment, api, monkeypatch)
    # Only a ready template is started, once.
    assert [body["templateID"] for body in api.template_bodies] == ([] if answer is None else ["template-1"])

    # The cold start has the values of the template's create call, and the task's resources of a template build.
    assert api.cold_bodies == [
        {
            "image": TASK_IMAGE,
            "timeout": environment._sandbox_timeout,
            "autoPause": False,
            "secure": True,
            "allowInternetAccess": True,
            "network": {"allowOut": ["pypi.org"], "denyOut": [e2b.ALL_TRAFFIC]},
            "metadata": {"environment_name": "task", "session_id": "t__env"},
            "envVars": {"TASK_SETTING": "from-the-task", "TRIAL_SETTING": "from-the-trial"},
            "cpuCount": 2,
            "memoryMB": 4096,
        }
    ]
    # Then the image's start runs as AgentENV's template runner ran it: the start command keeps running, and the
    # start ends when the ready command passes. Neither command gets a user, a directory or a variable of the trial:
    # they run as the image's own user, in its directory, with its variables.
    start = {"cmd": "/usr/local/bin/serve --port 8080", "background": True, "timeout": 0}
    assert steps[:2] == [("connect", "sandbox-1", environment._sandbox_timeout), ("start", start)]
    ready_runs = steps[2:]
    assert [options["cmd"] for _, options in ready_runs] == ["test -f /ready"] * 2
    for _, options in ready_runs:
        # Each run ends within the task's start time limit of 120 s.
        assert set(options) == {"cmd", "timeout"} and 1 <= options["timeout"] <= 120
    assert guest.disconnected == 1 and environment._sandbox is guest and api.deleted == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("failure", "raised", "creates"),
    [
        # No worker has room: the rollout waits for capacity, and the image does not start cold elsewhere.
        ("busy", SandboxCapacityError, 1),
        # A 503 without AgentENV's refusal, an answer that did not come, or a gateway's page can still start the
        # template's sandbox, so no second sandbox starts, and the rollout does not wait for capacity.
        ("proxy-busy", SandboxCreateError, 1),
        ("timeout", SandboxCreateError, 1),
        ("gateway", SandboxCreateError, 1),
        ("bad-request", SandboxRequestError, 1),
        # The answer of another template, or an answer that AgentENV does not give for a missing snapshot, is no
        # sign that this template's snapshot is missing.
        ("other-template", SandboxRequestError, 1),
        ("not-found-404", SandboxCreateError, 1),
        ("other-500", SandboxCreateError, 1),
        ("unauthorized", SandboxCreateError, 1),
        ("status-unauthorized", aiohttp.ClientResponseError, 0),
        # A redirect of the read is not followed with the API key.
        ("status-redirect", aiohttp.ClientResponseError, 0),
    ],
)
def test_a_template_start_that_fails_otherwise_never_starts_the_image_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, raised: type[Exception], creates: int
) -> None:
    environment = prepared_environment(tmp_path, [prepared_image(start="/usr/local/bin/serve")])
    steps, _ = cold_stand_ins(monkeypatch, [])
    no_sdk_create(monkeypatch)
    answers: dict[str, ColdAnswer] = {
        "busy": CAPACITY_REFUSAL,
        "proxy-busy": (503, "<html>503 Service Temporarily Unavailable</html>"),
        "timeout": "slow",
        "gateway": (504, "<html>504 Gateway Time-out</html>"),
        "bad-request": (400, {"message": "the template needs 64 vCPUs"}),
        "other-template": (400, {"message": "template template-2 not found"}),
        "not-found-404": (404, {"message": "template template-1 not found"}),
        "other-500": (500, {"message": "worker error: disk full"}),
        "unauthorized": (401, {"message": "invalid API key"}),
    }
    if failure == "timeout":
        # The create waits for 80% of the start time limit: less than the second after which AgentENV answers.
        environment.task_env_config.build_timeout_sec = 1.0
    status = {"status-unauthorized": 401, "status-redirect": "redirect"}.get(failure, "ready")
    api = FakeAgentEnvApi(statuses={"template-1": status}, template_answers=[answers.get(failure, CAPACITY_REFUSAL)])
    with pytest.raises(raised):
        created_sandbox(environment, api, monkeypatch)
    assert len(api.template_bodies) == creates
    assert (steps, api.cold_bodies, api.deleted, api.followed) == ([], [], [], [])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("session", "answer", "raised", "creates"),
    [
        # The agent's environment does not ask again: its rollout goes back to the queue (EvaluationRolloutWorker).
        ("t__env", CAPACITY_REFUSAL, SandboxCapacityError, 1),
        ("t__env", (429, {"message": "too many requests"}), SandboxCapacityError, 1),
        # It never asks again after an answer that can leave a sandbox.
        ("t__verifier__tests", (503, "<html>503 Service Temporarily Unavailable</html>"), SandboxCreateError, 1),
        ("t__verifier__tests", (502, "<html>Bad Gateway</html>"), SandboxCreateError, 1),
        ("t__verifier__tests", (504, "<html>Gateway Time-out</html>"), SandboxCreateError, 1),
        ("t__verifier__tests", (401, {"message": "invalid API key"}), SandboxCreateError, 1),
        ("t__verifier__tests", (500, {"message": "image pull failed"}), SandboxCreateError, 1),
        ("t__verifier__tests", "drop", SandboxCreateError, 1),
    ],
    ids=[
        "agent-busy",
        "agent-rate",
        "proxy-busy",
        "bad-gateway",
        "gateway",
        "unauthorized",
        "service",
        "dropped",
    ],
)
@pytest.mark.parametrize("start", ["template", "cold"])
def test_agent_and_verifier_send_one_create_to_agentenv_unless_a_verifier_was_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: str,
    session: str,
    answer: ColdAnswer,
    raised: type[Exception],
    creates: int,
) -> None:
    from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS

    if start == "template":
        # An ordinary trial on AgentENV, without a prepared image.
        monkeypatch.setenv("REEF_E2B_DOCKERFILE_BUILD", "aenv")
        environment = harbor_e2b_environments(tmp_path)["reef"]
        api = FakeAgentEnvApi(template_answers=[answer])
    else:
        environment = prepared_environment(tmp_path, [prepared_image(template_id=None, start="/usr/local/bin/serve")])
        api = FakeAgentEnvApi([answer])
    environment.session_id = session
    steps, _ = cold_stand_ins(monkeypatch, [])
    no_sdk_create(monkeypatch)
    stopped_clock(monkeypatch, environment)
    with pytest.raises(raised) as failed:
        created_sandbox(environment, api, monkeypatch)
    assert api.waits == ["wait=86"]
    assert (len(api.template_bodies if start == "template" else api.cold_bodies), steps) == (creates, [])
    assert (type(failed.value).__name__ in SANDBOX_CAPACITY_ERRORS) == (raised is SandboxCapacityError)
    # The message becomes the queue item's error, which has no surrounding spaces.
    assert str(failed.value) == str(failed.value).strip()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("start", "refusals", "created", "pauses"),
    # A placed cold start would go on to its readiness wait, which the stopped clock never ends.
    [("template", 2, True, [15, 30]), ("template", 99, False, [15, 30]), ("cold", 99, False, [15, 30])],
    ids=["placed", "gives-up", "cold-gives-up"],
)
def test_on_agentenv_a_verifier_asks_again_after_a_capacity_refusal_within_its_start_time_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: str,
    refusals: int,
    created: bool,
    pauses: list[int],
) -> None:
    # A full fleet refuses at once with "no nodes available". The verifier asks again after 15 s, then 30 s, until 80%
    # of its start time limit (108 s here) has passed. The agent's environment does not wait (test above).
    from reef.execution.sandbox.e2b import trial as reef_trial

    answers: list[ColdAnswer] = [CAPACITY_REFUSAL] * refusals + [(201, TEMPLATE_SANDBOX)]
    if start == "template":
        monkeypatch.setenv("REEF_E2B_DOCKERFILE_BUILD", "aenv")
        environment = harbor_e2b_environments(tmp_path)["reef"]
        api = FakeAgentEnvApi(template_answers=answers)
    else:
        environment = prepared_environment(tmp_path, [prepared_image(template_id=None, start="/usr/local/bin/serve")])
        api = FakeAgentEnvApi([CAPACITY_REFUSAL])
    environment.session_id = "t__verifier__tests"
    cold_stand_ins(monkeypatch, [])
    no_sdk_create(monkeypatch)
    clock = stopped_clock(monkeypatch, environment)
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(reef_trial, "asyncio", SimpleNamespace(sleep=sleep))
    if created:
        created_sandbox(environment, api, monkeypatch)
    else:
        with pytest.raises(SandboxCapacityError):
            created_sandbox(environment, api, monkeypatch)
    assert slept == pauses
    assert len(api.template_bodies if start == "template" else api.cold_bodies) == len(pauses) + 1


@pytest.mark.unit
def test_a_cold_start_without_network_turns_the_internet_off_when_it_creates_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("e2b")
    environment = prepared_environment(tmp_path, [prepared_image(template_id=None)], network="none")
    cold_stand_ins(monkeypatch, [])
    api = FakeAgentEnvApi()
    created_sandbox(environment, api, monkeypatch)
    [body] = api.cold_bodies
    options = environment._sandbox_create_network_options()
    assert body["allowInternetAccess"] is False
    # Each network option of the template's create call, with AgentENV's names.
    network = None if options is None else {NETWORK_FIELDS[name]: value for name, value in options.items()}
    assert body.get("network") == network


@pytest.mark.unit
@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("connect", "did not start: the sandbox's agent did not answer"),
        # A ready command that runs for 50 s and fails: each run gets only what is left of the task's start time
        # limit of 120 s, and no run starts after it.
        ("start-time-limit", "was not ready in 120 s"),
        # With a start time limit of an hour, the wait ends at the template runner's 10 minutes.
        ("ready-limit", "was not ready in 600 s"),
        # The start command fails before the ready command passes, as the template runner refuses such a start.
        ("start-failed", "ended before the start was ready"),
        ("start-failed-with-ready", "ended before the start was ready"),
        ("cancelled", None),
    ],
)
def test_a_cold_start_that_fails_after_its_sandbox_exists_deletes_it_and_starts_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, message: str | None
) -> None:
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.agentenv import images as agentenv_images
    from reef.execution.sandbox.agentenv import trial as agentenv_trial
    from reef.execution.sandbox.e2b import trial as reef_trial

    image = prepared_image(template_id=None, start="/usr/local/bin/serve", ready="test -f /ready")
    environment = prepared_environment(tmp_path, [image])
    # A separate verifier waits for capacity, but no other failure makes it start a second sandbox.
    environment.session_id = "t__verifier__tests"
    steps, guest = cold_stand_ins(monkeypatch, [] if failure == "start-failed-with-ready" else [1] * 20)
    timeouts = {"start-time-limit": ([120, 70, 20], 50.0), "ready-limit": ([600, 350, 100], 250.0)}
    if failure in timeouts:
        guest.ready_seconds = timeouts[failure][1]
        # One clock for the trial's create deadline and the image's readiness, whatever the host's uptime.
        clock = SimpleNamespace(monotonic=lambda: guest.clock)
        for module in (reef_trial, agentenv_trial):
            monkeypatch.setattr(module, "time", clock)
        monkeypatch.setattr(agentenv_images, "time", clock)
        environment.started_at = guest.clock
        if failure == "ready-limit":
            environment.task_env_config.build_timeout_sec = 3600
    guest.start_code = 3 if failure.startswith("start-failed") else None
    guest.ready_hangs = failure == "cancelled"

    async def connect(sandbox_id: str, timeout: int) -> object:
        raise RuntimeError("the sandbox's agent did not answer")

    if failure == "connect":
        monkeypatch.setattr(e2b.AsyncSandbox, "connect", staticmethod(connect))
    api = FakeAgentEnvApi()

    async def cancelled() -> bool:
        async with serving(api) as templates:
            monkeypatch.setenv("E2B_API_URL", templates.api_url)
            monkeypatch.setenv("E2B_API_KEY", templates.api_key)
            start = asyncio.ensure_future(environment._create_sandbox())
            await guest.ready_started.wait()
            start.cancel()
            await asyncio.wait([start])
            return start.cancelled()

    if message is None:
        assert asyncio.run(cancelled())
    else:
        with pytest.raises(ColdSandboxError, match=message):
            created_sandbox(environment, api, monkeypatch)
    # Harbor's stop deletes only a sandbox that the environment holds, so the start deletes its own, once.
    assert api.deleted == ["sandbox-1"] and environment._sandbox is None and len(api.cold_bodies) == 1
    if failure in timeouts:
        assert [step[1]["timeout"] for step in steps if step[0] == "ready"] == timeouts[failure][0]
    if failure != "connect":
        assert guest.disconnected == 1


@pytest.mark.unit
@pytest.mark.parametrize("start_code", [None, 0])
def test_a_start_command_without_a_ready_command_is_ready_after_the_template_runners_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_code: int | None
) -> None:
    import time

    from reef.execution.sandbox.agentenv import images as agentenv_images

    environment = prepared_environment(tmp_path, [prepared_image(template_id=None, start="/usr/local/bin/serve")])
    steps, guest = cold_stand_ins(monkeypatch, [])
    # A start command that ends with 0 leaves no process of its own, and the start still counts as ready.
    guest.start_code = start_code
    monkeypatch.setattr(agentenv_images, "DEFAULT_READY_SECONDS", 0.2)
    monkeypatch.setattr(agentenv_images, "READY_POLL_SECONDS", 0.02)
    began = time.monotonic()
    created_sandbox(environment, FakeAgentEnvApi(), monkeypatch)
    # No ready command runs: the template runner waits a fixed time for such a start.
    assert time.monotonic() - began >= 0.2
    assert [name for name, *_ in steps] == ["connect", "start"] and guest.disconnected == 1


@pytest.mark.unit
@pytest.mark.parametrize("step", ["harbor", "systemd", "cancelled"])
def test_a_start_from_a_prepared_image_whose_later_step_fails_deletes_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    pytest.importorskip("e2b")
    from harbor.environments.base import ExecResult
    from harbor.environments.e2b import E2BEnvironment

    from reef.execution.sandbox import e2b as reef_e2b

    environment = prepared_environment(tmp_path, [prepared_image(template_id=None)])
    cold_stand_ins(monkeypatch, [])
    waiting = asyncio.Event()

    async def harbor_start(started: E2BEnvironment, force_build: bool) -> None:
        # Harbor's start creates the sandbox, then makes the trial's directories and uploads its files.
        await started._create_sandbox()
        if step == "harbor":
            raise RuntimeError("could not make the trial's directories")

    async def systemd_wait(started: E2BEnvironment, command: str, **options: object) -> ExecResult:
        waiting.set()
        if step == "cancelled":
            await asyncio.Event().wait()
        raise RuntimeError("the sandbox's agent did not answer")

    monkeypatch.setattr(E2BEnvironment, "start", harbor_start)
    monkeypatch.setattr(reef_e2b.KillOnTimeoutE2BEnvironment, "exec", systemd_wait)
    api = FakeAgentEnvApi()

    async def run() -> asyncio.Future[None]:
        async with serving(api) as templates:
            monkeypatch.setenv("E2B_API_URL", templates.api_url)
            monkeypatch.setenv("E2B_API_KEY", templates.api_key)
            start = asyncio.ensure_future(environment.start(force_build=False))
            if step == "cancelled":
                await waiting.wait()
                start.cancel()
            await asyncio.wait([start])
            return start

    start = asyncio.run(run())
    assert start.cancelled() if step == "cancelled" else isinstance(start.exception(), RuntimeError)
    assert api.deleted == ["sandbox-1"] and environment._sandbox is None
