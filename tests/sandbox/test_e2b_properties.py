"""Exercise E2B's executor and Harbor's separate trial path with scripted provider replies and a virtual clock."""

import asyncio
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.e2b import executor, trial
from reef.execution.sandbox.process import SandboxCapacityError, SandboxCreateError, SandboxRequestError
from tests.support.e2b_trials import harbor_e2b_environments, prepared_image

e2b = pytest.importorskip("e2b")


class Clock:
    def __init__(self):
        self.now = 1000
        self.pauses = []

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.pauses.append(delay)
        self.now += delay

    async def asleep(self, delay):
        self.sleep(delay)


def refusal(code):
    return {
        429: e2b.RateLimitException("busy"),
        503: e2b.ServiceBusyException("busy"),
        "timeout": e2b.TimeoutException("late"),
        "drop": ConnectionError("lost reply"),
        "read": httpx.ReadTimeout("late"),
    }.get(code, e2b.SandboxException("refused", status_code=code))


# Fixes: 01cd5fe0f, 80c5d52ca, 6a3c4ee0b, a036fca44, 759312ca6
@settings(max_examples=35, deadline=None)
@given(
    st.lists(st.sampled_from([409, 429, 503, "timeout", "drop", "read"]), min_size=1, max_size=5),
    st.sampled_from([None, 0, 0.5, 30, 120]),
    st.integers(1, 100000),
)
@example(["timeout", 429, "drop", 503, 409], 120, 6000)
def test_each_open_has_one_create_key_and_keeps_its_own_timeout_on_every_retry(history, timeout, lifetime):
    from e2b.connection_config import REQUEST_TIMEOUT

    clock = Clock()
    sandbox = SimpleNamespace(connection_config=SimpleNamespace())
    provider = Mock()
    provider.create.side_effect = [*(refusal(code) for code in history), sandbox, sandbox]
    factory = executor.E2BExecutor(template="image", timeout_s=lifetime)
    with (
        patch.object(e2b, "Sandbox", provider),
        patch.object(executor, "time", clock),
        patch.object(executor, "random", SimpleNamespace(uniform=lambda low, high: high)),
        patch.object(executor.E2BExecutor, "sandbox_options", return_value={"request_timeout": timeout}),
        patch.object(executor.E2BExecutor, "new_session", return_value=Mock(answer_seconds=None)),
    ):
        factory.open()
        factory.open()

    calls = [c.kwargs for c in provider.create.call_args_list]
    assert len(calls) == len(history) + 2
    key = calls[0]["idempotency_key"]
    assert key and calls[-1]["idempotency_key"] != key
    for i, arguments in enumerate(calls[:-1]):
        assert arguments["idempotency_key"] == arguments["metadata"]["reef_create_key"] == key
        assert arguments["timeout"] == min(lifetime + 600, 3600)
        assert arguments["request_timeout"] == (timeout or 60 - sum(clock.pauses[:i]))
    assert sandbox.connection_config.request_timeout == (REQUEST_TIMEOUT if timeout is None else timeout or None)
    assert clock.pauses == [2**i for i in range(len(history))]
    provider.list.assert_not_called()


# Fixes: a036fca44, 6a3c4ee0b
@given(st.sampled_from([409, "drop", "timeout"]), st.sampled_from([400, 422, 429, 500, 503]), st.booleans())
def test_only_uncertain_creates_are_recovered_and_a_bad_request_always_ends_the_search(first, last, found):
    provider = Mock()
    provider.create.side_effect = [refusal(first), refusal(last)]
    provider.list.return_value.next_items.return_value = [SimpleNamespace(sandbox_id="old")] if found else []
    arguments = {"idempotency_key": "one", "metadata": {"reef_create_key": "one"}, "timeout": 600}
    with (
        patch.object(e2b, "Sandbox", provider),
        patch.object(executor, "time", Clock()),
        patch.object(executor, "random", SimpleNamespace(uniform=lambda low, high: high)),
        patch.object(executor, "CREATE_CAPACITY_WAIT_S", 2),
    ):
        if last == 400:
            with pytest.raises(SandboxRequestError):
                executor.create_sandbox(arguments, 12)
            provider.list.assert_not_called()
            return
        if found:
            assert executor.create_sandbox(arguments, 12) is provider.connect.return_value
            provider.connect.assert_called_once_with("old", timeout=600, request_timeout=12)
        else:
            with pytest.raises(SandboxCapacityError if last in {429, 503} else SandboxCreateError):
                executor.create_sandbox(arguments, 12)
            provider.connect.assert_not_called()
    assert provider.create.call_count == 2
    provider.list.assert_called_once()
    query = provider.list.call_args.kwargs["query"]
    assert query.metadata == {"reef_create_key": "one"}
    assert query.state == [e2b.SandboxState.RUNNING]


class RenewedSandbox:
    """A sandbox that ends 3600 s after the last renewal that it took. Each request takes the next of ``answers``: its
    seconds, and whether the connection held. Later ones succeed at once."""

    def __init__(self, clock, answers, gone_at):
        self.clock = clock
        self.answers = list(answers)
        self.gone_at = gone_at
        self.expires = clock.now + 3600
        self.asked = []

    def set_timeout(self, seconds):
        self.asked.append(self.clock.now)
        duration, held = self.answers.pop(0) if self.answers else (0, True)
        if self.clock.now >= min(self.gone_at, self.expires):
            raise e2b.SandboxNotFoundException("gone")
        if held:
            self.expires = self.clock.now + seconds
        self.clock.now += duration
        if not held:
            raise ConnectionError("lost")


# Fixes: 759312ca6
@pytest.mark.property
@given(
    st.lists(st.tuples(st.integers(0, 30), st.booleans()), max_size=60),
    st.integers(0, 20_000),
    st.none() | st.integers(0, 20_000),
)
@example([(0, False)], 7200, None)
@example([(0, True), (30, False), (30, False)], 20_000, None)
@example([(0, False)] * 60, 20_000, None)
@example([(30, False)] * 8, 3610, None)
def test_a_sandbox_lives_as_long_as_its_session_unless_no_renewal_gets_through(answers, length, gone_after):
    clock = Clock()
    start = clock.now
    sandbox = RenewedSandbox(clock, answers, start + (10**9 if gone_after is None else gone_after))
    keeper = executor.SandboxKeeper(sandbox)
    keeper.stopped = Mock()

    ended = []

    def wait(pause):
        clock.now += pause
        if clock.now >= start + length:
            ended.append(True)
        return bool(ended)

    keeper.stopped.wait.side_effect = wait
    with patch.object(executor, "time", clock):
        keeper.run()
    if ended:
        # The session ended first, and the sandbox was there until then.
        assert gone_after is not None or sandbox.expires >= start + length
    elif gone_after is None:
        # Each request of the whole margin failed.
        assert len([at for at in sandbox.asked if at >= sandbox.expires - 300]) >= 300 // (10 + 30)
        assert sandbox.expires - clock.now <= 10
    else:
        # A sandbox that is gone gets one request, and no more.
        assert len([at for at in sandbox.asked if at >= sandbox.gone_at]) <= 1


# Fixes: e7685c8c6, b03348665, f82192ee1, 989fa5c6f, af5516e09
@settings(max_examples=30, deadline=None)
@given(st.booleans(), st.integers(0, 95), st.lists(st.sampled_from([429, 503, 409, "read"]), min_size=1, max_size=7))
@example(True, 0, [409, 409, 429, 503, 409])
@example(False, 0, [503])
@example(True, 95, [409])
@example(True, 51, [429, 503, 503])
def test_verifiers_wait_for_capacity_but_agents_defer_and_both_reuse_the_original_key(verifier, elapsed, replies):
    clock = Clock()
    with TemporaryDirectory() as directory:
        env = harbor_e2b_environments(Path(directory))["reef"]
        env.session_id = "trial__verifier__tests" if verifier else "trial__env"
        env.started_at = clock.now - elapsed
        provider = Mock()
        provider.create = AsyncMock(side_effect=[*(refusal(code) for code in replies), "made"])
        provider.list.return_value.next_items = AsyncMock(return_value=[SimpleNamespace(sandbox_id="old")])
        provider.connect = AsyncMock(return_value="recovered")
        # The task grants 120 seconds to start. Only its first 96 are available to wait.
        left, pauses, conflicts, capacity = 96 - elapsed, [], 0, 0
        result = "made"
        for code in replies:
            if code == 409:
                delay = min(2**conflicts, 15)
                if delay >= left:
                    result = "recovered"
                    break
                conflicts += 1
            else:
                delay = min(15 * 2**capacity, 120)
                if not verifier or delay > left:
                    result = None
                    break
                capacity += 1
                conflicts = 0
            pauses.append(delay)
            left -= delay
        with (
            patch.object(e2b, "AsyncSandbox", provider),
            patch.object(trial, "time", clock),
            patch.object(trial, "asyncio", SimpleNamespace(sleep=clock.asleep)),
            patch.object(env._create_sandbox.retry, "sleep", AsyncMock()),
        ):
            if result is None:
                with pytest.raises(SandboxCapacityError):
                    asyncio.run(env._create_sandbox())
            else:
                asyncio.run(env._create_sandbox())
                assert env._sandbox == result
        assert clock.pauses == pauses
        assert provider.create.await_count == len(pauses) + 1
        for request in provider.create.await_args_list:
            assert request.kwargs["idempotency_key"] == trial.sandbox_create_key(env.session_id)
            assert request.kwargs["metadata"]["session_id"] == env.session_id
        if result == "recovered":
            assert provider.list.call_args.kwargs["query"].metadata == {"session_id": env.session_id}
            provider.connect.assert_awaited_once_with("old", timeout=env._sandbox_timeout_sec)
        else:
            provider.list.assert_not_called()


# Fixes: 1c0b03a5c, f14a92881
@settings(max_examples=12, deadline=None)
@given(st.booleans(), st.sampled_from(["cancel", "permanent", "temporary"]), st.text(max_size=12))
def test_only_transient_build_errors_permit_a_second_attempt(transient_first, outcome, message):
    errors = {
        "cancel": asyncio.CancelledError(message),
        "permanent": trial.TemplateNotPreparedError(message),
        "temporary": RuntimeError(message),
    }
    failure = errors[outcome]
    with TemporaryDirectory() as directory:
        env = harbor_e2b_environments(Path(directory))["reef"]
        env.create_template_once = AsyncMock(
            side_effect=([RuntimeError()] if transient_first else []) + [failure, None]
        )
        with patch.object(env._create_template.retry, "sleep", AsyncMock()):
            if transient_first or outcome != "temporary":
                with pytest.raises(type(failure)) as raised:
                    asyncio.run(env._create_template())
                assert raised.value is failure
            else:
                asyncio.run(env._create_template())
        assert env.create_template_once.await_count == (2 if transient_first or outcome == "temporary" else 1)


# Fixes: 92136f962, 7a026f291, f14a92881, 588b54726
@settings(max_examples=12, deadline=None)
@given(st.booleans(), st.booleans(), st.integers(0, 80))
def test_prepared_trials_skip_builds_keep_the_original_deadline_and_wait_for_boot(force, builds, elapsed):
    with TemporaryDirectory() as directory:
        env = harbor_e2b_environments(Path(directory))["reef"]
        env.prepared_image = prepared_image()
        env.builds_templates = builds
        env.started_at = 1000
        clock = Clock()
        clock.now += elapsed
        events = []

        async def start(image, deadline, create_deadline):
            events.append((image, deadline, create_deadline))
            env._sandbox = object()

        env.start_prepared = start
        env.build_template = AsyncMock()
        env.ensure_dirs = AsyncMock()
        env._upload_environment_dir_after_start = AsyncMock(side_effect=lambda: events.append("upload"))
        env.exec = AsyncMock(side_effect=lambda command, **kwargs: events.append(command))
        with patch.object(trial, "time", clock):
            asyncio.run(env.start_sandbox(force))
        env.build_template.assert_not_awaited()
        assert events == [(env.prepared_image, 1120, 1096), "upload", trial.SYSTEMD_TMP_CLEANUP_WAIT]


# Fixes: 5d453e72b
@given(st.text(min_size=1, max_size=60))
@example("task@12")
def test_template_aliases_are_stable_valid_names_and_preserve_already_valid_aliases(name):
    alias = trial.task_template_alias(name)
    assert re.fullmatch(r"[A-Za-z0-9_-]+", alias)
    assert trial.task_template_alias(alias) == alias
    if re.fullmatch(r"[A-Za-z0-9_-]+", name):
        assert alias == name
    else:
        assert alias != re.sub(r"[^A-Za-z0-9_-]", "-", name)


@settings(max_examples=12, deadline=None)
@example(2)
@given(st.integers(2, 300))
def test_verifier_rechecks_its_deadline_after_a_delayed_wakeup(late):
    clock = Clock()

    async def oversleep(delay):
        clock.sleep(delay)
        clock.now += late

    create = AsyncMock(side_effect=[SandboxCapacityError("busy"), None])
    env = SimpleNamespace(
        session_id="job__verifier__tests",
        started_at=clock.now,
        task_env_config=SimpleNamespace(build_timeout_sec=20),
        create_sandbox_once=create,
    )
    with (
        patch.object(trial, "time", clock),
        patch.object(trial, "asyncio", SimpleNamespace(sleep=oversleep)),
        pytest.raises(SandboxCapacityError, match="busy"),
    ):
        asyncio.run(trial.E2BTrialEnvironment.create_sandbox_with_capacity_wait(env))
    assert clock.pauses == [15]
    assert create.await_count == 1
