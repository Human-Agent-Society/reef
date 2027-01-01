"""Replay the last version before #2293 dropped AgentENV. All calls stop at the provider boundary."""

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import aiohttp
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import source

REVISION = "69ced1f99783c1d2ab3d9f6ea469035654e37acf"


@pytest.fixture(scope="module")
def agentenv():
    modules = {}
    for stem in ("build", "attempts", "compose"):
        name = f"reef.execution.sandbox.agentenv.{stem}"
        path = f"reef/execution/sandbox/agentenv/{stem}.py"
        module = ModuleType(name)
        modules[name] = module
        with patch.dict(sys.modules, modules):
            exec(compile(source(REVISION, path), path, "exec"), vars(module))
    return SimpleNamespace(**{name.rsplit(".", 1)[1]: module for name, module in modules.items()})


# Fixes: 344455ec4
@given(
    st.dictionaries(st.from_regex(r"X[A-Z]{1,4}", fullmatch=True), st.text(" =abc", max_size=8), max_size=6),
    st.integers(1, 128),
    st.integers(1, 65536),
)
def test_interpolation_is_explicit_and_each_assignment_is_a_single_argument(agentenv, variables, cpus, memory):
    sandbox = agentenv.compose.ComposeSandbox({}, cpus, memory, 3600, 20)
    host = {**variables, "OTHER": "unlisted", "CPUS": "42", "REEF_E2B_COMPOSE_VARIABLES": ", ".join(variables)}
    arguments = sandbox.arguments(sandbox.interpolation(host))
    expected = {k: v for k, v in variables.items() if v}
    expected.update(CPUS=str(cpus), MEMORY=f"{memory}M")
    pairs = [arguments[i + 1] for i, flag in enumerate(arguments) if flag == "--env"]
    assert pairs == [f"{k}={v}" for k, v in expected.items()]


# Fixes: 1199b2c37
@given(st.one_of(st.just("root"), st.none(), st.integers(0, 65535), st.text("abcr", min_size=1, max_size=12)))
def test_only_the_root_name_is_replaced_by_its_uid(agentenv, user):
    module = agentenv.compose
    with patch.object(module.DinDComposeOps, "exec", AsyncMock()) as run:
        asyncio.run(module.AgentEnvComposeOps(None).exec("true", user=user, service="main"))
        assert run.await_args.kwargs["user"] == (0 if user == "root" else user)


# Fixes: 17f192697
@given(st.sampled_from(["", "aenv", "off", "other"]), st.text(" \t", max_size=4))
def test_compose_is_opt_in(agentenv, mode, space):
    select = agentenv.compose.compose_mode
    assert select({}) == "off"
    config = {"REEF_E2B_COMPOSE": space + mode + space}
    if mode == "other":
        with pytest.raises(ValueError):
            select(config)
    else:
        assert select(config) == (mode or "off")


# Fixes: 5b4c85d78, 0ecd5bef9, cfb8a8643
@given(st.sampled_from([400, 409, 429, 500, 501, 502, 503, 504]), st.booleans(), st.integers(0, 5))
@example(429, False, 1)
@example(500, True, 0)
@example(500, False, 2)
def test_only_the_final_api_response_decides_whether_to_retry(agentenv, status, proxy, noise):
    build = agentenv.build
    response = aiohttp.ClientResponseError(
        None, (), status=status, headers={"Content-Type": "text/html; charset=utf-8" if proxy else "application/json"}
    )
    output = "Error: HTTP 429: busy\n" * noise + f"Error: HTTP {status}: " + ("<html>" if proxy else "task error")
    error = build.build_failure("alias", 1, output)
    transient = status in {429, 502, 503, 504} or (status == 500 and proxy)
    assert build.is_transient(response) == transient
    assert isinstance(error, build.TransientBuildError) == transient
    assert error.status == status


# Fixes: ad4c93c21
@given(st.sampled_from([None, "other", "ours"]), st.sampled_from(["waiting", "building", "ready", "error"]))
def test_cleanup_does_not_delete_another_builds_template(agentenv, created, state):
    build = agentenv.build
    templates = AsyncMock()
    templates.state.return_value = build.TemplateState("ours", state)
    asyncio.run(build.delete_orphan(templates, "alias", created))
    assert templates.delete.await_args_list == ([call("ours")] if created == "ours" and state == "waiting" else [])


# Fixes: db7eed824
@settings(max_examples=20, deadline=None)
@given(st.integers(10, 65), st.integers(0, 2))
def test_only_continuous_waiting_on_the_same_id_counts_toward_the_rebuild(agentenv, interval, switches):
    build = agentenv.build
    now = 0
    deleted = []

    async def advance(_):
        nonlocal now
        now += interval

    async def observe(_):
        return None if deleted else build.TemplateState(str(min(switches, now // interval)), "waiting")

    async def discard(template):
        deleted.append((template, now))

    templates = SimpleNamespace(state=observe, delete=discard)
    job = SimpleNamespace(alias="alias", timeout_seconds=1000, run=AsyncMock())
    clock = SimpleNamespace(get_running_loop=lambda: SimpleNamespace(time=lambda: now), sleep=advance)
    with patch.object(build, "asyncio", clock):
        asyncio.run(build.ensure_aenv_template(templates, job))
    assert deleted == [(str(switches), (switches + (180 + interval - 1) // interval) * interval)]
    job.run.assert_awaited_once_with(templates)
