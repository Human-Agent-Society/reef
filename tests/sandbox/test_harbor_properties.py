"""The same trial options and output must survive Harbor's CLI, SDK and asynchronous teardown."""

import asyncio
import json
import math
import os
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.harbor_cli import failure_output, harbor_command, harbor_environment
from reef.execution.sandbox.modal.executor import ModalSession
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.task_environment import environment_config
from tests.support.e2b_trials import VERIFIER_IMAGE, prepared_image


# Fixes: 630853196, 08e04ef6a, 724dfd089, 6f236ceb1
@settings(max_examples=35, deadline=None)
@given(
    st.integers(1, 100000),
    st.integers(1, 5000),
    st.integers(1, 5000),
    st.one_of(st.none(), st.integers(1, 5000)),
    st.one_of(st.none(), st.just(0), st.integers(1, 5000)),
    st.booleans(),
    st.integers(0, 3),
)
@example(30, 40, 100, None, 0, True, 0)
@example(85000, 50, 200, 60, None, True, 1)
def test_cloud_lifetime_adds_all_timed_phases_only_when_the_agent_has_a_limit(
    build, verify, setup, agent, override, compose, gpus
):
    with TemporaryDirectory() as directory:
        task = Path(directory)
        if compose:
            (task / "environment").mkdir()
            (task / "environment" / "docker-compose.yaml").touch()
        text = f"[environment]\nbuild_timeout_sec = {build}\ngpus = {gpus}\n[verifier]\ntimeout_sec = {verify}\n"
        if agent:
            text += f"[agent]\ntimeout_sec = {agent}\n"
        (task / "task.toml").write_text(text)
        limits = {"override_timeout_sec": override, "override_setup_timeout_sec": f"{setup}.25"}
        original = limits.copy()
        effective = override or agent
        for provider in ("modal", "e2b"):
            kwargs = environment_config(provider, task, limits).get("kwargs", {})
            if effective is None:
                assert kwargs.get("sandbox_timeout_secs") == (7200 if provider == "modal" else None)
            else:
                assert kwargs["sandbox_timeout_secs"] == min(86400, build + setup + effective + verify + 3601)
            assert ("modal_vm_runtime" in kwargs) == (provider == "modal" and compose and gpus == 0)
        assert limits == original


# Fixes: 79c99b93a, 690827f72, 92136f962
@settings(max_examples=15, deadline=None)
@given(
    st.booleans(), st.booleans(), st.text(alphabet="xyz= é", max_size=15), st.one_of(st.none(), st.integers(1, 10000))
)
def test_cli_and_sdk_e2b_trials_agree_on_every_prepared_image_and_option(has_task, has_verifier, suffix, limit):
    pytest.importorskip("e2b")
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.config import EnvironmentConfig

    with TemporaryDirectory() as directory:
        root = Path(directory)
        task = root / ("task-" + suffix)
        task.mkdir()
        (task / "task.toml").write_text(f"[agent]\ntimeout_sec = {limit}\n" if limit else "")
        images = []
        if has_task:
            images.append(prepared_image())
        if has_verifier:
            images.append(prepared_image("tests", VERIFIER_IMAGE))
        sdk = environment_config("e2b", task, prepared_images=images)
        cmd = harbor_command(
            "harbor", task, "oracle", root / "jobs", environment="e2b", task_images=TaskImages.of_task(task, images)
        )
        options = {}
        for i, argument in enumerate(cmd):
            if argument == "--ek":
                key, value = cmd[i + 1].split("=", 1)
                assert key not in options
                options[key] = value if key == "task_directory" else json.loads(value)
        assert cmd[cmd.index("-e") + 1] == sdk["import_path"]
        assert options == sdk.get("kwargs", {})
        if images:
            assert options["task_directory"] == str(task)
            assert options["prepared_images"] == [image.to_json() for image in images]
        EnvironmentFactory.validate_options(EnvironmentConfig.model_validate(sdk))


# Fixes: 7ad1761bd, 79c99b93a
@given(st.text(max_size=40), st.text(max_size=40))
@example("solver returned an error", "")
@example("   ", "process failed")
def test_failed_harbor_keeps_each_nonblank_stream_and_prioritizes_stderr(stdout, stderr):
    out = failure_output(stdout, "")
    err = failure_output("", stderr)
    assert out == ("stdout: " + stdout.strip() if stdout.strip() else "")
    assert err == stderr.strip()
    assert failure_output(stdout, stderr) == " | ".join(filter(None, [err, out]))
    # A complete 500-character suffix displaces everything that preceded it.
    suffix = "x" * 500
    assert failure_output(stdout + suffix, stderr + suffix) == suffix + " | stdout: " + suffix


# Fixes: 8c440d84e, 7ad1761bd
@given(st.one_of(st.none(), st.sampled_from(["", "0", "1", "true", "false"])), st.sampled_from(["0", "1", ""]))
def test_telemetry_is_opt_in_and_plain_tracebacks_are_child_local(telemetry, trace):
    env = {"TYPER_STANDARD_TRACEBACK": trace, "EXTRA": "present"}
    if telemetry is not None:
        env["HARBOR_TELEMETRY"] = telemetry
    with patch.dict(os.environ, env, clear=True):
        child = harbor_environment()
        assert child == {
            "TYPER_STANDARD_TRACEBACK": "1",
            "EXTRA": "present",
            "HARBOR_TELEMETRY": telemetry if telemetry is not None else "0",
        }
        assert dict(os.environ) == env


# Fixes: 4a93f41d8
@settings(max_examples=15, deadline=None)
@given(st.integers(1, 100000), st.integers(0, 123))
def test_a_modal_program_sees_end_of_input_and_keeps_its_exit_status(milliseconds, status):
    root = Path("/run")
    sandbox = Mock()
    process = sandbox.exec.return_value
    process.returncode = status
    session = ModalSession(sandbox)
    with patch.object(session, "push"), patch.object(session, "pull") as pull:
        result = session.launch(
            ["pi", "--print"], root=root, workspace=root / "workspace", env={}, timeout=milliseconds / 1000
        )
        assert result.exit_code == status
        pull.assert_called_once_with(root)
    command = shlex.split(sandbox.exec.call_args.args[-1])
    assert command[-2:] == ["<", "/dev/null"]
    assert int(command[2]) == math.ceil(milliseconds / 1000)


# Fixes: 3e459d166, e707d2b6a, 14a722ec9
@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(1, 5), min_size=2, max_size=4))
def test_success_callbacks_complete_once_before_each_new_loop_replaces_the_last(batch_sizes):
    with patch.dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True"):
        from reef.harness.harbor import event_loops

    completed = []

    async def record(index, count):
        await asyncio.sleep(0)
        completed.append((index, count))

    async def enqueue(index, size):
        for i in range(size):
            event_loops.logging_worker.GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(record(index, i))

    with (
        patch.object(event_loops.DockerEnvironment, "_image_build_locks", {}),
        patch.object(event_loops.logging_worker, "GLOBAL_LOGGING_WORKER", None),
    ):
        expected = []
        for index, size in enumerate(batch_sizes):
            event_loops.use_rollout_loops()
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(enqueue(index, size))
            finally:
                event_loops.end_rollout_loop(loop)
            expected.extend((index, i) for i in range(size))
            assert sorted(completed) == expected
            assert loop.is_closed()


@example(1, " ", 499)
@given(st.integers(1, 15), st.sampled_from([" ", "\n", "\t"]), st.integers(480, 499))
def test_truncation_never_leaves_a_partial_separator(prefix, space, size):
    message = "a" * prefix + space * (500 - size) + "b" * size
    assert failure_output(message, message) == "b" * size + " | stdout: " + "b" * size
