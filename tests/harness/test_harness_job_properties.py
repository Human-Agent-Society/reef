"""Harness job lifetimes, concurrent snapshots and request decisions without external workers."""

import asyncio
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPResponse
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.evaluation.policy import RolloutRequest
from reef.core.training_request import TrainingRequest
from reef.harness.gateway import AgentGateway
from reef.harness.harbor.rollouts import TaskRolloutRunner
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.methods.reefine import agent as reefine
from reef.train.harness_backend.methods.reefine.agent import AgentRun
from reef.train.harness_backend.methods.reefine.answer import request_prompt, review_answer
from reef.train.harness_backend.state import HarnessState
from tests.support.harness_jobs import (
    changed_rules,
    harness_backend,
    harness_component,
    harness_jobs,
    head_of,
    objects_of,
)

pytestmark = pytest.mark.unit


# Fixes: e6ddc44ca
@settings(max_examples=15, deadline=None)
@given(st.lists(st.sampled_from(["ok", "failed", "closed"]), min_size=1, max_size=8))
@example(["failed", "ok", "closed", "ok"])
def test_the_next_job_reuses_only_a_healthy_evaluation_pool(events):
    """Only a pool that could actually run again survives a new job with identical settings."""
    with TemporaryDirectory() as tmp:
        _, live = harness_jobs(Path(tmp), lambda workspace, services: None)
        with closing(harness_component(live)) as component:
            objects = objects_of(component)
            backend = component.backend_for("demo", "tools", objects)
            for event in events:
                pool = backend.evaluator.worker_pool
                if event == "failed":
                    pool.executor = Mock(failure=RuntimeError("worker stopped"))
                elif event == "closed":
                    pool.close()
                following = component.backend_for("demo", "tools", objects)
                assert (following is backend) == (event == "ok")
                assert pool.closed == (event != "ok")
                assert following.can_run()
                backend = following


# Fixes: c36c7d372
@settings(max_examples=20, deadline=None)
@given(st.integers(0, 8), st.integers(0, 8), st.integers(0, 8))
@example(6, 2, 2)
@example(6, 3, 2)
def test_only_distinct_requirements_use_the_eight_places_in_a_request(own, extra, repeated):
    """A proposal over the combined cap is skipped in full, before evaluation."""
    person = [{"kind": "env", "name": f"P{i}"} for i in range(own)]
    additions = [{"kind": "env", "name": f"A{i}"} for i in range(extra)]

    def propose(workspace, services):
        workspace.write_tree(workspace.tree().apply(TreePatch(changed_rules("updated rules\n"))))
        workspace.write_output(requires=(*person[: min(repeated, 8 - extra)], *additions))

    request = TrainingRequest("add a command", "s", "rel-0", "ask-1", requires=tuple(person))
    with TemporaryDirectory() as tmp:
        backend, _ = harness_backend(Path(tmp), propose)
        with closing(backend):
            data = JobData("demo:request:ask-1", (), request=request)
            result = backend.prepare_job(data, HarnessState().to_json(), 0, head=head_of(backend))
            if own + extra > 8:
                assert result.candidate is None
                assert result.metrics["skipped"] == f"the step requires {own + extra} items; at most 8"
            else:
                assert result.candidate is not None
                assert result.metrics["training_request"]["requires"] == [*person, *additions]
                backend.abort_job(result)


# Fixes: 597d76ddf
@settings(max_examples=25, deadline=None)
@given(st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=9), st.integers(0, 2), st.integers(1, 5))
@example(["a", "b", "a", "c", "b"], 2, 1)
def test_only_repeated_remote_tasks_share_a_build_and_its_retry(names, failures, concurrency):
    """No rollout can race its task's template or run after the final build error."""
    builds = Counter()
    counts = Counter(names)
    ready = set()

    async def build(path, **kwargs):
        builds[path.name] += 1
        await asyncio.sleep(0)
        if path.name == "a" and builds[path.name] <= failures:
            return "offline"
        ready.add(path.name)
        return ""

    async def run(path):
        assert counts[path.name] == 1 or path.name in ready
        return SimpleNamespace(name=path.name, error="")

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in counts:
            (root / name).mkdir()
            (root / name / "task.toml").write_text("")
        runner = TaskRolloutRunner(
            reef_url=None,
            model=None,
            scenario="demo",
            work_dir=root,
            environment="e2b",
            is_unrecorded=True,
            is_reporting=False,
            concurrency=concurrency,
            lab=SimpleNamespace(build_environment=build),
        )
        requests = [RolloutRequest(runner.harness, runner.policy_model, str(root / name)) for name in names]
        with patch.object(runner, "run_async", side_effect=run):
            results = asyncio.run(runner.run_rollouts_async(requests, asyncio.Semaphore(concurrency)))
    assert builds == {name: 1 + int(name == "a" and failures > 0) for name in counts if counts[name] > 1}
    assert [item.name for item in results] == names
    assert ["offline" in item.error for item in results] == [
        name == "a" and failures == 2 and counts[name] > 1 for name in names
    ]


# Fixes: 88d926842
@settings(max_examples=10, deadline=None)
@given(st.integers(2, 6), st.from_regex("[a-z]{2,12}", fullmatch=True))
def test_concurrent_agent_checks_each_read_the_tree_they_pulled(count, label):
    """Every download and its read must share one critical section over the replaceable directory."""
    start = Barrier(count)
    current = local()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        workspace = SimpleNamespace(root=root, harness=root / "harness")
        agent = SimpleNamespace(execution=SimpleNamespace(timeout_s=60, executor=Mock()))
        run = AgentRun(workspace, Mock(), HarnessTree({}), agent)
        workspace.harness.mkdir()

        def download(executor, directory, name):
            assert run.workspace_lock.locked()
            (directory / name / "rules.md").write_text(current.label)

        def snapshot(i):
            current.label = f"{label}-{i}"
            start.wait(timeout=10)
            tree, unread = run.snapshot()
            assert unread == []
            return tree.files["rules.md"]

        with (
            patch("reef.train.harness_backend.methods.reefine.agent.download_directory", download),
            ThreadPoolExecutor(count) as pool,
        ):
            assert list(pool.map(snapshot, range(count))) == [f"{label}-{i}" for i in range(count)]


# Fixes: 080c5bec7, aefeacaa2, 303627715
@settings(max_examples=18, deadline=None)
@given(st.from_regex("[a-z][a-z0-9]{1,14}", fullmatch=True), st.booleans())
def test_pi_command_design_and_review_require_native_discovery_and_observable_results(command, reviewed):
    """The reviewer receives the actual proposed command. A missing review has an explicit reason."""
    model = Mock()
    result = {"result": "complete", "delivers": True, "covered": [command], "uncovered": []}
    model.served.chat.side_effect = ["[]", json.dumps(result) if reviewed else "No review today"]
    request = TrainingRequest(f"Add /{command}", "s", "rel-0", "ask-1")
    prompt = request_prompt(HarnessTree({}), request, (), model)
    path = f"commands/{command}.md"
    patch = TreePatch({path: "Summarize this file."})
    review, reason = review_answer(model, request.text, "Use a prompt.", patch, ())
    review_prompt = model.served.chat.call_args.args[0][-1]["content"]
    for text in (prompt, review_prompt):
        assert request.text in text
        assert "pi.registerCommand" in text
        assert "autocomplete dropdown" in text
    assert path in review_prompt and "consequence it never measured" in review_prompt
    if reviewed:
        assert review == result and reason is None
    else:
        assert review is None and reason == "the review reply carried no result object"


# Fixes: 00ae77aff
@settings(max_examples=20, deadline=None)
@given(st.text(alphabet="abc 012", max_size=64))
@example("")
def test_gateway_tool_list_closes_the_connection_only_with_an_unread_body(body):
    """Exercise a single ordinary GET through the HTTP handler with in-memory streams."""
    gateway = AgentGateway(ModelBinding("http://model.invalid", "example"), Mock())
    request = f"GET /t/{gateway.token}/tools HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n{body}"
    connection = Mock()
    connection.makefile.return_value = io.BytesIO(request.encode())
    output = io.BytesIO()
    connection.sendall.side_effect = output.write
    try:
        gateway.handler_class()(connection, ("127.0.0.1", 6789), Mock())
    finally:
        gateway.stop()
    connection.makefile.return_value = io.BytesIO(output.getvalue())
    with HTTPResponse(connection) as response:
        response.begin()
        assert response.status == 200 and json.loads(response.read()) == {"tools": []}
        assert response.will_close == bool(body)


# Fixes: 878ad321f
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 65535), st.integers(0, 3), st.integers(1, 60))
def test_a_dropped_e2b_launch_stream_reattaches_to_the_same_process(pid, drops, duration):
    pytest.importorskip("e2b")
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from reef.execution.sandbox.e2b.commands import LAUNCH_RETRIES, wait_process

    sandbox, process = Mock(), Mock(pid=pid)
    process.wait.side_effect = [ConnectError(Code.UNAVAILABLE, "offline") for _ in range(drops)] + ["done"]
    sandbox.commands.connect.return_value = process
    with patch("reef.execution.sandbox.e2b.commands.time.monotonic", return_value=100):
        if drops > 2:
            with pytest.raises(ConnectError):
                wait_process(sandbox, process, 100 + duration, LAUNCH_RETRIES)
        else:
            assert wait_process(sandbox, process, 100 + duration, LAUNCH_RETRIES) == "done"
    assert process.disconnect.call_count == sandbox.commands.connect.call_count == min(drops, 2)
    for call in sandbox.commands.connect.call_args_list:
        assert call.args == (pid,) and call.kwargs["timeout"] == duration
    sandbox.commands.run.assert_not_called()


# Fixes: 99f4ee692, 878ad321f
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["length", "error", "aborted"]), st.integers(1, 9), st.integers(0, 4))
@example("length", 1, 1)
def test_an_unsuccessful_last_assistant_turn_explains_the_empty_proposal_despite_exit_zero(reason, revision, trailing):
    """An earlier assistant message and later tool messages cannot mask the final model error."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        workspace = Mock(root=root, scratch=root / "scratch", output=root / "output", harness=root / "harness")
        workspace.output.mkdir()
        workspace.traces.return_value = ()
        head = HarnessTree({"rules.md": "Run the checks."})
        workspace.tree.return_value = head
        request = TrainingRequest("Explain the result", "s", "base", f"r{revision}")
        services = Mock()
        services.models.served = ModelBinding("http://model.invalid", "demo")
        execution = Mock(timeout_s=60, binary="pi")
        execution.descriptor.name = "pi"
        agent = reefine.ReefineAgent(execution, 10.0)
        failure = f"interrupted turn {revision}"
        events = [
            {"message": {"role": "assistant", "stopReason": "stop"}},
            {"message": {"role": "assistant", "stopReason": reason, "errorMessage": failure}},
            *[{"message": {"role": "tool", "stopReason": "stop"}} for _ in range(trailing)],
        ]
        gateway = Mock(base_url="http://gateway.invalid", port=8888)
        with (
            patch.object(reefine, "ReefineGateway", return_value=gateway),
            patch.object(reefine, "launch_pi", return_value=(SimpleNamespace(exit_code=0), events)),
        ):
            answer = reefine.answer_with_agent(workspace, services, head, request, agent)
        assert not answer.patch.changes
        assert answer.notes["agent"]["exit_code"] == 0
        assert answer.notes["failure"].startswith("the agent's model response failed")
        if reason == "length":
            assert "token budget" in answer.notes["failure"] and "maxTokens" in answer.notes["failure"]
        else:
            assert failure in answer.notes["failure"]
        execution.executor.open_session.return_value.close.assert_called_once_with()
        gateway.stop.assert_called_once_with()
