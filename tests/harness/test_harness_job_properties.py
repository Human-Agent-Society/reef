"""Harness job lifetimes, concurrent snapshots and request decisions without external workers."""

import asyncio
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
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


# Fixes: e6ddc44ca
@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.sampled_from(["ok", "failed", "closed"]), min_size=1, max_size=8))
@example(["failed", "ok", "closed", "ok"])
def test_job_sequence_replaces_each_failed_pool_once_and_closes_all_resources_on_shutdown(events):
    with TemporaryDirectory() as tmp:
        _, live = harness_jobs(Path(tmp), lambda workspace, services: None)
        with closing(harness_component(live)) as component:
            objects = objects_of(component)
            backend = component.backend_for("demo", "tools", objects)
            pools = [backend.evaluator.worker_pool]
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
                if event != "ok":
                    pools.append(backend.evaluator.worker_pool)
                assert len({id(worker) for worker in pools}) == len(pools)
                assert all(worker.closed for worker in pools[:-1])
                assert not pools[-1].closed
        assert all(worker.closed for worker in pools)


# Fixes: c36c7d372
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(0, 8), st.integers(0, 8), st.integers(0, 8))
@example(6, 2, 2)
@example(6, 3, 2)
def test_skipping_or_aborting_a_proposal_releases_its_requirements_for_the_next_job(own, extra, repeated):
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
            additions.clear()
            retry = backend.prepare_job(data, HarnessState().to_json(), 1, head=head_of(backend))
            assert retry.candidate is not None
            assert retry.metrics["training_request"]["requires"] == person
            backend.abort_job(retry)


# Fixes: 597d76ddf
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=9), st.integers(0, 2), st.integers(1, 5))
@example(["a", "b", "a", "c", "b"], 2, 1)
def test_concurrent_rollouts_share_builds_only_for_the_current_batch_and_never_run_failed_tasks(
    names, failures, concurrency
):
    executed = Counter()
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
        executed[path.name] += 1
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
        with patch.object(runner, "run_async", side_effect=run):
            for batch in (names, list(reversed(names)) * 2):
                counts = Counter(batch)
                executed.clear()
                builds.clear()
                ready.clear()
                requests = [RolloutRequest(runner.harness, runner.policy_model, str(root / name)) for name in batch]
                results = asyncio.run(runner.run_rollouts_async(requests, asyncio.Semaphore(concurrency)))
                assert builds == {name: 1 + int(name == "a" and failures > 0) for name in counts if counts[name] > 1}
                failed = failures == 2 and counts["a"] > 1
                assert [item.name for item in results] == batch
                assert ["offline" in item.error for item in results] == [name == "a" and failed for name in batch]
                assert executed == counts - Counter(a=counts["a"] if failed else 0)
                failures = 0


# Fixes: 88d926842
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(2, 6), st.from_regex("[a-z]{2,12}", fullmatch=True))
def test_concurrent_snapshots_keep_both_files_of_one_download_after_workspace_replacement(count, label):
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
            (directory / name / "commands").mkdir(exist_ok=True)
            (directory / name / "commands" / "demo.md").write_text(current.label + " command")

        def snapshot(i):
            current.label = f"{label}-{i}"
            start.wait(timeout=10)
            tree, unread = run.snapshot()
            assert unread == []
            return tree.files

        with (
            patch("reef.train.harness_backend.methods.reefine.agent.download_directory", download),
            ThreadPoolExecutor(count) as pool,
        ):
            snapshots = list(pool.map(snapshot, range(count)))
        (workspace.harness / "rules.md").write_text("replacement")
        assert snapshots == [
            {"rules.md": f"{label}-{i}", "commands/demo.md": f"{label}-{i} command"} for i in range(count)
        ]


# Fixes: 080c5bec7, aefeacaa2, 303627715
@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(st.from_regex("[a-z][a-z0-9]{1,14}", fullmatch=True))
def test_pi_command_review_can_retry_an_unparseable_reply_without_changing_the_proposal(command):
    model = Mock()
    result = {"result": "complete", "delivers": True, "covered": [command], "uncovered": []}
    model.served.chat.side_effect = ["[]", "No review today", json.dumps(result)]
    request = TrainingRequest(f"Add /{command}", "s", "rel-0", "ask-1")
    prompt = request_prompt(HarnessTree({}), request, (), model)
    path = f"commands/{command}.md"
    patch = TreePatch({path: "Summarize this file."})
    review, reason = review_answer(model, request.text, "Use a prompt.", patch, ())
    assert review is None and reason == "the review reply carried no result object"
    original = model.served.chat.call_args.args[0][-1]["content"]
    review, reason = review_answer(model, request.text, "Use a prompt.", patch, ())
    assert review == result and reason is None
    review_prompt = model.served.chat.call_args.args[0][-1]["content"]
    for text in (prompt, original, review_prompt):
        assert request.text in text
        assert "pi.registerCommand" in text
        assert "autocomplete dropdown" in text
    for text in (original, review_prompt):
        assert path in text and patch.changes[path] in text and "consequence it never measured" in text


# Fixes: 00ae77aff
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.text(alphabet="abc 012é", max_size=64))
@example("")
@example("é")
def test_loopback_tool_list_reuses_only_connections_without_an_unread_body(body):
    gateway = AgentGateway(ModelBinding("http://model.invalid", "example"), Mock())
    gateway.start()
    try:
        with closing(HTTPConnection("127.0.0.1", gateway.port, timeout=10)) as connection:
            path = f"/t/{gateway.token}/tools"
            connection.request("GET", path, body=body.encode())
            first = connection.sock
            with connection.getresponse() as response:
                assert response.status == 200 and json.loads(response.read()) == {"tools": []}
                assert response.will_close == bool(body)
            connection.request("GET", path)
            assert (connection.sock is first) == (not body)
            with connection.getresponse() as response:
                assert not response.will_close
                assert response.status == 200 and json.loads(response.read()) == {"tools": []}
    finally:
        gateway.stop()


# Fixes: 878ad321f
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 65535), st.integers(0, 3), st.integers(1, 60), st.integers(0, 9))
@example(42, 2, 10, 5)
@example(42, 3, 60, 0)
def test_reconnection_spends_only_remaining_time_and_never_relaunches_a_dropped_process(pid, drops, duration, elapsed):
    e2b = pytest.importorskip("e2b")
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from reef.execution.sandbox.e2b.commands import LAUNCH_RETRIES, wait_process

    now = 100
    streams = []
    sandbox = Mock()

    def connect(process_id, *, timeout):
        assert process_id == pid
        streams.append(Mock(pid=pid))
        streams[-1].wait.side_effect = wait
        return streams[-1]

    def wait():
        nonlocal now
        now += elapsed
        if len(streams) <= drops:
            raise ConnectError(Code.UNAVAILABLE, "offline")
        return "done"

    sandbox.commands.connect.side_effect = connect
    process = connect(pid, timeout=duration)
    expected = [duration - attempt * elapsed for attempt in range(1, min(drops, 2) + 1)]
    with patch(
        "reef.execution.sandbox.e2b.commands.time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None)
    ):

        def launch():
            return wait_process(sandbox, process, 100 + duration, LAUNCH_RETRIES)

        if expected and expected[-1] <= 0:
            with pytest.raises(e2b.TimeoutException):
                launch()
        elif drops > 2:
            with pytest.raises(ConnectError):
                launch()
        else:
            assert launch() == "done"
    assert [call.kwargs["timeout"] for call in sandbox.commands.connect.call_args_list] == [
        v for v in expected if v > 0
    ]
    assert [stream.disconnect.call_count for stream in streams] == [
        int(i < min(2, drops)) for i in range(len(streams))
    ]
    sandbox.commands.run.assert_not_called()


# Fixes: 99f4ee692, 878ad321f
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["length", "error", "aborted"]), st.integers(1, 9), st.integers(0, 4))
@example("length", 1, 1)
def test_latest_assistant_turn_controls_proposal_failure_and_a_successful_retry_clears_it(reason, revision, trailing):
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
            patch.object(reefine, "launch_pi", return_value=(SimpleNamespace(exit_code=0), events)) as launch,
        ):
            answer = reefine.answer_with_agent(workspace, services, head, request, agent)
            execution.executor.open_session.return_value.close.assert_called_once_with()
            gateway.stop.assert_called_once_with()
            events.append({"message": {"role": "assistant", "stopReason": "stop"}})
            workspace.scratch = root / "retry"
            with patch.object(AgentRun, "read", return_value=(head, [])):
                retry = reefine.answer_with_agent(workspace, services, head, request, agent)
            assert launch.call_count == 2
            assert retry.notes["failure"] == "the agent changed no file"
            assert "error" not in retry.notes["agent"]
        assert not answer.patch.changes
        assert answer.notes["agent"]["exit_code"] == 0
        assert answer.notes["failure"].startswith("the agent's model response failed")
        if reason == "length":
            assert "token budget" in answer.notes["failure"] and "maxTokens" in answer.notes["failure"]
        else:
            assert failure in answer.notes["failure"]
        assert execution.executor.open_session.return_value.close.call_count == gateway.stop.call_count == 2
