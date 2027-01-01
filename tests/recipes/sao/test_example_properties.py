"""Weekly CEOBench snapshots and SAO rollout selection."""

import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from recipes.sao.examples.ceobench.harbor.environment import engine
from recipes.sao.examples.imo_answerbench.harness.finish import reply_trains
from recipes.sao.recipe.src.replies import ended_normally

pytestmark = pytest.mark.property


# Fixes: 911c4ccdb
@settings(max_examples=20, deadline=None)
@example(7, 1001, 1002)
@given(st.integers(0, 84), st.integers(1, 65535), st.integers(1, 65535))
def test_all_snapshot_commands_use_the_tool_account_for_each_completed_week(day, uid, gid):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        workspace = Path(root) / "agent_workspace"
        (workspace / ".git").mkdir(parents=True)
        user = SimpleNamespace(pw_uid=uid, pw_gid=gid, pw_dir=f"/home/user{uid}")
        lookup = Mock(return_value=user)
        run = Mock(return_value=SimpleNamespace(returncode=0, stdout=""))
        patch.setattr(engine, "pwd", SimpleNamespace(getpwnam=lookup))
        patch.setattr(engine, "subprocess", SimpleNamespace(run=run))
        patch.setattr(
            sys, "argv", ["engine.py", "commit", "--run-dir", root, "--day", str(day), "--tool-user", "tool"]
        )
        with redirect_stdout(StringIO()) as output:
            engine.main()
        assert json.loads(output.getvalue()) == {"committed_through_week": day // 7}
        lookup.assert_called_once_with("tool")
        assert [call.args[0][1] for call in run.call_args_list] == ["log", "add", "status", "commit"] * (day // 7)
        for call in run.call_args_list:
            assert call.kwargs["cwd"] == workspace
            assert (call.kwargs["user"], call.kwargs["group"], call.kwargs["extra_groups"]) == (uid, gid, [])
            assert call.kwargs["env"] == {"HOME": user.pw_dir, "PATH": os.defpath}
        run.reset_mock()
        run.return_value = SimpleNamespace(returncode=0, stdout="committed")
        engine.main()
        assert [entry.args[0][3] for entry in run.call_args_list] == [f"[week-{n}]" for n in range(1, day // 7 + 1)]


# Fixes: 09bbccd10
@given(
    st.lists(
        st.sampled_from((None, "stop", "tool_calls", "length", "abort", "content_filter", "error")),
        min_size=1,
        max_size=30,
    )
)
def test_chat_rollout_count_includes_only_replies_that_can_train(reasons):
    replies = [
        {"choices": [{"message": {"role": "assistant", "content": "42"}, "finish_reason": reason}]}
        for reason in reasons
    ]
    expected = [i for i, reason in enumerate(reasons) if reason in (None, "stop", "tool_calls")]
    for trains in (reply_trains, ended_normally):
        assert [i for i, reply in enumerate(replies) if trains(reply)] == expected
    # Engine interruptions must override even a normally finished reply.
    assert not any(ended_normally({**reply, "stream_delivery": {"complete": False}}) for reply in replies)


@pytest.mark.parametrize("status,body", [(400, {"error": "too long"}), (200, {"choices": []}), (200, None)])
def test_an_invalid_eval_answer_leaves_other_samples_scorable(monkeypatch, status, body):
    import asyncio
    import io
    import json
    import runpy
    import sys
    from unittest.mock import AsyncMock, MagicMock

    monkeypatch.setattr(sys, "path", sys.path.copy())
    one = runpy.run_path(str(Path(__file__).parents[3] / "recipes/sao/examples/imo_answerbench/evaluate.py"))["one"]
    session = MagicMock()
    good = {"choices": [{"message": {"content": "\\boxed{1}"}}], "usage": None}
    replies = []
    for code, payload in [(status, body), (200, good)]:
        response = MagicMock(
            status=code, json=AsyncMock(return_value=payload), text=AsyncMock(return_value=str(payload))
        )
        response.__aenter__.return_value = response
        replies.append(response)
    session.post.side_effect = replies
    args = SimpleNamespace(model="m", max_tokens=4, timeout_s=1, url="http://example.invalid", label="base")
    out = io.StringIO()

    async def run():
        semaphore, lock = asyncio.Semaphore(2), asyncio.Lock()
        problem = {"problem": "?", "problem_idx": 1, "gold": "1"}
        await asyncio.gather(*(one(session, semaphore, args, problem, i, out, lock) for i in range(2)))

    asyncio.run(run())
    rows = {row["run"]: row for row in map(json.loads, out.getvalue().splitlines())}
    assert "error" in rows[0] and rows[1]["score"] == 1
    if status >= 400:
        assert str(status) in rows[0]["error"] and "too long" in rows[0]["error"]
