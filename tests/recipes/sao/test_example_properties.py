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
