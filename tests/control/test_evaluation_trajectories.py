"""Reading the kept model calls of an evaluation rollout as trajectories (``evaluation_trajectories``)."""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.evaluation_trajectories import (
    READ_CALLS,
    StoredCalls,
    attempt_trajectories,
    conversation_positions,
    iter_attempt_trajectories,
)
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.policy import PolicyModel
from reef.core.trajectory.atif import CONVERSATION_FIELDS
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.core.work.queue import WorkItem
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.record_items import evaluation_call_item
from reef.storage.sql.data.store import SQLiteDataStore


def chat_call(attempt: int, index: int, messages: list[dict[str, str]], reply: str, status: int = 200):
    """A kept chat call of rollout (2, 0) that sent ``messages`` and got ``reply``, or an error when not 200."""
    response = (
        {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}
        if status == 200
        else {"error": {"message": reply}}
    )
    summary = EvaluationCallSummary(
        2, 0, attempt, index, "/v1/chat/completions", status, 10.0 * attempt + index, 0.5, None, None,
        "stop" if status == 200 else None, 0,
    )  # fmt: skip
    return EvaluationCall(summary, {"model": "m", "messages": messages}, response)


@pytest.mark.unit
def test_the_calls_of_each_attempt_stitch_into_one_trajectory_and_the_scored_attempt_carries_the_reward() -> None:
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=3,
        result={"score": 0.75},
    )
    first = [{"role": "user", "content": "solve add"}]
    second = [*first, {"role": "assistant", "content": "ls"}, {"role": "user", "content": "a.txt"}]
    calls = [
        chat_call(1, 0, first, "ls"),
        chat_call(2, 0, first, "the engine stopped", status=502),
        chat_call(3, 0, first, "ls"),
        chat_call(3, 1, first, "the engine stopped", status=502),
        chat_call(3, 2, second, "cat a.txt"),
    ]
    earlier, scored = attempt_trajectories("s", "e1", item, calls)
    assert earlier["extra"]["reef"]["reward"] is None and scored["extra"]["reef"]["reward"] == 0.75
    assert scored["extra"]["reef"]["evaluation"] == {
        "evaluation_id": "e1",
        "task": "add",
        "task_index": 2,
        "repeat": 0,
        "attempt": 3,
        "caller": "agent",
        "conversation": 0,
        "scored": True,
    }
    # Attempt 2 has no 200 call, so it has no trajectory.
    assert (earlier["extra"]["reef"]["evaluation"]["attempt"], earlier["extra"]["reef"]["evaluation"]["scored"]) == (
        1,
        False,
    )
    records = scored["extra"]["reef"]["records"]
    assert [record["agent_record_id"] for record in records] == ["e1:2:0:3:0", "e1:2:0:3:2"]
    # The texts that the rollout added after the instruction are on the trajectories of the attempt that has the result.
    hinted = replace(item, result={"score": 0.75, "extra_instructions": ["Read the lock file."]})
    earlier_hinted, scored_hinted = attempt_trajectories("s", "e1", hinted, calls)
    assert scored_hinted["extra"]["reef"]["evaluation"]["extra_instructions"] == ["Read the lock file."]
    assert "extra_instructions" not in earlier_hinted["extra"]["reef"]["evaluation"]
    # Each record is the call's summary: its time and its settings, without the conversation that the steps hold.
    assert records[0]["created_at"] == 30.0
    assert not CONVERSATION_FIELDS & set(records[0]["payload"])
    # The second call repeats the first exchange, so the stitched steps hold each message once.
    assert [step["message"] for step in scored["steps"]] == ["solve add", "ls", "a.txt", "cat a.txt"]
    running = replace(item, state="running", ended_at=None, result=None, worker_id="w", lease_expires_at=9.0)
    assert [
        trajectory["extra"]["reef"]["reward"] for trajectory in attempt_trajectories("s", "e1", running, calls)
    ] == [
        None,
        None,
    ]


@pytest.mark.unit
@pytest.mark.parametrize(("score", "reward", "scored"), [("failed", None, False), (0.0, 0.0, True)])
def test_only_a_rollout_with_a_number_score_has_scored_trajectories(
    score: float | str, reward: float | None, scored: bool
) -> None:
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": score},
    )
    calls = [
        chat_call(1, 0, [{"role": "user", "content": "solve add"}], "ls"),
        chat_call(1, 1, [{"role": "user", "content": "summarize"}], "done"),
    ]
    trajectories = attempt_trajectories("s", "e1", item, calls)
    assert [
        (trajectory["extra"]["reef"]["reward"], trajectory["extra"]["reef"]["evaluation"]["scored"])
        for trajectory in trajectories
    ] == [(reward, scored), (reward, scored)]


class Messages(list):
    """A request's message list that a weak reference can follow."""


class CountedCalls(Sequence[EvaluationCall]):
    """Calls whose bodies are made each time they are asked for, as ``StoredCalls`` reads them, with the most
    request message lists that were alive at once: what a reader of a rollout keeps of its calls."""

    def __init__(self, calls: list[EvaluationCall]) -> None:
        self.calls, self.live, self.most = calls, 0, 0

    def __len__(self) -> int:
        return len(self.calls)

    def __getitem__(self, index):
        call = self.calls[index]
        messages = Messages(call.request["messages"])
        self.live += 1
        self.most = max(self.most, self.live)
        weakref.finalize(messages, self.release)
        return replace(call, request={**call.request, "messages": messages})

    def release(self) -> None:
        self.live -= 1


@pytest.mark.unit
def test_an_attempt_is_stitched_with_one_call_at_a_time_and_can_leave_out_the_raw_bodies() -> None:
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": 1.0},
    )
    # Each call sends the whole conversation again, as an agent does.
    messages: list[dict[str, str]] = [{"role": "user", "content": "solve add"}]
    calls = []
    for index in range(50):
        calls.append(chat_call(1, index, list(messages), f"step {index}"))
        messages += [{"role": "assistant", "content": f"step {index}"}, {"role": "user", "content": f"out {index}"}]
    counted = CountedCalls(calls)
    (lean,) = attempt_trajectories("s", "e1", item, counted, include_records=False)
    # A few calls at once (the one read now and the one before it, in each loop), not one per call: 50 before.
    assert counted.most <= 4, counted.most
    (full,) = attempt_trajectories("s", "e1", item, calls)
    assert lean["steps"] == full["steps"] and len(full["extra"]["reef"]["records"]) == 50
    assert "records" not in lean["extra"]["reef"] and lean["extra"]["reef"]["reward"] == 1.0


class CountedReads(SQLiteDataStore):
    """A memory data store that counts its reads of items: ``read`` is one ``read_many``."""

    reads = 0

    def read_many(self, owner, item_ids, *, content=True):
        self.reads += 1
        return super().read_many(owner, item_ids, content=content)


@pytest.mark.unit
def test_stored_calls_are_read_in_batches_and_stitched_like_calls_in_memory() -> None:
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE, rollout.item_id(), "s", EVALUATION_ROLLOUT_KIND, rollout.to_json(),
        state="finished", started_at=1.0, ended_at=2.0, attempt_count=1, result={"score": 1.0},
    )  # fmt: skip
    # Two roles take turns for 20 calls each, so the second read adds the calls of both conversations at once.
    roles = {name: [{"role": "system", "content": f"You are {name}."}] for name in ("Ann", "Ben")}
    calls = []
    for index in range(40):
        name = ("Ann", "Ben")[index % 2]
        calls.append(chat_call(1, index, list(roles[name]), f"{name} {index}"))
        roles[name] += [{"role": "assistant", "content": f"{name} {index}"}, {"role": "user", "content": "go on"}]
    store = CountedReads(None, LocalTaskFileStore())
    stored = store.create("o", [evaluation_call_item("s", "a1", "e1", call) for call in calls])
    store.reads = 0
    read = attempt_trajectories("s", "e1", item, StoredCalls(store, "o", stored), include_records=False)
    # The stored links give the conversations, so the 40 calls are read once, 16 calls a read.
    assert store.reads == math.ceil(40 / READ_CALLS)
    in_memory = attempt_trajectories("s", "e1", item, calls, include_records=False)
    assert [trajectory["steps"] for trajectory in read] == [trajectory["steps"] for trajectory in in_memory]
    # Each role: its system message, 20 replies and the 19 turns between them.
    assert [len(trajectory["steps"]) for trajectory in read] == [40, 40]


def store_calls(calls: list[EvaluationCall]) -> StoredCalls:
    """``calls`` in a new store, which links each call when it keeps it, as a rollout writes them."""
    store = CountedReads(None, LocalTaskFileStore())
    items = (store.create("o", [evaluation_call_item("s", "a1", "e1", call)])[0] for call in calls)
    return StoredCalls(store, "o", tuple(items))


@pytest.mark.unit
def test_stored_links_give_the_conversations_of_the_bodies_and_one_conversation_reads_only_its_calls() -> None:
    rollout = EvaluationRollout("s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {}, "docker", {})
    item = WorkItem(
        EVALUATIONS_QUEUE, rollout.item_id(), "s", EVALUATION_ROLLOUT_KIND, rollout.to_json(),
        state="finished", started_at=1.0, ended_at=2.0, attempt_count=2, result={"score": 0.5},
    )  # fmt: skip
    title = [{"role": "system", "content": "You are a title generator."}, {"role": "user", "content": "add"}]
    question = [{"role": "user", "content": "question"}]
    shared = [*question, {"role": "assistant", "content": "shared"}]
    left, right = ([*shared, {"role": "user", "content": side}] for side in ("left", "right"))
    left_again = [*left, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "more"}]
    calls = [
        chat_call(1, 0, question, "shared"),
        chat_call(2, 0, title, "Add"),
        chat_call(2, 1, question, "shared"),
        # A failed call and a replaced call are in no conversation. The store links the later calls to them.
        chat_call(2, 2, left, "the engine stopped", status=502),
        chat_call(2, 3, left, ""),
        chat_call(2, 4, left, "answer"),
        chat_call(2, 5, right, "other"),
        chat_call(2, 6, left_again, "done"),
    ]
    stored = store_calls(calls)
    store = stored.data
    assert conversation_positions("s", "e1", stored) == conversation_positions("s", "e1", calls)
    assert conversation_positions("s", "e1", stored) == {1: [[0]], 2: [[1], [6], [2, 5, 7]]}

    whole = attempt_trajectories("s", "e1", item, calls)
    for document in whole:
        evaluation = document["extra"]["reef"]["evaluation"]
        chosen = (evaluation["attempt"], evaluation["conversation"])
        store.reads = 0
        assert list(iter_attempt_trajectories("s", "e1", item, stored, chosen=chosen)) == [document]
        # A conversation of one call can be a title call: its call is read first, and the attempt's other single calls
        # only when it is one.
        reads = {(1, 0): 2, (2, 0): 3, (2, 1): 2, (2, 2): 1}
        assert store.reads == reads[chosen]
    for missing in ((2, 3), (3, 0)):
        assert list(iter_attempt_trajectories("s", "e1", item, stored, chosen=missing)) == []


@pytest.mark.unit
def test_a_declared_parent_and_failed_calls_give_the_same_conversations_with_and_without_stored_links() -> None:
    question = [{"role": "user", "content": "question"}]
    more = [*question, {"role": "assistant", "content": "same"}, {"role": "user", "content": "more"}]
    follow = chat_call(1, 2, more, "done")
    # Both first calls match the third. The newer one replaces the older one, unless the third names the older one.
    named = {**follow.request, "metadata": {"parent": evaluation_call_id("e1", 2, 0, 1, 0, "agent")}}
    for request, groups in ((follow.request, [[1, 2]]), (named, [[1], [0, 2]])):
        calls = [
            chat_call(1, 0, question, "same"),
            chat_call(1, 1, question, "same"),
            replace(follow, request=request),
        ]
        for source in (calls, store_calls(calls)):
            positions = conversation_positions("s", "e1", source)
            assert sorted(positions[1]) == sorted(groups)
    failed = store_calls([chat_call(1, 0, question, "the engine stopped", status=502)])
    assert conversation_positions("s", "e1", failed) == {}
    assert failed.data.reads == 0


@pytest.mark.unit
def test_a_call_after_a_failed_call_follows_the_retry_that_came_between_them() -> None:
    question = [{"role": "user", "content": "question"}]
    more = [*question, {"role": "assistant", "content": "same"}, {"role": "user", "content": "more"}]
    other = [{"role": "user", "content": "another session"}]
    first, stopped = chat_call(1, 0, question, "same"), chat_call(1, 1, more, "the engine stopped", status=502)
    # The store links the last call to the failed one, whose parent is the replaced first call.
    retried = [first, stopped, chat_call(1, 2, question, "same"), chat_call(1, 3, more, "done")]
    # The failed call has no parent: its shorter prefix came later.
    late = [replace(stopped, summary=replace(stopped.summary, index=0)), chat_call(1, 1, question, "same"), retried[3]]
    # A call of another session between them changes nothing, so no body is read.
    apart = [first, stopped, chat_call(1, 2, other, "hello"), chat_call(1, 3, more, "done")]
    # The failed call names a shorter parent than the best one, which the last call follows.
    longest = [*more, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "last"}]
    ids = [evaluation_call_id("e1", 2, 0, 1, index, "agent") for index in range(2)]
    short = chat_call(1, 2, longest, "the engine stopped", status=502)
    short = replace(short, request={**short.request, "metadata": {"parent": ids[0]}})
    named_short = [first, chat_call(1, 1, more, "answer"), short, chat_call(1, 3, longest, "done")]
    # The last call names the failed call, but replaces an answered call with the same request.
    again = chat_call(1, 3, more, "done")
    again = replace(again, request={**again.request, "metadata": {"parent": ids[1]}})
    named_failed = [first, stopped, chat_call(1, 2, more, "done"), again]
    for calls, groups, reads_bodies in (
        (retried, [[2, 3]], True),
        (late, [[1, 2]], True),
        (named_short, [[0, 1, 3]], True),
        # Both successful retries have the failed call's exact request. Their links alone prove this.
        (named_failed, [[0, 3]], False),
        (apart, [[0, 3], [2]], False),
    ):
        stored = store_calls(calls)
        assert conversation_positions("s", "e1", calls) == {1: groups}
        assert conversation_positions("s", "e1", stored) == {1: groups}
        assert (stored.data.reads > 0) == reads_bodies


# Fixes: 3a8850414, 1870d410c, 6f148178d
@pytest.mark.unit
@given(st.lists(st.booleans(), min_size=1, max_size=12), st.booleans(), st.floats(0, 1))
@example([True, False], False, 0.0)
@example([False, True, False], True, 1.0)
def test_interleaved_roles_replace_empty_replies_and_keep_only_earned_rewards(retries, title_has_tools, score):
    """Each role gets its own two-turn conversation. A title request with tools is a primary conversation too."""
    rollout = EvaluationRollout("s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {}, "docker", {})
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": score},
    )
    calls, prompts, kept = [], [], []
    for i in range(len(retries)):
        prompt = [{"role": "user", "content": f"task {i}"}]
        calls.append(chat_call(1, i, prompt, "first"))
        prompts.append([*prompt, {"role": "assistant", "content": "first"}, {"role": "user", "content": "next"}])
    title = chat_call(
        1, len(calls), [{"role": "user", "content": "Generate a title for this conversation: task"}], "heading"
    )
    if title_has_tools:
        tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
        title = replace(title, request={**title.request, "tools": [tool]})
    calls.append(title)
    for i, retry in enumerate(retries):
        if retry:
            calls.append(chat_call(1, len(calls), prompts[i], ""))
        kept.append(len(calls))
        calls.append(chat_call(1, len(calls), prompts[i], f"answer {i}"))
    counted = CountedCalls(calls)
    *documents, heading = iter_attempt_trajectories("s", "e1", item, counted)
    assert len(documents) == len(retries)
    assert counted.most <= 4
    for i, document in enumerate(documents):
        extra = document["extra"]["reef"]
        assert extra["reward"] == score and extra["evaluation"]["conversation"] == i
        assert [row["agent_record_id"] for row in extra["records"]] == [f"e1:2:0:1:{j}" for j in (i, kept[i])]
        assert [row["message"] for row in document["steps"]] == [f"task {i}", "first", "next", f"answer {i}"]
    info = heading["extra"]["reef"]
    assert info["evaluation"]["scored"] is title_has_tools
    assert info["reward"] == (score if title_has_tools else None)
    (selected,) = iter_attempt_trajectories("s", "e1", item, calls, chosen=(1, len(documents)))
    assert selected == heading


@pytest.mark.unit
def test_an_attempt_that_plays_two_roles_gives_one_trajectory_for_each_role_without_replaced_calls() -> None:
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": 0.5},
    )
    ann = [{"role": "system", "content": "You are Ann."}, {"role": "user", "content": "Start."}]
    ben = [{"role": "system", "content": "You are Ben."}, {"role": "user", "content": "Ann: Hello."}]
    ann_again = [*ann, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Ben: Hi."}]
    # The roles take turns. Ann's second call has an empty answer, and the agent asks again with the same messages.
    calls = [
        chat_call(1, 0, ann, "Hello."),
        chat_call(1, 1, ben, "Hi."),
        chat_call(1, 2, ann_again, ""),
        chat_call(1, 3, ann_again, "How are you?"),
    ]
    first, second = attempt_trajectories("s", "e1", item, calls)
    assert [step["message"] for step in first["steps"]] == [
        "You are Ann.",
        "Start.",
        "Hello.",
        "Ben: Hi.",
        "How are you?",
    ]
    assert [step["message"] for step in second["steps"]] == ["You are Ben.", "Ann: Hello.", "Hi."]
    assert [record["agent_record_id"] for record in first["extra"]["reef"]["records"]] == ["e1:2:0:1:0", "e1:2:0:1:3"]
    assert [trajectory["extra"]["reef"]["evaluation"]["conversation"] for trajectory in (first, second)] == [0, 1]
    assert first["extra"]["reef"]["reward"] == second["extra"]["reef"]["reward"] == 0.5


@pytest.mark.unit
def test_auxiliary_title_generation_gets_no_reward_while_toolless_subagents_keep_reward() -> None:
    """Single-turn auxiliary title-generation conversations without tools receive ``scored=False`` and no reward,
    while both tool-bearing conversations and required tool-less subagent conversations (such as a native ``writer``
    role) keep ``scored=True`` and the parent rollout's reward."""
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": 1.0},
    )
    tool_spec = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    title_call = chat_call(
        1,
        0,
        [
            {"role": "system", "content": "You are a title generator. You output ONLY a thread title."},
            {"role": "user", "content": "Generate a title for this conversation:\nsolve add"},
        ],
        "Solve add task",
    )
    title_user_only_base = chat_call(
        1,
        1,
        [{"role": "user", "content": "Generate a title for this conversation:\nwrite tests"}],
        "Write tests",
    )
    title_user_only = replace(title_user_only_base, request={**(title_user_only_base.request or {}), "tools": []})
    writer_subagent_base = chat_call(
        1,
        2,
        [
            {"role": "system", "content": "You are the writer. Return only the final number."},
            {"role": "user", "content": "verified: the count is 9592"},
        ],
        "9592",
    )
    writer_subagent = replace(writer_subagent_base, request={**(writer_subagent_base.request or {}), "tools": []})
    main_base = chat_call(1, 3, [{"role": "user", "content": "solve add"}], "running tests")
    main_call = replace(main_base, request={**(main_base.request or {}), "tools": tool_spec})

    title_traj, title_user_traj, writer_traj, main_traj = attempt_trajectories(
        "s", "e1", item, [title_call, title_user_only, writer_subagent, main_call]
    )
    assert title_traj["extra"]["reef"]["reward"] is None
    assert title_traj["extra"]["reef"]["evaluation"]["scored"] is False
    assert title_user_traj["extra"]["reef"]["reward"] is None
    assert title_user_traj["extra"]["reef"]["evaluation"]["scored"] is False
    assert writer_traj["extra"]["reef"]["reward"] == 1.0
    assert writer_traj["extra"]["reef"]["evaluation"]["scored"] is True
    assert main_traj["extra"]["reef"]["reward"] == 1.0
    assert main_traj["extra"]["reef"]["evaluation"]["scored"] is True


@pytest.mark.unit
def test_single_conversation_without_tools_still_carries_the_rollout_reward() -> None:
    """A text-only benchmark rollout without tool definitions keeps scored=True and the rollout reward."""
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, "coser", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": 0.8},
    )
    first = [{"role": "user", "content": "Act out the scene."}]
    second = [*first, {"role": "assistant", "content": "Line one."}, {"role": "user", "content": "Continue."}]
    calls = [chat_call(1, 0, first, "Line one."), chat_call(1, 1, second, "Line two.")]

    (trajectory,) = attempt_trajectories("s", "e1", item, calls)
    assert trajectory["extra"]["reef"]["reward"] == 0.8
    assert trajectory["extra"]["reef"]["evaluation"]["scored"] is True


@pytest.mark.unit
def test_streaming_releases_finished_conversations_and_preserves_shared_branches() -> None:
    rollout = EvaluationRollout("s", "e1", "a1", "weights", 2, "add", 0, PolicyModel("m"), {}, "docker", {})
    item = WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=1,
        result={"score": 0.5},
    )
    question = [{"role": "user", "content": "question"}]
    shared = [*question, {"role": "assistant", "content": "shared reply"}]
    calls = [
        chat_call(1, 0, question, "shared reply"),
        chat_call(1, 1, [*shared, {"role": "user", "content": "left"}], "answer left"),
        chat_call(1, 2, [*shared, {"role": "user", "content": "right"}], "answer right"),
        *(chat_call(1, i, [{"role": "user", "content": f"unrelated {i}"}], "answer") for i in range(3, 70)),
    ]
    counted = CountedCalls(calls)
    documents = iter_attempt_trajectories("s", "e1", item, counted)
    left, right = next(documents), next(documents)
    assert [s["message"] for s in left["steps"]] == ["question", "shared reply", "left", "answer left"]
    assert [s["message"] for s in right["steps"]] == ["question", "shared reply", "right", "answer right"]
    assert [r["agent_record_id"] for r in left["extra"]["reef"]["records"]] == ["e1:2:0:1:1"]
    assert [r["agent_record_id"] for r in right["extra"]["reef"]["records"]] == ["e1:2:0:1:0", "e1:2:0:1:2"]
    for ordinal, doc in enumerate(documents, start=2):
        assert doc["extra"]["reef"]["evaluation"]["conversation"] == ordinal
        assert doc["extra"]["reef"]["reward"] == 0.5
    assert counted.most <= 4


@pytest.mark.unit
@settings(deadline=None)
@given(st.booleans(), st.integers(min_value=2, max_value=5))
@example(False, 2)
def test_retries_declaring_a_failed_parent_obey_the_scoped_reply_policy(has_session, copies):
    question = [{"role": "user", "content": "question"}]
    first_id = evaluation_call_id("e1", 2, 0, 1, 0, "agent")
    metadata = {"tags": {"trajectory-scope": "worker"}}
    if has_session:
        metadata["session_key_sha256"] = "s"
    calls = []
    for index in range(copies + 1):
        call = chat_call(1, index, question, str(index), status=200 if index else 502)
        tags = {**metadata, "parent": first_id} if index else metadata
        calls.append(replace(call, request={**call.request, "metadata": tags}))

    expected = {1: [[copies]] if has_session else [[i] for i in range(1, copies + 1)]}
    stored = store_calls(calls)
    try:
        assert conversation_positions("s", "e1", calls) == expected
        assert conversation_positions("s", "e1", stored) == expected
        assert (stored.data.reads == 0) == has_session
        old = replace(
            stored,
            items=tuple(
                replace(
                    item, metadata={k: v for k, v in item.metadata.items() if k != "evaluation_requires_unique_reply"}
                )
                for item in stored.items
            ),
        )
        assert conversation_positions("s", "e1", old) == expected
        assert stored.data.reads > 0
    finally:
        stored.data.close()


@pytest.mark.unit
@pytest.mark.parametrize("old,new", [([], [1]), (False, 0), (True, 1), ({"x": False}, {"x": 0})])
def test_evaluation_policy_survives_metadata_copies(old, new):
    from reef.storage.data.metadata import patched_metadata

    key = "evaluation_requires_unique_reply"
    item = {"kind": "record", "origin": {"scenario": "s"}, "scenarios": {}, "evaluation_id": "e", key: old}
    for patch in ({}, {key: old}, {"score": 1}):
        assert patched_metadata(item, patch)[key] == old
    with pytest.raises(ValueError, match="reply policy"):
        patched_metadata(item, {key: new})


@pytest.mark.unit
@given(st.booleans(), st.lists(st.booleans(), min_size=1, max_size=6))
def test_evaluation_policy_distinguishes_nested_boolean_and_integer_leaves(flag, containers):
    from reef.storage.data.metadata import patched_metadata

    old, new = flag, int(flag)
    for mapping in containers:
        old, new = ({"value": old}, {"value": new}) if mapping else ([old], [new])
    key = "evaluation_requires_unique_reply"
    item = {"kind": "record", "origin": {"scenario": "s"}, "scenarios": {}, "evaluation_id": "e", key: old}
    assert patched_metadata(item, {key: old})[key] == old
    with pytest.raises(ValueError, match="reply policy"):
        patched_metadata(item, {key: new})
