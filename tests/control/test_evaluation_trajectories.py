"""Reading the kept model calls of an evaluation rollout as trajectories (``reads.trajectories``)."""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from itertools import permutations

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.evaluations.reads.trajectories import (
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


def finished_rollout(*, attempts: int = 1, score: float = 1.0, task: str = "add") -> WorkItem:
    rollout = EvaluationRollout(
        "s", "e1", "a1", "weights", 2, task, 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )
    return WorkItem(
        EVALUATIONS_QUEUE,
        rollout.item_id(),
        "s",
        EVALUATION_ROLLOUT_KIND,
        rollout.to_json(),
        state="finished",
        started_at=1.0,
        ended_at=2.0,
        attempt_count=attempts,
        result={"score": score},
    )


@pytest.mark.property
@given(st.integers(3, 9), st.floats(0, 1))
@example(3, 0.75)
def test_failed_attempts_leave_rewards_and_extra_instructions_only_on_the_final_success(last, score):
    item = finished_rollout(attempts=last, score=score)
    first = [{"role": "user", "content": "solve add"}]
    second = [*first, {"role": "assistant", "content": "ls"}, {"role": "user", "content": "a.txt"}]
    calls = [
        chat_call(1, 0, first, "ls"),
        *(chat_call(i, 0, first, "the engine stopped", status=502) for i in range(2, last)),
        chat_call(last, 0, first, "ls"),
        chat_call(last, 1, first, "the engine stopped", status=502),
        chat_call(last, 2, second, "cat a.txt"),
    ]
    earlier, scored = attempt_trajectories("s", "e1", item, calls)
    assert earlier["extra"]["reef"]["reward"] is None and scored["extra"]["reef"]["reward"] == score
    assert scored["extra"]["reef"]["evaluation"] == {
        "evaluation_id": "e1",
        "task": "add",
        "task_index": 2,
        "repeat": 0,
        "attempt": last,
        "caller": "agent",
        "conversation": 0,
        "scored": True,
    }

    assert (earlier["extra"]["reef"]["evaluation"]["attempt"], earlier["extra"]["reef"]["evaluation"]["scored"]) == (
        1,
        False,
    )
    records = scored["extra"]["reef"]["records"]
    assert [record["agent_record_id"] for record in records] == [f"e1:2:0:{last}:0", f"e1:2:0:{last}:2"]
    # The texts that the rollout added after the instruction are on the trajectories of the attempt that has the result.
    hinted = replace(item, result={"score": score, "extra_instructions": ["Read the lock file."]})
    earlier_hinted, scored_hinted = attempt_trajectories("s", "e1", hinted, calls)
    assert scored_hinted["extra"]["reef"]["evaluation"]["extra_instructions"] == ["Read the lock file."]
    assert "extra_instructions" not in earlier_hinted["extra"]["reef"]["evaluation"]
    # Each record is the call's summary: its time and its settings, without the conversation that the steps hold.
    assert records[0]["created_at"] == 10 * last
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


class CountedReads(SQLiteDataStore):
    """A memory data store that counts its reads of items: ``read`` is one ``read_many``."""

    reads = 0

    def read_many(self, owner, item_ids, *, content=True):
        self.reads += 1
        return super().read_many(owner, item_ids, content=content)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 3), st.integers(3, 20))
@example(1, 50)
@example(2, 20)
@example(3, 6)
def test_stitched_turns_preserve_order_with_bounded_bodies_and_batched_sql_reads(roles, turns):
    item = finished_rollout()
    prompts = [[{"role": "system", "content": f"role {i}"}] for i in range(roles)]
    calls = []
    for index in range(roles * turns):
        prompt = prompts[index % roles]
        calls.append(chat_call(1, index, prompt.copy(), f"reply {index}"))
        prompt.extend([{"role": "assistant", "content": f"reply {index}"}, {"role": "user", "content": "continue"}])
    counted = CountedCalls(calls)
    lean = attempt_trajectories("s", "e1", item, counted, include_records=False)
    assert counted.most <= 4
    full = attempt_trajectories("s", "e1", item, calls)
    with closing(CountedReads(None, LocalTaskFileStore())) as store:
        stored = store.create("o", [evaluation_call_item("s", "a1", "e1", call) for call in calls])
        store.reads = 0
        read = attempt_trajectories("s", "e1", item, StoredCalls(store, "o", stored), include_records=False)
        assert store.reads == math.ceil(len(calls) / READ_CALLS)
        assert read == lean
    for prompt, short, complete in zip(prompts, lean, full, strict=True):
        assert short["steps"] == complete["steps"]
        assert [step["message"] for step in short["steps"]] == [msg["content"] for msg in prompt[:-1]]
        assert len(complete["extra"]["reef"]["records"]) == turns
        assert "records" not in short["extra"]["reef"] and short["extra"]["reef"]["reward"] == 1.0


def store_calls(calls: list[EvaluationCall]) -> StoredCalls:
    """``calls`` in a new store, which links each call when it keeps it, as a rollout writes them."""
    store = CountedReads(None, LocalTaskFileStore())
    items = (store.create("o", [evaluation_call_item("s", "a1", "e1", call)])[0] for call in calls)
    return StoredCalls(store, "o", tuple(items))


@pytest.mark.integration
def test_the_sql_conversation_index_matches_full_branches_and_reads_only_the_selected_calls() -> None:
    item = finished_rollout(attempts=2, score=0.5)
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
    assert isinstance(store, CountedReads)
    with closing(store):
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
        assert attempt_trajectories("s", "e1", item, stored) == whole


@pytest.mark.integration
def test_stored_links_resolve_failed_and_declared_parents_to_the_same_documents_as_the_call_bodies() -> None:
    item = finished_rollout()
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
        stored = store_calls(calls)
        with closing(stored.data):
            for source in (calls, stored):
                assert sorted(conversation_positions("s", "e1", source)[1]) == sorted(groups)
            assert attempt_trajectories("s", "e1", item, stored) == attempt_trajectories("s", "e1", item, calls)
    failed = store_calls([chat_call(1, 0, question, "the engine stopped", status=502)])
    assert conversation_positions("s", "e1", failed) == {}
    assert isinstance(failed.data, CountedReads) and failed.data.reads == 0
    failed.data.close()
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
        assert isinstance(stored.data, CountedReads)
        with closing(stored.data):
            assert conversation_positions("s", "e1", calls) == {1: groups}
            assert conversation_positions("s", "e1", stored) == {1: groups}
            assert (stored.data.reads > 0) == reads_bodies
            assert attempt_trajectories("s", "e1", item, stored) == attempt_trajectories("s", "e1", item, calls)


# Fixes: 3a8850414, 1870d410c, 6f148178d
@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=12), st.booleans(), st.floats(0, 1), st.booleans())
@example([True, False], False, 0.0, False)
@example([False, True, False], True, 1.0, True)
def test_interleaved_roles_keep_only_the_last_reply_and_agree_with_individual_reads(
    retries, title_has_tools, score, system
):
    """Each role gets its own two-turn conversation. A title request with tools is a primary conversation too."""
    item = finished_rollout(score=score)
    calls, prompts, kept = [], [], []
    for i in range(len(retries)):
        prompt = [{"role": "user", "content": f"task {i}"}]
        if system:
            prompt.insert(0, {"role": "system", "content": f"You are role {i}."})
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
        expected = [msg["content"] for msg in prompts[i]] + [f"answer {i}"]
        assert [row["message"] for row in document["steps"]] == expected
        if i in (0, len(documents) - 1):
            assert list(iter_attempt_trajectories("s", "e1", item, calls, chosen=(1, i))) == [document]
    info = heading["extra"]["reef"]
    assert info["evaluation"]["scored"] is title_has_tools
    assert info["reward"] == (score if title_has_tools else None)
    (selected,) = iter_attempt_trajectories("s", "e1", item, calls, chosen=(1, len(documents)))
    assert selected == heading


@pytest.mark.property
@given(st.integers(0, 8))
@example(1)
def test_retrying_one_role_cannot_replace_its_peers_last_message(empty):
    item = finished_rollout(score=0.5)
    ann = [{"role": "system", "content": "You are Ann."}, {"role": "user", "content": "Start."}]
    ben = [{"role": "system", "content": "You are Ben."}, {"role": "user", "content": "Ann: Hello."}]
    ann_again = [*ann, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Ben: Hi."}]
    # The roles take turns. Ann's second call has an empty answer, and the agent asks again with the same messages.
    calls = [
        chat_call(1, 0, ann, "Hello."),
        chat_call(1, 1, ben, "Hi."),
        *(chat_call(1, 2 + i, ann_again, "") for i in range(empty)),
        chat_call(1, 2 + empty, ann_again, "How are you?"),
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
    assert [record["agent_record_id"] for record in first["extra"]["reef"]["records"]] == [
        "e1:2:0:1:0",
        f"e1:2:0:1:{2 + empty}",
    ]
    assert [trajectory["extra"]["reef"]["evaluation"]["conversation"] for trajectory in (first, second)] == [0, 1]
    assert first["extra"]["reef"]["reward"] == second["extra"]["reef"]["reward"] == 0.5
    assert [r["agent_record_id"] for r in second["extra"]["reef"]["records"]] == ["e1:2:0:1:1"]


@pytest.mark.property
def test_only_auxiliary_titles_lose_the_reward_in_every_role_order_and_the_writer_keeps_it_alone() -> None:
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
    item = finished_rollout()
    variants = [title_call, title_user_only, writer_subagent, main_call]
    for order in permutations(range(len(variants))):
        calls = [replace(variants[i], summary=replace(variants[i].summary, index=j)) for j, i in enumerate(order)]
        documents = attempt_trajectories("s", "e1", item, calls)
        for i, doc in zip(order, documents, strict=True):
            info = doc["extra"]["reef"]
            assert info["evaluation"]["scored"] is (i >= 2)
            assert info["reward"] == (1.0 if i >= 2 else None)
    item = finished_rollout(score=0.8, task="coser")
    first = [{"role": "user", "content": "Act out the scene."}]
    second = [*first, {"role": "assistant", "content": "Line one."}, {"role": "user", "content": "Continue."}]
    calls = [chat_call(1, 0, first, "Line one."), chat_call(1, 1, second, "Line two.")]

    (trajectory,) = attempt_trajectories("s", "e1", item, calls)
    assert trajectory["extra"]["reef"]["reward"] == 0.8
    assert trajectory["extra"]["reef"]["evaluation"]["scored"] is True


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(3, 90))
@example(70)
def test_branch_streaming_keeps_each_parent_record_once_and_releases_finished_bodies(total):
    item = finished_rollout(score=0.5)
    question = [{"role": "user", "content": "question"}]
    shared = [*question, {"role": "assistant", "content": "shared reply"}]
    calls = [
        chat_call(1, 0, question, "shared reply"),
        chat_call(1, 1, [*shared, {"role": "user", "content": "left"}], "answer left"),
        chat_call(1, 2, [*shared, {"role": "user", "content": "right"}], "answer right"),
        *(chat_call(1, i, [{"role": "user", "content": f"unrelated {i}"}], "answer") for i in range(3, total)),
    ]
    counted = CountedCalls(calls)
    documents = iter_attempt_trajectories("s", "e1", item, counted)
    left, right = next(documents), next(documents)
    assert [s["message"] for s in left["steps"]] == ["question", "shared reply", "left", "answer left"]
    assert [s["message"] for s in right["steps"]] == ["question", "shared reply", "right", "answer right"]
    assert [r["agent_record_id"] for r in left["extra"]["reef"]["records"]] == ["e1:2:0:1:1"]
    assert [r["agent_record_id"] for r in right["extra"]["reef"]["records"]] == ["e1:2:0:1:0", "e1:2:0:1:2"]
    count = 2
    for ordinal, doc in enumerate(documents, start=2):
        count += 1
        assert doc["extra"]["reef"]["evaluation"]["conversation"] == ordinal
        assert doc["extra"]["reef"]["reward"] == 0.5
    assert counted.most <= 4
    assert count == total - 1


@pytest.mark.property
@settings(deadline=None)
@given(st.booleans(), st.integers(min_value=2, max_value=5))
@example(False, 2)
def test_scoped_retry_documents_match_with_and_without_the_persisted_reply_policy(has_session, copies):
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
        item = finished_rollout()
        documents = attempt_trajectories("s", "e1", item, calls)
        assert len(documents) == len(expected[1])
        assert attempt_trajectories("s", "e1", item, stored) == documents
        assert attempt_trajectories("s", "e1", item, old) == documents
    finally:
        stored.data.close()


@pytest.mark.property
@given(st.booleans(), st.lists(st.booleans(), max_size=6), st.booleans())
@example(False, [], False)
@example(True, [], False)
@example(False, [True], False)
@example(False, [], True)
def test_policy_metadata_preserves_json_types_across_copies_and_rejects_changes_in_either_direction(
    flag, containers, resize
):
    import json

    from reef.storage.data.metadata import patched_metadata

    left, right = ([], [1]) if resize else (flag, int(flag))
    for mapping in containers:
        left, right = ({"x": left}, {"x": right}) if mapping else ([left], [right])
    key = "evaluation_requires_unique_reply"
    for old, new in ((left, right), (right, left)):
        item = {"kind": "record", "origin": {"scenario": "s"}, "scenarios": {}, "evaluation_id": "e", key: old}
        for patch in ({}, {key: old}, {"score": 1}):
            item = patched_metadata(item, patch)
            assert json.dumps(item[key]) == json.dumps(old)
        with pytest.raises(ValueError, match="reply policy"):
            patched_metadata(item, {key: new})
