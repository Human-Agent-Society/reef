"""The counters, logs and model limits read by a harness evaluation."""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.harness_jobs import PI_SEED, harness_backend

from reef.core.model_metadata import ModelMetadata
from reef.evaluation.harness.runner import BatchRuns
from reef.evaluation.harness.scoring import ScoredRun
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.trajectory import final_assistant_text, reader_for
from reef.protocol.evaluation.scores import RolloutScore

pytestmark = pytest.mark.unit


# Fixes: 01912698e, 426e0116f
@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.sets(st.integers(0, 500), min_size=1, max_size=5), min_size=1, max_size=4),
    st.sampled_from(["\u0085", "\u2028", "\u2029"]),
)
@example([{9, 10}, {0, 1}], "\u2028")
def test_each_dsh_session_contributes_only_its_latest_log(generations, separator):
    """Select by integer generation, ignore a torn tail and keep Unicode line separators within a JSON string."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for session, versions in enumerate(generations):
            path = root / str(session)
            path.mkdir()
            for number in versions:
                name = "session.jsonl" if not number else f"session.v{number}.jsonl"
                event = {"type": "session", "data": {"id": f"{session}{separator}{number}"}}
                (path / name).write_text(json.dumps(event, ensure_ascii=False) + '\n{"truncated":', encoding="utf-8")
            for invalid in ("v099", "v9007199254740992"):
                (path / f"session.{invalid}.jsonl").write_text("{}\n")
        events = reader_for("deepseek-session-jsonl")(root)
    assert [e["id"] for e in events] == [f"{i}{separator}{max(row)}" for i, row in enumerate(generations)]


# Fixes: f1d2b45d2
@given(
    st.lists(
        st.tuples(st.integers(0, 1000), st.integers(0, 1000), st.integers(0, 4), st.booleans()),
        min_size=1,
        max_size=12,
    )
)
def test_pi_usage_is_conserved_across_cache_and_summary_events(rows):
    """A summary spends tokens without adding an assistant step. Empty tool results do not add model calls."""
    events = [{"type": "session"}]
    for prompt, output, tools, summary in rows:
        usage = {
            "input": prompt // 3,
            "cacheRead": prompt // 3,
            "cacheWrite": prompt - 2 * (prompt // 3),
            "output": output,
        }
        if summary:
            events.append({"type": "compaction", "usage": usage})
        else:
            content = [{"type": "text"}] + [{"type": "toolCall"}] * tools
            events.append({"type": "message", "message": {"role": "assistant", "usage": usage, "content": content}})
            for index in range(tools):
                events.append({"type": "message", "message": {"role": "toolResult", "isError": index == 0}})
    work = reader_for("pi-session-jsonl").agent_work(events)
    assert work == {
        "root": {
            "turns": 1,
            "steps": sum(not summary for _, _, _, summary in rows),
            "tool_calls": sum(n for _, _, n, summary in rows if not summary),
            "tool_errors": sum(n > 0 for _, _, n, summary in rows if not summary),
            "input_tokens": sum(row[0] for row in rows),
            "output_tokens": sum(row[1] for row in rows),
        }
    }


# Fixes: c721354f6, 425337fe9
@given(st.integers(4, 2**22), st.none() | st.integers(4, 2**22))
@example(262144, 65536)
@example(1048576, None)
def test_claude_window_and_default_reply_budget_share_the_effective_model_limit(window, override):
    """An explicit run window overrides model metadata in both the adapter and the reply budget."""
    metadata = ModelMetadata(context_window=window, reasoning=True)
    binding = ModelBinding("http://localhost", "m", api="anthropic", metadata=metadata)
    if override:
        binding = binding.with_env_limits({"REEF_CONTEXT_WINDOW": str(override)})
    effective = override or window
    ((_, config),) = binding.config_overlays(get_adapter("claude"))
    assert config["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == str(effective)
    assert binding.reply_tokens == min(effective // 4, 128000)


@settings(max_examples=20, deadline=None)
@example(["a", "", "b"])
@given(st.lists(st.text(alphabet="abc", max_size=5), min_size=1, max_size=8).map(lambda items: ["a", *items, "b"]))
def test_dsh_final_reply_preserves_empty_block_boundaries_in_both_formats(texts):
    blocks = [{"type": "text", "text": text} for text in texts]
    message = {"role": "assistant", "content": blocks}
    event = {"type": "assistant/message", "data": {"message": message}}
    reader = reader_for("deepseek-session-jsonl")
    with TemporaryDirectory() as root:
        path = Path(root)
        (path / "session.jsonl").write_text(json.dumps(event) + "\n")
        (document,) = reader.to_atif(path)
        assert final_assistant_text(reader(path)) == document["steps"][0]["message"] == "\n".join(texts)


# Fixes: ba7a14756
@settings(max_examples=18, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=7), st.integers(1, 3))
@example([True, False, True], 2)
def test_a_wave_retries_only_the_missing_task_repeats(completed, repeats):
    """A failure can separate scores in a wave. Retrying fills gaps in request order."""
    with TemporaryDirectory() as root:
        backend, _ = harness_backend(Path(root), lambda workspace, services: None)
        with closing(backend):
            backend.history.add_candidate(PI_SEED, step=1, origin="seed")
            tasks = [f"task-{i}" for i in range(len(completed) + 1)]
            successes = [*completed, False] * repeats
            expected = [(task, i) for task in tasks for i in range(repeats)]
            kept = [pair for pair, passed in zip(expected, successes, strict=True) if passed]
            missed = [pair for pair, passed in zip(expected, successes, strict=True) if not passed]
            calls = []

            def batch(requests):
                calls.append([request.task for request in requests])
                passed = successes if len(calls) == 1 else [True] * len(requests)
                scored = ScoredRun(RolloutScore(1.0), None)
                results = {i: scored for i in reversed(range(len(passed))) if passed[i]}
                return BatchRuns(len(requests), results, None if all(passed) else RuntimeError("failed wave"))

            backend.evaluator.run_batch = batch
            with pytest.raises(RuntimeError, match="failed wave"):
                backend.evaluator.runs(PI_SEED, tasks, repeats=repeats, step=1)
            assert [(record.task, record.repeat) for record in backend.history.runs] == kept
            records = backend.evaluator.runs(PI_SEED, tasks, repeats=repeats, step=2)
            assert [(record.task, record.repeat) for record in records] == expected
            assert [record.step for record in records] == [1 if done else 2 for done in successes]
            assert calls == [[task for task, _ in expected], [task for task, _ in missed]]
