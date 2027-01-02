"""The counters, logs and model limits read by a harness evaluation."""

import json
import os
import stat
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.model_metadata import ModelMetadata
from reef.evaluation.harness import runner as runner_module
from reef.evaluation.harness.evaluator import HarnessCandidate
from reef.evaluation.harness.policy import ScoreComparison, compare_scores
from reef.evaluation.harness.runner import BatchRuns, TaskEvaluationWorker
from reef.evaluation.harness.scoring import FailureObservation, ScoredRun, TaskScorer
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.process import (
    LocalExecutor,
    ProcessOutcome,
    ProgramExecutor,
    ProgramLaunchError,
    ProgramOutputError,
    ProgramTimeoutError,
)
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import STDIN_FILE, TaskResult, run_task
from reef.harness.runs.trajectory import (
    TRAJECTORY_READERS,
    TrajectoryError,
    final_assistant_text,
    read_pi_session,
    reader_for,
)
from reef.harness.tree.tree import TreePatch
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from tests.support.harness_jobs import PI_SEED, changed_rules, harness_backend


# Fixes: 01912698e, 426e0116f
@pytest.mark.property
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
        reader = reader_for("deepseek-session-jsonl")
        events = reader(root)
        for session in range(len(generations)):
            path = root / str(session) / "session.v501.jsonl"
            path.write_text(json.dumps({"type": "session", "data": {"id": f"new-{session}"}}) + "\n")
        assert [event["id"] for event in reader(root)] == [f"new-{i}" for i in range(len(generations))]
    assert [e["id"] for e in events] == [f"{i}{separator}{max(row)}" for i, row in enumerate(generations)]


# Fixes: f1d2b45d2
@pytest.mark.property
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
    # A recorded run consumed by another process must conserve the same totals.
    reader = reader_for("pi-session-jsonl")
    with TemporaryDirectory() as root:
        path = Path(root)
        (path / "session.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        assert reader.agent_work(reader(path)) == work


# Fixes: c721354f6, 425337fe9
@pytest.mark.property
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
    explicit = binding.with_env_limits({"REEF_MAX_OUTPUT_TOKENS": "3"})
    assert explicit.reply_tokens == 3 and explicit.context_window_tokens == effective
    assert explicit.with_env_limits({"REEF_CONTEXT_WINDOW": "16"}).reply_tokens == 3
    assert binding.reply_tokens == min(effective // 4, 128000)


@pytest.mark.property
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
        newer = {**message, "content": blocks[::-1]}
        with (path / "session.jsonl").open("a") as f:
            f.write(json.dumps({"type": "assistant/message", "data": {"message": newer}}) + "\n")
        (extended,) = reader.to_atif(path)
        assert final_assistant_text(reader(path)) == extended["steps"][-1]["message"] == "\n".join(texts[::-1])
        assert extended["steps"][0]["message"] == "\n".join(texts)


# Fixes: ba7a14756
@pytest.mark.property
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
            replay = backend.evaluator.runs(PI_SEED, tasks, repeats=repeats, step=3)
            assert replay == records and len(backend.history.runs) == len(expected)
            assert not any(calls[2:])
            assert calls[:2] == [[task for task, _ in expected], [task for task, _ in missed]]


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.lists(st.integers(0, 2), min_size=2, max_size=2), min_size=2, max_size=5))
@example([[0, 0], [1, 0], [0, 0]])
def test_a_changed_task_directory_never_reuses_the_score_of_its_earlier_files(versions):
    """One evaluator serves many jobs. Each task's score belongs to the files that the run read."""
    with TemporaryDirectory() as root:
        backend, _ = harness_backend(Path(root), lambda workspace, services: None)
        with closing(backend):
            evaluator = backend.evaluator
            evaluator.descriptor = replace(evaluator.descriptor, task_on_stdin=False, takes_task_directory=True)
            backend.history.add_candidate(PI_SEED, step=1, origin="seed")
            directories = [Path(root) / f"task-{index}" for index in range(2)]
            for directory in directories:
                directory.mkdir()

            def batch(requests):
                scores = [float((Path(request.task) / "answer.txt").read_text()) for request in requests]
                return BatchRuns(
                    len(requests), {i: ScoredRun(RolloutScore(score), None) for i, score in enumerate(scores)}, None
                )

            evaluator.run_batch = batch
            for step, answers in enumerate(versions, start=1):
                for directory, answer in zip(directories, answers, strict=True):
                    (directory / "answer.txt").write_text(str(answer))
                records = evaluator.runs(PI_SEED, [str(directory) for directory in directories], repeats=2, step=step)
                assert [record.score.value for record in records] == [answer for answer in answers for _ in range(2)]
            distinct = {(task, answer) for answers in versions for task, answer in enumerate(answers)}
            assert len(backend.history.runs) == 2 * len(distinct)


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.lists(st.tuples(*[st.sampled_from(["solves", "misses", "harms", "hangs"])] * 3), min_size=1, max_size=3),
    st.lists(st.tuples(st.booleans(), st.sampled_from([1, 2]), st.booleans()), min_size=1, max_size=4),
)
@example([("solves", "solves", "misses")], [(True, 1, False), (False, 1, True)])
@example([("solves", "hangs", "misses"), ("misses", "solves", "misses")], [(False, 1, False), (False, 1, True)])
@example([("harms", "harms", "misses")], [(False, 2, False), (False, 1, True)])
def test_a_slow_model_never_makes_a_candidate_win_with_a_cached_score(behaviours, jobs):
    """Each task names what the current tree and two candidates do with it. Each job is
    whether the candidate runs alone, its number, and whether the model is so slow that every run passes its limit."""
    values = {"solves": 1.0, "misses": 0.0, "harms": -1.0, "hangs": 0.0}
    trees = [PI_SEED, *(PI_SEED.apply(TreePatch(changed_rules(f"candidate {number}\n"))) for number in (1, 2))]
    tasks = [str(task) for task in range(len(behaviours))]
    with TemporaryDirectory() as root:
        backend, _ = harness_backend(Path(root), lambda workspace, services: None)
        with closing(backend):
            evaluator = backend.evaluator
            files = [evaluator.policy_harness(tree).plugin for tree in trees]
            backend.history.add_candidate(PI_SEED, step=1, origin="seed")
            for tree in trees[1:]:
                backend.history.add_candidate(tree, step=1, origin="method", parent=PI_SEED.checksum)
            slow = False

            def batch(requests):
                scored = {}
                for index, request in enumerate(requests):
                    end = "hangs" if slow else behaviours[int(request.task)][files.index(request.harness.plugin)]
                    failure = FailureObservation(request.task, "timeout", "too slow") if end == "hangs" else None
                    scored[index] = ScoredRun(RolloutScore.scored(values[end]), failure)
                return BatchRuns(len(requests), scored, None)

            evaluator.run_batch = batch
            for step, (alone, number, slow) in enumerate(jobs, start=1):
                candidate = HarnessCandidate(
                    f"{step}",
                    candidate_tree=trees[number],
                    current_tree=PI_SEED,
                    evaluation_tasks=tuple(tasks),
                    step=step,
                )
                if alone:
                    evaluator.evaluate(candidate, sides=("candidate",))
                    continue
                metrics = evaluator.evaluate(candidate).metrics
                sides = [RolloutScores.from_json(metrics[f"{side}_scores"]) for side in ("candidate", "current")]
                compared = compare_scores(*sides)
                wins = sum(values[ends[number]] > values[ends[0]] for ends in behaviours)
                losses = sum(values[ends[number]] < values[ends[0]] for ends in behaviours)
                assert compared.wins <= wins
                if compared.wins > compared.losses:
                    assert wins > losses
                if not slow:
                    assert (compared.wins, compared.losses) == (wins, losses)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    cancel_stage=st.sampled_from(["before_keep", "during_keep", "during_score"]),
    events_written=st.integers(1, 5),
)
@example("before_keep", 1)
@example("during_keep", 2)
@example("during_score", 1)
def test_cancelled_evaluation_run_leaves_record_dir_absent_for_next_run(cancel_stage, events_written):
    """A cancelled evaluation run never publishes session.jsonl or run.json into record_dir."""
    import threading

    from tests.support.polling import wait_until

    class ConfigurableScorer(TaskScorer):
        def __init__(self, cancel_in_score: bool) -> None:
            self.cancel_in_score = cancel_in_score

        def score(self, task: str, result: TaskResult) -> float:
            if self.cancel_in_score:
                active = CURRENT_PROCESS_SCOPE.get()
                assert active is not None
                active.request_stop()
            return 1.0

    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patcher:
        base = Path(root)
        record_dir = base / "history" / "runs" / "00000001"
        payload = "".join(json.dumps({"type": "agent_end", "seq": idx}) + "\n" for idx in range(events_written))
        worker = TaskEvaluationWorker(
            descriptor=get_adapter("pi"),
            scorer=ConfigurableScorer(cancel_stage == "during_score"),
            binary=None,
            timeout=30.0,
            executor=LocalExecutor(),
            forbid_residue=False,
        )
        scope = ProcessScope()
        token = CURRENT_PROCESS_SCOPE.set(scope)
        try:
            if cancel_stage == "before_keep":
                ready = base / "ready"
                binary = base / "slow-agent"
                binary.write_text(
                    "#!/usr/bin/env python3\n"
                    "import os, pathlib, time\n"
                    "session = pathlib.Path(os.environ['PI_CODING_AGENT_SESSION_DIR'])\n"
                    "session.mkdir(parents=True, exist_ok=True)\n"
                    f"(session / 'session.jsonl').write_text({payload!r}, encoding='utf-8')\n"
                    f"pathlib.Path({str(ready)!r}).write_text('ready')\n"
                    "time.sleep(15)\n",
                    encoding="utf-8",
                )
                binary.chmod(0o755)
                worker.binary = str(binary)
                stopper = threading.Thread(
                    target=lambda: (wait_until(ready.is_file, timeout_seconds=5.0), scope.request_stop()),
                    daemon=True,
                )
                stopper.start()
                try:
                    with pytest.raises(RuntimeError, match="evaluation worker was cancelled"):
                        worker.run_and_score({}, "task", record_dir, None)
                finally:
                    stopper.join(timeout=5.0)
            else:

                def fake_cancelled_run(*args, keep_dir: Path | None = None, **kwargs):
                    if keep_dir is not None:
                        keep_dir.mkdir(parents=True, exist_ok=True)
                        (keep_dir / "session.jsonl").write_text(payload, encoding="utf-8")
                    if cancel_stage == "during_keep":
                        scope.request_stop()
                    return TaskResult(
                        exit_code=0,
                        stdout="",
                        stderr="",
                        trajectory=({"type": "agent_end"},),
                        residue=(),
                    )

                patcher.setattr(runner_module, "run_task", fake_cancelled_run)
                with pytest.raises(RuntimeError, match="evaluation worker was cancelled"):
                    worker.run_and_score({}, "task", record_dir, None)
        finally:
            CURRENT_PROCESS_SCOPE.reset(token)
        assert not record_dir.exists()

        payload = json.dumps({"type": "agent_end", "seq": events_written, "retry": True}) + "\n"

        def fake_clean_run(*args, keep_dir: Path | None = None, **kwargs):
            if keep_dir is not None:
                keep_dir.mkdir(parents=True, exist_ok=True)
                (keep_dir / "session.jsonl").write_text(payload, encoding="utf-8")
            return TaskResult(exit_code=0, stdout="", stderr="", trajectory=({"type": "agent_end"},), residue=())

        worker.scorer = ConfigurableScorer(False)
        patcher.setattr(runner_module, "run_task", fake_clean_run)
        scored = worker.run_and_score({}, "task", record_dir, None)
        assert scored.score.value == 1.0
        assert (record_dir / "session.jsonl").read_text(encoding="utf-8") == payload
        record = json.loads((record_dir / runner_module.RECORD_RUN_FILE).read_text())
        assert (record["task"], record["score"], record["exit_code"], record["failure"]) == ("task", 1.0, 0, None)
        assert {p.name for p in record_dir.iterdir()} == {"session.jsonl", runner_module.RECORD_RUN_FILE}


class ScriptedExecutor(ProgramExecutor):
    """Ends the run of each task as ``ends`` says: ``answers``, ``hangs`` past its time limit, or ``cannot start``."""

    def __init__(self, ends: dict[str, str]) -> None:
        self.ends = ends

    def preflight(self) -> None:
        return None

    def launch(self, argv, *, root, **kwargs) -> ProcessOutcome:
        end = self.ends[(root / STDIN_FILE).read_text(encoding="utf-8")]
        if end == "hangs":
            raise ProgramTimeoutError("run timed out after 30.0s")
        if end == "cannot start":
            raise ProgramLaunchError("no such binary")
        return ProcessOutcome(0, "", "")


class AnswerScorer(TaskScorer):
    def score(self, task: str, result: TaskResult) -> float:
        return 1.0


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.lists(st.tuples(*[st.sampled_from(["answers", "hangs", "cannot start"])] * 2), min_size=1, max_size=5))
@example([("hangs", "answers")] * 4 + [("answers", "hangs")])
def test_a_run_that_passes_its_time_limit_loses_and_one_that_cannot_start_is_dropped(pairs):
    """Only a run that the environment could not start leaves its pair out of the comparison."""
    tasks = [f"task {index}" for index in range(len(pairs))]
    sides = []
    for side in range(2):
        ends = {task: pair[side] for task, pair in zip(tasks, pairs, strict=True)}
        worker = TaskEvaluationWorker(get_adapter("pi"), AnswerScorer(), None, 30.0, ScriptedExecutor(ends), False)
        runs = [worker.run_and_score({}, task, None, None) for task in tasks]
        assert [run.failure and run.failure.stage for run in runs] == [
            {"answers": None, "hangs": "timeout", "cannot start": "launch"}[ends[task]] for task in tasks
        ]
        sides.append(RolloutScores.by_task(tasks, [run.score for run in runs]))
    dropped = sum("cannot start" in pair for pair in pairs)
    wins, losses = pairs.count(("answers", "hangs")), pairs.count(("hangs", "answers"))
    assert compare_scores(*sides) == ScoreComparison(wins, losses, len(pairs) - dropped - wins - losses, dropped)


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(st.text(min_size=1, max_size=6), st.integers(0, 5))
@example("caf\u00e9", 1)
@example("a\U0001f600", 2)
def test_a_log_cut_at_any_byte_keeps_its_complete_events(text, complete):
    """A killed agent can stop a write at any byte, also inside a character. The same bytes in mid-log are corrupt."""
    event = json.dumps({"type": "message", "text": text}, ensure_ascii=False).encode("utf-8", "surrogatepass")
    with TemporaryDirectory() as directory:
        log = Path(directory) / "session.jsonl"
        for cut in range(1, len(event)):
            log.write_bytes(b'{"type": "session"}\n' * complete + event[:cut])
            assert read_pi_session(Path(directory)) == ({"type": "session"},) * complete
            log.write_bytes(event[:cut] + b'\n{"type": "session"}\n')
            with pytest.raises(TrajectoryError, match="corrupt event at line 1"):
                read_pi_session(Path(directory))


WORDS = ["type", "data", "message", "usage", "content", "reason", "error", "agent", "text", "role", "kind", "payload"]
TYPES = ["session", "message", "assistant/message", "turn/end", "stage/exit", "tool/result", "response_item", "text"]
LOG_VALUE = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.sampled_from([*TYPES, "assistant", "toolResult"]),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.sampled_from(WORDS), inner, max_size=5),
    max_leaves=12,
)
LOG_EVENT = st.dictionaries(st.sampled_from(WORDS), LOG_VALUE, max_size=6).map(
    lambda event: {**event, "type": event["type"] if isinstance(event.get("type"), str) else "session"}
)


@pytest.mark.property
@settings(max_examples=150, deadline=None)
@given(st.sampled_from(sorted(TRAJECTORY_READERS)), st.lists(LOG_EVENT, max_size=6))
@example("native-jsonl", [{"type": "session", "data": "x"}])
@example(
    "pi-session-jsonl", [{"type": "session"}, {"type": "message", "message": {"role": "assistant", "content": 1}}]
)
@example("pi-session-jsonl", [{"role": "assistant", "content": ["text"]}])
def test_no_event_of_an_agent_stops_the_evaluation_of_its_run(format_, events):
    """The agent writes its log, so the log can hold any JSON object."""
    worker = TaskEvaluationWorker(
        replace(get_adapter("pi"), trajectory_format=format_), ZeroScorer(), None, 30.0, LocalExecutor(), False
    )
    scored = worker.score_result(TaskResult(0, "", "", tuple(events), ()), "task", None)
    assert scored.score.is_failed or scored.score.value == 0


class ZeroScorer(TaskScorer):
    def score(self, task: str, result: TaskResult) -> float:
        return 0.0


class LoggingExecutor(ProgramExecutor):
    """Ends each run with ``log`` as its session log, and refuses the copy of its files when ``log`` is None.

    The log has the permissions ``file_mode``, and its directory has ``directory_mode``."""

    def __init__(self, log: bytes | None, file_mode: int = 0o644, directory_mode: int = 0o755) -> None:
        self.log = log
        self.file_mode = file_mode
        self.directory_mode = directory_mode

    def preflight(self) -> None:
        return None

    def launch(self, argv, *, root, **kwargs) -> ProcessOutcome:
        if self.log is None:
            raise ProgramOutputError("Reef refused what the run left: it holds more than 10 bytes")
        sessions = root / get_adapter("pi").trajectory_path
        sessions.mkdir(parents=True, exist_ok=True)
        (sessions / "session.jsonl").write_bytes(self.log)
        (sessions / "session.jsonl").chmod(self.file_mode)
        sessions.chmod(self.directory_mode)
        return ProcessOutcome(0, "", "")


VOIDING_ROW = b'{"type": "verifier", "failed": true, "error": "no sandbox"}\n'


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.none()
    | st.lists(st.sampled_from([VOIDING_ROW, b'{"type": "session"}\n', b"{\n", b"\xc3\n", b"[]\n"]) | st.binary()).map(
        b"".join
    )
)
@example(VOIDING_ROW)
@example(b'{\n{"type": "session"}\n')
@example(None)
def test_nothing_that_an_agent_leaves_voids_its_zero(log):
    """A failed score drops the pair from the comparison, so a candidate could hide the tasks that it gets wrong."""
    worker = TaskEvaluationWorker(get_adapter("pi"), ZeroScorer(), None, 30.0, LoggingExecutor(log), False)
    assert worker.run_and_score({}, "task", None, None).score == RolloutScore.scored(0.0)
    # The runner of a task directory writes the log, so its word that the trial did not run counts.
    descriptor = replace(get_adapter("pi"), task_on_stdin=False, takes_task_directory=True)
    worker = TaskEvaluationWorker(descriptor, ZeroScorer(), None, 30.0, LoggingExecutor(VOIDING_ROW), False)
    assert worker.run_and_score({}, "task", None, None).score.is_failed


@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(st.integers(0, 0o777), st.integers(0, 0o777))
@example(0, 0o755)
@example(0o644, 0)
def test_a_run_cannot_take_its_log_away_from_reef(file_mode, directory_mode):
    """Root reads a file whatever its permissions are, so the kept copy shows what another user could have read."""
    with TemporaryDirectory() as directory:
        kept = Path(directory) / "kept"
        executor = LoggingExecutor(b'{"type": "session"}\n', file_mode, directory_mode)
        result = run_task(get_adapter("pi"), {}, "task", executor=executor, keep_dir=kept)
        assert list(result.trajectory) == [{"type": "session"}]
        assert (kept / "session.jsonl").stat().st_mode & stat.S_IRUSR and kept.stat().st_mode & stat.S_IRWXU == 0o700


@pytest.mark.parametrize("keeps", [False, True])
@pytest.mark.parametrize("log", [b'{"type": "session"}\n', b"{\n{}\n"], ids=["log", "broken log"])
@pytest.mark.parametrize("shape", ["pipe", "directory", "deep", "long"])
def test_no_entry_beside_its_log_stops_the_evaluation_of_a_run(tmp_path, shape, log, keeps):
    """An agent can leave any tree where its log goes. An error past its zero would stop the whole job."""

    class ShapingExecutor(LoggingExecutor):
        def launch(self, argv, *, root, **kwargs) -> ProcessOutcome:
            outcome = super().launch(argv, root=root, **kwargs)
            sessions = root / get_adapter("pi").trajectory_path
            if shape == "pipe":
                os.mkfifo(sessions / "pipe.jsonl")
            elif shape == "directory":
                (sessions / "other.jsonl").mkdir()
            else:
                # Each step is relative to the last one, so the whole path can be longer than one call takes.
                directory = os.open(sessions, os.O_RDONLY)
                for _ in range(1500 if shape == "deep" else 30):
                    name = "d" if shape == "deep" else "d" * 200
                    os.mkdir(name, dir_fd=directory)
                    below = os.open(name, os.O_RDONLY, dir_fd=directory)
                    os.close(directory)
                    directory = below
                os.close(directory)
            return outcome

    worker = TaskEvaluationWorker(get_adapter("pi"), ZeroScorer(), None, 30.0, ShapingExecutor(log), False)
    kept = tmp_path / "kept" if keeps else None
    assert worker.run_and_score({}, "task", kept, None).score == RolloutScore.scored(0.0)
    if kept is not None:
        assert next(kept.rglob("session.jsonl")).read_bytes() == log
