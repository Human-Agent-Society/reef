"""The round script of the continual environments recipe directory, run as Reef runs it: the sessions that go to the
generation service, the checks of its tasks, and the jobs that train them."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import signal
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.recipe import ScriptState

from recipes.beta.continual_envs.recipe.src import service as service_module
from recipes.beta.continual_envs.recipe.src.pool import Pool, ReviewRule
from recipes.beta.continual_envs.recipe.src.progress import PIECE_CHARACTERS
from recipes.beta.continual_envs.recipe.src.service import Publication, RefusedError
from recipes.beta.continual_envs.recipe.src.sessions import source_folder, start_request_id
from recipes.beta.continual_envs.recipe.src.task_files import name_source_records
from reef.control.recipe.rounds.models import MAX_STATE_VALUE_BYTES
from reef.core.tasks.harbor import read_harbor_task, write_harbor_task
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import task_directory_digest
from reef.storage.data.queries import ItemFilter
from tests.recipes.continual_envs.rounds import RECIPE, CheckLab, ProgressStore, Rounds, task_name
from tests.recipes.continual_envs.support import SCENARIO, MemoryGenerationService, report
from tests.support.harbor_tasks import task_for
from tests.support.script_stops import Stop

EXAMPLE = RECIPE.parent / "examples" / "terminalworld"
#: A pool without reviews, whose jobs train two tasks, and windows of two sessions.
SMALL = {"window_sessions": 2, "job_tasks": 2, "pool_capacity": 8, "review_interval": 0}


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The servers of the tests run on this host: a proxy of the developer cannot reach them."""
    monkeypatch.setenv("no_proxy", "*")


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., Rounds]]:
    """Starts the recipe directory: ``start(service, lab, **config)``."""
    opened: list[Rounds] = []

    def run(service: MemoryGenerationService | None = None, lab: CheckLab | None = None, **config: Any) -> Rounds:
        rounds = Rounds(tmp_path, service or MemoryGenerationService(), lab or CheckLab(), **{**SMALL, **config})
        opened.append(rounds)
        return rounds

    yield run
    for rounds in opened:
        rounds.close()


def session(name: str, score: float | None, *, turns: int = 2, source: str = "traffic") -> tuple[AgentRecord, ...]:
    """The records of one session: each call holds the conversation before it, and the report scores the last one."""
    records: list[AgentRecord] = []
    messages: list[dict[str, str]] = [{"role": "user", "content": f"task {name}"}]
    for turn in range(turns):
        reply = {"role": "assistant", "content": f"reply {turn} of {name}: é"}
        payload = {
            "model": "policy",
            "messages": list(messages),
            "metadata": {"tags": {"source": source}},
            "artifact_id": "artifact-1",
            "response": {"choices": [{"message": reply}]},
        }
        records.append(
            AgentRecord.create(
                scenario="traffic",
                request_type=RequestType.INFERENCE,
                agent_record_id=f"{name}-call-{turn}",
                payload=payload,
            )
        )
        messages += [reply, {"role": "user", "content": f"turn {turn}"}]
    return (*records, report(f"{name}-report", (records[-1].agent_record_id,), score))


def failed_window(*names: str) -> list[AgentRecord]:
    return [record for name in names for record in session(name, 0.0)]


def drain(rounds: Rounds, until: Callable[[], bool], *, most: int = 12) -> None:
    """Step rounds until ``until`` holds."""
    for _ in range(most):
        if until():
            return
        rounds.step()
    assert until(), rounds.progress()


class NamedTasks(MemoryGenerationService):
    """A generation service whose run number ``n`` publishes the tasks ``names[n]`` at once."""

    def __init__(self, *names: tuple[str, ...], **options: Any) -> None:
        super().__init__(**options)
        self.names = list(names)

    async def start(self, **body: Any):
        known = len(self.started)
        run = await super().start(**body)
        if len(self.started) > known:
            self.tasks[run.run_id] = self.names[known]
        return run

    async def published_tasks(self, run_id: str, stage: str) -> tuple[Publication, ...]:
        # An item belongs to its run: two runs can publish one task name.
        found = await super().published_tasks(run_id, stage)
        return tuple(replace(task, item_id=f"{run_id}-{task.item_id}") for task in found)

    async def download_task(self, published: Publication, directory: Path) -> Path:
        port = 9000 + sum(ord(char) for char in published.name + published.run_id)
        return write_harbor_task(task_for(published.name, "a-report", port), directory)


# ------------------------------------------------------------------------------------- the windows and the order of jobs


@pytest.mark.integration
def test_the_failed_sessions_of_each_window_go_out_in_one_run(start: Callable[..., Rounds]) -> None:
    windows = [
        [session("a", 0.0), session("b", 1.0), session("team/c", 0.5, turns=3), session("d", None)],
        # A window without a failed session starts no run, and takes a number.
        [session(name, 1.0) for name in ("e", "f", "g", "h")],
        # The files of the long session do not fit in max_source_bytes.
        [session("i", 0.0), session("j", 0.25), session("big" + "x" * 3000, 0.0), session("k", 0.0)],
    ]
    service = MemoryGenerationService(polls_to_end=1)
    rounds = start(service, window_sessions=4, params={"per_failure": 2}, max_source_bytes=6000)
    # Other traffic is no session: a report on calls without the tag, and one without calls.
    rounds.accept(*session("other", 0.0, source="benchmark"))
    for window in windows:
        for records in window:
            rounds.accept(*records)
    drain(rounds, lambda: len(service.started) == 2)
    assert rounds.progress()["window"] == 3
    assert not rounds.platform.signed_with_token

    sent: dict[str, list[str]] = {}
    for body in service.started:
        (source,) = body["sources"]  # type: ignore[misc]
        assert body == {
            "request_id": start_request_id("tw-ours", source, 0),
            "spec": "terminal-failures",
            "generator": "tw-ours",
            "sources": [{"name": "traffic", "kind": "records", "id": source["id"], "files": source["files"]}],
            "params": {"per_failure": 2},
        }
        sent[source["id"]] = [*source["files"]]
    # An ID that is no safe directory name gives a name of its hash.
    hashed = "reef-id-" + hashlib.sha256(b"team/c-report").hexdigest()
    assert sent == {
        "generation-00000": ["a-report/session.json", f"{hashed}/session.json"],
        "generation-00002": ["i-report/session.json", "j-report/session.json", "k-report/session.json"],
    }
    (source,) = service.started[0]["sources"]  # type: ignore[misc]
    # The last call as the provider saw it, and of the report its score and feedback alone.
    assert json.loads(source["files"]["a-report/session.json"]) == {
        "record_id": "a-report",
        "score": 0.0,
        "feedback": "the agent stopped early",
        "calls": 2,
        "request": {
            "model": "policy",
            "messages": [
                {"role": "user", "content": "task a"},
                {"role": "assistant", "content": "reply 0 of a: é"},
                {"role": "user", "content": "turn 0"},
            ],
        },
        "response": {"choices": [{"message": {"role": "assistant", "content": "reply 1 of a: é"}}]},
    }


@pytest.mark.property
def test_two_sessions_never_share_a_folder() -> None:
    names = ["team/a", "team/b", "測試", "a" * 256, "reef-id-literal", "plain", "..", "."]
    names.extend(f"team/{team}/{session}" for team in range(8) for session in range(20))
    folders = [source_folder(name) for name in names]
    assert len(set(folders)) == len(names) and folders[5] == "plain"
    assert all("/" not in folder and folder not in (".", "..") for folder in folders)


@pytest.mark.integration
def test_the_tasks_that_pass_both_checks_train_in_turn_until_a_review_retires_them(
    start: Callable[..., Rounds],
) -> None:
    names = [("t0", "t1", "bad", "t2", "free"), ("t3", "t4", "t1")]
    pool = {"pool_capacity": 6, "review_interval": 2, "review_window": 2}
    band = {"review_band_low": 0.25, "review_band_high": 0.75, "review_min_reward_std": 0.1}
    # The rewards of each task in each of the jobs that it trains in.
    rewards = {
        "t0": [(1.0, 0.0)] * 9,
        "t1": [(1.0, 1.0), (1.0, 1.0)],
        "t2": [(0.0, 0.5)] * 9,
        "t3": [(), (0.0, 0.0), (0.0, 0.0)],
        "t4": [(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)],
    }

    def of_job(job: list[str], counts: dict[str, int]) -> dict[str, tuple[float, ...]]:
        found = {}
        for name in job:
            found[name] = rewards[name][counts.get(name, 0)]
            counts[name] = counts.get(name, 0) + 1
        return found

    lab = CheckLab({("oracle", "bad"): 0.0, ("nop", "free"): 1.0})
    rounds = start(NamedTasks(*names), lab, **pool, **band)
    # Both windows wait before the first job.
    rounds.accept(*failed_window("a", "b", "c", "d"))
    drain(rounds, lambda: not rounds.progress().get("runs", [1]) and not rounds.progress()["batches"])
    jobs: list[list[str]] = []
    counts: dict[str, int] = {}
    for _ in range(8):
        rounds.settle()
        job = rounds.job()
        assert job is not None, rounds.progress()
        assert sorted(map(task_name, rounds.component.tasks[-1])) == sorted(job)
        jobs.append(job)
        rounds.end_job(of_job(job, counts))
        rounds.step()
    # The reviews after the jobs 2 and 4 retired t1 (above the band), t3 (below it) and t4 (no spread).
    assert jobs == [["t0", "t1"], ["t2", "t3"], ["t4", "t0"], ["t2", "t3"], *[["t0", "t2"]] * 4]
    # A task that the oracle does not solve gets no second sandbox, and a second task of one name does not train.
    assert ("nop", "bad") not in lab.checks and lab.checks.count(("nop", "free")) == 1


# ---------------------------------------------------------------------------------------------------- the round flow


@pytest.mark.integration
def test_a_window_becomes_tasks_a_job_and_a_version_that_serves(start: Callable[..., Rounds]) -> None:
    parameters = {"harbor": {"concurrency": 24}, "options": {"lr": "1e-6"}}
    rounds = start(NamedTasks(("one", "two")), job_parameters=parameters)
    first = rounds.serving()
    rounds.step()
    # Nothing is under way: the round waits for a whole window.
    assert rounds.resume() == {"new_records": 2, "after_sequence": 0, "request_type": "report"}
    rounds.accept(*session("a", 0.0))
    rounds.accept(*session("b", 1.0))
    rounds.step()
    assert rounds.resume() is not None and "new_records" not in rounds.resume()
    drain(rounds, lambda: rounds.job() is not None)
    rounds.settle()
    (job,) = rounds.component.submitted
    assert job.parameters["objective"] == "slime_dataset"
    assert {name: job.parameters[name] for name in parameters} == parameters
    rounds.end_job({"one": (1.0, 0.0), "two": (0.0, 0.0)})
    rounds.step()
    assert rounds.serving() != first
    # The tasks train again, after the end of their job.
    assert rounds.job() == ["one", "two"]


@pytest.mark.integration
def test_a_job_that_failed_returns_its_tasks_and_serves_nothing(start: Callable[..., Rounds]) -> None:
    rounds = start(NamedTasks(("one", "two")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.settle()
    first = rounds.serving()
    rounds.end_job({}, error="too many rollouts failed")
    assert "too many rollouts failed" in rounds.step().stdout
    assert rounds.serving() == first and rounds.job() == ["one", "two"] and rounds.progress()["jobs"] == 2


@pytest.mark.property
@settings(deadline=None, max_examples=6)
@given(st.lists(st.booleans(), min_size=1, max_size=6), st.booleans())
@example([False] * 4, True)
@example([False, False, True, False, False, True], False)
def test_the_run_ends_at_the_third_failed_job_in_a_row_and_at_no_other(outcomes: list[bool], stops: bool) -> None:
    """``outcomes`` says which jobs finish. With ``stops``, each attempt that ends the run stops right after it said
    so, and the next one says it again."""
    with TemporaryDirectory() as directory:
        rounds = Rounds(Path(directory), NamedTasks(("one", "two")), CheckLab(), **SMALL)
        try:
            rounds.accept(*failed_window("a", "b"))
            drain(rounds, lambda: rounds.job() is not None)
            if stops:
                rounds.stop_after("POST", "/finish")
            failures = 0
            for number, finishes in enumerate(outcomes, 1):
                rounds.end_job({}, error=None if finishes else f"error of job {number}")
                failures = 0 if finishes else failures + 1
                rounds.step()
                if failures == 3:
                    if stops:
                        assert rounds.stops == 1
                        rounds.step()
                    assert rounds.run_state() == ("finished", f"3 jobs in a row failed: error of job {number}")
                    assert len(rounds.component.submitted) == number
                    return
                assert rounds.run_state()[0] == "running" and rounds.job() == ["one", "two"]
        finally:
            rounds.close()


@pytest.mark.integration
def test_a_run_that_ends_cancels_the_runs_of_the_generation_service(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one", "two"), ("three",), polls_to_end=99)
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    for _ in range(3):
        rounds.end_job({}, error="unknown option")
        rounds.step()
    assert rounds.run_state() == ("finished", "3 jobs in a row failed: unknown option")
    assert service.cancelled == [record["run_id"] for record in rounds.progress()["runs"]] != []


@pytest.mark.integration
def test_a_run_that_ends_cancels_the_run_of_a_start_whose_answer_was_lost(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one", "two"), ("three",), polls_to_end=99)
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.accept(*failed_window("c", "d"))
    for _ in range(2):
        rounds.end_job({}, error="unknown option")
        rounds.platform.answers["lost start"] = service_module.ATTEMPTS
        rounds.step()
    assert len(service.started) == 2 and [lost["sent"] for lost in rounds.progress()["starts"]] == [True]
    rounds.platform.answers.clear()
    rounds.end_job({}, error="unknown option")
    rounds.step()
    assert rounds.run_state()[0] == "finished"
    assert len(service.started) == 2 and "run-2" in service.cancelled


@pytest.mark.integration
def test_a_run_ends_after_one_call_to_a_service_that_does_not_answer(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one", "two"), ("three",), ("four",), polls_to_end=99)
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"), *failed_window("c", "d"))
    drain(rounds, lambda: rounds.job() is not None and len(rounds.progress()["runs"]) >= 2)
    for number in range(3):
        rounds.end_job({}, error="unknown option")
        if number == 2:
            rounds.platform.answers["cancel"] = 503
        rounds.step()
    assert rounds.run_state() == ("finished", "3 jobs in a row failed: unknown option")
    assert rounds.platform.calls["cancel"] == service_module.ATTEMPTS


@pytest.mark.integration
def test_a_full_pool_starts_no_window(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one", "two"), ("three",))
    rounds = start(service, pool_capacity=2)
    rounds.accept(*failed_window("a", "b", "c", "d"))
    # Both windows start before a task of the first one is there. A third one waits for the pool.
    drain(rounds, lambda: len(rounds.accepted()) == 3)
    rounds.accept(*failed_window("e", "f"))
    drain(rounds, lambda: rounds.resume() == {"done": "job-0"})
    assert len(service.started) == 2 and len(rounds.progress()["pool"]["tasks"]) == 3
    rounds.end_job({"one": (1.0,), "two": (0.0,)})
    rounds.step()
    assert rounds.progress()["waiting"] == ["e-report", "f-report"] and rounds.progress()["window"] == 2


@pytest.mark.integration
def test_an_oracle_score_other_than_1_refuses_the_task(start: Callable[..., Rounds]) -> None:
    lab = CheckLab({("oracle", "above"): 2.0, ("oracle", "below"): 0.99, ("nop", "free"): 2.0, ("nop", "part"): 0.5})
    rounds = start(NamedTasks(("above", "below", "free", "one", "part")), lab)
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    assert rounds.job() == ["one", "part"]
    assert ("nop", "above") not in lab.checks


@pytest.mark.integration
def test_a_task_without_a_score_is_checked_again_and_then_refused(start: Callable[..., Rounds]) -> None:
    lab = CheckLab({("oracle", "never"): None})
    rounds = start(NamedTasks(("one", "never", "two")), lab)
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    assert rounds.job() == ["one", "two"]
    # The other tasks were checked once.
    assert lab.checks.count(("oracle", "one")) == 1 and ("nop", "never") not in lab.checks


@pytest.mark.integration
def test_a_task_that_reef_cannot_load_is_left_out_of_its_batch(start: Callable[..., Rounds]) -> None:
    class OneBroken(NamedTasks):
        async def download_task(self, published: Publication, directory: Path) -> Path:
            path = await super().download_task(published, directory)
            if published.name == "broken":
                (path / "task.toml").write_text("not = [toml")
            return path

    rounds = start(OneBroken(("broken", "one", "two")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    assert rounds.job() == ["one", "two"] and rounds.progress()["batches"] == []


@pytest.mark.integration
def test_the_traffic_waits_in_reef_while_the_most_windows_are_under_way(start: Callable[..., Rounds]) -> None:
    service = MemoryGenerationService(polls_to_end=10**9)
    rounds = start(service, window_sessions=1, pool_capacity=100, job_tasks=100)
    names = [f"s{index:02d}" for index in range(18)]
    rounds.accept(*failed_window(*names))
    rounds.step()
    rounds.step()
    assert len(service.started) == 16
    assert rounds.progress()["waiting"] == ["s16-report"] and "at" in (rounds.resume() or {})
    # The runs end: the rest of the traffic goes out, each session once.
    service.polls_to_end = 0
    drain(rounds, lambda: len(service.started) == 18)
    sent = [path for body in service.started for source in body["sources"] for path in source["files"]]  # type: ignore[attr-defined]
    assert sent == [f"{name}-report/session.json" for name in names]


@pytest.mark.integration
def test_a_second_report_of_a_session_starts_no_run(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one", "two"))
    rounds = start(service, window_sessions=1)
    rounds.accept(*failed_window("a"))
    drain(rounds, lambda: len(rounds.accepted()) == 2)
    rounds.accept(report("a-again", ("a-call-1",), 0.0))
    rounds.step()
    assert rounds.progress()["window"] == 2 and len(service.started) == 1 and rounds.progress()["starts"] == []


@pytest.mark.integration
def test_a_task_that_two_runs_publish_with_the_same_files_trains_as_one(start: Callable[..., Rounds]) -> None:
    class SameFiles(NamedTasks):
        async def download_task(self, published: Publication, directory: Path) -> Path:
            return write_harbor_task(task_for(published.name, "a-report", 9000), directory)

    rounds = start(SameFiles(("one", "two"), ("one", "three")))
    rounds.accept(*failed_window("a", "b", "c", "d"))
    drain(rounds, lambda: len(rounds.accepted()) == 3 and not rounds.progress()["batches"])
    assert sorted([*(rounds.job() or []), *rounds.queue()]) == ["one", "three", "two"]


# ------------------------------------------------------------------------------------------------ a large progress


class LimitedState(ScriptState):
    """A state in memory with Reef's limit of one value. It refuses each write after the first ``writes_left``."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.writes_left = 1000

    def get(self, key: str, default: Any = None) -> Any:
        return json.loads(self.values[key]) if key in self.values else default

    def set(self, key: str, value: Any) -> None:
        document = json.dumps(value)
        assert len(document.encode()) <= MAX_STATE_VALUE_BYTES
        if not self.writes_left:
            raise ConnectionError("the script stopped")
        self.writes_left -= 1
        self.values[key] = document

    def delete(self, key: str) -> None:
        self.values.pop(key, None)


@pytest.mark.property
def test_every_interrupted_write_can_restart_and_replace_the_last_complete_document() -> None:
    state = LimitedState()
    assert ProgressStore(state).load() == {}
    # Quotes take the most room: each one is two characters of JSON, and each of them two bytes in the piece. The
    # small progress fills its one piece to the limit of a value.
    small = {"text": '"' * ((PIECE_CHARACTERS - len('{"text": ""}')) // 2), "é": 1}
    large = {"text": '"' * MAX_STATE_VALUE_BYTES, "é": 2}
    ProgressStore(state).save(small)
    assert ProgressStore(state).load() == small
    writes = 1000
    state.writes_left = writes
    ProgressStore(state).save(large)
    needed = writes - state.writes_left
    assert needed == 6 and ProgressStore(state).load() == large
    assert max(map(len, state.values.values())) == MAX_STATE_VALUE_BYTES
    for allowed in range(needed + 1):
        state.writes_left = writes
        ProgressStore(state).save(small)
        state.writes_left = allowed
        if allowed < needed:
            with pytest.raises(ConnectionError):
                ProgressStore(state).save(large)
        else:
            ProgressStore(state).save(large)
        assert ProgressStore(state).load() == (small if allowed < needed else large)

        state.writes_left = writes
        ProgressStore(state).save(large)
        assert ProgressStore(state).load() == large
        state.writes_left = allowed
        try:
            ProgressStore(state).save(small)
        except ConnectionError:
            assert ProgressStore(state).load() == large
        else:
            assert ProgressStore(state).load() == small


@pytest.mark.property
def test_replacing_a_document_keeps_exactly_the_needed_pieces_after_a_restart(monkeypatch) -> None:
    from recipes.beta.continual_envs.recipe.src import progress

    monkeypatch.setattr(progress, "PIECE_CHARACTERS", 16)
    state = LimitedState()
    # Alternate shrinking and growing across piece boundaries, including JSON escapes.
    documents = ["x" * n for n in range(65)] + ["é" * 10, '"' * 31]
    for short, long in zip(documents, reversed(documents), strict=True):
        for value in (long, short):
            count = ProgressStore(state).save_document("sessions-0", value)
            assert count == (len(json.dumps(value)) + 15) // 16
            assert set(state.values) == {f"sessions-0-{i}" for i in range(count)}
            assert ProgressStore(state).load_document("sessions-0", count) == value


@pytest.mark.integration
def test_a_pool_above_the_limit_of_one_value_keeps_each_task(start: Callable[..., Rounds]) -> None:
    capacity = 2500
    rounds = start(NamedTasks(("one", "two", "three", "four")), pool_capacity=capacity)
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() == ["four", "one"])
    # Many more tasks wait in the pool, each with the rewards of a whole review window.
    others = {f"{index:064x}-task-{index}": [0.123456789012345] * 32 for index in range(capacity)}
    pool = rounds.progress()["pool"]
    rounds.change_progress(pool={**pool, "tasks": {**pool["tasks"], **others}, "queue": [*pool["queue"], *others]})
    before = rounds.progress()
    assert len(json.dumps(before)) > 1.5 * MAX_STATE_VALUE_BYTES
    first, second = before["job"]["tasks"], pool["queue"]
    rounds.end_job({"four": (1.0,), "one": (0.0,)})
    # Stop after the second piece of the first save, and then between two saves.
    for count in (2, 9):
        rounds.stop_after("PUT", "/state/src/progress", count)
        rounds.step()
    rounds.step()
    after = rounds.progress()["pool"]
    assert rounds.stops == 2 and after["jobs"] == 1
    assert after["tasks"] == {**{task: [] for task in second}, **others, first[0]: [1.0], first[1]: [0.0]}
    assert rounds.progress()["job"]["tasks"] == second and after["queue"] == [*others, *first]


# ------------------------------------------------------------------------------------------- the generation service


#: The calls of a round, in order, with bad answers to each one and what the round says of them.
BAD_ANSWERS = {
    "runs": ((503, "answered 503"), ("<html>not JSON</html>", "answered no JSON")),
    "run": (
        (502, "answered 502"),
        ('{"id": "another", "state": "running"}', "returned another run"),
        ('{"id": "run-1", "state": "sleeping"}', "is not a run"),
    ),
    "publications": (
        (500, "answered 500"),
        ('{"publications": [{"run_id": "run-9"}], "next": null}', "belongs to another run"),
        ('{"publications": []}', "an incomplete page"),
    ),
    "archive": ((503, "answered 503"), (410, "has no download: 410"), ("no archive", "is not a task")),
}


@pytest.mark.integration
def test_a_service_that_is_down_or_answers_garbage_is_asked_again(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one", "two"))
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    for call, answers in BAD_ANSWERS.items():
        for answer, reason in answers:
            rounds.platform.answers[call] = answer
            assert reason in rounds.step().stdout, (call, answer)
            assert rounds.job() is None and "at" in (rounds.resume() or {}), (call, answer)
        del rounds.platform.answers[call]
    drain(rounds, lambda: rounds.job() is not None)
    assert rounds.job() == ["one", "two"] and len(service.started) == 1


@pytest.mark.integration
def test_a_service_that_is_down_does_not_stop_the_training(start: Callable[..., Rounds]) -> None:
    rounds = start(NamedTasks(("one", "two"), polls_to_end=100))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.settle()
    rounds.platform.answers["run"] = 503
    rounds.end_job({"one": (1.0,), "two": (0.0,)})
    rounds.step()
    assert rounds.progress()["jobs"] == 2 and rounds.progress()["runs"][0]["taken"] == ["run-1-one", "run-1-two"]


@pytest.mark.integration
def test_a_start_whose_answer_was_lost_finds_its_run_and_a_changed_spec_gets_a_new_one(
    start: Callable[..., Rounds],
) -> None:
    service = MemoryGenerationService()
    rounds = start(service)
    rounds.platform.answers["lost start"] = 1
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    assert len(service.started) == 1
    # The request ID of the next window's first attempt has another body.
    refuse = [True]
    original = service.start

    async def conflicting(**body: Any):
        if refuse.pop() if refuse else False:
            raise RefusedError("POST /runs", 409, "the request ID has another body")
        return await original(**body)

    service.start = conflicting  # type: ignore[method-assign]
    rounds.accept(*failed_window("c", "d"))
    drain(rounds, lambda: len(service.started) == 2)
    (source,) = service.started[1]["sources"]  # type: ignore[misc]
    assert service.started[1]["request_id"] == start_request_id("tw-ours", source, 1)


@pytest.mark.integration
@pytest.mark.parametrize("start_was", ["accepted", "refused"])
def test_a_start_goes_out_as_it_was_after_retention_removed_its_records(
    start: Callable[..., Rounds], start_was: str
) -> None:
    service = NamedTasks(("one", "two"))
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    if start_was == "accepted":
        # The fourth save has the ID of the run. It stops before the value that makes it count.
        rounds.stop_after("PUT", "/state/src/progress", 7)
    else:
        rounds.platform.answers["runs"] = 429
    rounds.step()
    assert len(service.started) == (1 if start_was == "accepted" else 0)
    assert rounds.progress()["runs"] == [] and len(rounds.progress()["starts"]) == 1
    assert len(rounds.state_keys("source-")) == len(rounds.state_keys("records-")) == 1
    rounds.forget_records()
    rounds.platform.answers.pop("runs", None)
    drain(rounds, lambda: rounds.job() is not None)
    assert len(service.started) == 1 and rounds.job() == ["one", "two"]
    (source,) = service.started[0]["sources"]  # type: ignore[misc]
    assert sorted(source["files"]) == ["a-report/session.json", "b-report/session.json"]
    # The documents of the window go once its run ended and its tasks are registered.
    assert rounds.progress()["windows"] == {} and rounds.state_keys("source-") == rounds.state_keys("records-") == []


@pytest.mark.integration
def test_a_registration_without_an_answer_waits_for_its_archives_alone(start: Callable[..., Rounds]) -> None:
    rounds = start(NamedTasks(("one", "two"), ("three", "four"), polls_to_end=1), pool_capacity=9)
    rounds.accept(*failed_window("a", "b", "c", "d"))
    # Reef keeps the first tasks, and the script does not get the answer.
    rounds.stop_after("POST", "/tasks")
    rounds.step()
    rounds.platform.answers["run-1-one"] = 503
    drain(rounds, lambda: rounds.job() is not None)
    assert sorted(rounds.job() or []) == ["four", "three"]
    (waiting,) = rounds.progress()["batches"]
    assert [task["name"] for task in waiting["publications"]] == ["one", "two"] and "at" in (rounds.resume() or {})
    assert [*rounds.progress()["windows"]] == ["0"]
    del rounds.platform.answers["run-1-one"]
    drain(rounds, lambda: len(rounds.accepted()) == 4)
    owned = rounds.dispatcher.data.store.query("traffic", ItemFilter(kind="task"), content=False)
    assert sorted(task_name(item.item_id) for item in owned) == ["four", "one", "three", "two"]


@pytest.mark.integration
def test_a_registered_task_names_the_records_of_its_session(start: Callable[..., Rounds], tmp_path: Path) -> None:
    window = [record for name in ("a", "team/b") for record in session(name, 0.0)]
    rounds = start(MemoryGenerationService())
    rounds.accept(*window)
    drain(rounds, lambda: len(rounds.accepted()) == 2)
    store = rounds.dispatcher.data.require_store()
    found = {}
    for item in store.query("traffic", ItemFilter(kind="task"), content=False):
        # The digest covers the name of the directory.
        copy = tmp_path / "read" / task_name(item.item_id)
        shutil.copytree(store.task_path(item), copy)
        found[copy.name] = read_harbor_task(copy)
    assert {task.source_agent_record_ids for task in found.values()} == {
        ("a-call-0", "a-call-1", "a-report"),
        ("team/b-call-0", "team/b-call-1", "team/b-report"),
    }


@pytest.mark.integration
def test_a_refused_start_is_tried_again_and_ends_after_its_last_failure(start: Callable[..., Rounds]) -> None:
    service = MemoryGenerationService()
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    rounds.platform.answers["runs"] = 429
    for _ in range(3):
        rounds.step()
    # A full workspace is no failure of the window.
    assert rounds.progress()["starts"][0]["failures"] == 0
    rounds.platform.answers["runs"] = 400
    for failures in range(1, 9):
        rounds.change_progress(starts=[{**rounds.progress()["starts"][0], "after": 0.0}])
        rounds.step()
        assert rounds.progress()["starts"][0]["failures"] == failures
    rounds.change_progress(starts=[{**rounds.progress()["starts"][0], "after": 0.0}])
    assert "9 of 9" in rounds.step().stdout
    assert rounds.progress()["starts"] == [] and "new_records" in (rounds.resume() or {})


@pytest.mark.integration
def test_a_run_that_ended_without_a_task_starts_again_with_a_new_request(start: Callable[..., Rounds]) -> None:
    service = NamedTasks((), ("one", "two"), end_state="failed")
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    rounds.step()
    (again,) = rounds.progress()["starts"]
    assert (again["attempt"], again["failures"]) == (1, 1) and rounds.progress()["runs"] == []
    rounds.step()
    assert len(service.started) == 1, "the next attempt waits"
    rounds.change_progress(starts=[{**again, "after": 0.0}])
    drain(rounds, lambda: rounds.job() is not None)
    # The second run failed too, after it published its tasks: they train.
    assert rounds.job() == ["one", "two"] and rounds.progress()["runs"] == []
    (source,) = service.started[1]["sources"]  # type: ignore[misc]
    assert service.started[1]["request_id"] == start_request_id("tw-ours", source, 1)


@pytest.mark.integration
def test_a_run_gives_its_tasks_over_several_rounds_and_a_stuck_one_is_cancelled(
    start: Callable[..., Rounds],
) -> None:
    service = MemoryGenerationService(polls_to_end=10**9, publish_per_read=1, stalled=True)
    rounds = start(service, window_sessions=3, stall_seconds=3600)
    rounds.accept(*failed_window("a", "b", "c"))
    drain(rounds, lambda: len(rounds.accepted()) == 3)
    assert len({*rounds.accepted()}) == 3 and service.cancelled == []
    (record,) = rounds.progress()["runs"]
    rounds.change_progress(runs=[{**record, "since": 0.0}])
    rounds.step()
    assert service.cancelled == ["run-1"]
    rounds.step()
    assert rounds.progress()["runs"] == []


# --------------------------------------------------------------------------------------------- attempts after a stop


PROGRESS = "/state/src/progress"
#: The stops of one run that builds and trains two tasks, in turn. Together the runs stop after each write of another
#: kind. Each save writes a piece of the progress, and then the value that names the pieces. After a stop between the two,
#: the state is that of the save before, so two such stops are enough.
RUNS_WITH_STOPS = (
    (
        Stop("PUT", "/state/src/call-"),
        Stop("PUT", PROGRESS, 2),
        Stop("PUT", PROGRESS, 14),
        Stop("PUT", "/state/src/name-"),
        Stop("POST", "/tasks", key="job-"),
    ),
    (
        Stop("PUT", "/state/src/source-"),
        Stop("PUT", PROGRESS, 4),
        Stop("PUT", PROGRESS, 14),
        Stop("PUT", "/state/src/name-", 2),
        Stop("POST", "/train"),
    ),
    (
        Stop("PUT", "/state/src/records-"),
        Stop("PUT", PROGRESS, 6),
        Stop("POST", "/evaluations", 3),
        Stop("PUT", PROGRESS, 4),
    ),
    (
        Stop("PUT", PROGRESS),
        Stop("PUT", PROGRESS, 8),
        Stop("PUT", PROGRESS, 12),
        Stop("PUT", PROGRESS, 4),
    ),
    (
        Stop("POST", "/tasks", key="tasks-"),
        Stop("DELETE", "/state/src/"),
        Stop("POST", "/resume", 2),
        Stop("PUT", PROGRESS, 8),
    ),
    (
        Stop("PUT", PROGRESS, 10),
        Stop("DELETE", "/state/src/", 2),
        Stop("POST", "/resume", 3),
    ),
    (
        Stop("PUT", PROGRESS, 12),
        Stop("POST", "/evaluations"),
    ),
    (
        Stop("PUT", PROGRESS, 14),
        Stop("POST", "/resume"),
    ),
    # Between the two writes of a save: of the one before the start of the run, and of the one that has its ID.
    (
        Stop("PUT", PROGRESS, 3),
        Stop("PUT", PROGRESS, 3),
    ),
)


@pytest.mark.integration
@pytest.mark.parametrize("stops", RUNS_WITH_STOPS)
def test_an_attempt_after_a_stop_makes_each_run_task_and_job_once(
    start: Callable[..., Rounds], stops: tuple[Stop, ...]
) -> None:
    service = NamedTasks(("one", "two"))
    rounds = start(service)
    rounds.accept(*failed_window("a", "b"))
    rounds.script_stops.add(*stops)
    drain(
        rounds,
        lambda: rounds.stops == len(stops) and rounds.job() is not None and rounds.progress()["job"]["filed"],
    )
    rounds.settle()
    assert len(service.started) == 1 and rounds.job() == ["one", "two"]
    assert len(rounds.component.submitted) == 1 and rounds.accepted() == ["one", "two"]
    owned = rounds.dispatcher.data.store.query("traffic", ItemFilter(kind="task"), content=False)
    assert sorted(task_name(item.item_id) for item in owned) == ["one", "two"]


@pytest.mark.integration
def test_the_attempt_after_a_stop_proposes_the_trained_artifact_again(start: Callable[..., Rounds]) -> None:
    rounds = start(NamedTasks(("one", "two")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.settle()
    first = rounds.serving()
    rounds.end_job({"one": (1.0,), "two": (0.0,)})
    rounds.stop_after("POST", "/resume")
    rounds.step()
    assert rounds.stops == 1 and rounds.serving() == first
    rounds.step()
    assert rounds.serving() != first and rounds.progress()["pool"]["jobs"] == 1


# ------------------------------------------------------------------------------------------------------- the config


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    folders=st.lists(st.sampled_from(["folder-a", "folder-b", "other"]), min_size=1, unique=True),
    data=st.binary(max_size=256),
)
@example(folders=["folder-b", "other", "folder-a"], data=b"\xff\x00")
def test_source_names_are_deduplicated_in_first_use_order_and_keep_binary_task_data(folders, data) -> None:
    task = replace(
        task_for("one", "folder-a", 9001),
        files={**task_for("one", "folder-a", 9001).files, "data/raw.bin": data},
        metadata={"difficulty": "hard"},
        source_agent_record_ids=tuple(folders),
    )
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        directory = write_harbor_task(task, tmp_path)
        name_source_records(directory, {"folder-a": ["shared", "a-report"], "folder-b": ["shared", "b-report"]})
        known = [name[-1] + "-report" for name in folders if name != "other"]
        named = ("shared", *known) if known else ()
        assert read_harbor_task(directory) == replace(task, source_agent_record_ids=named)
        # Neither names a source.
        for text in ('version = "1.0"\n', "not = [toml"):
            (directory / "task.toml").write_text(text)
            name_source_records(directory, {})
            assert (directory / "task.toml").read_text() == text


class Trickle(BaseHTTPRequestHandler):
    """Answers ``/whole`` at once. Else it answers with a byte every 0.05 seconds, without an end: the headers for
    ``/headers``, else the body, with the status that the path names."""

    def do_GET(self) -> None:
        if self.path == "/whole":
            self.send_response(200)
            self.end_headers()
            return
        if self.path != "/headers":
            self.send_response(int(self.path.strip("/")))
            self.end_headers()
        with contextlib.suppress(OSError):
            while True:
                self.wfile.write(b"x")
                time.sleep(0.05)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def trickle_port(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """The port of a ``Trickle`` server on 127.0.0.1, for calls with a deadline of 0.5 seconds."""
    monkeypatch.setattr(service_module, "CALL_TIMEOUT_SECONDS", 0.5)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


@pytest.mark.integration
def test_each_slow_reply_releases_its_timer_and_the_same_service_can_fetch_again(trickle_port: int) -> None:
    before = signal.getsignal(signal.SIGALRM)
    url = f"http://127.0.0.1:{trickle_port}"
    service = service_module.GenerationService(url, "token")
    for path in ("200", "404", "headers"):
        started = time.monotonic()
        with pytest.raises(service_module.ServiceDownError, match="no complete answer after"):
            service.fetch(f"{url}/{path}", {})
        assert time.monotonic() - started < 10
        assert service.fetch(f"{url}/whole", {})[0] == 200
        assert signal.getsignal(signal.SIGALRM) is before and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


@pytest.mark.integration
def test_a_slow_address_exhausts_one_request_budget_and_new_calls_can_recover(
    trickle_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = signal.getsignal(signal.SIGALRM)
    connected = []

    class FirstAddressHangs(socket.socket):
        def connect(self, address: Any) -> None:
            connected.append(address[0])
            if address[0] == "192.0.2.1":
                time.sleep(30)
            super().connect(address)

    # The second address of the host answers. The call has no time left to ask it.
    found = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, trickle_port)) for host in ("192.0.2.1", "127.0.0.1")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: found)
    monkeypatch.setattr(socket, "socket", FirstAddressHangs)
    url = f"http://service.test:{trickle_port}"
    service = service_module.GenerationService(url, "token")
    with pytest.raises(service_module.ServiceDownError, match="no complete answer after"):
        service.fetch(f"{url}/whole", {})
    assert connected == ["192.0.2.1"]
    found.pop(0)
    assert service.fetch(f"{url}/whole", {})[0] == 200

    assert connected == ["192.0.2.1", "127.0.0.1"]
    assert signal.getsignal(signal.SIGALRM) is previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(blob=st.binary(max_size=100))
def test_tree_digests_match_reef_after_edits_link_rejection_and_restoration(blob) -> None:
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        task = write_harbor_task(task_for("one", "a-report", 9001), tmp_path)
        for path in ("a-b", "a/b"):
            (task / path).parent.mkdir(exist_ok=True)
            (task / path).write_text(path)
        (task / "a-b").chmod(0o755)
        digest = task_directory_digest(task)
        assert service_module.directory_digests(task) == (digest.hexdigest(), digest.content.hexdigest())
        (task / "link").symlink_to("a-b")
        with pytest.raises(ValueError, match="not a file"):
            service_module.directory_digests(task)

        (task / "link").unlink()
        (task / "a-b").write_bytes(b"\x00" + blob)
        changed = task_directory_digest(task)
        assert service_module.directory_digests(task) == (changed.hexdigest(), changed.content.hexdigest())
        assert changed.hexdigest() != digest.hexdigest()
        (task / "a-b").write_text("a-b")
        assert service_module.directory_digests(task) == (digest.hexdigest(), digest.content.hexdigest())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "missing"), [({"service_url": ""}, "service_url"), ({"spec": None, "generator": ""}, "spec, generator")]
)
def test_a_run_without_a_required_key_ends_in_its_first_round_with_the_reason(
    start: Callable[..., Rounds], config: dict[str, Any], missing: str
) -> None:
    service = NamedTasks(("one",))
    rounds = start(service, **config)
    rounds.step()
    state, reason = rounds.run_state()
    assert state == "finished" and reason is not None and reason.startswith(f"config needs {missing}: ")


@pytest.mark.property
def test_pool_retries_every_surviving_task_in_original_order() -> None:
    tasks = {"a": "b1", "b": "b1", "c": "b2", "d": "b2"}
    rule = ReviewRule(0, 2, 0.2, 0.8, 0.0)
    for size in range(1, len(tasks) + 1):
        batch = list(tasks)[:size]
        for lost_count in range(size + 1):
            for lost in combinations(batch, lost_count):
                value = Pool.empty()
                pool = Pool(value, rule)
                for name, benchmark in tasks.items():
                    pool.add(name, benchmark)
                assert pool.take(size) == batch
                pool.give_back(batch, lost)
                kept = {k: v for k, v in tasks.items() if k not in lost}
                assert value["queue"] == list(value["tasks"]) == list(kept)
                assert value["benchmarks"] == kept
                restored = Pool(json.loads(json.dumps(value)), rule)
                assert restored.take(len(kept) + 1) == []
                assert restored.take(len(kept)) == list(kept)


@pytest.mark.integration
@pytest.mark.parametrize("change", ["deleted", "held out"])
@pytest.mark.parametrize("with_benchmarks", [True, False])
def test_the_run_goes_on_when_a_person_takes_a_task_of_the_pool(
    start: Callable[..., Rounds], change: str, with_benchmarks: bool
) -> None:
    rounds = start(NamedTasks(("one", "two", "three")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.end_job(dict.fromkeys(rounds.job(), (1.0, 0.0)))
    taken = rounds.progress()["job"]["tasks"][0]
    if not with_benchmarks:
        # Simulate state written before pool benchmarks were tracked.
        pool_state = dict(rounds.progress()["pool"])
        pool_state.pop("benchmarks", None)
        rounds.change_progress(pool=pool_state)
    store = rounds.dispatcher.data.require_store()
    if change == "deleted":
        assert store.delete(SCENARIO, taken)
    else:
        store.join_set(SCENARIO, "benchmark", "held-out", [taken])
        store.holds.hold(SCENARIO, SCENARIO, "benchmark", "held-out", "eval")
    rounds.step()
    progress = rounds.progress()
    assert progress["job"]["filed"] is True
    assert taken not in progress["job"]["tasks"]
    assert taken not in progress["pool"]["tasks"]
    assert taken not in progress["pool"]["queue"]
    assert taken not in progress["pool"].get("benchmarks", {})
    assert len(progress["job"]["tasks"]) == 2


@pytest.mark.integration
def test_a_task_removed_from_its_original_benchmark_is_kept_when_still_registrable(
    start: Callable[..., Rounds],
) -> None:
    rounds = start(NamedTasks(("one", "two", "three")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.end_job(dict.fromkeys(rounds.job(), (1.0, 0.0)))
    gone, kept = [*rounds.progress()["pool"]["queue"], *rounds.progress()["job"]["tasks"]][:2]
    store = rounds.dispatcher.data.require_store()
    # Remove the kept task from its recorded benchmark while deleting another task in the same job.
    store.update(SCENARIO, [kept], {"benchmarks": []})
    assert store.delete(SCENARIO, gone)
    rounds.step()
    progress = rounds.progress()
    assert progress["job"]["filed"] is True
    assert gone not in progress["job"]["tasks"]
    assert gone not in progress["pool"]["tasks"]
    assert kept in progress["job"]["tasks"]
    assert kept in progress["pool"]["tasks"]
    assert len(progress["job"]["tasks"]) == 2


@pytest.mark.integration
@pytest.mark.parametrize("change", ["deleted", "held out"])
def test_a_replayed_probe_key_drops_a_task_that_became_unavailable(start: Callable[..., Rounds], change: str) -> None:
    rounds = start(NamedTasks(("one", "two", "three")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.end_job(dict.fromkeys(rounds.job(), (1.0, 0.0)))
    # Simulate state written before pool benchmarks were tracked so the probe key is reused on retry.
    pool_state = dict(rounds.progress()["pool"])
    pool_state.pop("benchmarks", None)
    rounds.change_progress(pool=pool_state)
    first, second = [*rounds.progress()["pool"]["queue"], *rounds.progress()["job"]["tasks"]][:2]
    next_number = rounds.progress()["jobs"]
    store = rounds.dispatcher.data.require_store()
    store.join_set(SCENARIO, "benchmark", "held-out", [second])
    store.holds.hold(SCENARIO, SCENARIO, "benchmark", "held-out", "eval")
    rounds.script_stops.waiting.clear()
    rounds.script_stops.add(Stop("POST", "/tasks", count=1, key=f"job-{next_number}-check-0"))
    rounds.step()
    assert rounds.stops == 1
    assert rounds.progress()["job"] == {"number": next_number, "tasks": [first, second], "filed": False}
    if change == "deleted":
        assert store.delete(SCENARIO, first)
    else:
        store.join_set(SCENARIO, "benchmark", "held-out-first", [first])
        store.holds.hold(SCENARIO, SCENARIO, "benchmark", "held-out-first", "eval")
    assert store.holds.release(SCENARIO, SCENARIO, "benchmark", "held-out", "eval")
    rounds.step()
    progress = rounds.progress()
    assert progress["job"]["filed"] is True
    assert first not in progress["job"]["tasks"]
    assert first not in progress["pool"]["tasks"]
    assert second in progress["job"]["tasks"]
    assert second in progress["pool"]["tasks"]
    assert len(progress["job"]["tasks"]) == 2


@pytest.mark.integration
def test_a_job_whose_tasks_are_all_deleted_waits_for_new_tasks(start: Callable[..., Rounds]) -> None:
    rounds = start(NamedTasks(("one", "two")))
    rounds.accept(*failed_window("a", "b"))
    drain(rounds, lambda: rounds.job() is not None)
    rounds.end_job(dict.fromkeys(rounds.job(), (1.0, 0.0)))
    store = rounds.dispatcher.data.require_store()
    for task in rounds.progress()["job"]["tasks"]:
        assert store.delete(SCENARIO, task)
    rounds.step()
    assert rounds.progress()["job"] is None
    assert rounds.progress()["pool"]["tasks"] == {}
    assert rounds.progress()["pool"]["queue"] == []
    assert "new_records" in (rounds.resume() or {})


@pytest.mark.integration
def test_the_token_of_the_round_does_not_go_to_the_generation_service(start: Callable[..., Rounds]) -> None:
    service = NamedTasks(("one",))
    with pytest.raises(AssertionError, match="a name that starts with REEF_ is Reef's"):
        start(service, token_env="REEF_RECIPE_TOKEN").step()
    assert service.started == []
