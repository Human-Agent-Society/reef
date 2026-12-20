"""TrafficTaskGenerator: the failed sessions of a round go to a generation run, and the runs' tasks come back as
they pass, across rounds."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.recipes.continual_envs.support import MemoryGenerationService, session
from tests.support.task_service_stubs import generator_state, task_for

from recipes.beta.continual_envs import TrafficGeneratorSettings, TrafficTaskGenerator
from recipes.beta.continual_envs import generator as generator_module
from recipes.beta.continual_envs.sessions import record_files, traffic_sessions
from reef.core.plugins import PluginConfigError
from reef.core.tasks import read_harbor_task, write_harbor_task
from reef.protocol.records import AgentRecord
from reef.samples.generated_tasks.generator import FailedTask, HeldOutTask, RejectedTask, RolledOutTask
from reef.samples.generator.harbor import OracleResult
from reef.samples.generator.inputs import TaskGenerationRequest

SETTINGS = {"service_url": "https://console.example", "spec": "terminal-failures", "generator": "tw-ours"}


def traffic_generator(tmp_path: Path, service: MemoryGenerationService, **changes: object) -> TrafficTaskGenerator:
    settings = TrafficGeneratorSettings(**{**SETTINGS, "poll_seconds": 0.001, "oracle_check": False, **changes})
    return TrafficTaskGenerator(service, settings, generator_state(tmp_path / "state"))


def request(*records, generation: int = 0) -> TaskGenerationRequest:
    return TaskGenerationRequest(tuple(records), "terminal work", generation=generation)


def test_the_failed_sessions_go_to_one_run_and_its_tasks_carry_their_sessions(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=3)
    generator = traffic_generator(tmp_path, service, params={"per_failure": 2})
    records = (*session("a", 0.0), *session("b", 1.0), *session("c", 0.5), *session("d", None))
    tasks = asyncio.run(generator.generate(request(*records, generation=4)))
    (started,) = service.started
    assert (started["spec"], started["generator"], started["params"]) == (
        "terminal-failures",
        "tw-ours",
        {"per_failure": 2},
    )
    (source,) = started["sources"]
    # A session is a failure at a score of at most 0.5; one with no score is not a failure.
    assert (source["name"], source["kind"], source["id"]) == ("traffic", "records", "generation-00004")
    assert sorted(source["files"]) == ["a-report/session.json", "c-report/session.json"]
    assert [task.source_agent_record_ids for task in tasks] == [
        ("a-call-0", "a-call-1", "a-report"),
        ("c-call-0", "c-call-1", "c-report"),
    ]
    assert service.reads["run-1"] == 3
    record = json.loads(generator.state.read("run/00004"))
    assert record == {
        "run_id": "run-1",
        "request_id": generator_module.start_request_id("tw-ours", source, 0),
        "attempt": 0,
        "stage": "tasks",
    }
    assert started["request_id"] == record["request_id"]


def test_distinct_report_ids_keep_their_sources_after_a_round_trip(tmp_path: Path) -> None:
    names = ["team/a", "team/b", "測試", "a" * 256, "reef-id-literal", "plain"]
    service = MemoryGenerationService()
    records = [record for name in names for record in session(name, 0.0)]
    tasks = asyncio.run(traffic_generator(tmp_path, service).generate(request(*records)))
    assert {task.source_agent_record_ids for task in tasks} == {
        (f"{name}-call-0", f"{name}-call-1", f"{name}-report") for name in names
    }
    files = service.started[0]["sources"][0]["files"]
    assert "plain-report/session.json" in files
    assert len(files) == len(names) and all(path.count("/") == 1 for path in files)


def test_a_task_keeps_the_records_of_its_sessions_and_drops_the_other_names(tmp_path: Path) -> None:
    class OtherNames(MemoryGenerationService):
        async def download_task(self, published, directory):
            task = read_harbor_task(await super().download_task(published, directory))
            other_names = (*task.source_agent_record_ids, "env-mined-1", "another-report")
            return write_harbor_task(replace(task, source_agent_record_ids=other_names), directory / "named")

    generator = traffic_generator(tmp_path, OtherNames())
    (task,) = asyncio.run(generator.generate(request(*session("a", 0.0), generation=1)))
    assert task.source_agent_record_ids == ("a-call-0", "a-call-1", "a-report")


def test_a_window_whose_payloads_come_back_in_another_key_order_sends_the_same_request_id(tmp_path: Path) -> None:
    records = session("a", 0.0)
    reordered = tuple(AgentRecord.from_json(json.loads(json.dumps(r.to_json(), sort_keys=True))) for r in records)
    request_ids = []
    for window in (records, reordered):
        files, _ = record_files(traffic_sessions(window), 10**9)
        source = {"name": "traffic", "kind": "records", "id": "generation-00001", "files": files}
        request_ids.append(generator_module.start_request_id("tw-ours", source, 0))
    assert request_ids[0] == request_ids[1]


def test_two_runs_that_publish_one_task_name_each_deliver_their_revision(tmp_path: Path) -> None:
    class OneName(MemoryGenerationService):
        async def start(self, **body):
            run = await super().start(**body)
            (name,) = self.tasks[run.run_id]
            self.sources["same__task"] = self.sources.pop(name)
            self.tasks[run.run_id] = ("same__task",)
            return run

    generator = traffic_generator(tmp_path, OneName())
    first = asyncio.run(generator.generate(request(*session("a", 0.0), generation=0)))
    second = asyncio.run(generator.generate(request(*session("a", 0.0), generation=1)))
    assert [task.name for task in first + second] == ["same__task", "same__task"]


def test_a_round_with_no_failure_starts_no_run(tmp_path: Path) -> None:
    service = MemoryGenerationService()
    assert asyncio.run(traffic_generator(tmp_path, service).generate(request(*session("a", 1.0)))) == ()
    assert service.started == []


def test_a_restart_collects_from_the_run_of_its_generation(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=2)
    first = traffic_generator(tmp_path, service)
    # The first process started the run of generation 1, and stopped before it collected.
    asyncio.run(first.started_run(1, {"a-report/session.json": "{}"}))
    first.state.write("sessions/00001", json.dumps({"a-report": ["a-call-0", "a-call-1", "a-report"]}))
    # The next process reads the same state: the round of generation 1 again starts no second run.
    again = traffic_generator(tmp_path, service)
    tasks = asyncio.run(again.generate(request(*session("a", 0.0), generation=1)))
    assert len(service.started) == 1 and len(tasks) == 1


def test_a_start_whose_answer_was_lost_gets_its_run_again_and_another_window_gets_its_own(tmp_path: Path) -> None:
    class LostReply(MemoryGenerationService):
        lost = False

        async def start(self, **body):
            run = await super().start(**body)
            if not self.lost:
                self.lost = True
                raise generator_module.GenerationServiceError("POST /runs did not reach the generation service")
            return run

    service = LostReply()
    first = request(*session("a", 0.0), generation=2)
    with pytest.raises(generator_module.GenerationServiceError):
        asyncio.run(traffic_generator(tmp_path / "first", service).generate(first))
    # Another scenario's window of the same generation starts its own run.
    asyncio.run(traffic_generator(tmp_path / "other", service).generate(request(*session("b", 0.0), generation=2)))
    # The restart sends the same request ID, and the service gives the run that the lost answer named.
    (task,) = asyncio.run(traffic_generator(tmp_path / "first", service).generate(first))
    assert task.source_agent_record_ids == ("a-call-0", "a-call-1", "a-report")
    assert len(service.started) == 2 and service.receipts[service.started[0]["request_id"]] == "run-1"


def test_two_callers_of_one_attempt_share_one_run(tmp_path: Path) -> None:
    async def scenario() -> list[tuple]:
        window = request(*session("a", 0.0))
        return await asyncio.gather(
            traffic_generator(tmp_path / "one", service).generate(window),
            traffic_generator(tmp_path / "two", service).generate(window),
        )

    service = MemoryGenerationService(polls_to_end=2)
    first, second = asyncio.run(scenario())
    assert len(service.started) == 1 and [task.name for task in first] == [task.name for task in second]


def test_an_older_start_record_without_a_run_needs_its_verified_run_id(tmp_path: Path) -> None:
    service = MemoryGenerationService()
    generator = traffic_generator(tmp_path, service)
    generator.state.write("starting/00002", json.dumps({"requested_at": 1000.0}))
    window = request(*session("a", 0.0), generation=2)
    with pytest.raises(generator_module.OlderStartError, match="older start record"):
        asyncio.run(generator.generate(window))
    assert service.started == []
    # The start of generation 2 waits for an operator, and does not stop a later generation.
    assert len(asyncio.run(generator.generate(request(*session("b", 0.0), generation=3)))) == 1
    assert generator.state.read("pending/00002") is not None and len(service.started) == 1
    run = asyncio.run(
        service.start(
            request_id="older",
            spec="s",
            generator="g",
            sources=[{"files": {"a-report/session.json": "{}"}}],
            params={},
            targets={},
        )
    )
    # An operator writes the run record of an older version.
    generator.state.write("run/00002", json.dumps({"run_id": run.run_id}))
    assert len(asyncio.run(generator.generate(window))) == 1 and len(service.started) == 2
    assert generator.state.read("pending/00002") is None


def test_a_conflict_after_a_config_change_ends_the_attempt_and_the_next_one_starts_a_run(tmp_path: Path) -> None:
    class LostReply(MemoryGenerationService):
        lost = False

        async def start(self, **body):
            run = await super().start(**body)
            if not self.lost:
                self.lost = True
                raise generator_module.GenerationServiceError("POST /runs did not reach the generation service")
            return run

    service = LostReply()
    window = request(*session("a", 0.0), generation=2)
    with pytest.raises(generator_module.GenerationServiceError):
        asyncio.run(traffic_generator(tmp_path, service).generate(window))
    # The spec changed: the same request ID with another body is refused, and that ends the attempt.
    changed = traffic_generator(tmp_path, service, spec="terminal-failures@2")
    with pytest.raises(generator_module.GenerationServiceError, match="409"):
        asyncio.run(changed.generate(window))
    assert changed.state.read("attempt/00002") == json.dumps({"attempt": 1})
    # The stage's next attempt of generation 2 starts a run of the new spec.
    assert len(asyncio.run(changed.generate(window))) == 1
    assert len(service.started) == 2 and service.started[-1]["spec"] == "terminal-failures@2"


def test_a_plain_failure_whose_text_names_a_refusal_does_not_end_the_attempt(tmp_path: Path) -> None:
    class RefusedInTextOnly(MemoryGenerationService):
        async def start(self, **body):
            raise generator_module.GenerationServiceError("POST /runs was refused (409): the proxy refused it")

    generator = traffic_generator(tmp_path, RefusedInTextOnly())
    with pytest.raises(generator_module.GenerationServiceError, match="was refused"):
        asyncio.run(generator.generate(request(*session("a", 0.0), generation=2)))
    # Only a typed refusal ends the attempt: the text of a plain failure does not.
    assert generator.state.read("attempt/00002") is None


@pytest.mark.parametrize(
    ("failure", "kept"),
    [
        (generator_module.GenerationServiceError("POST /runs answered 503: the Cell restarts"), True),
        # The text of a failure that can pass does not make it a refusal or a full workspace.
        (
            generator_module.GenerationServiceError("POST /runs answered 503: the proxy says it was refused (400)"),
            True,
        ),
        (generator_module.GenerationRefusedError("POST", "/runs", 400, "no such spec"), False),
    ],
)
def test_a_pending_start_of_an_earlier_generation_neither_stops_nor_holds_a_later_one(
    tmp_path: Path, failure: Exception, kept: bool
) -> None:
    class FailingStart(MemoryGenerationService):
        async def start(self, **body):
            if body["sources"][0]["id"] == "generation-00002":
                raise failure
            return await super().start(**body)

    service = FailingStart(polls_to_end=3)
    generator = traffic_generator(tmp_path, service, min_tasks=8)
    generator.state.write("pending/00002", json.dumps({"x-report/session.json": "{}"}))
    tasks = asyncio.run(generator.generate(request(*session("b", 0.0), generation=3)))
    # Generation 3 returns once its own run ended, with fewer than min_tasks: the start of generation 2 is no work
    # that it waits for.
    assert len(tasks) == 1 and service.reads["run-1"] == 3
    assert (generator.state.read("pending/00002") is not None) == kept


@pytest.mark.parametrize("end_state", ["failed", "cancelled"])
def test_a_run_that_did_not_finish_still_gives_the_tasks_that_it_published(tmp_path: Path, end_state: str) -> None:
    generator = traffic_generator(tmp_path, MemoryGenerationService(end_state=end_state))
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), generation=5)))
    assert len(tasks) == 1
    # A later attempt of the generation, which did not keep the task, collects it again from the same run.
    assert asyncio.run(generator.generate(request(*session("a", 0.0), generation=5))) == tasks
    assert len(generator.service.started) == 1 and generator.state.read("done/00005") is None
    # The next generation finds the task kept: the run is done.
    assert asyncio.run(generator.generate(request(*session("b", 1.0), generation=6))) == ()
    assert generator.state.read("done/00005") == json.dumps({"state": end_state})


def test_a_run_that_failed_before_it_published_fails_the_attempt_and_the_next_one_starts_a_run(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(generator_module, "FAILED_START_SECONDS", 0.0)
    service = MemoryGenerationService(end_state="failed")
    generator = traffic_generator(tmp_path, service)
    original = service.published_tasks

    async def nothing_while_failed(run_id: str, stage: str):
        return () if service.ended.get(run_id) == "failed" else await original(run_id, stage)

    service.published_tasks = nothing_while_failed
    with pytest.raises(RuntimeError, match="ended failed"):
        asyncio.run(generator.generate(request(*session("a", 0.0), generation=2)))
    # The next attempt of the same window has a new request ID, so the service starts a new run.
    assert generator.state.read("attempt/00002") == json.dumps({"attempt": 1})
    service.end_state = "finished"
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), generation=2)))
    assert len(service.started) == 2 and len(tasks) == 1
    assert service.started[0]["request_id"] != service.started[1]["request_id"]
    assert json.loads(generator.state.read("run/00002"))["attempt"] == 1


def test_a_generation_returns_once_min_tasks_passed_and_the_run_goes_on_into_the_next_round(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=10**9, publish_per_read=1)
    generator = traffic_generator(tmp_path, service, min_tasks=2)
    failures = [record for name in "abcd" for record in session(name, 0.0)]
    first = asyncio.run(generator.generate(request(*failures, generation=0)))
    # Two of the four tasks passed: the round takes them, and the run works on.
    assert len(first) == 2 and service.cancelled == [] and generator.state.read("done/00000") is None
    # The next round has its own run, and gets the first run's next tasks too; none is delivered twice.
    second = asyncio.run(generator.generate(request(*session("e", 0.0), generation=1)))
    assert len(service.started) == 2 and len(second) >= 2
    names = [task.name for task in first + second]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("stop", ["deadline", "error"])
def test_a_generation_that_stops_before_it_returns_leaves_its_tasks_to_the_next_call(
    tmp_path: Path, stop: str
) -> None:
    # The first look takes two tasks, and the call waits for a third. The run ends at its fourth read.
    service = MemoryGenerationService(polls_to_end=4, publish_per_read=2)
    failures = [record for name in "abcd" for record in session(name, 0.0)]
    if stop == "deadline":
        # The recipe's generation deadline cancels the call while it waits for the next look.
        generator = traffic_generator(tmp_path, service, min_tasks=3, poll_seconds=3600)
        with pytest.raises(TimeoutError):
            asyncio.run(asyncio.wait_for(generator.generate(request(*failures, generation=0)), 0.5))
    else:
        generator = traffic_generator(tmp_path, service, min_tasks=3)
        reads = service.run

        async def fail_at_the_second_look(run_id: str):
            if service.reads[run_id] == 1:
                raise generator_module.GenerationServiceError("GET /runs/run-1 failed: 502")
            return await reads(run_id)

        service.run = fail_at_the_second_look
        with pytest.raises(generator_module.GenerationServiceError):
            asyncio.run(generator.generate(request(*failures, generation=0)))
        service.run = reads
    # The next attempt, here after a restart, gets the tasks of the stopped call again, each once.
    generator = TrafficTaskGenerator(service, replace(generator.settings, poll_seconds=0.001), generator.state)
    tasks = asyncio.run(generator.generate(request(*failures, generation=0)))
    names = [task.name for task in tasks]
    assert names[:2] == ["fail-000000000000__task", "fail-000000000001__task"] and len(set(names)) == len(names)
    # The next generation finds them kept, and gets only the run's later tasks.
    later = asyncio.run(generator.generate(request(*session("e", 1.0), generation=1)))
    assert not {task.name for task in later} & set(names)
    assert len(generator.state.keys("delivered/")) == len(names)


def test_the_last_tasks_come_when_no_run_works(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=3)
    generator = traffic_generator(tmp_path, service, min_tasks=8)
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), *session("b", 0.0), generation=0)))
    # Fewer than min_tasks: the generation waits until the run ended, then takes what it published.
    assert len(tasks) == 2 and service.reads["run-1"] == 3
    # A round with no failure and no working run returns at once.
    assert asyncio.run(generator.generate(request(*session("c", 1.0), generation=1))) == ()
    assert generator.state.read("done/00000") is not None


def test_a_round_with_no_failure_takes_the_tasks_that_are_there_and_returns(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=100, publish_per_read=1)
    generator = traffic_generator(tmp_path, service, min_tasks=1)
    first = asyncio.run(generator.generate(request(*session("a", 0.0), *session("b", 0.0), generation=0)))
    # The run works on: a round with no failure looks once and takes the task that it published since.
    second = asyncio.run(generator.generate(request(*session("c", 1.0), generation=1)))
    assert len(first) == 1 and len(second) == 1 and service.reads["run-1"] == 2


def test_a_stuck_run_is_cancelled_and_gives_what_it_published(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=10**9, stalled=True)
    generator = traffic_generator(tmp_path, service, min_tasks=8, stall_seconds=0.01)
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0))))
    assert service.cancelled == ["run-1"] and len(tasks) == 1


def test_a_running_run_that_makes_progress_is_not_stuck(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=50)
    generator = traffic_generator(tmp_path, service, min_tasks=8, stall_seconds=0.005)
    asyncio.run(generator.generate(request(*session("a", 0.0))))
    assert service.cancelled == [] and service.reads["run-1"] == 50


def test_validation_runs_the_oracle_check_on_this_host(tmp_path: Path, monkeypatch) -> None:
    checked = []

    def oracle(path: Path, *, environment: str) -> OracleResult:
        checked.append((path.name, environment))
        return OracleResult(False, "the image did not build")

    monkeypatch.setattr(generator_module, "oracle_check", oracle)
    generator = traffic_generator(tmp_path, MemoryGenerationService(), oracle_check=True)
    result = asyncio.run(generator.validate(task_for("fail-000000000000__task", "a-report", 9001)))
    assert result.errors == ("the image did not build",) and checked == [("fail-000000000000__task", "docker")]
    unchecked = traffic_generator(tmp_path, MemoryGenerationService())
    assert asyncio.run(unchecked.validate(task_for("fail-000000000000__task", "a-report", 9001))).is_valid


def test_the_results_of_a_generation_are_kept_for_analysis(tmp_path: Path) -> None:
    generator = traffic_generator(tmp_path, MemoryGenerationService())
    task = task_for("fail-000000000000__task", "a-report", 9001)
    results = (
        RolledOutTask(task, (1.0, 0.0)),
        RejectedTask(task, "a duplicate"),
        HeldOutTask(task),
        FailedTask(task, "lost", True),
    )
    asyncio.run(generator.record_results(results, generation=3))
    assert [row["result"] for row in json.loads(generator.state.read("results/00003"))] == [
        "rolled_out",
        "rejected",
        "held_out",
        "failed",
    ]


def test_a_generation_that_ended_without_candidates_gives_its_offered_tasks_to_the_next_one(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=2, publish_per_read=2)
    generator = traffic_generator(tmp_path, service, min_tasks=2)
    failures = [record for name in "ab" for record in session(name, 0.0)]
    offered = [task.name for task in asyncio.run(generator.generate(request(*failures, generation=0)))]
    assert offered
    # The recipe never saved the candidates and ended generation 0 after its failed attempts: no task has a result.
    asyncio.run(generator.record_results((), generation=0))
    asyncio.run(generator.record_results((), generation=0))
    assert generator.state.keys("offered/") == ()
    later = asyncio.run(generator.generate(request(*session("c", 1.0), generation=1)))
    assert [task.name for task in later][: len(offered)] == offered, "the offered tasks go out again"
    assert generator.state.keys("delivered/") == ()


def test_the_config_is_checked_and_the_token_comes_from_the_environment(tmp_path: Path) -> None:
    state = generator_state(tmp_path / "state")
    built = TrafficTaskGenerator.from_config(
        SETTINGS, scenario="s", environ={"REEF_ACCESS_TOKEN": "rft_1"}, state=state
    )
    assert built.service.headers == {"Authorization": "Bearer rft_1"}
    for config, message in (
        ({**SETTINGS, "unknown": 1}, "does not take unknown"),
        ({"spec": "s"}, "needs service_url, spec and generator"),
        ({**SETTINGS, "max_score": 2}, "max_score must be from 0 to 1"),
        ({**SETTINGS, "poll_seconds": 0}, "must be above 0"),
        ({**SETTINGS, "min_tasks": 0}, "min_tasks must be a whole number above 0"),
        (SETTINGS, "needs a workspace access token in REEF_ACCESS_TOKEN"),
    ):
        with pytest.raises(PluginConfigError, match=message):
            TrafficTaskGenerator.from_config(config, scenario="s", environ={}, state=state)


def test_a_start_waits_while_the_workspace_has_its_most_runs(tmp_path: Path) -> None:
    service = MemoryGenerationService()
    refusals = iter([True, True, False])
    started = service.start

    async def start(**request):
        if next(refusals):
            raise generator_module.GenerationRefusedError("POST", "/runs", 429, "too many runs")
        return await started(**request)

    service.start = start
    tasks = asyncio.run(traffic_generator(tmp_path, service).generate(request(*session("a", 0.0))))
    assert len(service.started) == 1 and len(tasks) == 1


def test_a_task_that_does_not_download_does_not_count_and_is_taken_at_the_next_look(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=10**9, publish_per_read=1)
    generator = traffic_generator(tmp_path, service, min_tasks=2)
    original, refused = service.download_task, {"fail-000000000000__task"}

    async def download(published, directory: Path) -> Path:
        if published.name in refused:
            refused.discard(published.name)
            raise generator_module.GenerationServiceError(f"the download of the task {published.name} answered 404")
        return await original(published, directory)

    service.download_task = download
    failures = [record for name in "abcd" for record in session(name, 0.0)]
    tasks = asyncio.run(generator.generate(request(*failures, generation=0)))
    # The first task did not download at the first look: it did not count, and the next look took it.
    assert not refused and len(tasks) == 2 and len({task.name for task in tasks}) == 2


def test_a_session_left_out_of_the_source_is_no_source_of_a_task(tmp_path: Path) -> None:
    files, _ = record_files(traffic_sessions(session("a", 0.0)), 10**9)
    one_session = len(next(iter(files.values())).encode())
    generator = traffic_generator(tmp_path, MemoryGenerationService(), max_source_bytes=one_session)
    asyncio.run(generator.generate(request(*session("a", 0.0), *session("b", 0.0), generation=1)))
    # Only the session in the run's source can be named by its tasks.
    assert list(json.loads(generator.state.read("sessions/00001"))) == ["a-report"]
