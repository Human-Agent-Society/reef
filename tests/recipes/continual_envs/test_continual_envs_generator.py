"""TrafficTaskGenerator: the failed sessions of a round go to a generation run, and the runs' tasks come back as
they pass, across rounds."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from tests.recipes.continual_envs.support import MemoryGenerationService, session
from tests.support.task_service_stubs import generator_state, task_for

from recipes.beta.continual_envs import TrafficGeneratorSettings, TrafficTaskGenerator
from recipes.beta.continual_envs import generator as generator_module
from recipes.beta.continual_envs.generation_service import GenerationRun
from reef.core.plugins import PluginConfigError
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
    assert service.reads["run-1"] == 3 and generator.state.read("run/00004") == json.dumps({"run_id": "run-1"})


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


def test_a_start_whose_answer_was_lost_takes_the_run_that_it_queued(tmp_path: Path, monkeypatch) -> None:
    service = MemoryGenerationService()
    generator = traffic_generator(tmp_path, service)
    generator.state.write("starting/00002", json.dumps({"requested_at": 1000.0}))
    generator.state.write("run/00001", json.dumps({"run_id": "run-old"}))
    asyncio.run(
        service.start(
            spec="s", generator="g", sources=[{"files": {"a-report/session.json": "{}"}}], params={}, targets={}
        )
    )
    service.listed = [GenerationRun("run-old", "finished", "", 1100.0), GenerationRun("run-1", "running", "", 990.0)]
    service.tasks["run-old"], service.reads["run-old"], service.ended["run-old"] = (), 0, "finished"
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), generation=2)))
    # The run of another generation is not taken; one queued a little before the start is, for the clocks differ.
    assert len(service.started) == 1 and generator.state.read("run/00002") == json.dumps({"run_id": "run-1"})
    assert len(tasks) == 1


@pytest.mark.parametrize("end_state", ["failed", "cancelled"])
def test_a_run_that_did_not_finish_still_gives_the_tasks_that_it_published(tmp_path: Path, end_state: str) -> None:
    generator = traffic_generator(tmp_path, MemoryGenerationService(end_state=end_state))
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), generation=5)))
    assert len(tasks) == 1 and generator.state.read("done/00005") == json.dumps({"state": end_state})
    # A later attempt of the generation collects from the same run, and starts none.
    assert asyncio.run(generator.generate(request(*session("a", 0.0), generation=5))) == ()
    assert len(generator.service.started) == 1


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
    # The failed run is listed, and newer than the start: the next attempt still does not take it again.
    service.listed = [generator_module.GenerationRun("run-1", "failed", "", 10**10)]
    service.end_state = "finished"
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), generation=2)))
    assert len(service.started) == 2 and len(tasks) == 1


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


def test_the_last_tasks_come_when_no_run_works(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=3)
    generator = traffic_generator(tmp_path, service, min_tasks=8)
    tasks = asyncio.run(generator.generate(request(*session("a", 0.0), *session("b", 0.0), generation=0)))
    # Fewer than min_tasks: the generation waits until the run ended, then takes what it published.
    assert len(tasks) == 2 and service.reads["run-1"] == 3 and generator.state.read("done/00000") is not None
    # A round with no failure and no working run returns at once.
    assert asyncio.run(generator.generate(request(*session("c", 1.0), generation=1))) == ()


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
            raise generator_module.GenerationServiceError("POST /runs was refused (429): too many runs")
        return await started(**request)

    service.start = start
    tasks = asyncio.run(traffic_generator(tmp_path, service).generate(request(*session("a", 0.0))))
    assert len(service.started) == 1 and len(tasks) == 1


def test_a_task_that_does_not_download_does_not_count_and_is_taken_at_the_next_look(tmp_path: Path) -> None:
    service = MemoryGenerationService(polls_to_end=10**9, publish_per_read=1)
    generator = traffic_generator(tmp_path, service, min_tasks=2)
    original, refused = service.download_task, {"fail-000000000000__task"}

    async def download(name: str, directory: Path) -> Path:
        if name in refused:
            refused.discard(name)
            raise generator_module.GenerationServiceError(f"the download of the task {name} answered 404")
        return await original(name, directory)

    service.download_task = download
    failures = [record for name in "abcd" for record in session(name, 0.0)]
    tasks = asyncio.run(generator.generate(request(*failures, generation=0)))
    # The first task did not download at the first look: it did not count, and the next look took it.
    assert not refused and len(tasks) == 2 and len({task.name for task in tasks}) == 2
