"""Replay retired recipe stages, generated-task services and example controllers at their fixes."""

import asyncio
import heapq
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Literal, get_args
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions


# Fixes: db3c69249
@settings(max_examples=24, deadline=None)
@given(st.integers(1, 12), st.integers(0, 12), st.sampled_from((None, 0.0, 0.5)), st.booleans())
def test_reloading_directed_only_closes_the_last_iteration_on_its_own_score(count, evaluated, score, evaluates):
    directed = functions(
        "db3c6924941c6aaa6d436a0e250e7d21fdf635eb",
        "reef/control/recipe/directed.py",
        ("stored", "stored_steps", "iteration_counts"),
        Mapping=Mapping,
        get_args=get_args,
        StepKind=Literal["train", "evaluate", "process"],
    )
    steps = [{"kind": "train", "request": {}, "result": {"artifact_id": f"a{i}"}} for i in range(1, count + 1)]
    steps.append({"kind": "evaluate", "request": {"artifact_id": f"a{evaluated}"}, "result": {"mean_score": score}})
    state = json.loads(json.dumps(directed.stored(steps)))
    expected = count if not evaluates or (evaluated == count and score is not None) else count - 1
    assert directed.iteration_counts(directed.stored_steps(state), evaluates) == (count, expected)
    assert state["steps"] == steps


# Fixes: c1e131fe7
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 5), st.integers(1, 100))
def test_stage_retries_store_failures_without_publishing_partial_progress(failures, number):
    cls = functions(
        "c1e131fe7236de988f7a881392dffc89c8604efa",
        "reef/samples/generated_tasks/samples.py",
        ("GeneratedTaskStage",),
        ReportStage=object,
        TaskStoreError=OSError,
        logger=Mock(),
        next_generation=lambda store: number,
        complete_generation_count=lambda store: number - 1,
        newest_incomplete_generation=lambda store: None,
        ended_generations=lambda store: {},
        rollout_results=lambda store: {},
        published_train_tasks=lambda store: [],
        deliverable_generations=lambda store: [],
    ).GeneratedTaskStage
    training = SimpleNamespace(
        refresh=Mock(side_effect=[OSError("offline")] * failures + [None]), start_samples=lambda *_: []
    )
    stage = SimpleNamespace(
        task_store=object(),
        task_training=training,
        started=False,
        scenario="s",
        published_to_store=[],
        deliver_at_first_advance=False,
        task_items=dict,
        next_round=0,
    )
    for _ in range(failures):
        assert not cls.start(stage)
        assert not stage.started and stage.next_round == 0 and "offline" in stage.last_error
    assert cls.start(stage) and stage.started
    assert stage.next_round == number and stage.completed_rounds == number - 1
    assert not stage.last_error and training.refresh.call_count == failures + 1


class ReportSamples:
    def __init__(self, context, settings, *, grouping):
        self.context = context


@dataclass
class Failed:
    receipt: str


# Fixes: 2f6eeb4bf
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 10))
def test_samples_service_needs_no_sample_store_and_failed_jobs_leave_the_round_budget(count):
    old = functions(
        "2f6eeb4bf84ead60362119e6afc4a2cd01c778c4",
        "reef/samples/generated_tasks/samples.py",
        ("GeneratedTaskSamples", "GeneratedTaskStage", "RoundResult"),
        ReportSamples=ReportSamples,
        ReportStage=object,
        GeneratedTaskSettings=SimpleNamespace,
        SourceSessionGrouping=str,
        source_tag_of=str,
        Failed=Failed,
        DELIVERY_RECEIPT="deliver",
        dataclass=dataclass,
        logger=Mock(),
    )
    context = SimpleNamespace(task_storage=object(), samples=None)
    jobs = [Failed(str(i)) for i in range(count)]
    requests = SimpleNamespace(poll=Mock(side_effect=[jobs, []]))
    service = old.GeneratedTaskSamples(
        context,
        SimpleNamespace(rounds=count, source_tag="task"),
        task_generator=object(),
        generator_client=object(),
        generations=requests,
    )
    stage = SimpleNamespace(scenario="s", ended_rounds=[], generations=service.generations, task_store=None)
    results = old.GeneratedTaskStage.finished_rounds(stage)
    assert len(results) == count
    assert all(result.retry and not result.counts for result in results)
    assert old.GeneratedTaskStage.finished_rounds(stage) == ()


# Fixes: cc32d148c
@settings(max_examples=16, deadline=None)
@given(st.from_regex("s-[a-z]{1,8}", fullmatch=True), st.from_regex("model-[a-z]{1,8}", fullmatch=True))
def test_generator_uses_the_active_model_only_for_requests_without_a_name(scenario, model):
    cls = functions(
        "cc32d148c6467de89d96ef28863109c33cbb78ae",
        "reef/samples/generator/server.py",
        ("GeneratorServer",),
        ACTIVE="active",
        WireError=ValueError,
    ).GeneratorServer
    server = SimpleNamespace(designer_model="designer")
    body = {"scenario": scenario}
    assert cls.model_for(server, body) == "active"
    assert cls.model_for(server, {**body, "model": model}) == model
    with pytest.raises(ValueError, match="model"):
        cls.model_for(server, {**body, "model": ""})


class BackgroundJobs:
    pass


# Fixes: 4c4128b14
@settings(max_examples=18, deadline=None)
@given(st.integers(0, 100), st.integers(-1, 1), st.booleans(), st.booleans())
def test_collection_can_run_without_new_sources_once_its_interval_passes(interval, offset, room, busy):
    cls = functions(
        "4c4128b1440d5d8db74c3f6cb46f45aa488368c8",
        "reef/recipe/generated_tasks/samples.py",
        ("GeneratedTaskSamples",),
        ReportSamples=ReportSamples,
        BackgroundJobRunner=BackgroundJobs,
        GeneratedTaskSettings=SimpleNamespace,
    ).GeneratedTaskSamples
    stage = SimpleNamespace(
        rounds_stopped=False,
        running_round="active" if busy else None,
        collect_interval_seconds=interval,
        last_round_ended_at=100,
        retry_sources=[],
        waiting_sources=[],
        min_sources_per_round=2,
        follow_at_once=True,
        task_training=SimpleNamespace(has_room=lambda *_: room),
        unfinished=set(),
        samples=[],
    )
    assert cls.round_due(stage, 100 + interval + offset) == (room and not busy and interval > 0 and offset >= 0)


# Fixes: 805885e7e
@settings(max_examples=22, deadline=None)
@given(st.lists(st.sampled_from(("before", "own", "later", "untrained")), min_size=1, max_size=15), st.booleans())
def test_settling_one_job_does_not_consume_a_later_jobs_tasks(groups, failed):
    cls = functions(
        "805885e7e7968568a21c7bc9e2ff3ada303a0d15",
        "reef/recipe/generated_tasks/training.py",
        ("SingleUseTraining",),
        TaskTraining=object,
        TaskUse=lambda name, job, step, rewards: (name, job, rewards),
    ).SingleUseTraining
    items = {}
    rewards = {} if failed else {"imported": []}
    expected = []
    # Samples of earlier cancelled jobs precede this job's own group. Later groups stay open.
    for i, group in enumerate(sorted(groups, key=("before", "own", "later", "untrained").index)):
        name = f"t{i}"
        trained = group != "untrained"
        items[name] = [SimpleNamespace(sequence=i, train_count=lambda trainer, t=trained: int(t))]
        if group == "own" and not failed:
            rewards[name] = [0.5]
        if trained and (failed or (group == "before" and "own" in groups) or group == "own"):
            expected.append((name, "job", tuple(rewards.get(name, []))))
    assert cls.ended_uses(None, "job", rewards, items, "trainer") == tuple(expected)


# Fixes: 690620940
@settings(max_examples=14, deadline=None)
@given(st.integers(0, 30), st.lists(st.integers(0, 40), min_size=1, max_size=12))
def test_spade_generations_advance_even_when_requests_arrive_out_of_order(local, requests):
    cls = functions(
        "6906209406a1dd0fabfac31abda4d5f0a53d6e8c",
        "recipes/beta/spade/generator.py",
        ("OpenGeneration", "SpadeTaskGenerator"),
        dataclass=dataclass,
        field=field,
        TaskGenerator=object,
        DEFAULT_COUNT=1,
        DEFAULT_HINT_PLAYS=1,
        DesignerRequest=SimpleNamespace(turn_limit=1),
    ).SpadeTaskGenerator
    generator = SimpleNamespace(count=0, generation=local, save_open=Mock())

    async def generate():
        expected = local
        for number in requests:
            await cls.generate(generator, SimpleNamespace(generation=number, source_records=[]))
            request, saved = generator.save_open.call_args.args
            assert request == number and saved.number >= number and saved.number >= expected
            assert saved.number in (number, expected)
            expected = saved.number + 1
            assert generator.generation == expected

    asyncio.run(generate())


class RecordSelection:
    def advance(self, now):
        pass


# Fixes: 4c210e952
@settings(max_examples=18, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 200), st.booleans()), min_size=1, max_size=15), st.integers(1, 30))
def test_idle_selection_wakes_at_the_earliest_uncontinued_call(calls, idle):
    cls = functions(
        "4c210e952f1cc559c1b25b75f650d54f62d6f44e",
        "reef/record2sample/trajectories.py",
        ("TrajectorySamples",),
        Record2Sample=RecordSelection,
        TrajectorySet=SimpleNamespace,
    ).TrajectorySamples
    stage = object.__new__(cls)
    stage.called_at = {i: when for i, (when, _) in enumerate(calls)}
    stage.trajectories = SimpleNamespace(is_end=lambda i: calls[i][1], path=lambda i: [i], trajectory=lambda i: [i])
    stage.trajectory_idle_seconds = idle
    stage.inferences = {i: str(i) for i in range(len(calls))}
    stage.set_of_record = {}
    stage.terminal = set()
    stage.form = Mock()
    waiting = [(when + idle, i) for i, (when, end) in enumerate(calls) if end]
    if not waiting:
        assert stage.next_due() is None
        return
    deadline = min(waiting)[0]
    assert stage.next_due() == deadline
    stage.advance(deadline - 1)
    stage.form.assert_not_called()
    stage.advance(deadline)
    assert [entry.args[0].calls for entry in stage.form.call_args_list] == [
        (str(i),) for due, i in waiting if due == deadline
    ]


# Fixes: 13c347260
@settings(max_examples=3, deadline=None)
@given(st.integers(2, 4))
def test_oracle_checks_can_overlap_without_blocking_the_event_loop(count):
    cls = functions(
        "13c3472607092256d3ad24b5c0d3ab95d070e8a5",
        "reef/record2task/generator/service.py",
        ("CheckJob",),
        Job=object,
        asyncio=asyncio,
        oracle_document=lambda result: result,
    ).CheckJob
    gate = Barrier(count, timeout=10)

    def check(path):
        gate.wait()
        return path.name

    jobs = [cls(SimpleNamespace(oracle=check), Path(f"task-{i}")) for i in range(count)]

    async def run():
        return await asyncio.gather(*(job.run() for job in jobs))

    assert asyncio.run(run()) == [f"task-{i}" for i in range(count)]


# Fixes: 594d5c171
@settings(max_examples=20, deadline=None)
@given(st.integers(2, 10), st.integers(1, 10), st.integers(0, 10))
def test_episode_group_closes_at_the_reported_count_not_the_requested_plays(requested, reported, received):
    decisions = SimpleNamespace(INCOMPLETE="waiting", READY="ready", DISCARD="discard")
    cls = functions(
        "594d5c171ab95c03a8131b43966bbfbd65f1e3b4",
        "reef/recipe/generated_tasks/processor.py",
        ("TaskGroupGrouping",),
        GroupDecision=decisions,
        RoundGrouping=object,
    ).TaskGroupGrouping
    grouping = cls(requested)
    grouping.reported_plays["played"] = reported
    for key, needed in (("played", reported), ("other", requested)):
        expected = "waiting" if received < needed else "ready" if received >= 2 else "discard"
        assert grouping.decide(key, tuple(range(received))) == expected


# Fixes: 77113461f
@settings(max_examples=16, deadline=None)
@given(st.integers(0, 20), st.integers(0, 5))
def test_only_in_flight_judgments_keep_the_poll_running(waiting, running):
    cls = functions(
        "77113461f24b0188f04a1390c7fd49cf10f151ad",
        "reef/record2record/judging.py",
        ("JudgingRecord2Record",),
        Record2Record=object,
    ).JudgingRecord2Record
    stage = SimpleNamespace(tracked=dict.fromkeys(range(waiting + running)), in_flight=dict.fromkeys(range(running)))
    assert cls.background_jobs_running(stage) == bool(running)
    stage.in_flight.clear()
    assert not cls.background_jobs_running(stage)


# Fixes: 11d6290fa
@settings(max_examples=18, deadline=None)
@given(
    st.dictionaries(
        st.text("abc", min_size=1, max_size=4), st.one_of(st.integers(-100, 100), st.floats(-1, 1)), max_size=10
    ),
    st.one_of(st.booleans(), st.none(), st.text(max_size=5)),
)
def test_play_receives_a_numeric_reward_map_or_a_wire_error(rewards, bad):
    wire = functions(
        "11d6290fad365448da81ec6e80137104b6c0087b",
        "reef/record2dataset/wire.py",
        (
            "WireError",
            "checked_object",
            "checked_string",
            "checked_string_list",
            "checked_optional_number",
            "checked_reward_map",
            "play_from_document",
        ),
        Mapping=Mapping,
        TaskPlay=SimpleNamespace,
        Path=Path,
    )
    document = {"task_path": "tasks/t", "name": "t", "episode_id": "e", "rewards": rewards}
    play = wire.play_from_document(document)
    assert play.rewards == rewards and all(type(v) is float for v in play.rewards.values())
    with pytest.raises(wire.WireError, match="map names to numbers"):
        wire.play_from_document({**document, "rewards": {**rewards, "score": bad}})


# Fixes: f54eaef6f
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 12), st.integers(0, 6))
def test_sao_waits_for_every_release_even_when_the_status_read_was_unavailable(expected, missing):
    clock = SimpleNamespace(time=lambda: 0, sleep=Mock())
    counts = [None] * missing + list(range(expected + 1))
    read = Mock(side_effect=counts)
    driver = functions(
        "f54eaef6fe61f65686086086cf03bebbaee531a6",
        "recipes/sao/examples/sao/run.py",
        ("wait_for_training",),
        time=clock,
        training_release_count=read,
        TRAIN_DRAIN_TIMEOUT_S=1000,
        _SERVICE_GONE=-1,
    )
    driver.wait_for_training(expected)
    assert read.call_count == len(counts)
    assert clock.sleep.call_count == len(counts) - 1


# Fixes: 01f00ec8d
@settings(max_examples=18, deadline=None)
@given(st.integers(1, 12), st.integers(1, 25), st.integers(0, 25))
def test_session_eviction_counts_overflow_separately_from_idle_retirement(limit, count, age):
    cls = functions(
        "01f00ec8d884a04c2212bc0db540dd21539ea138",
        "recipes/openclawrl/sessions.py",
        ("Stats", "_Session", "SessionIndex"),
        dataclass=dataclass,
        heapq=heapq,
        DEFAULT_MAX_SESSIONS=20,
    ).SessionIndex
    index = cls(10, max_sessions=limit)
    for n in range(count):
        index._open(str(n), f"r{n}", (), n)
    now = count - 1 + age
    idle = sum(now - n > 10 for n in range(count))
    overflow = max(0, count - idle - limit)
    assert index.expire(now) == tuple(f"r{i}" for i in range(idle + overflow))
    assert index.stats.evicted == overflow
    assert index.stats.dropped_unbound == idle + overflow
    assert index.expire(now) == ()
    assert index.expire(now + 11) == tuple(f"r{i}" for i in range(idle + overflow, count))
    assert index.stats.dropped_unbound == count


# Fixes: 36b97747d
@settings(max_examples=14, deadline=None)
@given(st.integers(1, 25), st.integers(1, 25))
def test_review_uses_the_harness_active_at_decision_inside_the_scenario_lock(previous, choice):
    from threading import Lock

    lock = Lock()
    part = SimpleNamespace(component="harness")

    def check(current, component, before, after):
        assert lock.locked()
        assert (component, before, after) == ("harness", previous, choice)
        return ["instructions"] if previous != choice else []

    cls = functions(
        "36b97747d74569005ce911f655d8985e4192e102",
        "reef/control/serving.py",
        ("ScenarioServing",),
        RoundActivation=object,
        RoundReviewError=RuntimeError,
        unreviewed_changes=check,
    ).ScenarioServing
    scenario = SimpleNamespace(
        components=SimpleNamespace(files_component="harness"),
        resolve_artifact=lambda key, component: (part, {"current": previous, "candidate": choice}[key]),
        artifact_status=lambda: {"harness": {"active": "current"}},
    )
    serving = SimpleNamespace(
        registry=SimpleNamespace(lock_for=lambda name: lock, require=lambda name: scenario), activate=Mock()
    )
    if previous == choice:
        cls.activate_round_artifact(serving, "s", "candidate", "harness")
        serving.activate.assert_called_once_with("s", "candidate", "harness")
    else:
        with pytest.raises(RuntimeError, match="instructions"):
            cls.activate_round_artifact(serving, "s", "candidate", "harness")
        serving.activate.assert_not_called()
