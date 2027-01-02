from __future__ import annotations

import json
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy.schema import DropTable

from reef.control.assembly import assemble_dispatcher
from reef.control.evaluations.progress import evaluation_stop_reason
from reef.control.scenario.live_objects import LiveObjects
from reef.core.artifact_selection import validate_component_name
from reef.core.errors import ScenarioDeletedError
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest, ArtifactEvaluationSettings
from reef.core.labels import check_labels
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.data import store as data_module
from reef.storage.data.item_kinds import task_partition
from reef.storage.data.items import NewItem
from reef.storage.scenario.evaluations import (
    AcceptedStart,
    EvaluationRecipeCall,
    EvaluationStart,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
    EvaluationStore,
    StoredEvaluation,
)
from reef.storage.sql.scenario.evaluations import SQLEvaluationStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination

REQUEST = ArtifactEvaluationRequest("r1", "weights", harness={"name": "terminus-2"}, rollouts_per_task=2)
RESULT = PolicyEvaluation(
    PolicyHarness("terminus-2"),
    PolicyModel("qwen", "tinker://run/sampler"),
    RolloutScores((("add", (RolloutScore.scored(1.0), RolloutScore.failed())),)),
)


@pytest.mark.parametrize(("average", "mean"), [("task", 0.5), ("benchmark", 0.75)])
def test_an_evaluation_on_a_collection_scores_each_benchmark_and_averages_as_the_collection_says(average, mean):
    collection = EvaluationCollection(
        average=average, name="coding", benchmarks=(("lite", ("add",)), ("full", ("add", "sort", "sum")))
    )
    request = replace(REQUEST, task_names=("add", "sort", "sum"), collection=collection)
    assert ArtifactEvaluationRequest.from_json(request.to_json()) == request
    scores = RolloutScores(
        (
            ("add", (RolloutScore.scored(1.0), RolloutScore.scored(1.0))),
            ("sort", (RolloutScore.scored(0.0), RolloutScore.scored(1.0))),
            ("sum", (RolloutScore.scored(0.0), RolloutScore.scored(0.0))),
        )
    )
    running = StoredEvaluation("e1", "service-a", request, "running", 10.0)
    assert running.to_json()["benchmark_scores"] == []
    answer = replace(running, state="finished", finished_at=15.0, result=replace(RESULT, scores=scores)).to_json()
    assert answer["benchmark_scores"] == [
        {"benchmark": "lite", "task_count": 1, "mean_score": 1.0},
        {"benchmark": "full", "task_count": 3, "mean_score": 0.5},
    ]
    assert answer["mean_score"] == pytest.approx(mean)
    assert replace(running, request=REQUEST).to_json()["benchmark_scores"] == []
    # The collection's tasks are the request's tasks.
    with pytest.raises(ValueError, match="collection"):
        replace(request, task_names=("add",))


@pytest.mark.parametrize(("average", "mean"), [("task", 0.4), ("benchmark", None)])
def test_a_benchmark_whose_rollouts_all_failed_leaves_the_benchmark_average_without_a_mean(average, mean):
    collection = EvaluationCollection(average=average, name="coding", benchmarks=(("a", ("add",)), ("b", ("sort",))))
    request = replace(REQUEST, task_names=("add", "sort"), collection=collection)
    scores = RolloutScores(
        (
            ("add", (RolloutScore.scored(0.4), RolloutScore.scored(0.4))),
            ("sort", (RolloutScore.failed(), RolloutScore.failed())),
        )
    )
    result = replace(RESULT, scores=scores)
    answer = StoredEvaluation("e1", "service-a", request, "finished", 10.0, 15.0, result=result).to_json()
    assert answer["benchmark_scores"] == [
        {"benchmark": "a", "task_count": 1, "mean_score": 0.4},
        {"benchmark": "b", "task_count": 1, "mean_score": None},
    ]
    assert answer["mean_score"] == mean


def test_an_evaluation_runs_then_ends_once_and_the_store_lists_the_newest_first(storage):
    with closing(storage.open("math")) as session, closing(storage.open("other")) as other:
        evaluations = session.evaluations
        created = evaluations.create(evaluation_id="e1", owner="service-a", request=REQUEST, created_at=10.0)
        assert created == StoredEvaluation("e1", "service-a", REQUEST, "running", 10.0)
        evaluations.create(evaluation_id="e2", owner="service-a", request=REQUEST, created_at=20.0)
        finished = evaluations.finish("e1", result=RESULT, finished_at=15.0)
        assert finished.state == "finished" and finished.result == RESULT and evaluations.read("e1") == finished
        failed = evaluations.fail("e2", error="the sandbox did not start", finished_at=25.0)
        assert evaluations.read("e2") == failed and failed.error == "the sandbox did not start"
        assert [item.evaluation_id for item in evaluations.newest()] == ["e2", "e1"]
        assert [item.evaluation_id for item in evaluations.newest(limit=1)] == ["e2"]
        assert evaluations.read("missing") is None and other.evaluations.newest() == ()
        with pytest.raises(EvaluationStateConflictError):
            evaluations.fail("e1", error="again", finished_at=30.0)
        with pytest.raises(EvaluationStateConflictError):
            evaluations.finish("missing", result=RESULT, finished_at=30.0)
        with pytest.raises(ValueError, match="stored already"):
            evaluations.create(evaluation_id="e1", owner="service-a", request=REQUEST, created_at=40.0)
        queued = evaluations.create(
            evaluation_id="q1", owner="service-a", request=REQUEST, created_at=30.0, state="queued"
        )
        assert queued.state == "queued" and queued.finished_at is None
        with pytest.raises(EvaluationStateConflictError):
            evaluations.finish("q1", result=RESULT, finished_at=31.0)
        assert evaluations.begin("q1").state == "running"
        with pytest.raises(EvaluationStateConflictError):
            evaluations.begin("q1")
        evaluations.create(evaluation_id="q2", owner="service-a", request=REQUEST, created_at=32.0, state="queued")
        assert evaluations.fail("q2", error="the service stopped", finished_at=33.0).state == "failed"
        with pytest.raises(ValueError, match="finished_at"):
            evaluations.create(evaluation_id="e3", owner="service-a", request=REQUEST, created_at=50.0)
            evaluations.fail("e3", error="too early", finished_at=1.0)
        assert evaluations.read("e3").state == "running", "an invalid end writes nothing"
        assert finished.to_json()["mean_score"] == 1.0 and failed.to_json()["policy_evaluation"] is None


def test_the_evaluation_list_can_omit_digests_without_changing_the_stored_request(storage):
    names = tuple(f"task-{index}" for index in range(10_000))
    request = replace(
        REQUEST,
        task_names=names,
        task_digests=tuple(f"{index:064x}" for index in range(len(names))),
        harness={"name": "terminus-2", "kwargs": {"stop": "\0"}},
    )
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        created = evaluations.create(evaluation_id="e1", owner="service-a", request=request, created_at=10.0)
        assert evaluations.newest_for_list(limit=1) == (replace(created, request=replace(request, task_digests=None)),)
        assert evaluations.newest(limit=1) == (created,)
        assert evaluations.read("e1") == created

        class LegacyStore(SQLEvaluationStore):
            newest_for_list = EvaluationStore.newest_for_list

            def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
                return super().newest(limit=limit)

        legacy = LegacyStore(
            evaluations.database,
            evaluations.table,
            evaluations.starts,
            evaluations.digests,
            evaluations.progress,
            evaluations.recipe_calls,
            evaluations.stop_reasons,
            evaluations.pending_activations_table,
            evaluations.models,
            evaluations.labels,
        )
        assert legacy.newest_for_list(limit=1) == (created,)


def test_an_evaluation_keeps_the_artifact_that_served_through_each_read_and_state(storage):
    served = replace(REQUEST, artifact_id=None, component=None, model="base")
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        started = evaluations.create(
            evaluation_id="e1", owner="service-a", request=served, created_at=10.0, served_artifact_id="weights-1"
        )
        # A provider's model, and an older Reef's evaluation, name none.
        unnamed = evaluations.create(evaluation_id="e2", owner="service-a", request=served, created_at=11.0)
        assert (started.model_artifact_id, unnamed.model_artifact_id) == ("weights-1", None)
        finished = evaluations.finish("e1", result=RESULT, finished_at=12.0)
        assert finished.model_artifact_id == "weights-1" and evaluations.read("e1") == finished
        assert evaluations.reopen("e1").model_artifact_id == "weights-1"
        for listed in (evaluations.newest_for_list(limit=2), evaluations.newest(limit=2)):
            assert [stored.model_artifact_id for stored in listed] == [None, "weights-1"]
        # The evaluated artifact is the model of its own evaluation.
        own = evaluations.create(evaluation_id="e3", owner="service-a", request=REQUEST, created_at=13.0)
        assert own.model_artifact_id == REQUEST.artifact_id
        with pytest.raises(ValueError, match="only when it calls the served model"):
            replace(own, served_artifact_id="weights-1")


def test_an_evaluation_keeps_the_labels_of_its_start_through_each_read_and_state(storage):
    labels = {"title": "夜間　評価 👩\u200d💻", "team": "evals"}
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        start = EvaluationStart("start-1", "0" * 64, "{}")
        parameters = {"owner": "service-a", "request": REQUEST, "created_at": 10.0}
        created = evaluations.create(evaluation_id="e1", start=start, labels=labels, **parameters)
        assert list(created.labels.items()) == [("team", "evals"), ("title", labels["title"])]
        assert evaluations.create(evaluation_id="e2", **parameters).labels == {}
        # A refused start stores no labels.
        with pytest.raises(ValueError, match="stored already"):
            evaluations.create(evaluation_id="e2", labels=labels, **parameters)
        with pytest.raises(EvaluationStartConflictError):
            evaluations.create(evaluation_id="e3", start=start, labels=labels, **parameters)
        with evaluations.database._transaction(write=False) as connection:
            assert len(connection.execute(evaluations.labels.select()).all()) == 1
        assert evaluations.read_started(start.start_id, start.fingerprint) == (created, "{}")
        for listed in (evaluations.newest(), evaluations.newest_for_list(), evaluations.active()):
            assert [stored.labels for stored in listed] == [{}, labels]
        evaluations.create(evaluation_id="queued", state="queued", labels=labels, **parameters)
        changed = [
            evaluations.begin("queued"),
            evaluations.limit_rollouts("e1", 10),
            evaluations.finish("e1", result=RESULT, finished_at=12.0, activation_pending=True),
            *evaluations.pending_activations(),
            *evaluations.read_for_list(["e1"]),
            evaluations.reopen("e1"),
            evaluations.fail("e1", error="cancelled", finished_at=13.0),
        ]
        assert [stored.labels for stored in changed] == [labels] * 7
        assert evaluations.read("e1") == changed[-1] and changed[-1].to_json()["labels"] == labels
        with pytest.raises(TypeError):
            created.labels["team"] = "other"


def test_labels_survive_a_restart_and_an_older_database_gets_their_table(open_durable_storage):
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        old = evaluations.create(evaluation_id="old", owner="service-a", request=REQUEST, created_at=10.0)
        # A database of an older Reef has no table of labels.
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(DropTable(evaluations.labels))
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        assert evaluations.read("old") == old and old.labels == {}
        evaluations.create(
            evaluation_id="new", owner="service-a", request=REQUEST, created_at=20.0, labels={"team": "evals"}
        )
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        assert evaluations.read("new").labels == {"team": "evals"}
        # A later Reef can accept more: this Reef still reads and lists what it stored.
        later = {f"Name/{index}": "v" * 1000 for index in range(40)}
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(evaluations.labels.update().values(labels_json=json.dumps(later)))
        assert evaluations.read("new").labels == later
        assert [stored.labels for stored in evaluations.newest_for_list()] == [later, {}]


@pytest.mark.property
@given(
    st.dictionaries(
        st.from_regex(r"[a-z0-9][a-z0-9_.-]{0,63}", fullmatch=True),
        st.text(st.characters(exclude_categories=("Cc", "Cs", "Zl", "Zp")), min_size=1, max_size=256).filter(
            str.strip
        ),
        max_size=16,
    )
)
@example({})
@example({f"k{i}": "v" for i in range(16)})
@example({"a" * 64: "v" * 256, "0_.-": "夜間　評価 👩\u200d💻"})
def test_accepted_labels_survive_storage_without_aliasing_the_request(labels):
    supplied = labels.copy()
    checked = check_labels(supplied)
    supplied.clear()
    assert checked == labels
    stored = StoredEvaluation("e1", "service-a", REQUEST, "running", 10.0, labels=checked)
    checked.clear()
    assert stored.to_json()["labels"] == labels
    assert list(stored.labels) == sorted(labels)


@pytest.mark.property
@given(
    st.integers(1, 64),
    st.sampled_from(["", "Title", "a:b", "a/b", "a=b", "-a", "a\n"]),
    st.characters(categories=("Cc", "Zl", "Zp", "Cs")),
)
@example(1, "a/b", "\n")
@example(1, "-a", "\u2028")
@example(1, "", "\ud800")
def test_request_limits_do_not_prevent_reading_labels_from_another_version(extra, name, separator):
    for labels in (
        {f"k{i}": "v" for i in range(16 + extra)},
        {name: "v"},
        {"a" * (64 + extra): "v"},
        {"title": "v" * (256 + extra)},
        {"title": " " * (extra - 1)},
        {"title": f"a{separator}b"},
    ):
        with pytest.raises(ValueError, match="label"):
            check_labels(labels)
        stored = StoredEvaluation("e1", "service-a", REQUEST, "running", 10.0, labels=labels)
        assert stored.labels == labels


@pytest.mark.property
@given(st.none() | st.booleans() | st.integers() | st.binary())
@example(None)
@example(1)
def test_a_label_map_must_contain_only_strings(value):
    for labels in (value, [], ["title"], "title", {"title": value}, {value: "title"}):
        with pytest.raises(ValueError, match="label"):
            check_labels(labels)
        with pytest.raises(TypeError, match="labels map strings to strings"):
            StoredEvaluation("e1", "service-a", REQUEST, "running", 10.0, labels=labels)


def test_an_evaluation_keeps_the_recipe_call_that_started_it_through_each_read_and_state(storage):
    call = EvaluationRecipeCall("weights", "step-0-0")
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        started = evaluations.create(
            evaluation_id="e1", owner="service-a", request=REQUEST, created_at=10.0, recipe_call=call
        )
        client = evaluations.create(evaluation_id="e2", owner="service-a", request=REQUEST, created_at=11.0)
        assert (started.recipe_call, client.recipe_call) == (call, None)
        assert started.to_json()["recipe_call"] == {"trainer": "weights", "call_id": "step-0-0"}
        finished = evaluations.finish("e1", result=RESULT, finished_at=12.0)
        assert finished.recipe_call == call
        assert evaluations.read("e1") == finished
        assert [stored.recipe_call for stored in evaluations.newest_for_list(limit=2)] == [None, call]
        assert [stored.recipe_call for stored in evaluations.read_for_list(["e1", "e2"])] == [call, None]
    with pytest.raises(ValueError, match="call_id is a non-empty string"):
        EvaluationRecipeCall("", "")
    # A recipe chooses its call IDs: only the trainer says that a round made the call.
    made = EvaluationRecipeCall.of_round("weights", "0" * 32, "src", "k")
    assert made.from_round and not EvaluationRecipeCall("weights", made.call_id).from_round
    assert EvaluationRecipeCall(made.trainer, made.call_id) == made
    with pytest.raises(ValueError, match="plain directory name"):
        validate_component_name(made.trainer)


def test_a_request_and_settings_read_the_sandbox_under_its_current_name_only():
    """A scenario database step renamed the old key ``environment``; a value that still holds it is refused."""
    request = replace(REQUEST, sandbox="e2b")
    stored = {("environment" if key == "sandbox" else key): value for key, value in request.to_json().items()}
    with pytest.raises(ValueError, match="an artifact evaluation request is an object of"):
        ArtifactEvaluationRequest.from_json(stored)
    with pytest.raises(ValueError, match="take no \\['environment'\\]"):
        ArtifactEvaluationSettings.from_json({"harness": {"name": "terminus-2"}, "environment": "modal"})


def test_an_evaluation_start_fingerprint_must_be_a_string():
    with pytest.raises(ValueError, match="fingerprint"):
        EvaluationStart("start-1", ("a",) * 64, "{}")  # type: ignore[arg-type]


def test_the_start_reservation_and_work_share_the_evaluation_transaction(storage):
    with closing(storage.open("math")) as session, closing(storage.open("other")) as other:
        evaluations = session.evaluations
        start = EvaluationStart("start-1", "0" * 64, '{"scenario": "math"}')
        pinned = replace(REQUEST, task_names=("add",), task_digests=("1" * 64,))
        parameters = {"owner": "service-a", "request": pinned, "created_at": 10.0, "start": start}
        created = evaluations.create(evaluation_id="e1", **parameters)
        assert evaluations.read_started(start.start_id, start.fingerprint) == (created, start.first_work_json)
        with pytest.raises(EvaluationStartConflictError):
            evaluations.create(evaluation_id="e2", **parameters)
        assert evaluations.read("e2") is None
        assert other.evaluations.read_started(start.start_id, start.fingerprint) is None
        assert evaluations.find_start("start-1") == AcceptedStart("start-1", "e1", pending=True)
        assert other.evaluations.find_start("start-1") is None
        assert evaluations.start_ids(["e1", "e2"]) == {"e1": "start-1"}
        assert other.evaluations.start_ids(["e1"]) == {}
        separate_start = replace(start, first_work_json='{"scenario": "other"}')
        separate = other.evaluations.create(
            evaluation_id="e1",
            **{**parameters, "start": separate_start, "request": replace(pinned, task_digests=None)},
        )
        assert other.evaluations.read("e1").request.task_digests is None
        evaluations.complete_start("e1")
        assert evaluations.pending_starts() == ()
        assert evaluations.find_start("start-1") == AcceptedStart("start-1", "e1", pending=False)
        assert other.evaluations.find_start("start-1") == AcceptedStart("start-1", "e1", pending=True)
        assert evaluations.read_started(start.start_id, start.fingerprint) == (created, None)
        assert other.evaluations.read_started(start.start_id, start.fingerprint) == (
            separate,
            separate_start.first_work_json,
        )


def test_an_ended_evaluation_reopens_and_ends_again(storage):
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        evaluations.create(evaluation_id="e1", owner="service-a", request=REQUEST, created_at=10.0)
        with pytest.raises(EvaluationStateConflictError):
            evaluations.reopen("e1")
        evaluations.finish("e1", result=RESULT, finished_at=15.0)
        reopened = evaluations.reopen("e1")
        assert reopened == StoredEvaluation("e1", "service-a", REQUEST, "running", 10.0)
        assert evaluations.read("e1") == reopened
        assert evaluations.fail("e1", error="too many rollouts failed", finished_at=20.0).state == "failed"
        assert evaluations.reopen("e1").error is None
        assert evaluations.finish("e1", result=RESULT, finished_at=30.0).finished_at == 30.0
        with pytest.raises(EvaluationStateConflictError):
            evaluations.reopen("missing")


def test_the_store_gives_the_kept_progress_of_the_end_that_the_evaluation_has(storage):
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        evaluations.create(evaluation_id="e1", owner="service-a", request=REQUEST, created_at=10.0)
        evaluations.create(evaluation_id="e2", owner="service-a", request=REQUEST, created_at=11.0)
        assert evaluations.ended_progress(["e1", "e2", "missing"]) == {}
        # An evaluation that runs, and one that the store does not hold, keep nothing.
        assert not evaluations.keep_ended_progress("e1", 15.0, {"total": 2})
        assert not evaluations.keep_ended_progress("missing", 15.0, {"total": 2})
        evaluations.finish("e1", result=RESULT, finished_at=15.0)
        evaluations.fail("e2", error="cancelled", finished_at=16.0)
        assert not evaluations.keep_ended_progress("e1", 14.0, {"total": 2})
        assert evaluations.keep_ended_progress("e1", 15.0, {"total": 2, "benchmarks": []})
        # An evaluation without rollouts has no progress, and the store keeps that too.
        assert evaluations.keep_ended_progress("e2", 16.0, None)
        assert not evaluations.keep_ended_progress("e2", 16.0, {"total": 3}, only_if_missing=True)
        assert not evaluations.keep_ended_progress("e1", 15.0, None, only_if_missing=True)
        assert evaluations.ended_progress(["e1", "e2"]) == {
            "e1": (15.0, {"total": 2, "benchmarks": []}),
            "e2": (16.0, None),
        }
        assert evaluations.keep_ended_progress("e1", 15.0, {"total": 3})
        assert evaluations.ended_progress(["e1"]) == {"e1": (15.0, {"total": 3})}
        # A new end has a new progress: the store does not give the progress of the earlier end.
        evaluations.reopen("e1")
        assert evaluations.ended_progress(["e1"]) == {}
        evaluations.finish("e1", result=RESULT, finished_at=30.0)
        assert evaluations.ended_progress(["e1"]) == {}


def test_a_failed_evaluation_keeps_its_stop_reason_until_it_reopens(storage):
    with closing(storage.open("math")) as session:
        evaluations = session.evaluations
        evaluations.create(evaluation_id="e1", owner="service-a", request=REQUEST, created_at=10.0)
        with pytest.raises(ValueError, match="stop_reason"):
            evaluations.fail("e1", error="the text is free", finished_at=12.0, stop_reason="paused")
        assert evaluations.read("e1").state == "running", "a refused reason changes nothing"
        stopped = evaluations.fail("e1", error="the text is free", finished_at=12.0, stop_reason="failure_stop")
        assert (stopped.stop_reason, stopped.error) == ("failure_stop", "the text is free")
        assert evaluations.read("e1") == stopped
        assert evaluations.newest(limit=1) == (stopped,) and evaluations.newest_for_list(limit=1) == (stopped,)
        assert stopped.to_json()["stop_reason"] == "failure_stop"
        # A reopened evaluation has no reason, and a failure for another cause stores none.
        assert evaluations.reopen("e1").stop_reason is None
        assert evaluations.fail("e1", error="the candidate did not load", finished_at=20.0).stop_reason is None
        assert evaluations.read("e1").stop_reason is None
        assert evaluations.reopen("e1").state == "running"
        assert evaluations.fail("e1", error="cancelled", finished_at=30.0, stop_reason="cancelled").stop_reason == (
            "cancelled"
        )
    with pytest.raises(ValueError, match="only when it failed"):
        StoredEvaluation("e2", "service-a", REQUEST, "running", 10.0, stop_reason="cancelled")


def test_a_stop_reason_survives_a_restart_and_an_older_database_gets_its_table(open_durable_storage):
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        evaluations.create(evaluation_id="old", owner="service-a", request=REQUEST, created_at=10.0)
        old = evaluations.fail("old", error="cancelled by request", finished_at=12.0)
        # A database of an older Reef has no table of stop reasons.
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(DropTable(evaluations.stop_reasons))
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        assert evaluations.read("old") == old and old.stop_reason is None
        evaluations.create(evaluation_id="new", owner="service-a", request=REQUEST, created_at=20.0)
        evaluations.fail("new", error="cancelled by request", finished_at=22.0, stop_reason="cancelled")
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        assert evaluations.read("new").stop_reason == "cancelled"
        # An older Reef reopens the evaluation: it changes the evaluation's row and leaves the reason's row.
        table = evaluations.table.table
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(
                table.update()
                .where(evaluations.table.condition(), table.c.evaluation_id == "new")
                .values(state="running", finished_at=None, error=None)
            )
        reopened = evaluations.read("new")
        assert (reopened.state, reopened.stop_reason) == ("running", None)
        assert evaluations.newest(limit=2)[0] == reopened
        # The older Reef fails it again, at another time. The reason of the first end does not apply to this end.
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(
                table.update()
                .where(evaluations.table.condition(), table.c.evaluation_id == "new")
                .values(state="failed", finished_at=40.0, error="the candidate did not load")
            )
        assert evaluations.read("new").stop_reason is None
        # The older Reef can also end it again at the time of the first end, for another cause. The row still does
        # not apply: its error is not the error of this end, so a retry reads the reason from this error.
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(
                table.update()
                .where(evaluations.table.condition(), table.c.evaluation_id == "new")
                .values(finished_at=22.0, error="too many rollouts failed: 7 of 10 ended (70%), over the limit of 50%")
            )
        failure_stop = evaluations.read("new")
        assert (failure_stop.finished_at, failure_stop.stop_reason) == (22.0, None)
        assert evaluation_stop_reason(failure_stop) == "failure_stop"
        # This Reef then ends it with a reason, and the old row does not get in the way.
        evaluations.reopen("new")
        assert evaluations.fail("new", error="lost", finished_at=50.0, stop_reason="rollouts_lost").stop_reason == (
            "rollouts_lost"
        )
        assert evaluations.read("new").stop_reason == "rollouts_lost"


def test_upgrade_adds_digest_storage_and_archive_keeps_it_scoped(open_durable_storage):
    pinned = replace(REQUEST, task_names=("add",), task_digests=("1" * 64,))
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        evaluations.create(evaluation_id="old", owner="service-a", request=REQUEST, created_at=10.0)
        old = evaluations.finish("old", result=RESULT, finished_at=12.0)
        with evaluations.database._transaction(write=True) as connection:
            connection.execute(DropTable(evaluations.digests))
    with closing(open_durable_storage()) as storage:
        with closing(storage.open("math")) as session, closing(storage.open("other")) as other:
            evaluations = session.evaluations
            assert evaluations.read("old") == old
            evaluations.create(evaluation_id="e1", owner="service-a", request=pinned, created_at=20.0)
            limited = evaluations.limit_rollouts("e1", 10)
            assert limited.request.task_digests == pinned.task_digests
            assert evaluations.finish("e1", result=RESULT, finished_at=25.0).request == limited.request
            separate = other.evaluations.create(
                evaluation_id="e1", owner="service-a", request=REQUEST, created_at=20.0
            )
        storage.archive("math")
        with pytest.raises(ScenarioDeletedError):
            storage.open("math")
        with closing(storage.open("other")) as other:
            assert other.evaluations.read("e1") == separate


def test_a_request_configures_exactly_one_side_of_the_policy():
    assert ArtifactEvaluationRequest.from_json(REQUEST.to_json()) == REQUEST
    model = ArtifactEvaluationRequest("r1", "harness", model="served", task_names=("add",))
    assert ArtifactEvaluationRequest.from_json(model.to_json()) == model
    for fields, message in (
        ({}, "exactly one of harness and model"),
        ({"harness": {"name": "terminus-2"}, "model": "served"}, "exactly one of harness and model"),
        ({"harness": {"kwargs": {}}}, "name or an import_path"),
        ({"model": "served", "task_names": ("add", "add")}, "distinct"),
        ({"model": "served", "rollouts_per_task": 0}, "positive integer"),
        ({"model": "served", "sandbox": ""}, "sandbox"),
        ({"model": "served", "max_concurrent_rollouts": 0}, "max_concurrent_rollouts"),
        ({"model": "served", "max_failed_fraction": 1}, "max_failed_fraction"),
        ({"model": "served", "max_failed_fraction": True}, "max_failed_fraction"),
        ({"model": "served", "log_probs": 1}, "log_probs"),
    ):
        with pytest.raises(ValueError, match=message):
            ArtifactEvaluationRequest("r1", "weights", **fields)
    with pytest.raises(ValueError, match="request is an object"):
        ArtifactEvaluationRequest.from_json({"artifact_id": "r1"})
    limited = replace(REQUEST, max_concurrent_rollouts=4, max_failed_fraction=0.5, log_probs=True)
    assert ArtifactEvaluationRequest.from_json(limited.to_json()) == limited
    stored_earlier = {
        key: value
        for key, value in REQUEST.to_json().items()
        if key not in ("max_concurrent_rollouts", "max_failed_fraction", "log_probs")
    }
    assert ArtifactEvaluationRequest.from_json(stored_earlier) == REQUEST


def test_a_request_without_an_artifact_runs_a_harness_that_calls_no_model():
    tasks = ArtifactEvaluationRequest(None, None, {"name": "nop"}, task_names=("add",), benchmark="practice")
    assert ArtifactEvaluationRequest.from_json(tasks.to_json()) == tasks
    assert "benchmark" not in REQUEST.to_json()
    with pytest.raises(ValueError, match="not an artifact"):
        tasks.evaluated_artifact()
    for artifact, fields, message in (
        ((None, None), {"harness": {"name": "terminus-2"}}, "calls no model"),
        ((None, None), {"model": "served"}, "calls no model"),
        ((None, "weights"), {"harness": {"name": "nop"}}, "artifact_id"),
        (("r1", None), {"harness": {"name": "nop"}}, "component"),
        ((None, None), {"harness": {"name": "nop"}, "log_probs": True}, "log_probs"),
        ((None, None), {"harness": {"name": "nop"}, "benchmark": ""}, "benchmark"),
    ):
        with pytest.raises(ValueError, match=message):
            ArtifactEvaluationRequest(*artifact, **fields)


@pytest.mark.parametrize(
    ("raw_error", "expected"),
    [
        ("", "no message"),
        ("   \n\t", "no message"),
        ("Stderr: None. ", "Stderr: None."),
        ("bad\x00record", "bad\\x00record"),
        ("caf\udce9", "caf\\udce9"),
    ],
)
def test_evaluation_fail_sanitizes_error_text(open_durable_storage, raw_error, expected):
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        evaluations = session.evaluations
        evaluations.create(evaluation_id="e1", owner="service-a", request=REQUEST, created_at=10.0)
        failed = evaluations.fail("e1", error=raw_error, finished_at=20.0)
        assert failed.state == "failed" and failed.error == expected
        stored = evaluations.read("e1")
        assert stored is not None and stored.error == expected


@pytest.mark.parametrize("state", ["queued", "running"])
def test_an_unloaded_evaluation_keeps_its_pinned_files_after_purge(storage, tmp_path, monkeypatch, state):
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    task = tmp_path / "add"
    task.mkdir()
    data = storage.data_store
    (item,) = data.create("owner", [NewItem("add", task, {"kind": "task"})])
    request = replace(REQUEST, task_names=("add",), task_digests=(item.digest,))
    with closing(storage.open("math")) as session:
        session.evaluations.create(evaluation_id="e1", owner="service", request=request, created_at=10, state=state)
    assert data.delete("owner", "add")
    assert data.deleted_items.purge("owner", "add")
    data.maintain()
    assert data.task_path(item).is_dir()
    with closing(storage.open("math")) as session:
        session.evaluations.fail("e1", error="cancelled", finished_at=20)
    data.maintain()
    assert not data.task_files.contains(task_partition("owner"), item.digest, "add")


@pytest.mark.parametrize("end", ["failed", "finished"])
def test_evaluation_task_pins_match_the_work_sweep_cutoff(storage, monkeypatch, end):
    digest = "1" * 64
    request = replace(REQUEST, task_names=("add",), task_digests=(digest,))
    storage.work_retention_seconds = 45 * 86400
    with closing(storage.open("math")) as session:
        session.evaluations.create(evaluation_id="e1", owner="service", request=request, created_at=10)
        if end == "failed":
            session.evaluations.fail("e1", error="cancelled", finished_at=20)
        else:
            session.evaluations.finish("e1", result=RESULT, finished_at=20)
    now = 20 + storage.work_retention_seconds
    monkeypatch.setattr(time, "time", lambda: now)
    assert storage.pinned_task_digests() == {digest}
    now += 1
    assert storage.pinned_task_digests() == set()


@pytest.mark.integration
@settings(deadline=None, max_examples=6)
@given(days=st.integers(31, 120), failed=st.booleans())
def test_task_files_survive_the_configured_evaluation_retry_window_then_expire(days, failed):
    with TemporaryDirectory() as directory:
        storage = SQLiteScenarioStorage(Path(directory) / "records")
        data = storage.data_store
        with assemble_dispatcher(
            live=LiveObjects(data_store=data),
            scenario_storage=storage,
            coordination=memory_coordination(),
            work_retention_seconds=days * 86400,
        ):
            task = Path(directory) / "add"
            task.mkdir()
            (item,) = data.create("owner", [NewItem("add", task, {"kind": "task"})])
            request = replace(REQUEST, task_names=("add",), task_digests=(item.digest,))
            ended = int(time.time())
            with closing(storage.open("math")) as session:
                session.evaluations.create(evaluation_id="e1", owner="service", request=request, created_at=ended - 1)
                if failed:
                    session.evaluations.fail("e1", error="timeout", finished_at=ended)
                else:
                    session.evaluations.finish("e1", result=RESULT, finished_at=ended)
            assert data.delete("owner", "add")
            assert data.deleted_items.purge("owner", "add")
            with pytest.MonkeyPatch.context() as patch:
                now = ended
                patch.setattr(time, "time", lambda: now)
                data.maintain()
                now += days * 86400
                data.maintain()
                assert data.task_path_for_digest("owner", item.digest).is_dir()
                now += 1
                data.maintain()
                now += data_module.TASK_FILES_TTL_SECONDS + 1
                data.maintain()
                assert not data.task_files.contains(task_partition("owner"), item.digest, "add")
