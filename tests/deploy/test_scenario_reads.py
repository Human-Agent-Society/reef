"""``ScenarioReads``: standalone and in-process reads of scenarios, owners, and evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import hypothesis
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.assembly import ScenarioReads, ServiceSettings, build_dispatcher, open_coordination
from reef.control.scenario.registration import ModelStart
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.work.evaluation import RETRY_WAIT_METADATA, item_position
from reef.plugins.data_store import evaluation_call_item
from reef.plugins.evaluation import ArtifactEvaluationRequest, EvaluationReads, PolicyModel
from reef.plugins.work_queue import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    EvaluationCall,
    EvaluationCallSummary,
    EvaluationRollout,
)
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.queries import ItemFilter
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.testing.samples import scenario_samples
from reef.testing.scenarios import scenario_session

MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"


def settings(tmp_path: Path, **overrides: object) -> ServiceSettings:
    values: dict[str, object] = {
        "agent_record_dir": str(tmp_path / "records"),
        "artifact_work_dir": str(tmp_path / "work"),
        "artifact_cache_dir": str(tmp_path / "cache"),
    }
    if "artifact_backend" not in overrides:
        values["artifact_repository"] = str(tmp_path / "artifacts.git")
    values.update(overrides)
    return ServiceSettings(**values)


@pytest.mark.integration
def test_standalone_owner_reads_follow_settlement_and_never_mix_reopened_evaluations(tmp_path: Path) -> None:
    deployment = settings(tmp_path)
    request = ArtifactEvaluationRequest("artifact-1", "weights", {"name": "native"}, task_names=("task",))
    with scenario_session(deployment, "math", owner="acme") as session:
        session.evaluations.create(evaluation_id="e1", request=request, owner="worker", created_at=1)
        session.evaluations.fail("e1", error="failed", finished_at=2)
    reads = ScenarioReads.open(deployment)
    try:
        assert reads.scenario_owner("math") == "acme"
        # A scenario without settings is its own owner.
        assert reads.scenario_owner("other") == "other"
        stored = reads.evaluation("math", "e1")
        assert stored is not None and (stored.state, stored.request.artifact_id) == ("failed", "artifact-1")
        assert reads.evaluation("math", "missing") is None
        # A status query leaves older terminal rows unchanged.
        with closing(
            open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
        ) as coordination:
            reader = EvaluationReads(reads, coordination.work_queue, reads.data)

            assert reader.status_json("math", [stored])[0]["progress"] is None
            assert reader.summaries_json("math")[0]["progress"] is None
            with reads.evaluation_store("math") as evaluations:
                assert evaluations.ended_progress(["e1"]) == {}
            # A later settlement must take precedence over the earlier queue fallback.
            with scenario_session(deployment, "math", owner="acme") as session:
                assert session.evaluations.keep_ended_progress("e1", 2, {"total": 1, "scored": 0, "benchmarks": []})

            def total(row: dict) -> int:
                progress = row["progress"]
                assert isinstance(progress, dict)
                return progress["total"]

            assert total(reader.status_json("math", [stored])[0]) == total(reader.summaries_json("math")[0]) == 1
            with scenario_session(deployment, "math", owner="acme") as session:
                store = session.evaluations
                store.reopen("e1")
                second = store.fail("e1", error="second", finished_at=3)
                assert not store.keep_ended_progress("e1", 2, {"total": 100})
                assert store.keep_ended_progress("e1", 3, {"total": 2, "scored": 0, "benchmarks": []})
            assert total(reader.status_json("math", [stored])[0]) == 1
            fresh = EvaluationReads(reads, coordination.work_queue, reads.data)
            stale, current = fresh.status_json("math", [stored, second])
            assert stale["progress"] is None and total(current) == 2
            assert total(reader.status_json("math", [second])[0]) == total(reader.summaries_json("math")[0]) == 2
        # The data store keeps the items of the owner; the scenario has none yet.
        assert list(reads.data.query("acme", ItemFilter(kind="record", scenario="math"))) == []
        assert list(scenario_samples(reads.data, "acme", "math").read([])) == []
    finally:
        reads.close()


@pytest.mark.integration
def test_standalone_reader_exports_stored_trajectory_after_reopen(tmp_path: Path) -> None:
    deployment = settings(tmp_path)
    request = ArtifactEvaluationRequest("a", "weights", {"name": "native"}, task_names=("add",))
    with scenario_session(deployment, "math", owner="acme") as session:
        session.evaluations.create(evaluation_id="eval", request=request, owner="worker", created_at=1)
    rollout = EvaluationRollout(
        "math", "eval", "a", "weights", 0, "add", 0, PolicyModel("m"), {"name": "native"}, "docker", {}
    )
    call = EvaluationCall(
        EvaluationCallSummary(0, 0, 1, 0, "/v1/chat/completions", 200, 2.0, 0.5, None, None, "stop", 0),
        {"model": "m", "messages": [{"role": "user", "content": "Add one"}]},
        {"choices": [{"message": {"role": "assistant", "content": "Two"}, "finish_reason": "stop"}]},
    )
    with closing(ScenarioReads.open(deployment)) as writer:
        writer.data.create("acme", [evaluation_call_item("math", "a", "eval", call)])
    with (
        closing(
            open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
        ) as coordination,
        closing(ScenarioReads.open(deployment)) as source,
    ):
        queue = coordination.work_queue
        kind = EVALUATION_ROLLOUT_KIND_CONTRACT
        queue.append(kind.new_work(EVALUATIONS_QUEUE, rollout.item_id(), "math", kind.kind, rollout))
        reader = EvaluationReads(source, queue, source.data)
        assert reader.trajectories_json("math", "missing", 0, 0) is None
        (trajectory,) = reader.trajectories_json("math", "eval", 0, 0)
        assert trajectory["extra"]["reef"]["records"][0]["agent_record_id"] == "eval:0:0:1:0"


@pytest.mark.property
@hypothesis.settings(max_examples=5, deadline=None)
@given(st.permutations([(1, 0), (0, 1), (0, 0)]), st.integers(0, 100))
@example([(1, 0), (0, 1), (0, 0)], 100)
def test_incremental_status_matches_full_reads_before_and_after_out_of_order_rollouts_and_removal(
    order: list[tuple[int, int]], points: int
) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        deployment = settings(Path(folder))
        score = points / 100
        request = ArtifactEvaluationRequest(
            "artifact-1", "weights", {"name": "native"}, task_names=("a", "b"), rollouts_per_task=2
        )
        with scenario_session(deployment, "math", owner="acme") as session:
            session.evaluations.create(evaluation_id="e1", request=request, owner="worker", created_at=1)
            stored = session.evaluations.read("e1")
            assert stored is not None
        with (
            closing(
                open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
            ) as coordination,
            closing(ScenarioReads.open(deployment)) as reads,
        ):
            queue = coordination.work_queue
            kind = EVALUATION_ROLLOUT_KIND_CONTRACT

            def add(task_index: int, repeat: int) -> None:
                name = request.task_names[task_index]
                rollout = EvaluationRollout(
                    "math",
                    "e1",
                    "artifact-1",
                    "weights",
                    task_index,
                    name,
                    repeat,
                    PolicyModel("m"),
                    {"name": "native"},
                    "docker",
                    {},
                )
                queue.append(kind.new_work(EVALUATIONS_QUEUE, rollout.item_id(), "math", kind.kind, rollout))

            for position in order:
                add(*position)
            reader = EvaluationReads(reads, queue, reads.data)
            whole_reads = Mock(wraps=queue.items)
            monkeypatch.setattr(queue, "items", whole_reads)

            def progress(*, score_levels: bool = False) -> dict:
                whole_reads.reset_mock()
                (status,) = reader.status_json("math", [stored], score_levels=score_levels)
                whole_reads.assert_not_called()
                assert reader.work.running_rollouts("e1", "math") == reader.rollouts("e1", "math", payload=False)
                current = status["progress"]
                assert isinstance(current, dict)
                return current

            assert (progress()["ended"], progress()["running"]) == (0, 0)
            taken = queue.take(EVALUATIONS_QUEUE, "worker", [kind.kind])
            assert taken is not None and item_position(taken.id)[1:] == tuple(order[0])
            assert progress()["running"] == 1
            finished = queue.finish(EVALUATIONS_QUEUE, taken.id, "worker", {"score": RolloutScore(score).to_json()})
            assert (progress()["ended"], progress()["running"], progress()["mean_score"]) == (1, 0, score)
            scored = reader.rollouts("e1", "math", payload=False, states=(finished.state,))
            assert [item.id for item in scored] == [finished.id]
            # The last completion counts exactly at the window edge, then ages out without a queue write.
            with monkeypatch.context() as poll:
                clock = Mock()
                poll.setattr("reef.control.evaluations.reads.reads.time", clock)
                clock.time.return_value = finished.ended_at + 1200
                first = progress(score_levels=True)
                assert first["eta_seconds"] == 3600
                first["ended"] = first["score_levels"]["pending"] = 99
                first["failed_by_cause"]["unexpected"] = 1
                again = progress(score_levels=True)
                assert (again["ended"], again["score_levels"]["pending"], again["failed_by_cause"]) == (1, 3, {})
                clock.time.return_value += 1
                assert progress()["eta_seconds"] is None
            queue.write_metadata(EVALUATIONS_QUEUE, taken.id, RETRY_WAIT_METADATA, True)
            assert progress()["ended"] == 0
            queue.write_metadata(EVALUATIONS_QUEUE, taken.id, RETRY_WAIT_METADATA, False)
            # A rollout that comes later takes its place in the order.
            add(1, 1)
            assert progress()["ended"] == 1
            assert [item_position(item.id)[1:] for item in reader.work.running_rollouts("e1", "math")] == [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
            ]
            # A removed rollout changes no other one: the reader counts them and reads them all again.
            changes = Mock(wraps=queue.prefix_changes)
            monkeypatch.setattr(queue, "prefix_changes", changes)
            rollouts = reader.work.rollouts

            def changed_before_the_whole_read(*args, **kwargs):
                # A rollout changes after the reader read the changes and before the whole read.
                queue.write_metadata(EVALUATIONS_QUEUE, rollout_ids[0], "note", 1)
                return rollouts(*args, **kwargs)

            rollout_ids = [item.id for item in reader.work.running_rollouts("e1", "math") if item.id != taken.id]
            assert queue.maintenance.delete_final(finished_before=float("inf")) == 1
            monkeypatch.setattr(reader.work, "rollouts", changed_before_the_whole_read)
            assert len(reader.work.running_rollouts("e1", "math")) == 3
            monkeypatch.setattr(reader.work, "rollouts", rollouts)
            assert progress()["ended"] == 0
            # The whole read gives no cursor: a queue can read it in pages, one after the other. The next read goes on
            # after the changes that the reader read before it.
            cursors = [call.args[1] for call in changes.call_args_list]
            assert cursors[-2] == cursors[-3]
            assert [item.id for item in reader.work.running_rollouts("e1", "math")] == rollout_ids
            another = queue.take(EVALUATIONS_QUEUE, "second", [kind.kind])
            assert another is not None and progress()["running"] == 1
            queue.finish(EVALUATIONS_QUEUE, another.id, "second", {"score": RolloutScore(1.0 - score).to_json()})
            assert (progress()["ended"], progress()["mean_score"]) == (1, 1.0 - score)


@pytest.mark.integration
def test_open_lists_registered_scenarios_lazily_without_touching_missing_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    git_lfs = fake_bin / "git-lfs"
    git_lfs.write_text("#!/bin/sh\nexit 0\n")
    git_lfs.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)

    uninitialized = settings(tmp_path / "empty")
    missing_db = Path(uninitialized.agent_record_dir) / f"{hashlib.sha256(b'missing').hexdigest()}.sqlite3"
    with closing(ScenarioReads.open(uninitialized)) as reads:
        assert reads.owns_stores is True
        assert reads.backend_factory is None
        assert reads.has_scenario("missing") is False
        assert reads.list_scenarios() == ()
        assert reads.backend_factory is not None
        assert not Path(uninitialized.artifact_repository).exists()
        assert not missing_db.exists()

    registered = settings(tmp_path / "registered")
    subprocess.run(["git", "init", "--bare", registered.artifact_repository], check=True, capture_output=True)
    dispatcher = build_dispatcher(registered, environ={})
    try:
        dispatcher.lifecycle.create_scenario("math", ModelStart("reef"))
    finally:
        dispatcher.close()

    registered_missing_db = Path(registered.agent_record_dir) / f"{hashlib.sha256(b'missing').hexdigest()}.sqlite3"
    with closing(ScenarioReads.open(registered)) as reads:
        assert reads.backend_factory is None
        assert reads.has_scenario("math") is True
        assert reads.has_scenario("missing") is False
        assert reads.list_scenarios() == ("math",)
        assert not registered_missing_db.exists()


@pytest.mark.integration
def test_mismatched_and_borrowed_reads_never_close_the_owner_and_plain_reads_can_reopen_the_database(
    tmp_path: Path,
) -> None:
    deployment = settings(tmp_path, artifact_backend={"module": MEMORY_BACKEND, "config": {"label": "memory"}})
    request = ArtifactEvaluationRequest("artifact-1", "weights", {"name": "native"}, task_names=("task",))
    missing_db = Path(deployment.agent_record_dir) / f"{hashlib.sha256(b'missing').hexdigest()}.sqlite3"
    dispatcher = build_dispatcher(deployment, environ={})
    try:
        with closing(
            build_dispatcher(
                settings(tmp_path / "peer", artifact_backend={"module": MEMORY_BACKEND, "config": {"label": "peer"}}),
                environ={},
            )
        ) as second:
            with pytest.raises(ValueError, match="same scenario registry"):
                ScenarioReads(
                    dispatcher.storage,
                    dispatcher.data.require_store(),
                    owns_stores=False,
                    directory=dispatcher.scenarios,
                    dispatcher_settings=second.settings,
                )

            for invalid in json.loads('[0, "no", null]'):
                with pytest.raises(TypeError, match="owns_stores must be a boolean"):
                    ScenarioReads(dispatcher.storage, dispatcher.data.require_store(), owns_stores=invalid)
        dispatcher.lifecycle.create_scenario("math", ModelStart("reef"))
        dispatcher.settings.set_scenario_owner("math", "acme")
        reads = ScenarioReads.from_dispatcher(dispatcher)
        assert reads.owns_stores is False
        assert reads.has_scenario("math") is True
        assert reads.has_scenario("missing") is False
        assert reads.list_scenarios() == ("math",)
        assert not missing_db.exists()
        assert reads.scenario_owner("math") == "acme"
        with reads.evaluation_store("math") as store:
            store.create(evaluation_id="e1", request=request, owner="worker", created_at=1)
        stored = reads.evaluation("math", "e1")
        assert stored is not None and stored.request.artifact_id == "artifact-1"
        assert reads.evaluation("math", "missing") is None
        reads.close()
        # Closing borrowed reads must leave the live dispatcher and its stores open.
        assert not dispatcher.lifecycle.local_workers.closed.is_set()
        assert dispatcher.scenarios.has("math") is True
        assert dispatcher.storage.read_settings("math").owner == "acme"
        assert dispatcher.evaluation_reads.get("math", "e1") is not None
        assert list(dispatcher.data.require_store().query("acme", ItemFilter(kind="record", scenario="math"))) == []
    finally:
        dispatcher.close()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    with closing(ScenarioReads(storage, storage.data)) as reads:
        assert reads.owns_stores is True
        with pytest.raises(RuntimeError, match="open\\(settings\\) or from_dispatcher\\(dispatcher\\)"):
            reads.has_scenario("math")
        with pytest.raises(RuntimeError, match="open\\(settings\\) or from_dispatcher\\(dispatcher\\)"):
            reads.list_scenarios()
        assert reads.scenario_owner("math") == "acme"
        assert reads.evaluation("math", "e1") == stored


@contextmanager
def ended_rollouts(tmp_path):
    deployment = settings(tmp_path)
    request = ArtifactEvaluationRequest(
        "artifact-1",
        "weights",
        {"name": "native"},
        task_names=("a", "b", "c"),
        rollouts_per_task=500,
        collection=EvaluationCollection("sample", "task", (("first", ("a", "b")), ("last", ("c",)))),
    )
    with scenario_session(deployment, "math", owner="acme") as session:
        session.evaluations.create(evaluation_id="e1", request=request, owner="worker", created_at=1)
        session.evaluations.fail("e1", error="failed", finished_at=2)
    with (
        closing(
            open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
        ) as coordination,
        closing(ScenarioReads.open(deployment)) as reads,
    ):
        queue = coordination.work_queue
        kind = EVALUATION_ROLLOUT_KIND_CONTRACT

        def add(i, j, score, evaluation_id="e1"):
            rollout = EvaluationRollout(
                "math",
                evaluation_id,
                "artifact-1",
                "weights",
                i,
                request.task_names[i],
                j,
                PolicyModel("m"),
                {"name": "native"},
                "docker",
                {},
            )
            queue.append(kind.new_work(EVALUATIONS_QUEUE, rollout.item_id(), "math", kind.kind, rollout))
            taken = queue.take(EVALUATIONS_QUEUE, "w", [kind.kind])
            assert taken.id == rollout.item_id()
            queue.finish(EVALUATIONS_QUEUE, taken.id, "w", {"score": score})
            return taken.id

        yield reads, queue, add


def test_ended_rollout_pages_recheck_replacements_and_retention_during_lookup(tmp_path, monkeypatch):
    """Even unchanged finish times do not pin queue history. A hit only needs the page's details."""
    with ended_rollouts(tmp_path) as (reads, queue, add):
        reader = EvaluationReads(reads, queue, reads.data)

        def page(failed=False):
            return reader.rollout_page_json(
                "math",
                "e1",
                offset=0,
                limit=1,
                calls=False,
                state="failed" if failed else "all",
                lowest_first=not failed,
            )

        later = add(1, 12, "failed")
        first = add(1, 0, "failed")
        add(2, 0, 0.5)
        add(0, 0, 0.5)
        read_items = queue.read_items
        fetched = []

        def read_page(name, ids, *, payload):
            fetched.extend(ids)
            return read_items(name, ids, payload=payload)

        monkeypatch.setattr(queue, "read_items", read_page)
        # Cold SQL ranking needs the outcomes, but only this page needs full items.
        projected = Mock(wraps=queue.prefix_outcomes)
        monkeypatch.setattr(queue, "prefix_outcomes", projected)
        assert page()["rollouts"][0]["task"] == "a"
        assert len(fetched) == 1
        fetched.clear()
        assert page(True)["total"] == 2
        assert fetched == [first]
        fetched.clear()
        subset = reader.rollout_page_json(
            "math", "e1", offset=1, limit=1, calls=False, state="failed", benchmark="first", lowest_first=True
        )
        assert subset["total"] == 2 and subset["rollouts"][0]["repeat"] == 12
        assert fetched == [later]
        fetched.clear()
        last = reader.rollout_page_json(
            "math", "e1", offset=0, limit=1, calls=False, benchmark="last", lowest_first=True
        )
        assert last["total"] == 500 and last["rollouts"][0]["task"] == "c"
        assert len(fetched) == 1
        projected.assert_called_once()
        # Remote reads advance a queue-wide cursor even for changes to another evaluation.
        other = add(0, 0, 0.5, "e2")
        scanned = []
        prefix_changes = queue.prefix_changes

        def remote_changes(name, sequence, **kwargs):
            changes = queue.read_changes(name, sequence, payload=False)
            scanned.extend(item.id for item in changes)
            result = prefix_changes(name, sequence, **kwargs)
            return replace(result, sequence=changes[-1].changed_sequence) if changes else result

        with monkeypatch.context() as feed:
            feed.setattr(queue, "prefix_changes", remote_changes)
            assert page(True)["total"] == page(True)["total"] == 2
            assert scanned == [other]

            # A busy feed can return every row. Do not fetch the entire evaluation a second time.
            def whole(name, sequence, **kwargs):
                return replace(prefix_changes(name, 0, **kwargs), sequence=sequence, complete=True)

            feed.setattr(queue, "prefix_changes", whole)
            full_reads = Mock(wraps=queue.items)
            feed.setattr(queue, "items", full_reads)
            assert page(True)["total"] == 2
            full_reads.assert_not_called()
        # Same count, new sequence. A waiting rollout no longer counts as a failure.
        queue.write_metadata(EVALUATIONS_QUEUE, first, RETRY_WAIT_METADATA, True)
        assert page(True)["total"] == 1
        assert page(True)["rollouts"][0]["repeat"] == 12

        def expire(name, ids, *, payload):
            found = read_items(name, ids, payload=payload)
            assert queue.maintenance.delete_final(finished_before=float("inf")) == 5
            return found

        monkeypatch.setattr(queue, "read_items", expire)
        assert page(True)["total"] == 0
        assert page()["rollouts"][0]["state"] == "waiting"


def test_failure_page_reloads_when_a_new_repeat_masks_retention_during_lookup(tmp_path, monkeypatch):
    with ended_rollouts(tmp_path) as (reads, queue, add):
        reader = EvaluationReads(reads, queue, reads.data)
        old = add(1, 0, "failed")
        read_items, prefix_changes = queue.read_items, queue.prefix_changes

        def expire(name, ids, *, payload):
            assert list(ids) == [old]
            assert queue.maintenance.delete_final(finished_before=float("inf")) == 1
            return read_items(name, ids, payload=payload)

        def insert_before_count(name, sequence, **kwargs):
            # SQL reads changed rows and the prefix count in different statements.
            delta = prefix_changes(name, sequence, **kwargs)
            assert delta.count == 0
            add(1, 1, "failed")
            return replace(delta, count=prefix_changes(name, sequence, **kwargs).count)

        monkeypatch.setattr(queue, "read_items", expire)
        monkeypatch.setattr(queue, "prefix_changes", insert_before_count)
        page = reader.rollout_page_json("math", "e1", offset=0, limit=1, calls=False, state="failed")
        assert page["total"] == 1
        assert page["rollouts"][0]["repeat"] == 1


@pytest.mark.property
@hypothesis.settings(max_examples=8, deadline=None)
@given(st.booleans(), st.booleans(), st.booleans())
@example(False, False, False)
@example(True, True, True)
def test_retention_between_changed_rows_and_count_does_not_cache_deleted_rollouts(
    lowest_first: bool, reverse: bool, same_count: bool
) -> None:
    with TemporaryDirectory() as folder, ended_rollouts(Path(folder)) as (reads, queue, add):
        reader = EvaluationReads(reads, queue, reads.data)

        def page(source):
            return source.rollout_page_json(
                "math",
                "e1",
                offset=0,
                limit=1,
                calls=False,
                state="all" if lowest_first else "failed",
                lowest_first=lowest_first,
            )

        expired = add(int(reverse), 0, 0.0 if lowest_first else "failed")
        survivor = add(int(not reverse), 0, 0.75)
        assert page(reader)["rollouts"][0]["task_index"] == int(reverse)
        queue.write_metadata(EVALUATIONS_QUEUE, expired, "note", 1)
        keep = [survivor]
        if same_count:
            # A new repeat offsets the deletion, so even the previous count still matches.
            keep.append(add(int(not reverse), 1, 0.75))
        prefix_changes = queue.prefix_changes

        def retain_between_reads(name, sequence, **kwargs):
            # PostgreSQL can see retention between the changed rows and their separate count.
            delta = prefix_changes(name, sequence, **kwargs)
            if any(item.id == expired for item in delta.items):
                assert queue.maintenance.delete_final(finished_before=float("inf"), keep={name: keep}) == 1
                count = prefix_changes(name, sequence, **kwargs).count
                assert count == len(delta.items)
                return replace(delta, count=count)
            return delta

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(queue, "prefix_changes", retain_between_reads)
            page(reader)
        # The delta and the surviving set are the same size, but their identities differ.
        assert queue.read(EVALUATIONS_QUEUE, expired) is None
        assert page(reader) == page(EvaluationReads(reads, queue, reads.data))
