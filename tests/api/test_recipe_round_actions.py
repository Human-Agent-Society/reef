"""The actions of a recipe round (RFC #2370 §5): ``src`` reads the scenario's records, registers some of them as a
trajectory set, trains on it and proposes the artifact; each action keeps its first result under its key."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import sqlalchemy.event
from aiohttp.test_utils import TestClient
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.backend import DefaultStart
from reef.control.dispatcher import Dispatcher
from reef.control.operations import recipe_sets
from reef.control.recipe.rounds.models import SetPlan, fingerprint_of
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.training import round_request_id
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.storage.data.items import NewItem
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.record_items import ItemRecordStore
from tests.support.polling import became_true
from tests.support.records import inference, report
from tests.support.round_scripts import TOKEN, SavingComponent, bearer
from tests.support.runtime_stubs import RecordedJob, StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for, served

AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUND = "/reef/scenarios/s/rounds/v1"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]}


def in_round(
    dispatcher: Dispatcher,
    check: Callable[[TestClient, str, dict[str, str]], Awaitable[None]],
    *,
    actions: tuple[str, ...] = ("register_set",),
    objectives: tuple[str, ...] = (),
) -> None:
    """Run ``check`` with a client, the run ID and the ``src`` header of the open round 0 of a run of ``s`` that
    permits ``actions`` and ``objectives``, and then close ``dispatcher``."""
    dispatcher.lifecycle.round_loop.stop()

    async def opened(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
        with dispatcher.lifecycle.access.locked("s") as current:
            runs = scenario_recipe_runs(current)
            run_id = runs.start("0" * 64, "weights", {}, actions=actions, objectives=objectives).run_id
            scenario_recipe_rounds(current, run_id).open(0, 1, None, None)
        await check(client, run_id, bearer(run_id, "src"))

    served(dispatcher, opened, token=TOKEN)


def nothing_written(dispatcher, run_id: str, key: str) -> bool:
    """Whether the actions of ``key`` wrote no trajectory set and filed no training request."""
    sets = dispatcher.data.store.stored_sets.read("s", "trajectory_set", source_key=f"recipe-round:s:{run_id}:{key}")
    return (
        sets == ()
        and dispatcher.coordination.work_queue.read(TRAINING_REQUESTS_QUEUE, round_request_id(run_id, key)) is None
    )


def remove_records(dispatcher: Dispatcher, *record_ids: str) -> None:
    """Remove the records of ``s`` from the data store, as retention does."""
    for record_id in record_ids:
        assert dispatcher.data.store.delete("s", f"s/{record_id}")


def call(record_id: str, question: str):
    return inference(record_id, scenario="s", messages=[{"role": "user", "content": question}], response=REPLY)


@pytest.mark.integration
def test_src_registers_records_as_a_set_trains_it_and_proposes_the_artifact(tmp_path: Path) -> None:
    batches: list[RecordedJob] = []
    component = SavingComponent(batches, DefaultStart())
    component.checkpoint_root = tmp_path / "checkpoints"
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(tmp_path, live=live_objects(component, runtime))

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for record in (call("i1", "2+2"), report("r1", "i1", scenario="s", score=1.0), call("i2", "3+1")):
            dispatcher.records.accept_record(record)
        tests = bearer(run_id, "tests")

        page = await (await client.get(f"{ROUND}/records", headers=src)).json()
        assert [row["agent_record_id"] for row in page["records"]] == ["i1", "r1", "i2"]
        assert next(row for row in page["records"] if row["agent_record_id"] == "r1")["score"] == 1.0
        detail = await client.get(f"{ROUND}/records/i1", headers=src)
        assert (await detail.json())["payload"]["response"] == REPLY

        # A report gives the trajectory of the call that it references; an inference record its own.
        body = {"key": "set-0", "records": ["r1", "i2"]}
        made = await client.post(f"{ROUND}/sets", headers=src, json=body)
        assert made.status == 200, await made.text()
        registered = await made.json()
        assert (registered["records"], registered["trajectory_count"]) == (2, 2)
        assert await (await client.post(f"{ROUND}/sets", headers=src, json=body)).json() == registered
        assert await (await client.get(f"{ROUND}/sets/{body['key']}", headers=src)).json() == registered
        assert (await client.get(f"{ROUND}/sets/other", headers=src)).status == 404
        other = await client.post(f"{ROUND}/sets", headers=src, json={**body, "records": ["i1"]})
        assert other.status == 409 and "another register_set request" in await other.text()

        train = {"key": "train-0", "sets": [{"name": registered["set"]}], "objective": "sft"}
        filed = await client.post(f"{ROUND}/train", headers=src, json=train)
        assert filed.status == 200, await filed.text()
        request_id = (await filed.json())["request_id"]
        assert await (await client.post(f"{ROUND}/train", headers=src, json=train)).json() == {
            "request_id": request_id
        }
        other_train = await client.post(f"{ROUND}/train", headers=src, json={**train, "text": "another"})
        assert other_train.status == 409 and "another train request" in await other_train.text()

        async with asyncio.timeout(20):
            while (progress := await (await client.get(f"{ROUND}/train/train-0", headers=src)).json())[
                "state"
            ] != "finished":
                assert progress["state"] in ("queued", "running"), progress
                await asyncio.sleep(0.05)
        assert progress["request_id"] == request_id and progress["artifact_id"] is not None
        assert len(batches) == 1 and len(batches[0].samples) == 2 and batches[0].request_id == request_id
        assert component.submitted[0].parameters["objective"] == "sft"
        proposed = await client.post(f"{ROUND}/propose", headers=src, json={"artifact_id": progress["artifact_id"]})
        assert (await proposed.json())["candidates"] == [progress["artifact_id"]]

        # The tests read the records and the training, and neither register nor train.
        assert (await client.get(f"{ROUND}/train/train-0", headers=tests)).status == 200
        for path, sent in (("sets", {"key": "set-1", "records": ["i1"]}), ("train", {**train, "key": "t-1"})):
            refused = await client.post(f"{ROUND}/{path}", headers=tests, json=sent)
            assert refused.status == 403 and "only src may" in await refused.text()

    in_round(dispatcher, check, actions=("register_set", "train"), objectives=("sft",))


@pytest.mark.integration
def test_an_action_refuses_a_bad_request_and_keeps_no_result(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for path, body in (
            ("sets", {"key": "k", "records": []}),
            ("sets", {"key": "k", "records": ["a"], "extra": 1}),
            ("sets", {"key": "k", "records": [{"record": "a"}]}),
            ("sets", {"key": "k", "records": [{"record": "a", "group": ""}]}),
            ("sets", {"key": "k", "records": ["a", {"record": "a", "group": "g"}]}),
            ("train", {"key": "k", "objective": "sft", "sets": [{"name": "no-such-set"}]}),
            ("train", {"key": "k", "objective": "sft", "sets": []}),
            ("train", {"key": "k", "objective": "sft", "sets": None}),
            # A backend would choose the algorithm of these itself, past the objectives that the recipe may train.
            ("train", {"key": "k", "sets": [{"name": "picked"}]}),
            ("train", {"key": "k", "objective": "sft", "parameters": {"harness": {"method": "a.b:C"}}}),
            ("train", {"key": "k", "objective": "sft", "parameters": {"objective": "opd"}}),
            ("resume", {"new_records": 0}),
            ("resume", {"new_records": 1, "at": 5}),
            ("resume", {"done": "no-such-train"}),
            ("finish", {"reason": ""}),
        ):
            refused = await client.post(f"{ROUND}/{path}", headers=src, json=body)
            assert refused.status == 400, (path, body, await refused.text())
        # No refused action wrote anything.
        assert nothing_written(dispatcher, run_id, "k")
        unknown = await client.get(f"{ROUND}/train/k", headers=src)
        assert unknown.status == 404 and "no train action with the key 'k'" in await unknown.text()

    in_round(dispatcher, check, actions=("register_set", "train"), objectives=("sft", "opd"))


@pytest.mark.integration
def test_an_action_or_objective_that_the_recipe_does_not_permit_is_refused(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        dispatcher.records.accept_record(call("i1", "2+2"))
        unlisted = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["i1"]})
        assert unlisted.status == 403 and "permissions.actions" in await unlisted.text()
        objective = await client.post(f"{ROUND}/train", headers=src, json={"key": "k", "objective": "sft"})
        assert objective.status == 403 and "permissions.objectives" in await objective.text()
        assert nothing_written(dispatcher, run_id, "k")

    in_round(dispatcher, check, actions=("train",))


@pytest.mark.integration
def test_the_run_keeps_the_identity_of_a_train_request_after_its_queue_item_is_gone(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        with dispatcher.lifecycle.access.locked("s") as current:
            rounds = scenario_recipe_rounds(current, run_id)
            # The key filed a request whose queue item the work retention deleted since.
            train = {"key": "t", "sets": [{"name": "picked"}], "objective": "sft"}
            request = {
                "session": "",
                "artifact_id": "",
                "sets": [{"name": "picked"}],
                "parameters": {"objective": "sft"},
                "text": f"recipe run {run_id}: t",
            }
            rounds.write_filed_request("t", fingerprint_of({"key": "t", **request}))
        other = await client.post(f"{ROUND}/train", headers=src, json={**train, "text": "another"})
        assert other.status == 409
        same = await client.post(f"{ROUND}/train", headers=src, json=train)
        assert same.status == 200
        assert (await same.json())["request_id"] == round_request_id(run_id, "t")
        # Nothing is filed again.
        assert dispatcher.coordination.work_queue.read(TRAINING_REQUESTS_QUEUE, round_request_id(run_id, "t")) is None

    in_round(dispatcher, check, actions=("train",), objectives=("sft",))


@pytest.mark.integration
def test_a_queued_request_keeps_its_key_when_the_trainer_does_not_wake(tmp_path: Path, monkeypatch) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(tmp_path, live=live_objects(UploadComponent(batches, DefaultStart()), runtime))

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        dispatcher.records.accept_record(call("i1", "2+2"))

        made = await (await client.post(f"{ROUND}/sets", headers=src, json={"key": "s0", "records": ["i1"]})).json()

        def no_wake(current) -> None:
            raise RuntimeError("cannot start a thread")

        monkeypatch.setattr(dispatcher.lifecycle.local_workers, "wake", no_wake)
        train = {"key": "t0", "sets": [{"name": made["set"]}], "objective": "sft"}
        filed = await client.post(f"{ROUND}/train", headers=src, json=train)
        assert filed.status == 200, await filed.text()
        # The request is queued, and a repeat of the call finds it.
        progress = await (await client.get(f"{ROUND}/train/t0", headers=src)).json()
        assert progress["state"] == "queued" and progress["request_id"] == (await filed.json())["request_id"]
        assert (await client.post(f"{ROUND}/train", headers=src, json=train)).status == 200

    in_round(dispatcher, check, actions=("register_set", "train"), objectives=("sft",))


@pytest.mark.integration
def test_a_set_registration_is_whole_or_absent_and_its_key_keeps_its_request(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for record_id in ("i1", "i2", "i3", "i4", "i5"):
            dispatcher.records.accept_record(call(record_id, record_id))
        with dispatcher.lifecycle.access.locked("s") as current:
            rounds = scenario_recipe_rounds(current, run_id)

        # A completed set answers again after retention removed its records.
        done = await (
            await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["i4", "i5"]})
        ).json()
        remove_records(dispatcher, "i4", "i5")
        again = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["i4", "i5"]})
        assert again.status == 200 and await again.json() == done == {**done, "trajectory_count": 2, "skipped": []}

        # A call that stopped before its set left no item. Retention then removed a record. The retry writes the
        # items of the records that the scenario keeps, and its answer says so.
        store = dispatcher.data.store
        create_set = store.trajectory_writes.create_set

        def stopped(*args, **kwargs):
            raise ConnectionError("control stopped")

        monkeypatch.setattr(store.trajectory_writes, "create_set", stopped)
        body = {"key": "k2", "records": ["i1", "i2"]}
        assert (await client.post(f"{ROUND}/sets", headers=src, json=body)).status == 500
        monkeypatch.setattr(store.trajectory_writes, "create_set", create_set)
        assert (await client.get(f"{ROUND}/sets/k2", headers=src)).status == 404
        assert store.count("s", ItemFilter(kind="trajectory")) == done["trajectory_count"]
        remove_records(dispatcher, "i2")
        retried = await client.post(f"{ROUND}/sets", headers=src, json=body)
        assert retried.status == 200, await retried.text()
        result = await retried.json()
        assert (result["trajectory_count"], result["skipped"]) == (1, ["i2"])
        assert await (await client.post(f"{ROUND}/sets", headers=src, json=body)).json() == result
        assert await (await client.get(f"{ROUND}/sets/k2", headers=src)).json() == result
        other = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k2", "records": ["i1"]})
        assert other.status == 409

        # An earlier release wrote the plan and the items before the set, and stopped in between. The key alone makes
        # the set, although the record is gone.
        request = {"key": "k4", "records": ["i3"], "title": "k4"}
        plan = SetPlan(fingerprint_of(request), "earlier", 1, 1, (), "k4")
        rounds.store.write_state_document(key=f"{rounds.prefix}set/k4", document=json.dumps(plan.document()))
        assert (await client.get(f"{ROUND}/sets/k4", headers=src)).status == 404
        (item,) = store.query("s", ItemFilter(kind="trajectory", trajectory_set=result["set"]))
        metadata = {"kind": "trajectory", "scenarios": {"s": "train"}, "trajectory_sets": ["earlier"]}
        store.create("s", [NewItem("recipe-round/earlier/i3.0", item.content, metadata)])
        remove_records(dispatcher, "i3")
        read = await client.get(f"{ROUND}/sets/k4", headers=src)
        assert read.status == 200 and await read.json() == plan.result()
        finished = await client.post(f"{ROUND}/sets", headers=src, json=request)
        assert finished.status == 200 and await finished.json() == plan.result()
        assert store.stored_sets.read("s", "trajectory_set", names=["earlier"])

        # A plan of a release that kept no title takes the one of its request, and not the one of another request.
        request = {"key": "k5", "records": ["i3"], "title": "mine"}
        plan = SetPlan(fingerprint_of(request), "untitled", 1, 0, ("i3",))
        rounds.store.write_state_document(key=f"{rounds.prefix}set/k5", document=json.dumps(plan.document()))
        finished = await client.post(f"{ROUND}/sets", headers=src, json=request)
        assert finished.status == 200 and await finished.json() == plan.result()
        (made,) = store.stored_sets.read("s", "trajectory_set", names=["untitled"])
        assert made.attributes["title"] == "mine"

        # Another call makes the set of the key while this one finds the items of an earlier plan: its plan holds.
        request = {"key": "k6", "records": ["i3"], "title": "k6"}
        earlier = SetPlan(fingerprint_of(request), "restored", 1, 0, ("i3",), "k6")
        held = SetPlan(fingerprint_of(request), "held", 2, 0, ("i3", "i4"), "k6")
        rounds.store.write_state_document(key=f"{rounds.prefix}set/k6", document=json.dumps(earlier.document()))

        def written(data, owner, _plan) -> bool:
            rounds.write_set_plan("k6", held)
            source = f"recipe-round:s:{rounds.run_id}:k6"
            data.stored_sets.create(owner, "trajectory_set", name="held", source_key=source, attributes={})
            return True

        with monkeypatch.context() as patch:
            patch.setattr(recipe_sets, "earlier_items_written", written)
            answer = await client.post(f"{ROUND}/sets", headers=src, json=request)
        assert answer.status == 200 and await answer.json() == held.result()

        # A title that the set refuses writes neither a plan nor an item.
        refused = await client.post(
            f"{ROUND}/sets", headers=src, json={"key": "k3", "records": ["i1"], "title": "t" * 17000}
        )
        assert refused.status == 400
        with dispatcher.lifecycle.access.locked("s") as current:
            assert not rounds.store.state_document_keys(prefix=f"{rounds.prefix}set/k3")

    in_round(dispatcher, check)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 3), st.sets(st.integers(0, 2)), st.sampled_from(["set_trajectories", "create_set"]))
@example(1, {0}, "create_set")
@example(1, {0}, "set_trajectories")
def test_calls_of_one_request_at_a_time_answer_the_set_that_they_wrote(
    retries: int, lost: set[int], held: str
) -> None:
    """Retention removes the records ``lost`` and the client sends its request again, while the first call waits
    before its plan (``set_trajectories``) or before its set (``create_set``). The calls share no lock, so they also
    stand for a control instance that lost the lease and for the next one."""
    names = ["i0", "i1", "i2"]
    answers: list[dict[str, object]] = []
    stored: list[str] = []
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        dispatcher = dispatcher_for(Path(directory))
        owner = recipe_sets if held == "set_trajectories" else dispatcher.data.store.trajectory_writes
        run, waits, go_on = getattr(owner, held), threading.Event(), threading.Event()

        def wait_once(*args, **kwargs):
            # Only the first call waits, and it has read its records by then.
            first = not waits.is_set()
            given = run(*args, **kwargs) if held == "set_trajectories" else None
            if first:
                waits.set()
                assert go_on.wait(20)
            return given if held == "set_trajectories" else run(*args, **kwargs)

        async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
            for name in names:
                dispatcher.records.accept_record(call(name, name))
            patch.setattr(owner, held, wait_once)
            body = {"key": "k", "records": names}
            first = asyncio.create_task(client.post(f"{ROUND}/sets", headers=src, json=body))
            assert await asyncio.to_thread(waits.wait, 20)
            remove_records(dispatcher, *(names[number] for number in lost))
            others = [client.post(f"{ROUND}/sets", headers=src, json=body) for _ in range(retries)]
            responses = await asyncio.wait_for(asyncio.gather(*others), 20)
            go_on.set()
            for response in (await first, *responses, await client.get(f"{ROUND}/sets/k", headers=src)):
                assert response.status == 200, await response.text()
                answers.append(await response.json())
            # Every trajectory of the scenario: it would also train on one outside the set.
            stored.extend(item.item_id for item in dispatcher.data.store.query("s", ItemFilter(kind="trajectory")))

        in_round(dispatcher, check)
    assert len(answers) == retries + 2 and all(answer == answers[0] for answer in answers)
    assert all(item_id.startswith(f"recipe-round/{answers[0]['set']}/") for item_id in stored)
    assert answers[0]["trajectory_count"] == len(stored) == len(names) - len(answers[0]["skipped"])


@pytest.mark.integration
def test_a_record_s_group_is_the_group_of_its_trajectories(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for number in range(3):
            dispatcher.records.accept_record(call(f"i{number}", "2+2?"))
            dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", score=number / 2))
        records = [{"record": "r0", "group": "g0"}, {"record": "r1", "group": "g0"}, "r2"]
        made = await client.post(f"{ROUND}/sets", headers=src, json={"key": "plain", "records": records})
        assert made.status == 200, await made.text()
        items = dispatcher.data.store.query(
            "s", ItemFilter(kind="trajectory", trajectory_set=(await made.json())["set"])
        )
        groups = {item.item_id.rsplit("/", 1)[-1]: item.metadata.get("group_id") for item in items}
        assert groups == {"r0.0": "g0", "r1.0": "g0", "r2.0": None}
        # Another group is another request.
        other = [{"record": "r0", "group": "g1"}, {"record": "r1", "group": "g0"}, "r2"]
        refused = await client.post(f"{ROUND}/sets", headers=src, json={"key": "plain", "records": other})
        assert refused.status == 409

    in_round(dispatcher, check)


@pytest.mark.integration
def test_a_record_s_teacher_and_weight_are_in_each_of_its_trajectories(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for number in range(2):
            dispatcher.records.accept_record(call(f"i{number}", "2+2?"))
            dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", score=1.0))

        # A call record reads as a chat template reads it: what a script writes a teacher request from.
        detail = await (await client.get(f"{ROUND}/records/i0", headers=src)).json()
        assert detail["call"] == {
            "messages": [{"role": "user", "content": "2+2?"}],
            "tools": None,
            "reply": "4",
            "reply_message": {"role": "assistant", "content": "4"},
        }
        assert detail["trajectory"] == [{"record": "i0", "artifact_id": None, "kept": True}]
        # A call's session tag and declared parent are in the listing, for a script that follows sessions.
        tagged = inference(
            "i-tagged",
            scenario="s",
            messages=[{"role": "user", "content": "Go on."}],
            response=REPLY,
            metadata={"tags": {"session": "chat-1"}, "parent": "i0"},
        )
        dispatcher.records.accept_record(tagged)
        page = await (await client.get(f"{ROUND}/records", headers=src, params={"request_type": "inference"})).json()
        rows = {row["agent_record_id"]: row for row in page["records"]}
        assert (rows["i-tagged"]["tags"], rows["i-tagged"]["parent"]) == ({"session": "chat-1"}, "i0")
        assert (rows["i0"]["tags"], rows["i0"]["parent"]) == ({}, None)
        # A report's own metadata is no call's declaration.
        dispatcher.records.accept_record(
            report("r-tagged", "i-tagged", scenario="s", metadata={"tags": {"session": "x"}, "parent": "i0"})
        )
        page = await (await client.get(f"{ROUND}/records", headers=src, params={"request_type": "report"})).json()
        (tagged_report,) = [row for row in page["records"] if row["agent_record_id"] == "r-tagged"]
        assert (tagged_report["tags"], tagged_report["parent"]) == ({}, None)
        assert "call" not in await (await client.get(f"{ROUND}/records/r0", headers=src)).json()

        teacher = {"messages": [{"role": "user", "content": "2+2? Correct solution: 4"}], "max_tokens": 64}
        records = [{"record": "r0", "teacher": teacher, "weight": 1}, {"record": "r1", "weight": 0, "reward": -1}]
        made = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": records})
        assert made.status == 200, await made.text()
        items = dispatcher.data.store.query(
            "s", ItemFilter(kind="trajectory", trajectory_set=(await made.json())["set"])
        )
        by_name = {item.item_id.rsplit("/", 1)[-1]: dict(item.content)["extra"]["reef"] for item in items}
        assert by_name["r0.0"]["teacher"] == {**teacher, "tools": None, "max_prompt_tokens": 0}
        # Each trajectory has the time of its last call.
        created = {
            number: dispatcher.lifecycle.registry.require("s").records.read("s", f"i{number}") for number in range(2)
        }
        for number, weight in ((0, 1.0), (1, 0.0)):
            assert by_name[f"r{number}.0"]["training"] == {
                "distill_sample_weight": weight,
                "rollout_created_at": created[number].created_at,
            }
        assert "teacher" not in by_name["r1.0"]
        # A record's reward replaces its report's score; the others keep theirs.
        assert (by_name["r0.0"]["reward"], by_name["r1.0"]["reward"]) == (1.0, -1.0)

        for refused in (
            [{"record": "r0"}],
            [{"record": "r0", "weight": -1}],
            [{"record": "r0", "weight": True}],
            [{"record": "r0", "teacher": {"tools": []}}],
            [{"record": "r0", "teacher": {"messages": ["text"]}}],
            [{"record": "r0", "teacher": {"messages": "text"}}],
            [{"record": "r0", "teacher": {"messages": [], "max_tokens": -1}}],
            [{"record": "r0", "teacher": {"messages": [], "other": 1}}],
            [{"record": "r0", "weight": 10**400}],
            [{"record": "r0", "reward": "high"}],
            [{"record": "r0", "reward": False}],
            [{"record": "r0", "reward": 10**400}],
        ):
            answer = await client.post(f"{ROUND}/sets", headers=src, json={"key": "bad", "records": refused})
            assert answer.status == 400, (refused, await answer.text())
        # A call that follows an earlier one: without a teacher, the record gives the whole trajectory; with one, the
        # call alone, which the teacher request describes.
        first = [{"role": "user", "content": "2+2?"}]
        dispatcher.records.accept_record(inference("i-first", scenario="s", messages=first, response=REPLY))
        second = [*first, {"role": "assistant", "content": "4"}, {"role": "user", "content": "Sure?"}]
        dispatcher.records.accept_record(inference("i-second", scenario="s", messages=second, response=REPLY))
        dispatcher.records.accept_record(report("r-second", "i-second", scenario="s", score=1.0))
        for key, entry in (("whole", "r-second"), ("alone", {"record": "r-second", "teacher": teacher})):
            made = await client.post(f"{ROUND}/sets", headers=src, json={"key": key, "records": [entry]})
            assert made.status == 200, await made.text()
            (item,) = dispatcher.data.store.query(
                "s", ItemFilter(kind="trajectory", trajectory_set=(await made.json())["set"])
            )
            # A reply that the trajectory copies from a later request trains nothing; the others are the replies
            # of the calls that the record gives.
            steps = dict(item.content)["steps"]
            replies = [step for step in steps if step["source"] == "agent" and not step.get("is_copied_context")]
            assert len(replies) == (2 if key == "whole" else 1), key

        # Without messages, the teacher reads the student's own sequence.
        own = [{"record": "i0", "teacher": {"messages": None, "max_tokens": 64}, "reward": 0}]
        made = await client.post(f"{ROUND}/sets", headers=src, json={"key": "own", "records": own})
        assert made.status == 200, await made.text()
        (item,) = dispatcher.data.store.query(
            "s", ItemFilter(kind="trajectory", trajectory_set=(await made.json())["set"])
        )
        assert dict(item.content)["extra"]["reef"]["teacher"] == {
            "messages": None,
            "tools": None,
            "max_prompt_tokens": 0,
            "max_tokens": 64,
        }

        # Teacher candidates: each a hint and its request; an anchor reads the student's own sequence.
        hinted = {"hint": "Add the units.", "messages": [{"role": "user", "content": "2+2? Add the units."}]}
        candidates = [hinted, {"hint": "", "messages": None}]
        made = await client.post(
            f"{ROUND}/sets",
            headers=src,
            json={"key": "candidates", "records": [{"record": "i0", "teachers": candidates, "reward": 1}]},
        )
        assert made.status == 200, await made.text()
        (item,) = dispatcher.data.store.query(
            "s", ItemFilter(kind="trajectory", trajectory_set=(await made.json())["set"])
        )
        assert dict(item.content)["extra"]["reef"]["teacher_candidates"] == [
            {**hinted, "tools": None, "max_prompt_tokens": 0, "max_tokens": 0},
            {"hint": "", "messages": None, "tools": None, "max_prompt_tokens": 0, "max_tokens": 0},
        ]
        for refused in (
            [{"record": "i0", "teachers": []}],
            [{"record": "i0", "teachers": [hinted] * 17}],
            [{"record": "i0", "teachers": [{"hint": 3, "messages": None}]}],
            [{"record": "i0", "teachers": [{}]}],
            [{"record": "i0", "teachers": [{"hint": "Add units."}]}],
            [{"record": "i0", "teachers": [{"hint": "", "messages": "text"}]}],
            [{"record": "i0", "teachers": [hinted], "teacher": teacher}],
        ):
            answer = await client.post(f"{ROUND}/sets", headers=src, json={"key": "bad", "records": refused})
            assert answer.status == 400, (refused, await answer.text())

    in_round(dispatcher, check)


@pytest.mark.integration
def test_a_record_or_a_call_that_the_scenario_no_longer_keeps_is_skipped(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path)
    read_ids: list[str] = []
    lock_was_free: list[bool] = []
    read_many = ItemRecordStore.read_many

    def recorded_read(records, scenario, record_ids):
        def takes_the_lock() -> bool:
            with dispatcher.lifecycle.registry.lock_for("s", blocking=False) as acquired:
                return acquired

        read_ids.extend(record_ids)
        with ThreadPoolExecutor(1) as pool:
            # A worker can hold the lock for a moment. It never becomes free while the caller of this read holds it.
            lock_was_free.append(pool.submit(became_true, takes_the_lock).result())
        return read_many(records, scenario, record_ids)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for number in range(2):
            dispatcher.records.accept_record(call(f"i{number}", "2+2?"))
            metadata = {"teacher_context": "Answer: 4"}
            dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", metadata=metadata))
        dispatcher.records.accept_record(call("i2", "3+3?"))
        dispatcher.records.accept_record(report("r2", "i1", "i2", scenario="s"))
        # Retention removed the call of r1 since the script read r1.
        remove_records(dispatcher, "i1")
        monkeypatch.setattr(ItemRecordStore, "read_many", recorded_read)
        # A record that the scenario does not keep, and a report whose call is gone, give no trajectory.
        made = await client.post(
            f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["r0", "r1", "r2", "gone"]}
        )
        assert made.status == 200, await made.text()
        result = await made.json()
        assert (result["trajectory_count"], result["skipped"]) == (1, ["r1", "r2", "gone"])
        # r2 gives no trajectory without i1, so its other call is not read. No read holds the scenario's lock.
        assert "i0" in read_ids and "i2" not in read_ids
        assert lock_was_free and all(lock_was_free)

    in_round(dispatcher, check)


def test_register_set_skips_unbuildable_record_and_keeps_valid_and_fallback_records(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        dispatcher.records.accept_record(call("good", "2+2?"))
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="bad",
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={
                    "messages": [{"role": "user", "content": "x"}],
                    "response": {"choices": [{"message": {"role": "assistant", "content": "y"}}]},
                },
            )
        )
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="fb",
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={
                    "raw_record": {
                        "encoding": "ascii_json",
                        "reason": "UnicodeEncodeError: surrogates not allowed",
                        "request_json": "{}",
                        "response_json": "{}",
                    },
                    "response": {},
                },
            )
        )
        real_make_trajectory = recipe_sets.make_trajectory

        def flaky(records, reward=None, feedback=None, *, include_records=True):
            items = list(records)
            if any(item.agent_record_id == "bad" for item in items):
                raise ValueError("trajectory cannot hold this record")
            return real_make_trajectory(items, reward, feedback, include_records=include_records)

        monkeypatch.setattr(recipe_sets, "make_trajectory", flaky)
        made = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["good", "bad", "fb"]})
        assert made.status == 200, await made.text()
        result = await made.json()
        assert (result["trajectory_count"], result["skipped"]) == (2, ["bad"])

    in_round(dispatcher, check)


def test_register_set_skips_record_with_huge_integer_logprob_overflow(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        dispatcher.records.accept_record(call("good", "2+2?"))
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="huge-logprob",
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={
                    "response": {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "y"},
                                "logprobs": {"content": [{"token": "y", "logprob": -(10**400)}]},
                            }
                        ]
                    },
                },
            )
        )
        made = await client.post(f"{ROUND}/sets", headers=src, json={"key": "k", "records": ["good", "huge-logprob"]})
        assert made.status == 200, await made.text()
        result = await made.json()
        assert (result["trajectory_count"], result["skipped"]) == (1, ["huge-logprob"])

    in_round(dispatcher, check)


def test_register_set_skips_report_with_fallback_call_without_failing_unrelated_records(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
        dispatcher.records.accept_record(call("good", "2+2?"))
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="t1",
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={
                    "messages": [{"role": "user", "content": "one"}],
                    "tools": tools,
                    "response": {"choices": [{"message": {"role": "assistant", "content": "a"}}]},
                },
            )
        )
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="t2",
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={
                    "messages": [{"role": "user", "content": "two"}],
                    "response": {"choices": [{"message": {"role": "assistant", "content": "b"}}]},
                },
            )
        )
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="fb-call",
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={
                    "raw_record": {
                        "encoding": "ascii_json",
                        "reason": "UnicodeEncodeError: surrogates not allowed",
                        "request_json": "{}",
                        "response_json": "{}",
                    },
                    "response": {},
                },
            )
        )
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="rep-fb",
                scenario="s",
                request_type=RequestType.REPORT,
                payload={"score": 1.0},
            )
        )
        dispatcher.records.accept_record(
            AgentRecord.create(
                agent_record_id="rep-mismatch",
                scenario="s",
                request_type=RequestType.REPORT,
                payload={"score": 1.0},
            )
        )
        made = await client.post(
            f"{ROUND}/sets",
            headers=src,
            json={
                "key": "k-fb",
                "records": ["good", {"record": "rep-fb", "calls": ["t1", "fb-call"]}],
            },
        )
        assert made.status == 200, await made.text()
        result = await made.json()
        assert (result["trajectory_count"], result["skipped"]) == (1, ["rep-fb"])

        mismatched = await client.post(
            f"{ROUND}/sets",
            headers=src,
            json={
                "key": "k-mismatch",
                "records": [{"record": "rep-mismatch", "calls": ["t1", "t2"]}],
            },
        )
        assert mismatched.status == 400, await mismatched.text()
        assert "different tools" in await mismatched.text()

    in_round(dispatcher, check)


@pytest.mark.integration
def test_the_reads_of_a_set_registration_do_not_grow_with_the_depth_of_its_trajectories(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_for(tmp_path)
    # The thread of each statement: other threads of the service write at the same time.
    statements: list[int] = []
    read_statements: list[int] = []
    read_calls = recipe_sets.set_calls

    def counted_read_calls(*args):
        start = len(statements)
        read = read_calls(*args)
        read_statements.append(statements[start:].count(threading.get_ident()))
        return read

    def capture(connection, cursor, statement, parameters, context, executemany):
        statements.append(threading.get_ident())

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        # One conversation of six calls: each call asks again after the reply of the call before it.
        messages = [{"role": "user", "content": "q1"}]
        for depth in range(1, 7):
            if depth > 1:
                messages = [*messages, {"role": "assistant", "content": "4"}, {"role": "user", "content": f"q{depth}"}]
            dispatcher.records.accept_record(inference(f"c{depth}", scenario="s", messages=messages, response=REPLY))
        for record_id, ended in (("short", "c2"), ("long", "c6")):
            dispatcher.records.accept_record(report(record_id, ended, scenario="s", score=1.0))
        monkeypatch.setattr(recipe_sets, "set_calls", counted_read_calls)
        engine = dispatcher.data.store.database.engine
        sqlalchemy.event.listen(engine, "before_cursor_execute", capture)
        try:
            replies = []
            for record_id in ("short", "long"):
                made = await client.post(f"{ROUND}/sets", headers=src, json={"key": record_id, "records": [record_id]})
                assert made.status == 200, await made.text()
                (item,) = dispatcher.data.store.query(
                    "s", ItemFilter(kind="trajectory", trajectory_set=(await made.json())["set"])
                )
                replies.append(trained_replies(item.content))
        finally:
            sqlalchemy.event.remove(engine, "before_cursor_execute", capture)
        # Each trajectory has every call, and its reads take as many statements at depth 6 as at depth 2.
        assert [len(given) for given in replies] == [2, 6]
        assert len(read_statements) == 2 and read_statements[0] == read_statements[1]

    in_round(dispatcher, check)


@pytest.mark.integration
def test_a_set_of_skipped_reports_is_finished_without_its_records(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        dispatcher.records.accept_record(call("i1", "2+2?"))
        dispatcher.records.accept_record(report("r1", "i1", scenario="s"))
        # Retention removed the call of r1: the record gives no trajectory.
        remove_records(dispatcher, "i1")
        body = {"key": "k", "records": ["r1"]}
        sets = dispatcher.data.store.trajectory_writes
        create_set = sets.create_set

        def stopped(*args, **kwargs):
            raise ConnectionError("control stopped")

        # The plan, of no item, is kept; the set is not made.
        monkeypatch.setattr(sets, "create_set", stopped)
        assert (await client.post(f"{ROUND}/sets", headers=src, json=body)).status == 500
        monkeypatch.setattr(sets, "create_set", create_set)
        remove_records(dispatcher, "r1")
        finished = await client.post(f"{ROUND}/sets", headers=src, json=body)
        assert finished.status == 200, await finished.text()
        result = await finished.json()
        assert (result["trajectory_count"], result["skipped"]) == (0, ["r1"])

    in_round(dispatcher, check)


def trained_replies(trajectory) -> list[str]:
    """The replies of ``trajectory`` that train: those that no later call copied as context."""
    return [
        step["message"]
        for step in trajectory["steps"]
        if step["source"] == "agent" and not step.get("is_copied_context")
    ]


@pytest.mark.integration
def test_a_report_with_calls_gives_one_sample_of_exactly_these_calls(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path)

    def answered(record_id: str, text: str, *messages: dict):
        reply = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
        return inference(record_id, scenario="s", messages=list(messages), response=reply)

    question, answer = {"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "first"}
    tooled = answered("t1", "with a tool", {"role": "user", "content": "4+4?"})

    # A report of two conversations: a1 then a2, and b1.
    scored = report("r", "a2", "b1", scenario="s", score=0.5, feedback="close", metadata={"task": {"name": "t"}})
    last = report("last", "a2", scenario="s", score=1.0)

    async def check(client: TestClient, run_id: str, src: dict[str, str]) -> None:
        for record in (
            answered("a1", "first", question),
            answered("a2", "second", question, answer, {"role": "user", "content": "Sure?"}),
            answered("b1", "other", {"role": "user", "content": "3+3?"}),
            replace(tooled, payload={**tooled.payload, "tools": [{"type": "function", "function": {"name": "f"}}]}),
            scored,
            last,
            report("unscored", "a2", scenario="s", score=None),
        ):
            dispatcher.records.accept_record(record)

        async def register(key: str, **body) -> tuple[dict, list]:
            made = await client.post(f"{ROUND}/sets", headers=src, json={"key": key, **body})
            assert made.status == 200, await made.text()
            result = await made.json()
            return result, list(
                dispatcher.data.store.query("s", ItemFilter(trajectory_set=result["set"], kind="trajectory"))
            )

        def assembled(record, calls: list[str], **config) -> dict:
            """The scored rollout of ``record`` with ``calls``, as Reef's sample assembly makes it."""
            records = dispatcher.lifecycle.registry.require("s").records
            inferences = tuple(records.read("s", call) for call in calls)
            score = record.payload["score"]
            assembly = SampleAssembly(SampleAssemblySettings(**config))
            sample = assembly.build(ReportContext(record, score, inferences), score)
            made = sample.with_training(rollout_created_at=inferences[-1].created_at)
            return json.loads(json.dumps(made.trajectory))

        calls = ["a1", "a2", "b1"]
        _, (item,) = await register("all", records=[{"record": "r", "calls": calls}])
        assert dict(item.content) == assembled(scored, calls, accept_multi_turn_policy_samples=True)
        assert trained_replies(item.content) == ["first", "second", "other"]
        _, (item,) = await register("one", records=[{"record": "last", "calls": ["a2"]}])
        assert dict(item.content) == assembled(last, ["a2"])
        assert trained_replies(item.content) == ["second"]

        # One call of a conversation trains its reply alone, with a reward, a group and a weight of the script.
        entry = {"record": "unscored", "calls": ["a2"], "reward": -1, "group": "g", "weight": 0.5}
        result, (item,) = await register("last", records=[entry])
        assert (result["records"], result["trajectory_count"], result["skipped"]) == (1, 1, [])
        assert trained_replies(item.content) == ["second"]
        reef = item.content["extra"]["reef"]
        assert (reef["reward"], reef["training"]["distill_sample_weight"]) == (-1.0, 0.5)
        assert item.metadata["group_id"] == "g"
        # A teacher describes one call: calls picks it among those of the report.
        teacher = {"messages": None}
        records = dispatcher.lifecycle.registry.require("s").records
        walk = records.trajectories
        walked: list[str] = []

        def recorded_walk(scenario: str, record_ids):
            walked.extend(record_ids)
            return walk(scenario, record_ids)

        monkeypatch.setattr(records, "trajectories", recorded_walk)
        _, (item,) = await register("teacher", records=[{"record": "r", "calls": ["b1"], "teacher": teacher}])
        assert trained_replies(item.content) == ["other"]
        assert item.content["extra"]["reef"]["teacher"]["messages"] is None
        # Without calls, the teacher scores the call that the record ends, alone.
        _, (item,) = await register("teacher-last", records=[{"record": "last", "teacher": teacher}])
        assert trained_replies(item.content) == ["second"]
        # Neither request finds the ancestors of a call: the record names each call that it gives.
        assert walked == []

        # Other calls are another request.
        other = {"key": "all", "records": [{"record": "r", "calls": ["a1", "a2"]}]}
        assert (await client.post(f"{ROUND}/sets", headers=src, json=other)).status == 409
        for records, extra in (
            ([{"record": "r", "calls": []}], {}),
            ([{"record": "r", "calls": "a1"}], {}),
            ([{"record": "r", "calls": ["a1", "a1"]}], {}),
            ([{"record": "r", "calls": ["a1", 2]}], {}),
            # Only a report names calls, and each is a call.
            ([{"record": "a2", "calls": ["a1"]}], {}),
            ([{"record": "r", "calls": ["a1", "unscored"]}], {}),
            # One sample has one list of tools.
            ([{"record": "r", "calls": ["a1", "t1"]}], {}),
            ([{"record": "r", "calls": ["a1", "a2"], "teacher": teacher}], {}),
            ([{"record": "r", "calls": ["a1", "a2"], "teachers": [{"hint": "", "messages": None}]}], {}),
            # The route takes no class that makes the samples.
            (["r"], {"samples": {"class": "reef.plugins.samples:ScoredRolloutSamples"}}),
            ([{"record": "r", "calls": [f"c{number}" for number in range(10_001)]}], {}),
        ):
            refused = await client.post(f"{ROUND}/sets", headers=src, json={"key": "bad", "records": records, **extra})
            assert refused.status == 400, (records, await refused.text())
        assert nothing_written(dispatcher, run_id, "bad")

        # Retention removed a call: the record gives nothing, rather than a part of its sample.
        records = dispatcher.lifecycle.registry.require("s").records
        read = records.read_many
        monkeypatch.setattr(
            records, "read_many", lambda s, ids: {key: item for key, item in read(s, ids).items() if key != "a1"}
        )
        entries = [{"record": "r", "calls": ["a1", "a2"]}, {"record": "unscored", "calls": ["a2"]}]
        result, (item,) = await register("gone", records=entries)
        assert (result["trajectory_count"], result["skipped"]) == (1, ["r"])
        assert trained_replies(item.content) == ["second"]

    in_round(dispatcher, check)
