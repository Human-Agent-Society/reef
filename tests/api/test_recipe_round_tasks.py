"""The tasks of a recipe round (RFC #2370 §5): ``src`` registers the Harbor tasks that it made as a benchmark, and
both scripts read the tasks that the scenario uses or that the run made."""

from __future__ import annotations

import asyncio
import base64
import io
import tarfile
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp.test_utils import TestClient
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.dispatcher import Dispatcher
from reef.control.ingest import resolve_selection
from reef.control.operations import recipe_tasks
from reef.control.recipe.rounds.models import TaskSetPlan
from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs
from reef.core.http.auth import RoundCredential
from reef.core.tasks.harbor import read_harbor_task, write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.protocol.training import request_sets
from reef.storage.data.items import NewItem
from reef.storage.data.queries import ItemFilter
from reef.storage.sql.data.sets import ItemSets
from tests.support.harbor_tasks import packed, task_for
from tests.support.round_scripts import TOKEN, bearer
from tests.support.trajectory_uploads import dispatcher_for, served

pytestmark = pytest.mark.integration

AUTH = {"Authorization": f"Bearer {TOKEN}"}
TASKS = "/reef/scenarios/s/rounds/v1/tasks"


class Round:
    """The open round 0 of a new recipe run of the scenario ``s``, whose scripts call the task routes."""

    def __init__(self, client: TestClient, dispatcher: Dispatcher, actions: tuple[str, ...]) -> None:
        self.client, self.dispatcher = client, dispatcher
        with dispatcher.lifecycle.access.locked("s") as current:
            runs = scenario_recipe_runs(current)
            running = runs.running()
            if running is not None:
                runs.end(running, "stopped", "the test starts another run")
            self.run_id = runs.start("0" * 64, "weights", {}, actions=actions).run_id
            scenario_recipe_rounds(current, self.run_id).open(0, 1, None, None)

    def headers(self, phase: str) -> dict[str, str]:
        return bearer(self.run_id, phase)

    async def register(self, status: int = 200, phase: str = "src", **body: object):
        response = await self.client.post(TASKS, headers=self.headers(phase), json=body)
        assert response.status == status, await response.text()
        return await response.json() if status == 200 else await response.text()

    async def listed(self, benchmark: str, status: int = 200, phase: str = "src", **query: int):
        response = await self.client.get(TASKS, headers=self.headers(phase), params={"benchmark": benchmark, **query})
        assert response.status == status, await response.text()
        return await response.json() if status == 200 else await response.text()

    async def files(self, item_id: str, target: Path, status: int = 200, phase: str = "src") -> Path | None:
        response = await self.client.get(f"{TASKS}/{item_id}/archive", headers=self.headers(phase))
        assert response.status == status, await response.text()
        if status != 200:
            return None
        target.mkdir()
        with tarfile.open(fileobj=io.BytesIO(await response.read()), mode="r:gz") as tar:
            tar.extractall(target, filter="data")
        (directory,) = target.iterdir()
        return directory

    def plan(self, key: str):
        with self.dispatcher.lifecycle.access.locked("s") as current:
            return scenario_recipe_rounds(current, self.run_id).task_set_plan(key)


def with_round(
    tmp_path: Path, check: Callable[[Round], Awaitable[None]], *, actions: tuple[str, ...] = ("register_tasks",)
) -> None:
    dispatcher = dispatcher_for(tmp_path)
    dispatcher.lifecycle.round_loop.stop()

    async def served_check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
        await check(Round(client, dispatcher, actions))

    served(dispatcher, served_check, token=TOKEN)


def selected(dispatcher: Dispatcher, benchmark: str) -> tuple[str, ...]:
    """The tasks that ``train(sets=[{"benchmark": benchmark}])`` of the scenario selects."""
    with dispatcher.lifecycle.access.locked("s") as current:
        samples = dispatcher.lifecycle.registry.storage.sample_store("s", current.store)
        request = TrainingRequest("fit", "", "", id="fit")
        return resolve_selection(request, request_sets([{"benchmark": benchmark}]), samples).samples


def tasks_of(dispatcher: Dispatcher) -> dict[str, Mapping[str, object]]:
    return {
        item.item_id: item.metadata
        for item in dispatcher.data.store.query("s", ItemFilter(kind="task"), content=False)
    }


def test_candidates_are_stored_unused_and_the_accepted_ones_get_a_split(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        store = opened.dispatcher.data.store
        made = await opened.register(key="made", title="Candidates", archive=packed(tmp_path, "one", "two"))
        assert sorted(made["tasks"]) == ["one", "two"]
        # The scenario uses no candidate, and finds the set by its name in the owner's data.
        assert store.holds.of_scenario("s", "s") == ()
        assert store.uses.page("s", "s", kinds=("task",)) == ()
        (stored,) = store.stored_sets.read("s", "benchmark", names=[made["set"]])
        assert stored.attributes["title"] == "Candidates"
        assert {**stored.attributes["source"], "request": ""} == {
            "kind": "recipe_round",
            "scenario": "s",
            "run_id": opened.run_id,
            "key": "made",
            "request": "",
        }
        page = await opened.listed(made["set"], phase="src")
        assert page == {
            "benchmark": made["set"],
            "tasks": [{"id": made["tasks"][name], "name": name, "splits": []} for name in ("one", "two")],
            "next": None,
        }

        accepted = await opened.register(key="accepted", split="train", tasks=[made["tasks"]["two"]])
        assert accepted["tasks"] == {made["tasks"]["two"]: made["tasks"]["two"]}
        assert selected(opened.dispatcher, accepted["set"]) == (made["tasks"]["two"],)
        # The task stays in the set of the candidates, whose other task still is in no split.
        assert [task["splits"] for task in (await opened.listed(made["set"]))["tasks"]] == [[], ["train"]]
        assert tasks_of(opened.dispatcher)[made["tasks"]["two"]]["benchmarks"] == [made["set"], accepted["set"]]
        held_out = await opened.register(key="held-out", split="eval", archive=packed(tmp_path, "three"))
        assert (await opened.listed(held_out["set"]))["tasks"][0]["splits"] == ["eval"]

        # A script gets a task's files back under the name that it gave, as Reef's own reader takes them.
        directory = await opened.files(made["tasks"]["one"], tmp_path / "read")
        assert directory is not None and directory.name == "one"
        assert read_harbor_task(directory) == task_for("one", "record-1", 9000)

        # Pages.
        first = await opened.listed(made["set"], limit=1)
        assert [task["name"] for task in first["tasks"]] == ["one"] and first["next"] is not None
        second = await opened.listed(made["set"], limit=1, after=first["next"])
        assert [task["name"] for task in second["tasks"]] == ["two"]

        # The tests read, and register nothing. Their first call ends the script.
        page = await opened.listed(made["set"], phase="tests")
        assert [task["name"] for task in page["tasks"]] == ["one", "two"]
        assert await opened.files(made["tasks"]["one"], tmp_path / "read-by-tests", phase="tests") is not None
        assert "only src may" in await opened.register(403, "tests", key="t", tasks=[made["tasks"]["one"]])

    with_round(tmp_path, check)


def test_a_key_names_one_request_and_a_repeat_answers_the_same(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        store = opened.dispatcher.data.store
        body = {"key": "k", "split": "train"}
        made = await opened.register(**body, archive=packed(tmp_path, "one"))
        # The same files, packed at another time, are the same request.
        repacked = packed(tmp_path, "one", mtime=1_700_000_000)
        assert repacked != packed(tmp_path, "one")
        assert await opened.register(**body, archive=repacked) == made
        # Calls at the same time make one set.
        at_once = {"key": "at-once", "archive": repacked}
        first, *others = await asyncio.gather(*(opened.register(**at_once) for _ in range(4)))
        assert others == [first] * 3
        before = tasks_of(opened.dispatcher)
        assert len(before) == 2
        for other in (
            {**body, "archive": packed(tmp_path, "one", port=9001)},
            {**body, "archive": packed(tmp_path, "one", "two")},
            {**body, "tasks": [made["tasks"]["one"]]},
            {**body, "title": "Other", "archive": repacked},
            {"key": "k", "archive": repacked},
        ):
            assert "for another register_tasks request" in await opened.register(409, **other)
        assert tasks_of(opened.dispatcher) == before
        assert len(store.stored_sets.read("s", "benchmark")) == 2

        # A repeat answers also after a person released the set and deleted its task, and brings neither back.
        store.holds.release("s", "s", "benchmark", made["set"], "train")
        store.delete("s", made["tasks"]["one"])
        assert await opened.register(**body, archive=repacked) == made
        assert set(tasks_of(opened.dispatcher)) == set(first["tasks"].values())
        assert store.holds.of_scenario("s", "s") == ()

        # The same key and name of another run is another task.
        again = Round(opened.client, opened.dispatcher, ("register_tasks",))
        other_run = await again.register(**body, archive=repacked)
        assert other_run["set"] != made["set"] and other_run["tasks"]["one"] != made["tasks"]["one"]

    with_round(tmp_path, check)


@pytest.mark.parametrize("given", ["archive", "tasks"])
@pytest.mark.parametrize("stop", ["join", "hold", "stored_set"])
def test_the_same_request_finishes_a_call_that_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given: str, stop: str
) -> None:
    async def check(opened: Round) -> None:
        store = opened.dispatcher.data.store
        archive = packed(tmp_path, "one", "two")
        body: dict[str, object] = {"key": "k", "split": "train", "archive": archive}
        if given == "tasks":
            candidates = await opened.register(key="candidates", archive=archive)
            body = {"key": "k", "split": "train", "tasks": list(candidates["tasks"].values())}

        def stopped(*arguments, **keywords):
            raise RuntimeError("the call stopped here")

        target, name = {
            "join": (store, "create") if given == "archive" else (store.task_holds, "hold_tasks"),
            "hold": (ItemSets, "hold" if given == "archive" else "hold_in"),
            "stored_set": (store.stored_sets, "create"),
        }[stop]
        with monkeypatch.context() as patch:
            patch.setattr(target, name, stopped)
            await opened.register(500, **body)
        plan = opened.plan("k")
        assert plan is not None
        assert store.stored_sets.read("s", "benchmark", names=[plan.set_name]) == ()
        # Another request may not take the key of the stopped one.
        await opened.register(409, **{**body, "split": "eval"})
        if stop == "stored_set":
            # The tasks were in their split as soon as they existed: no request can put one in the other split.
            refusal = await opened.register(400, key="other", split="eval", tasks=list(plan.tasks.values()))
            assert "in the split train" in refusal
        made = await opened.register(**body)
        assert made == plan.result()
        assert set(selected(opened.dispatcher, made["set"])) == set(made["tasks"].values())

    with_round(tmp_path, check)


def test_src_reaches_no_held_out_task_and_the_tests_reach_each_used_one(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        store = opened.dispatcher.data.store
        for item_id, splits in (("seed", ["train"]), ("held-out", ["eval"]), ("both", ["train", "eval"])):
            directory = write_harbor_task(task_for(item_id, "record-1", 9000), tmp_path / "stored")
            store.create("s", [NewItem(item_id, directory, {"kind": "task", "benchmarks": [f"{item_id}-set"]})])
            for split in splits:
                store.holds.hold("s", "s", "benchmark", f"{item_id}-set", split)
        # A client wrote metadata that would name a file outside the archive's directory: the ID names the task.
        directory = write_harbor_task(task_for("named", "record-1", 9000), tmp_path / "stored")
        forged = {"scenario": "x", "run_id": "x", "key": "k", "name": "../escaped"}
        store.create(
            "s", [NewItem("named", directory, {"kind": "task", "scenarios": {"s": "train"}, "recipe_round": forged})]
        )
        assert (await opened.files("named", tmp_path / "named")).name == "named"
        # A task of the scenario's own mark, without a benchmark.
        directory = write_harbor_task(task_for("marked", "record-1", 9000), tmp_path / "stored")
        store.create("s", [NewItem("marked", directory, {"kind": "task", "scenarios": {"s": "eval"}})])
        made = await opened.register(key="made", split="eval", archive=packed(tmp_path, "own"))
        before = tasks_of(opened.dispatcher)

        for number, item_id in enumerate(("held-out", "both", "marked")):
            await opened.files(item_id, tmp_path / f"refused-{number}", status=404)
            for split in ({}, {"split": "train"}, {"split": "eval"}):
                assert "src reaches no task" in await opened.register(404, key="k", tasks=["seed", item_id], **split)
        # The names of a held-out benchmark stay open, and so do the files of a task that the run made.
        assert (await opened.listed("held-out-set"))["tasks"] == [
            {"id": "held-out", "name": "held-out", "splits": ["eval"]}
        ]
        assert await opened.files(made["tasks"]["own"], tmp_path / "own-files") is not None

        # No request gives a task a second split, whichever split it has first.
        assert "in the split eval" in await opened.register(
            400, key="k", split="train", tasks=["seed", made["tasks"]["own"]]
        )
        assert "in the split train" in await opened.register(400, key="k", split="eval", tasks=["seed"])
        assert opened.plan("k") is None and tasks_of(opened.dispatcher) == before
        again = await opened.register(key="k", split="train", tasks=["seed"])
        assert selected(opened.dispatcher, again["set"]) == ("seed",)

        # Two requests at one time for one candidate: one split gets it.
        candidate = (await opened.register(key="candidate", archive=packed(tmp_path, "one")))["tasks"]["one"]
        responses = await asyncio.gather(
            *(
                opened.client.post(
                    TASKS, headers=opened.headers("src"), json={"key": split, "split": split, "tasks": [candidate]}
                )
                for split in ("train", "eval")
            )
        )
        assert sorted(response.status for response in responses) == [200, 400]
        assert len(store.uses.splits("s", "s", [candidate])[candidate]) == 1

        for number, item_id in enumerate(("seed", "held-out", "both", "marked", made["tasks"]["own"])):
            assert await opened.files(item_id, tmp_path / f"tests-{number}", phase="tests") is not None

    with_round(tmp_path, check)


@pytest.mark.parametrize("split, other", [("train", "eval"), ("eval", "train")])
def test_a_task_that_another_instance_held_after_the_check_stays_in_its_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str, other: str
) -> None:
    async def check(opened: Round) -> None:
        store = opened.dispatcher.data.store
        candidate = (await opened.register(key="candidate", archive=packed(tmp_path, "one")))["tasks"]["one"]
        checked = recipe_tasks.check_one_split

        def then_held_by_another_instance(*arguments: object) -> None:
            checked(*arguments)
            store.holds.hold("s", "s", "benchmark", "of-another", other)
            store.join_set("s", "benchmark", "of-another", [candidate])

        with monkeypatch.context() as patch:
            patch.setattr(recipe_tasks, "check_one_split", then_held_by_another_instance)
            await opened.register(400, key="k", split=split, tasks=[candidate])
        assert store.uses.splits("s", "s", [candidate]) == {candidate: {other}}
        assert [hold.name for hold in store.holds.of_scenario("s", "s")] == ["of-another"]
        # The request gives the same answer again, and the other request goes on.
        await opened.register(400, key="k", split=split, tasks=[candidate])

    with_round(tmp_path, check)


def test_a_refused_request_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def raw(*members: tuple[tarfile.TarInfo, bytes]) -> str:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for info, content in members:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        return base64.b64encode(buffer.getvalue()).decode()

    link = tarfile.TarInfo("one/link")
    link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"

    async def check(opened: Round) -> None:
        good = packed(tmp_path, "one")
        for body, message in (
            ({"archive": good}, "a key is"),
            ({"key": "k"}, "one of the two"),
            ({"key": "k", "archive": good, "tasks": ["a"]}, "one of the two"),
            ({"key": "k", "archive": good, "extra": 1}, "not ['extra']"),
            ({"key": "k", "archive": good, "split": "test"}, "split is train or eval"),
            ({"key": "k", "archive": good, "title": "t" * 20000}, "at most"),
            ({"key": "k", "archive": "not base64!"}, "not base64"),
            ({"key": "k", "archive": base64.b64encode(b"no gzip").decode()}, "not a gzip-compressed tar"),
            ({"key": "k", "archive": raw((tarfile.TarInfo("../out/a"), b"a"))}, "not a relative path"),
            ({"key": "k", "archive": raw((tarfile.TarInfo("/out/a"), b"a"))}, "not a relative path"),
            ({"key": "k", "archive": raw((link, b""))}, "not a file or a directory"),
            # One good task beside one that Harbor cannot load.
            ({"key": "k", "archive": packed(tmp_path, "one", **{"two/a.txt": "a"})}, "two is not a Harbor task"),
            ({"key": "k", "tasks": []}, "distinct task item IDs"),
            ({"key": "k", "tasks": ["a", "a"]}, "distinct task item IDs"),
            ({"key": "k", "tasks": [["a"]]}, "distinct task item IDs"),
        ):
            assert message in await opened.register(400, **body)
        monkeypatch.setattr(recipe_tasks, "MAX_ROUND_UNPACKED_BYTES", 4096)
        assert "unpacks to more than 4096 bytes" in await opened.register(400, key="k", archive=good)
        monkeypatch.setattr(recipe_tasks, "MAX_ROUND_ARCHIVE_BYTES", 16)
        assert "at most 16 bytes" in await opened.register(413, key="k", archive=good)
        assert opened.plan("k") is None
        assert tasks_of(opened.dispatcher) == {}
        assert opened.dispatcher.data.store.stored_sets.read("s", "benchmark") == ()

    with_round(tmp_path, check)


def test_a_recipe_without_the_permission_registers_no_tasks(tmp_path: Path) -> None:
    async def unlisted(opened: Round) -> None:
        body = {"key": "k", "archive": packed(tmp_path, "one")}
        assert "permissions.actions" in await opened.register(403, **body)

    with_round(tmp_path, unlisted, actions=("train",))


def test_a_script_reaches_the_tasks_of_its_scenario_and_run_alone(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        store = opened.dispatcher.data.store
        for item_id, benchmark in (("seed", "seeds"), ("foreign", "others")):
            directory = write_harbor_task(task_for(item_id, "record-1", 9000), tmp_path / "stored")
            store.create("s", [NewItem(item_id, directory, {"kind": "task", "benchmarks": [benchmark]})])
        store.holds.hold("s", "s", "benchmark", "seeds", "train")
        assert (await opened.listed("seeds"))["tasks"] == [{"id": "seed", "name": "seed", "splits": ["train"]}]
        directory = await opened.files("seed", tmp_path / "seed-files")
        assert directory is not None and directory.name == "seed"

        # The owner has the other task and benchmark, and the scenario does not.
        for unknown in ("foreign", "missing"):
            await opened.files(unknown, tmp_path / unknown, status=404)
            assert f"src reaches no task '{unknown}'" in await opened.register(404, key="k", tasks=["seed", unknown])
        assert opened.plan("k") is None
        assert tasks_of(opened.dispatcher)["seed"]["benchmarks"] == ["seeds"]
        await opened.listed("others", 404)
        await opened.listed("missing", 404)

        # Another run of the scenario does not reach what this run made and no split holds.
        made = await opened.register(key="made", archive=packed(tmp_path, "one"))
        kept = await opened.register(key="kept", split="train", archive=packed(tmp_path, "two"))
        later = Round(opened.client, opened.dispatcher, ("register_tasks",))
        assert "round_closed" in await opened.register(403, key="late", tasks=["seed"])
        await later.listed(made["set"], 404)
        await later.files(made["tasks"]["one"], tmp_path / "of-another-run", status=404)
        assert [task["name"] for task in (await later.listed(kept["set"]))["tasks"]] == ["two"]

    with_round(tmp_path, check)


@settings(max_examples=6, deadline=None)
@given(st.sets(st.sampled_from(["one", "two", "three"]), min_size=1), st.sampled_from([None, "train", "eval"]))
@example({"one", "two"}, None)
def test_two_control_instances_make_one_benchmark_of_a_request(names: set[str], split: str | None) -> None:
    """A control instance reads that the key has no plan and then loses the lease. The next instance answers the
    client's retry, and then the first one goes on."""
    answers: list[dict[str, object]] = []
    members: list[str] = []
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:

        async def check(opened: Round) -> None:
            store = opened.dispatcher.data.store
            write = ScenarioRounds.write_task_set_plan
            credential = RoundCredential("s", opened.run_id, 0, 1, "src", 2**40)
            body = {"key": "k", "split": split, "archive": packed(Path(directory), *sorted(names))}

            def write_after_the_next_instance(rounds: ScenarioRounds, key: str, plan: TaskSetPlan) -> None:
                patch.setattr(ScenarioRounds, "write_task_set_plan", write)
                answers.append(recipe_tasks.register_tasks(opened.dispatcher, credential, body))
                write(rounds, key, plan)

            patch.setattr(ScenarioRounds, "write_task_set_plan", write_after_the_next_instance)
            answers.append(await opened.register(**body))
            benchmark = str(answers[0]["set"])
            members.extend(item.item_id for item in store.query("s", ItemFilter(kind="task", benchmark=benchmark)))
            assert len(store.stored_sets.read("s", "benchmark")) == 1

        with_round(Path(directory), check)
    assert answers[0] == answers[1]
    assert sorted(members) == sorted(answers[0]["tasks"].values()) and set(answers[0]["tasks"]) == names
