"""The artifact routes of a recipe round (RFC #2370 §5): both scripts read the files of a harness artifact, and ``src``
imports edited files as a new artifact, which serves only when the round chooses it. ``src`` proposes no artifact that
waits for a person's review."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.component_trainers import HARNESS, WEIGHTS
from tests.support.component_trainers import _dispatcher as two_trainer_dispatcher
from tests.support.harness_jobs import PI_SEED, HarnessJobs, IdleMethod, harness_jobs
from tests.support.harness_service import create_harness_scenario, harness_dispatcher, train_request, wait_for_rows
from tests.support.recipe_sources import tar_gz
from tests.support.round_scripts import TOKEN, bearer
from tests.support.trajectory_uploads import dispatcher_for

from reef.artifact.artifact import Artifact
from reef.artifact.components import ComponentSpec
from reef.artifact.sources import DirectorySource
from reef.control import serving
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.results import EvaluationResults
from reef.control.operations import recipe_artifacts
from reef.control.recipe.base import Recipe
from reef.control.recipe.rounds.access import RoundClosedError
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.models import RecipeRun
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.scenario import Scenario
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest, ArtifactEvaluationSettings
from reef.core.http.auth import RoundCredential
from reef.core.recipe_rounds.round_values import RoundCheckResult
from reef.core.requirements import artifact_chain
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult, RoundWork
from reef.harness.adapters import get_adapter
from reef.harness.sync import HarnessFiles, HarnessLayout
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores

SKILL = {"skills/notes/SKILL.md": "---\nname: notes\ndescription: Take notes.\n---\nWrite it down.\n"}
ROUND = "/reef/scenarios/s/rounds/v1"
MANIFEST = b"""\
schema: reef.recipe/1
name: demo
version: "1"
target: harness
src: {entry: src/run.sh, timeout_sec: 600}
tests: {entry: tests/test.sh, timeout_sec: 300}
permissions: {actions: [import_artifact]}
"""
SRC_ONLY = MANIFEST.replace(b"tests: {entry: tests/test.sh, timeout_sec: 300}\n", b"")


def src_credential(run: RecipeRun) -> RoundCredential:
    """The credential of ``src`` in round 0 of ``run``."""
    return RoundCredential("s", run.run_id, 0, 1, "src", int(time.time()) + 600)


def pi_dispatcher(tmp_path: Path, *, activation: dict[str, object] | None = None, method: object = None) -> Dispatcher:
    """A dispatcher with the scenario ``s``, whose one component is a pi harness that starts from ``PI_SEED``;
    ``activation`` is its activation rule, and ``method`` the method of its jobs, by default one that changes nothing.
    """
    _, live = harness_jobs(tmp_path, IdleMethod() if method is None else method)
    dispatcher = harness_dispatcher(tmp_path, live)
    dispatcher.lifecycle.round_loop.stop()
    create_harness_scenario(dispatcher, "s", activation=activation)
    return dispatcher


def open_run(
    dispatcher: Dispatcher,
    *,
    source: str = "0" * 64,
    target: str = "harness",
    actions: tuple[str, ...] = ("import_artifact",),
) -> RecipeRun:
    """A started run of ``s`` with its round 0 open."""
    with dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).start(source, target, {}, actions=actions)
        scenario_recipe_rounds(current, run.run_id).open(0, 1, None, None)
    return run


def loop_run(dispatcher: Dispatcher, tmp_path: Path, manifest: bytes) -> tuple[RoundLoop, RecipeRun]:
    """A started run of ``s`` for the recipe of ``manifest``, and the loop that runs it; no round is open yet."""
    files = {
        "recipe.yml": manifest,
        "environment/Dockerfile": b"FROM python:3.12-slim\n",
        "src/run.sh": b"#!/bin/bash\n",
    }
    if b"tests:" in manifest:
        files["tests/test.sh"] = b"#!/bin/bash\n"
    data = tar_gz(files)
    sources = DirectorySources(tmp_path / "sources")
    sources.put(source_digest(data), data)
    loop = RoundLoop(dispatcher.lifecycle.registry, dispatcher.coordination.work_queue, sources, dispatcher.serving)
    with dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).start(source_digest(data), "harness", {}, actions=("import_artifact",))
    return loop, run


def finish_trial(dispatcher: Dispatcher, check: RoundCheckResult | None) -> RoundWork:
    """End the queued trial with ``check``, as the evaluation service does, and return its payload."""
    queue = dispatcher.coordination.work_queue
    item = queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
    assert item is not None
    result = RoundTrialResult(None, check)
    queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item)
    return RECIPE_ROUND_KIND_CONTRACT.payload_of(item)


def rows(dispatcher: Dispatcher) -> list[dict]:
    """The artifacts of ``s``, newest first."""
    return list(dispatcher.lifecycle.registry.require("s").artifact_catalog.artifacts())


@asynccontextmanager
async def served(dispatcher: Dispatcher) -> AsyncIterator[TestClient]:
    async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
        yield client


@pytest.mark.integration
def test_src_imports_an_edited_tree_that_serves_once_the_round_chooses_it(tmp_path: Path) -> None:
    dispatcher = pi_dispatcher(tmp_path)
    loop, run = loop_run(dispatcher, tmp_path, MANIFEST)
    loop.step_scenario("s")
    (creation,) = rows(dispatcher)
    status = dispatcher.lifecycle.registry.require("s").artifact_status()

    async def run_src() -> str:
        async with served(dispatcher) as client:
            src = bearer(run.run_id, "src")
            context = await (await client.get(f"{ROUND}/round", headers=src)).json()
            start = context["serving_artifact"]
            assert start == creation["artifact_id"]
            tree = await (await client.get(f"{ROUND}/artifacts/{start}/tree", headers=src)).json()
            assert tree["files"] == dict(PI_SEED.files) and tree["artifact_id"] == start
            assert (tree["adapter"], tree["config_targets"]) == ("pi", sorted(get_adapter("pi").config_targets))
            assert tree["parts"]["rules"]["path"] == "rules.md"
            assert tree["parts"]["skill"]["path"] == "skills/{name}/SKILL.md"

            files = {**tree["files"], "rules.md": "Answer briefly.\n\n- Check the units. é\n"}
            body = {"key": "round-0", "files": files, "parent_artifact_id": start}
            # Calls that run at once make one artifact.
            answers = await asyncio.gather(
                *(client.post(f"{ROUND}/artifacts", headers=src, json=body) for _ in range(4))
            )
            assert [answer.status for answer in answers] == [200] * 4, await answers[0].text()
            first, *others = [await answer.json() for answer in answers]
            assert set(first) == {"artifact_id"} and others == [first] * 3
            other = await client.post(f"{ROUND}/artifacts", headers=src, json={**body, "files": tree["files"]})
            assert other.status == 409 and "action_conflict" in await other.text()

            imported = first["artifact_id"]
            row = rows(dispatcher)[0]
            assert (row["artifact_id"], row["operation"], row["active"]) == (imported, "import", False)
            assert row["parent_artifact_id"] == start and len(rows(dispatcher)) == 2
            assert row["source"]["uri"] == f"recipe-round:{run.run_id}:round-0"
            # The import moves neither the active artifact nor the training start.
            assert dispatcher.lifecycle.registry.require("s").artifact_status() == status

            # An edit of the new artifact continues its chain, over which a person's requirements add up.
            again = {"key": "round-0-b", "files": tree["files"], "parent_artifact_id": imported}
            second = await (await client.post(f"{ROUND}/artifacts", headers=src, json=again)).json()
            chain = artifact_chain(list(reversed(rows(dispatcher))), second["artifact_id"])
            assert [link["artifact_id"] for link in chain] == [second["artifact_id"], imported, start]

            read = await (await client.get(f"{ROUND}/artifacts/{imported}/tree", headers=src)).json()
            assert read["files"] == files
            proposed = await client.post(f"{ROUND}/propose", headers=src, json={"artifact_id": imported})
            assert (await proposed.json())["candidates"] == [imported]
            return imported

    try:
        imported = asyncio.run(run_src())
        loop.step_scenario("s")
        assert dispatcher.lifecycle.registry.require("s").artifact_status() == status
        work = finish_trial(dispatcher, RoundCheckResult(imported, "better"))
        assert work.serving_artifact == creation["artifact_id"]
        loop.step_scenario("s")
        assert dispatcher.lifecycle.registry.require("s").artifact_status() == {
            "harness": {**status["harness"], "active": imported}
        }
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_refused_import_says_why_and_leaves_no_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = pi_dispatcher(tmp_path)
    run = open_run(dispatcher)
    (creation,) = rows(dispatcher)
    body = {"key": "k", "files": dict(PI_SEED.files), "parent_artifact_id": creation["artifact_id"]}
    monkeypatch.setattr(recipe_artifacts, "MAX_TREE_BYTES", 2000)

    async def run_src() -> None:
        async with served(dispatcher) as client:
            src = bearer(run.run_id, "src")
            for files, reason in (
                ({"notes.txt": "x", "rules.md": " "}, "not a path of the pi harness tree"),
                ({"notes.txt": "x", "rules.md": " "}, "rules.md: the file is empty"),
                ({"config/primary.json": "[]"}, "must hold a JSON object"),
                ({"../rules.md": "x"}, "must be relative"),
                ({f"skills/{'n' * 300}/SKILL.md": "x"}, "longer than 255 bytes"),
                ({"skills/" + "n/" * 600 + "SKILL.md": "x"}, "longer than 1024 bytes"),
                ({"rules.md": 1}, "must hold text"),
                ({"rules.md": "\ud800"}, "UTF-8"),
                (["rules.md"], "files is an object"),
            ):
                # json.dumps writes the lone surrogate as an escape, as a script can.
                refused = await client.post(
                    f"{ROUND}/artifacts",
                    headers={**src, "Content-Type": "application/json"},
                    data=json.dumps({**body, "files": files}),
                )
                assert refused.status == 400 and reason in await refused.text(), await refused.text()
            for change, status, reason in (
                ({"key": "a/b"}, 400, "a key is"),
                ({"parent_artifact_id": "artifact:none"}, 404, "has no harness artifact"),
                ({"parent_artifact_id": None}, 400, "parent_artifact_id"),
                ({"activate": True}, 400, "an import takes"),
                ({"files": {"rules.md": "é" * 1000}}, 413, "limit_exceeded"),
            ):
                refused = await client.post(f"{ROUND}/artifacts", headers=src, json={**body, **change})
                assert refused.status == status and reason in await refused.text(), await refused.text()
            missing = await client.get(f"{ROUND}/artifacts/artifact:none/tree", headers=src)
            assert missing.status == 404
            assert rows(dispatcher) == [creation]

            # A refused request leaves its key free.
            made = await client.post(f"{ROUND}/artifacts", headers=src, json=body)
            assert made.status == 200, await made.text()

            # The tests read an artifact and import none.
            tests = bearer(run.run_id, "tests")
            read = await client.get(f"{ROUND}/artifacts/{creation['artifact_id']}/tree", headers=tests)
            assert read.status == 200 and (await read.json())["files"] == dict(PI_SEED.files)
            refused = await client.post(f"{ROUND}/artifacts", headers=tests, json={**body, "key": "t"})
            assert refused.status == 403 and "only src may" in await refused.text()
            service = await client.get(
                f"{ROUND}/artifacts/{creation['artifact_id']}/tree", headers={"Authorization": f"Bearer {TOKEN}"}
            )
            assert service.status == 403

    try:
        asyncio.run(run_src())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_an_import_whose_run_ends_meanwhile_publishes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = pi_dispatcher(tmp_path)
    run = open_run(dispatcher)
    before = rows(dispatcher)
    check = recipe_artifacts.validate_tree

    def stop_and_check(tree, descriptor):
        with dispatcher.lifecycle.access.locked("s") as current:
            scenario_recipe_runs(current).end(run, "stopped", "a person stopped the run")
        return check(tree, descriptor)

    monkeypatch.setattr(recipe_artifacts, "validate_tree", stop_and_check)

    async def run_src() -> None:
        async with served(dispatcher) as client:
            body = {"key": "k", "files": dict(PI_SEED.files), "parent_artifact_id": before[0]["artifact_id"]}
            refused = await client.post(f"{ROUND}/artifacts", headers=bearer(run.run_id, "src"), json=body)
            assert refused.status == 403 and "round_closed" in await refused.text()

    try:
        asyncio.run(run_src())
        assert rows(dispatcher) == before
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("target", "actions", "status", "reason"),
    [
        (HARNESS, ("import_artifact",), 200, "artifact_id"),
        (WEIGHTS, ("import_artifact",), 400, "the recipe trains weights"),
        (HARNESS, ("train",), 403, "do not list import_artifact"),
    ],
)
def test_an_import_keeps_the_other_components_and_needs_the_recipes_target_and_permission(
    tmp_path: Path, target: str, actions: tuple[str, ...], status: int, reason: str
) -> None:
    pi = get_adapter("pi")
    spec = ComponentSpec(files=HarnessFiles(pi), kind="harness", layout=HarnessLayout(pi))
    dispatcher, _ = two_trainer_dispatcher(tmp_path, harness_spec=spec)
    dispatcher.lifecycle.round_loop.stop()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("s")
        assert scenario is not None
        run = open_run(dispatcher, target=target, actions=actions)
        before = scenario.artifact_status()

        async def run_src() -> dict:
            async with served(dispatcher) as client:
                body = {
                    "key": "k",
                    "files": {"rules.md": "Be brief.\n"},
                    "parent_artifact_id": before[HARNESS]["active"],
                }
                answer = await client.post(f"{ROUND}/artifacts", headers=bearer(run.run_id, "src"), json=body)
                assert answer.status == status and reason in await answer.text(), await answer.text()
                return await answer.json() if status == 200 else {}

        answer = asyncio.run(run_src())
        assert scenario.artifact_status() == before
        if status != 200:
            assert all(row["operation"] == "creation" for row in rows(dispatcher))
            return
        record = scenario.store.history()[-1]
        assert record.components == {HARNESS: answer["artifact_id"], WEIGHTS: before[WEIGHTS]["active"]}
        dispatcher.serving.activate_round_artifact("s", answer["artifact_id"], HARNESS, before[HARNESS]["active"])
        assert scenario.artifact_status()[WEIGHTS]["active"] == before[WEIGHTS]["active"]
        assert scenario.artifact_status()[HARNESS]["active"] == answer["artifact_id"]
    finally:
        dispatcher.close()


async def import_files(client: TestClient, run: RecipeRun, key: str, parent: str, files: dict) -> str:
    """The artifact that an import of ``files`` makes."""
    body = {"key": key, "files": files, "parent_artifact_id": parent}
    answer = await client.post(f"{ROUND}/artifacts", headers=bearer(run.run_id, "src"), json=body)
    assert answer.status == 200, await answer.text()
    return (await answer.json())["artifact_id"]


async def propose(client: TestClient, run: RecipeRun, artifact_id: str) -> tuple[int, str]:
    """The status and the text of the answer to a proposal of ``artifact_id``."""
    answer = await client.post(
        f"{ROUND}/propose", headers=bearer(run.run_id, "src"), json={"artifact_id": artifact_id}
    )
    return answer.status, await answer.text()


def candidates(dispatcher: Dispatcher, run: RecipeRun) -> tuple[str, ...]:
    """The candidates of the current round of ``run``."""
    with dispatcher.lifecycle.access.locked("s") as current:
        return scenario_recipe_rounds(current, run.run_id).current().candidates


@pytest.mark.integration
def test_src_imports_a_change_of_a_reviewed_part_and_cannot_propose_it(tmp_path: Path) -> None:
    python = get_adapter("python")
    spec = ComponentSpec(files=HarnessFiles(python), kind="harness", layout=HarnessLayout(python))
    dispatcher, _ = two_trainer_dispatcher(tmp_path, harness_spec=spec)
    dispatcher.lifecycle.round_loop.stop()
    program = {"program/main.py": "print(1)\n", "program/tools.py": "X = 1\n"}
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("s")
        assert scenario is not None
        run = open_run(dispatcher)
        creation = str(scenario.artifact_status()[HARNESS]["active"])

        async def run_src() -> None:
            async with served(dispatcher) as client:
                first = await import_files(client, run, "first", creation, program)
                status, text = await propose(client, run, first)
                assert status == 400 and "changes program of the active artifact" in text, text
                assert "cannot ask for a review yet" in text

                # A person activates the program: a round then proposes any artifact that keeps it.
                dispatcher.serving.activate("s", first, HARNESS)
                for key, files in (
                    ("add", {**program, "program/more.py": "Y = 1\n"}),
                    ("change", {**program, "program/tools.py": "X = 2\n"}),
                    ("remove", {"program/main.py": program["program/main.py"]}),
                ):
                    status, text = await propose(client, run, await import_files(client, run, key, first, files))
                    assert status == 400 and "changes program" in text, text
                assert candidates(dispatcher, run) == ()
                kept = {**program, "config/primary.json": '{"turns": 3}\n'}
                same = await import_files(client, run, "keep", first, kept)
                assert (await propose(client, run, same))[0] == 200
                # A candidate of the round stays one, also when what serves changes.
                dispatcher.serving.activate("s", creation, HARNESS)
                assert (await propose(client, run, same))[0] == 200
                assert candidates(dispatcher, run) == (same,)

        asyncio.run(run_src())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_recipe_without_a_target_proposes_no_artifact(tmp_path: Path) -> None:
    dispatcher = pi_dispatcher(tmp_path)

    async def run_src() -> None:
        async with served(dispatcher) as client:
            run = open_run(dispatcher, target="none", actions=())
            status, text = await propose(client, run, rows(dispatcher)[0]["artifact_id"])
            assert status == 400 and "the recipe has target none" in text, text

    try:
        asyncio.run(run_src())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_round_cannot_propose_a_trained_artifact_that_waits_for_a_review(tmp_path: Path) -> None:
    rule = {"module": "always", "config": {"review_kinds": ["skill"]}}
    trained = TreePatch({"rules.md": "marker rules\n", **SKILL})
    dispatcher = pi_dispatcher(tmp_path, activation=rule, method=lambda workspace, services: trained)
    scenario = dispatcher.lifecycle.registry.require("s")

    async def run_src() -> None:
        async with served(dispatcher) as client:
            dispatcher.records.accept_request("s", train_request("write a skill", HarnessJobs()))
            await wait_for_rows(scenario, 2)
            held, creation = rows(dispatcher)
            assert held["operation"] == "training" and not held["active"] and creation["active"]
            run = open_run(dispatcher)
            status, text = await propose(client, run, held["artifact_id"])
            assert status == 400 and "changes skill" in text, text

            # An edit of the held artifact keeps its skill, which still waits for the review.
            files = {**PI_SEED.files, **SKILL, "rules.md": "Be brief.\n"}
            edited = await import_files(client, run, "edited", held["artifact_id"], files)
            status, text = await propose(client, run, edited)
            assert status == 400 and "changes skill" in text, text
            files = {**PI_SEED.files, "rules.md": "Be brief.\n"}
            other = await import_files(client, run, "other", held["artifact_id"], files)
            assert (await propose(client, run, other))[0] == 200

    try:
        asyncio.run(run_src())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_proposal_compares_with_an_empty_tree_when_nothing_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule = {"module": "always", "config": {"review_kinds": ["rules"]}}
    dispatcher = pi_dispatcher(tmp_path, activation=rule)
    run = open_run(dispatcher)
    (creation,) = rows(dispatcher)
    try:
        with monkeypatch.context() as patched:
            patched.setattr(Scenario, "artifact_status", lambda current: {"harness": {"active": None}})
            with pytest.raises(ValueError, match="changes rules of the active artifact"):
                recipe_artifacts.propose(dispatcher, src_credential(run), creation["artifact_id"])
        record = recipe_artifacts.propose(dispatcher, src_credential(run), creation["artifact_id"])
        assert record["candidates"] == [creation["artifact_id"]]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_proposal_checks_the_round_and_what_serves_after_it_read_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule = {"module": "always", "config": {"review_kinds": ["skill"]}}
    dispatcher = pi_dispatcher(tmp_path, activation=rule)
    run = open_run(dispatcher)
    (creation,) = rows(dispatcher)
    compare = recipe_artifacts.unreviewed_changes

    def after_comparison(change):
        """A comparison that runs ``change`` once, after its result."""
        changes = [change]

        def compared(*arguments):
            result = compare(*arguments)
            if changes:
                changes.pop()()
            return result

        monkeypatch.setattr(recipe_artifacts, "unreviewed_changes", compared)

    try:
        body = {"key": "k", "files": {**PI_SEED.files, **SKILL}, "parent_artifact_id": creation["artifact_id"]}
        imported = str(recipe_artifacts.import_artifact(dispatcher, src_credential(run), body)["artifact_id"])
        dispatcher.serving.activate("s", imported)
        after_comparison(lambda: dispatcher.serving.activate("s", creation["artifact_id"]))
        with pytest.raises(ValueError, match="changes skill of the active artifact"):
            recipe_artifacts.propose(dispatcher, src_credential(run), imported)

        def stop() -> None:
            with dispatcher.lifecycle.access.locked("s") as current:
                scenario_recipe_runs(current).end(run, "stopped", "a person stopped the run")

        after_comparison(stop)
        with pytest.raises(RoundClosedError):
            recipe_artifacts.propose(dispatcher, src_credential(run), creation["artifact_id"])
        assert candidates(dispatcher, run) == ()
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_an_evaluation_activates_no_artifact_that_a_round_imported(tmp_path: Path) -> None:
    dispatcher = pi_dispatcher(tmp_path)
    # A rule that reads scores needs the evaluation of each new artifact.
    dispatcher.settings.set_evaluation_and_activation(
        "s",
        artifact_evaluation=ArtifactEvaluationSettings(model="served").to_json(),
        activation={"module": "evaluated", "config": {"min_mean_score": 0.5}},
    )
    run = open_run(dispatcher)
    (creation,) = rows(dispatcher)
    files = {**PI_SEED.files, "rules.md": "Be brief.\n"}
    given, stored = tmp_path / "given", tmp_path / "stored"
    HarnessTree(files).write(given)
    stored.mkdir()
    try:
        body = {"key": "k", "files": files, "parent_artifact_id": creation["artifact_id"]}
        of_round = str(recipe_artifacts.import_artifact(dispatcher, src_credential(run), body)["artifact_id"])
        # A person's import of the same files still follows the rule.
        of_person = dispatcher.artifacts.import_artifact(
            "s",
            DirectorySource(given, source_version="", link=False),
            None,
            source={"uri": given.as_uri(), "version": ""},
            directory=stored,
        ).artifact_id
        results = EvaluationResults(dispatcher.lifecycle.access, dispatcher.evaluation_reads, dispatcher.serving, 3600)
        passed = PolicyEvaluation(
            harness=PolicyHarness("pi"),
            model=PolicyModel("served"),
            scores=RolloutScores.by_task(["task-1"], [RolloutScore(1.0)]),
        )
        activates = {}
        for artifact_id in (of_round, of_person):
            request = ArtifactEvaluationRequest(artifact_id, "harness", model="served")
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id=f"evaluation-{artifact_id}", owner="test", request=request, created_at=time.time()
                )
                activates[artifact_id] = results.end(current, f"evaluation-{artifact_id}", request, passed)
        assert activates == {of_round: False, of_person: True}
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize("manifest", [MANIFEST, SRC_ONLY], ids=["tests", "src-only"])
def test_a_decision_compares_the_choice_with_what_a_person_activated_meanwhile(
    tmp_path: Path, manifest: bytes
) -> None:
    rule = {"module": "always", "config": {"review_kinds": ["skill"]}}
    dispatcher = pi_dispatcher(tmp_path, activation=rule)
    loop, run = loop_run(dispatcher, tmp_path, manifest)
    credential = src_credential(run)
    (creation,) = rows(dispatcher)
    root = str(creation["artifact_id"])

    def imported(key: str, files: dict) -> str:
        body = {"key": key, "files": files, "parent_artifact_id": root}
        return str(recipe_artifacts.import_artifact(dispatcher, credential, body)["artifact_id"])

    try:
        loop.step_scenario("s")
        reviewed = imported("skill", {**PI_SEED.files, **SKILL})
        candidate = imported("candidate", {**PI_SEED.files, **SKILL, "rules.md": "Be brief.\n"})
        # The candidate keeps the skill that a person activated. Then the person goes back to the first harness.
        dispatcher.serving.activate("s", reviewed)
        recipe_artifacts.propose(dispatcher, credential, candidate)
        dispatcher.serving.activate("s", root)
        check = RoundCheckResult(candidate, "better", feedback={"try": "x"}) if manifest is MANIFEST else None
        finish_trial(dispatcher, check)
        loop.step_scenario("s")
        assert dispatcher.lifecycle.registry.require("s").artifact_status()[HARNESS]["active"] == root

        # The round is decided and keeps what serves: no attempt failed, and the next round starts from there.
        loop.step_scenario("s")
        work = finish_trial(dispatcher, None if check is None else RoundCheckResult(None, "no candidate"))
        assert (work.round, work.attempt, work.serving_artifact) == (1, 1, root)
        (summary,) = work.history
        assert (summary.outcome, summary.candidates, summary.served_artifact) == ("kept", (candidate,), None)
        assert f"{candidate} does not serve: it changes skill of the artifact that is active now" in summary.reason
        assert summary.feedback == ({} if check is None else {"try": "x"})
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize("component", [HARNESS, WEIGHTS])
def test_a_choice_replaces_no_harness_that_a_person_activated_meanwhile(tmp_path: Path, component: str) -> None:
    pi = get_adapter("pi")
    spec = ComponentSpec(files=HarnessFiles(pi), kind="harness", layout=HarnessLayout(pi))
    dispatcher, _ = two_trainer_dispatcher(tmp_path, harness_spec=spec)
    dispatcher.lifecycle.round_loop.stop()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("s")
        assert scenario is not None
        loop, run = loop_run(dispatcher, tmp_path, SRC_ONLY)
        loop.step_scenario("s")
        roots = {name: str(status["active"]) for name, status in scenario.artifact_status().items()}
        body = {"key": "k", "files": {"rules.md": "Be brief.\n"}, "parent_artifact_id": roots[HARNESS]}
        choice = str(recipe_artifacts.import_artifact(dispatcher, src_credential(run), body)["artifact_id"])
        recipe_artifacts.propose(dispatcher, src_credential(run), choice)
        edited = tmp_path / "edited"
        edited.mkdir()
        (edited / ("rules.md" if component == HARNESS else "weights.txt")).write_text("A person's change.\n")
        source = {"uri": "file:edited", "version": "1"}
        person = dispatcher.artifacts.publish_import(
            "s", Artifact.local(edited), component, source=source, parent_artifact_id=roots[component]
        ).artifact_id
        dispatcher.serving.activate("s", person, component)
        finish_trial(dispatcher, None)
        loop.step_scenario("s")
        # The choice was made from the harness that served before. Other weights change nothing of that.
        active = {name: status["active"] for name, status in scenario.artifact_status().items()}
        assert active == {HARNESS: choice, WEIGHTS: roots[WEIGHTS], component: person}
        loop.step_scenario("s")
        (summary,) = finish_trial(dispatcher, None).history
        assert summary.outcome == ("kept" if component == HARNESS else "served")
        assert (f"another artifact, {person}, was activated" in summary.reason) == (component == HARNESS)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_choice_without_a_reviewed_change_serves_and_no_activation_comes_between(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule = {"module": "always", "config": {"review_kinds": ["skill"]}}
    dispatcher = pi_dispatcher(tmp_path, activation=rule)
    run = open_run(dispatcher)
    (creation,) = rows(dispatcher)
    root = str(creation["artifact_id"])
    scenario = dispatcher.lifecycle.registry.require("s")
    person = threading.Thread(target=dispatcher.serving.activate, args=("s", root))
    compare = serving.unreviewed_changes

    def compared(*arguments):
        person.start()
        person.join(0.2)
        assert person.is_alive()
        return compare(*arguments)

    try:
        body = {"key": "k", "files": {**PI_SEED.files, "rules.md": "Be brief.\n"}, "parent_artifact_id": root}
        choice = str(recipe_artifacts.import_artifact(dispatcher, src_credential(run), body)["artifact_id"])
        monkeypatch.setattr(serving, "unreviewed_changes", compared)
        dispatcher.serving.activate_round_artifact("s", choice, None, root)
        person.join(30)
        # The person's activation waited for the scenario's lock, so it came after the round's.
        assert scenario.artifact_status()[HARNESS]["active"] == root
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_scenario_without_a_file_component_gives_no_tree(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.lifecycle.round_loop.stop()
    try:
        dispatcher.lifecycle.registry.get_or_create("s")
        run = open_run(dispatcher, target=str(rows(dispatcher)[0]["component"]))
        artifact_id = rows(dispatcher)[0]["artifact_id"]

        async def run_src() -> None:
            async with served(dispatcher) as client:
                src = bearer(run.run_id, "src")
                body = {"key": "k", "files": {"rules.md": "x"}, "parent_artifact_id": artifact_id}
                for answer in (
                    await client.get(f"{ROUND}/artifacts/{artifact_id}/tree", headers=src),
                    await client.post(f"{ROUND}/artifacts", headers=src, json=body),
                ):
                    assert answer.status == 404 and "whose artifacts are files" in await answer.text()

        asyncio.run(run_src())
    finally:
        dispatcher.close()
