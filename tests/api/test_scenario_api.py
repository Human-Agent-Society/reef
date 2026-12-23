from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import became_true
from tests.support.records import report, token_inference
from tests.support.runtime_stubs import StubFacts, StubInferenceRuntime, StubTrainingComponent
from tests.support.trajectory_uploads import UploadRecipe, atif, dispatcher_for, upload_trajectories

from reef.artifact.artifact import ArtifactNotFoundError, ArtifactPublicationError
from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import MODEL_INPUT
from reef.artifact.components import ScenarioComponents
from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.artifact.memory import InMemoryContents, InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.dispatcher_lifecycle import DispatcherLifecycle
from reef.control.recipe.base import Recipe
from reef.control.scenario.admission import ScenarioLimits
from reef.control.scenario.live_objects import DeploymentChecks, LiveObjects, default_start
from reef.control.scenario.registration import ModelStart
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import ScenarioDeletedError, ScenarioNotFoundError
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.work.queue import NewWork
from reef.core.work.samples import SAMPLES_QUEUE
from reef.core.work.scenario import DELETES_QUEUE
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.base import ReefError
from reef.protocol.reports import Report
from reef.storage.data.items import NewItem
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, archive_item_id, job_records_content
from reef.train.service.worker import TrainingJobWorker


def _dispatcher(tmp_path, *, allow_implicit_creation: bool = True) -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "local",
        allow_implicit_creation=allow_implicit_creation,
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
    ).start()


def test_get_or_create_scenario_returns_same_instance(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    first = dispatcher.lifecycle.registry.get_or_create("code-repair")
    assert first is not None
    again = dispatcher.lifecycle.registry.get_or_create("code-repair")
    assert again is first


def test_implicit_creation_off_returns_none_for_unknown_scenarios(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path, allow_implicit_creation=False))
    assert dispatcher.lifecycle.registry.get_or_create("typo-name") is None


def test_implicit_creation_off_still_resolves_created_scenarios(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path, allow_implicit_creation=False))
    dispatcher.lifecycle.registry.get_or_create("code-repair", allow_implicit_creation=True)
    assert dispatcher.lifecycle.registry.get_or_create("code-repair").name == "code-repair"


def test_implicit_creation_on_keeps_current_behavior(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    assert dispatcher.lifecycle.registry.get_or_create("fresh").name == "fresh"


def test_list_scenarios_shows_loaded_bindings(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    dispatcher.lifecycle.registry.get_or_create("a")
    dispatcher.lifecycle.registry.get_or_create("b")
    rows = dispatcher.scenarios.list()
    names = [row["scenario"] for row in rows]
    assert names == ["a", "b"]
    assert [row["owner"] for row in rows] == ["a", "b"]
    assert all(row["loaded"] and row["components"] for row in rows)
    assert all("release_id" not in row and "content_id" not in row for row in rows)
    assert all("recipe" not in row for row in rows)


@pytest.mark.unit
def test_list_scenarios_includes_owner_and_filters_by_owner(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, Recipe()))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            assert (await client.post("/reef/scenarios", json={"name": "alpha"})).status == 201
            assert (await client.post("/reef/scenarios", json={"name": "beta", "owner": "acme"})).status == 201
            assert (await client.post("/reef/scenarios", json={"name": "gamma", "owner": "acme"})).status == 201
            record_files = {path.name for path in (tmp_path / "records").glob("*.sqlite3")}

            all_rows = (await (await client.get("/reef/scenarios")).json())["scenarios"]
            assert [(row["scenario"], row["owner"]) for row in all_rows] == [
                ("alpha", "alpha"),
                ("beta", "acme"),
                ("gamma", "acme"),
            ]

            empty_filter = (await (await client.get("/reef/scenarios?owner=")).json())["scenarios"]
            assert [(row["scenario"], row["owner"]) for row in empty_filter] == [
                ("alpha", "alpha"),
                ("beta", "acme"),
                ("gamma", "acme"),
            ]

            default_owner = (await (await client.get("/reef/scenarios?owner=alpha")).json())["scenarios"]
            assert [(row["scenario"], row["owner"]) for row in default_owner] == [("alpha", "alpha")]

            acme_rows = (await (await client.get("/reef/scenarios?owner=acme")).json())["scenarios"]
            assert [(row["scenario"], row["owner"]) for row in acme_rows] == [("beta", "acme"), ("gamma", "acme")]

            assert await (await client.get("/reef/scenarios?owner=beta")).json() == {"scenarios": []}
            assert await (await client.get("/reef/scenarios?owner=unknown")).json() == {"scenarios": []}

            for bad_owner in ("a%2Fb", ".", ".."):
                refused = await client.get(f"/reef/scenarios?owner={bad_owner}")
                assert refused.status == 400

            assert {path.name for path in (tmp_path / "records").glob("*.sqlite3")} == record_files

    asyncio.run(run())


def test_list_scenarios_empty_when_nothing_exists(dispatcher_stack, tmp_path) -> None:
    assert dispatcher_stack.enter_context(_dispatcher(tmp_path)).scenarios.list() == ()


def test_scenario_contract_returns_processor_and_request_types(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    dispatcher.lifecycle.registry.get_or_create("math")
    contract = dispatcher.settings.scenario_contract("math")
    assert contract["scenario"] == "math"
    assert "recipe" not in contract
    assert contract["jobs"] == "NoJobData"
    assert contract["required_request_types"] == ["inference", "report"]
    assert contract["parameters_schema"] == {}, "a recipe without a training component declares no schema"
    assert contract["report_schema"] is None, "a recipe without a report type takes any report body"


def test_scenario_contract_route_serves_the_report_types_schema(tmp_path) -> None:
    class Scored(Recipe):
        @property
        def report_type(self) -> type[Report]:
            return ScoredRolloutReport

    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
        recipes=FixedRecipe(Scored()),
    ).start()
    dispatcher.lifecycle.registry.get_or_create("math")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.get("/reef/scenarios/math/contract")
            assert response.status == 200
            contract = await response.json()
            assert contract["report_schema"] == ScoredRolloutReport.json_schema()
            assert contract["jobs"] and "sample2job" not in contract and "processor" not in contract

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_scenario_contract_serves_the_training_components_schema_by_sample_kind(dispatcher_stack, tmp_path) -> None:
    class Declaring(StubTrainingComponent):
        def stub_parameters_schema(self, kind):
            return {"title": kind} if kind == "task" else None

    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    scenario._binding = replace(scenario._binding, training_component=Declaring())
    assert dispatcher.settings.scenario_contract("math")["parameters_schema"] == {"task": {"title": "task"}}


def test_scenario_contract_raises_for_unknown_scenario(dispatcher_stack, tmp_path) -> None:
    with pytest.raises(ScenarioNotFoundError):
        dispatcher_stack.enter_context(_dispatcher(tmp_path)).settings.scenario_contract("nope")


def test_a_deleted_scenario_leaves_the_registry_and_its_id_is_never_created_again(dispatcher_stack, tmp_path) -> None:
    """A deleted scenario leaves the registry and the listing, and its lock slot goes. Its ID is not used again: an
    explicit creation and an implicit one, as an incoming record makes, are refused."""
    value = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    assert value.lifecycle.registry.get_or_create("delivery") is not None

    result = value.lifecycle.delete_scenario("delivery")

    assert result["scenario"] == "delivery"
    assert not value.scenarios.has("delivery")
    assert "delivery" not in {row["scenario"] for row in value.scenarios.list()}
    assert value.lifecycle.registry.get_or_create("delivery", allow_implicit_creation=False) is None
    with pytest.raises(ScenarioNotFoundError):
        value.lifecycle.delete_scenario("delivery")
    with pytest.raises(ScenarioDeletedError, match="create a scenario with a new ID"):
        value.lifecycle.registry.get_or_create("delivery", allow_implicit_creation=True)
    with pytest.raises(ScenarioDeletedError):
        value.lifecycle.create_scenario("delivery")
    assert not value.scenarios.has("delivery")
    assert value.lifecycle.create_scenario("delivery-2")[1]


class FailingDiscard(InMemoryRepositoryBackend):
    """An artifact store that does not answer the first discard of all content."""

    failures = 1

    def __init__(self, scenario: str, *, directory: Path | None = None) -> None:
        super().__init__(scenario, directory=directory)
        self.contents = FailingDiscardContents(self.contents.root, self.contents.lock)


class FailingDiscardContents(InMemoryContents):
    """The content of a ``FailingDiscard``."""

    def discard_all(self) -> None:
        if FailingDiscard.failures:
            FailingDiscard.failures -= 1
            raise ArtifactPublicationError("the artifact store did not answer")
        super().discard_all()


def cleanup_items(dispatcher: Dispatcher, scenario: str) -> list[tuple[str, object]]:
    """The state and the result of each cleanup item of ``scenario``."""
    return [
        (item.state, item.result)
        for item in dispatcher.coordination.work_queue.items(DELETES_QUEUE, scenario=scenario)
    ]


def test_a_delete_refuses_before_it_changes_anything_and_a_failed_cleanup_is_finished_by_the_next_sweep(
    tmp_path, monkeypatch, swept_by_the_test
) -> None:
    factory = FailingDiscard.factory(directory=tmp_path / "artifacts")
    value = assemble_dispatcher(
        factory,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
    ).start()
    created = value.lifecycle.registry.get_or_create("delivery")
    assert created is not None
    factory("delivery").contents.store("job:records", tmp_path / "artifacts")
    # A backend that cannot archive a registration, such as a remote Git repository, refuses first.
    monkeypatch.setattr(type(factory), "archives_registrations", False)
    with pytest.raises(NotImplementedError, match="cannot archive a scenario"):
        value.lifecycle.delete_scenario("delivery")
    assert value.lifecycle.registry.get_or_create("delivery", allow_implicit_creation=False) is created
    assert cleanup_items(value, "delivery") == []
    monkeypatch.undo()
    assert not GitLFSArtifactBackend(
        GitLFSRepositoryBackend,
        "https://example.invalid/artifacts.git",
        work_dir=tmp_path / "w",
        cache_dir=tmp_path / "c",
    ).archives_registrations

    assert value.lifecycle.delete_scenario("delivery")["scenario"] == "delivery"
    with pytest.raises(ScenarioNotFoundError):
        value.lifecycle.delete_scenario("delivery")
    assert [state for state, _ in cleanup_items(value, "delivery")] == ["queued"]
    # The store does not answer the discard: the scenario stays deleted, and its item waits for the next sweep.
    value.lifecycle.sweeper.sweep()
    assert [state for state, _ in cleanup_items(value, "delivery")] == ["failed"]
    # The next sweep opens a new backend: another service can have removed the files of this one.
    assert "delivery" not in factory.local_scenarios()
    assert not value.scenarios.has("delivery")
    with pytest.raises(ScenarioDeletedError):
        value.lifecycle.create_scenario("delivery")
    assert factory("delivery").contents.materialize("job:records").is_dir()
    # The next sweep finishes the cleanup, and no content stays.
    value.lifecycle.sweeper.sweep()
    ((state, result),) = cleanup_items(value, "delivery")
    assert state == "finished" and result["deleted"] is True
    with pytest.raises(ArtifactNotFoundError):
        factory("delivery").contents.materialize("job:records")
    assert not [path for path in (tmp_path / "records").iterdir() if path.is_file()]
    value.close()


@pytest.fixture
def swept_by_the_test(monkeypatch) -> None:
    """Control's sweep runs only when the test calls it: its thread does not start."""
    monkeypatch.setattr(EndedWorkSweeper, "start", lambda self: None)


def durable_dispatcher(tmp_path, factory) -> Dispatcher:
    """A dispatcher over the store of the directory ``tmp_path``, as a process of a deployment builds it."""
    return assemble_dispatcher(
        factory,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None),
    ).start()


def test_a_delete_that_stopped_after_its_mark_is_finished_by_the_next_sweep_and_the_scenario_is_gone_meanwhile(
    tmp_path, swept_by_the_test
) -> None:
    """A process stops right after the delete's mark: nothing of the cleanup ran, and nothing is in memory. For the
    next process, the scenario does not exist, and its sweep removes the rest."""
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    first = durable_dispatcher(tmp_path, factory)
    current = first.lifecycle.registry.get_or_create("delivery")
    assert current is not None
    root = current.serving_artifact_id()
    factory("delivery").contents.store("job:records", tmp_path / "artifacts")
    request_cleanup(first.coordination.work_queue, "delivery")
    first.lifecycle.registry.archive_registration("delivery")
    first.close()

    value = durable_dispatcher(tmp_path, factory)
    assert not value.scenarios.has("delivery")
    assert "delivery" not in {row["scenario"] for row in value.scenarios.list()}
    with pytest.raises(ScenarioNotFoundError):
        value.settings.scenario_contract("delivery")
    with pytest.raises(ScenarioNotFoundError):
        value.lifecycle.delete_scenario("delivery")
    with pytest.raises(ScenarioDeletedError):
        value.lifecycle.create_scenario("delivery")
    with pytest.raises(ScenarioDeletedError):
        value.records.accept_record(token_inference("i1", scenario="delivery", artifact_id=root))
    with pytest.raises(ScenarioDeletedError):
        value.lifecycle.registry.reload("delivery")
    assert [state for state, _ in cleanup_items(value, "delivery")] == ["queued"]

    value.lifecycle.sweeper.sweep()
    ((state, result),) = cleanup_items(value, "delivery")
    assert state == "finished" and result["deleted"] is True
    with pytest.raises(ArtifactNotFoundError):
        factory("delivery").contents.materialize("job:records")
    assert not [path for path in (tmp_path / "records").iterdir() if path.suffix == ".sqlite3"]
    assert list((tmp_path / "records" / "archived").iterdir())
    value.close()


def test_a_delete_that_stopped_before_its_mark_leaves_the_scenario_whole_and_a_repeated_delete_finishes(
    tmp_path, swept_by_the_test
) -> None:
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    value = durable_dispatcher(tmp_path, factory)
    assert value.lifecycle.registry.get_or_create("delivery") is not None
    request_cleanup(value.coordination.work_queue, "delivery")
    value.lifecycle.sweeper.sweep()
    assert cleanup_items(value, "delivery") == [("finished", {"deleted": False})]
    assert value.lifecycle.registry.get_or_create("delivery", allow_implicit_creation=False) is not None
    assert any(path.suffix == ".sqlite3" for path in (tmp_path / "records").iterdir())

    value.lifecycle.delete_scenario("delivery")
    value.lifecycle.sweeper.sweep()
    assert cleanup_items(value, "delivery")[-1] == ("finished", {"deleted": True, "archived": ANY})
    assert not value.scenarios.has("delivery")
    value.close()


class StoringOrphanJob(InMemoryRepositoryBackend):
    """The artifact store of a scenario that a job of it stores into while the scenario's content is discarded.

    The job is one that the cancel of the scenario's jobs did not see, because a trainer's cycle added it after the
    look. Right after the discard of all content, its training worker stores the job's record files and checks the
    scenario, as ``TrainingJobWorker.store_job_records`` does."""

    worker: TrainingJobWorker | None = None

    def __init__(self, scenario: str, *, directory: Path | None = None) -> None:
        super().__init__(scenario, directory=directory)
        self.contents = StoringOrphanJobContents(self.contents.root, self.contents.lock)


class StoringOrphanJobContents(InMemoryContents):
    """The content of a ``StoringOrphanJob``."""

    def discard_all(self) -> None:
        super().discard_all()
        worker = StoringOrphanJob.worker
        if worker is None or "orphan" in [item.id for item in worker.queue.items(JOBS_QUEUE)]:
            return
        worker.queue.append(NewWork(JOBS_QUEUE, "orphan", "delivery", "training_job:stub", {}))
        item = worker.queue.take(JOBS_QUEUE, worker.worker_id, ["training_job:stub"])
        assert item is not None
        files = self.root.parent / "orphan-records"
        files.mkdir(exist_ok=True)
        self.store(job_records_content(item.id), files)
        worker.refuses_deleted_scenario(item)


def test_the_records_that_an_orphan_job_stores_while_its_scenario_is_deleted_do_not_stay(
    tmp_path, swept_by_the_test
) -> None:
    """The window of a delete that discards before it marks: a job that the cancel missed stores its records after
    the discard, and the worker's check still finds the scenario. With the mark first, the check finds none."""
    factory = StoringOrphanJob.factory(directory=tmp_path / "artifacts")
    value = durable_dispatcher(tmp_path, factory)
    assert value.lifecycle.registry.get_or_create("delivery") is not None
    backend = factory("delivery")
    StoringOrphanJob.worker = TrainingJobWorker(
        StubTrainingComponent(),
        value.coordination.work_queue,
        value.job_directory_store,
        factory,
        checks=DeploymentChecks(ScenarioComponents()),
        worker_id="training-1",
    )
    try:
        value.lifecycle.delete_scenario("delivery")
        value.lifecycle.sweeper.sweep()
    finally:
        StoringOrphanJob.worker = None
    with pytest.raises(ArtifactNotFoundError):
        backend.contents.materialize(job_records_content("orphan"))
    assert value.coordination.work_queue.read(JOBS_QUEUE, "orphan").error == SCENARIO_DELETED_ERROR
    value.close()


def test_delete_scenario_refuses_names_that_are_paths(dispatcher_stack) -> None:
    value = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    for name in ("", ".", "..", "a/b"):
        with pytest.raises(ScenarioNotFoundError):
            value.lifecycle.delete_scenario(name)


def test_delete_scenario_archives_its_records_and_commit_log(tmp_path) -> None:
    """With a record directory, the scenario's SQLite store and commit history move under ``archived``; the
    directory keeps nothing of the name at the top level, so a restart does not find it."""
    record_dir = tmp_path / "records"
    value = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "local",
        scenario_storage=SQLiteScenarioStorage(record_dir),
        coordination=memory_coordination(),
    ).start()
    assert value.lifecycle.registry.get_or_create("delivery") is not None
    before = {path.name for path in record_dir.iterdir() if path.is_file()}
    assert any(name.endswith(".sqlite3") for name in before)

    value.lifecycle.delete_scenario("delivery")
    value.lifecycle.sweeper.sweep()

    assert not [path for path in record_dir.iterdir() if path.is_file()]
    archived = list((record_dir / "archived").iterdir())
    assert len(archived) == 1 and any(path.name.endswith(".sqlite3") for path in archived[0].iterdir())
    ((state, result),) = cleanup_items(value, "delivery")
    assert state == "finished" and all(item.startswith(str(record_dir / "archived")) for item in result["archived"])
    value.close()


@pytest.mark.unit
def test_delete_scenario_over_http(dispatcher_stack) -> None:
    async def run() -> None:
        client = TestClient(
            TestServer(
                create_app(
                    dispatcher_stack.enter_context(
                        assemble_dispatcher(
                            scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
                        ).start()
                    )
                )
            )
        )
        await client.start_server()
        try:
            created = await client.post("/reef/scenarios", json={"name": "delivery"})
            assert created.status == 201
            deleted = await client.delete("/reef/scenarios/delivery")
            assert deleted.status == 200
            assert (await deleted.json())["scenario"] == "delivery"
            assert await (await client.get("/reef/scenarios")).json() == {"scenarios": []}
            assert (await client.delete("/reef/scenarios/delivery")).status == 404
            assert (await client.get("/reef/scenarios/delivery/artifacts")).status == 404
            again = await client.post("/reef/scenarios", json={"name": "delivery"})
            assert again.status == 409 and "was deleted" in await again.text()
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.unit
def test_a_scenario_names_its_model_when_it_is_created(dispatcher_stack, tmp_path) -> None:
    async def run() -> None:
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            created = await client.post("/reef/scenarios", json={"name": "support", "model": " provider/small "})
            assert created.status == 201
            settings = await (await client.get("/reef/scenarios/support/settings")).json()
            assert settings["model"] == "provider/small"
            # Creation is idempotent with the same model; a scenario's model is set when it is created.
            assert (
                await client.post("/reef/scenarios", json={"name": "support", "model": "provider/small"})
            ).status == 200
            other = await client.post("/reef/scenarios", json={"name": "support", "model": "provider/large"})
            assert other.status == 409 and "serves the model 'provider/small'" in await other.text()
            both = await client.post("/reef/scenarios", json={"name": "x", "model": "m", "artifact_id": "item"})
            assert both.status == 400 and "artifact_id or from model" in await both.text()
            # A scenario that names no model answers with the deployment's.
            assert (await client.post("/reef/scenarios", json={"name": "plain"})).status == 201
            named = await client.post("/reef/scenarios", json={"name": "plain", "model": "provider/small"})
            assert named.status == 409
            assert "scenario 'plain' was created without a model" in (await named.json())["error"]["message"]
            assert (await (await client.get("/reef/scenarios/plain/settings")).json())["model"] is None

    asyncio.run(run())


@pytest.mark.unit
def test_a_deployment_that_trains_weights_starts_each_scenario_from_its_backends_model(tmp_path) -> None:
    live = LiveObjects(runtime=StubInferenceRuntime(), training=StubTrainingComponent().facts)
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()
    try:
        # The stub backend trains only its own model.
        with pytest.raises(ReefError, match=r"trains and serves weights of the model .* only"):
            dispatcher.lifecycle.create_scenario("math", ModelStart("other-model"))
        assert not dispatcher.scenarios.has("math")
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_provider_deployment_without_a_model_creates_only_scenarios_that_name_one(tmp_path) -> None:
    proxy = InferenceProxyRuntime(base_url="http://provider.example")
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(runtime=proxy),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    ).start()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            # The provider would get the scenario's requests under no model name.
            plain = await client.post("/reef/scenarios", json={"name": "plain"})
            assert plain.status == 400 and "each scenario names its model" in await plain.text()
            assert not dispatcher.scenarios.has("plain")
            created = await client.post("/reef/scenarios", json={"name": "support", "model": "provider/small"})
            assert created.status == 201
        assert proxy.endpoint_model_name("support", "provider/small") == "provider/small"

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


class ModelFacts(StubFacts):
    """The facts of a stub backend that trains each scenario from the model that the scenario names."""

    trains_scenario_models = True

    def model_start(self, model: str) -> DefaultStart:
        return DefaultStart(inputs={**self.default_start_inputs, MODEL_INPUT: model})


@pytest.mark.unit
def test_a_fixed_runtime_accepts_its_explicit_model_without_providing_a_training_default() -> None:
    class NoDefault(ModelFacts):
        @property
        def default_start_inputs(self):
            return {}

    live = LiveObjects(runtime=StubInferenceRuntime(model_path="fixed"), training=NoDefault(StubTrainingComponent()))
    recipe = TestPolicyRecipe()
    assert MODEL_INPUT not in default_start(recipe, live).inputs
    with pytest.raises(ReefError, match="only"):
        default_start(recipe, live, "another")
    assert default_start(recipe, live, "fixed").inputs == {MODEL_INPUT: "fixed"}


class ModelRuntime(StubInferenceRuntime):
    """A stub runtime that serves each scenario with the model that the scenario names."""

    @property
    def serves_scenario_models(self) -> bool:
        return True


@pytest.mark.unit
@pytest.mark.parametrize("runtime_serves_models", [False, True])
def test_a_deployment_that_trains_each_scenarios_model_starts_a_scenario_from_the_model_that_it_names(
    tmp_path, runtime_serves_models
) -> None:
    # Several scenarios train on one component, as on Slime, and the runtime serves each its own checkpoint.
    runtime = (ModelRuntime if runtime_serves_models else StubInferenceRuntime)(shared_by_training_scenarios=True)
    live = LiveObjects(runtime=runtime, training=ModelFacts(StubTrainingComponent(shares_scenarios=True)))
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()
    try:
        if not runtime_serves_models:
            # The backend trains the model, but the runtime cannot serve it.
            with pytest.raises(ReefError, match=r"trains and serves weights of the model .* only"):
                dispatcher.lifecycle.create_scenario("code", ModelStart("other-model"))
            assert not dispatcher.scenarios.has("code")
            return
        code, _ = dispatcher.lifecycle.create_scenario("code", ModelStart("other-model"))
        # The deployment's own model, named or not, starts a scenario that names no model of its own.
        math, _ = dispatcher.lifecycle.create_scenario("math", ModelStart("stub"))
        physics, _ = dispatcher.lifecycle.create_scenario("physics")
        assert (code.model, code.named_model) == ("other-model", "other-model")
        assert [(scenario.model, scenario.named_model) for scenario in (math, physics)] == [("stub", None)] * 2
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_scenario_limits_answer_409_and_503_over_http(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            local_artifact_dir=tmp_path / "local",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            scenario_admission=ScenarioLimits(max_loaded_scenarios=1, max_scenarios=2),
            coordination=memory_coordination(),
        ).start()
    )

    async def run() -> None:
        client = TestClient(TestServer(create_app(dispatcher)))
        await client.start_server()
        try:
            assert (await client.post("/reef/scenarios", json={"name": "a"})).status == 201
            busy = dispatcher.lifecycle.registry.get_or_create("a")
            assert busy is not None
            # A running record write keeps the loaded scenario busy, so it cannot be unloaded.
            measurement = busy.operations.start("ingest/write")
            full = await client.post("/reef/scenarios", json={"name": "b"})
            assert full.status == 503
            assert full.headers["Retry-After"] == "30"
            measurement.finish(succeeded=True)
            assert (await client.post("/reef/scenarios", json={"name": "b"})).status == 201
            status = await (await client.get("/reef/status")).json()
            assert status["loaded_scenarios"] == 1
            refused = await client.post("/reef/scenarios", json={"name": "c"})
            assert refused.status == 409
            assert "reef.max-scenarios" in await refused.text()
        finally:
            await client.close()

    asyncio.run(run())


def test_a_selection_between_its_read_and_its_write_when_the_mark_lands_stores_no_sample(
    tmp_path, monkeypatch, swept_by_the_test
) -> None:
    """The samples service read the scenario's records and is about to write their samples when a delete marks the
    scenario. The write checks the mark and stores nothing. Control's sweep, which runs meanwhile, archives the
    storage only after the selection ended, so a write that passed its check before the mark would be archived too."""
    component = StubTrainingComponent()
    dispatcher = dispatcher_for(
        tmp_path,
        TestPolicyRecipe(),
        live=LiveObjects(runtime=StubInferenceRuntime(), training=component.facts),
    )
    # No training service runs: the sweep stops waiting for its archive soon, and the test answers it below.
    dispatcher.lifecycle.sweeper.deletions.answer_seconds = 2.0
    sweeping: list[threading.Thread] = []
    # The test joins the sweep only after it started: the list holds the thread before its start.
    sweep_started = threading.Event()
    original = TrainingPipeline.write_record_samples

    def marked_then_written(pipeline, group, record_ids, samples, *, stale):
        if not sweeping:
            request_cleanup(dispatcher.coordination.work_queue, "math")
            dispatcher.lifecycle.registry.archive_registration("math")
            sweeping.append(threading.Thread(target=dispatcher.lifecycle.sweeper.sweep))
            sweeping[0].start()
            sweep_started.set()
            # The sweep holds the cleanup item and waits for the selections, the delete selection among them.
            assert became_true(
                lambda: any(
                    "trigger:delete" in item.metadata
                    for item in dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario="math")
                ),
                timeout_seconds=20.0,
                interval_seconds=0.02,
            )
            assert [item.state for item in dispatcher.coordination.work_queue.items(DELETES_QUEUE)] in (
                ["assigned"],
                ["running"],
            )
        return original(pipeline, group, record_ids, samples, stale=stale)

    monkeypatch.setattr(TrainingPipeline, "write_record_samples", marked_then_written)
    try:
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None
        root = current.serving_artifact_id()
        dispatcher.records.accept_record(token_inference("i1", artifact_id=root))
        dispatcher.records.accept_record(report("r1", "i1"))
        assert sweep_started.wait(30)
        sweeping[0].join(30)
        assert not sweeping[0].is_alive()
        assert dispatcher.data.store.query("math", ItemFilter(kind="trajectory")) == ()
        assert dispatcher.data.store.query("math", ItemFilter(kind="task")) == ()
        assert dispatcher.data.store.query("math", ItemFilter(scenario="math")) == ()
        selections = dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario="math")
        assert SCENARIO_DELETED_ERROR in [item.error for item in selections]
        # The storage was archived after the selection ended; the cleanup waits for the training service only.
        assert not list((tmp_path / "records").glob("*.sqlite3"))
        (archive,) = dispatcher.coordination.work_queue.items(CHECKS_QUEUE, scenario="math")
        taken = dispatcher.coordination.work_queue.take(CHECKS_QUEUE, "training", [archive.kind])
        dispatcher.coordination.work_queue.finish(CHECKS_QUEUE, taken.id, "training", {"refusal": None})
        dispatcher.lifecycle.sweeper.sweep()
        ((state, result),) = cleanup_items(dispatcher, "math")
        assert state == "finished" and result["deleted"] is True
    finally:
        dispatcher.close()


def test_a_process_forgets_only_a_deleted_scenario(tmp_path) -> None:
    """A service may forget a scenario on any hint of a delete: a scenario that was not deleted keeps its backend."""
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    live = factory("live")
    factory.forget_scenario("live")
    assert factory("live") is live
    gone = factory("gone")
    factory.archive_registration("gone")
    factory.forget_scenario("gone")
    assert factory("gone") is not gone


def test_a_mark_that_lands_after_another_instances_sweep_ended_the_first_item_still_gets_cleaned_up(
    tmp_path, monkeypatch, swept_by_the_test
) -> None:
    """At a lease takeover, the new control instance sweeps between the old one's first cleanup item and its mark:
    it finds no mark and ends the item. The delete adds the item again after the mark, so the next sweep cleans."""
    import reef.control.dispatcher_lifecycle as dispatcher_lifecycle_module

    value = durable_dispatcher(tmp_path, InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts"))
    assert value.lifecycle.registry.get_or_create("delivery") is not None
    calls: list[str] = []

    def then_swept(queue, scenario):
        request_cleanup(queue, scenario)
        if not calls:
            calls.append(scenario)
            value.lifecycle.sweeper.sweep()

    monkeypatch.setattr(dispatcher_lifecycle_module, "request_cleanup", then_swept)
    value.lifecycle.delete_scenario("delivery")
    assert cleanup_items(value, "delivery") == [("finished", {"deleted": False}), ("queued", None)]
    value.lifecycle.sweeper.sweep()
    assert cleanup_items(value, "delivery")[-1] == ("finished", {"deleted": True, "archived": ANY})
    assert not any(path.suffix == ".sqlite3" for path in (tmp_path / "records").iterdir())
    value.close()


def test_the_cleanup_ends_only_after_the_training_service_archived_and_a_failed_archive_is_queued_again(
    tmp_path, swept_by_the_test
) -> None:
    component = StubTrainingComponent()
    value = dispatcher_for(
        tmp_path,
        TestPolicyRecipe(),
        live=LiveObjects(runtime=StubInferenceRuntime(), training=component.facts),
    )
    value.lifecycle.sweeper.deletions.answer_seconds = 0.2
    assert value.lifecycle.registry.get_or_create("math") is not None
    value.lifecycle.delete_scenario("math")
    value.lifecycle.sweeper.sweep()
    # No training service answers: the cleanup waits, and the next sweep tries again.
    assert [state for state, _ in cleanup_items(value, "math")] == ["failed"]
    (archive,) = value.coordination.work_queue.items(CHECKS_QUEUE, scenario="math")
    assert archive.id == archive_item_id("math", component.facts.name)
    # The training service fails the archive for good.
    taken = value.coordination.work_queue.take(CHECKS_QUEUE, "training", [archive.kind])
    value.coordination.work_queue.fail(
        CHECKS_QUEUE, taken.id, "training", "the directory did not move", retryable=False
    )
    value.lifecycle.sweeper.sweep()
    assert value.coordination.work_queue.read(CHECKS_QUEUE, archive.id).state == "queued"
    assert [state for state, _ in cleanup_items(value, "math")] == ["failed"]
    # It archives on the next attempt, and the next sweep ends the cleanup.
    taken = value.coordination.work_queue.take(CHECKS_QUEUE, "training", [archive.kind])
    value.coordination.work_queue.finish(CHECKS_QUEUE, taken.id, "training", {"refusal": None})
    # The short wait made the two sweeps above fail fast. This sweep must also wait for the delete selection
    # of the samples service, which a busy machine can start later than 0.2 s: wait as a deployment does.
    # The sweep returns as soon as the selection ends.
    value.lifecycle.sweeper.deletions.answer_seconds = 30.0
    value.lifecycle.sweeper.sweep()
    assert cleanup_items(value, "math")[-1][0] == "finished"
    value.close()


def test_a_control_instance_without_the_lease_fails_the_withdraw_step(tmp_path, swept_by_the_test) -> None:
    value = durable_dispatcher(tmp_path, InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts"))
    assert value.lifecycle.registry.get_or_create("delivery") is not None
    value.lifecycle.publisher.stop()
    value.lifecycle.delete_scenario("delivery")
    value.lifecycle.sweeper.sweep()
    ((state, _),) = cleanup_items(value, "delivery")
    assert state == "failed" and "control lease" in value.coordination.work_queue.items(DELETES_QUEUE)[0].error
    backend = value.backend_factory
    value.close()
    with durable_dispatcher(tmp_path, backend) as replacement:
        replacement.lifecycle.sweeper.sweep()
        assert cleanup_items(replacement, "delivery")[-1][0] == "finished"


def test_an_owner_that_a_new_scenario_cannot_have_creates_no_scenario(tmp_path) -> None:
    """The namespace of the default owner already holds a trajectory of the scenario, so no other owner fits it."""
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            uploaded = await upload_trajectories(client, {}, "t1", scenario="s", base="/reef/namespaces/s/data")
            assert uploaded.status == 201
            refused = await client.post("/reef/scenarios", json={"name": "s", "owner": "acme"})
            assert refused.status == 400 and "it is set at creation" in await refused.text()
            assert not dispatcher.scenarios.has("s")
            assert dispatcher.storage.read_settings("s") == ScenarioSettings()
            assert (await client.post("/reef/scenarios", json={"name": "s"})).status == 201
            # The setter refuses with the same rule.
            changed = await client.post("/reef/scenarios", json={"name": "s", "owner": "acme"})
            assert changed.status == 400 and "it is set at creation" in await changed.text()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_an_item_stored_after_the_request_began_still_holds_the_owner_of_a_new_scenario(tmp_path, monkeypatch) -> None:
    """The creation checks the owner itself, so an upload that ends just before it counts."""
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    create = DispatcherLifecycle.create_scenario

    def upload_then_create(lifecycle, scenario, *args, **kwargs):
        dispatcher.storage.data_store.create(
            "s", [NewItem("t1", atif("t1"), {"kind": "trajectory", "scenarios": {"s": "train"}})]
        )
        return create(lifecycle, scenario, *args, **kwargs)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            with monkeypatch.context() as patch:
                patch.setattr(DispatcherLifecycle, "create_scenario", upload_then_create)
                refused = await client.post("/reef/scenarios", json={"name": "s", "owner": "acme"})
                assert refused.status == 400 and "it is set at creation" in await refused.text()
            assert not dispatcher.scenarios.has("s")
            assert dispatcher.storage.read_settings("s") == ScenarioSettings()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.parametrize("owner", [None, "other"])
def test_a_creation_that_a_stop_interrupted_decides_nothing_of_the_next_one(tmp_path, monkeypatch, owner) -> None:
    """The process stops after it stored the settings of a new scenario and before it registered the scenario."""
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    first = durable_dispatcher(tmp_path, factory)

    def stop(backend, root, *, metadata):
        # A stopped process writes nothing more, so the refusal cannot take the settings back.
        monkeypatch.setattr(first.storage, "write_settings", stopped_write)
        raise ArtifactPublicationError("the process stops")

    def stopped_write(scenario, settings):
        raise ArtifactPublicationError("the process stopped")

    with monkeypatch.context() as patch:
        patch.setattr(InMemoryRepositoryBackend, "register", stop)
        with pytest.raises(ArtifactPublicationError):
            first.lifecycle.create_scenario("s", serves=False, owner="acme")
    first.close()

    with durable_dispatcher(tmp_path, factory) as value:
        assert not value.scenarios.has("s") and value.storage.read_settings("s").owner == "acme"
        current, created = value.lifecycle.create_scenario("s", owner=owner)
        assert created
        assert (value.settings.scenario_owner("s"), current.serves) == (owner or "s", True)


def test_a_first_load_that_fails_keeps_the_scenario_and_the_repeated_request_loads_it(tmp_path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    request = {"name": "s", "owner": "acme", "serves": False}

    def fail(*args, **kwargs):
        raise ValueError("the store does not open")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            with monkeypatch.context() as patch:
                patch.setattr(dispatcher.lifecycle.registry.factory, "recover_scenario", fail)
                assert (await client.post("/reef/scenarios", json=request)).status == 400
            assert dispatcher.scenarios.has("s")
            again = await client.post("/reef/scenarios", json=request)
            assert again.status == 200 and (await again.json())["owner"] == "acme"
            settings = dispatcher.storage.read_settings("s")
            assert settings.owner == "acme" and settings.serves is False

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_public_request_decoders_preserve_receipts_and_item_names():
    from reef.core.http import scenarios
    from reef.core.http.records import request_identifier
    from reef.core.http.scenarios import TrafficWeights

    assert scenarios.TrafficWeights is TrafficWeights
    assert scenarios.creation_fields({"name": " demo "}) == ("demo", None, None, None, True, None)
    assert scenarios.artifact_import({"source": " uri "}) == ("source", "uri")
    assert scenarios.artifact_import({"item": " opaque "}) == ("item", " opaque ")
    with pytest.raises(scenarios.ScenarioRequestError, match="artifact_id or from model"):
        scenarios.creation_fields({"name": "demo", "artifact_id": "a", "model": "m"})
    with pytest.raises(ValueError, match="non-negative"):
        scenarios.restore_commit({"commit_number": True})
    assert scenarios.scenario_response("s", "o", {"main": "a"}, {})["artifact_id"] == "a"
    assert "artifact_id" not in scenarios.scenario_response("s", "o", {"a": "1", "b": "2"}, {})
    with pytest.raises(ValueError, match="reserved"):
        request_identifier({"agent_record_id": "training:1:s:recipe:1:r"}, training=True)
