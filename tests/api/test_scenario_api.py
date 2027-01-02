from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY

import pytest
from aiohttp.test_utils import TestClient, TestServer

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
from reef.control.scenario.admission import ScenarioLimits
from reef.control.scenario.live_objects import DeploymentChecks, LiveObjects
from reef.control.scenario.registration import ModelStart
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import ScenarioDeletedError, ScenarioNotFoundError
from reef.core.snapshot import RootSource
from reef.core.work.queue import NewWork
from reef.core.work.scenario import DELETES_QUEUE
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE, job_records_content
from reef.inference.http import InferenceProxyRuntime
from reef.inference.null import NullInferenceRuntime
from reef.protocol.base import ReefError
from reef.storage.data.items import NewItem
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, archive_item_id
from reef.train.service.worker import TrainingJobWorker
from tests.support.coordination import memory_coordination
from tests.support.polling import async_wait_until
from tests.support.records import token_inference
from tests.support.runtime_stubs import StubFacts, StubInferenceRuntime, StubTrainingComponent
from tests.support.trajectory_uploads import atif, dispatcher_for, upload_live, upload_trajectories


def _dispatcher(tmp_path, *, allow_implicit_creation: bool = True) -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "local",
        allow_implicit_creation=allow_implicit_creation,
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
    ).start()


def test_implicit_creation_off_resolves_only_created_scenarios(dispatcher_stack, tmp_path) -> None:
    registry = dispatcher_stack.enter_context(_dispatcher(tmp_path, allow_implicit_creation=False)).lifecycle.registry
    assert registry.get_or_create("typo-name") is None
    created = registry.get_or_create("code-repair", allow_implicit_creation=True)
    assert created is not None and registry.get_or_create("code-repair") is created


@pytest.mark.integration
def test_owner_filters_and_legacy_queues_stay_isolated_across_http_deletion(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path))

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

            assert all(row["loaded"] and row["components"] for row in all_rows)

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

            for name in ("beta", "gamma", "alpha"):
                assert (await client.delete(f"/reef/scenarios/{name}")).status == 200
                all_rows = [row for row in all_rows if row["scenario"] != name]
                acme = (await (await client.get("/reef/scenarios?owner=acme")).json())["scenarios"]
                assert [row["scenario"] for row in acme] == [
                    row["scenario"] for row in all_rows if row["owner"] == "acme"
                ]
            created = await client.post("/reef/scenarios", json={"name": "delivery"})
            assert created.status == 201
            # An earlier Reef left work of a queue that this one does not have. The deletion does not wait for it.
            queue = dispatcher.coordination.work_queue
            queue.append(NewWork("samples", "left", "delivery", "record_selection", {}))
            deleted = await client.delete("/reef/scenarios/delivery")
            assert deleted.status == 200
            assert (await deleted.json())["scenario"] == "delivery"
            assert await (await client.get("/reef/scenarios")).json() == {"scenarios": []}
            assert (await client.delete("/reef/scenarios/delivery")).status == 404
            assert (await client.get("/reef/scenarios/delivery/artifacts")).status == 404
            again = await client.post("/reef/scenarios", json={"name": "delivery"})
            assert again.status == 409 and "was deleted" in await again.text()
            await async_wait_until(lambda: cleanup_finished(dispatcher, "delivery"))
            left = queue.read("samples", "left")
            assert left is not None and left.state == "queued"

    asyncio.run(run())


def test_scenario_contract_returns_the_request_types(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(tmp_path))
    dispatcher.lifecycle.registry.get_or_create("math")
    contract = dispatcher.settings.scenario_contract("math")
    assert contract["scenario"] == "math"
    assert "recipe" not in contract
    assert "jobs" not in contract
    assert contract["required_request_types"] == ["inference", "report"]
    assert contract["parameters_schema"] == {}, "a scenario without a training component declares no schema"
    assert contract["report_schema"] is None, "a scenario without a report type takes any report body"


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


def cleanup_finished(dispatcher: Dispatcher, scenario: str) -> bool:
    # A sweep can claim the first request before the registration is archived. Only queued requests coalesce.
    items = cleanup_items(dispatcher, scenario)
    return (
        bool(items)
        and all(state == "finished" for state, _ in items)
        and items[-1][1] == {"deleted": True, "archived": ANY}
    )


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
    state, result = cleanup_items(value, "delivery")[-1]
    assert state == "finished" and result["deleted"] is True
    # The scenario's store moved under ``archived``, and the result names each path.
    (archived,) = (tmp_path / "records" / "archived").iterdir()
    assert any(path.suffix == ".sqlite3" for path in archived.iterdir())
    assert result["archived"] and all(path.startswith(str(archived.parent)) for path in result["archived"])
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


@pytest.mark.integration
def test_creations_of_one_name_at_the_same_time_agree_on_one_start(dispatcher_stack, tmp_path) -> None:
    value = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            bodies = [{"name": "new", "model": f"provider/{size}"} for size in ("small", "large")] * 4
            for created in (1, 0):  # The second round repeats the creations, as after lost answers.
                answers = await asyncio.gather(*(client.post("/reef/scenarios", json=body) for body in bodies))
                start = (await (await client.get("/reef/scenarios/new/settings")).json())["start"]
                for body, answer in zip(bodies, answers, strict=True):
                    if start["inputs"] == {MODEL_INPUT: body["model"]}:
                        assert answer.status in (200, 201) and (await answer.json())["start"] == start
                    else:
                        assert answer.status == 409
                assert [answer.status for answer in answers].count(201) == created

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("provider", [False, True])
def test_a_scenarios_http_model_is_stable_through_conflicts_and_reload(dispatcher_stack, tmp_path, provider) -> None:
    proxy = InferenceProxyRuntime(base_url="http://provider.example") if provider else None
    live = LiveObjects(runtime=proxy) if proxy else None
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live,
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            created = await client.post("/reef/scenarios", json={"name": "support", "model": " provider/small "})
            assert created.status == 201
            settings = await (await client.get("/reef/scenarios/support/settings")).json()
            assert settings["model"] == "provider/small"
            start = (await created.json())["start"]
            assert start == settings["start"] == {"kind": "default", "inputs": {MODEL_INPUT: "provider/small"}}
            # Creation is idempotent with the same model; a scenario's model is set when it is created.
            again = await client.post("/reef/scenarios", json={"name": "support", "model": "provider/small"})
            assert again.status == 200 and (await again.json())["start"] == start
            from_item = await client.post("/reef/scenarios", json={"name": "support", "artifact_id": "item"})
            assert from_item.status == 409 and "not created from an artifact item" in await from_item.text()
            other = await client.post("/reef/scenarios", json={"name": "support", "model": "provider/large"})
            assert other.status == 409 and "serves the model 'provider/small'" in await other.text()
            both = await client.post("/reef/scenarios", json={"name": "x", "model": "m", "artifact_id": "item"})
            assert both.status == 400 and "artifact_id or from model" in await both.text()
            named_scenario = dispatcher.lifecycle.registry.reload("support")
            assert named_scenario.model == "provider/small"
            assert not dispatcher.scenarios.has("x")
            if proxy:
                # The provider would get the scenario's requests under no model name.
                plain = await client.post("/reef/scenarios", json={"name": "plain"})
                assert plain.status == 400 and "each scenario names its model" in await plain.text()
                assert not dispatcher.scenarios.has("plain")
                repaired = await client.post("/reef/scenarios", json={"name": "plain", "model": "provider/large"})
                assert repaired.status == 201
                assert proxy.endpoint_model_name("support", "provider/small") == "provider/small"
                assert dispatcher.lifecycle.registry.reload("plain").model == "provider/large"
            else:
                # A scenario that names no model answers with the deployment's.
                assert (await client.post("/reef/scenarios", json={"name": "plain"})).status == 201
                named = await client.post("/reef/scenarios", json={"name": "plain", "model": "provider/small"})
                assert named.status == 409
                assert "scenario 'plain' was created without a model" in (await named.json())["error"]["message"]
                assert (await (await client.get("/reef/scenarios/plain/settings")).json())["model"] is None

    asyncio.run(run())


class ModelFacts(StubFacts):
    """The facts of a stub backend that trains each scenario from the model that the scenario names."""

    trains_scenario_models = True

    def model_start(self, model: str) -> DefaultStart:
        return DefaultStart(inputs={**self.default_start_inputs, MODEL_INPUT: model})


class ModelRuntime(StubInferenceRuntime):
    """A stub runtime that serves each scenario with the model that the scenario names."""

    @property
    def serves_scenario_models(self) -> bool:
        return True


@pytest.mark.integration
@pytest.mark.parametrize("deployment", ["fixed", "no_default", "shared", "shared_fixed", "no_engine"])
def test_runtime_and_training_capabilities_determine_persisted_scenario_models(tmp_path, deployment) -> None:
    class NoDefault(ModelFacts):
        @property
        def default_start_inputs(self):
            return {}

    if deployment == "fixed":
        live = LiveObjects(runtime=StubInferenceRuntime(), training=StubTrainingComponent().facts)
    elif deployment == "no_default":
        live = LiveObjects(
            runtime=StubInferenceRuntime(model_path="fixed"), training=NoDefault(StubTrainingComponent())
        )
    else:
        runtime_type = ModelRuntime if deployment == "shared" else StubInferenceRuntime
        runtime = (
            NullInferenceRuntime() if deployment == "no_engine" else runtime_type(shared_by_training_scenarios=True)
        )
        live = LiveObjects(runtime=runtime, training=ModelFacts(StubTrainingComponent(shares_scenarios=True)))
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    ).start()
    with dispatcher:
        lifecycle = dispatcher.lifecycle
        if deployment == "no_default":
            assert lifecycle.create_scenario("plain")[0].model is None
            lifecycle.delete_scenario("plain")
            with pytest.raises(ReefError, match="only"):
                lifecycle.create_scenario("named", ModelStart("another"))
            assert not dispatcher.scenarios.has("named")
            assert lifecycle.create_scenario("named", ModelStart("fixed"))[0].model == "fixed"
            assert lifecycle.registry.reload("named").model == "fixed"
            return

        if deployment in {"fixed", "shared_fixed"}:
            # The backend trains the model, but the runtime cannot serve it.
            with pytest.raises(ReefError, match=r"trains and serves weights of the model .* only"):
                dispatcher.lifecycle.create_scenario("code", ModelStart("other-model"))
            assert not dispatcher.scenarios.has("code")
            assert lifecycle.create_scenario("code", ModelStart("stub"))[0].model == "stub"
            expected: dict[str, tuple[str, str | None]] = {"code": ("stub", None)}
        else:
            code, _ = dispatcher.lifecycle.create_scenario("code", ModelStart("other-model"))
            # The deployment's own model, named or not, starts a scenario that names no model of its own.
            math, _ = dispatcher.lifecycle.create_scenario("math", ModelStart("stub"))
            physics, _ = dispatcher.lifecycle.create_scenario("physics")
            assert (code.model, code.named_model) == ("other-model", "other-model")
            assert [(scenario.model, scenario.named_model) for scenario in (math, physics)] == [("stub", None)] * 2
            expected = {"code": ("other-model", "other-model"), "math": ("stub", None), "physics": ("stub", None)}
        for name, pair in expected.items():
            loaded = lifecycle.registry.reload(name)
            assert (loaded.model, loaded.named_model) == pair


@pytest.mark.integration
def test_capacity_refusals_are_retryable_only_after_releasing_the_corresponding_resource(
    dispatcher_stack, tmp_path
) -> None:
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
            assert not dispatcher.scenarios.has("c")
            assert (await client.delete("/reef/scenarios/b")).status == 200
            assert (await client.post("/reef/scenarios", json={"name": "c"})).status == 201
            rows = (await (await client.get("/reef/scenarios")).json())["scenarios"]
            assert {row["scenario"] for row in rows} == {"a", "c"}
            assert sum(row["loaded"] for row in rows) == 1
        finally:
            await client.close()

    asyncio.run(run())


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
    assert cleanup_finished(value, "delivery")
    assert not any(path.suffix == ".sqlite3" for path in (tmp_path / "records").iterdir())
    value.close()


def test_the_cleanup_ends_only_after_the_training_service_archived_and_a_failed_archive_is_queued_again(
    tmp_path, swept_by_the_test
) -> None:
    component = StubTrainingComponent()
    value = dispatcher_for(
        tmp_path,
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
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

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
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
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
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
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

    start = RootSource("default")

    assert scenarios.creation_fields({"name": " demo "}) == ("demo", None, None, None, True, None)
    assert scenarios.artifact_import({"source": " uri "}) == ("source", "uri")
    assert scenarios.artifact_import({"item": " opaque "}) == ("item", " opaque ")
    assert scenarios.scenario_response("s", "o", {"main": "a"}, start)["artifact_id"] == "a"
    assert "artifact_id" not in scenarios.scenario_response("s", "o", {"a": "1", "b": "2"}, start)
    with pytest.raises(ValueError, match="reserved"):
        request_identifier({"agent_record_id": "recipe:round:1:r"}, training=True)


@pytest.mark.integration
def test_withdrawal_failure_cannot_resurrect_a_scenario_after_cleanup_and_restart(
    tmp_path, swept_by_the_test, monkeypatch
):
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    value = durable_dispatcher(tmp_path, factory)
    try:
        assert value.lifecycle.registry.get_or_create("delivery") is not None

        def fail(name):
            raise OSError("withdrawal failed")

        monkeypatch.setattr(value.lifecycle.publisher, "withdraw", fail)
        with pytest.raises(OSError, match="withdrawal failed"):
            value.lifecycle.delete_scenario("delivery")
        assert value.lifecycle.registry.get_loaded("delivery") is None
        assert not value.scenarios.has("delivery")
    finally:
        value.close()
    with durable_dispatcher(tmp_path, factory) as restarted:
        assert restarted.lifecycle.sweeper is not None
        restarted.lifecycle.sweeper.sweep()
        assert [state for state, _ in cleanup_items(restarted, "delivery")] == ["finished"]
        with pytest.raises(ScenarioDeletedError):
            restarted.lifecycle.create_scenario("delivery")
        assert restarted.lifecycle.registry.get_loaded("delivery") is None
