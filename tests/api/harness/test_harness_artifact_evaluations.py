"""Evaluations with the model that the scenario serves: of a harness artifact, and of that model itself."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import TestCase

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.sources import DirectorySource
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.candidates import ScenarioCandidates
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activation import automatic as automatic_evaluations
from reef.control.evaluations.activation.automatic import AutomaticEvaluations, NewArtifact, NewArtifacts
from reef.control.evaluations.admission.admission import ModelNotReadyError
from reef.control.evaluations.reruns.reruns import AutomaticOwnership
from reef.control.scenario.live_objects import LiveObjects
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.core.work.inference import SERVING_QUEUE, ScenarioModel
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.harness.adapters import get_adapter
from reef.harness.harbor.rollouts import TaskLab
from reef.inference.contracts import InferenceHandler
from reef.inference.http import InferenceProxyRuntime
from reef.inference.startup import StartupFailedError
from reef.protocol.base import ReefError
from reef.train.harness_backend.facts import HarnessFacts
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactHandler,
    ArtifactRuntime,
    LoadingRuntime,
    ModelCallingLab,
    TreeCallingLab,
    created,
    evaluating_server,
    finished,
    imported_weights,
)
from tests.support.coordination import memory_coordination
from tests.support.polling import async_wait_until, wait_until
from tests.support.runtime_stubs import StubTrainingComponent, live_objects, served_weights_live
from tests.support.serving import wait_for_serving
from tests.support.trajectory_uploads import dispatcher_for

ROUTE = "/reef/scenarios/s/evaluations"


class RecordingHandler(ArtifactHandler):
    """An ``ArtifactHandler`` that also keeps the ``served_model`` and the serving fields of each call."""

    def __init__(self) -> None:
        super().__init__()
        self.routes: list[tuple[str | None, dict[str, Any]]] = []

    async def inference(self, artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.routes.append((artifact.served_model, dict(artifact.serving_config)))
        return await super().inference(artifact, path, payload)


class ProviderRuntime(InferenceProxyRuntime):
    """A provider's proxy that loads no weights, with a handler that answers in the process."""

    def __init__(self) -> None:
        super().__init__(model_path="base", base_url="http://provider.invalid")
        self.handler = RecordingHandler()

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handler


class CurrentWeightsRuntime(ArtifactRuntime):
    """A runtime that serves only the weights that it loaded."""

    def __init__(self) -> None:
        super().__init__(any_artifact=False)
        self.handler = RecordingHandler()


def imported_harness(dispatcher: Dispatcher, root: Path, text: str) -> str:
    """Import a harness for pi with the rules ``text`` into ``s``, serving nothing new, and return its artifact ID."""
    tree, staged = root / "tree", root / "staged"
    tree.mkdir(parents=True)
    staged.mkdir()
    (tree / "rules.md").write_text(text)
    return dispatcher.artifacts.import_artifact(
        "s",
        DirectorySource(tree, source_version="", link=False),
        "harness",
        source={"uri": tree.as_uri(), "version": ""},
        directory=staged,
    ).artifact_id


@pytest.mark.integration
@pytest.mark.parametrize("weights", [True, False], ids=["trained_weights", "provider_model"])
def test_a_harness_artifact_runs_in_the_task_container_on_the_model_that_the_scenario_serves(
    dispatcher_stack, tmp_path: Path, weights: bool
) -> None:
    harness = HarnessFacts(get_adapter("pi"))
    runtime = CurrentWeightsRuntime() if weights else ProviderRuntime()
    live = served_weights_live(runtime, harness=harness) if weights else LiveObjects(runtime=runtime, harness=harness)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=live))
    lab = TreeCallingLab(tmp_path / "logs")
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.coordination.work_queue,
            LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
            worker_id="harnesses",
            lab=lab,
            agent_host="127.0.0.1",
        )
    )

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        activated: list[str | None] = []
        evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            await created(client, tmp_path, "add", "sort")
            patch = {"ids": ["add"], "patch": {"benchmarks": ["practice"]}}
            assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            await asyncio.to_thread(wait_for_serving, dispatcher, "s")
            [active] = {row.artifact_id for row in dispatcher.coordination.served_models.read_scenario("s").values()}
            candidate = imported_harness(dispatcher, tmp_path / "import", "Answer in one word.\n")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": candidate, "component": "harness", "model": "active"}

            for fields, reason in (
                ({"model": "another-model"}, "the model that the scenario serves now"),
                ({"model": None, "harness": {"name": "terminus-2"}}, "name its model"),
                ({"model": None, "harness": {"name": "oracle"}}, "name its model"),
                ({"serving_config": {"temperature": 0}}, "takes no serving_config"),
                ({"artifact_id": "unknown"}, "unknown"),
            ):
                refused = await client.post(ROUTE, headers=AUTH, json={**body, **fields})
                assert refused.status in (400, 404) and reason in await refused.text(), await refused.text()

            async def evaluated(fields: dict[str, Any]) -> dict[str, Any]:
                response = await client.post(ROUTE, headers=AUTH, json={**body, **fields})
                assert response.status == 202, await response.text()
                answer = await finished(client, (await response.json())["evaluation_id"])
                assert (answer["state"], answer["mean_score"]) == ("finished", 1.0), answer
                return answer

            answer = await evaluated({"benchmark": "practice"})
            assert answer["request"]["task_names"] == ["add"]
            assert (answer["request"]["model"], answer["request"]["harness"]) == ("base", None)
            assert answer["policy_evaluation"]["model"] == {"name": "base", "adapter": None}
            assert answer["policy_evaluation"]["harness"]["base"] == "pi"
            assert "Answer in one word.\n" in answer["policy_evaluation"]["harness"]["plugin"].values()
            assert "Answer in one word.\n" in lab.rendered.values()
            # The call reaches the served route, as a client's call does, and nothing serves the harness.
            assert (runtime.handler.artifact_ids, runtime.handler.models) == ([active], ["base"])
            assert runtime.handler.routes == [("base", {})]
            assert dispatcher.coordination.work_queue.items(SERVING_QUEUE, scenario="s", kind="serve_artifact") == ()
            with dispatcher.lifecycle.access.locked("s") as current:
                assert not current.store.evaluations.pending_activations()
            assert activated == []
            await evaluated({})
            # The worker commits the score before calling the activation handler outside the scenario lock.
            await async_wait_until(lambda: bool(activated), message="the candidate activation was never requested")
            assert activated == [candidate]
            [item, *_] = dispatcher.coordination.work_queue.items(
                EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND
            )
            rollout = EvaluationRollout.from_json(item.payload)
            assert rollout.served is not None and rollout.served.artifact_id == active
            assert rollout.to_json() == item.payload

            # A scenario that serves nothing has no model for the harness.
            stopped = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"served": {}})
            assert stopped.status == 200, await stopped.text()
            served_models = dispatcher.coordination.served_models
            await asyncio.to_thread(wait_until, lambda: not served_models.read_scenario("s"))
            refused = await client.post(ROUTE, headers=AUTH, json=body)
            assert refused.status == 400 and "serves no model now" in await refused.text()

    asyncio.run(run())


class AgentLab(ModelCallingLab):
    """A ``ModelCallingLab`` that keeps each agent that ran."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.agents: list[dict[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides):
        self.agents.append(dict(agent))
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["weights", "harness", "provider_harness"])
def test_the_model_that_the_scenario_serves_runs_an_agent_without_an_artifact(
    dispatcher_stack, tmp_path: Path, kind: str
) -> None:
    component = "weights" if kind == "weights" else "harness"
    # Neither runtime serves an artifact on request, and the evaluation of a model artifact needs one that does.
    harness = None if kind == "weights" else HarnessFacts(get_adapter("pi"))
    runtime = ProviderRuntime() if kind == "provider_harness" else CurrentWeightsRuntime()
    live = (
        LiveObjects(runtime=runtime, harness=harness)
        if kind == "provider_harness"
        else served_weights_live(runtime, harness=harness)
    )
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=live))
    lab = AgentLab({"add": 1.0, "sort": 0.0})

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, lab)
        activated: list[str | None] = []
        evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
        async with TestClient(server) as client:
            await created(client, tmp_path, "add", "sort")
            await asyncio.to_thread(wait_for_serving, dispatcher, "s")
            [active] = {row.artifact_id for row in dispatcher.coordination.served_models.read_scenario("s").values()}
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.0))
            body = {"harness": {"name": "terminus-2", "kwargs": {"max_turns": 8}}, "model": "active"}

            for fields, reason in (
                ({"model": "another-model"}, "the model that the scenario serves now"),
                ({"model": None}, "artifact_id"),
                ({"harness": None}, "artifact_id"),
                ({"harness": {"name": "oracle"}}, "calls no model"),
                ({"harness": {"name": "terminus-2", "kwargs": {"max_turns": 0}}}, "max_turns"),
                ({"component": "harness"}, "exactly one of harness and model"),
                ({"artifact_id": active, "component": component}, "exactly one of harness and model"),
                ({"serving_config": {"temperature": 0}}, "takes no serving_config"),
                ({"stop_when_decided": True}, "stop_when_decided"),
            ):
                refused = await client.post(ROUTE, headers=AUTH, json={**body, **fields})
                assert refused.status == 400 and reason in await refused.text(), await refused.text()
            automatic = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": body})
            assert automatic.status == 400, await automatic.text()

            response = await client.post(ROUTE, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 0.5), answer
            request = answer["request"]
            assert (request["artifact_id"], request["component"]) == (None, None)
            assert (request["model"], request["harness"]) == ("base", body["harness"])
            assert answer["policy_evaluation"]["model"] == {"name": "base", "adapter": None}
            assert {agent["kwargs"]["max_turns"] for agent in lab.agents} == {8}
            assert {agent["model_name"] for agent in lab.agents} == {"openai/base"}
            # The calls reach the served route, as a client's calls do. Nothing starts, and nothing activates.
            assert runtime.handler.routes == [("base", {})] * 2
            assert set(runtime.handler.artifact_ids) == {active}
            assert dispatcher.coordination.work_queue.items(SERVING_QUEUE, scenario="s", kind="serve_artifact") == ()
            assert activated == []
            listed = await (await client.get(ROUTE, headers=AUTH)).json()
            assert [row["evaluation_id"] for row in listed["evaluations"]] == [answer["evaluation_id"]]

            stopped = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"served": {}})
            assert stopped.status == 200, await stopped.text()
            served_models = dispatcher.coordination.served_models
            await asyncio.to_thread(wait_until, lambda: not served_models.read_scenario("s"))
            refused = await client.post(ROUTE, headers=AUTH, json=body)
            assert refused.status == 400 and "serves no model now" in await refused.text()

    asyncio.run(run())


class PausedLab(TaskLab):
    """Runs each trial in ``lab``. The first one ends only after ``resume`` is set, and ``called`` is set once its model
    call was answered."""

    def __init__(self, lab: TaskLab) -> None:
        self.lab = lab
        self.called = threading.Event()
        self.resume = threading.Event()

    async def run(self, task_path, agent, *, key, tags, overrides):
        row = await self.lab.run(task_path, agent, key=key, tags=tags, overrides=overrides)
        self.called.set()
        assert await asyncio.to_thread(self.resume.wait, 30)
        return row

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


@pytest.mark.integration
@pytest.mark.parametrize("evaluated", ["harness_artifact", "served_model"])
@pytest.mark.parametrize("change", ["withdrawn", "another_harness"])
def test_a_rollout_starts_only_while_the_scenario_serves_the_model_of_its_evaluation(
    dispatcher_stack, tmp_path: Path, evaluated: str, change: str
) -> None:
    runtime = ProviderRuntime()
    runtime.handler.tracks_requests = True
    live = LiveObjects(runtime=runtime, harness=HarnessFacts(get_adapter("pi")))
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=live))
    is_harness = evaluated == "harness_artifact"
    lab = PausedLab(TreeCallingLab(tmp_path / "logs") if is_harness else AgentLab({"add": 1.0, "sort": 1.0}))
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.coordination.work_queue,
            LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
            worker_id="rollouts",
            lab=lab,
            agent_host="127.0.0.1",
        )
    )
    served_models = dispatcher.coordination.served_models

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            await created(client, tmp_path, "add", "sort")
            await asyncio.to_thread(wait_for_serving, dispatcher, "s")
            candidate = imported_harness(dispatcher, tmp_path / "import", "Answer in one word.\n")
            body: dict[str, Any] = {"model": "active", "max_concurrent_rollouts": 1}
            body |= {"artifact_id": candidate} if is_harness else {"harness": {"name": "terminus-2"}}
            response = await client.post(ROUTE, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            assert await asyncio.to_thread(lab.called.wait, 30)

            # The route changes while the first rollout runs. The provider still answers each call.
            held = served_models.read_scenario("s")["active"]
            assert served_models.has_requests(held)
            if change == "withdrawn":
                updated = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"served": {}})
                assert updated.status == 200, await updated.text()
                await asyncio.to_thread(wait_until, lambda: not served_models.read_scenario("s"))
            else:
                await asyncio.to_thread(dispatcher.serving.activate, "s", candidate, component="harness")
                await asyncio.to_thread(
                    wait_until,
                    lambda: {row.artifact_id for row in served_models.read_scenario("s").values()} == {candidate},
                )
            assert served_models.has_requests(held)
            lab.resume.set()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert not served_models.has_requests(held)
            items = dispatcher.coordination.work_queue.items(
                EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND
            )
            errors = [item.error for item in sorted(items, key=lambda item: item.id)]
            if change == "withdrawn":
                assert errors[0] is None and "no longer serves the model" in str(errors[1])
                assert len(runtime.handler.models) == 1
            else:
                # The scenario names another harness, and the same model answers.
                assert errors == [None, None] and answer["mean_score"] == 1.0
                assert len(runtime.handler.models) == 2

    asyncio.run(run())


@pytest.mark.property
def test_serving_runtime_matches_persisted_routes_and_releases_each_lease() -> None:
    coordination = memory_coordination()
    table = coordination.served_models
    lease = coordination.control_lease.acquire("control").number
    runtime = CurrentWeightsRuntime()
    current = SimpleNamespace(runtime=runtime, components=SimpleNamespace(loaded_component=None))
    access = SimpleNamespace(locked=lambda scenario: contextlib.nullcontext(current))
    candidates = ScenarioCandidates(access, None, table)
    served = ServedArtifact("weights-1", runtime.base_url, "base")
    active = ScenarioModel("s")
    beside = ScenarioModel("s", served.artifact_id)
    # A model with an unrelated scenario must never allow admission.
    table.write(ScenarioModel("other"), served, control_lease_number=lease)
    for tracked, weighted in product((False, True), repeat=2):
        runtime.handler.tracks_requests = tracked
        current.components.loaded_component = "weights" if weighted else None
        for new_id, moved, renamed in product((False, True), repeat=3):
            row = ServedArtifact(
                "weights-2" if new_id else served.artifact_id,
                "http://other.test" if moved else served.url,
                "other" if renamed else served.model_name,
            )
            table.write(active, row, control_lease_number=lease)
            if moved or renamed or (new_id and weighted):
                with (
                    pytest.raises(ReefError, match="no longer serves the model"),
                    candidates.serving_runtime("s", served),
                ):
                    pytest.fail("a withdrawn endpoint was admitted")
            else:
                with candidates.serving_runtime("s", served) as held:
                    assert held is runtime
                    assert table.has_requests(served) is tracked
            assert not table.has_requests(served)
        # Admission must see an older model served beside the active one and release it even on failure.
        table.write(beside, served, control_lease_number=lease)
        with pytest.raises(RuntimeError, match="rollout failed"), candidates.serving_runtime("s", served):
            assert table.has_requests(served) is tracked
            raise RuntimeError("rollout failed")
        assert not table.has_requests(served)
        for key in (active, beside):
            table.delete(key, control_lease_number=lease)
        with pytest.raises(ReefError, match="no longer serves the model"), candidates.serving_runtime("s", served):
            pytest.fail("empty routes were admitted")


@pytest.mark.integration
@pytest.mark.parametrize("evaluated", ["harness_artifact", "served_model"])
def test_an_evaluation_waits_until_the_active_version_serves(dispatcher_stack, tmp_path: Path, evaluated: str) -> None:
    runtime = LoadingRuntime()
    is_harness = evaluated == "harness_artifact"
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    if is_harness:
        live = replace(live, harness=HarnessFacts(get_adapter("pi")))
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=live))
    served_models = dispatcher.coordination.served_models

    def served() -> str | None:
        row = served_models.read(ScenarioModel("s"))
        return None if row is None else row.artifact_id

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            body: dict[str, Any] = {"model": "active", "harness": {"name": "terminus-2"}}

            async def start(status: int, *reasons: str) -> str:
                response = await client.post(ROUTE, headers=AUTH, json=body)
                text = await response.text()
                assert response.status == status and all(reason in text for reason in reasons), text
                return text

            async def serve(weights: dict[str, int]) -> None:
                fields = {"served": weights, **({"component": "weights"} if weights else {})}
                response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=fields)
                assert response.status == 200, await response.text()

            # The first version loads: the scenario will serve one, and has none yet.
            runtime.loads.clear()
            await created(client, tmp_path / "tasks", "add")
            with dispatcher.lifecycle.access.locked("s") as current:
                first = current.serving_artifact_id()
            if is_harness:
                body = {"model": "active", "component": "harness"}
                body["artifact_id"] = imported_harness(dispatcher, tmp_path / "harness", "Answer in one word.\n")
            await start(409, "model_not_ready", first)
            runtime.loads.set()
            await asyncio.to_thread(wait_until, lambda: served() == first)
            await start(202)

            # The next version is active, and the route still names the first one.
            second = imported_weights(dispatcher, tmp_path / "second", "w2")
            runtime.loads.clear()
            await asyncio.to_thread(dispatcher.serving.activate, "s", second, "weights")
            assert served() == first
            await start(409, "model_not_ready", second)
            runtime.loads.set()
            await asyncio.to_thread(wait_until, lambda: served() == second)
            await start(202)

            # A split: only the active version counts, and not one that loads beside it.
            runtime.loads.clear()
            await serve({second: 60, first: 40})
            await start(202)
            await serve({second: 40, first: 60})
            await start(409, "model_not_ready", first)
            runtime.loads.set()
            await asyncio.to_thread(wait_until, lambda: served() == first)

            # A version that does not load: the answer says why as the startup status does, so not what an error says
            # that is not made for a person. Then the version that serves can be active again.
            request = dispatcher.coordination.serving_requests.current_request
            for name, error, reason in (
                ("third", ValueError("/srv/weights holds token-1"), "Check the service logs."),
                ("fourth", StartupFailedError("the engine takes no such option"), "the engine takes no such option"),
            ):
                broken = imported_weights(dispatcher, tmp_path / name, name)
                runtime.load_error = error
                await asyncio.to_thread(dispatcher.serving.activate, "s", broken, "weights")
                await asyncio.to_thread(wait_until, lambda: request("s").state == "failed")
                assert "token-1" not in await start(409, "model_not_ready", broken, reason)
            await asyncio.to_thread(dispatcher.serving.activate, "s", first, "weights")
            await start(202)

            await serve({})
            await start(400, "serves no model now")

    try:
        asyncio.run(run())
    finally:
        runtime.loads.set()


@pytest.mark.property
def test_admission_preserves_a_route_until_its_weights_or_accepted_config_change(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=LiveObjects(runtime=ProviderRuntime())))
    admission = assemble_evaluations(dispatcher).admission
    served = ServedArtifact("version-1", "http://engine.test", "base")
    for loaded, active, refusal, before, after in product(
        (None, "weights"),
        ("version-1", "version-2"),
        (None, "refused field"),
        (None, {}, {"temperature": 0.5}),
        ({}, {"temperature": 0}, {"temperature": 0.5}),
    ):
        current = SimpleNamespace(
            name="s",
            components=SimpleNamespace(loaded_component=loaded),
            serving_artifact_id=lambda active=active: active,
            served_serving_config=lambda after=after: after,
            serving_config_refusal=refusal,
        )
        same_model = loaded is None or active == served.artifact_id
        if refusal or (same_model and (before or {}) == after):
            admission.check_model_stays(current, served, before)
        else:
            with pytest.raises(ModelNotReadyError, match=f"does not serve its active artifact {active} yet"):
                admission.check_model_stays(current, served, before)


@pytest.mark.property
@settings(deadline=None)
@given(st.integers(1, 8))
@example(4)
def test_deferred_models_preserve_scenario_order_while_other_scenarios_advance(ready_at: int) -> None:
    new_artifacts = NewArtifacts()
    tried: list[str] = []

    class Evaluations(AutomaticEvaluations):
        def evaluate_new(self, new: NewArtifact) -> None:
            tried.append(new.artifact_id)
            if len(tried) > 40:
                new_artifacts.close()
                raise AssertionError("evaluation did not drain")
            if new.artifact_id == "never" or (new.artifact_id == "early" and tried.count("early") < ready_at):
                raise ModelNotReadyError("the model loads")
            if new.artifact_id == "broken":
                raise ReefError("no such task")
            if new.artifact_id == "late":
                new_artifacts.close()

    # late is the newer version of early: it would lose its evaluation to one of early that starts after it.
    for scenario, artifact_id in (
        ("s", "broken"),
        ("s", "early"),
        ("s", "late"),
        ("other", "never"),
        ("third", "good"),
    ):
        new_artifacts.queue.put(NewArtifact(scenario, artifact_id, None, "1"))
    with (
        pytest.MonkeyPatch.context() as patch,
        TestCase().assertLogs(automatic_evaluations.logger, level="WARNING") as captured,
    ):
        patch.setattr(automatic_evaluations, "MODEL_RETRY_SECONDS", 0.001)
        admission = SimpleNamespace(access=SimpleNamespace(registry=None))
        Evaluations(admission, SimpleNamespace(ownership=AutomaticOwnership())).read_new_artifacts(new_artifacts)
    assert [name for name in tried if name not in {"never", "good"}] == ["broken", *(["early"] * ready_at), "late"]
    assert tried.count("good") == 1
    if ready_at > 4:
        assert tried.index("good") < tried.index("late")
    if ready_at == 4:
        assert tried == ["broken", "early", "early", "early", "never", "early", "late", "never", "good"]
    # The end of control names each artifact that still waits.
    assert [record.args for record in captured.records if record.levelname == "WARNING"] == [("never", "other")]


@pytest.mark.integration
def test_a_harness_that_cannot_run_in_a_task_container_is_refused(dispatcher_stack, tmp_path: Path) -> None:
    live = LiveObjects(runtime=ProviderRuntime(), harness=HarnessFacts(get_adapter("native")))
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=live))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "model": "active"}
            response = await client.post(ROUTE, headers=AUTH, json=body)
            assert response.status == 400 and "cannot run in a task's container" in await response.text()

    asyncio.run(run())
