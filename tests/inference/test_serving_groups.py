"""Serving runtimes with one engine group for each model."""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.control.workers import serving as serving_module
from reef.control.workers.serving import ServingWorker
from reef.core.artifact_selection import ArtifactSelection
from reef.core.http.remote import ENGINE_GROUP_NAME
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    SERVING_KIND,
    SERVING_QUEUE,
    WITHDRAWAL,
    ServedBesideArtifact,
    ServeRequest,
)
from reef.execution.workers import ItemFailedError
from reef.inference.contracts import ArtifactServingConfigurer, InferenceHandler
from reef.inference.engine_groups import (
    AdapterGroupsRuntime,
    EngineGroupLauncher,
    EngineGroupsRuntime,
    engine_group_model,
    engine_group_name,
)
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime
from reef.inference.types import InferenceOwnerLostError, full_weight_name
from reef.protocol.base import ReefError
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import RunningEngines
from tests.support.serving import Engines, serve_payload, take_inference_owner
from tests.support.serving_runtimes import (
    Handler,
    PartialFullWeightEngines,
    full,
    opened,
    published_snapshot,
    saved_adapter,
    saved_full_weights,
)

GROUPS_URL = "http://components.example"


class GroupEngines(RunningEngines):
    """The engines of the engine group at ``url``, which a test observes.

    ``backend`` is a ``PartialFullWeightEngines``, so a test can make a load fail.
    """

    def __init__(self, url: str) -> None:
        super().__init__(PartialFullWeightEngines())
        self.url = url

    @property
    def base_url(self) -> str:
        return self.url


class GroupLauncher(EngineGroupLauncher):
    """Engine groups of ``test-model`` at ``GROUPS_URL/groups/<name>``, of which ``capacity`` run at once.

    ``engines`` maps the name of each group that started to its engines, and ``stopped`` lists the names of the
    groups that stopped, in order. ``stops_of_all`` counts the calls of ``stop_all``. ``refuse_start`` makes a start
    raise before it reaches an engine, and ``fail_loads`` makes every load of a group that starts later fail. ``fail_stops``
    makes a stop raise before it reaches the engines.
    """

    def __init__(self, capacity: int = 2) -> None:
        self._capacity = capacity
        self.engines: dict[str, GroupEngines] = {}
        self.stopped: list[str] = []
        self.stops_of_all = 0
        self.owner_sequence: int | None = None
        self.refuse_start = False
        self.fail_loads = False
        self.fail_stops = False
        self.handlers: dict[str, Handler] = {}

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def model_path(self) -> str:
        return "test-model"

    @property
    def inference_timeout_s(self) -> float:
        return 300.0

    @property
    def base_url(self) -> str:
        return GROUPS_URL

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handlers.setdefault(GROUPS_URL, Handler())

    def handler_for(self, url: str) -> InferenceHandler | None:
        if not url.startswith(f"{GROUPS_URL}/groups/"):
            return None
        return self.handlers.setdefault(url, Handler())

    def set_owner_sequence(self, sequence: int) -> None:
        self.owner_sequence = sequence

    def stop_all(self) -> None:
        self.stops_of_all += 1

    def start_group(self, name: str, model: str) -> FullWeightServingRuntime:
        if self.refuse_start:
            raise ReefError("no GPUs are free")
        url = f"{GROUPS_URL}/groups/{name}"
        self.engines[name] = GroupEngines(url)
        self.engines[name].backend.fail_load = self.fail_loads
        group = FullWeightServingRuntime(self.engines[name], self.handler_for(url), model_path=model)
        group.open()
        return group

    def stop_group(self, name: str, group: FullWeightServingRuntime) -> None:
        if self.fail_stops:
            raise OSError("the component does not answer")
        self.stopped.append(name)
        group.shutdown()


def checkpoints(path: Path) -> list[Artifact]:
    """The saved full-weight snapshots ``a``, ``b`` and ``c``."""
    return [published_snapshot(saved_full_weights(path / name), name) for name in "abc"]


def group_route(name: str, artifact_id: str, version: str) -> ServedArtifact:
    return ServedArtifact(artifact_id, f"{GROUPS_URL}/groups/{name}", full_weight_name("test-model", version))


def test_an_engine_group_name_carries_the_model_of_its_engines():
    for model in ("toy", "Qwen/Qwen3-8B", "/models/qwen 3", "a" * 150):
        name = engine_group_name("adapter", 12, model)
        # The name is one URL path segment that the component accepts.
        assert ENGINE_GROUP_NAME.fullmatch(name) and engine_group_model(name) == model
    for name in ("default", "full-1", "full-x-dG95", "other-1-dG95", "full-1-!!", "full-01-dG95"):
        assert engine_group_model(name) is None
    for kind, number in (("shared", 1), ("full", 0), ("full", True)):
        with pytest.raises(ValueError, match="kind full or adapter and a positive number"):
            engine_group_name(kind, number, "toy")
    with pytest.raises(ValueError, match="too long"):
        engine_group_name("full", 1, "m" * 200)


def test_engine_groups_start_each_checkpoint_on_engines_of_its_scenarios_model(tmp_path):
    launcher = GroupLauncher()
    serving = EngineGroupsRuntime(launcher)
    a, b, _ = checkpoints(tmp_path)
    serving.set_owner_sequence(7)
    serving.open()
    assert serving.serves_scenario_models
    serving.set_scenario_model("code", "org/coder")
    loaded_a = serving.activate_checkpoint(a, scenario="math")
    loaded_b = serving.activate_checkpoint(b, scenario="code")
    coder = engine_group_name("full", 2, "org/coder")
    # The group's name carries its model, and the route names the load of that model.
    assert list(serving.groups) == [full(1), coder]
    assert serving.groups[coder].model_path == "org/coder"
    assert serving.served_artifact("b", "code") == ServedArtifact(
        "b", f"{GROUPS_URL}/groups/{coder}", full_weight_name("org/coder", loaded_b)
    )
    assert serving.served_artifact("a", "math") == group_route(full(1), "a", loaded_a)
    # A scenario without a checkpoint answers with its model's name.
    serving.set_scenario_model("chat", "org/chat")
    assert serving.served_model_name("chat") == "org/chat" and serving.served_model_name("idle") == "test-model"
    # A scenario that names no model any more uses the deployment's model again for its next group.
    serving.set_scenario_model("chat", None)
    assert serving.model_of("chat") == "test-model"
    serving.shutdown()


def test_engine_groups_serve_each_scenario_in_groups_of_its_own(tmp_path):
    launcher = GroupLauncher()
    serving = EngineGroupsRuntime(launcher)
    a, b, c = checkpoints(tmp_path)
    # A process that opens nothing finds a handler for each group's URL. Building the runtime touched no engine.
    assert serving.handler_for(f"{GROUPS_URL}/groups/{full(1)}") is not None
    assert serving.handler_for(f"http://other.example/groups/{full(1)}") is None
    assert (serving.served_artifact_capacity, serving.serving_slots) == (2, 1)
    assert serving.binds_per_scenario and serving.shared_by_training_scenarios and not serving.serves_any_artifact
    with pytest.raises(ReefError, match="not open"):
        serving.activate_checkpoint(a, scenario="math")
    serving.set_owner_sequence(7)
    serving.open()
    assert (launcher.stops_of_all, launcher.owner_sequence, launcher.engines) == (1, 7, {})
    with pytest.raises(ReefError, match="names its scenario"):
        serving.activate_checkpoint(a)

    # Two scenarios serve their checkpoints in two groups, each on its own engines.
    loaded_a = serving.activate_checkpoint(a, scenario="math")
    loaded_b = serving.activate_checkpoint(b, scenario="code")
    route_a, route_b = group_route(full(1), "a", loaded_a), group_route(full(2), "b", loaded_b)
    assert serving.served_artifact("a", "math") == route_a and serving.served_artifact("b", "code") == route_b
    assert serving.served_artifact("a", "code") is None
    assert (
        serving.served_model_name("math") == route_a.model_name and serving.served_model_name("other") == "test-model"
    )
    assert launcher.engines[full(1)].backend.generate() == (a.local_path, a.local_path)
    assert launcher.engines[full(2)].backend.generate() == (b.local_path, b.local_path)
    # The GPUs hold two groups, so a third checkpoint gets none, and no group changes.
    with pytest.raises(
        ReefError, match=r"each of the 2 engine groups .* artifact 'c' of scenario 'math' has no group"
    ):
        serving.serve_artifact(c, scenario="math", serving_config={})
    assert list(launcher.engines) == [full(1), full(2)] and launcher.stopped == []

    # A new checkpoint of a scenario loads into its group in place; selecting it again loads nothing.
    loaded_c = serving.activate_checkpoint(c, scenario="math")
    loads = len(launcher.engines[full(1)].backend.loads())
    assert serving.activate_checkpoint(c, scenario="math") == loaded_c
    assert len(launcher.engines[full(1)].backend.loads()) == loads and list(launcher.engines) == [full(1), full(2)]
    route_c = group_route(full(1), "c", loaded_c)
    assert serving.served_artifact("c", "math") == route_c and serving.served_artifact("a", "math") is None
    # Only the route of a group's last verified load releases the group: the route of the replaced load does nothing.
    serving.stop_serving(route_a)
    assert serving.idle == {} and serving.served_artifact("c", "math") == route_c

    # A released group is idle: the active checkpoint of its scenario is gone, and its engines run paused.
    released = launcher.engines[full(2)].backend
    serving.stop_serving(route_b)
    assert list(serving.idle) == [full(2)] and serving.served_model_name("code") == "test-model"
    with pytest.raises(RuntimeError, match="paused"):
        released.generate()
    # The next checkpoint of the model loads into the idle group, under a new load ID and without an engine start.
    route_beside = serving.serve_artifact(b, scenario="math", serving_config={})
    assert route_beside is not None and route_beside.url == route_b.url
    assert route_beside.model_name != route_b.model_name and released.generate() == (b.local_path, b.local_path)
    assert serving.idle == {} and launcher.stopped == [] and list(launcher.engines) == [full(1), full(2)]
    assert serving.served_model_name("math") == route_c.model_name


def test_engine_groups_give_the_next_artifact_only_to_the_group_that_loads_it(tmp_path, monkeypatch):
    applied: list[tuple[str, str]] = []

    class ConfigurableGroup(FullWeightServingRuntime, ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            applied.append((self.base_url.rsplit("/", 1)[1], artifact.artifact_id))

        def apply_serving_config(self, scenario, override):
            raise AssertionError("a group that takes the artifact gets no call without it")

    class ConfigurableLauncher(GroupLauncher):
        group_type: type[FullWeightServingRuntime] = ConfigurableGroup

        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            return opened(self.group_type(GroupEngines(url), self.handler_for(url), model_path=model))

    launcher = ConfigurableLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, c = checkpoints(tmp_path)
    # No group runs yet, so the one that starts for the activation gets the override.
    serving.apply_artifact_serving_config("math", a, {"target": 1})
    assert applied == []
    serving.activate_checkpoint(a, scenario="math")
    serving.serve_artifact(b, scenario="math", serving_config={})
    assert applied == [(full(1), "a"), (full(2), "b")]
    applied.clear()
    # ``c`` loads in place of the active checkpoint. ``b`` has a group already, so the group of ``a`` gets no call.
    for artifact in (a, c, b):
        serving.apply_artifact_serving_config("math", artifact, {"target": 1})
    assert applied == [(full(1), "a"), (full(1), "c"), (full(2), "b")]
    serving.apply_artifact_serving_config("code", a, {"target": 1})
    assert len(applied) == 3
    # A checkpoint that serves beside the active one already gets the new override with its own artifact.
    serving.serve_artifact(b, scenario="math", serving_config={"target": 2})
    assert applied[3:] == [(full(2), "b")]
    serving.shutdown()

    # A group that takes no artifact gets the call without one.
    plain: list[tuple[str, dict]] = []
    launcher.group_type = FullWeightServingRuntime
    other = opened(EngineGroupsRuntime(launcher))
    other.activate_checkpoint(a, scenario="math")
    monkeypatch.setattr(
        other.groups[full(1)], "apply_serving_config", lambda scenario, override: plain.append((scenario, override))
    )
    other.apply_artifact_serving_config("math", b, {"target": 1})
    other.serve_artifact(b, scenario="math", serving_config={"target": 2})
    assert plain == [("math", {"target": 1}), ("math", {"target": 2})]
    other.shutdown()


@settings(max_examples=12, deadline=None)
@given(takes_artifact=st.lists(st.booleans(), min_size=1, max_size=3), data=st.data())
@example(takes_artifact=[True, True], data=None)
def test_a_checkpoint_that_serves_beside_gets_an_override_with_its_own_artifact(takes_artifact, data):
    calls: list[tuple[str, str | None]] = []

    class PlainGroup(FullWeightServingRuntime):
        def apply_serving_config(self, scenario, override):
            calls.append((self.base_url.rsplit("/", 1)[1], None))

    class ConfigurableGroup(PlainGroup, ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            calls.append((self.base_url.rsplit("/", 1)[1], artifact.artifact_id))

    class MixedLauncher(GroupLauncher):
        def start_group(self, name, model):
            group_type = ConfigurableGroup if takes_artifact[int(name.split("-")[1]) - 1] else PlainGroup
            url = f"{GROUPS_URL}/groups/{name}"
            return opened(group_type(GroupEngines(url), self.handler_for(url), model_path=model))

    target = 1 if data is None else data.draw(st.integers(0, len(takes_artifact) - 1))
    serving = opened(EngineGroupsRuntime(MixedLauncher(capacity=len(takes_artifact))))
    with TemporaryDirectory() as directory:
        served = checkpoints(Path(directory))[: len(takes_artifact)]
        try:
            serving.activate_checkpoint(served[0], scenario="math")
            for artifact in served[1:]:
                serving.serve_artifact(artifact, scenario="math", serving_config={})
            calls.clear()
            serving.serve_artifact(served[target], scenario="math", serving_config={"target": 1})
        finally:
            serving.shutdown()
    # A group that takes the artifact gets only its own one, and every other group keeps the plain call.
    expected: list[tuple[str, str | None]] = []
    for index, takes in enumerate(takes_artifact):
        if not takes:
            expected.append((full(index + 1), None))
        elif index == target:
            expected.append((full(index + 1), served[index].artifact_id))
    assert calls == expected


@settings(max_examples=12, deadline=None)
@given(target=st.integers(0, 200), limit=st.integers(0, 200), beside=st.booleans(), adapters=st.booleans())
@example(target=96, limit=64, beside=False, adapters=False)
@example(target=96, limit=64, beside=False, adapters=True)
@example(target=64, limit=64, beside=True, adapters=False)
def test_a_group_that_starts_for_an_artifact_checks_the_override_before_it_loads(target, limit, beside, adapters):
    events: list[tuple[str, str]] = []

    class LimitedGroup(ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            if override["target"] > limit:
                raise ValueError(f"target must be at most {limit}")
            events.append(("config", artifact.artifact_id))

    class FullGroup(LimitedGroup, FullWeightServingRuntime):
        def activate_checkpoint(self, artifact, *, scenario=None):
            events.append(("load", artifact.artifact_id))
            return super().activate_checkpoint(artifact, scenario=scenario)

    class AdapterGroup(LimitedGroup, AdapterServingRuntime):
        def activate_checkpoint(self, artifact, *, scenario=None):
            events.append(("load", artifact.artifact_id))
            return super().activate_checkpoint(artifact, scenario=scenario)

    class LimitedLauncher(GroupLauncher):
        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            if adapters:
                return opened(
                    AdapterGroup(
                        RunningEngines(Engines()), self.handler_for(url), model_path=model, adapter_capacity=1
                    )
                )
            return opened(FullGroup(GroupEngines(url), self.handler_for(url), model_path=model))

    override = {"target": target}
    serving = opened((AdapterGroupsRuntime if adapters else EngineGroupsRuntime)(LimitedLauncher()))

    def start(artifact: Artifact) -> None:
        # Adapter groups deploy no artifact beside the active one.
        if beside and not adapters:
            serving.serve_artifact(artifact, scenario="math", serving_config=override)
        else:
            serving.apply_artifact_serving_config("math", artifact, override)
            serving.activate_checkpoint(artifact, scenario="math")

    with TemporaryDirectory() as directory:
        save = saved_adapter if adapters else saved_full_weights
        artifact = published_snapshot(save(Path(directory) / "a"), "a")
        try:
            if target > limit:
                with pytest.raises(ValueError, match="at most"):
                    start(artifact)
                assert events == [] and serving.served_artifact("a", "math") is None
            else:
                start(artifact)
                assert events == [("config", "a"), ("load", "a")]
                assert serving.served_artifact("a", "math") is not None
        finally:
            serving.shutdown()


@settings(max_examples=12, deadline=None)
@given(adapters=st.booleans(), failed_stops=st.integers(0, 2))
@example(adapters=True, failed_stops=0)
@example(adapters=True, failed_stops=1)
@example(adapters=False, failed_stops=1)
def test_a_new_group_that_refuses_its_override_gives_its_gpus_back(adapters, failed_stops):
    stops: list[str] = []

    class RefusingGroup(ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            if override["refused"]:
                raise ValueError("refused")

    class FullGroup(RefusingGroup, FullWeightServingRuntime):
        pass

    class AdapterGroup(RefusingGroup, AdapterServingRuntime):
        pass

    class OneGroupLauncher(GroupLauncher):
        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            handler = self.handler_for(url)
            if adapters:
                return opened(AdapterGroup(RunningEngines(Engines()), handler, model_path=model, adapter_capacity=1))
            return opened(FullGroup(GroupEngines(url), handler, model_path=model))

        def stop_group(self, name, group):
            stops.append(name)
            if len(stops) <= failed_stops:
                raise ReefError("the component did not answer")
            group.shutdown()

    serving = opened((AdapterGroupsRuntime if adapters else EngineGroupsRuntime)(OneGroupLauncher(capacity=1)))
    serving.set_scenario_model("code", "other-model")
    with TemporaryDirectory() as directory:
        save = saved_adapter if adapters else saved_full_weights
        artifact = published_snapshot(save(Path(directory) / "a"), "a")
        try:
            serving.apply_artifact_serving_config("math", artifact, {"refused": True})
            with pytest.raises(ValueError, match="refused"):
                serving.activate_checkpoint(artifact, scenario="math")
            # The refused start stopped the group once. Each later start stops it again until a stop succeeds.
            for _ in range(failed_stops - 1):
                with pytest.raises(ReefError, match="did not stop"):
                    serving.activate_checkpoint(artifact, scenario="code")
            serving.activate_checkpoint(artifact, scenario="code")
            assert serving.served_artifact("a", "code") is not None
            assert len(stops) == failed_stops + 1 and len(set(stops)) == 1
            assert len(serving.named_groups()) == 1
        finally:
            serving.shutdown()


STARTUPS = st.tuples(
    st.permutations("abc"), st.integers(0, 2), st.sampled_from(["", "config", "load"]), st.integers(0, 1)
)


@settings(max_examples=30, deadline=None)
@given(slots=st.sampled_from([1, 3]), startups=st.lists(STARTUPS, min_size=2, max_size=6))
@example(slots=1, startups=[("abc", 0, "", 0), ("bca", 1, "load", 0)])
@example(slots=3, startups=[("abc", 0, "", 0), ("bca", 1, "config", 0)])
@example(slots=1, startups=[("abc", 0, "", 0), ("bac", 1, "", 0), ("cab", 2, "load", 1), ("cba", 0, "", 0)])
def test_every_published_route_still_serves_after_a_startup_that_fails_beside_the_active_artifact(slots, startups):
    refused: dict[str, str] = {}

    class RefusingGroups(EngineGroupsRuntime):
        serving_slots = slots

        def serve_artifact(self, artifact, *, scenario, serving_config):
            if refused.get(artifact.artifact_id) == "config":
                raise ValueError("refused")
            served = super().serve_artifact(artifact, scenario=scenario, serving_config=serving_config)
            if refused.get(artifact.artifact_id) == "load":
                raise ReefError("the engines did not start")
            return served

    # Room for what one startup replaces and for what it starts.
    serving = opened(RefusingGroups(GroupLauncher(capacity=6)))
    worker = ServingWorker(Mock(runtime=serving), Mock(), Mock(), worker_id="inference")
    published: dict[str, ServedArtifact] = {}
    worker.routes.read_scenario.side_effect = lambda scenario: published
    item = SimpleNamespace(id="item", scenario="math", kind=SERVING_KIND, progress={})
    with TemporaryDirectory() as directory:
        saved = {artifact.artifact_id: artifact for artifact in checkpoints(Path(directory))}
        worker.repository = lambda scenario: Mock(select=lambda selection: saved[selection.components["weights"]])
        components = Mock(loaded_component="weights", component_artifact=lambda artifact, name: artifact)
        try:
            with patch.object(serving_module, "scenario_components", return_value=components):
                for order, count, failure, failing in startups:
                    active, beside = order[0], order[1 : 1 + count]
                    refused.clear()
                    if failure and failing < count:
                        refused[beside[failing]] = failure
                    request = ServeRequest(
                        active,
                        ArtifactSelection({"weights": active}),
                        (),
                        {
                            name: ServedBesideArtifact("weights", name, ArtifactSelection({"weights": name}))
                            for name in beside
                        },
                        {},
                    )
                    if refused:
                        with pytest.raises((ValueError, ReefError)):
                            worker.start_request(item, request, serving, lambda: None)
                    else:
                        published = dict(worker.start_request(item, request, serving, lambda: None).routes)
                        assert {route.artifact_id for route in published.values()} == {active, *beside}
                    for route in published.values():
                        assert serving.served_artifact(route.artifact_id, "math") == route
                    serving.release_unreferenced_artifacts(tuple(published.values()))
        finally:
            serving.shutdown()


@settings(max_examples=8, deadline=None)
@given(slots=st.sampled_from([1, 3]), sides=st.integers(0, 1), again=st.booleans())
@example(slots=1, sides=0, again=True)
def test_an_active_artifact_that_is_also_listed_beside_needs_no_engine_group_of_its_own(slots, sides, again):
    class Groups(EngineGroupsRuntime):
        serving_slots = slots

    # No room for more than one group for each artifact.
    serving = opened(Groups(GroupLauncher(capacity=1 + sides)))
    worker = ServingWorker(Mock(runtime=serving), Mock(), Mock(), worker_id="inference")
    published: dict[str, ServedArtifact] = {}
    worker.routes.read_scenario.side_effect = lambda scenario: published
    item = SimpleNamespace(id="item", scenario="math", kind=SERVING_KIND, progress={})
    with TemporaryDirectory() as directory:
        saved = {artifact.artifact_id: artifact for artifact in checkpoints(Path(directory))}
        worker.repository = lambda scenario: Mock(select=lambda selection: saved[selection.components["weights"]])
        components = Mock(loaded_component="weights", component_artifact=lambda artifact, name: artifact)
        try:
            with patch.object(serving_module, "scenario_components", return_value=components):
                for active in "ab" + "b" * again:
                    names = (active, *"c"[:sides])
                    beside = {
                        name: ServedBesideArtifact("weights", name, ArtifactSelection({"weights": name}))
                        for name in names
                    }
                    request = ServeRequest(active, ArtifactSelection({"weights": active}), (), beside, {})
                    published = dict(worker.start_request(item, request, serving, lambda: None).routes)
                    assert set(published) == {"active", *names} and published[active] == published["active"]
                    for route in published.values():
                        assert serving.served_artifact(route.artifact_id, "math") == route
                    assert len(serving.bindings) == len(names)
        finally:
            serving.shutdown()


@settings(max_examples=16, deadline=None)
@given(
    newer=st.sampled_from(["request", "withdrawal"]),
    noticed=st.booleans(),
    replaces=st.booleans(),
)
@example(newer="request", noticed=True, replaces=True)
@example(newer="request", noticed=False, replaces=True)
@example(newer="withdrawal", noticed=True, replaces=True)
@example(newer="request", noticed=True, replaces=False)
def test_a_request_replaced_during_its_switch_publishes_only_when_the_old_route_ended(newer, noticed, replaces):
    """``noticed`` is whether the worker sees the newer request before it finishes the replaced one. ``replaces`` is
    whether the switch ends the old route: a checkpoint that serves beside the next one keeps it."""
    switched, seen = Event(), Event()

    class SwitchingGroups(EngineGroupsRuntime):
        def activate_checkpoint(self, artifact, *, scenario=None):
            version = super().activate_checkpoint(artifact, scenario=scenario)
            if artifact.artifact_id == "b":
                payload = WITHDRAWAL if newer == "withdrawal" else serve_payload("c")
                store.serving_requests.request("math", payload, control_lease_number=lease)
                switched.set()
                assert not noticed or seen.wait(5)
            return version

    def watch(item, lease_lost, stop, done):
        while not done.wait(0.001):
            if noticed and switched.is_set():
                stop.set()
                seen.set()
                return

    serving = opened(SwitchingGroups(GroupLauncher(capacity=3)))
    with TemporaryDirectory() as directory, closing(memory_coordination()) as store:
        lease = store.control_lease.acquire("control").number
        worker = ServingWorker(Mock(runtime=serving), Mock(), store, worker_id="inference")
        worker.owner = Mock(lease_lost=Event(), item=take_inference_owner(store.work_queue, "inference"))
        worker.owner.lifecycle.runtime = serving
        worker.watch_replaced = watch
        saved = {artifact.artifact_id: artifact for artifact in checkpoints(Path(directory))}
        worker.repository = lambda scenario: Mock(select=lambda selection: saved[selection.components["weights"]])
        components = Mock(loaded_component="weights", component_artifact=lambda artifact, name: artifact)

        def serve(artifact_id, beside=()):
            store.serving_requests.request(
                "math", serve_payload(artifact_id, beside=beside), control_lease_number=lease
            )
            item = store.work_queue.take(SERVING_QUEUE, "inference", [SERVING_KIND])
            worker.finish_item(item, worker.run_item(item, Event()))

        try:
            with patch.object(serving_module, "scenario_components", return_value=components):
                serve("a")
                before = store.served_models.read_scenario("math")
                if noticed and (newer == "withdrawal" or not replaces):
                    # Nothing ended that a route still names, so the work ends as replaced.
                    with pytest.raises(ItemFailedError, match="newer serving request"):
                        serve("b", beside=() if replaces else ("a",))
                else:
                    serve("b", beside=() if replaces else ("a",))
            routes = store.served_models.read_scenario("math")
            if newer == "withdrawal":
                assert routes == {}
            elif replaces:
                assert routes["active"].artifact_id == "b"
            else:
                assert routes == before
            # The newer request has not run, and may fail. Every route serves until then.
            for route in routes.values():
                assert serving.served_artifact(route.artifact_id, "math") == route
        finally:
            serving.shutdown()


def test_a_failed_startup_leaves_the_next_activation_in_the_group_of_the_active_checkpoint(tmp_path):
    serving = opened(EngineGroupsRuntime(GroupLauncher()))
    a, b, c = checkpoints(tmp_path)
    try:
        serving.activate_checkpoint(a, scenario="math")
        beside = serving.serve_artifact(b, scenario="math", serving_config={})
        serving.set_scenario_model("math", None)
        kept = serving.serve_artifact(a, scenario="math", serving_config={})
        with pytest.raises(ReefError, match="has no group"):
            serving.activate_checkpoint(c, scenario="math")
        assert serving.served_artifact("a", "math") == kept
        # The next startup does not keep ``a``, so the full GPUs have room for ``c`` in its group.
        serving.set_scenario_model("math", None)
        serving.activate_checkpoint(c, scenario="math")
        assert serving.served_artifact("c", "math").url == kept.url
        assert serving.served_artifact("b", "math") == beside
    finally:
        serving.shutdown()


def test_an_idle_group_stops_only_when_a_group_of_another_model_needs_its_gpus(tmp_path):
    launcher = GroupLauncher(capacity=3)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, c = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    for artifact in (a, b):
        serving.serve_artifact(artifact, scenario="math", serving_config={})
    serving.release_unreferenced_artifacts([])
    assert list(serving.idle) == [full(1), full(2)] and serving.groups == {}
    # The GPUs have room for a third group, so both idle groups stay.
    serving.activate_checkpoint(a, scenario="code")
    assert launcher.stopped == [] and list(serving.groups) == [engine_group_name("full", 3, "org/coder")]
    # Then the group that is idle for the longest time stops for the next one of the other model.
    serving.serve_artifact(b, scenario="code", serving_config={})
    assert launcher.stopped == [full(1)] and list(serving.idle) == [full(2)]
    # The last idle group serves its model again, and a further checkpoint has no group.
    serving.activate_checkpoint(c, scenario="math")
    assert launcher.stopped == [full(1)] and serving.idle == {} and serving.active["math"] == full(2)
    with pytest.raises(ReefError, match="each of the 3 engine groups"):
        serving.serve_artifact(a, scenario="math", serving_config={})


def test_a_group_that_did_not_stop_keeps_its_gpus_until_a_later_stop_succeeds(tmp_path):
    launcher = GroupLauncher(capacity=1)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    serving.stop_serving(group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math")))
    launcher.fail_stops = True
    for _ in range(2):
        with pytest.raises(ReefError, match="did not stop"):
            serving.activate_checkpoint(b, scenario="code")
    # The group serves no checkpoint again, also not one of its own model.
    with pytest.raises(ReefError, match="did not stop"):
        serving.activate_checkpoint(a, scenario="math")
    assert list(serving.retiring) == [full(1)] and serving.idle == {} and list(launcher.engines) == [full(1)]
    launcher.fail_stops = False
    serving.activate_checkpoint(b, scenario="code")
    assert launcher.stopped == [full(1)] and serving.retiring == {}
    assert list(serving.groups) == [engine_group_name("full", 2, "org/coder")]


def test_a_stop_that_finds_another_owner_raises_and_keeps_the_group(tmp_path, monkeypatch):
    launcher = GroupLauncher(capacity=1)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    serving.stop_serving(group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math")))

    def superseded(name, group):
        raise InferenceOwnerLostError("another owner took the engines")

    monkeypatch.setattr(launcher, "stop_group", superseded)
    # The serving worker must see the loss to stop serving, so no other error replaces it.
    with pytest.raises(InferenceOwnerLostError):
        serving.activate_checkpoint(b, scenario="code")
    assert list(serving.retiring) == [full(1)] and serving.idle == {}


def test_a_release_that_finds_another_owner_raises_also_when_no_stop_reaches_the_engines(tmp_path, monkeypatch):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, _, _ = checkpoints(tmp_path)
    route = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    launcher.fail_stops = True

    def superseded():
        raise InferenceOwnerLostError("another owner took the engines")

    monkeypatch.setattr(launcher.engines[full(1)].backend, "pause", superseded)
    with pytest.raises(InferenceOwnerLostError):
        serving.stop_serving(route)
    assert list(serving.retiring) == [full(1)] and serving.idle == {} and serving.bindings == {}


def test_a_release_that_reaches_no_engines_raises_and_blocks_no_other_group(tmp_path, monkeypatch):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    route = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    launcher.fail_stops = True

    def unreachable():
        raise OSError("the component does not answer")

    monkeypatch.setattr(launcher.engines[full(1)].backend, "pause", unreachable)
    with pytest.raises(ReefError, match="neither paused nor stopped"):
        serving.release_unreferenced_artifacts(())
    # The next round of the worker goes on, and the other GPUs serve.
    serving.release_unreferenced_artifacts(())
    serving.activate_checkpoint(b, scenario="code")
    assert list(serving.retiring) == [full(1)] and list(serving.groups) == [full(2)]
    # A stop of the route that may still answer gives no success before the group stopped.
    with pytest.raises(ReefError, match="may still answer"):
        serving.stop_serving(route)
    launcher.fail_stops = False
    serving.stop_serving(route)
    assert not serving.retiring and not serving.unconfirmed and launcher.stopped == [full(1)]
    serving.stop_serving(route)


class FailedStartLauncher(GroupLauncher):
    """A launcher with ``failed_starts`` groups whose start and stop failed. A cleanup stops them all, and
    ``cleanups`` counts the cleanups."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self.failed_starts = 1
        self.cleanups = 0

    @property
    def unstarted_group_count(self) -> int:
        return self.failed_starts

    def stop_unstarted(self) -> None:
        self.cleanups += 1
        self.failed_starts = 0


@pytest.mark.parametrize(
    ("capacity", "released", "cleanups", "stopped"),
    [
        pytest.param(3, True, 0, [], id="free-gpus"),
        pytest.param(2, True, 0, [full(1)], id="an-idle-group-stops"),
        pytest.param(2, False, 1, [], id="no-idle-group"),
    ],
)
def test_a_load_waits_for_the_cleanup_of_a_failed_start_only_when_nothing_else_frees_gpus(
    tmp_path, capacity, released, cleanups, stopped
):
    launcher = FailedStartLauncher(capacity)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    route = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    if released:
        serving.stop_serving(route)
    serving.activate_checkpoint(b, scenario="code")
    assert (launcher.cleanups, launcher.stopped) == (cleanups, stopped)


def test_a_group_that_fails_its_release_or_its_next_load_stops(tmp_path, monkeypatch):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    route_a = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    serving.stop_serving(route_a)
    launcher.engines[full(1)].backend.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.activate_checkpoint(b, scenario="math")
    assert launcher.stopped == [full(1)] and serving.named_groups() == () and serving.active == {}
    # The retry starts new engines.
    route_b = group_route(full(2), "b", serving.activate_checkpoint(b, scenario="math"))

    def refused_pause():
        raise RuntimeError("the engines did not pause")

    monkeypatch.setattr(launcher.engines[full(2)].backend, "pause", refused_pause)
    serving.stop_serving(route_b)
    assert launcher.stopped == [full(1), full(2)] and serving.named_groups() == () and serving.bindings == {}


def test_a_load_that_fails_in_a_new_group_stops_the_group_and_binds_nothing(tmp_path):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    launcher.refuse_start = True
    with pytest.raises(ReefError, match="no GPUs are free"):
        serving.activate_checkpoint(a, scenario="math")
    assert serving.groups == {} and serving.active == {}
    launcher.refuse_start = False
    serving.activate_checkpoint(a, scenario="math")
    active = serving.active["math"]
    # Each start takes a new name, also one that failed.
    assert active == full(2)
    launcher.fail_loads = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.serve_artifact(b, scenario="math", serving_config={})
    # The failed group stopped, and the active checkpoint keeps its group.
    assert launcher.stopped == [full(3)] and list(serving.groups) == [active]
    assert serving.served_artifact("b", "math") is None and serving.served_artifact("a", "math") is not None


def test_an_in_place_load_that_fails_keeps_the_last_verified_route_as_the_group_s_binding(tmp_path):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    route_a = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    launcher.engines[full(1)].backend.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.activate_checkpoint(b, scenario="math")
    # The group must restore a, so it gives no route, and a stays its active checkpoint and recovery target.
    assert serving.served_artifact("a", "math") is None and serving.served_artifact("b", "math") is None
    assert serving.bindings[full(1)].route == route_a and serving.active == {"math": full(1)}
    serving.stop_serving(route_a)
    assert list(serving.idle) == [full(1)] and serving.active == {}


def test_engine_groups_release_only_the_groups_that_no_retained_route_uses(tmp_path):
    launcher = GroupLauncher(capacity=3)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, c = checkpoints(tmp_path)
    route_a = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    route_b = serving.serve_artifact(b, scenario="math", serving_config={})
    route_c = group_route(full(3), "c", serving.activate_checkpoint(c, scenario="code"))
    assert route_b is not None
    # A route uses a group through its URL and model name, whatever artifact it names.
    serving.release_unreferenced_artifacts([ServedArtifact("alias", route_a.url, route_a.model_name), route_c])
    assert list(serving.idle) == [full(2)] and serving.served_artifact("b", "math") is None
    assert serving.served_artifact("a", "math") == route_a and serving.served_artifact("c", "code") == route_c


def test_a_shutdown_shuts_every_group_down_and_starts_no_group_after_it(tmp_path):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.activate_checkpoint(a, scenario="math")
    serving.stop_serving(group_route(full(2), "b", serving.activate_checkpoint(b, scenario="code")))
    serving.shutdown()
    serving.shutdown()
    # The groups shut down, also the idle one, and their engines keep running until the next owner stops them
    # (``stop_all``).
    assert launcher.stopped == [] and list(serving.idle) == [full(2)]
    assert all(group.stopping.is_set() for _, group in serving.named_groups())
    with pytest.raises(ReefError, match="shut down"):
        serving.activate_checkpoint(a, scenario="other")
    with pytest.raises(ReefError, match="shut down"):
        serving.open()


def test_shutdown_retries_only_groups_that_failed_to_close(tmp_path, monkeypatch):
    serving = opened(EngineGroupsRuntime(GroupLauncher()))
    a, b, _ = checkpoints(tmp_path)
    serving.activate_checkpoint(a, scenario="math")
    serving.activate_checkpoint(b, scenario="code")
    first, second = serving.groups.values()
    attempts = []

    def interrupted():
        attempts.append("first")
        if attempts.count("first") == 1:
            raise OSError("close interrupted")

    monkeypatch.setattr(first.engines, "close", interrupted)
    monkeypatch.setattr(second.engines, "close", lambda: attempts.append("second"))
    with pytest.raises(OSError, match="close interrupted"):
        serving.shutdown()
    assert attempts == ["first", "second"]
    serving.shutdown()
    assert attempts == ["first", "second", "first"]


def test_adapter_groups_stop_serving_frees_current_adapter_slot(tmp_path):
    engines = Engines()

    class OneAdapterGroupLauncher(EngineGroupLauncher):
        """Launches a single ``AdapterServingRuntime`` group with capacity 1."""

        capacity = 1
        model_path = "test-model"
        inference_timeout_s = 30.0
        base_url = GROUPS_URL
        inference_handler = Handler()

        def handler_for(self, url):
            return self.inference_handler

        def set_owner_sequence(self, sequence):
            return

        def stop_all(self):
            return

        def start_group(self, name, model):
            return opened(AdapterServingRuntime(RunningEngines(engines), self.inference_handler, adapter_capacity=1))

        def stop_group(self, name, group):
            group.shutdown()

    runtime = AdapterGroupsRuntime(OneAdapterGroupLauncher())
    runtime.open()
    try:
        runtime.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "old"), "old"), scenario="old")
        served = runtime.served_artifact("old", "old")
        assert served is not None
        runtime.stop_serving(served)
        assert runtime.served_artifact("old", "old") is None
        assert runtime.adapter_residency_status()["test-model"]["resident"] == 0
        runtime.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "new"), "new"), scenario="new")
        assert runtime.served_artifact("new", "new") is not None
    finally:
        runtime.shutdown()


def test_adapter_groups_give_the_next_artifact_to_the_group_of_the_scenarios_model(tmp_path):
    applied: list[tuple[str, str, str]] = []

    class ConfigurableGroup(AdapterServingRuntime, ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            applied.append((self.model_path, scenario, artifact.artifact_id))

    class ConfigurableLauncher(GroupLauncher):
        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            return opened(
                ConfigurableGroup(
                    RunningEngines(Engines()), self.handler_for(url), model_path=model, adapter_capacity=1
                )
            )

    runtime = opened(AdapterGroupsRuntime(ConfigurableLauncher()))
    adapter = published_snapshot(saved_adapter(tmp_path / "adapter"), "adapter")
    runtime.activate_checkpoint(adapter, scenario="math")
    runtime.apply_artifact_serving_config("math", adapter, {"target": 1})
    runtime.set_scenario_model("code", "org/coder")
    runtime.apply_artifact_serving_config("code", adapter, {"target": 1})
    assert applied == [("test-model", "math", "adapter")]
    # The group that starts for the activation gets the override before it loads.
    runtime.activate_checkpoint(adapter, scenario="code")
    assert applied[1:] == [("org/coder", "code", "adapter")]
    runtime.apply_artifact_serving_config("code", adapter, {"target": 1})
    assert applied[2:] == [("org/coder", "code", "adapter")]
    runtime.shutdown()


def test_adapter_groups_runtime_forwards_dropped_scenarios(tmp_path):
    class MultiModelAdapterGroupLauncher(EngineGroupLauncher):
        capacity = 2
        model_path = "model-a"
        inference_timeout_s = 30.0
        base_url = GROUPS_URL
        inference_handler = Handler()

        def __init__(self) -> None:
            self.engines_by_model: dict[str, Engines] = {}

        def handler_for(self, url):
            return self.inference_handler

        def set_owner_sequence(self, sequence):
            return

        def stop_all(self):
            return

        def start_group(self, name, model):
            group_engines = Engines()
            self.engines_by_model[model] = group_engines
            return opened(
                AdapterServingRuntime(RunningEngines(group_engines), self.inference_handler, adapter_capacity=2)
            )

        def stop_group(self, name, group):
            group.shutdown()

    launcher = MultiModelAdapterGroupLauncher()
    runtime = AdapterGroupsRuntime(launcher)
    runtime.open()
    try:
        runtime.set_scenario_model("alpha", "model-a")
        runtime.set_scenario_model("beta", "model-b")
        alpha_dir = saved_adapter(tmp_path / "alpha")
        beta_dir = saved_adapter(tmp_path / "beta")
        runtime.activate_checkpoint(published_snapshot(alpha_dir, "alpha-1"), scenario="alpha")
        runtime.activate_checkpoint(published_snapshot(beta_dir, "beta-1"), scenario="beta")
        shutil.rmtree(alpha_dir)
        shutil.rmtree(beta_dir)
        launcher.engines_by_model["model-a"].dead = 1
        launcher.engines_by_model["model-b"].dead = 1
        runtime.group_of("alpha").recover_engines()
        runtime.group_of("beta").recover_engines()
        assert runtime.dropped_scenarios() == {"alpha": 1, "beta": 1}

        runtime.acknowledge_dropped_scenarios({"alpha": 0, "beta": 1})
        assert runtime.dropped_scenarios() == {"alpha": 1}
        runtime.acknowledge_dropped_scenarios({"alpha": 1})
        assert runtime.dropped_scenarios() == {}
    finally:
        runtime.shutdown()
