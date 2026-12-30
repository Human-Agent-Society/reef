"""A Slime driver's Ray session and its placement group, which Slime makes and splits."""

import sys
import threading
import types

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.execution.executor.placement import GpuBundles
from reef.train.slime_backend import resources
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments


@pytest.fixture
def ray_session(monkeypatch):
    """Ray's session and the GPU reservation, recorded in one ordered event list."""

    class Session:
        def __init__(self):
            self.events = []
            self.failure = None
            self.initialized = False
            self.options = None
            self.args = None
            # What Ray answers for the group after the removal request, in order. The last answer stays.
            self.answers = [{"state": "REMOVED"}]

        def event(self, name):
            self.events.append(name)
            if name == self.failure:
                raise RuntimeError(f"failed {name}")

    session = Session()

    def connect(**kwargs):
        session.initialized = True
        session.options = kwargs
        session.event("connect")

    def disconnect():
        session.initialized = False
        session.event("disconnect")

    def create_placement_groups(args):
        session.args = args
        session.event("reserve")
        # Slime's split of one group: the critic shares the actor's bundles, the engines take the ones after.
        actor = ("group", [0, 1], [0, 1])
        return {"actor": actor, "critic": actor if args.use_critic else None, "rollout": ("group", [], [])}

    def placement_group_table(group):
        assert group == "group" and session.initialized
        session.event("check")
        return session.answers.pop(0) if len(session.answers) > 1 else session.answers[0]

    placement = types.ModuleType("slime.ray.placement_group")
    placement.create_placement_groups = create_placement_groups  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "slime.ray.placement_group", placement)
    monkeypatch.setattr(resources.ray.util, "remove_placement_group", lambda group: session.event("release"))
    monkeypatch.setattr(resources.ray.util, "placement_group_table", placement_group_table)
    monkeypatch.setattr(resources.ray, "is_initialized", lambda: session.initialized)
    monkeypatch.setattr(resources.ray, "init", connect)
    monkeypatch.setattr(resources.ray, "shutdown", disconnect)
    monkeypatch.setattr(resources.ray, "nodes", list)
    return session


def component_resources(*, use_critic=False, place=True):
    args = SlimeArguments(
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        use_critic=use_critic,
    )
    return resources.SlimeDeploymentResources(
        args, ray_address="external", namespace="test", runtime_env={"env_vars": {"PYTHONPATH": "/repo"}}, place=place
    )


@pytest.mark.parametrize("use_critic", [False, True])
def test_the_driver_connects_once_reserves_slimes_placement_group_and_releases_it_before_disconnecting(
    ray_session, use_critic
):
    owned = component_resources(use_critic=use_critic)
    owned.start()
    # Slime makes and splits the job's placement group from its own arguments.
    assert ray_session.args is owned.args
    actor = GpuBundles("group", [0, 1], [0, 1])
    assert owned.placement_groups == {
        "actor": actor,
        "critic": actor if use_critic else None,
        "rollout": GpuBundles("group", [], []),
    }
    assert ray_session.options == {
        "address": "external",
        "namespace": "test",
        "runtime_env": {
            "env_vars": {"PYTHONPATH": "/repo", resources.DEPLOYMENT_ENV: owned._process_lease},
            "worker_process_setup_hook": "reef.execution.executor.process_guard.install",
        },
    }
    with pytest.raises(RuntimeError, match="only be started once"):
        owned.start()
    owned.close()
    owned.close()
    assert ray_session.events == ["connect", "reserve", "release", "check", "disconnect"]
    assert owned.placement_groups == {}


def test_closing_waits_until_ray_removed_the_placement_group(ray_session, monkeypatch):
    monkeypatch.setattr(resources, "REMOVAL_POLL_S", 0)
    ray_session.answers = [{"state": "CREATED"}, {"state": "CREATED"}, {"state": "REMOVED"}]
    owned = component_resources()
    owned.start()
    owned.close()
    assert ray_session.events == ["connect", "reserve", "release", "check", "check", "check", "disconnect"]


@pytest.mark.parametrize(
    ("answer", "failure", "error"),
    [
        ({"state": "CREATED"}, None, "last state: CREATED"),
        # Ray gives an empty answer for a group that it does not know.
        ({}, None, "last state: None"),
        ({"state": "UNKNOWN"}, None, "last state: UNKNOWN"),
        (None, None, "last state: None"),
        ("REMOVED", None, "last state: None"),
        ({"state": "REMOVED"}, "check", "failed check"),
    ],
)
def test_a_removal_that_ray_does_not_confirm_fails_after_the_rest_of_the_cleanup(
    ray_session, monkeypatch, answer, failure, error
):
    # The time for the removal is over after the first answer.
    clock = iter([0.0, resources.REMOVAL_TIMEOUT_S])
    monkeypatch.setattr(resources, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    ray_session.answers, ray_session.failure = [answer], failure
    owned = component_resources()
    owned.start()
    owned._nodes = ["node"]
    monkeypatch.setattr(owned, "_retire_processes", lambda: ray_session.event("retire-processes"))
    # The driver reports this error with RELEASE_FAILED_EXIT_STATUS, so no other driver starts.
    with pytest.raises(RuntimeError, match=error):
        owned.close()
    assert ray_session.events == ["connect", "reserve", "release", "check", "retire-processes", "disconnect"]


def test_a_ray_request_that_does_not_return_prevents_no_other_cleanup(ray_session, monkeypatch):
    asked, returned = threading.Event(), threading.Event()

    def hang(group):
        asked.set()
        returned.wait()

    monkeypatch.setattr(resources, "REMOVAL_TIMEOUT_S", 0)
    monkeypatch.setattr(resources.ray.util, "placement_group_table", hang)
    owned = component_resources()
    owned.start()
    owned._nodes = ["node"]
    monkeypatch.setattr(owned, "_retire_processes", lambda: ray_session.event("retire-processes"))
    try:
        with pytest.raises(RuntimeError, match="did not confirm the removal"):
            owned.close()
        assert ray_session.events == ["connect", "reserve", "release", "retire-processes", "disconnect"]
        # The request started and did not return, also after the cleanup.
        assert asked.wait(10)
    finally:
        requests = [thread for thread in threading.enumerate() if thread.name == "reef-placement-group-removal"]
        returned.set()
        # The thread calls what this test and its fixture replaced, so it must end before they restore it.
        for thread in requests:
            thread.join(10)
    assert [thread.is_alive() for thread in requests] == [False]


# SIGTERM raises SystemExit in the driver, for example while Slime waits for free GPUs.
@pytest.mark.parametrize("error", [SystemExit(15), RuntimeError("an actor on the reserved GPUs died")])
@pytest.mark.parametrize("moment", ["in Slime", "after Slime returned"])
def test_closing_disconnects_but_does_not_confirm_a_reservation_without_its_placement_group(
    ray_session, monkeypatch, error, moment
):
    class LostGroups(dict):
        def __getitem__(self, role):
            raise error

    def reserve(args):
        ray_session.event("reserve")
        if moment == "in Slime":
            raise error
        return LostGroups()

    monkeypatch.setattr(sys.modules["slime.ray.placement_group"], "create_placement_groups", reserve)
    owned = component_resources()
    with pytest.raises(type(error)):
        owned.start()
    owned._nodes = ["node"]
    monkeypatch.setattr(owned, "_retire_processes", lambda: ray_session.event("retire-processes"))
    # Ray removes the group some time after the session ends, and nothing tells when.
    with pytest.raises(RuntimeError, match="returned no placement group"):
        owned.close()
    assert ray_session.events == ["connect", "reserve", "retire-processes", "disconnect"]


@pytest.mark.parametrize("failure", ["connect", "list nodes"])
def test_an_error_before_the_reservation_leaves_nothing_to_confirm(ray_session, monkeypatch, failure):
    monkeypatch.setattr(resources.ray, "nodes", lambda: ray_session.event("list nodes"))
    ray_session.failure = failure
    owned = component_resources()
    with pytest.raises(RuntimeError, match=failure):
        owned.start()
    owned.close()
    assert "reserve" not in ray_session.events and ray_session.events[-1] == "disconnect"


def test_closing_neither_removes_nor_checks_the_placements_of_the_serving_session(ray_session, monkeypatch):
    owned = component_resources(place=False)
    owned.start()
    owned._nodes = ["node"]
    monkeypatch.setattr(owned, "_retire_processes", lambda: ray_session.event("retire-processes"))
    owned.adopt({"actor": GpuBundles("group", [0, 1], [0, 1]), "critic": None})
    owned.close()
    assert ray_session.events == ["connect", "retire-processes", "disconnect"]
    assert owned.placement_groups == {}


@pytest.mark.parametrize("failure", ["reserve", "release"])
def test_a_failed_reservation_or_release_still_disconnects_the_owned_session(ray_session, failure):
    ray_session.failure = failure
    owned = component_resources()
    with pytest.raises(RuntimeError, match=failure):
        owned.start()
        owned.close()
    if failure == "reserve":
        # Slime can fail after it made the placement group.
        with pytest.raises(RuntimeError, match="returned no placement group"):
            owned.close()
    owned.close()
    assert ray_session.events[-1] == "disconnect"
    assert ray_session.events.count("disconnect") == 1


def test_each_cleanup_runs_after_an_interrupted_one_and_no_error_is_lost(ray_session, monkeypatch, caplog):
    def fail(name, error):
        ray_session.event(name)
        raise error

    owned = component_resources()
    owned.start()
    owned._nodes = ["node"]
    # Ray's handler of SIGTERM raises SystemExit.
    monkeypatch.setattr(resources.ray.util, "remove_placement_group", lambda group: fail("release", SystemExit(15)))
    monkeypatch.setattr(owned, "_retire_processes", lambda: fail("retire-processes", RuntimeError("a node is lost")))
    monkeypatch.setattr(resources.ray, "shutdown", lambda: fail("disconnect", RuntimeError("the client is lost")))
    with pytest.raises(SystemExit):
        owned.close()
    assert ray_session.events == ["connect", "reserve", "release", "retire-processes", "disconnect"]
    assert "a node is lost" in caplog.text and "the client is lost" in caplog.text


def test_an_existing_client_session_is_not_disconnected(ray_session):
    ray_session.initialized = True
    owned = component_resources()
    with pytest.raises(RuntimeError, match="own Ray client session"):
        owned.start()
    owned.close()
    assert ray_session.events == []
    assert ray_session.initialized is True


@pytest.mark.parametrize("confirmed", [True, False])
def test_closing_retires_the_deployments_processes_before_disconnecting(ray_session, monkeypatch, confirmed):
    owned = component_resources()
    owned.start()
    owned._nodes = ["node"]

    def retire():
        ray_session.events.append("retire-processes")
        if not confirmed:
            raise RuntimeError("process cleanup unconfirmed")

    monkeypatch.setattr(owned, "_retire_processes", retire)
    if confirmed:
        owned.close()
    else:
        with pytest.raises(RuntimeError, match="unconfirmed"):
            owned.close()
    assert ray_session.events[-4:] == ["release", "check", "retire-processes", "disconnect"]
