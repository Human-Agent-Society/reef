"""Engine-global adapter residency shared by every scenario on one engine."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.core.weight_layout import WeightFiles
from reef.inference.engine_contracts import AdapterEngine
from reef.inference.residency import (
    AdapterCapacityExhaustedError,
    AdapterEvictionFailedError,
    AdapterResidencyError,
    AdapterResidencyManager,
    adapter_name,
)
from reef.inference.types import InferenceOwnerLostError

#: The adapter directory every test load names; the fake engine reads no files.
FILES = WeightFiles(Path("adapter"), "adapter")


class FakeEngine(AdapterEngine):
    """Records loads/unloads and can be told to fail either."""

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.files: list[WeightFiles] = []
        self.unloaded: list[str] = []
        self.fail_load: set[str] = set()
        self.fail_unload: set[str] = set()

    def load_adapter(self, name: str, files: WeightFiles) -> None:
        if name in self.fail_load:
            raise RuntimeError(f"engine refused {name}")
        self.loaded.append(name)
        self.files.append(files)

    def unload_adapter(self, name: str) -> None:
        if name in self.fail_unload:
            raise RuntimeError(f"engine keeps {name}")
        self.unloaded.append(name)

    @property
    def resident(self) -> set[str]:
        return set(self.loaded) - set(self.unloaded)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


def current(manager: AdapterResidencyManager, scenario: str) -> str | None:
    """The runtime load ID ``scenario`` serves, as the status block reports it."""
    block = manager.status()["scenarios"].get(scenario)
    if block is None or block["current"] is None:
        return None
    return block["current"]["runtime_load_id"]


def test_activation_loads_then_advances_the_scenario_current(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=4)
    name = manager.activate("a", "v1", engine, files=FILES)
    assert name == adapter_name("a", "v1")
    assert engine.loaded == [name] and engine.files == [FILES]
    assert current(manager, "a") == "v1" and manager.status()["protected"] == 1


def test_two_scenarios_with_the_same_revision_label_do_not_collide(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=4)
    a = manager.activate("a", "v1", engine, files=FILES)
    b = manager.activate("b", "v1", engine, files=FILES)
    assert a != b
    assert engine.resident == {a, b}
    scenarios = manager.status()["scenarios"]
    assert scenarios["a"]["current"]["adapter"] == a and scenarios["b"]["current"]["adapter"] == b


def test_load_failure_leaves_the_incumbent_active_and_no_phantom_slot(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "v1", engine, files=FILES)
    engine.fail_load.add(adapter_name("a", "v2"))
    with pytest.raises(AdapterResidencyError, match="could not load"):
        manager.activate("a", "v2", engine, files=FILES)
    assert current(manager, "a") == "v1"
    assert manager.status()["scenarios"]["a"]["resident"] == ["v1"]
    assert manager.status()["counters"]["load_failures"] == 1


@pytest.mark.parametrize("operation", ["load", "evict", "cleanup"])
def test_an_owner_fence_is_not_wrapped_as_a_retryable_residency_error(engine, monkeypatch, operation):
    manager = AdapterResidencyManager(capacity=1 if operation == "evict" else 2)
    manager.activate("a", "v1", engine, files=FILES)
    fence = InferenceOwnerLostError("a newer owner controls the receiver")

    def fenced(*args):
        raise fence

    if operation == "cleanup":
        engine.fail_load.add(adapter_name("a", "v2"))
    monkeypatch.setattr(engine, "load_adapter" if operation == "load" else "unload_adapter", fenced)
    with pytest.raises(InferenceOwnerLostError) as caught:
        manager.activate("a", "v2", engine, files=FILES, supersede=True)
    assert caught.value is fence


def test_eviction_is_oldest_unprotected_first_across_scenarios(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=4)
    first = manager.activate("a", "a1", engine, files=FILES)
    manager.activate("b", "b1", engine, files=FILES)
    manager.activate("a", "a2", engine, files=FILES)
    manager.activate("b", "b2", engine, files=FILES)
    manager.activate("c", "c1", engine, files=FILES)

    assert engine.unloaded == [first]
    assert (current(manager, "a"), current(manager, "b"), current(manager, "c")) == ("a2", "b2", "c1")
    assert manager.status()["counters"]["evictions"] == 1


def test_capacity_exhaustion_fails_closed_when_every_slot_is_protected(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("b", "b1", engine, files=FILES)
    with pytest.raises(AdapterCapacityExhaustedError, match="exhausted") as raised:
        manager.activate("c", "c1", engine, files=FILES)
    assert type(raised.value) is AdapterCapacityExhaustedError
    message = str(raised.value)
    assert "3 scenarios share this engine" in message
    assert "at least 4 slots" in message
    assert "--max-loaded-loras" in message
    assert engine.unloaded == []
    assert current(manager, "c") is None
    assert current(manager, "a") == "a1" and current(manager, "b") == "b1"
    assert manager.status()["counters"]["capacity_rejections"] == 1


def test_supersede_lets_a_paused_scenario_evict_its_own_current_revision(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    # The peer's adapter is the older one, so only its protection keeps it from being the victim.
    peer = manager.activate("b", "b1", engine, files=FILES)
    incumbent = manager.activate("a", "a1", engine, files=FILES)
    # Without supersede a's own current revision is protected like any other.
    with pytest.raises(AdapterCapacityExhaustedError):
        manager.activate("a", "a2", engine, files=FILES)

    engine.fail_unload.add(incumbent)
    with pytest.raises(AdapterEvictionFailedError, match="engine keeps") as raised:
        manager.activate("a", "a2", engine, files=FILES, supersede=True)
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert engine.loaded == [peer, incumbent] and engine.unloaded == []
    assert (current(manager, "a"), current(manager, "b")) == ("a1", "b1")

    engine.fail_unload.clear()
    manager.activate("a", "a2", engine, files=FILES, supersede=True)
    assert engine.unloaded == [incumbent]
    assert current(manager, "a") == "a2" and current(manager, "b") == "b1"
    # A peer's current revision is still never the victim.
    with pytest.raises(AdapterCapacityExhaustedError):
        manager.activate("c", "c1", engine, files=FILES, supersede=True)
    assert engine.unloaded == [incumbent]
    assert (current(manager, "a"), current(manager, "b"), current(manager, "c")) == ("a2", "b1", None)


def test_failed_eviction_leaks_one_slot_and_reclaims_it_first_on_retry(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=3)
    manager.activate("a", "a1", engine, files=FILES)
    leaked = manager.activate("b", "b1", engine, files=FILES)
    manager.activate("b", "b2", engine, files=FILES)
    engine.fail_unload.add(leaked)
    with pytest.raises(AdapterEvictionFailedError, match="leaked slot") as raised:
        manager.activate("b", "b3", engine, files=FILES)
    assert f"engine keeps {leaked}" in str(raised.value)
    assert isinstance(raised.value.__cause__, RuntimeError)
    status = manager.status()
    assert status["leaked"] == 1 and status["resident"] == 3
    assert status["counters"]["unload_failures"] == 1
    assert (current(manager, "a"), current(manager, "b")) == ("a1", "b2")

    # Returning to the base model leaves the older a1 adapter eligible for eviction too.
    manager.serve_base("a")
    engine.fail_unload.clear()
    manager.activate("b", "b3", engine, files=FILES)
    assert engine.unloaded == [leaked]
    assert manager.status()["leaked"] == 0


def test_reactivating_the_resident_revision_is_idempotent(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("a", "a1", engine, files=FILES)
    assert engine.loaded == [adapter_name("a", "a1")]


def test_unbounded_manager_never_evicts(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager()
    for index in range(5):
        manager.activate("a", f"v{index}", engine, files=FILES)
    assert engine.unloaded == [] and len(engine.resident) == 5


def test_status_is_bounded_and_per_scenario(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=3)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("a", "a2", engine, files=FILES)
    manager.activate("b", "b1", engine, files=FILES)
    status = manager.status()
    assert status["capacity"] == 3 and status["resident"] == 3 and status["protected"] == 2
    assert status["scenarios"]["a"]["current"] == {"runtime_load_id": "a2", "adapter": adapter_name("a", "a2")}
    assert status["scenarios"]["a"]["resident"] == ["a1", "a2"]
    assert status["scenarios"]["b"]["resident"] == ["b1"]


def test_capacity_and_names_must_be_well_formed(engine: FakeEngine) -> None:
    with pytest.raises(ValueError):
        AdapterResidencyManager(0)
    with pytest.raises(ValueError):
        AdapterResidencyManager(True)  # type: ignore[arg-type]
    manager = AdapterResidencyManager()
    with pytest.raises(ValueError, match="scenario"):
        manager.activate("", "v1", engine, files=FILES)
    with pytest.raises(ValueError, match="runtime_load_id"):
        manager.activate("a", "", engine, files=FILES)


class AmbiguousEngine(FakeEngine):
    """Loads the adapter, then the reply is lost: Reef sees a timeout."""

    def __init__(self) -> None:
        super().__init__()
        self.ambiguous: set[str] = set()
        self.held: set[str] = set()

    def load_adapter(self, name: str, files: WeightFiles) -> None:
        super().load_adapter(name, files)
        self.held.add(name)
        if name in self.ambiguous:
            raise TimeoutError("reply lost after the engine loaded the adapter")

    def unload_adapter(self, name: str) -> None:
        super().unload_adapter(name)
        self.held.discard(name)

    @property
    def resident(self) -> set[str]:
        return set(self.held)


def test_ambiguous_load_timeout_is_cleaned_up_and_the_retry_succeeds() -> None:
    engine = AmbiguousEngine()
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "v1", engine, files=FILES)
    name = adapter_name("a", "v2")
    engine.ambiguous.add(name)
    with pytest.raises(AdapterResidencyError, match="could not load"):
        manager.activate("a", "v2", engine, files=FILES)
    # Deterministic outcome: Reef counts no slot, and the engine was told to
    # drop the name, so neither side holds v2 after the ambiguous attempt.
    assert current(manager, "a") == "v1"
    assert name not in engine.resident
    counters = manager.status()["counters"]
    assert counters["load_failures"] == 1 and counters["load_cleanups"] == 1
    engine.ambiguous.clear()
    assert manager.activate("a", "v2", engine, files=FILES) == name
    assert current(manager, "a") == "v2" and name in engine.resident
    assert [entry["action"] for entry in manager.status()["recent_actions"]] == ["load_failed", "load_cleanup"]


def test_cleanup_failure_after_an_ambiguous_load_is_visible() -> None:
    engine = AmbiguousEngine()
    manager = AdapterResidencyManager(capacity=2)
    name = adapter_name("a", "v1")
    engine.ambiguous.add(name)
    engine.fail_unload.add(name)
    with pytest.raises(AdapterResidencyError):
        manager.activate("a", "v1", engine, files=FILES)
    status = manager.status()
    assert status["resident"] == 0
    assert status["counters"]["cleanup_failures"] == 1 and status["counters"]["load_cleanups"] == 0
    assert status["recent_actions"][-1]["action"] == "cleanup_failed"


def test_recent_actions_are_bounded(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    for index in range(50):
        manager.activate("a", f"v{index}", engine, files=FILES)
    actions = manager.status()["recent_actions"]
    assert len(actions) == 32 and all(entry["action"] == "evicted" for entry in actions)


def test_release_unloads_current_adapter_and_frees_slot(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    first = manager.activate("old", "v1", engine, files=FILES)
    assert manager.release(adapter_name("missing", "v0"), engine) is None
    assert manager.release(first, engine) is None
    assert engine.unloaded == [first]
    assert current(manager, "old") is None
    assert manager.status()["resident"] == 0
    second = manager.activate("new", "v1", engine, files=FILES)
    assert current(manager, "new") == "v1"
    assert engine.resident == {second}


def test_release_failure_marks_leaked_and_drops_current_protection(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    first = manager.activate("old", "v1", engine, files=FILES)
    engine.fail_unload.add(first)
    error = manager.release(first, engine)
    assert isinstance(error, RuntimeError)
    status = manager.status()
    assert status["leaked"] == 1 and status["resident"] == 1 and status["protected"] == 0
    assert current(manager, "old") is None
    engine.fail_unload.clear()
    second = manager.activate("new", "v1", engine, files=FILES)
    assert engine.unloaded == [first]
    assert current(manager, "new") == "v1" and engine.resident == {second}
    assert manager.status()["leaked"] == 0


def test_release_propagates_owner_lost_error(engine: FakeEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = AdapterResidencyManager(capacity=1)
    first = manager.activate("old", "v1", engine, files=FILES)
    fence = InferenceOwnerLostError("superseded")

    def fenced(name: str) -> None:
        raise fence

    monkeypatch.setattr(engine, "unload_adapter", fenced)
    with pytest.raises(InferenceOwnerLostError) as caught:
        manager.release(first, engine)
    assert caught.value is fence
    assert manager.status()["leaked"] == 0


# Fixes: eb0c3987c
@given(st.integers(1, 8), st.booleans())
def test_full_capacity_refuses_publication_without_disturbing_any_protected_scenario(capacity, newcomer):
    engine = FakeEngine()
    manager = AdapterResidencyManager(capacity=capacity)
    names = {f"s{i}": manager.activate(f"s{i}", "v1", engine, files=FILES) for i in range(capacity)}
    requested = "new" if newcomer else "s0"
    with pytest.raises(AdapterCapacityExhaustedError) as refused:
        manager.activate(requested, "v2", engine, files=FILES)
    assert type(refused.value) is AdapterCapacityExhaustedError
    assert f"at least {capacity + int(newcomer) + 1} slots" in str(refused.value)
    assert engine.unloaded == []
    assert engine.resident == set(names.values())
    for scenario, name in names.items():
        assert current(manager, scenario) == "v1"
        assert manager.activate(scenario, "v1", engine, files=FILES) == name
    assert len(engine.loaded) == capacity


# Fixes: 9aa2bf66b
@given(st.integers(0, 5), st.integers(1, 4))
def test_a_failed_eviction_reports_the_engine_error_then_recovers_in_place(peers, failures):
    engine = FakeEngine()
    manager = AdapterResidencyManager(capacity=peers + 2)
    protected = {manager.activate(f"peer{i}", "v1", engine, files=FILES) for i in range(peers)}
    old = manager.activate("math", "v1", engine, files=FILES)
    active = manager.activate("math", "v2", engine, files=FILES)
    engine.fail_unload.add(old)
    for _ in range(failures):
        with pytest.raises(AdapterEvictionFailedError) as failed:
            manager.activate("math", "v3", engine, files=FILES)
        assert isinstance(failed.value.__cause__, RuntimeError)
        assert str(failed.value.__cause__) in str(failed.value)
        assert manager.status()["leaked"] == 1
        assert current(manager, "math") == "v2"
        assert engine.resident == protected | {old, active}
    engine.fail_unload.clear()
    new = manager.activate("math", "v3", engine, files=FILES)
    assert manager.status()["leaked"] == 0
    assert current(manager, "math") == "v3"
    assert engine.resident == protected | {active, new}
    assert engine.unloaded == [old]


# Fixes: cbc7f725b
@given(st.integers(1, 8), st.integers(0, 99), st.booleans())
def test_a_released_scenario_cannot_keep_a_slot_or_evict_its_peers(capacity, chosen, failure):
    engine = FakeEngine()
    manager = AdapterResidencyManager(capacity=capacity)
    peers = {f"s{i}": manager.activate(f"s{i}", "v1", engine, files=FILES) for i in range(capacity)}
    scenario = f"s{chosen % capacity}"
    retired = peers.pop(scenario)
    if failure:
        engine.fail_unload.add(retired)
    result = manager.release(retired, engine)
    assert (result is not None) == failure
    assert current(manager, scenario) is None
    assert manager.status()["protected"] == len(peers)
    assert manager.status()["leaked"] == int(failure)
    engine.fail_unload.clear()
    replacement = manager.activate("next", "v1", engine, files=FILES)
    assert engine.unloaded == [retired]
    assert engine.resident == set(peers.values()) | {replacement}
    assert all(current(manager, name) == "v1" for name in peers)
