"""Engine-global adapter residency shared by every scenario on one engine."""

from __future__ import annotations

from pathlib import Path

import pytest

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
    manager = AdapterResidencyManager(capacity=3)
    manager.activate("a", "a1", engine, files=FILES)  # order 0, becomes non-current after a2
    manager.activate("b", "b1", engine, files=FILES)  # order 1, current for b
    manager.activate("a", "a2", engine, files=FILES)  # order 2, current for a
    # Full. Activating b2 must evict a1 (oldest unprotected), never b1 or a2.
    manager.activate("b", "b2", engine, files=FILES)
    assert engine.unloaded == [adapter_name("a", "a1")]
    assert current(manager, "a") == "a2"
    assert current(manager, "b") == "b2"
    assert manager.status()["counters"]["evictions"] == 1


def test_capacity_exhaustion_fails_closed_when_every_slot_is_protected(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("b", "b1", engine, files=FILES)
    with pytest.raises(AdapterCapacityExhaustedError, match="exhausted"):
        manager.activate("c", "c1", engine, files=FILES)
    assert engine.unloaded == []
    assert current(manager, "c") is None
    assert current(manager, "a") == "a1" and current(manager, "b") == "b1"
    assert manager.status()["counters"]["capacity_rejections"] == 1


def test_supersede_lets_a_paused_scenario_evict_its_own_current_revision(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("b", "b1", engine, files=FILES)
    # Without supersede a's own current revision is protected like any other.
    with pytest.raises(AdapterCapacityExhaustedError):
        manager.activate("a", "a2", engine, files=FILES)
    manager.activate("a", "a2", engine, files=FILES, supersede=True)
    assert engine.unloaded == [adapter_name("a", "a1")]
    assert current(manager, "a") == "a2" and current(manager, "b") == "b1"
    # A peer's current revision is still never the victim.
    with pytest.raises(AdapterCapacityExhaustedError):
        manager.activate("c", "c1", engine, files=FILES, supersede=True)


def test_make_room_refuses_when_every_slot_is_protected(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    manager.activate("a", "a1", engine, files=FILES)
    with pytest.raises(AdapterCapacityExhaustedError):
        manager.make_room("b", engine, supersede=True)
    assert engine.unloaded == [] and current(manager, "a") == "a1"


def test_failed_unload_leaks_the_slot_visibly_and_is_retried_first(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("a", "a2", engine, files=FILES)
    engine.fail_unload.add(adapter_name("a", "a1"))
    with pytest.raises(AdapterCapacityExhaustedError, match="leaked"):
        manager.activate("a", "a3", engine, files=FILES)
    status = manager.status()
    assert status["leaked"] == 1 and status["resident"] == 2
    assert status["counters"]["unload_failures"] == 1
    assert current(manager, "a") == "a2"
    # Once the engine lets go, the leaked slot is reclaimed before any live one.
    engine.fail_unload.clear()
    manager.activate("a", "a3", engine, files=FILES)
    assert engine.unloaded == [adapter_name("a", "a1")]
    assert manager.status()["leaked"] == 0


def test_a_failed_eviction_carries_the_engine_failure_as_its_cause(engine: FakeEngine) -> None:
    # "Capacity exhausted" alone would hide the root event (e.g. a dead
    # engine); the unload failure must ride along in the raised error.
    manager = AdapterResidencyManager(capacity=1)
    manager.activate("a", "a1", engine, files=FILES)
    engine.fail_unload.add(adapter_name("a", "a1"))
    with pytest.raises(AdapterCapacityExhaustedError, match="engine keeps") as excinfo:
        manager.activate("a", "a2", engine, files=FILES, supersede=True)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_reactivating_the_resident_revision_is_idempotent(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("a", "a1", engine, files=FILES)
    assert engine.loaded == [adapter_name("a", "a1")]


def test_release_unloads_the_scenario_adapter_and_frees_its_slot(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    name = manager.activate("a", "a1", engine, files=FILES)
    manager.release("a", engine)
    assert engine.unloaded == [name] and current(manager, "a") is None
    assert manager.status()["resident"] == 0
    # The slot is free: another scenario loads without an eviction.
    manager.activate("b", "b1", engine, files=FILES)
    assert manager.status()["counters"]["evictions"] == 0


def test_release_of_a_scenario_without_an_adapter_does_nothing(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    manager.activate("a", "a1", engine, files=FILES)
    manager.release("b", engine)
    assert engine.unloaded == [] and current(manager, "a") == "a1"


def test_a_refused_release_raises_and_leaves_the_adapter_leaked_and_unprotected(engine: FakeEngine) -> None:
    manager = AdapterResidencyManager(capacity=1)
    name = manager.activate("a", "a1", engine, files=FILES)
    engine.fail_unload.add(name)
    with pytest.raises(AdapterResidencyError, match="engine keeps"):
        manager.release("a", engine)
    status = manager.status()
    assert (status["resident"], status["leaked"], status["protected"]) == (1, 1, 0)
    assert current(manager, "a") is None
    # The leaked adapter is no scenario's current revision, so a later load evicts it once the engine lets go.
    engine.fail_unload.clear()
    manager.activate("b", "b1", engine, files=FILES)
    assert engine.unloaded == [name] and manager.status()["leaked"] == 0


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


def test_capacity_rejection_names_the_slot_count_the_engine_needs(engine: FakeEngine) -> None:
    """#65: the operator cannot infer the fix from a list of adapter names."""
    manager = AdapterResidencyManager(capacity=1)
    manager.activate("a", "a1", engine, files=FILES)
    with pytest.raises(AdapterCapacityExhaustedError) as raised:
        manager.activate("b", "b1", engine, files=FILES)
    message = str(raised.value)
    assert "2 scenarios share this engine" in message
    assert "at least 3 slots" in message
    assert "--max-loaded-loras" in message
    # Nothing was touched, so the claim the message makes is true.
    assert engine.unloaded == []
    assert current(manager, "a") == "a1"


def test_a_refused_eviction_is_distinguishable_from_a_plain_rejection(engine: FakeEngine) -> None:
    """Only one of the two means the engine may be wedged; callers branch on it."""
    manager = AdapterResidencyManager(capacity=2)
    manager.activate("a", "a1", engine, files=FILES)
    manager.activate("a", "a2", engine, files=FILES)
    engine.fail_unload.add(adapter_name("a", "a1"))
    with pytest.raises(AdapterEvictionFailedError, match="engine keeps"):
        manager.activate("b", "b1", engine, files=FILES)

    # A plain rejection is the base class only, so `except AdapterEvictionFailedError`
    # cannot swallow it and `except AdapterCapacityExhaustedError` still catches both.
    full = AdapterResidencyManager(capacity=1)
    full.activate("a", "a1", FakeEngine(), files=FILES)
    with pytest.raises(AdapterCapacityExhaustedError) as raised:
        full.activate("b", "b1", FakeEngine(), files=FILES)
    assert not isinstance(raised.value, AdapterEvictionFailedError)
