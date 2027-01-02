"""A new optional operation of a data store, an inference runtime or a work queue gets its own interface (RFC #3744).

A base class with many optional methods tells a caller only at the call that a plugin lacks one. So the public
methods and properties of ``DataStore``, ``InferenceRuntime`` and ``WorkQueue`` are pinned here, with those that they
inherit.
"""

from __future__ import annotations

import pytest

from reef.inference.contracts import InferenceRuntime
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore

RULE = (
    "Do not add it to this list: put a new operation in an abstract base class of its own, as 'Optional "
    "capabilities' in docs/contributing/codebase-structure.rst shows (RFC #3744)."
)
DATA_STORE = """
    benchmark_counts benchmark_item_ids close collection_counts collection_task_counts count create deactivate_many
    delete delete_many delete_scenario derive_task groups item_task_files join_set last_sequence maintain query read
    read_many read_reference record_links record_trajectories referenced_task_files replace_task replace_trajectories
    replace_trajectory scenario_generation set_members sets stored_task_path_for_digest task_path task_path_for_digest
    update update_lists
"""
INFERENCE_RUNTIME = """
    acknowledge_dropped_scenarios acquire_inference activate_checkpoint adapter_residency_status adopt api apis
    apply_serving_config artifact_model base_url binds_per_scenario client_apis close_admission dropped_scenarios
    endpoint_model_name evaluation_model evaluation_serving_config handler_for inference_admission_status
    inference_handler model_path open per_scenario_adapters provider_key release_unreferenced_artifacts
    retire_when_idle served_artifact served_artifact_capacity served_model_name served_weight_kind serve_artifact
    serves_any_artifact serves_requests serves_scenario_models serving_adapter_runtime_load_id serving_config
    serving_slots set_owner_sequence set_scenario_model shared_by_training_scenarios shutdown stop_serving
"""
WORK_QUEUE = """
    announce announcements append append_many append_progress attempts_allowed backlog cancel cancel_items
    counts current_time extend_lease fail finish give_back has_attempts_left items page prefix_changes
    prefix_state_counts read read_changes read_items relabel_failed request retry start take wait_for_work
    write_metadata
"""


def operations(cls: type) -> set[str]:
    """The public methods and properties of ``cls``, also inherited ones. An attribute that holds a capability, or
    None, is not one."""
    members = {name: member for base in reversed(cls.__mro__) for name, member in vars(base).items()}
    return {name for name, member in members.items() if not name.startswith("_") and hasattr(member, "__get__")}


@pytest.mark.parametrize(
    ("cls", "pinned"), [(DataStore, DATA_STORE), (InferenceRuntime, INFERENCE_RUNTIME), (WorkQueue, WORK_QUEUE)]
)
def test_a_wide_interface_gets_no_new_operation(cls: type, pinned: str) -> None:
    current, listed = operations(cls), set(pinned.split())
    assert not current - listed, f"{cls.__name__} has the new operations {sorted(current - listed)}. {RULE}"
    assert not listed - current, f"{cls.__name__} lacks {sorted(listed - current)}: delete the names from this list."


def test_a_capability_attribute_is_allowed_and_an_operation_is_found() -> None:
    class Wider(DataStore):
        capability: object | None = None

        def method(self) -> None: ...

        @property
        def value(self) -> int:
            return 1

        @classmethod
        def build(cls) -> None: ...

        @staticmethod
        def helper() -> None: ...

    assert operations(Wider) - operations(DataStore) == {"method", "value", "build", "helper"}
