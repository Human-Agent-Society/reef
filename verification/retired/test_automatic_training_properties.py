"""Dispatcher operations from the automatic training pipeline removed by #3026 and #3046."""

import logging
from contextlib import nullcontext
from itertools import batched
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions, method

DISPATCHER = "reef/dispatcher/dispatcher.py"


# Fixes: 74074623e
@given(st.integers(1, 15), st.booleans())
def test_next_job_requires_a_component_exactly_when_there_is_a_choice(count, explicit):
    next_job = method("74074623e7feae463557fc20853946e4aa243cb0", DISPATCHER, "Dispatcher", "next_job")
    current = SimpleNamespace(name="s", trainers=tuple(range(count)), next_job_listing=Mock())
    dispatcher = SimpleNamespace(locked_scenario=lambda scenario: nullcontext(current))
    chosen = "trainer" if explicit else None
    if count > 1 and not explicit:
        with pytest.raises(ValueError, match="several components"):
            next_job(dispatcher, "s")
        current.next_job_listing.assert_not_called()
    else:
        assert next_job(dispatcher, "s", chosen) is current.next_job_listing.return_value
        current.next_job_listing.assert_called_once_with(chosen)


# Fixes: ca91cc553
@given(st.lists(st.sampled_from(["ok", "publish", "copy", "samples"]), min_size=1, max_size=8))
def test_every_durable_commit_requests_samples_even_after_an_earlier_notification_failed(failures):
    notify = method(
        "ca91cc553c1f2fe5b02f726a878595a72001a7d9",
        DISPATCHER,
        "Dispatcher",
        "scenario_committed",
        logger=logging.getLogger("test.retired.notifications"),
    )
    dispatcher = Mock()
    instance = SimpleNamespace(name="task")
    for failure in failures:
        for stage, operation in [
            ("publish", dispatcher.publisher.publish),
            ("copy", dispatcher.request_artifact_copy),
            ("samples", dispatcher.request_samples),
        ]:
            operation.side_effect = OSError("offline") if stage == failure else None
        notify(dispatcher, instance)
    assert dispatcher.request_samples.call_args_list == [call(instance)] * len(failures)


# Fixes: d434e6c81
@settings(max_examples=25, deadline=None)
@given(
    st.sampled_from(["auto", "manual"]), st.lists(st.sampled_from(["auto", "manual", None]), min_size=1, max_size=10)
)
def test_remote_training_settings_follow_the_store_without_reloading(local, changes):
    read = method("d434e6c81480a91a813b463357ca803d9d8ac92c", DISPATCHER, "Dispatcher", "scenario_settings")
    dispatcher = MagicMock()
    dispatcher.coordination.served_models.read_traffic_weights.return_value = {}
    current = dispatcher.locked_scenario.return_value.__enter__.return_value
    current.training_mode = local
    for mode in changes:
        dispatcher.registry.stored_settings.return_value.training_mode = mode
        assert read(dispatcher, "x")["training_mode"] == (mode or local)


# Fixes: 244648230, 400df9357
@given(st.booleans(), st.sampled_from([RuntimeError, OSError, KeyboardInterrupt]), st.booleans())
def test_all_failed_loads_restore_settings_and_only_close_an_instance_that_was_published(
    published, failure, write_error
):
    cls = functions(
        "2446482306443b74e441d313d54295b28c78b565",
        "reef/control/scenario/registry_settings.py",
        ("ScenarioRegistrySettings",),
        PluginConfigError=LookupError,
        RecipeConfigError=ValueError,
    ).ScenarioRegistrySettings
    host = Mock()
    old, new = object(), object()
    host.require.side_effect = failure("load")
    host.get_optional.return_value = object() if published else None
    host._storage.write_settings.side_effect = [None, KeyError("restore") if write_error else None]
    with pytest.raises(KeyError if write_error else failure):
        cls(host).replace_refused_samples_config("demo", old, new)
    assert host._storage.write_settings.call_args_list == [call("demo", new), call("demo", old)]
    if published:
        host.close_replaced.assert_called_once_with(host.unload.return_value)
    else:
        host.unload.assert_not_called()


def tuple_of(*items):
    return items


# Fixes: 0dac44af9
@given(st.booleans(), st.lists(st.integers(0, 5000), min_size=1, max_size=12, unique=True))
def test_no_samples_are_reserved_after_a_failed_read_or_batched_write(batches, ids):
    request_job_data = method(
        "0dac44af9f13baa219e1851c810ac5220b2fffcd",
        "reef/control/trainers/pipeline_job_data.py",
        "PipelineJobData",
        "request_job_data",
        TrainingRequested=tuple_of,
        PlanBatches=tuple_of,
        batched=batched,
        REQUEST_BATCH_SAMPLES=2,
    )
    pipeline = Mock(scenario="demo", written_request=None, reserved_sample_ids=(), parameters=None)
    pipeline.facts.builds_job_data_in_batches = batches
    plan = pipeline.start_job.return_value.plan
    plan.taken_sample_ids = plan.sample_ids = plan.entries = tuple(ids)
    store = pipeline.pipeline.store
    operation = store.data.job_directories.write_batches if batches else store.read
    operation.side_effect = OSError("incomplete batch")
    with pytest.raises(OSError, match="incomplete batch"):
        request_job_data(pipeline, SimpleNamespace(id="job", samples=ids))
    operation.assert_called_once()
    assert pipeline.reserved_sample_ids == () and pipeline.parameters is None
