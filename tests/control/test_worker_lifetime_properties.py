"""Replaying a failed wait synchronously lets the registry change at the exact teardown boundary."""

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hypothesis import example, given
from hypothesis import strategies as st

from reef.control.artifacts import ArtifactOperations
from reef.control.training_errors import TrainingErrors
from reef.control.workers import training
from reef.control.workers.training import LocalBackendWorker, LocalTrainingWorkers


# Fixes: 4f14e4653, 8fa3c7281
@given(st.booleans(), st.booleans(), st.booleans(), st.booleans(), st.integers(0, 4))
@example(True, True, False, False, 1)
def test_a_worker_exit_only_forwards_pending_wakes_for_loaded_scenarios(initial, unloaded, stopping, replaced, wakes):
    key = ("math", "weights")
    registered = {"math": object()} if initial else {}
    workers = LocalTrainingWorkers(SimpleNamespace(get_optional=registered.get), TrainingErrors(), held=False)
    with patch.object(training, "Thread") as thread:
        workers.start(*key)
        assert (key in workers.workers) == initial
        if not initial:
            thread.assert_not_called()
            return
        original = workers.workers[key]
        for _ in range(wakes):
            workers.start(*key)
        successor = LocalBackendWorker(Event(), Mock())

        def wait(*args):
            if unloaded:
                registered.clear()
            if stopping:
                workers.stop()
            if replaced:
                workers.workers[key] = successor
            raise RuntimeError("lost wait")

        with patch.object(workers, "wait", wait):
            workers.run_worker(*key, original.ready)
        assert original.ready not in workers.pending_wakes
        restart = bool(wakes and not (unloaded or stopping or replaced))
        assert thread.call_count == 1 + int(restart)
        if replaced:
            assert workers.workers[key] is successor
        elif restart:
            assert workers.workers[key] is not original and workers.workers[key].ready.is_set()
        else:
            assert key not in workers.workers


# Fixes: 0f9ebf36f
@given(
    st.booleans(),
    st.sampled_from(["never", "before", "during"]),
    st.sampled_from(["absent", "accept", "refuse"]),
    st.integers(1, 400),
)
def test_a_serving_read_sees_current_overrides_or_no_result_after_deletion(registered, deleted, runtime, limit):
    overrides = {"max_tokens": limit}
    catalog = Mock()
    catalog.artifacts.return_value = ({"id": "version"},)
    current = SimpleNamespace(
        components=SimpleNamespace(loaded_component="weights"),
        artifact_catalog=catalog,
        runtime=None if runtime == "absent" else object(),
        effective_serving_config=Mock(),
    )
    if runtime == "refuse":
        current.effective_serving_config.side_effect = ValueError("unsupported")
    registry = Mock()
    registry.directory.has.return_value = registered
    registry.was_deleted.side_effect = [deleted == "before", deleted == "during"]
    registry.storage.read_settings.return_value.serving_config.component.return_value = overrides
    access = SimpleNamespace(registry=registry, locked=Mock(return_value=nullcontext(current)))
    read = ArtifactOperations(SimpleNamespace(access=access)).serving_artifacts("math")
    if not registered or deleted == "before":
        access.locked.assert_not_called()
    if registered and deleted == "never":
        assert read == (catalog.artifacts.return_value, {} if runtime == "refuse" else overrides)
    else:
        assert read is None
