"""Retired single-process inference hooks, checkpoint pause logging and bridge startup."""

import base64
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions

names = st.from_regex("[a-z][a-z0-9]{1,9}", fullmatch=True)


# Fixes: 297af97ab
@settings(max_examples=14, deadline=None)
@given(names, st.none() | names, st.booleans())
@example("math", "v1", True)
def test_flat_checkpoint_routes_inference_to_the_adapter_named_only_in_metadata(scenario, load_id, record):
    revision = "297af97ab0483d0e52169b364c1be70a239453e8"
    artifact = functions(
        revision,
        "reef/artifact/artifact.py",
        ("Artifact",),
        MappingProxyType=MappingProxyType,
        Path=Path,
        LiveWeightArtifactRef=(),
    ).Artifact
    adapters = functions(
        revision,
        "reef/surface/adapter.py",
        ("adapter_name", "parse_adapter_name"),
        ADAPTER_NAME_PREFIX="reef-adapter-",
        _SEPARATOR=".",
        base64=base64,
    )
    weights = functions(
        revision,
        "reef/surface/weights.py",
        ("WeightInferenceHooks", "artifact_runtime_load_id"),
        Artifact=artifact,
        InferenceHooks=object,
        LiveWeightArtifactRef=(),
        adapter_name=adapters.adapter_name,
    )
    service = functions(
        revision,
        "reef/service/request_service.py",
        ("RequestService",),
        Artifact=artifact,
        PreparedInference=SimpleNamespace,
        recorded_ref=lambda current, parsed, ref: ref,
    ).RequestService
    hooks = weights.WeightInferenceHooks(scenario=scenario)
    current = Mock()
    current.surface = Mock(single=True, loader_component=None, inference=hooks)
    current.surface.inference_for_evaluation.return_value = hooks
    ref = current.current_artifact_ref.return_value
    metadata = {} if load_id is None else {"runtime_load_id": load_id}
    materialized = artifact(ref, current.repository, local_path=Path("frozen"), metadata=metadata)
    current.repository.materialize.return_value = materialized
    instance = Mock()
    instance.inference_scenario.return_value = current
    prepared = service._prepare_inference(instance, Mock(), Mock(), None, record=record)
    payload = prepared.hooks.prepare_request(prepared.artifact, "/generate", {"text": "hello"})
    current.repository.materialize.assert_called_once_with(ref)
    assert prepared.artifact is prepared.served is materialized
    if load_id is None:
        assert payload == {"text": "hello"}
    else:
        assert adapters.parse_adapter_name(payload["lora_path"]) == (scenario, load_id)


# Fixes: 7595af5e5
@settings(max_examples=15, deadline=None)
@given(st.lists(st.none() | st.lists(names, max_size=4), min_size=1, max_size=12), st.integers(1, 60))
@example([None, ["full", "offline"], [], None, None, []], 5)
def test_checkpoint_pause_logs_only_transitions_with_the_first_reasons(statuses, retry):
    logger = Mock()
    dispatcher = functions(
        "7595af5e5d2f1e1faa2a1d71b358dee46805e26d",
        "reef/dispatcher.py",
        ("Dispatcher",),
        logger=logger,
    ).Dispatcher
    instance = object.__new__(dispatcher)
    instance._training = SimpleNamespace(lock=threading.Lock(), storage_status=None)
    instance.storage_retry_seconds = retry
    expected = []
    blocked = False
    for reasons in statuses:
        status = None if reasons is None else {"reasons": reasons}
        instance._set_training_storage_status(status)
        assert instance.storage_status == status
        if not blocked and reasons is not None:
            expected.append(("warning", ("; ".join(reasons) or "no reason reported", retry)))
        elif blocked and reasons is None:
            expected.append(("info", ()))
        blocked = reasons is not None
    assert [(name, args[1:]) for name, args, _ in logger.mock_calls] == expected
    for level, args, _ in logger.mock_calls:
        assert ("blocked" if level == "warning" else "cleared") in args[0]


# Fixes: e7b625d41
@settings(max_examples=12, deadline=None)
@given(st.lists(names, unique=True, min_size=1, max_size=6), st.none() | st.binary(max_size=60))
def test_stack_removes_stale_bridge_readiness_before_the_first_service_only(services, stale):
    stack = functions(
        "e7b625d41be467e97cd231b32a9be25dbbf65e34",
        "reef/service/deploy/orchestrator.py",
        ("_Stack",),
        _DEFAULT_GRACE_TIMEOUT=30,
        _log=Mock(),
        Path=Path,
        threading=threading,
    )._Stack
    with TemporaryDirectory() as directory:
        root = Path(directory)
        marker = root / "bridge.ready"
        if stale is not None:
            marker.write_bytes(stale)
        started = []

        def start(service):
            if not started:
                assert not marker.exists()
                marker.write_text("new bridge")
            else:
                assert marker.read_text() == "new bridge"
            started.append(service["name"])

        instance = stack({}, [{"name": name} for name in services], root, 30, root / "stack.yml")
        instance._start_service = start
        instance.start()
        assert started == services
        assert marker.read_text() == "new bridge"
