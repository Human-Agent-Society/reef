"""Equivalent resolved settings for the launcher, split services and serving backends."""

import logging
import os
import resource
import socket
import sys
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.loading import load_config
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.core.errors import DeployConfigError
from reef.core.weight_layout import ArtifactFormat
from reef.deploy import orchestrator
from reef.deploy.server.serving import ENGINES, NONE, TRAINER, serving_mode, serving_runtime_config
from reef.execution.sandbox.trial_settings import TRIAL_OWNER_ENV
from reef.train.slime_backend.launch import SlimeDeployment
from reef.train.tinker_backend.launch import TinkerDeployment
from tests.support.training_deployment import LocalDeployment

STUB_E2B = SimpleNamespace(
    SandboxException=RuntimeError, AuthenticationException=PermissionError, ServiceBusyException=ConnectionError
)


# Fixes: 3a6504af4, d335b793c
@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(capacity=st.one_of(st.none(), st.integers(1, 128)), mode=st.sampled_from([None, TRAINER, NONE, ENGINES]))
@example(capacity=2, mode=None)
@example(capacity=2, mode=TRAINER)
@example(capacity=1, mode=None)
@example(capacity=1, mode=TRAINER)
@example(capacity=3, mode=NONE)
@example(capacity=None, mode=None)
def test_explicit_capacity_selects_engine_serving_even_at_its_default(capacity, mode):
    """Only an absent capacity or the legacy value one leaves trainer serving untouched."""
    trainer = ServiceSettings(
        training_backend="tinker",
        training_backend_options={"state-dir": "state"},
        inference_max_loaded_adapters=capacity,
        inference_serving=mode,
    )
    if capacity is None or capacity == 1:
        assert serving_mode(trainer, TinkerDeployment()) == (mode or TRAINER)
    elif mode in (None, ENGINES):
        assert serving_mode(trainer, TinkerDeployment()) == ENGINES
    else:
        with pytest.raises(DeployConfigError, match=r"remove inference\.max-loaded-adapters"):
            serving_mode(trainer, TinkerDeployment())
    engine = ServiceSettings(
        training_backend="slime", inference_backend="sglang", inference_max_loaded_adapters=capacity
    )
    config = serving_runtime_config(engine, SlimeDeployment(), ArtifactFormat("adapter", 16, ("all",)))
    assert config["adapter_capacity"] == (capacity if capacity is not None else 2)


# Fixes: fece7e6ac, 42859f141
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    model=st.one_of(st.none(), st.from_regex(r"/models/[a-zA-Z0-9_-]{1,15}", fullmatch=True)),
    depth=st.integers(0, 3),
    rank=st.integers(1, 64),
)
@example(model="/models/checkpoint-0", depth=1, rank=1)
def test_split_service_reads_the_same_model_as_full_deployment(model, depth, rank):
    """The working directory owns relative configuration paths and both readers apply the training model."""
    raw = {
        "training": {"backend": "tests.support.training_deployment:LocalDeployment", "options": {"lora-rank": rank}}
    }
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as changes, patch.dict(os.environ):
        changes.chdir(directory)
        changes.setattr(LocalDeployment, "configured_model", lambda self, settings: model)
        relative = Path("cfg/" * depth + "serve.yaml")
        relative.parent.mkdir(parents=True, exist_ok=True)
        relative.write_text(yaml.safe_dump(raw))
        assert load_config(relative) == raw
        split = orchestrator.load_service_settings(relative)
        combined, _ = orchestrator.resolve_deployment_config(raw, None, relative)
        settings = service_config_from_mapping(combined)
        assert split.model_path == settings.model_path == model
        assert split.training_backend_options == settings.training_backend_options
        # Resolution must leave a deployment file reusable from its absolute path too.
        assert orchestrator.load_service_settings(relative.resolve()) == split
        assert yaml.safe_load(relative.read_text()) == raw
        relative.unlink()
        with pytest.raises(DeployConfigError) as caught:
            load_config(relative)
        assert str(relative.resolve()) in str(caught.value)


# Fixes: 30a3758d2, f1e2cc50b
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(port=st.one_of(st.just(0), st.integers(1024, 65535)), service=st.sampled_from(["inference", "data", "control"]))
@example(port=0, service="data")
@example(port=0, service="evaluation")
def test_split_service_supports_cancellation_on_both_listener_paths(port, service):
    """Port zero publishes the listener's actual address. Explicit ports go straight to aiohttp."""
    with TemporaryDirectory() as folder, patch.dict(os.environ), pytest.MonkeyPatch.context() as changes:
        path = Path(folder) / "serve.yaml"
        path.write_text(
            yaml.safe_dump(
                {"reef": {"host": "127.0.0.1", "port": port}, "inference": {"upstream-url": "http://localhost:8000"}}
            )
        )
        calls = []

        def run(app, **options):
            calls.append(app)
            if port:
                assert options == {"host": "127.0.0.1", "port": port, "handler_cancellation": True}
            else:
                with options["sock"] as listener:
                    assert options["handler_cancellation"] is True
                    assert listener.getsockname() == ("127.0.0.1", app.port)
                    assert app.port > 0
                    with socket.create_connection(listener.getsockname(), timeout=5) as client:
                        assert client.getpeername() == listener.getsockname()

        changes.setattr(orchestrator, "raise_open_file_limit", lambda: None)
        changes.setattr("reef.deploy.server.services.build_service_app", lambda name, settings: settings)
        changes.setattr("aiohttp.web.run_app", run)
        if service == "evaluation":
            changes.setattr("reef.execution.sandbox.task_environment.reap_service_trial_sandboxes", lambda owner: None)
            overrides = {
                "reef.host": "127.0.0.1",
                "storage.artifact-work-dir": folder,
                "reef.port": str(port),
                "inference.upstream-url": "http://127.0.0.1:9",
            }
            assert orchestrator.run_one_service(None, overrides, service) == 0
        else:
            assert orchestrator.run_one_service(str(path), None, service) == 0
        assert len(calls) == 1


# Fixes: ddc57f0f8
@pytest.mark.property
@settings(max_examples=45, deadline=None)
@given(low=st.integers(0, 131072), extra=st.integers(0, 131072), infinite=st.booleans(), refusal=st.booleans())
@example(low=256, extra=512, infinite=False, refusal=False)
@example(low=4096, extra=0, infinite=False, refusal=False)
@example(low=resource.RLIM_INFINITY, extra=0, infinite=True, refusal=False)
@example(low=256, extra=512, infinite=True, refusal=True)
def test_open_file_limit_never_decreases_or_changes_the_hard_limit(low, extra, infinite, refusal):
    """Applying the adjustment twice has the same effect as once, even if the OS refuses it."""
    high = resource.RLIM_INFINITY if infinite else low + extra
    limits = (low, high)

    def update(kind, new):
        nonlocal limits
        assert kind == resource.RLIMIT_NOFILE
        assert new[0] >= limits[0] and new[1] == high
        if refusal:
            raise OSError("limit refused")
        limits = new

    unchanged = low == resource.RLIM_INFINITY or low >= 65535
    expected = low if unchanged else 65535 if infinite else min(65535, high)
    with (
        patch.object(resource, "getrlimit", side_effect=lambda kind: limits),
        patch.object(resource, "setrlimit", side_effect=update) as updates,
    ):
        for _ in range(2):
            before = limits[0]
            with redirect_stderr(StringIO()) as log:
                orchestrator.raise_open_file_limit()
            if before == resource.RLIM_INFINITY or before >= 65535:
                updates.assert_not_called()
            else:
                updates.assert_called_once_with(resource.RLIMIT_NOFILE, (expected, high))
                if refusal:
                    assert f"the limit of {before} open files stays" in log.getvalue()
                elif expected < 65535:
                    assert f"this process may open {expected} files" in log.getvalue()
            updates.reset_mock()
            assert limits == (low if refusal else expected, high)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(explicit=st.booleans(), starts=st.integers(2, 5))
@example(explicit=False, starts=2)
def test_evaluation_lease_excludes_a_peer_then_is_released_on_failure_and_normal_shutdown(explicit, starts):
    from reef.execution.sandbox.e2b import trial

    with TemporaryDirectory() as folder, patch.dict(os.environ), pytest.MonkeyPatch.context() as changes:
        changes.setitem(sys.modules, "e2b", STUB_E2B)
        if explicit:
            changes.setenv(TRIAL_OWNER_ENV, "selected")
        else:
            changes.delenv(TRIAL_OWNER_ENV, raising=False)
        overrides = {
            "inference.upstream-url": "http://127.0.0.1:9",
            "reef.host": "127.0.0.1",
            "reef.port": "7810",
            "sandbox.tasks.provider": "e2b",
            "storage.artifact-work-dir": folder,
        }
        reaped, launched = [], []

        def serve(app, **options):
            owner = trial.trial_sandbox_metadata("env", "session").get(trial.TRIAL_OWNER_METADATA_KEY)
            assert owner and reaped and reaped[-1] == owner
            launched.append(owner)
            if len(launched) == 1:
                assert orchestrator.run_one_service(None, overrides, "evaluation") == 0
                assert reaped == [owner]
                raise RuntimeError("first listener failed")

        changes.setattr(trial, "reap_trial_sandboxes", reaped.append)
        changes.setattr(orchestrator, "raise_open_file_limit", lambda: None)
        changes.setattr("reef.deploy.server.services.build_service_app", lambda name, settings: settings)
        changes.setattr("aiohttp.web.run_app", serve)
        with pytest.raises(RuntimeError, match="first listener failed"):
            orchestrator.run_one_service(None, overrides, "evaluation")
        assert os.environ.get(TRIAL_OWNER_ENV) == ("selected" if explicit else None)
        for _ in range(starts):
            assert orchestrator.run_one_service(None, overrides, "evaluation") == 0
        assert len(launched) == starts + 2
        assert reaped == [launched[0]] * (starts + 1)
        assert os.environ.get(TRIAL_OWNER_ENV) == ("selected" if explicit else None)
        if explicit:
            assert launched[0] == "selected"


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(provider=st.sampled_from(["docker", "modal"]), source=st.sampled_from(["key", "owner", "class", "none"]))
def test_request_overrides_hold_the_trial_lease_across_nested_peers_and_restore_the_previous_owner(provider, source):
    from reef.execution.sandbox.e2b import trial
    from reef.execution.sandbox.task_environment import service_trial_sandboxes
    from reef.execution.sandbox.trial_settings import E2B_TRIAL_ENVIRONMENT_VARIABLE

    with TemporaryDirectory() as folder, patch.dict(os.environ), pytest.MonkeyPatch.context() as changes:
        changes.setitem(sys.modules, "e2b", STUB_E2B)
        for name in ("E2B_API_KEY", TRIAL_OWNER_ENV, E2B_TRIAL_ENVIRONMENT_VARIABLE):
            changes.delenv(name, raising=False)
        if source == "key":
            changes.setenv("E2B_API_KEY", "test")
        elif source == "owner":
            changes.setenv(TRIAL_OWNER_ENV, "shared")
        elif source == "class":
            changes.setenv(E2B_TRIAL_ENVIRONMENT_VARIABLE, "example:Trial")
        reaped = []
        changes.setattr(trial, "reap_trial_sandboxes", reaped.append)
        work = Path(folder) / "work"
        with service_trial_sandboxes(provider, work):
            owner = trial.trial_sandbox_metadata("task", "session").get(trial.TRIAL_OWNER_METADATA_KEY)
            if source == "none":
                assert owner is None and not reaped and not work.exists()
                return
            assert owner and reaped == [owner]
            with pytest.raises(RuntimeError, match="peer failed"), service_trial_sandboxes("e2b", work):
                assert reaped == [owner]
                raise RuntimeError("peer failed")
            assert os.environ[TRIAL_OWNER_ENV] == owner
            with service_trial_sandboxes(provider, work):
                assert reaped == [owner]
        assert os.environ.get(TRIAL_OWNER_ENV) == ("shared" if source == "owner" else None)
        with service_trial_sandboxes(provider, work):
            assert reaped == [owner, owner]


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    provider=st.sampled_from(["docker", "modal", "e2b"]),
    error=st.sampled_from(["AuthenticationException", "ServiceBusyException"]),
)
def test_a_refused_trial_listing_retries_only_after_the_last_peer_releases_the_owner(provider, error):
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.task_environment import service_trial_sandboxes

    with (
        TemporaryDirectory() as folder,
        patch.dict(os.environ, E2B_API_KEY="unused"),
        patch.object(e2b.Sandbox, "list", side_effect=getattr(e2b, error)("listing refused")) as listing,
        patch.object(logging.getLogger("reef.execution.sandbox.task_environment"), "warning") as warn,
    ):
        os.environ.pop(TRIAL_OWNER_ENV, None)
        with service_trial_sandboxes(provider, Path(folder)):
            owner = os.environ[TRIAL_OWNER_ENV]
            assert owner and listing.call_count == 1
            assert warn.call_count == 1
            with service_trial_sandboxes("e2b", Path(folder)):
                assert os.environ[TRIAL_OWNER_ENV] == owner
                assert listing.call_count == 1
        assert TRIAL_OWNER_ENV not in os.environ
        listing.side_effect = None
        listing.return_value = SimpleNamespace(has_next=False)
        with service_trial_sandboxes(provider, Path(folder)):
            assert os.environ[TRIAL_OWNER_ENV] == owner
            assert listing.call_count == 2 and warn.call_count == 1
            assert listing.call_args_list[0] == listing.call_args_list[1]
        assert TRIAL_OWNER_ENV not in os.environ
