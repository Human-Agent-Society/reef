"""Settings, worker start and release, and serving session leases of the Slime component."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.durable_files import read_json, write_json
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    SlimeRound,
    SlimeStart,
    published_start,
    write_rollout_start,
)
from reef.train.slime_backend.reef_adapters.batches import check_step_counts, rank_step_counts
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.runner import start_slime_runner
from reef.train.slime_backend.settings import settings_from_json, settings_to_json
from tests.support.slime_component_jobs import WARMUP, first_job, settings, worker_launch


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"teacher_options": {"teacher-checkpoint": "/t"}}, "teacher_options holds only"),
        ({"ray_address": ""}, "ray_address must be a non-empty string"),
        ({"execution": {"serving": {}}}, "only the execution and executors sections"),
        ({"train_timeout_s": 0.0}, "train_timeout_s must be positive"),
    ],
)
def test_slime_settings_refuse_values_the_component_cannot_start_from(overrides, message) -> None:
    record = json.loads(json.dumps(settings_to_json(settings())))
    assert settings_from_json(record) == settings()
    with pytest.raises(ValueError, match=message):
        settings_from_json({**record, **overrides})


@pytest.mark.integration
def test_a_slime_start_checks_its_values(tmp_path) -> None:
    start = SlimeStart(0, "sft", {"steps": 1}, None)
    start.write(tmp_path)
    restored = SlimeStart.read(tmp_path)
    assert restored == start
    assert restored.state_for("sft") == {"steps": 1}
    assert restored.state_for("sao") == {}
    for rollout_id in (-1, True):
        with pytest.raises(ValueError, match="rollout_id must be a non-negative int"):
            SlimeStart(rollout_id, None, {}, None)
    with pytest.raises(TypeError, match="algorithm_state must be a mapping"):
        SlimeStart(0, None, [], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="objective of a non-empty state, and only of one"):
        SlimeStart(0, None, {"steps": 1}, None)
    with pytest.raises(ValueError, match="objective of a non-empty state, and only of one"):
        SlimeStart(0, "sft", {}, None)
    with pytest.raises(ValueError, match="algorithm_state must encode as JSON"):
        SlimeStart(0, "sft", {"steps": float("nan")}, None)
    with pytest.raises(TypeError, match="schedule_state must be a LearningRateScheduleState"):
        SlimeStart(0, None, {}, {"completed_steps": 1})  # type: ignore[arg-type]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ({"rollout_id": -1}, ValueError, "rollout_id must be a non-negative int"),
        ({"step": True}, ValueError, "step must be a positive int"),
        ({"step": 0}, ValueError, "step must be a positive int"),
        ({"next_schedule": LearningRateScheduleState(WARMUP, 1)}, ValueError, "before and after the rollout"),
        ({"objective": None, "algorithm_state": {"steps": 1}}, ValueError, "objective of a non-empty state"),
    ],
)
def test_a_slime_rollout_checks_its_values(tmp_path, values, error, message) -> None:
    rollout = {
        "rollout_id": 0,
        "step": 1,
        "schedule_state": None,
        "next_schedule": None,
        "objective": "sft",
        "algorithm_state": {"steps": 1},
    }
    model = tmp_path / "hf"
    model.mkdir()
    starts = tmp_path / "starts"
    with pytest.raises(error, match=message):
        write_rollout_start(starts, model, SlimeRound(**{**rollout, **values}), None, lora=False)
    assert not starts.exists() and not (model / PUBLISHED_START).exists()
    start, artifact = write_rollout_start(starts, model, SlimeRound(**rollout), None, lora=False)
    assert published_start(artifact) == str(start)
    assert SlimeStart.read(start) == SlimeStart(0, "sft", {"steps": 1}, None)


@pytest.mark.property
def test_distributed_step_counts_match_the_unpacked_samples_for_every_mask() -> None:
    # Two ranks use different numbers of microbatches and reorder their local rows.
    for tokens in product((0, 1, 3), repeat=6):
        left = rank_step_counts(tokens[:3], [[2], [0], [1]], [2, 1])
        right = rank_step_counts(tokens[3:], [[1, 0], [2]], [1, 1])
        counts = [a + b for a, b in zip(left, right, strict=True)]
        steps = ([tokens[i] for i in (0, 2, 3, 4)], [tokens[i] for i in (1, 5)])
        assert counts == [value for rows in steps for value in (len(rows), rows.count(0), sum(rows))]
        empty = next((i for i, rows in enumerate(steps) if not any(rows)), None)
        if empty is None:
            check_step_counts(counts, [2, 1])
        else:
            with pytest.raises(
                RuntimeError,
                match=f"optimizer step {empty} of the rollout trains nothing: it has {2 - empty} rollouts",
            ):
                check_step_counts(counts, [2, 1])


@pytest.mark.integration
def test_the_component_starts_its_workers_on_the_training_gpus_without_rollout_engines(tmp_path, build_calls) -> None:
    def publish(job_id, checkpoint):
        pytest.fail("no checkpoint during setup")

    component = start_slime_runner(settings(), *first_job(tmp_path), publish_checkpoint=publish)
    try:
        # Reef's retention options never reach Slime's parser.
        assert build_calls["arguments"] == ["--seq-length=4096"]
        assert build_calls["retention"] == RetentionSettings(policy="best_reward", max_storage_bytes=100 * 1024**3)
        assert build_calls["resources"] == {
            "ray_address": "ray://head:10001",
            "namespace": "test",
            "runtime_env": {
                "env_vars": {"CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": "0", "PYTHONPATH": "/repo"}
            },
            "place": True,
        }
        # The deployment's execution sections select the training executor.
        assert build_calls["execution"] == {"execution": {"training": "ray"}}
        assert build_calls["timeout"] == 43200.0
        # The workers train the loss family of the job's objective.
        assert component.args is build_calls["job_args"]
        assert (component.algorithm.loss_family, component.args.loss_type) == ("sft", "sft_loss")
        assert component.publish_checkpoint is publish
        assert component.train_timeout_s == 43200.0
        assert build_calls["events"] == ["start"]
    finally:
        component.close()
    assert build_calls["events"] == ["start", "close"]

    # Refuse a full-weight publisher before allocating a second pool for a LoRA job.
    build_calls["args"].megatron_lora_rank = 8
    with pytest.raises(ValueError, match="requires full weights"):
        start_slime_runner(settings(), *first_job(tmp_path), publish_checkpoint=publish)
    assert build_calls["events"] == ["start", "close"]


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(lease=st.uuids().map(lambda token: token.hex), gpus=st.integers(1, 8))
@example(lease="session-lease", gpus=2)
def test_driver_placement_changes_with_serving_and_detaches_even_if_workers_fail(lease, gpus):
    with worker_launch() as (tmp_path, build_calls, monkeypatch):
        events = build_calls["events"]

        class RolloutGroup:
            manager = "manager"
            placements = {"actor": "session-bundles", "critic": None, "rollout": "session-bundles"}

            @classmethod
            def start(cls, args, lease, *, serving_file=None):
                events.append(f"rollout-start:{lease}")
                return cls()

            def close(self):
                events.append("rollout-close")

        def record(args, root):
            # The component's save root records the session: the job's directory is in its jobs.
            assert root == tmp_path
            return lease

        monkeypatch.setattr(slime_runner, "SlimeRolloutGroup", RolloutGroup)
        monkeypatch.setattr(slime_runner, "serving_record", record)
        # The arguments give Slime's rollout engines GPUs.
        build_calls["args"].rollout_num_gpus = gpus
        with monkeypatch.context() as patch:
            patch.setattr(slime_runner, "SlimeRolloutGroup", None)
            standalone = start_slime_runner(settings(), *first_job(tmp_path))
            try:
                assert build_calls["resources"]["place"] is True and standalone.rollout_group is None
                assert "SGLANG_REEF_PLUGIN" not in build_calls["resources"]["runtime_env"]["env_vars"]
            finally:
                standalone.close()
        assert events == ["start", "close"]
        events.clear()
        component = start_slime_runner(settings(), *first_job(tmp_path), serving=True)
        try:
            # The session holds the GPUs: the driver places nothing and trains on the session's placements.
            assert build_calls["resources"]["place"] is False
            assert events == ["start", f"rollout-start:{lease}", "adopt:session-bundles"]
            assert build_calls["placement_groups"] == RolloutGroup.placements
            # The engines load Reef's SGLang plugin, which opens the weight-update session Slime's transfer needs.
            assert build_calls["resources"]["runtime_env"]["env_vars"]["SGLANG_REEF_PLUGIN"] == "1"
            assert build_calls["groups"][0].events == ["set_rollout_manager:manager"]
            assert isinstance(component.rollout_group, RolloutGroup)
        finally:
            component.close()
        # The workers release first; the driver then detaches from the session and closes its Ray session.
        assert events[-2:] == ["rollout-close", "close"]
        build_calls["group_error"] = True
        events.clear()
        with pytest.raises(RuntimeError, match="workers failed to start"):
            start_slime_runner(settings(), *first_job(tmp_path), serving=True)
        assert events == ["start", f"rollout-start:{lease}", "adopt:session-bundles", "rollout-close", "close"]

        def failed_detach(group):
            raise RuntimeError("could not detach")

        monkeypatch.setattr(RolloutGroup, "close", failed_detach)
        events.clear()
        with pytest.raises(RuntimeError, match="could not detach") as raised:
            start_slime_runner(settings(), *first_job(tmp_path), serving=True)
        assert "workers failed to start" in str(raised.value.__context__) and events[-1] == "close"


@pytest.mark.integration
@pytest.mark.parametrize("reason", ["scenario", "legacy", "interrupted", "configuration", "owner"])
def test_a_scenario_s_serving_session_replaces_the_session_of_another_scenario(tmp_path, monkeypatch, reason) -> None:
    running: set[str] = set()
    disposed: list[str] = []
    retired: list[str] = []
    monkeypatch.setattr(slime_runner, "serving_session", lambda args: f"rollout:{args.save}")
    monkeypatch.setattr(slime_runner, "serving_exists", lambda session: session in running)
    monkeypatch.setattr(slime_runner, "dispose_serving", lambda session, timeout_s: disposed.append(session))
    monkeypatch.setattr(slime_runner, "retire_lease", lambda lease, processes: retired.append(lease))
    monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
    math, code = SimpleNamespace(save="/roots/math/megatron"), SimpleNamespace(save="/roots/code/megatron")
    lease = slime_runner.serving_record(math, tmp_path)
    running.add("rollout:/roots/math/megatron")
    # The scenario's own session that still runs keeps its lease.
    assert slime_runner.serving_record(math, tmp_path) == lease and disposed == []
    record = read_json(tmp_path / SERVING_FILE)
    if reason == "legacy":
        del record["config_digest"]
    elif reason == "interrupted":
        record["needs_dispose"] = True
    elif reason == "configuration":
        record["config_digest"] = "obsolete"
    elif reason == "owner":
        running.clear()
    write_json(tmp_path / SERVING_FILE, record)
    next_args = code if reason == "scenario" else math
    other = slime_runner.serving_record(next_args, tmp_path)
    running.add(f"rollout:{next_args.save}")
    assert slime_runner.serving_record(next_args, tmp_path) == other
    assert other != lease and (disposed, retired) == (["rollout:/roots/math/megatron"], [lease])
    assert read_json(tmp_path / SERVING_FILE) == {
        "session": f"rollout:{next_args.save}",
        "lease": other,
        "config_digest": "digest-fixed",
    }


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    recorded=st.sampled_from(["rollout:own", "rollout:other"]),
    timeouts=st.integers(0, 5),
    old=st.uuids().map(lambda value: value.hex),
)
@example(recorded="rollout:own", timeouts=1, old="0" * 32)
@example(recorded="rollout:other", timeouts=1, old="0" * 32)
def test_only_successful_retirement_can_replace_a_recorded_lease(recorded, timeouts, old):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        record = {"session": recorded, "lease": old, "config_digest": "digest-fixed"}
        write_json(tmp_path / SERVING_FILE, record)
        retired: list[str] = []

        def retire(lease, nodes):
            # No new lease hides the old one before its processes ended.
            assert read_json(tmp_path / SERVING_FILE) == record
            retired.append(lease)
            if len(retired) <= timeouts:
                raise TimeoutError("a process did not end")

        monkeypatch.setattr(slime_runner, "serving_session", lambda args: "rollout:own")
        monkeypatch.setattr(slime_runner, "serving_exists", lambda session: False)
        monkeypatch.setattr(slime_runner, "dispose_serving", lambda session, timeout_s: None)
        monkeypatch.setattr(slime_runner, "retire_lease", retire)
        monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
        for _ in range(timeouts):
            with pytest.raises(TimeoutError):
                slime_runner.serving_record(SimpleNamespace(), tmp_path)
            assert read_json(tmp_path / SERVING_FILE) == record
        lease = slime_runner.serving_record(SimpleNamespace(), tmp_path)
        assert lease != record["lease"] and retired == [old] * (timeouts + 1)
        assert read_json(tmp_path / SERVING_FILE) == {
            "session": "rollout:own",
            "lease": lease,
            "config_digest": "digest-fixed",
        }


@pytest.mark.property
@hypothesis_settings(max_examples=9, deadline=None)
@given(failure=st.sampled_from([None, RuntimeError, SystemExit]), closes=st.integers(1, 5))
@example(failure=None, closes=1)
@example(failure=RuntimeError, closes=1)
@example(failure=SystemExit, closes=1)
def test_failed_start_reports_release_outcome_and_manual_close_never_retries(failure, closes):
    with worker_launch() as (tmp_path, calls, patch):
        calls["group_error"] = True
        error = None
        if failure:
            error = failure(15 if failure is SystemExit else "a node does not answer")

            def fail_to_close(resources):
                calls["events"].append("close")
                raise error

            patch.setattr(calls["resources_class"], "close", fail_to_close)

        with pytest.raises(failure or RuntimeError) as raised:
            start_slime_runner(settings(), *first_job(tmp_path))
        if error:
            assert raised.value is error and "workers failed to start" in str(error.__context__)
        else:
            assert "workers failed to start" in str(raised.value)
        assert calls["events"] == ["start", "close"]

        workers = slime_runner.SlimeWorkers()
        with pytest.raises(RuntimeError, match="workers failed to start"):
            workers.start(settings(), *first_job(tmp_path))
        if failure:
            with pytest.raises(failure):
                workers.close()
        for _ in range(closes):
            workers.close()
            assert workers.is_released is (failure is None)
            assert calls["events"] == ["start", "close"] * 2


@pytest.mark.property
def test_release_always_runs_in_reverse_order_and_reports_the_first_worker_failure(caplog):
    for client, critic_fails, actor_fails in product([None, RuntimeError, SystemExit], [False, True], [False, True]):
        with worker_launch() as (tmp_path, calls, patch):
            caplog.clear()
            workers = slime_runner.SlimeWorkers()
            job, directory = first_job(tmp_path)
            runner = workers.start(settings(), job, directory)
            actor, critic = calls["groups"]
            order = calls["events"]

            def close_client(order=order, client=client):
                order.append("client")
                if client:
                    raise client(15 if client is SystemExit else "the client did not close")

            def release(name, fail, order=order):
                order.append(name)
                if fail:
                    raise RuntimeError(f"{name} unavailable")

            patch.setattr(runner.algorithm, "close", close_client)
            patch.setattr(critic, "release", lambda failed=critic_fails: release("critic", failed))
            patch.setattr(actor, "release", lambda failed=actor_fails: release("actor", failed))
            if critic_fails or actor_fails:
                first = "critic" if critic_fails else "actor"
                with pytest.raises(RuntimeError, match=f"{first} unavailable"):
                    workers.close()
            elif client is SystemExit:
                with pytest.raises(SystemExit, match="15"):
                    workers.close()
            else:
                workers.close()
            workers.close()
            assert order == ["start", "client", "critic", "actor", "close"]
            assert workers.is_released is (not actor_fails and not critic_fails and client is not SystemExit)
            logged_failures = [str(record.exc_info[1]) for record in caplog.records if record.exc_info]
            assert ("the client did not close" in logged_failures) is (client is RuntimeError)
            with pytest.raises(RuntimeError, match="closed"):
                runner.submit(replace(job, job_id="late"))


@pytest.mark.property
@hypothesis_settings(max_examples=8, deadline=None)
@given(
    interrupted=st.sampled_from(["reservation of the GPUs", "start of the workers", "return of the runner"]),
    signum=st.integers(1, 31),
    closes=st.integers(2, 5),
)
@example(interrupted="reservation of the GPUs", signum=15, closes=2)
@example(interrupted="start of the workers", signum=15, closes=2)
@example(interrupted="return of the runner", signum=15, closes=2)
def test_interrupted_worker_start_preserves_the_signal_and_releases_only_once(interrupted, signum, closes):
    with worker_launch() as (tmp_path, build_calls, monkeypatch):
        target, name = {
            "reservation of the GPUs": (build_calls["resources_class"], "start"),
            "start of the workers": (slime_runner, "create_train_groups"),
            "return of the runner": (slime_runner.SlimeWorkers, "start"),
        }[interrupted]
        complete = getattr(target, name)

        def interrupt(*arguments, **options):
            complete(*arguments, **options)
            # SIGTERM raises SystemExit in the driver before the caller gets the result.
            raise SystemExit(signum)

        monkeypatch.setattr(target, name, interrupt)
        workers = slime_runner.SlimeWorkers()
        assert workers.is_released
        with pytest.raises(SystemExit) as raised:
            workers.start(settings(), *first_job(tmp_path))
        assert not workers.is_released and build_calls["events"] == ["start"]
        assert raised.value.code == signum
        for _ in range(closes):
            workers.close()
        assert workers.is_released and build_calls["events"] == ["start", "close"]


@pytest.mark.property
@hypothesis_settings(max_examples=24, deadline=None)
@given(
    name=st.sampled_from(["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "SLIME_ENABLE_EXPANDABLE_SEGMENTS"]),
    source=st.sampled_from(["inherited", "worker", "overridden"]),
    offloaded=st.booleans(),
    grad_copy=st.booleans(),
    param_copy=st.booleans(),
)
@example(name="PYTORCH_CUDA_ALLOC_CONF", source="inherited", offloaded=True, grad_copy=False, param_copy=False)
@example(
    name="SLIME_ENABLE_EXPANDABLE_SEGMENTS", source="inherited", offloaded=True, grad_copy=False, param_copy=False
)
@example(name="PYTORCH_ALLOC_CONF", source="worker", offloaded=True, grad_copy=False, param_copy=False)
@example(name="PYTORCH_CUDA_ALLOC_CONF", source="inherited", offloaded=False, grad_copy=False, param_copy=False)
@example(name="PYTORCH_CUDA_ALLOC_CONF", source="inherited", offloaded=True, grad_copy=True, param_copy=True)
@example(name="PYTORCH_CUDA_ALLOC_CONF", source="overridden", offloaded=True, grad_copy=False, param_copy=False)
@example(name="PYTORCH_ALLOC_CONF", source="worker", offloaded=True, grad_copy=False, param_copy=True)
@example(name="SLIME_ENABLE_EXPANDABLE_SEGMENTS", source="inherited", offloaded=True, grad_copy=True, param_copy=False)
def test_worker_allocator_overrides_and_each_buffer_backup_control_admission(
    name, source, offloaded, grad_copy, param_copy
):
    with worker_launch() as (tmp_path, calls, patch):
        enabled, disabled = (
            ("1", "0")
            if name == "SLIME_ENABLE_EXPANDABLE_SEGMENTS"
            else ("expandable_segments:True", "max_split_size_mb:512")
        )
        args = calls["args"]
        args.offload_train = offloaded
        args.disable_grad_buffers_cpu_backup = not grad_copy
        args.disable_param_buffers_cpu_backup = not param_copy
        if source != "worker":
            patch.setenv(name, enabled)
        if source != "inherited":
            args.train_env_vars = {name: disabled if source == "overridden" else enabled}
        if source == "overridden" or not offloaded or (grad_copy and param_copy):
            start_slime_runner(settings(), *first_job(tmp_path)).close()
            assert calls["events"] == ["start", "close"]
        else:
            origin = "--train-env-vars" if source == "worker" else "the environment"
            reason = re.escape(f"cannot use expandable segments ({name}={enabled} in {origin})")
            with pytest.raises(ValueError, match=reason):
                slime_component.SlimeTrainingComponent(settings())
            with pytest.raises(ValueError, match=reason):
                start_slime_runner(settings(), *first_job(tmp_path))
            assert not calls["events"]
