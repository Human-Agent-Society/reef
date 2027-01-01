from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.core.artifact_selection import ArtifactSelection
from reef.core.work.training import ExperimentRun
from reef.observability.base import TrainFromExperimentEvent, TrainingExperimentContext, TrainingExperimentEvent
from reef.observability.operations import OperationMetrics
from reef.observability.wandb import WandbExperimentTracker, WandbSettings


class _StubRun:
    def __init__(self, *, fail_log: bool = False, config=None) -> None:
        self.fail_log = fail_log
        self.config = _StubConfig(config or {})
        self.defined: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.logged: list[tuple[dict[str, object], int | None]] = []
        self.summary: dict[str, object] = {}
        self.artifacts: list[object] = []
        self.finished = False
        # The order of artifact logging and finishing, which a test of close reads.
        self.calls: list[str] = []
        # An offline run has no page yet; an online run gives its page.
        self.url: str | None = None

    def define_metric(self, *args, **kwargs) -> None:
        self.defined.append((args, kwargs))

    def log(self, metrics, *, step=None) -> None:
        if self.fail_log:
            raise ConnectionError("offline test failure")
        self.logged.append((dict(metrics), step))

    def log_artifact(self, artifact) -> None:
        self.calls.append("log_artifact")
        self.artifacts.append(artifact)

    def finish(self) -> None:
        self.calls.append("finish")
        self.finished = True


class _StubArtifact:
    def __init__(self, *, name: str, type: str) -> None:
        self.name = name
        self.files: dict[str, str] = {}

    def add_dir(self, directory: str) -> None:
        self.files = {path.name: path.read_text() for path in Path(directory).iterdir()}


class _StubClient:
    Artifact = _StubArtifact

    def __init__(self, *, fail_init: bool = False, fail_log: bool = False) -> None:
        self.fail_init = fail_init
        self.fail_log = fail_log
        self.init_calls: list[dict[str, object]] = []
        self.runs: list[_StubRun] = []

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        if self.fail_init:
            raise ConnectionError("offline test failure")
        run = _StubRun(fail_log=self.fail_log, config=kwargs.get("config"))
        self.runs.append(run)
        return run


class _StubConfig(dict):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.updates = 0

    def update(self, *args, allow_val_change=False, **kwargs) -> None:
        del allow_val_change
        self.updates += 1
        super().update(*args, **kwargs)


def _context(
    *,
    scenario: str = "math",
    commit_number: int = 7,
    run_segment: int = 0,
    run_step: int = 0,
) -> TrainingExperimentContext:
    return TrainingExperimentContext(
        scenario=scenario,
        recipe="openclawrl",
        commit_number=commit_number,
        source_artifacts=ArtifactSelection({"weights": "artifact:7"}),
        run_segment=run_segment,
        run_step=run_step,
        backend="ExampleTrainingBackend",
    )


def _event(
    *,
    scenario: str = "math",
    commit_number: int = 7,
    run_segment: int = 0,
    run_step: int = 0,
) -> TrainingExperimentEvent:
    return TrainingExperimentEvent(
        context=_context(scenario=scenario, commit_number=commit_number, run_segment=run_segment, run_step=run_step),
        produced_artifacts=ArtifactSelection({"weights": "artifact:8"}),
        metrics={"train/loss": 0.25, "reward": 0.8, "selection": {"score": 1.0, "label": "ok"}},
        outcome="committed",
        training_job_id="job-7",
    )


def _tracker(client: _StubClient, **overrides) -> WandbExperimentTracker:
    values = {
        "enabled": True,
        "project": "reef-tests",
        "entity": "has",
        "group_prefix": "pg",
        "name_prefix": "smoke",
        "tags": ("cpu", "stub"),
        "mode": "offline",
    }
    values.update(overrides)
    return WandbExperimentTracker(
        WandbSettings(**values),
        model="Qwen/test",
        training_config={
            "global_batch_size": 2,
            "lr": 1e-6,
            "slime_flags": "--wandb-key secret",
            "api_token": "secret",
        },
        client=client,
    )


@pytest.mark.integration
def test_upload_checkpoints_reads_the_committed_snapshot_from_the_artifact_store(tmp_path: Path) -> None:
    """The process that commits holds no checkpoint file, so the tracker uploads the files of the committed
    snapshot, which it reads from the artifact store; without ``upload_checkpoints`` it reads none."""
    backend = InMemoryRepositoryBackend("math", directory=tmp_path / "store")
    files = tmp_path / "checkpoint"
    files.mkdir()
    (files / "weights.txt").write_text("w1")
    committed = backend.register(Artifact.local(files), metadata={})
    event = dataclasses.replace(_event(), checkpoint=Artifact(committed, backend))

    quiet = _StubClient()
    _tracker(quiet).record(event)
    assert quiet.runs[0].artifacts == []

    client = _StubClient()
    tracker = _tracker(client, upload_checkpoints=True)
    tracker.record(event)
    tracker.close()
    (uploaded,) = client.runs[0].artifacts
    assert uploaded.name.startswith("reef-checkpoint-")
    assert uploaded.files == {"weights.txt": "w1"}


# Fixes: ae4a92b43
@pytest.mark.unit
@settings(max_examples=16, deadline=None)
@given(st.lists(st.booleans(), min_size=2, max_size=9))
@example([False, False])
@example([False, True, False])
@example([True, False, False, False])
@example([False, False, True])
@example([True, False, True, True, False])
def test_the_checkpoints_of_one_job_are_logged_in_the_order_of_their_commits(failures: list[bool]) -> None:
    """Read the first checkpoint last. Every successful upload must appear once in commit order,
    even across adjacent failures or failure of the first or last checkpoint."""
    with TemporaryDirectory() as directory:
        check_checkpoint_order(Path(directory), failures)


def check_checkpoint_order(tmp_path: Path, failures: list[bool]) -> None:
    count = len(failures)
    failing = {f"w{i}" for i, fail in enumerate(failures, 1) if fail}
    logged = [f"w{i}" for i, fail in enumerate(failures, 1) if not fail]
    checkpoints = []
    for number in range(1, count + 1):
        # One store for each checkpoint: a memory store keeps one snapshot.
        backend = InMemoryRepositoryBackend("math", directory=tmp_path / f"store-{number}")
        files = tmp_path / f"checkpoint-{number}"
        files.mkdir()
        (files / "weights.txt").write_text(f"w{number}")
        checkpoints.append(Artifact(backend.register(Artifact.local(files), metadata={}), backend))
    first_read = threading.Event()
    last_read = threading.Event()

    class GatedArtifact(_StubArtifact):
        """Reads the files of the first checkpoint only once ``first_read`` is set, and fails for ``failing``."""

        def add_dir(self, directory: str) -> None:
            super().add_dir(directory)
            text = self.files["weights.txt"]
            if text == "w1":
                assert first_read.wait(10)
            if text == f"w{count}":
                last_read.set()
            if text in failing:
                raise OSError("the checkpoint files could not be read")

    client = _StubClient()
    client.Artifact = GatedArtifact
    tracker = _tracker(client, upload_checkpoints=True)
    try:
        for number, checkpoint in enumerate(checkpoints):
            tracker.record(dataclasses.replace(_event(commit_number=7 + number), checkpoint=checkpoint))
        assert last_read.wait(10)
        # One of the two reader threads waits for first_read. The other must have
        # finished all later reads and their completion callbacks before this sentinel runs.
        assert tracker.upload_executor is not None
        tracker.upload_executor.submit(lambda: None).result(timeout=10)
        assert client.runs[0].artifacts == []
    finally:
        first_read.set()
        tracker.close()
    assert [artifact.files["weights.txt"] for artifact in client.runs[0].artifacts] == logged
    assert tracker.upload_queues == {} and tracker.logging_names == set()


@pytest.mark.integration
def test_a_long_run_of_checkpoints_behind_a_slow_one_is_all_logged(tmp_path: Path) -> None:
    """Many checkpoints of one job read while the first is still read are all logged once it ends, in order, and the
    tracker closes: the versions are logged in a loop, not in a chain of callbacks."""
    checkpoints = []
    for number in (1, 2):
        backend = InMemoryRepositoryBackend("math", directory=tmp_path / f"store-{number}")
        files = tmp_path / f"checkpoint-{number}"
        files.mkdir()
        (files / "weights.txt").write_text(f"w{number}")
        checkpoints.append(Artifact(backend.register(Artifact.local(files), metadata={}), backend))
    first_read = threading.Event()

    class GatedArtifact(_StubArtifact):
        def add_dir(self, directory: str) -> None:
            super().add_dir(directory)
            if self.files == {"weights.txt": "w1"}:
                assert first_read.wait(10)

    client = _StubClient()
    client.Artifact = GatedArtifact
    tracker = _tracker(client, upload_checkpoints=True)
    tracker.record(dataclasses.replace(_event(commit_number=7), checkpoint=checkpoints[0]))
    for number in range(3000):
        tracker.record(dataclasses.replace(_event(commit_number=8 + number), checkpoint=checkpoints[1]))
    first_read.set()
    closing_thread = threading.Thread(target=tracker.close, daemon=True)
    closing_thread.start()
    closing_thread.join(60)
    assert not closing_thread.is_alive(), "an upload never ended, so close waits for ever"
    assert [artifact.files["weights.txt"] for artifact in client.runs[0].artifacts] == ["w1"] + ["w2"] * 3000


@pytest.mark.integration
def test_generic_wandb_provider_records_committed_backend_event() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    event = _event()

    correlation = tracker.correlation_metrics(event.context)
    assert client.init_calls == []
    tracker.record(event)

    assert correlation == {
        "experiment/provider": "wandb",
        "experiment/project": "reef-tests",
        "experiment/group": "pg/math",
        "experiment/run_id": client.init_calls[0]["id"],
        "experiment/entity": "has",
    }
    init = client.init_calls[0]
    assert init["mode"] == "offline"
    assert init["resume"] == "allow"
    assert init["reinit"] == "create_new"
    assert init["settings"] == {"console": "off"}
    assert init["group"] == "pg/math"
    assert init["name"] == "smoke-segment-0"
    assert init["config"] == {
        "reef": {
            "scenario": "math",
            "recipe": "openclawrl",
            "backend": "ExampleTrainingBackend",
            "model": "Qwen/test",
            "run_segment": 0,
            "source_artifact_ids": {"weights": "artifact:7"},
        },
        "training": {"global_batch_size": 2, "lr": 1e-6},
    }
    assert client.runs[0].config["reef"]["backend"] == "ExampleTrainingBackend"
    logged, step = client.runs[0].logged[0]
    assert step is None
    assert logged["train/step"] == 0
    assert logged["reef/commit_number"] == 7
    assert logged["train/loss"] == pytest.approx(0.25)
    assert logged["selection/score"] == pytest.approx(1.0)
    assert "selection/label" not in logged
    assert logged["reef/source_artifact_ids"] == {"weights": "artifact:7"}
    assert logged["reef/produced_artifact_ids"] == {"weights": "artifact:8"}
    assert logged["reef/training_job_id"] == "job-7"
    assert client.runs[0].artifacts == []

    tracker.close()
    assert client.runs[0].finished is True


@pytest.mark.integration
def test_run_identity_is_stable_across_restart_and_separate_per_scenario() -> None:
    scenarios = ("math", "coding", "math2")
    previous = {}
    for order in (scenarios, scenarios[::-1]):
        client = _StubClient()
        tracker = _tracker(client)
        try:
            for index, scenario in enumerate(order):
                tracker.record(_event(scenario=scenario, commit_number=7 + index))
                tracker.record(_event(scenario=scenario, commit_number=10 + index, run_step=1))
        finally:
            tracker.close()
        assert len(client.init_calls) == len(order)
        assert all(call["resume"] == "allow" for call in client.init_calls)
        identities = {call["group"]: call["id"] for call in client.init_calls}
        assert set(identities) == {f"pg/{name}" for name in scenarios}
        assert len(set(identities.values())) == len(order)
        if previous:
            assert identities == previous
        previous = identities


@pytest.mark.integration
def test_train_from_finishes_one_curve_and_next_commit_starts_another_run() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    tracker.record(_event(commit_number=7, run_segment=0, run_step=3))
    first_run = client.runs[0]

    tracker.record_train_from(
        TrainFromExperimentEvent(
            scenario="math",
            recipe="openclawrl",
            commit_number=8,
            run_segment=0,
            start_artifacts=_context().source_artifacts,
        )
    )

    assert first_run.finished is True
    assert first_run.summary["reef/ended_by"] == "train_from"
    assert first_run.summary["reef/train_from_commit_number"] == 8
    tracker.record(_event(commit_number=9, run_segment=8, run_step=0))

    assert len(client.runs) == 2
    assert client.init_calls[0]["group"] == client.init_calls[1]["group"] == "pg/math"
    assert client.init_calls[0]["id"] != client.init_calls[1]["id"]
    assert client.init_calls[1]["name"] == "smoke-segment-8"
    assert client.runs[1].logged[0][1] is None


@pytest.mark.integration
def test_recipe_and_stage_share_the_scenario_logger_without_wandb_imports() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    logger = tracker.bind_scenario(
        scenario="math",
        recipe="openclawrl",
        source_artifacts=_context().source_artifacts,
        run_segment=0,
    )

    assert client.init_calls == []
    logger.log({"accepted": 2, "quality": {"mean": 0.75}, "label": "ignored"}, namespace="stage")
    logger.log({"temperature": 0.6}, namespace="recipe")

    assert len(client.runs) == 1
    stage, stage_step = client.runs[0].logged[0]
    recipe, recipe_step = client.runs[0].logged[1]
    assert stage_step is None and recipe_step is None
    assert stage == {
        "stage/event": 0,
        "stage/accepted": 2,
        "stage/quality/mean": pytest.approx(0.75),
    }
    assert recipe == {"recipe/event": 0, "recipe/temperature": pytest.approx(0.6)}

    tracker.record_train_from(
        TrainFromExperimentEvent(
            scenario="math",
            recipe="openclawrl",
            commit_number=8,
            run_segment=0,
            start_artifacts=_context().source_artifacts,
        )
    )
    logger.log({"accepted": 1}, namespace="stage")

    assert len(client.runs) == 2
    assert client.init_calls[1]["name"] == "smoke-segment-8"
    assert client.runs[1].logged[0][0]["stage/event"] == 0


@pytest.mark.integration
def test_disabled_and_failed_tracking_never_fail_training() -> None:
    disabled_client = _StubClient(fail_init=True)
    disabled = WandbExperimentTracker(
        WandbSettings(enabled=True, mode="disabled"),
        model=None,
        training_config={},
        client=disabled_client,
    )
    disabled.record(_event())
    assert disabled.correlation_metrics(_context()) == {}
    assert disabled_client.init_calls == []

    failing_client = _StubClient(fail_init=True)
    failing = _tracker(failing_client, mode="online")
    failing.record(_event())
    failing.record(_event(commit_number=8))
    assert len(failing_client.init_calls) == 1

    logging_client = _StubClient(fail_log=True)
    logging_tracker = _tracker(logging_client)
    logging_tracker.record(_event())
    assert len(logging_client.init_calls) == 1
    context = _context()
    component_logger = logging_tracker.bind_scenario(
        scenario=context.scenario,
        recipe=context.recipe,
        source_artifacts=context.source_artifacts,
        run_segment=0,
    )
    component_logger.log({"training/error": 1}, namespace="operations")
    assert logging_client.runs[0].logged == []


@pytest.mark.property
def test_config_surface_is_generic_and_rejects_credentials() -> None:
    assert WandbSettings.from_mapping(None).active is False
    assert WandbSettings.from_mapping({}).active is False
    default_group = WandbExperimentTracker(
        WandbSettings(enabled=True, mode="offline"),
        model=None,
        training_config={},
        client=_StubClient(),
    ).correlation_metrics(_context())
    assert default_group["experiment/group"] == "math"

    settings = service_config_from_mapping(
        {
            "reef": {},
            "observability": {
                "wandb": {
                    "enabled": True,
                    "project": "reef-smoke",
                    "tags": ["baseline", "cpu", "baseline"],
                    "mode": "offline",
                }
            },
        }
    )
    config = WandbSettings.from_mapping(settings.wandb_config)
    assert config.project == "reef-smoke"
    assert config.tags == ("baseline", "cpu")
    assert config.active is True

    with pytest.raises(ValueError, match=r"observability\.wandb does not take api_key;"):
        WandbSettings.from_mapping({"enabled": True, "api_key": "must-not-be-accepted"})
    with pytest.raises(ValueError, match=r"observability\.wandb does not take group, name;"):
        WandbSettings.from_mapping({"group": "legacy", "name": "legacy"})
    assert WandbSettings.from_mapping({"enabled": True, "mode": " "}).mode == "online"
    for group in ("group_prefix", "group-prefix"):
        for name in ("name_prefix", "name-prefix"):
            for upload in ("upload_checkpoints", "upload-checkpoints"):
                settings = WandbSettings.from_mapping({group: "g", name: "n", upload: True})
                assert (settings.group_prefix, settings.name_prefix, settings.upload_checkpoints) == ("g", "n", True)
    hyphens = WandbSettings.from_mapping({"group-prefix": "g", "name-prefix": "n", "upload-checkpoints": True})
    assert (hyphens.group_prefix, hyphens.name_prefix, hyphens.upload_checkpoints) == ("g", "n", True)
    with pytest.raises(ValueError, match=r"observability\.wandb names name-prefix twice, in both spellings"):
        WandbSettings.from_mapping({"name-prefix": "a", "name_prefix": "a"})
    with pytest.raises(ValueError, match="tags must be a list of strings"):
        WandbSettings.from_mapping({"tags": "baseline"})
    # The constructor checks the same conditions as the section reader.
    with pytest.raises(ValueError, match="mode must be online, offline, or disabled"):
        WandbSettings(mode="dryrun")


@pytest.mark.integration
def test_wandb_logs_every_optimizer_step_of_a_job_before_the_job_row() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    first = dataclasses.replace(
        _event(commit_number=1, run_step=0),
        metrics={
            "train/loss": 0.25,
            # Slime's own "train/step" is not monotonic when rollouts have varying step counts, so no row takes it.
            "train/step": 76,
            "train_steps": [{"train/loss": 0.5, "train/step": 76}, {"train/loss": 0.4, "train/step": 1}],
        },
    )
    second = dataclasses.replace(
        _event(commit_number=2, run_step=1),
        metrics={
            "train/loss": 0.2,
            "train/step": 76,
            "train_steps": [{"train/loss": 0.3}, {"train/loss": 0.25}, {"train/loss": 0.22}],
        },
    )

    tracker.record(first)
    tracker.record(second)

    run = client.runs[0]
    rows = [metrics for metrics, _ in run.logged]
    step_rows = [row for row in rows if "step/step" in row]
    job_rows = [row for row in rows if "train/step" in row]
    # Two jobs, five optimizer steps in a run-wide sequence, each job's rows before its summary row.
    assert [row["step/step"] for row in step_rows] == [0, 1, 2, 3, 4]
    assert [row["step/loss"] for row in step_rows] == pytest.approx([0.5, 0.4, 0.3, 0.25, 0.22])
    assert [row["reef/commit_number"] for row in step_rows] == [1, 1, 2, 2, 2]
    assert [row["train/step"] for row in job_rows] == [0, 1]
    assert rows.index(job_rows[0]) == 2 and rows.index(job_rows[1]) == 6
    assert "train_steps" not in job_rows[0] and "step/loss" not in job_rows[0]
    assert run.summary["reef/optimizer_steps"] == 5
    assert (("step/*",), {"step_metric": "step/step"}) in run.defined


@pytest.mark.integration
def test_wandb_optimizer_step_counter_resumes_from_the_run_summary() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    tracker.record(_event(commit_number=1))  # initializes the run
    client.runs[0].summary["reef/optimizer_steps"] = 40  # a resumed run that logged 40 steps before restart

    tracker.record(
        dataclasses.replace(_event(commit_number=2, run_step=1), metrics={"train_steps": [{"train/loss": 0.1}]})
    )

    step_rows = [m for m, _ in client.runs[0].logged if "step/step" in m]
    assert [row["step/step"] for row in step_rows] == [40]
    assert client.runs[0].summary["reef/optimizer_steps"] == 41


def test_operational_metrics_use_wall_time_without_advancing_the_training_axis() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    context = _context()
    scenario_logger = tracker.bind_scenario(
        scenario=context.scenario,
        recipe=context.recipe,
        source_artifacts=context.source_artifacts,
        run_segment=0,
    )
    before = time.time()
    for waiting in (2, 3):
        scenario_logger.log({"records/unread_count": waiting, "time_seconds": -1}, namespace="operations")
    run = client.runs[0]
    rows = [metrics for metrics, _ in run.logged]
    assert [row["operations/records/unread_count"] for row in rows] == [2, 3]
    assert all(before <= row["operations/time_seconds"] <= time.time() for row in rows)
    assert all("train/step" not in row and "reef/commit_number" not in row for row in rows)
    assert (("operations/*",), {"step_metric": "operations/time_seconds"}) in run.defined
    tracker.record_train_from(
        TrainFromExperimentEvent(
            scenario=context.scenario,
            recipe=context.recipe,
            commit_number=8,
            run_segment=0,
            start_artifacts=context.source_artifacts,
        )
    )
    scenario_logger.log({"records/unread_count": 0}, namespace="operations")
    assert run.finished
    assert len(run.logged) == 2
    assert client.runs[1].logged[0][0]["operations/event"] == 0
    assert tracker.operational_metrics_enabled
    assert not _tracker(_StubClient(), enabled=False).operational_metrics_enabled


def test_operation_measurements_remain_readable_and_preserve_failures() -> None:
    metrics = OperationMetrics(("weight_sync",))
    with pytest.raises(ConnectionError), metrics.measure("weight_sync"):
        assert metrics.snapshot()["weight_sync/active"] == 1
        assert metrics.snapshot()["weight_sync/elapsed_seconds"] >= 0
        raise ConnectionError("transfer failed")
    failed = metrics.snapshot()
    assert failed["weight_sync/active"] == 0
    assert failed["weight_sync/failed_total"] == 1
    assert failed["weight_sync/completed_total"] == 0
    with metrics.measure("weight_sync"):
        pass
    recovered = metrics.snapshot()
    assert recovered["weight_sync/failed_total"] == 1
    assert recovered["weight_sync/completed_total"] == 1
    assert recovered["weight_sync/duration_seconds_total"] >= failed["weight_sync/duration_seconds_total"]


@pytest.mark.integration
def test_a_component_trainers_metrics_keep_their_own_names() -> None:
    """Two trainers of one scenario log into one run; a step says whose it is and its metrics carry the name."""
    client = _StubClient()
    tracker = _tracker(client)
    event = _event()
    event = dataclasses.replace(event, context=dataclasses.replace(event.context, component="harness"))
    tracker.record(event)
    run = client.runs[0]
    logged, _ = run.logged[0]
    assert logged["harness/train/loss"] == pytest.approx(0.25)
    assert "train/loss" not in logged
    assert logged["reef/component"] == "harness"
    assert logged["train/step"] == 0 and logged["reef/commit_number"] == 7
    # The component's metrics sit on the run's train/step axis, and the config names each trainer's backend.
    assert (("harness/*",), {"step_metric": "train/step"}) in run.defined
    assert run.config["reef"]["backend"] is None
    assert run.config["reef"]["components"] == {"harness": {"backend": "ExampleTrainingBackend"}}
    weights = dataclasses.replace(
        event,
        context=dataclasses.replace(event.context, component="weights", backend="WeightsBackend"),
    )
    tracker.record(weights)
    tracker.record(weights)
    assert run.defined.count((("harness/*",), {"step_metric": "train/step"})) == 1
    assert run.defined.count((("weights/*",), {"step_metric": "train/step"})) == 1
    assert run.config["reef"]["components"] == {
        "harness": {"backend": "ExampleTrainingBackend"},
        "weights": {"backend": "WeightsBackend"},
    }
    # Optimizer step rows keep the component too, on the component's own counter.
    stepped = dataclasses.replace(weights, metrics={**weights.metrics, "train_steps": [{"train/loss": 0.9}]})
    tracker.record(stepped)
    step_rows = [row for row, _ in run.logged if "weights/step/loss" in row]
    assert step_rows == [{"weights/step/loss": 0.9, "weights/step/step": 0, "reef/commit_number": 7}]
    assert run.summary["reef/weights/optimizer_steps"] == 1 and "reef/optimizer_steps" not in run.summary
    # The step key is bound exactly, once: a second glob under the prefix would overlap weights/* in W&B.
    assert (("weights/step/step",), {}) in run.defined
    assert run.defined.count((("weights/step/loss",), {"step_metric": "weights/step/step"})) == 1
    assert not any(args == ("weights/step/*",) for args, _ in run.defined)
    tracker.record(stepped)
    assert run.defined.count((("weights/step/loss",), {"step_metric": "weights/step/step"})) == 1
    # A definition the client refuses is tried once, and the rows are logged anyway.
    refused = dataclasses.replace(stepped, metrics={**weights.metrics, "train_steps": [{"train/reward": 0.5}]})
    original = run.define_metric

    def refuse(*args, **kwargs):
        if args == ("weights/step/reward",):
            raise ValueError("refused")
        original(*args, **kwargs)

    run.define_metric = refuse
    tracker.record(refused)
    tracker.record(refused)
    reward_rows = [row for row, _ in run.logged if "weights/step/reward" in row]
    assert [row["weights/step/step"] for row in reward_rows] == [2, 3]
    assert run.summary["reef/weights/optimizer_steps"] == 4
    tracker.close()


def test_the_run_of_a_context_is_named_with_its_page_while_the_run_is_open() -> None:
    client = _StubClient()
    tracker = _tracker(client)
    assert tracker.experiment_run(_context()) is None
    tracker.record(_event())
    run_id = client.init_calls[0]["id"]
    # An offline run gives no URL: the page is where the run is once it is synced, under the configured entity.
    assert tracker.experiment_run(_context()) == ExperimentRun(
        "wandb", "reef-tests", run_id, "has", f"https://wandb.ai/has/reef-tests/runs/{run_id}"
    )
    client.runs[0].url = f"https://wandb.ai/has-team/reef-tests/runs/{run_id}"
    assert tracker.experiment_run(_context()).url == client.runs[0].url

    no_entity = _tracker(_StubClient(), entity=None)
    no_entity.record(_event())
    assert no_entity.experiment_run(_context()).url is None
    disabled = _tracker(_StubClient(), enabled=False)
    disabled.record(_event())
    assert disabled.experiment_run(_context()) is None
    failed = _tracker(_StubClient(fail_init=True))
    failed.record(_event())
    assert failed.experiment_run(_context()) is None


@pytest.mark.integration
def test_initialize_run_releases_console_writes_and_disables_wandb_console(monkeypatch) -> None:
    import io
    import sys

    wandb = pytest.importorskip("wandb")
    console_capture = pytest.importorskip("wandb.sdk.lib.console_capture")

    stdout = io.StringIO()
    stderr = io.StringIO()
    original_stdout_write = stdout.write
    original_stderr_write = stderr.write
    console_capture._patch(stdout, {})
    console_capture._patch(stderr, {})
    assert stdout.write.__code__.co_name == "write_with_callbacks"
    assert stderr.write.__code__.co_name == "write_with_callbacks"
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    init_calls: list[dict[str, object]] = []
    writes_during_init: list[tuple[object, object]] = []

    def fake_init(**kwargs):
        writes_during_init.append((sys.stdout.write, sys.stderr.write))
        init_calls.append(kwargs)
        return _StubRun(config=kwargs.get("config"))

    monkeypatch.setattr(wandb, "init", fake_init)
    tracker = WandbExperimentTracker(
        WandbSettings(enabled=True, project="reef-tests", mode="offline"),
        model="Qwen/test",
        training_config={},
    )
    tracker.record(_event())

    assert writes_during_init == [(original_stdout_write, original_stderr_write)]
    assert stdout.write == original_stdout_write
    assert stderr.write == original_stderr_write
    assert init_calls[0]["settings"] == {"console": "off"}


# Fixes: 39edda0b9, 5e6bd2e6f
@pytest.mark.unit
@settings(max_examples=18, deadline=None)
@given(
    st.lists(st.sampled_from(["stdout", "stderr"]), unique=True),
    st.lists(st.sampled_from(["math", "code", "writing", "reading"]), min_size=1, max_size=8),
)
@example(["stdout"], ["math", "code"])
@example(["stderr"], ["math", "code"])
@example(["stdout", "stderr"], ["math", "code"])
@example([], ["math", "code", "math"])
def test_initialization_detaches_the_console_before_any_run_and_keeps_it_detached(patched, scenarios):
    with pytest.MonkeyPatch.context() as monkeypatch:
        check_console_writes(monkeypatch, patched, scenarios)


def check_console_writes(monkeypatch, patched, scenarios):
    """Simulate the two stream wrappers installed on SDK import, including a partially captured console."""
    import io
    import sys
    from types import ModuleType

    def capture(orig_write):
        def write_with_callbacks(text):
            callbacks.append(text)
            return orig_write(text)

        return write_with_callbacks

    callbacks = []
    streams = {name: io.StringIO() for name in ("stdout", "stderr")}
    original = {name: stream.write for name, stream in streams.items()}
    for name, stream in streams.items():
        monkeypatch.setattr(sys, name, stream)
        if name in patched:
            stream.write = capture(stream.write)

    class Client(_StubClient):
        def init(self, **kwargs):
            for stream in streams.values():
                stream.write("initializing")
            return super().init(**kwargs)

    client = Client()
    sdk = ModuleType("wandb")
    sdk.init = client.init
    lib = ModuleType("wandb.sdk.lib")
    lib.console_capture = ModuleType("wandb.sdk.lib.console_capture")
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    monkeypatch.setitem(sys.modules, "wandb.sdk.lib", lib)
    tracker = WandbExperimentTracker(WandbSettings(enabled=True, mode="offline"), model=None, training_config={})
    try:
        for number, scenario in enumerate(scenarios, 7):
            tracker.record(_event(scenario=scenario, commit_number=number))
            assert {name: stream.write for name, stream in streams.items()} == original
        runs = len(set(scenarios))
        assert [call["settings"] for call in client.init_calls] == [{"console": "off"}] * runs
        assert callbacks == []
        assert all(stream.getvalue() == "initializing" * runs for stream in streams.values())
    finally:
        tracker.close()


@pytest.mark.integration
def test_load_client_releases_console_writes_after_importing_wandb(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from reef.observability import wandb as wandb_module

    events: list[str] = []
    fake_wandb = types.ModuleType("wandb")
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setattr(wandb_module, "release_console_writes", lambda: events.append("released"))
    tracker = WandbExperimentTracker(WandbSettings(enabled=True, mode="offline"), model=None, training_config={})
    assert tracker._load_client() is fake_wandb
    assert events == ["released"]


@pytest.mark.integration
def test_blocking_init_on_one_scenario_does_not_block_another_and_skips_unchanged_config() -> None:
    import threading

    init_started = threading.Event()
    release_init = threading.Event()

    class BlockingClient(_StubClient):
        def init(self, **kwargs):
            if kwargs["group"] == "pg/slow":
                init_started.set()
                assert release_init.wait(timeout=5.0)
            return super().init(**kwargs)

    client = BlockingClient()
    tracker = _tracker(client)
    slow_thread = threading.Thread(target=tracker.record, args=(_event(scenario="slow"),))
    slow_thread.start()
    fast_event = _event(scenario="fast")

    def record_fast() -> None:
        tracker.record(fast_event)
        tracker.record(_event(scenario="fast", commit_number=8, run_step=1))

    fast_thread = threading.Thread(target=record_fast)
    try:
        assert init_started.wait(timeout=5.0)
        # The fast scenario's records end while the slow scenario's initialization still waits.
        fast_thread.start()
        fast_thread.join(timeout=5.0)
        assert not fast_thread.is_alive(), "the slow scenario's initialization blocked another scenario"
        assert tracker.experiment_run(fast_event.context) is not None
    finally:
        release_init.set()
        slow_thread.join(timeout=5.0)
        fast_thread.join(timeout=5.0)
    assert not slow_thread.is_alive()
    groups = [call["group"] for call in client.init_calls]
    assert sorted(groups) == ["pg/fast", "pg/slow"], "the slow scenario's run started too"
    fast_run = next(
        run for run, call in zip(client.runs, client.init_calls, strict=True) if call["group"] == "pg/fast"
    )
    assert fast_run.config.updates == 0


def test_a_namespace_write_that_waits_beside_a_train_from_never_reopens_the_finished_run() -> None:
    import threading

    client = _StubClient()
    tracker = _tracker(client)
    context = _context()
    scenario_logger = tracker.bind_scenario(
        scenario=context.scenario,
        recipe=context.recipe,
        source_artifacts=context.source_artifacts,
        run_segment=0,
    )
    picked = threading.Event()
    release = threading.Event()
    run_lock = tracker._run_lock

    def pausing_run_lock(run_id: str):
        # The namespace write has picked its run and waits before its run lock.
        if threading.current_thread().name == "namespace" and not picked.is_set():
            picked.set()
            assert release.wait(timeout=5.0)
        return run_lock(run_id)

    tracker._run_lock = pausing_run_lock  # type: ignore[method-assign]
    write = threading.Thread(
        target=scenario_logger.log, args=({"records/unread_count": 1},), kwargs={"namespace": "operations"}
    )
    write.name = "namespace"
    rotation = threading.Thread(
        target=tracker.record_train_from,
        args=(
            TrainFromExperimentEvent(
                scenario=context.scenario,
                recipe=context.recipe,
                commit_number=8,
                run_segment=0,
                start_artifacts=context.source_artifacts,
            ),
        ),
    )
    write.start()
    try:
        assert picked.wait(timeout=5.0)
        rotation.start()
        rotation.join(timeout=0.3)
    finally:
        release.set()
        write.join(timeout=5.0)
        rotation.join(timeout=5.0)
    assert not write.is_alive() and not rotation.is_alive()
    # The write went to the run it picked before that run finished; the next segment opened once and starts clean.
    assert len(client.init_calls) == 2
    first, second = client.runs
    assert first.finished and [row["operations/records/unread_count"] for row, _ in first.logged] == [1]
    assert not second.finished and second.logged == []


@pytest.mark.integration
def test_checkpoint_upload_runs_outside_run_lock_drains_on_close_and_prunes_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import threading

    backend = InMemoryRepositoryBackend("math", directory=tmp_path / "store")
    files = tmp_path / "checkpoint"
    files.mkdir()
    (files / "weights.txt").write_text("w1")
    committed = backend.register(Artifact.local(files), metadata={})
    artifact = Artifact(committed, backend)

    entered = threading.Event()
    release = threading.Event()
    real_materialize = artifact.materialize

    def blocked_materialize():
        entered.set()
        assert release.wait(timeout=5.0)
        return real_materialize()

    monkeypatch.setattr(artifact, "materialize", blocked_materialize)
    client = _StubClient()
    tracker = _tracker(client, upload_checkpoints=True)
    event1 = dataclasses.replace(_event(commit_number=1), checkpoint=artifact)
    event2 = dataclasses.replace(_event(commit_number=2), checkpoint=None)

    tracker.record(event1)
    assert entered.wait(timeout=5.0)
    # Logging another step on the same run must not block while checkpoint materialization is paused.
    tracker.record(event2)
    assert len(client.runs[0].logged) == 2
    assert client.runs[0].artifacts == []

    closer = threading.Thread(target=tracker.close)
    closer.start()
    closer.join(timeout=0.1)
    assert closer.is_alive()
    assert not client.runs[0].finished
    release.set()
    closer.join(timeout=5.0)
    assert not closer.is_alive()
    assert client.runs[0].finished
    assert len(client.runs[0].artifacts) == 1
    # close drains the upload before it finishes the run, whenever the closer thread runs.
    assert client.runs[0].calls == ["log_artifact", "finish"]

    # Idle run and scenario locks are reclaimed once unreferenced.
    lock_ref = tracker._run_lock("ephemeral-run")
    del lock_ref
    gc.collect()
    assert "ephemeral-run" not in tracker._run_locks


@pytest.mark.integration
def test_failed_init_retries_after_backoff_and_logs_subsequent_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.observability import wandb as wandb_module

    now = [1000.0]
    monkeypatch.setattr(wandb_module.time, "monotonic", lambda: now[0])
    released: list[str] = []
    monkeypatch.setattr(wandb_module, "release_failed_run_id", released.append)

    class FlakyClient(_StubClient):
        def __init__(self, failures: int) -> None:
            super().__init__()
            self.remaining_failures = failures

        def init(self, **kwargs):
            self.init_calls.append(kwargs)
            if self.remaining_failures > 0:
                self.remaining_failures -= 1
                raise RuntimeError("transient outage")
            run = _StubRun(config=kwargs.get("config"))
            self.runs.append(run)
            return run

    client = FlakyClient(failures=1)
    tracker = _tracker(client, mode="online")
    context = _context()
    scenario_logger = tracker.bind_scenario(
        scenario=context.scenario,
        recipe=context.recipe,
        source_artifacts=context.source_artifacts,
        run_segment=0,
    )
    assert not client.init_calls
    scenario_logger.log({"training/queue": 0}, namespace="operations")
    assert len(client.init_calls) == 1
    assert released == [client.init_calls[0]["id"]]
    assert tracker.experiment_run(context) is None

    # Within the retry backoff window, neither training commits nor namespace metrics retry init.
    now[0] += wandb_module.INIT_RETRY_BACKOFF_SECONDS - 1.0
    tracker.record(_event(commit_number=1, run_step=0))
    scenario_logger.log({"training/queue": 1}, namespace="operations")
    assert len(client.init_calls) == 1
    assert client.runs == []

    # Once the backoff window elapses, the next call retries with the same run ID and resumes logging.
    now[0] += 1.0
    tracker.record(_event(commit_number=2, run_step=1))
    scenario_logger.log({"training/queue": 2}, namespace="operations")
    assert len(client.init_calls) == 2
    assert client.init_calls[0]["id"] == client.init_calls[1]["id"]
    assert len(client.runs) == 1
    assert len(client.runs[0].logged) == 2
    assert client.runs[0].logged[0][0]["train/step"] == 1
    assert client.runs[0].logged[1][0]["operations/training/queue"] == 2
    tracker.close()


@pytest.mark.integration
def test_failed_define_metric_finishes_partial_run_and_retries_after_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from reef.observability import wandb as wandb_module

    now = [2000.0]
    monkeypatch.setattr(wandb_module.time, "monotonic", lambda: now[0])

    class FailingDefineRun(_StubRun):
        def define_metric(self, *args, **kwargs) -> None:
            raise RuntimeError("define_metric failed")

    class PartialFailureClient(_StubClient):
        def init(self, **kwargs):
            self.init_calls.append(kwargs)
            run = (
                FailingDefineRun(config=kwargs.get("config"))
                if len(self.init_calls) == 1
                else _StubRun(config=kwargs.get("config"))
            )
            self.runs.append(run)
            return run

    client = PartialFailureClient()
    tracker = _tracker(client, mode="online")
    tracker.record(_event(commit_number=1, run_step=0))
    assert len(client.runs) == 1
    assert client.runs[0].finished is True

    now[0] += wandb_module.INIT_RETRY_BACKOFF_SECONDS
    tracker.record(_event(commit_number=2, run_step=1))
    assert len(client.runs) == 2
    assert client.runs[1].finished is False
    assert client.runs[1].logged[0][0]["train/step"] == 1
    tracker.close()


@pytest.mark.integration
@pytest.mark.parametrize("fail_stage", ["init", "define_metric"])
def test_failed_component_init_defines_component_metrics_after_recovery(
    monkeypatch: pytest.MonkeyPatch, fail_stage: str
) -> None:
    from reef.observability import wandb as wandb_module

    now = [3000.0]
    monkeypatch.setattr(wandb_module.time, "monotonic", lambda: now[0])

    class FailingDefineRun(_StubRun):
        def define_metric(self, *args, **kwargs) -> None:
            raise RuntimeError("base define_metric failed")

    class FlakyComponentClient(_StubClient):
        def init(self, **kwargs):
            self.init_calls.append(kwargs)
            if len(self.init_calls) == 1:
                if fail_stage == "init":
                    raise RuntimeError("transient outage")
                run: _StubRun = FailingDefineRun(config=kwargs.get("config"))
            else:
                run = _StubRun(config=kwargs.get("config"))
            self.runs.append(run)
            return run

    client = FlakyComponentClient()
    tracker = _tracker(client, mode="online")
    first_event = dataclasses.replace(
        _event(commit_number=1, run_step=0),
        context=dataclasses.replace(_context(commit_number=1, run_step=0), component="harness"),
    )
    second_event = dataclasses.replace(
        _event(commit_number=2, run_step=1),
        context=dataclasses.replace(_context(commit_number=2, run_step=1), component="harness"),
    )

    tracker.record(first_event)
    assert tracker.run_components == {}

    now[0] += wandb_module.INIT_RETRY_BACKOFF_SECONDS
    tracker.record(second_event)

    recovered = client.runs[-1]
    assert (("harness/*",), {"step_metric": "train/step"}) in recovered.defined
    assert (("harness/step/step",), {}) in recovered.defined
    assert recovered.logged[0][0]["harness/train/loss"] == pytest.approx(0.25)
    tracker.close()


@pytest.mark.property
def test_a_failed_run_releases_only_the_live_process_connection_across_sdk_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sys
    from itertools import product
    from types import SimpleNamespace

    from reef.observability import wandb as wandb_module

    module = "wandb.sdk.wandb_setup"
    monkeypatch.delitem(sys.modules, module, raising=False)
    wandb_module.release_failed_run_id("not-loaded")
    assert module not in sys.modules

    primary, fallback = [], []
    current = SimpleNamespace(_pid=os.getpid(), _connection=SimpleNamespace(inform_finish=primary.append))
    stale = SimpleNamespace(_pid=os.getpid() + 1, _connection=current._connection)
    legacy = SimpleNamespace(_connection=SimpleNamespace(inform_finish=fallback.append))
    for singleton, alternate in product((None, stale, current), (None, legacy)):
        primary.clear()
        fallback.clear()
        setup = SimpleNamespace(_singleton=singleton, _WandbSetup=SimpleNamespace(_instance=alternate))
        monkeypatch.setitem(sys.modules, module, setup)
        runs = ["run-123", "run-456"]
        for run in runs:
            wandb_module.release_failed_run_id(run)
        assert primary == (runs if singleton is current else [])
        assert fallback == (runs if singleton is not current and alternate is legacy else [])


@pytest.mark.integration
def test_failed_init_recovers_with_real_wandb_sdk_after_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    wandb = pytest.importorskip("wandb")

    from reef.observability import wandb as wandb_module

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        refused_port = probe.getsockname()[1]

    monkeypatch.setenv("WANDB_BASE_URL", f"http://127.0.0.1:{refused_port}")
    monkeypatch.setenv("WANDB_API_KEY", "0" * 40)
    monkeypatch.setenv("WANDB_SILENT", "true")
    monkeypatch.setenv("WANDB_INIT_TIMEOUT", "3")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))

    now = [time.monotonic()]
    monkeypatch.setattr(wandb_module.time, "monotonic", lambda: now[0])

    class OutageThenOfflineClient:
        Artifact = wandb.Artifact

        def __init__(self) -> None:
            self.starts = 0
            self.runs: list[Any] = []

        def init(self, **options: Any) -> Any:
            self.starts += 1
            if self.starts == 1:
                options["settings"] = wandb.Settings(
                    console="off",
                    init_timeout=2,
                    x_graphql_timeout_seconds=1,
                    x_graphql_retry_max=0,
                )
            else:
                options["mode"] = "offline"
            run = wandb.init(**options)
            self.runs.append(run)
            return run

    client = OutageThenOfflineClient()
    tracker = WandbExperimentTracker(
        WandbSettings(enabled=True, project="reef-tests", mode="online", directory=str(tmp_path / "run")),
        model="Qwen/test",
        training_config={},
        client=client,
    )
    try:
        context = _context(scenario="retry-sdk")
        scenario_logger = tracker.bind_scenario(
            scenario=context.scenario,
            recipe=context.recipe,
            source_artifacts=context.source_artifacts,
            run_segment=0,
        )
        assert client.starts == 0
        scenario_logger.log({"training/queue": 0}, namespace="operations")
        assert client.starts == 1
        assert client.runs == []

        now[0] += wandb_module.INIT_RETRY_BACKOFF_SECONDS
        tracker.record(_event(scenario="retry-sdk", commit_number=1, run_step=0))
        scenario_logger.log({"training/queue": 1}, namespace="operations")

        assert client.starts == 2
        assert len(client.runs) == 1
        assert client.runs[0].summary.get("train/step") == 0
        assert client.runs[0].summary.get("reef/operations_events") == 1
    finally:
        tracker.close()


@pytest.mark.unit
@given(bindings=st.integers(1, 6), events=st.integers(1, 6))
def test_binding_a_scenario_never_opens_a_run_before_the_first_event(bindings, events):
    client = _StubClient()
    tracker = _tracker(client)
    for _ in range(bindings):
        logger = tracker.bind_scenario(
            scenario="math", recipe="openclawrl", source_artifacts=_context().source_artifacts, run_segment=0
        )
        assert client.init_calls == []
    for index in range(events):
        logger.log({"value": index}, namespace="recipe")
    assert len(client.init_calls) == 1
    assert len(client.runs[0].logged) == events
