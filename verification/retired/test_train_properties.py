"""Run the retired pipeline, stage and checkpoint contracts on their own fixed revisions."""

import json
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions


@dataclass
class Mode:
    training_mode: str


@dataclass
class Data:
    samples: tuple
    data_id: str
    request: object = None


@lru_cache
def pipeline_type(revision):
    return functions(revision, "reef/train/pipeline.py", ("TrainingPipeline",), replace=replace).TrainingPipeline


# Fixes: 93bf204bd
@settings(deadline=None, max_examples=24)
@given(st.lists(st.booleans(), min_size=1, max_size=18), st.integers(1, 5))
def test_manual_mode_releases_samples_and_auto_restarts_from_the_beginning(trained, polls):
    cls = pipeline_type("93bf204bdcc797a91991a6786faec827daad8fc7")
    pipeline = object.__new__(cls)
    pipeline.context = Mode("auto")
    pipeline.supported_training_modes = {"auto", "manual"}
    pipeline.record2sample = Mock()
    pipeline.held = dict(enumerate(trained))
    pipeline.store_sequence = len(trained)
    pipeline.store = Mock()
    pipeline.trained_sample_ids = set()
    pipeline.trainable = lambda item: item.sample_id
    pipeline.set_training_mode("manual")
    for _ in range(polls):
        assert not pipeline.has_unread_samples()
        pipeline.read_store()
    assert not pipeline.held
    pipeline.store.page.assert_not_called()
    pipeline.set_training_mode("auto")
    entries = [
        SimpleNamespace(sample_id=i, sequence=i + 1, train_count=Mock(return_value=int(done)))
        for i, done in enumerate(trained)
    ]
    pipeline.store.page.side_effect = [entries, []]
    pipeline.read_store()
    assert pipeline.store.page.call_args_list == [call(after_sequence=0), call(after_sequence=len(entries))]
    assert list(pipeline.held) == [i for i, done in enumerate(trained) if not done]


# Fixes: d02288ed8
@settings(deadline=None, max_examples=20)
@given(
    st.lists(st.integers(), min_size=1, max_size=6), st.lists(st.integers(1, 999), min_size=1, max_size=5, unique=True)
)
def test_generated_stage_data_consumes_the_oldest_manual_instruction_only_on_acknowledgement(samples, ids):
    cls = pipeline_type("d02288ed8011acf313ffa90f499489a060f3d375")
    pipeline = object.__new__(cls)
    pipeline.context = Mode("manual")
    pipeline.scenario = "s"
    pipeline.advance = Mock()
    pipeline.sample2job = SimpleNamespace(
        own_job_data=lambda: tuple(samples),
        make_job_data=Data,
        reads_instructions=False,
        own_job_data_submitted=lambda: frozenset({"own"}),
    )
    pipeline.training_requests = {}
    pipeline.pending = None
    pipeline.consumed_own_ids = set()
    pipeline.consumed_requests = set()
    pipeline.failed_requests = {}
    pipeline.data_number = 0
    assert not pipeline.ready(None)
    pipeline.training_requests = {str(i): SimpleNamespace(id=str(i)) for i in ids}
    for i in ids:
        data = pipeline.build_job_data(None)
        assert data == Data(tuple(samples), f"s:instruction:{i}", pipeline.training_requests[str(i)])
        assert pipeline.build_job_data(None) is data
        assert pipeline.acknowledge(data.data_id) == {"own", str(i)}
    assert not pipeline.ready(None)


# Fixes: 7910049dc
@settings(max_examples=16, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=8))
@example([True, False, True])
def test_loading_a_scenario_starts_all_weight_workers_without_polling_their_pipelines(weights):
    cls = functions(
        "7910049dc0f2557062f334c90e33dcfe938cb240",
        "reef/dispatcher/local_workers.py",
        ("LocalTrainingWorkers",),
        contextmanager=contextmanager,
    ).LocalTrainingWorkers
    service = object.__new__(cls)
    service.start = Mock()
    trainers = [
        SimpleNamespace(component=str(i), trainer=SimpleNamespace(job_loop=object() if weight else None))
        for i, weight in enumerate(weights)
    ]
    service.resume(SimpleNamespace(name="s", trainers=trainers))
    assert service.start.call_args_list == [call("s", str(i)) for i, weight in enumerate(weights) if weight]


# Fixes: e27754865
@settings(max_examples=20, deadline=None)
@given(st.integers(2, 10000), st.integers(0, 9999), st.booleans())
def test_partial_batch_status_reports_progress_in_either_mode(size, offset, manual):
    cls = functions(
        "e277548655fed25108d67d165d9f697835381c40",
        "reef/train/processors/base.py",
        ("DataProcessor",),
        RequestType=SimpleNamespace(INFERENCE="i", REPORT="r"),
        TrainingBatch=object,
    ).DataProcessor
    processor = object.__new__(cls)
    processor._batch_size = size
    processor._ready_count = lambda: offset % size
    expected = {"batch_size": size, "ready_units": offset % size}
    if manual:
        processor.supported_training_modes = {"manual"}
        processor.buffered_requests = lambda: 3
        expected["buffered_requests"] = 3
    assert processor.status() == expected


# Fixes: 54bdbe6f1
@settings(deadline=None, max_examples=15)
@given(st.integers(0, 1000), st.integers(1, 100))
def test_sft_spec_resolves_and_trains_without_prior_recipe_registration(steps, size):
    revision = "54bdbe6f146556b1ec73e43580eb79598d71743a"
    recipe = functions(
        revision,
        "reef/recipe/sft/recipe.py",
        ("SFTRecipe",),
        dataclass=dataclass,
        WeightTrainingRecipe=object,
        WeightTrainingSpec=SimpleNamespace,
        StepScheduling=SimpleNamespace,
    )
    reference = recipe.SFTRecipe.training_spec().objective
    package, attribute = reference.split(":")
    assert package == "reef.recipe.sft"
    next_steps = functions(revision, "reef/train/algos/helpers.py", ("next_steps",)).next_steps
    exports = functions(
        revision,
        "reef/recipe/sft/objective.py",
        ("SftObjective",),
        register_objective=lambda cls: cls,
        TrainingObjective=object,
        trajectories=tuple,
        next_steps=next_steps,
        StepSignal=lambda *parts: parts,
    )
    objective = getattr(exports, attribute)()
    assert objective.prepare(range(size), {"steps": steps}) == (
        "train",
        {"steps": steps + 1},
        {"samples": size, "steps": steps + 1},
    )


# Fixes: 52a9f188c
@settings(deadline=None, max_examples=20)
@given(st.integers(1, 10000), st.booleans(), st.booleans())
def test_bridge_rejected_both_spellings_of_the_unused_save_interval(interval, equals, critic):
    finalize = functions(
        "52a9f188c916e410c89da1a13dc3e7246692850d",
        "reef/train/slime_backend/reef_adapters/slime_arguments.py",
        ("finalize_reef_slime_args",),
    ).finalize_reef_slime_args
    flags = [f"--save-interval={interval}"] if equals else ["--save-interval", str(interval)]
    with pytest.raises(ValueError, match="--reef-checkpoint-interval"):
        finalize(SimpleNamespace(), (["--use-critic"] if critic else []) + flags)


# Fixes: 3d9020556
@settings(deadline=None, max_examples=18)
@given(st.lists(st.integers(0, 2**35), min_size=1, max_size=8))
@example([3 * 1024**3 - 1, 3 * 1024**3, 3 * 1024**3 + 1])
def test_low_memory_guard_clears_the_cache_exactly_once_before_the_collective(free):
    events = []
    model = SimpleNamespace(finalize_model_grads=lambda i: events.append(("grads", i)))
    memory = iter(free)
    cuda = SimpleNamespace(current_device=lambda: 1, mem_get_info=lambda device: (next(memory), 2**35))
    revision = "3d9020556a5d1206cf18209033f89b422df7c0d1"
    path = "reef/train/slime_backend/reef_adapters/worker_hooks.py"
    threshold = 3 * 1024**3
    install = functions(
        revision,
        path,
        ("install_finalize_grads_memory_relief",),
        FINALIZE_GRADS_RELIEF=SimpleNamespace(installed=False),
        FINALIZE_GRADS_MIN_FREE_BYTES=threshold,
    ).install_finalize_grads_memory_relief
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        patch.setitem(sys.modules, "slime.backends.megatron_utils", SimpleNamespace(model=model))
        patch.setitem(
            sys.modules, "slime.utils.memory_utils", SimpleNamespace(clear_memory=lambda: events.append("clear"))
        )
        install()
        install()
        expected = []
        for i, value in enumerate(free):
            model.finalize_model_grads(i)
            if value < threshold:
                expected.append("clear")
            expected.append(("grads", i))
        assert events == expected


PREFLIGHT = "reef/train/slime_backend/reef_adapters/preflight.py"


def checkpoint_tree(root):
    return SimpleNamespace(
        root=root,
        megatron_root=root,
        source_megatron=root,
        records_root=root,
        marker_path=root / "marker",
        asset_paths=lambda i: [root / f"iter_{i:07d}", root / f"hf_{i}"],
    )


# Fixes: 046ad12aa
@settings(max_examples=24, deadline=None)
@given(st.integers(0, 9999), st.sampled_from(["none", "file", "unconfirmed", "lora", "tracker", "record"]))
@example(0, "none")
def test_recovery_restores_only_a_settled_predecessor_with_no_new_assets(previous, conflict):
    revision = "046ad12aad082692de0c4964fc449fa450020647"
    committed = functions(revision, "reef/runtime/recovery.py", ("marker_committed",)).marker_committed
    preflight = functions(
        revision,
        PREFLIGHT,
        ("tracker_iteration_state", "load_resolves_to_save", "rollout_paths", "committed_marker_to_restore"),
        Path=Path,
        Mapping=Mapping,
        json=json,
        COMMITTED_MARKER_KEY="committed_marker",
        marker_committed=committed,
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = checkpoint_tree(root)
        (root / "latest_checkpointed_iteration.txt").write_text(str(previous + (conflict == "tracker")))
        (root / f"{previous:020d}.json").write_text(
            json.dumps({"job_id": "other" if conflict == "record" else "job", "status": "COMPLETE"})
        )
        before = {
            "status": "COMPLETE",
            "commit_acknowledged": conflict != "unconfirmed",
            "job_id": "job",
            "checkpoint_path": directory,
            "runtime_load_id": "v",
            "rollout_id": previous,
        }
        marker = {"status": "RUNNING", "rollout_id": previous + 1, "committed_marker": before}
        if conflict == "file":
            storage.asset_paths(previous + 1)[0].touch()
        result = preflight.committed_marker_to_restore(storage, marker, 8 if conflict == "lora" else 0)
        assert result == (before if conflict == "none" else None)


# Fixes: 90eb2fc39
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 9999), st.sets(st.integers(0, 2)), st.booleans())
def test_interrupted_job_diagnostics_list_exactly_its_surviving_assets(rollout, present, lora):
    report = functions(
        "90eb2fc3973b293ab6dd71d050bea52eb7f555cb", PREFLIGHT, ("running_job_message",)
    ).running_job_message
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = checkpoint_tree(root)
        (root / "latest_checkpointed_iteration.txt").write_text(str(rollout - 1))
        assets = [*storage.asset_paths(rollout), root / f"{rollout:020d}.json"]
        for index in present:
            assets[index].touch()
        text = report(storage, {"job_id": "running", "rollout_id": rollout}, 8 if lora else 0)
        assert f"names iteration {rollout - 1}" in text
        assert ("gives a manual recovery" in text) == (not present and not lora)
        for i, path in enumerate(assets):
            assert (str(path) in text) == (i in present)


@pytest.fixture(scope="module")
def image_axis_map():
    """Extract the backported function from its unified diff, keeping context and added lines."""
    from textwrap import dedent

    from verification.retired.snapshot import source

    torch = pytest.importorskip("torch")
    patch = source("cd1aeb397f5c5474e2a25833a7ae0dd7e1208473", "docker/patch/sglang_qwen3_5_mrope_rope.patch")
    lines = patch.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("+    def _build_axis_map("))
    end = lines.index("+    @property", start)
    body = dedent("\n".join(line[1:] for line in lines[start:end] if line.startswith(("+", " "))))
    namespace = {"torch": torch}
    exec("from __future__ import annotations\n" + body, namespace)
    return namespace["_build_axis_map"]


# Fixes: cd1aeb397
@settings(deadline=None, max_examples=25)
@given(spatial=st.integers(1, 24), extra=st.integers(0, 8), interleaved=st.booleans())
@example(spatial=20, extra=4, interleaved=True)
def test_qwen_image_positions_use_their_own_time_height_and_width_lanes(image_axis_map, spatial, extra, interleaved):
    section = [spatial + extra, spatial, spatial]
    rope = SimpleNamespace(
        mrope_section=section,
        rotary_dim=2 * sum(section),
        mrope_interleaved=interleaved,
        mrope_interleaved_glm=False,
        cos_sin_cache=SimpleNamespace(device="cpu"),
    )
    axes = image_axis_map(rope).tolist()
    expected = (
        ([0, 1, 2] * spatial + [0] * extra)
        if interleaved
        else ([0] * (spatial + extra) + [1] * spatial + [2] * spatial)
    )
    assert axes == expected


# Fixes: 11816c110
@settings(deadline=None, max_examples=24)
@given(st.integers(0, 19), st.integers(0, 10), st.integers(0, 3))
@example(8, 4, 2)
def test_solver_install_filters_versions_incompatible_with_the_training_image(minor, patch, major):
    import shlex

    from packaging.requirements import Requirement

    from verification.retired.snapshot import source

    docker = source("11816c11052d379e1ff1f8fa83c82b86859cdcaf", "docker/Dockerfile.reef")
    stage = docker.split("FROM reef-common AS tttd", 1)[1]
    command = next(line for line in stage.splitlines() if line.startswith("RUN pip install"))
    requirements = [
        Requirement(arg) for arg in shlex.split(command.partition("&&")[0]) if arg.startswith(("numpy", "cvxpy"))
    ]
    rules = {item.name: item.specifier for item in requirements}
    assert "1.26.4" in rules["numpy"] and "1.8.0" in rules["cvxpy"]
    assert (f"1.{minor}.{patch}" in rules["cvxpy"]) == (minor < 9)
    assert (f"{major}.26.{patch}" in rules["numpy"]) == (major == 1 and patch == 4)
