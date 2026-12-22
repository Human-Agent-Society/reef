"""Tests wiring ``RolloutCursorState`` into ``TaskJobSource`` and ``ReefDatasetSource`` (Part of #2308)."""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import sys
import types
from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.rollout_state import RolloutCursorState, TaskJobSource
from reef.train.task_rollouts import HarborSettings


class StubSample:
    """Minimal stand-in for Slime's ``Sample`` used by cursor unit tests.

    Values: ``prompt`` is the task prompt value (a non-empty string in these tests).
    ``generate_function_path`` is an optional import path string or None.
    ``metadata`` is a string-keyed dictionary initialized to ``{}`` when omitted.
    ``index`` and ``group_index`` start as None and become non-negative ints when
    ``get_samples()`` assigns Slime indices. Purpose: ``ReefDatasetSource`` builds
    prompt samples with it when Slime is stubbed out.
    """

    def __init__(self, prompt: Any, generate_function_path: str | None = None, metadata: dict[str, Any] | None = None):
        self.prompt = prompt
        self.generate_function_path = generate_function_path
        self.metadata = {} if metadata is None else metadata
        self.index: int | None = None
        self.group_index: int | None = None


class StubDataSourceWithBuffer:
    """Minimal stand-in for Slime's ``RolloutDataSourceWithBuffer`` used by cursor unit tests.

    Values: ``args`` is a namespace providing ``rollout_shuffle`` (bool) and positive integer
    ``n_samples_per_prompt``. ``dataset`` is None until ``ReefDatasetSource.refresh()`` sets a
    non-empty ``TaskPrompts`` instance. ``buffer`` starts empty. ``epoch_id``,
    ``sample_group_index``, ``sample_index``, and ``sample_offset`` are non-negative integer
    counters starting at 0; ``sample_group_index`` counts emitted prompt groups and
    ``sample_index`` counts emitted samples across calls. Purpose: base class for the stub-backed
    ``ReefDatasetSource`` in this module.
    """

    def __init__(self, args: Any) -> None:
        self.args = args
        self.dataset: Any = None
        self.buffer: list[Any] = []
        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0
        self.metadata: dict[str, Any] = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "sample_offset": self.sample_offset,
            "epoch_id": self.epoch_id,
            "sample_group_index": self.sample_group_index,
            "sample_index": self.sample_index,
            "metadata": dict(self.metadata),
            "buffer": list(self.buffer),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.sample_offset = state["sample_offset"]
        self.epoch_id = state["epoch_id"]
        self.sample_group_index = state["sample_group_index"]
        self.sample_index = state["sample_index"]
        self.metadata = dict(state.get("metadata", {}))
        self.buffer = list(state.get("buffer", []))

    def get_samples(self, num_samples: int) -> list[list[Any]]:
        """Return ``num_samples`` deep-copied prompt groups starting at ``sample_offset``.

        Input ``num_samples`` is a non-negative integer. On epoch rollover (when
        ``sample_offset >= len(self.dataset)``), increment ``epoch_id``, reset ``sample_offset``
        to 0, and call ``dataset.shuffle(self.epoch_id)`` when ``args.rollout_shuffle`` is true.
        Each returned group contains ``args.n_samples_per_prompt`` copies sharing one
        ``group_index``, with distinct consecutive ``index`` values starting at ``sample_index``.
        Advances ``sample_offset``, ``sample_group_index``, and ``sample_index`` by the emitted
        counts.
        """
        groups: list[list[Any]] = []
        for _ in range(num_samples):
            if self.sample_offset >= len(self.dataset):
                self.epoch_id += 1
                self.sample_offset = 0
                if self.args.rollout_shuffle:
                    self.dataset.shuffle(self.epoch_id)
            prompt = self.dataset.samples[self.sample_offset]
            self.sample_offset += 1
            group: list[Any] = []
            for _ in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(prompt)
                sample.group_index = self.sample_group_index
                sample.index = self.sample_index
                self.sample_index += 1
                group.append(sample)
            self.sample_group_index += 1
            groups.append(group)
        return groups


@contextlib.contextmanager
def load_dataset_source_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Import ``reef.train.slime_backend.dataset_source`` with minimal Slime stubs and restore module caches on exit."""
    slime = types.ModuleType("slime")
    data_pkg = types.ModuleType("slime.data")
    data_source_mod = types.ModuleType("slime.data.data_source")
    data_source_mod.RolloutDataSourceWithBuffer = StubDataSourceWithBuffer  # type: ignore[attr-defined]
    utils_pkg = types.ModuleType("slime.utils")
    data_mod = types.ModuleType("slime.utils.data")
    data_mod.Dataset = object  # type: ignore[attr-defined]
    processing_mod = types.ModuleType("slime.utils.processing_utils")
    processing_mod.load_processor = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    processing_mod.load_tokenizer = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    types_mod = types.ModuleType("slime.utils.types")
    types_mod.Sample = StubSample  # type: ignore[attr-defined]

    for name, module in (
        ("slime", slime),
        ("slime.data", data_pkg),
        ("slime.data.data_source", data_source_mod),
        ("slime.utils", utils_pkg),
        ("slime.utils.data", data_mod),
        ("slime.utils.processing_utils", processing_mod),
        ("slime.utils.types", types_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    parent_pkg = importlib.import_module("reef.train.slime_backend")
    attr_name = "dataset_source"
    module_name = f"reef.train.slime_backend.{attr_name}"
    previous_module = sys.modules.get(module_name)
    had_attr = attr_name in parent_pkg.__dict__
    previous_attr = parent_pkg.__dict__.get(attr_name)

    sys.modules.pop(module_name, None)
    parent_pkg.__dict__.pop(attr_name, None)
    try:
        yield importlib.import_module(module_name)
    finally:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
        if had_attr:
            setattr(parent_pkg, attr_name, previous_attr)
        else:
            parent_pkg.__dict__.pop(attr_name, None)


def make_task_source(tmp_path: Path, *, token: str, cursor_state: RolloutCursorState | None = None) -> TaskJobSource:
    tasks = tuple((name, str(tmp_path / "tasks" / name)) for name in ("t0", "t1", "t2"))
    return TaskJobSource(
        job_id="job-1",
        token=token,
        tasks=tasks,
        harbor=HarborSettings(agent=None, concurrency=2),
        job_directory=str(tmp_path / "job"),
        timeout_seconds=30.0,
        skip_rollouts=0,
        cursor_state=cursor_state,
    )


def make_args(root: Path, *, rollout_batch_size: int = 2, rollout_shuffle: bool = False) -> Namespace:
    return Namespace(
        save_hf=str(root / "hf" / "{rollout_id}"),
        prompt_data=None,
        hf_checkpoint="/models/m",
        rollout_max_prompt_len=None,
        input_key="input",
        multimodal_keys=None,
        label_key="label",
        metadata_key="metadata",
        tool_key=None,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        rollout_seed=11,
        rollout_shuffle=rollout_shuffle,
        rollout_batch_size=rollout_batch_size,
        n_samples_per_prompt=2,
        buffer_filter_path=None,
        dump_details=None,
    )


@pytest.mark.unit
def test_task_job_source_cursor_state_round_trip_and_legacy_omission(tmp_path: Path) -> None:
    legacy = make_task_source(tmp_path, token="tok-legacy")
    legacy_record = legacy.to_record()
    assert "cursor_state" not in legacy_record
    assert TaskJobSource.from_record(legacy_record).cursor_state is None

    cursor = RolloutCursorState()
    cursor.begin("e0-c0", dataset_cursor=0, epoch=0)
    cursor.advance_turns("e0-c0", 3)
    tracked = make_task_source(tmp_path, token="tok-tracked", cursor_state=cursor)
    encoded = json.loads(json.dumps(tracked.to_record()))
    assert encoded["cursor_state"]["dataset_cursor"] == 1
    assert encoded["cursor_state"]["pending"][0]["completed_turns"] == 3
    restored = TaskJobSource.from_record(encoded)
    assert restored.cursor_state is not None
    assert restored.cursor_state.to_record() == cursor.to_record()

    with pytest.raises(TypeError, match="RolloutCursorState"):
        TaskJobSource(
            job_id="job-1",
            token="tok",
            tasks=(("t0", str(tmp_path / "t0")),),
            harbor=HarborSettings(agent=None, concurrency=1),
            job_directory=str(tmp_path / "job"),
            timeout_seconds=10.0,
            skip_rollouts=0,
            cursor_state="bad",  # type: ignore[arg-type]
        )


@pytest.mark.unit
def test_dataset_source_resumes_pending_prompts_without_drops_or_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_pkg = importlib.import_module("reef.train.slime_backend")
    module_name = "reef.train.slime_backend.dataset_source"
    prior_module = sys.modules.get(module_name)
    had_attr = "dataset_source" in parent_pkg.__dict__
    prior_attr = parent_pkg.__dict__.get("dataset_source")

    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE

        source_record = make_task_source(tmp_path, token="tok-1", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(source_record.to_record()))

        reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        batch1 = reader.get_samples(2)
        assert len(batch1) == 2
        assert [[s.prompt for s in group] for group in batch1] == [["t0", "t0"], ["t1", "t1"]]
        assert [[s.metadata["prompt_id"] for s in group] for group in batch1] == [
            ["e0-c0", "e0-c0"],
            ["e0-c1", "e0-c1"],
        ]
        assert [[s.group_index for s in group] for group in batch1] == [[0, 0], [1, 1]]
        assert [[s.index for s in group] for group in batch1] == [[0, 1], [2, 3]]
        assert (reader.sample_group_index, reader.sample_index) == (2, 4)
        assert reader.get_samples(0) == []

        # Complete first prompt, record progress on second, snapshot cursor, and simulate restart.
        assert reader.finish_prompt("e0-c0", status="completed").status == "completed"
        assert reader.advance_prompt_turns("e0-c1", 2).completed_turns == 2
        snapshot = reader.cursor_snapshot()
        assert snapshot is not None

        resumed_cursor = RolloutCursorState.from_record(json.loads(json.dumps(snapshot)))
        resumed_record = make_task_source(tmp_path, token="tok-2", cursor_state=resumed_cursor)
        record_path.write_text(json.dumps(resumed_record.to_record()))

        restarted = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        batch2 = restarted.get_samples(2)
        assert [[s.prompt for s in group] for group in batch2] == [["t1", "t1"], ["t2", "t2"]]
        assert [[s.metadata["prompt_id"] for s in group] for group in batch2] == [
            ["e0-c1", "e0-c1"],
            ["e0-c2", "e0-c2"],
        ]
        assert [[s.group_index for s in group] for group in batch2] == [[0, 0], [1, 1]]
        assert [[s.index for s in group] for group in batch2] == [[0, 1], [2, 3]]
        restarted.finish_prompt("e0-c1", status="completed")
        restarted.finish_prompt("e0-c2", status="aborted")

        # Epoch rollover keeps unshuffled order when rollout_shuffle=False and advances Slime counters.
        batch3 = restarted.get_samples(2)
        assert [[s.prompt for s in group] for group in batch3] == [["t0", "t0"], ["t1", "t1"]]
        assert [[s.metadata["prompt_id"] for s in group] for group in batch3] == [
            ["e1-c0", "e1-c0"],
            ["e1-c1", "e1-c1"],
        ]
        assert [[s.group_index for s in group] for group in batch3] == [[2, 2], [3, 3]]
        assert [[s.index for s in group] for group in batch3] == [[4, 5], [6, 7]]
        assert (restarted.sample_group_index, restarted.sample_index) == (4, 8)

    assert sys.modules.get(module_name) is prior_module
    assert ("dataset_source" in parent_pkg.__dict__) is had_attr
    if had_attr:
        assert parent_pkg.__dict__["dataset_source"] is prior_attr


@pytest.mark.unit
def test_dataset_source_respects_shuffle_and_legacy_skip_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE

        shuffled_record = make_task_source(tmp_path, token="tok-shuffle", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(shuffled_record.to_record()))
        shuffled = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=True))
        groups = shuffled.get_samples(3)
        assert sorted(group[0].prompt for group in groups) == ["t0", "t1", "t2"]
        assert [group[0].metadata["prompt_id"] for group in groups] == ["e0-c0", "e0-c1", "e0-c2"]
        assert [[s.group_index for s in group] for group in groups] == [[0, 0], [1, 1], [2, 2]]
        assert [[s.index for s in group] for group in groups] == [[0, 1], [2, 3], [4, 5]]

        legacy = TaskJobSource(
            job_id="job-legacy",
            token="tok-legacy",
            tasks=tuple((name, str(tmp_path / "tasks" / name)) for name in ("t0", "t1", "t2")),
            harbor=HarborSettings(agent=None, concurrency=2),
            job_directory=str(tmp_path / "job"),
            timeout_seconds=30.0,
            skip_rollouts=1,
        )
        record_path.write_text(json.dumps(legacy.to_record()))
        legacy_reader = dataset_source.ReefDatasetSource(make_args(root, rollout_batch_size=1, rollout_shuffle=False))
        legacy_groups = legacy_reader.get_samples(2)
        assert [[s.prompt for s in group] for group in legacy_groups] == [["t1", "t1"], ["t2", "t2"]]
        assert [[s.group_index for s in group] for group in legacy_groups] == [[0, 0], [1, 1]]
        assert [[s.index for s in group] for group in legacy_groups] == [[0, 1], [2, 3]]
        assert legacy_reader.cursor_snapshot() is None
        assert legacy_reader.finish_prompt("e0-c0", status="completed") is None
        assert legacy_reader.advance_prompt_turns("e0-c0", 1) is None


@pytest.mark.unit
def test_dataset_source_state_dict_persists_cursor_without_mutating_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE
        source_record = make_task_source(tmp_path, token="tok-1", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(source_record.to_record()))

        reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        reader.metadata["existing"] = "value"
        batch1 = reader.get_samples(2)
        assert [[s.metadata["prompt_id"] for s in group] for group in batch1] == [
            ["e0-c0", "e0-c0"],
            ["e0-c1", "e0-c1"],
        ]
        reader.finish_prompt("e0-c0", status="completed")
        reader.advance_prompt_turns("e0-c1", 3)

        saved = reader.state_dict()
        # Live metadata must not be mutated by state_dict().
        assert dataset_source.CURSOR_STATE_METADATA_KEY not in reader.metadata
        assert reader.metadata == {"existing": "value"}
        assert saved["metadata"]["existing"] == "value"
        assert saved["epoch_id"] == 0
        assert saved["sample_offset"] == 2
        assert dataset_source.CURSOR_STATE_METADATA_KEY in saved["metadata"]

        restored = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        restored.refresh()
        restored.load_state_dict(json.loads(json.dumps(saved)))
        assert restored.metadata == {"existing": "value"}
        assert restored.cursor_state is not None
        assert tuple(restored.cursor_state.pending) == ("e0-c1",)
        assert restored.cursor_state.pending["e0-c1"].completed_turns == 3

        # Resuming re-emits e0-c1 with its pending state before advancing to e0-c2.
        batch2 = restored.get_samples(2)
        assert [[s.metadata["prompt_id"] for s in group] for group in batch2] == [
            ["e0-c1", "e0-c1"],
            ["e0-c2", "e0-c2"],
        ]
        assert [[s.group_index for s in group] for group in batch2] == [[2, 2], [3, 3]]
        assert [[s.index for s in group] for group in batch2] == [[4, 5], [6, 7]]

        # Legacy source without cursor_state omits reef_cursor_state from state_dict().
        legacy = TaskJobSource(
            job_id="job-legacy",
            token="tok-legacy",
            tasks=tuple((name, str(tmp_path / "tasks" / name)) for name in ("t0", "t1", "t2")),
            harbor=HarborSettings(agent=None, concurrency=2),
            job_directory=str(tmp_path / "job"),
            timeout_seconds=30.0,
            skip_rollouts=0,
        )
        record_path.write_text(json.dumps(legacy.to_record()))
        legacy_reader = dataset_source.ReefDatasetSource(make_args(root, rollout_batch_size=1, rollout_shuffle=False))
        legacy_reader.metadata[dataset_source.CURSOR_STATE_METADATA_KEY] = {"stale": True}
        legacy_reader.refresh()
        legacy_saved = legacy_reader.state_dict()
        assert dataset_source.CURSOR_STATE_METADATA_KEY not in legacy_saved["metadata"]


@pytest.mark.unit
def test_dataset_source_load_state_dict_rejects_invalid_state_without_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE
        source_record = make_task_source(tmp_path, token="tok-1", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(source_record.to_record()))

        reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        reader.get_samples(1)
        prior_cursor = reader.cursor_state.to_record()
        prior_epoch = reader.epoch_id
        prior_offset = reader.sample_offset

        with pytest.raises(ValueError, match="state must be a mapping"):
            reader.load_state_dict(["not-a-mapping"])  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="metadata must be a mapping"):
            reader.load_state_dict({"metadata": "bad"})

        bad_state = reader.state_dict()
        bad_state["metadata"][dataset_source.CURSOR_STATE_METADATA_KEY] = {"epoch": -1}
        bad_state["epoch_id"] = 99
        bad_state["sample_offset"] = 99
        with pytest.raises(ValueError, match="invalid reef_cursor_state"):
            reader.load_state_dict(bad_state)

        bad_epoch = reader.state_dict()
        bad_epoch["metadata"][dataset_source.CURSOR_STATE_METADATA_KEY] = {"dataset_cursor": 0, "epoch": -1}
        with pytest.raises(ValueError):
            reader.load_state_dict(bad_epoch)

        # Existing state remains untouched after failed validation.
        assert reader.cursor_state.to_record() == prior_cursor
        assert reader.epoch_id == prior_epoch
        assert reader.sample_offset == prior_offset

        # A failed base load on an uninitialized cursor-bearing source rolls back the refresh binding.
        uninit = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        bad_cursor_base = {"metadata": {dataset_source.CURSOR_STATE_METADATA_KEY: RolloutCursorState().to_record()}}
        with pytest.raises(KeyError, match="sample_offset"):
            uninit.load_state_dict(bad_cursor_base)
        assert uninit.token is None
        assert uninit.job_id is None
        assert uninit.dataset is None
        assert uninit.cursor_state is None

        # Invalid reef_cursor_job_id is rejected before mutating live state.
        bad_job_id = reader.state_dict()
        bad_job_id["metadata"][dataset_source.CURSOR_STATE_JOB_ID_KEY] = ""
        with pytest.raises(ValueError, match="reef_cursor_job_id"):
            reader.load_state_dict(bad_job_id)
        assert reader.cursor_state.to_record() == prior_cursor

        # A failing base load rolls back every attribute on both cold and warm paths.
        def failing_base_load(self: Any, state: dict[str, Any]) -> None:
            self.sample_group_index = state["sample_group_index"]
            self.sample_index = state["sample_index"]
            self.metadata = dict(state["metadata"])
            self.epoch_id = state["epoch_id"]
            self.sample_offset = state["sample_offset"]
            self._restored_consumers = {"poisoned"}
            raise TypeError("bad epoch_id")

        partial_state: dict[str, Any] = {
            "sample_offset": 99,
            "epoch_id": None,
            "sample_group_index": 77,
            "sample_index": 88,
            "metadata": {
                "poisoned": True,
                dataset_source.CURSOR_STATE_METADATA_KEY: RolloutCursorState().to_record(),
            },
            "buffer": [],
        }
        monkeypatch.setattr(StubDataSourceWithBuffer, "load_state_dict", failing_base_load)

        cold_fail = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        cold_fail.metadata = {"initial": "cold"}
        with pytest.raises(TypeError, match="bad epoch_id"):
            cold_fail.load_state_dict(partial_state)
        assert cold_fail.token is None
        assert cold_fail.job_id is None
        assert cold_fail.dataset is None
        assert cold_fail.cursor_state is None
        assert cold_fail.sample_group_index == 0
        assert cold_fail.sample_index == 0
        assert cold_fail.metadata == {"initial": "cold"}
        assert not hasattr(cold_fail, "_restored_consumers")

        reader.metadata = {"initial": "warm"}
        reader._restored_consumers = {"initial"}
        prior_group_index = reader.sample_group_index
        prior_sample_index = reader.sample_index
        with pytest.raises(TypeError, match="bad epoch_id"):
            reader.load_state_dict(partial_state)
        assert reader.cursor_state.to_record() == prior_cursor
        assert reader.epoch_id == prior_epoch
        assert reader.sample_offset == prior_offset
        assert reader.sample_group_index == prior_group_index
        assert reader.sample_index == prior_sample_index
        assert reader.metadata == {"initial": "warm"}
        assert reader._restored_consumers == {"initial"}


@pytest.mark.unit
def test_dataset_source_load_state_dict_checks_job_id_and_allows_cold_legacy_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE

        # Legacy cold restore works before DATASET_FILE exists.
        cold_legacy = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        cold_legacy.load_state_dict(
            {
                "sample_offset": 1,
                "epoch_id": 0,
                "sample_group_index": 1,
                "sample_index": 2,
                "metadata": {"existing": "value"},
                "buffer": [],
            }
        )
        assert cold_legacy.token is None
        assert cold_legacy.sample_offset == 1
        assert cold_legacy.metadata == {"existing": "value"}

        # Save cursor checkpoint for job-1.
        job1 = make_task_source(tmp_path, token="tok-1", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(job1.to_record()))
        reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        reader.get_samples(1)
        reader.advance_prompt_turns("e0-c0", 2)
        saved = reader.state_dict()
        assert saved["metadata"][dataset_source.CURSOR_STATE_JOB_ID_KEY] == "job-1"

        # Mismatched job_id is rejected on both cold and already-refreshed sources without mutation.
        job2 = TaskJobSource(
            job_id="job-2",
            token="tok-2",
            tasks=tuple((name, str(tmp_path / "tasks" / name)) for name in ("t0", "t1", "t2")),
            harbor=HarborSettings(agent=None, concurrency=2),
            job_directory=str(tmp_path / "job"),
            timeout_seconds=30.0,
            skip_rollouts=0,
            cursor_state=RolloutCursorState(),
        )
        record_path.write_text(json.dumps(job2.to_record()))

        cold_mismatch = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        with pytest.raises(ValueError, match="does not match active job 'job-2'"):
            cold_mismatch.load_state_dict(saved)
        assert cold_mismatch.token is None
        assert cold_mismatch.job_id is None
        assert cold_mismatch.dataset is None
        assert cold_mismatch.cursor_state is None

        warm_mismatch = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        warm_mismatch.refresh()
        with pytest.raises(ValueError, match="does not match active job 'job-2'"):
            warm_mismatch.load_state_dict(saved)
        assert warm_mismatch.job_id == "job-2"
        assert warm_mismatch.cursor_state is not None
        assert warm_mismatch.cursor_state.dataset_cursor == 0

        # Same job_id with a new driver token succeeds and restores the cursor.
        job1_restarted = make_task_source(tmp_path, token="tok-1-new-driver", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(job1_restarted.to_record()))
        restarted = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        restarted.load_state_dict(saved)
        assert restarted.token == "tok-1-new-driver"
        assert restarted.job_id == "job-1"
        assert dataset_source.CURSOR_STATE_JOB_ID_KEY not in restarted.metadata
        assert restarted.cursor_state is not None
        assert restarted.cursor_state.pending["e0-c0"].completed_turns == 2

        # Legacy checkpoint with reef_cursor_state but no reef_cursor_job_id still loads.
        no_job_id = json.loads(json.dumps(saved))
        no_job_id["metadata"].pop(dataset_source.CURSOR_STATE_JOB_ID_KEY)
        legacy_cursor_reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        legacy_cursor_reader.load_state_dict(no_job_id)
        assert legacy_cursor_reader.cursor_state is not None
        assert legacy_cursor_reader.cursor_state.pending["e0-c0"].completed_turns == 2

        # A warm source refreshes to a replacement driver's token for the same job before restoring the cursor.
        job1_third_driver = make_task_source(tmp_path, token="tok-1-third-driver", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(job1_third_driver.to_record()))
        restarted.load_state_dict(saved)
        assert restarted.token == "tok-1-third-driver"
        batch = restarted.get_samples(1)
        assert [[s.metadata["prompt_id"] for s in group] for group in batch] == [["e0-c0", "e0-c0"]]
        assert restarted.cursor_state is not None
        assert restarted.cursor_state.pending["e0-c0"].completed_turns == 2


@pytest.mark.unit
def test_dataset_source_load_state_dict_before_refresh_preserves_cursor_until_token_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE
        source_record = make_task_source(tmp_path, token="tok-1", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(source_record.to_record()))

        reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        reader.get_samples(2)
        reader.finish_prompt("e0-c0", status="completed")
        reader.advance_prompt_turns("e0-c1", 3)
        saved = reader.state_dict()

        # Fresh source loads checkpoint before any refresh() while the record on disk still holds an older cursor.
        restored = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        assert restored.token is None
        restored.load_state_dict(json.loads(json.dumps(saved)))
        assert restored.token == "tok-1"
        assert restored.cursor_state is not None
        assert restored.cursor_state.pending["e0-c1"].completed_turns == 3

        batch = restored.get_samples(2)
        assert [[s.metadata["prompt_id"] for s in group] for group in batch] == [
            ["e0-c1", "e0-c1"],
            ["e0-c2", "e0-c2"],
        ]
        assert [[s.group_index for s in group] for group in batch] == [[2, 2], [3, 3]]
        assert [[s.index for s in group] for group in batch] == [[4, 5], [6, 7]]
        assert restored.cursor_state.pending["e0-c1"].completed_turns == 3

        # A real job token change still resets to the new job's cursor.
        new_job = make_task_source(tmp_path, token="tok-2", cursor_state=RolloutCursorState())
        record_path.write_text(json.dumps(new_job.to_record()))
        next_batch = restored.get_samples(1)
        assert [[s.metadata["prompt_id"] for s in group] for group in next_batch] == [["e0-c0", "e0-c0"]]
        assert restored.token == "tok-2"


@pytest.mark.unit
def test_dataset_source_load_state_dict_legacy_omission_preserves_active_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with load_dataset_source_module(monkeypatch) as dataset_source:
        root = tmp_path / "save"
        root.mkdir()
        record_path = root / DATASET_FILE
        active_cursor = RolloutCursorState()
        active_cursor.begin("e0-c0", dataset_cursor=0, epoch=0)
        active_cursor.begin("e0-c1", dataset_cursor=1, epoch=0)
        active_cursor.finish("e0-c0", status="completed")
        active_cursor.advance_turns("e0-c1", 3)
        source_record = make_task_source(tmp_path, token="tok-1", cursor_state=active_cursor)
        record_path.write_text(json.dumps(source_record.to_record()))

        reader = dataset_source.ReefDatasetSource(make_args(root, rollout_shuffle=False))
        reader.refresh()
        legacy_state = {
            "sample_offset": 9,
            "epoch_id": 9,
            "sample_group_index": 2,
            "sample_index": 4,
            "metadata": {"existing": "value"},
            "buffer": [],
        }
        reader.load_state_dict(legacy_state)
        assert reader.metadata == {"existing": "value"}
        assert reader.cursor_state is not None
        assert tuple(reader.cursor_state.pending) == ("e0-c1",)
        assert reader.cursor_state.pending["e0-c1"].completed_turns == 3
        assert reader.epoch_id == 0
        assert reader.sample_offset == 2

        batch = reader.get_samples(1)
        assert [[s.metadata["prompt_id"] for s in group] for group in batch] == [["e0-c1", "e0-c1"]]
        finished = reader.finish_prompt("e0-c1", status="completed")
        assert finished is not None
        assert finished.status == "completed"

        # Explicit None still clears the cursor.
        explicit_clear = dict(legacy_state)
        explicit_clear["metadata"] = {dataset_source.CURSOR_STATE_METADATA_KEY: None}
        reader.load_state_dict(explicit_clear)
        assert reader.cursor_state is None
        assert reader.epoch_id == 9
        assert reader.sample_offset == 9
