"""Tests wiring ``RolloutCursorState`` into ``TaskJobSource`` and ``ReefDatasetSource`` (Part of #2308)."""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import random
import sys
import types
from argparse import Namespace
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.rollout_state import RolloutCursorState, TaskJobSource
from reef.train.task_rollouts import HarborSettings


class StubSample:
    """Minimal stand-in for Slime's ``Sample`` used by cursor recovery tests.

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
    """Minimal stand-in for Slime's ``RolloutDataSourceWithBuffer`` used by cursor recovery tests.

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


def check_groups(groups, positions, start, shuffle):
    """Reconstruct each task independently from Slime's per-epoch seed and the absolute cursor."""
    assert len(groups) == len(positions)
    for index, (position, group) in enumerate(zip(positions, groups, strict=True), start):
        epoch, offset = divmod(position, 3)
        names = ["t0", "t1", "t2"]
        if shuffle:
            random.Random(11 + epoch).shuffle(names)
        assert [(s.prompt, s.metadata["prompt_id"], s.group_index, s.index) for s in group] == [
            (names[offset], f"e{epoch}-c{offset}", index, 2 * index + i) for i in range(2)
        ]


@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=9), st.integers(1, 10), st.booleans())
@example([True, False], 3, False)
@example([False, True, False, True, False, True, False], 2, True)
def test_cursor_snapshots_replay_only_pending_work_with_the_right_worker_counters(completed, turns, shuffle):
    with (
        TemporaryDirectory() as tmp,
        pytest.MonkeyPatch.context() as patch,
        load_dataset_source_module(patch) as module,
    ):
        root = Path(tmp)
        path = root / DATASET_FILE
        source = make_task_source(root, token="first", cursor_state=RolloutCursorState())
        path.write_text(json.dumps(source.to_record()))

        def new_reader():
            return module.ReefDatasetSource(make_args(root, rollout_shuffle=shuffle))

        reader = new_reader()
        reader.metadata = {"existing": "value"}
        count = len(completed)
        check_groups(reader.get_samples(count), range(count), 0, shuffle)
        assert reader.get_samples(0) == []
        assert (reader.sample_group_index, reader.sample_index) == (count, 2 * count)
        pending = {}
        for i, done in enumerate(completed):
            key = f"e{i // 3}-c{i % 3}"
            if done:
                assert reader.finish_prompt(key, status="completed").status == "completed"
            else:
                pending[key] = i
                assert reader.advance_prompt_turns(key, turns).completed_turns == turns
        saved = json.loads(json.dumps(reader.state_dict()))
        cursor = reader.cursor_snapshot()
        assert saved["metadata"][module.CURSOR_STATE_METADATA_KEY] == cursor
        assert reader.metadata == {"existing": "value"} and saved["metadata"]["existing"] == "value"
        assert (saved["epoch_id"], saved["sample_offset"]) == ((count - 1) // 3, 1 + (count - 1) % 3)
        assert cursor["dataset_cursor"] == saved["sample_offset"]
        assert [row["completed_turns"] for row in cursor["pending"]] == [turns] * len(pending)

        # A fresh worker can recover either from the driver's JSON record or from its own data-source state.
        recovered = RolloutCursorState.from_record(json.loads(json.dumps(cursor)))
        source = replace(source, token="next", cursor_state=recovered)
        path.write_text(json.dumps(source.to_record()))
        assert TaskJobSource.from_record(json.loads(path.read_text())).to_record() == source.to_record()
        from_driver, from_state = new_reader(), new_reader()
        from_driver.refresh()
        path.write_text(json.dumps(replace(source, cursor_state=RolloutCursorState()).to_record()))
        from_state.load_state_dict(saved)
        assert from_state.metadata == reader.metadata
        for restarted, start in ((from_driver, 0), (from_state, count)):
            assert restarted.cursor_snapshot() == cursor
            assert set(restarted.cursor_state.pending) == set(pending)
            assert all(r.completed_turns == turns for r in restarted.cursor_state.pending.values())
            positions = [*pending.values(), count]
            batch = restarted.get_samples(len(positions))
            check_groups(batch, positions, start, shuffle)
            for i, group in enumerate(batch):
                status = "completed" if i < len(pending) else "aborted"
                assert restarted.finish_prompt(group[0].metadata["prompt_id"], status=status).status == status
            check_groups(restarted.get_samples(2), range(count + 1, count + 3), start + len(positions), shuffle)
            emitted = start + len(positions) + 2
            assert (restarted.sample_group_index, restarted.sample_index) == (emitted, 2 * emitted)
        assert reader.cursor_snapshot() == cursor


@pytest.mark.integration
def test_legacy_task_record_omits_cursor_and_drops_stale_tracking_metadata(tmp_path, monkeypatch):
    with load_dataset_source_module(monkeypatch) as module:
        source = replace(make_task_source(tmp_path, token="legacy"), skip_rollouts=1)
        with pytest.raises(TypeError, match="RolloutCursorState"):
            replace(source, cursor_state="bad")
        record = source.to_record()
        assert "cursor_state" not in record and TaskJobSource.from_record(record).cursor_state is None
        (tmp_path / DATASET_FILE).write_text(json.dumps(record))
        reader = module.ReefDatasetSource(make_args(tmp_path, rollout_batch_size=1))
        reader.metadata = {
            module.CURSOR_STATE_METADATA_KEY: {"stale": True},
            module.CURSOR_STATE_JOB_ID_KEY: "wrong",
            "other": 3,
        }
        groups = reader.get_samples(2)
        assert [(s.prompt, s.group_index, s.index) for group in groups for s in group] == [
            (f"t{1 + i // 2}", i // 2, i) for i in range(4)
        ]
        assert reader.cursor_snapshot() is None
        assert reader.finish_prompt("e0-c0", status="completed") is None
        assert reader.advance_prompt_turns("e0-c0", 1) is None
        assert reader.state_dict()["metadata"] == {"other": 3}
        assert len(reader.metadata) == 3


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 8), st.booleans())
@example(1, True)
@example(2, False)
def test_invalid_cursor_restore_is_atomic_and_retriable_after_partial_base_load(count, warm):
    with (
        TemporaryDirectory() as tmp,
        pytest.MonkeyPatch.context() as patch,
        load_dataset_source_module(patch) as module,
    ):
        root = Path(tmp)
        source = make_task_source(root, token="current", cursor_state=RolloutCursorState())
        (root / DATASET_FILE).write_text(json.dumps(source.to_record()))
        origin = module.ReefDatasetSource(make_args(root))
        origin.get_samples(count)
        saved = origin.state_dict()
        reader = module.ReefDatasetSource(make_args(root))
        if warm:
            reader.get_samples(count + 1)
            reader._restored_consumers = {"initial"}
        reader.metadata = {"initial": "warm" if warm else "cold"}
        key = module.CURSOR_STATE_METADATA_KEY
        before = reader.state_dict()
        binding = (reader.token, reader.job_id, reader.dataset, reader.cursor_snapshot())

        def assert_unchanged():
            assert reader.state_dict() == before
            assert (reader.token, reader.job_id, reader.dataset, reader.cursor_snapshot()) == binding
            assert getattr(reader, "_restored_consumers", None) == ({"initial"} if warm else None)

        for invalid, reason in [
            (["bad"], "state must be a mapping"),
            ({"metadata": "bad"}, "metadata must be a mapping"),
            ({"metadata": {key: {"epoch": -1}}, "epoch_id": 99, "sample_offset": 99}, "invalid reef_cursor_state"),
            ({"metadata": {key: {"epoch": -1, "dataset_cursor": 0}}}, "epoch"),
            ({"metadata": {module.CURSOR_STATE_JOB_ID_KEY: ""}}, "reef_cursor_job_id"),
        ]:
            with pytest.raises(ValueError, match=reason):
                reader.load_state_dict(invalid)
            assert_unchanged()
        with pytest.raises(KeyError, match="sample_offset"):
            reader.load_state_dict({"metadata": saved["metadata"]})
        assert_unchanged()
        base_load = StubDataSourceWithBuffer.load_state_dict

        def partially_load(self, state):
            base_load(
                self,
                {
                    **state,
                    "sample_offset": 99,
                    "epoch_id": None,
                    "sample_group_index": 77,
                    "sample_index": 88,
                    "metadata": {"poisoned": True},
                },
            )
            self._restored_consumers = {"poisoned"}
            raise TypeError("bad epoch_id")

        with patch.context() as fail:
            fail.setattr(StubDataSourceWithBuffer, "load_state_dict", partially_load)
            with pytest.raises(TypeError, match="bad epoch_id"):
                reader.load_state_dict(saved)
        assert_unchanged()
        reader.load_state_dict(saved)
        assert reader.state_dict() == saved
        check_groups(reader.get_samples(count + 1), range(count + 1), count, False)


@pytest.mark.integration
def test_cursor_restore_binds_to_job_identity_and_preserves_legacy_omissions(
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
        job2 = replace(job1, job_id="job-2", token="tok-2")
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

        # A legacy state with missing cursor fields must preserve pending work.
        restarted.finish_prompt("e0-c0", status="completed")
        restarted.get_samples(1)
        restarted.advance_prompt_turns("e0-c1", 3)
        legacy_state = {
            "sample_offset": 9,
            "epoch_id": 9,
            "sample_group_index": 2,
            "sample_index": 4,
            "metadata": {"existing": "value"},
            "buffer": [],
        }
        restarted.load_state_dict(legacy_state)
        assert restarted.metadata == {"existing": "value"}
        assert restarted.cursor_state is not None
        assert tuple(restarted.cursor_state.pending) == ("e0-c1",)
        assert restarted.cursor_state.pending["e0-c1"].completed_turns == 3
        assert restarted.epoch_id == 0
        assert restarted.sample_offset == 2

        batch = restarted.get_samples(1)
        assert [[s.metadata["prompt_id"] for s in group] for group in batch] == [["e0-c1", "e0-c1"]]
        finished = restarted.finish_prompt("e0-c1", status="completed")
        assert finished is not None
        assert finished.status == "completed"

        # Explicit None still clears the cursor.
        explicit_clear = dict(legacy_state)
        explicit_clear["metadata"] = {dataset_source.CURSOR_STATE_METADATA_KEY: None}
        restarted.load_state_dict(explicit_clear)
        assert restarted.cursor_state is None
        assert restarted.epoch_id == 9
        assert restarted.sample_offset == 9
        assert dataset_source.CURSOR_STATE_METADATA_KEY not in restarted.state_dict()["metadata"]
        assert restarted.cursor_snapshot() is None and not restarted.metadata


# Fixes: 72432f462, 5b94174a2
@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(count=st.integers(1, 8), width=st.integers(1, 18), skip=st.integers(0, 4))
@example(count=3, width=8, skip=1)
@example(count=6, width=3, skip=0)
def test_dataset_batches_must_tile_the_file_while_task_batches_wrap(count, width, skip):
    with (
        TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
        load_dataset_source_module(patch) as module,
    ):
        root = Path(directory)
        names = [f"q{i}" for i in range(count)]
        # Slime owns tokenization and filtering. Reef admits the remaining usable prompts.
        patch.setattr(module, "Dataset", lambda path, **kwargs: names)
        source = module.ReefDatasetSource(make_args(root, rollout_batch_size=width))
        if count % width:
            with pytest.raises(ValueError, match="do not fill batches"):
                source.load_dataset("prompts.jsonl")
        else:
            assert source.load_dataset("prompts.jsonl") == names
        record = TaskJobSource(
            "job", "token", tuple((name, str(root / name)) for name in names), HarborSettings(), str(root), 30.0, skip
        )
        (root / DATASET_FILE).write_text(json.dumps(record.to_record()))
        # Partition the second request unevenly. Chunking cannot change prompt or group identities.
        split = width // 2
        groups = source.get_samples(width) + source.get_samples(split) + source.get_samples(width - split)
        assert [s.group_index for group in groups for s in group] == [i // 2 for i in range(4 * width)]
        assert [[s.prompt for s in group] for group in groups] == [
            [names[i % count]] * 2 for i in range(skip * width, (skip + 2) * width)
        ]
        assert [s.index for group in groups for s in group] == list(range(4 * width))
