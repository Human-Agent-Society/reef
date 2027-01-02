"""The data source of Slime's rollout manager for dataset jobs and task jobs: the prompts the save root records.

Slime's rollout manager builds its data source once and keeps it for the
serving session, across jobs. ``ReefDatasetSource`` therefore reads the job
from ``DATASET_FILE`` (``reef.train.slime_backend.dataset``) when it serves
prompts. A new token loads the job's prompts and skips those of the
rollouts that the job trained before this driver. A dataset job's prompts come
from Slime's own ``Dataset``, with the tokenizer, chat template and prompt
length limit of Slime's arguments. A task job's prompts are its tasks
(``reef.train.slime_backend.rollouts``): each names its task and the
generate function that runs a Harbor rollout of it. One class serves both kinds,
since a serving session has one data source and can run both kinds of job. Only
the rollout manager's process imports this module.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from slime.data.data_source import RolloutDataSourceWithBuffer
from slime.utils.data import Dataset
from slime.utils.processing_utils import load_processor, load_tokenizer
from slime.utils.types import Sample

from reef.storage.durable_files import read_json
from reef.train.slime_backend.dataset import DATASET_FILE, save_root
from reef.train.slime_backend.rollout_state import (
    PartialRolloutRecord,
    RolloutCursorState,
    TaskJobSource,
    TaskPrompts,
    task_batch_count,
)
from reef.train.slime_backend.rollouts import GENERATE_FUNCTION_PATH

CURSOR_STATE_JOB_ID_KEY = "reef_cursor_job_id"
CURSOR_STATE_METADATA_KEY = "reef_cursor_state"


class ReefDatasetSource(RolloutDataSourceWithBuffer):
    """Serve the current job's prompts to Slime's rollout manager.

    Slime creates one source per serving session with its parsed arguments.
    The arguments include a checkpoint path template and a positive rollout batch size.
    ``record_path`` is ``DATASET_FILE`` in the absolute save root derived from the template.
    ``token`` is None until the first successful refresh, then it is the token of the loaded record.
    The tokenizer and processor start as None. Slime loads them from the configured checkpoint for file datasets.

    After refresh, ``dataset`` holds the ordered prompts of the loaded job.
    For a file dataset, Slime keeps prompt rows that pass the length limit, including duplicate rows.
    Their count is a positive multiple of ``rollout_batch_size``.
    A task job has one prompt per recorded task and can have a partially filled last batch.
    The inherited cursor and buffer track Slime's position and pending sample groups for the loaded job.
    When a task job records ``cursor_state``, it tracks pending incomplete prompts and is the authoritative cursor.
    """

    def __init__(self, args: Any) -> None:
        super().__init__(args)
        self.record_path = save_root(args.save_hf) / DATASET_FILE
        # The token of the record whose job this source serves.
        self.token: str | None = None
        self.job_id: str | None = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.cursor_state: RolloutCursorState | None = None
        # The directory of the task job that this source serves, or None for a dataset job.
        self.job_directory: Path | None = None
        # The task job's ``max_weights_age``.
        self.max_weights_age: int | None = None

    def load_dataset(self, path: str) -> Dataset:
        """Read the JSONL file at ``path`` with Slime's prompt format and length limit.

        Returns:
            The Slime dataset of usable prompts in file order.

        Raises:
            RuntimeError: The dataset has no usable prompts.
            ValueError: The positive usable prompt count is not a multiple of the rollout batch size.
        """
        args = self.args
        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
            self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        dataset = Dataset(
            path,
            tokenizer=self.tokenizer,
            processor=self.processor,
            max_length=args.rollout_max_prompt_len,
            prompt_key=args.input_key,
            multimodal_keys=args.multimodal_keys,
            label_key=args.label_key,
            metadata_key=args.metadata_key,
            tool_key=args.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            seed=args.rollout_seed,
        )
        prompt_count = len(dataset)
        if not prompt_count:
            raise RuntimeError(f"the dataset {path} has no prompt within --rollout-max-prompt-len")
        if prompt_count % args.rollout_batch_size:
            raise ValueError(
                f"the dataset {path} has {prompt_count} usable prompts, which do not fill batches of "
                f"{args.rollout_batch_size}. Choose a --rollout-batch-size that divides the usable prompt count."
            )
        return dataset

    def refresh(self) -> None:
        """Load the job's prompts when the recorded token changes.

        Reset Slime's buffer. For a task job with ``cursor_state``, restore ``epoch_id`` and ``sample_offset`` from
        that cursor and ignore ``skip_rollouts``. Otherwise position the cursor after
        ``skip_rollouts * rollout_batch_size`` prompts. Shuffle for that cursor's epoch if Slime enables shuffling.
        Raise RuntimeError for a missing record and propagate errors from loading the recorded job.
        """
        record = read_json(self.record_path)
        if record is None:
            raise RuntimeError(f"no dataset job is recorded in {self.record_path}")
        if record["token"] == self.token:
            return
        args = self.args
        if "tasks" in record:
            source = TaskJobSource.from_record(record)
            self.dataset = TaskPrompts(
                [
                    Sample(
                        prompt=name,
                        generate_function_path=GENERATE_FUNCTION_PATH,
                        metadata={"task": name, "path": path, "token": record["token"]},
                    )
                    for name, path in source.tasks
                ],
                args.rollout_seed,
            )
            self.cursor_state = source.cursor_state
            self.job_directory = Path(source.job_directory)
            self.max_weights_age = source.harbor.max_weights_age
        else:
            self.dataset = self.load_dataset(record["path"])
            self.cursor_state = None
            self.job_directory = None
            self.max_weights_age = None
        # The previous job's aborted groups are not this job's prompts.
        self.buffer: list[Any] = []
        if self.cursor_state is not None:
            self.epoch_id = self.cursor_state.epoch
            self.sample_offset = self.cursor_state.dataset_cursor
        else:
            self.epoch_id, self.sample_offset = divmod(
                record["skip_rollouts"] * args.rollout_batch_size, len(self.dataset)
            )
        if "tasks" not in record:
            self.sample_group_index = record["skip_rollouts"] * args.rollout_batch_size
            self.sample_index = self.sample_group_index * args.n_samples_per_prompt
        if args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)
        self.token = record["token"]
        record_job_id = record.get("job_id")
        self.job_id = record_job_id if isinstance(record_job_id, str) and record_job_id else None

    def get_samples(self, num_samples: int) -> list[list[Any]]:
        """Read up to ``num_samples`` prompt groups (a nonnegative count) from the current job.

        For tasks and datasets, return exactly that many groups in Slime's source order. Each group has
        ``n_samples_per_prompt`` samples sharing one ``group_index``, and each sample receives a distinct ``index``.
        When ``cursor_state`` is active, pending incomplete prompts are emitted before advancing the cursor and each
        sample carries ``metadata["prompt_id"]``; callers must call ``finish_prompt()`` once a prompt group reaches a
        terminal outcome so it leaves ``pending``.
        Bound each read to one epoch so a refill can span any number of wraps.
        """
        self.refresh()
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 0:
            raise ValueError(f"num_samples must be a non-negative integer, got {num_samples!r}")
        if isinstance(self.dataset, TaskPrompts) and self.cursor_state is not None:
            if num_samples == 0:
                return []
            batch, _ = self.cursor_state.next_batch(self.dataset, num_samples, shuffle=bool(self.args.rollout_shuffle))
            cursor_groups: list[list[Any]] = []
            for prompt_id, prompt_sample in batch:
                group: list[Any] = []
                for _ in range(self.args.n_samples_per_prompt):
                    sample = copy.deepcopy(prompt_sample)
                    metadata = dict(sample.metadata) if isinstance(sample.metadata, dict) else {}
                    metadata["prompt_id"] = prompt_id
                    sample.metadata = metadata
                    sample.group_index = self.sample_group_index
                    sample.index = self.sample_index
                    self.sample_index += 1
                    group.append(sample)
                self.sample_group_index += 1
                cursor_groups.append(group)
            self.epoch_id = self.cursor_state.epoch
            self.sample_offset = self.cursor_state.dataset_cursor
            return cursor_groups
        # Slime reads at most one new epoch per call.
        groups = []
        while num_samples > 0:
            size = min(num_samples, len(self.dataset))
            groups.extend(super().get_samples(size))
            num_samples -= size
        return groups

    def next_groups(self, window: int) -> list[list[Any]]:
        """Give out the next prompt groups of a task job with ``cursor_state``, until ``window`` groups run.

        A group runs from here until ``finish_prompt``. The job's last batch ends the plan, so no group starts that no
        batch would train. ``RuntimeError``: the job has no ``cursor_state``.
        """
        self.refresh()
        cursor = self.cursor_state
        if cursor is None:
            raise RuntimeError("overlapping rollouts need a task job whose driver recorded a cursor")
        batch_size = self.args.rollout_batch_size
        prompts = len(self.dataset)
        unfinished = task_batch_count(prompts, batch_size) * batch_size - cursor.finished(prompts)
        return self.get_samples(max(0, min(window, unfinished) - len(cursor.running)))

    def finish_prompt(self, prompt_id: str, *, status: str) -> PartialRolloutRecord | None:
        """Mark ``prompt_id`` terminal in ``cursor_state`` when partial-rollout tracking is active."""
        if self.cursor_state is None:
            return None
        return self.cursor_state.finish(prompt_id, status=status)

    def advance_prompt_turns(self, prompt_id: str, completed_turns: int) -> PartialRolloutRecord | None:
        """Update ``completed_turns`` for ``prompt_id`` in ``cursor_state`` when active."""
        if self.cursor_state is None:
            return None
        return self.cursor_state.advance_turns(prompt_id, completed_turns)

    def cursor_snapshot(self) -> dict[str, Any] | None:
        """Serialize ``cursor_state`` for checkpointing, or return None when tracking is inactive."""
        if self.cursor_state is None:
            return None
        return self.cursor_state.to_record()

    def state_dict(self) -> dict[str, Any]:
        """Include ``cursor_state`` in Slime's data-source checkpoint without mutating live metadata."""
        state = dict(super().state_dict())
        metadata_raw = state.get("metadata")
        metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
        if self.cursor_state is not None:
            metadata[CURSOR_STATE_METADATA_KEY] = self.cursor_state.to_record()
            if self.job_id is not None:
                metadata[CURSOR_STATE_JOB_ID_KEY] = self.job_id
            state["epoch_id"] = self.cursor_state.epoch
            state["sample_offset"] = self.cursor_state.dataset_cursor
        else:
            metadata.pop(CURSOR_STATE_METADATA_KEY, None)
            metadata.pop(CURSOR_STATE_JOB_ID_KEY, None)
        state["metadata"] = metadata
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore Slime's data-source checkpoint and validate ``cursor_state`` before mutating live state.

        Bind the current job record before applying an active cursor so the next ``refresh()`` does not overwrite
        the restored cursor, including when a warm source has not seen a replacement driver's token for the same job. Defer ``refresh()`` for legacy checkpoints without a
        cursor so cold restore does not require a published record. Reject checkpoints whose ``reef_cursor_job_id``
        does not match the active job. Keep an active cursor when a legacy checkpoint omits ``reef_cursor_state``;
        clear it only when the key is explicitly None.
        """
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping")
        metadata_raw = state.get("metadata")
        if metadata_raw is not None and not isinstance(metadata_raw, Mapping):
            raise ValueError("state metadata must be a mapping or None")
        metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
        saved_job_id: str | None = None
        if CURSOR_STATE_JOB_ID_KEY in metadata:
            raw_job_id = metadata.pop(CURSOR_STATE_JOB_ID_KEY)
            if raw_job_id is not None:
                if not isinstance(raw_job_id, str) or not raw_job_id:
                    raise ValueError("reef_cursor_job_id must be a non-empty string or None")
                saved_job_id = raw_job_id
        has_cursor_key = CURSOR_STATE_METADATA_KEY in metadata
        parsed_cursor: RolloutCursorState | None = None
        if has_cursor_key:
            raw_cursor = metadata.pop(CURSOR_STATE_METADATA_KEY)
            if raw_cursor is not None:
                if not isinstance(raw_cursor, Mapping):
                    raise ValueError("reef_cursor_state must be a mapping or None")
                try:
                    parsed_cursor = RolloutCursorState.from_record(raw_cursor)
                except (KeyError, TypeError) as exc:
                    raise ValueError(f"invalid reef_cursor_state: {exc}") from exc
        clean_state = dict(state)
        clean_state["metadata"] = metadata
        should_refresh = has_cursor_key and parsed_cursor is not None
        prior_dict = {
            key: copy.copy(value) if isinstance(value, (dict, list, set)) else value
            for key, value in self.__dict__.items()
        }
        try:
            if should_refresh:
                self.refresh()
            if saved_job_id is not None and parsed_cursor is not None and saved_job_id != self.job_id:
                raise ValueError(f"reef_cursor_job_id {saved_job_id!r} does not match active job {self.job_id!r}")
            refreshed_epoch = self.epoch_id
            super().load_state_dict(clean_state)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(prior_dict)
            raise
        if has_cursor_key:
            self.cursor_state = parsed_cursor
        if self.cursor_state is not None:
            # The groups that ran before the restore do not run any more.
            self.cursor_state.running.clear()
            self.epoch_id = self.cursor_state.epoch
            self.sample_offset = self.cursor_state.dataset_cursor
        if self.args.rollout_shuffle and self.dataset is not None and self.epoch_id != refreshed_epoch:
            self.dataset.shuffle(self.epoch_id)

    def __len__(self) -> int:
        """Refresh the job and return its prompt count, independent of the cursor and buffer.

        Propagate refresh errors, including ValueError for an incompatible file dataset.
        """
        self.refresh()
        return len(self.dataset)


__all__ = ["CURSOR_STATE_JOB_ID_KEY", "CURSOR_STATE_METADATA_KEY", "ReefDatasetSource"]
