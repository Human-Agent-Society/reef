"""Checkpoint arithmetic, crash recovery, and persistence across Slime driver restarts."""

import statistics
from contextlib import closing
from itertools import accumulate, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="Slime workers require the optional Ray runtime")

from reef.train.slime_backend.reef_adapters.batches import check_step_counts, rank_step_counts
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    MEGATRON_TRACKER,
    is_optimizer_state_loaded,
)
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from tests.support.slime_component import checkpoint_storage


# Fixes: b7a37410f, 63bac1e31
@pytest.mark.property
@settings(deadline=None)
@given(st.integers(1, 10**8), st.booleans(), st.booleans(), st.booleans())
def test_cold_start_reserves_only_the_configured_checkpoint(size, lora, optimizer, critic):
    """An HF-only source suffices. Full training reserves space for a critic and optimizer only if configured."""
    copies = (8 if optimizer else 2) * (2 if critic else 1)
    expected = size * 6 // 5 if lora else size * copies
    usage = SimpleNamespace(total=expected * 3, free=expected)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        source.mkdir()
        storage = CheckpointStorage(
            RetentionSettings(max_storage_bytes=expected, min_free_space_bytes=0),
            disk_usage=lambda _: usage,
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            source_hf=source,
            critic_root=root / "critic" if critic else None,
            saves_optimizer=optimizer,
            lora=lora,
            measure=lambda _: size,
        )
        # Both the logical cap and the filesystem have exactly enough space.
        with storage.admit(rollout_id=0) as admitted:
            assert admitted["reservation_bytes"] == expected and not admitted["blocked"]
        usage.free -= 1
        with storage.admit(rollout_id=0) as short:
            assert short["blocked"] and not short["delete"]
            assert any("free-space floor" in reason for reason in short["reasons"])
        usage.free += 1
        assert not storage.validate_capacity()["blocked"]


# Fixes: 1de2e837f, ba505987d
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.integers(0, 20), st.integers(1, 5), st.integers(0, 10000), st.booleans(), st.booleans())
@example(1, 2, 16, False, True)
def test_an_interrupted_checkpoint_uses_the_original_save_policy(index, interval, count, optimizer, published):
    """Replay the save receipt before or after catalog publication under a different critic and optimizer policy."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = checkpoint_storage(
            root, critic_root=root / "critic", critic_save_interval=interval, saves_optimizer=optimizer
        )
        publish = storage.complete

        def interrupt(*args, **kwargs):
            if published:
                publish(*args, **kwargs)
            raise OSError("driver stopped")

        with storage.admit(rollout_id=index), pytest.MonkeyPatch.context() as patch:
            hf, *iterations = storage.required_assets(index)
            assert len(iterations) == 1 + int((index + 1) % interval == 0)
            hf.mkdir(parents=True)
            counts = {path.parent.name: count + pos for pos, path in enumerate(iterations)}
            for path in iterations:
                save_scheduler_progress(path.parent, index, counts[path.parent.name])
                path.mkdir(parents=True)
                (path.parent / MEGATRON_TRACKER).write_text(str(index))
            patch.setattr(storage, "complete", interrupt)
            with pytest.raises(OSError, match="driver stopped"):
                storage.record_saved("job", index, reward=0.5, schedule_state=None)

        alternate = checkpoint_storage(root, saves_optimizer=not optimizer)
        receipt = storage.receipt_path.read_bytes()
        alternate.validate_capacity(reconcile=False)
        assert storage.receipt_path.read_bytes() == receipt
        for restarted in (alternate, storage):
            assert not restarted.validate_capacity()["blocked"]
            assert not restarted.receipt_path.exists()
            record = restarted.completed_record("job", index)
            assert record["has_optimizer_state"] is optimizer
            assert is_optimizer_state_loaded(restarted.megatron_root, index, None) is optimizer
            assert not is_optimizer_state_loaded(restarted.megatron_root, index, False)
            if not optimizer:
                with pytest.raises(ValueError, match="states that it holds none"):
                    is_optimizer_state_loaded(restarted.megatron_root, index, True)
            assert record["scheduler_samples"] == counts
            assert record["reward"] == 0.5
            assert record["bytes"] == 1 + len(iterations)
        assert alternate.completed_record("job", index) == storage.completed_record("job", index)


# Fixes: 21710708f
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.lists(st.sampled_from([-1e308, 0.0, 1e308]), min_size=2, max_size=6))
@example([1e308, 1e308])
@example([-1e308, -1e308, 1e308])
def test_checkpoint_rewards_match_an_exact_average(rewards):
    """Drive real SFT preparation, saving and retention against CPU test workers, including overflowing sums."""
    from tests.support.slime_stack import Stack, batch_for

    with TemporaryDirectory() as directory:
        stack = Stack(Path(directory))
        with closing(stack.component):
            mean = statistics.mean(rewards)
            for step, batch in enumerate((rewards, rewards[::-1])):
                status = stack.run("sft", step=step, batch=batch_for(step, rewards=tuple(batch)))
                assert status.state == "finished", status.error
                assert len(status.checkpoints) == 1
                assert stack.storage.completed_record(f"job-{step}", step)["reward"] == mean
            assert [r for r, _ in stack.group.train_calls] == [0, 1]
            assert stack.storage.completed_record("job-0", 0)["reward"] == mean


# Fixes: 3d4b5e628, fb23eae1a
@pytest.mark.property
@given(st.lists(st.lists(st.integers(0, 10), min_size=1, max_size=8), min_size=1, max_size=5), st.integers(1, 4))
@example([[1, 0], [0, 0], [2]], 1)
def test_step_validation_is_independent_of_microbatch_boundaries(steps, width):
    """Reject exactly those plans containing a step with no loss tokens, identifying the first such step."""
    counts = [value for step in steps for value in step]
    batches, sizes = [], []
    offset = 0
    for step in steps:
        parts = [range(offset + i, offset + min(i + width, len(step))) for i in range(0, len(step), width)]
        sizes.append(len(parts))
        batches.extend(parts)
        offset += len(step)
    actual = rank_step_counts(counts, batches, sizes)
    assert actual == [n for step in steps for n in (len(step), step.count(0), sum(step))]
    global_sizes = [len(step) for step in steps]
    # Repack every step as a single reversed microbatch. Its counts must be unchanged.
    ends = list(accumulate(global_sizes, initial=0))
    repacked = [range(right - 1, left - 1, -1) for left, right in pairwise(ends)]
    assert rank_step_counts(counts, repacked, [1] * len(steps)) == actual
    # Repartition across ranks, including ranks with no local samples for a step.
    ranks = [
        rank_step_counts(counts, [part[rank::width] for part in repacked], [1] * len(steps)) for rank in range(width)
    ]
    assert [sum(values) for values in zip(*ranks, strict=True)] == actual
    empty = next((i for i, row in enumerate(steps) if not any(row)), None)
    if empty is None:
        check_step_counts(actual, global_sizes)
    else:
        with pytest.raises(RuntimeError, match=f"optimizer step {empty} .*--rollout-sample-filter-path"):
            check_step_counts(actual, global_sizes)


# Fixes: 3d03576c5
@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.booleans(), st.integers(0, 500), st.booleans())
@example(True, 0, True)
def test_an_explicit_actor_survives_a_distinct_bridge_reference(hugging_face, iteration, reference):
    """Both a tracked Megatron checkpoint and an HF actor take precedence over first-start fallbacks."""
    from reef.train.slime_backend.reef_adapters.startup import use_megatron_bridge_first_start_load

    with TemporaryDirectory() as directory:
        actor = Path(directory) / "actor"
        actor.mkdir()
        if hugging_face:
            (actor / "config.json").write_text('{"model_type": "qwen3"}')
        else:
            (actor / MEGATRON_TRACKER).write_text(str(iteration))
        start = 0 if hugging_face else iteration + 1
        other = str(Path(directory) / "reference") if reference else None
        args = SimpleNamespace(
            megatron_to_hf_mode="bridge",
            load=str(actor),
            ref_load=other,
            hf_checkpoint=str(actor) if hugging_face else str(Path(directory) / "base"),
            start_rollout_id=start,
        )
        use_megatron_bridge_first_start_load(args)
        assert (args.load, args.ref_load, args.start_rollout_id) == (str(actor), other, start)
        # Removing recognition of the actor re-enables first-start selection.
        marker = actor / ("config.json" if hugging_face else MEGATRON_TRACKER)
        marker.unlink()
        args.hf_checkpoint = str(Path(directory) / "base")
        use_megatron_bridge_first_start_load(args)
        assert (args.load, args.start_rollout_id) == (other or args.hf_checkpoint, 0)


# Fixes: daeaf4d42
@pytest.mark.property
@given(st.integers(1, 10000), st.integers(1, 512), st.integers(1, 64), st.integers(1, 10000))
def test_legacy_weights_only_restart_preserves_sample_progress(start, batch, repeats, existing):
    """Rebuild a missing scheduler count from all preceding rollouts. Never advance a restored scheduler twice."""
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import restore_scheduler_progress

    args = SimpleNamespace(no_load_optim=True, rollout_batch_size=batch, n_samples_per_prompt=repeats)
    scheduler = SimpleNamespace(num_steps=0)

    def advance(*, increment):
        scheduler.num_steps += increment

    scheduler.step = advance
    expected = start * batch * repeats
    assert restore_scheduler_progress(args, start, scheduler) == scheduler.num_steps == expected
    assert restore_scheduler_progress(args, start, scheduler) == 0 and scheduler.num_steps == expected
    scheduler.num_steps = existing
    assert restore_scheduler_progress(args, start, scheduler) == 0 and scheduler.num_steps == existing
    scheduler.num_steps = 0
    args.use_stateless_adam = True
    assert restore_scheduler_progress(args, start, scheduler) == 0 and scheduler.num_steps == 0


# Fixes: 58ee05147
@pytest.mark.property
@given(st.integers(1, 4), st.integers(1, 4), st.integers(1, 4), st.integers(1, 100))
@example(2, 2, 2, 6)
@example(2, 2, 2, 7)
def test_sft_step_admission_keeps_whole_microbatch_groups_on_every_rank(dp, group, size, rows):
    from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
    from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor

    processor = TrainingBatchProcessor(
        SlimeArguments(use_dynamic_batch_size=False, micro_batch_size=size, reef_rollout_tensor_dtypes={}),
        {"dp_size": dp, "vpp_size": 2, "microbatch_group_size_per_vp_stage": group},
    )
    valid = dp * group * size

    def plan(*steps):
        return {"rollout_ids": list(range(sum(steps))), "external_step_sizes": steps}

    # The first step may have been admitted with a previous worker layout.
    processor.check_external_steps(plan(rows, valid), 1)
    if len(range(0, rows, size)) % (dp * group):
        with pytest.raises(ValueError, match="Slime optimizer step 1"):
            processor.check_external_steps(plan(rows), 0)
        with pytest.raises(ValueError, match="Slime optimizer step 8"):
            processor.check_external_steps(plan(valid, rows), 1, step_offset=6)
    else:
        processor.check_external_steps(plan(rows), 0)
        processor.check_external_steps(plan(valid, rows), 1, step_offset=6)
