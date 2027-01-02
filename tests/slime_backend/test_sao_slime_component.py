"""Container-only tests for SAO on Slime: its wire rows and its jobs on the Slime training component.

These exercise the SAO payload builder (``build_sao_rollout_data`` in
``reef.train.slime_backend.objectives.sao.rows``), SAO jobs on ``SlimeJobRunner`` over fake
actor and critic groups, and the critic's arguments.
They transitively import ``ray`` and ``torch`` and touch no GPU.
"""

from __future__ import annotations

import logging
from itertools import product
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.core.training_jobs import JobStatus
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import to_slime_rollout_data
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.train_groups import SlimeTrainGroup
from reef.train.slime_backend.training_loop import SlimeJobRunner
from tests.support.job_data import job_data_ref
from tests.support.slime_component import (
    FakeTrainGroup,
    RecordingBatchProcessor,
    checkpoint_storage,
    finished,
    install_slime_parser_stubs,
)
from tests.support.trajectories import policy_trajectory

#: The built-in name of the SAO algorithm on Slime: each job's objective, and the workers' loss family.
SAO = "sao"


def _sao_row(
    source_id: str = "i1",
    *,
    tokens: list[int] | None = None,
    loss_mask: list[int] | None = None,
    action_mask: list[int] | None = None,
    log_probs: list[float] | None = None,
    reward: float = 0.5,
    producing_artifact_id: str | None = "artifact-3",
    rollout_created_at: float | None = 1234.5,
) -> list[object]:
    """One 8-element SAO row as emitted by Reef's remote handle."""
    tokens = [9, 1, 2, 3] if tokens is None else tokens
    loss_mask = [1, 1, 1] if loss_mask is None else loss_mask
    action_mask = list(loss_mask) if action_mask is None else action_mask
    log_probs = [-0.1, -0.2, -0.3] if log_probs is None else log_probs
    return [
        source_id,
        tokens,
        loss_mask,
        log_probs,
        reward,
        action_mask,
        producing_artifact_id,
        rollout_created_at,
    ]


def _payload(rows: list[list[object]], rollout_ids: list[int] | None = None) -> dict:
    return {
        "samples": rows,
        "rollout_ids": list(range(len(rows))) if rollout_ids is None else rollout_ids,
        "loss": "sao",
        "objective": "sao",
        # The rows train as one optimizer step.
        "external_step_sizes": [len(rows)],
    }


@pytest.mark.integration
def test_sao_parser_converts_rows_and_preserves_masks_and_source_fields() -> None:
    converted = to_slime_rollout_data(
        _payload(
            [
                _sao_row("a"),
                # An action token that does not train, and no recorded source fields.
                _sao_row(
                    "b",
                    loss_mask=[1, 0, 1],
                    action_mask=[1, 1, 1],
                    reward=1.0,
                    producing_artifact_id=None,
                    rollout_created_at=None,
                ),
                # An observation token.
                _sao_row("c", loss_mask=[1, 0, 1], action_mask=[1, 0, 1]),
            ]
        ),
        resolve_loss_family(SAO),
    )

    assert converted["loss"] == "sao"
    assert converted["tokens"] == [[9, 1, 2, 3]] * 3
    assert converted["loss_masks"] == [[1, 1, 1], [1, 0, 1], [1, 0, 1]]
    assert converted["action_masks"] == [[1, 1, 1], [1, 1, 1], [1, 0, 1]]
    assert converted["rewards"] == [0.5, 1.0, 0.5]
    assert converted["response_lengths"] == [3, 3, 3]
    assert converted["rollout_log_probs"] == [[-0.1, -0.2, -0.3]] * 3
    # The producing artifact and timestamp support the producing-artifact and queue-age metrics.
    assert converted["producing_artifact_ids"] == ["artifact-3", None, "artifact-3"]
    assert converted["rollout_created_ats"] == [1234.5, None, 1234.5]
    # No comparison-group barrier: one rollout per id, and no advantages.
    assert converted["rollout_ids"] == [0, 1, 2]
    assert "advantages" not in converted

    # A valid training mask selects a nonempty subset of actions. All other action tokens
    # can be present but excluded from loss, while observation tokens must never train.
    family = resolve_loss_family(SAO)
    for bits in product((0, 1), repeat=6):
        action, loss = list(bits[:3]), list(bits[3:])
        payload = _payload([_sao_row("control"), _sao_row("candidate", action_mask=action, loss_mask=loss)])
        if any(loss) and all(a or not b for a, b in zip(action, loss, strict=True)):
            result = to_slime_rollout_data(payload, family)
            assert result["loss_masks"] == [[1, 1, 1], loss]
            assert result["action_masks"] == [[1, 1, 1], action]
        else:
            with pytest.raises(ValueError, match=r"at least one (response|action) token|not an action token"):
                to_slime_rollout_data(payload, family)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_sao_row()[:-1], "SAO sample 0 must be"),
        (_sao_row(action_mask=[1, 1]), "action_mask length"),
        (_sao_row(loss_mask=[], action_mask=[], log_probs=[]), "empty loss_mask"),
        (_sao_row(log_probs=[-0.1, -0.2]), "rollout_log_probs length"),
        (_sao_row(tokens=[1, 2, 3]), "at least one prompt token"),
    ],
)
def test_sao_parser_rejects_a_malformed_row(row, message) -> None:
    with pytest.raises(ValueError, match=message):
        to_slime_rollout_data(_payload([row]), resolve_loss_family(SAO))
    with pytest.raises(ValueError, match=message.replace("sample 0", "sample 1")):
        to_slime_rollout_data(_payload([_sao_row("valid"), row]), resolve_loss_family(SAO))


@pytest.mark.property
def test_sao_artifact_and_rollout_ids_follow_each_row():
    family = resolve_loss_family(SAO)
    for count in range(1, 5):
        artifacts = [f"artifact-{i}" if i % 2 == 0 else None for i in range(count)]
        rows = [_sao_row(str(i), producing_artifact_id=artifact) for i, artifact in enumerate(artifacts)]
        for length in range(6):
            payload = _payload(rows, rollout_ids=list(range(length)))
            if length != count:
                with pytest.raises(ValueError, match="rollout_ids length"):
                    to_slime_rollout_data(payload, family)
                continue
            payload["producing_artifact_ids"] = artifacts
            result = to_slime_rollout_data(payload, family)
            assert result["producing_artifact_ids"] == artifacts and result["rollout_ids"] == list(range(count))
            for i in range(count):
                wrong = [*artifacts]
                wrong[i] = "wrong"
                with pytest.raises(ValueError, match="row artifact IDs do not match"):
                    to_slime_rollout_data({**payload, "producing_artifact_ids": wrong}, family)


class SaoStack:
    """A Slime component whose workers started with SAO, over fake actor and critic groups."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        critic: bool = True,
        critic_steps_per_actor: int | None = 2,
        critic_only_steps: int = 0,
        critic_save_interval: int = 1,
        rank_metrics=None,
    ) -> None:
        template = str(tmp_path / "hf" / "{rollout_id}")
        critic_root = tmp_path / "megatron-critic" if critic else None
        storage = checkpoint_storage(tmp_path, critic_root=critic_root, critic_save_interval=critic_save_interval)
        args = SlimeArguments(
            loss_family="sao",
            hf_checkpoint=None,
            global_batch_size=2,
            save_hf=template,
            start_rollout_id=0,
            critic_save=None if critic_root is None else str(critic_root),
            critic_save_interval=critic_save_interval,
            critic_steps_per_actor=critic_steps_per_actor,
            num_critic_only_steps=critic_only_steps,
            decoupled_lr=None,
            score_centering=False,
            reef_rollout_tensor_dtypes={},
        )
        self.actor = FakeTrainGroup(template, megatron_root=storage.megatron_root, rank_metrics=rank_metrics)
        self.actor.train_result = [{"values": [0.25]}]
        self.critic = None if critic_root is None else FakeTrainGroup(None, megatron_root=critic_root)
        if self.critic is not None:
            self.critic.train_result = [{"values": [0.25]}]
        self.component = SlimeJobRunner(
            args,
            cast(SlimeTrainGroup, self.actor),
            cast(SlimeTrainGroup | None, self.critic),
            batch_processor=RecordingBatchProcessor(),
            storage=storage,
            lora=False,
            loss_family=SAO,
        )
        self.component.start_jobs()
        self.start = self.component.base_start

    def run(self, step: int = 0) -> JobStatus:
        batch = JobData(
            f"batch-{step}",
            tuple(
                policy_trajectory(
                    f"s{step}-{index}",
                    (9, 1, 2, 3),
                    (1, 1, 1),
                    (-0.1, -0.2, -0.3),
                    reward,
                    action_mask=(1, 1, 1),
                    rollout_created_at=1234.5,
                ).with_training(artifact_id=producing)
                for index, (reward, producing) in enumerate(((0.5, "artifact-4"), (1.0, "artifact-3")))
            ),
        )
        method = {"objective": SAO}
        job_id = f"job-{step}"
        self.component.submit(TrainingJob(job_id, "slime", self.start, job_data_ref(batch), method, scenario="s"))
        status = finished(self.component, job_id)
        if status.checkpoints:
            self.start = status.checkpoints[-1].path
        return status


@pytest.fixture
def sao_stacks():
    built: list[SaoStack] = []

    def build(tmp_path: Path, **options) -> SaoStack:
        stack = SaoStack(tmp_path, **options)
        built.append(stack)
        return stack

    yield build
    for stack in built:
        stack.component.close()


def checkpoint_metrics(status: JobStatus):
    assert status.state == "finished", status.error
    (checkpoint,) = status.checkpoints
    return checkpoint.metrics


@pytest.mark.integration
@pytest.mark.parametrize("setting,warmup,cadence", [(None, 0, 1), (None, 10, 1), (3, 1, 2), (2, 0, 2)])
def test_sao_timeline_tracks_last_critic_values_actor_warmup_and_checkpoint_cadence(
    tmp_path, sao_stacks, monkeypatch, setting, warmup, cadence
):
    stack = sao_stacks(
        tmp_path,
        critic_steps_per_actor=setting,
        critic_only_steps=warmup,
        critic_save_interval=cadence,
        rank_metrics=[{"slime/lr": 1e-6}],
    )
    updates = 2 if setting is None else setting
    # Distinct values on every critic update expose stale results even within a rollout.
    critic, actor = stack.critic.async_train, stack.actor.async_train
    handoffs = []

    def score(rollout_id, data):
        critic(rollout_id, data)
        return [{"values": [float(len(stack.critic.train_calls))]}]

    def train(rollout_id, data, external_data=None):
        handoffs.append((rollout_id, external_data))
        return actor(rollout_id, data, external_data)

    monkeypatch.setattr(stack.critic, "async_train", score)
    monkeypatch.setattr(stack.actor, "async_train", train)
    total = max(warmup + 1, cadence)
    for i in range(total):
        metrics = checkpoint_metrics(stack.run(i))
        assert metrics["sao/actor_trained"] == int(i >= warmup)
        assert metrics["sao/critic_updates"] == updates
        assert metrics["sao/effective_token_rate"] == 1.0
        assert metrics["sao/producing_artifacts"] == 2
        if i >= warmup:
            assert metrics["slime/lr"] == pytest.approx(1e-6)
            assert set(metrics) == {
                "slime/lr",
                "values",
                "sao/critic_updates",
                "sao/actor_trained",
                "sao/producing_artifacts",
                "sao/queue_age_s_max",
                "sao/queue_age_s_mean",
                "sao/effective_token_rate",
            }
        assert stack.actor.saved == [(step, True) for step in range(i + 1)]
        assert stack.critic.saved == [(step, True) for step in range(cadence - 1, i + 1, cadence)]
    assert [i for i, _ in stack.critic.train_calls] == [i for i in range(total) for _ in range(updates)]
    assert [i for i, _ in stack.actor.train_calls] == list(range(warmup, total))
    assert handoffs == [(i, [{"values": [float((i + 1) * updates)]}]) for i in range(warmup, total)]


@pytest.mark.integration
@pytest.mark.parametrize(("interval", "warmup"), [(1, 1), (2, 2)])
def test_fresh_sao_workers_replay_only_the_remaining_critic_and_actor_updates(
    tmp_path, sao_stacks, monkeypatch, interval, warmup
):
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.single_job import SaveRoot

    data = JobData(
        "batch",
        tuple(
            policy_trajectory(
                f"s{index}", (9, 1, 2, 3), (1, 1, 1), (-0.1, -0.2, -0.3), 0.5, action_mask=(1, 1, 1)
            ).with_training(artifact_id="artifact-1")
            for index in range(6 * interval)
        ),
    )

    def attempt(name, offset, stop, progress=None):
        path = tmp_path / name
        stack = sao_stacks(path, critic_only_steps=warmup)
        root = SaveRoot(path, stack.component.storage.megatron_root)
        start = root.write_base_start(schedule_progress=progress)
        save = stack.actor.save_model

        def checkpoint(rollout_id, force_sync):
            samples = progress["scheduler_samples"] if progress else 0
            save_scheduler_progress(
                root.megatron_root, rollout_id, samples + 2 * interval * len(stack.actor.train_calls)
            )
            save(rollout_id, force_sync)

        monkeypatch.setattr(stack.actor, "save_model", checkpoint)
        monkeypatch.setattr(stack.component, "stopping", lambda _: offset + interval * len(stack.actor.saved) == stop)
        options = {"objective": SAO, "resume_step": offset, "save_interval": interval}
        job = TrainingJob("job", "slime", str(start), job_data_ref(data), options, scenario="s")
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        assert stack.component.run(job, directory)["trained_steps"] == stop
        actors = [index for index, _ in stack.actor.train_calls]
        critics = [index for index, _ in stack.critic.train_calls]
        return actors, critics, root.schedule_progress(stack.actor.saved[-1][0])

    with pytest.raises(ValueError, match="saved rollout position"):
        attempt("missing", interval, 3 * interval)
    expected_actors, expected_critics, end = attempt("reference", 0, 3 * interval)
    assert expected_actors == list(range(warmup, 3))
    assert expected_critics == [i // 2 for i in range(6)]
    assert end["next_rollout_id"] == 3 and end["scheduler_samples"] == 2 * interval * (3 - warmup)
    split = 2 if interval == 1 else interval
    actors, critics, progress = attempt("before", 0, split)
    assert progress["scheduler_samples"] == 2 * interval * max(0, split // interval - warmup)
    assert progress["next_rollout_id"] == split // interval
    more_actors, more_critics, resumed = attempt("after", split, 3 * interval, progress)
    assert actors + more_actors == expected_actors
    assert critics + more_critics == expected_critics
    assert resumed == end


@pytest.mark.integration
def test_sao_refusal_leaves_no_actor_updates_or_checkpoint_tracker(tmp_path, sao_stacks) -> None:
    stack = sao_stacks(tmp_path, critic=False)

    status = stack.run()

    assert status.state == "failed" and "SAO requires a value model" in status.error
    assert status.checkpoints == ()
    assert not stack.actor.train_calls and not stack.actor.saved
    assert not (tmp_path / "megatron" / "latest_checkpointed_iteration.txt").exists()
    with pytest.raises(ValueError, match="critic_save_interval"):
        SaoStack(tmp_path / "again", critic_save_interval=0)


def critic_prep_args(**overrides):
    from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments

    values = {
        "megatron_config_path": None,
        "loss_family": "sao",
        # The driver stamps the family's reference, which a worker imports.
        "loss_family_ref": SAO,
        "custom_advantage_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_advantages",
        "num_experts": 0,
        "only_train_params_name_list": None,
        "freeze_params_name_list": None,
        "sao_length_adaptive_lambda": True,
        "sao_lambda_alpha": 1.5,
        "sao_critic_lambda": 1.0,
        "lambd": 0.95,
        "critic_save": None,
        "critic_init": None,
        "critic_lr": None,
        "megatron_lora_rank": 0,
        "custom_model_provider_path": None,
        "custom_megatron_init_path": None,
        "load": "/ckpt/megatron",
        "save": "/ckpt/megatron",
        "no_load_optim": True,
        "no_load_rng": True,
        "finetune": True,
        "ckpt_step": None,
        "disable_param_buffers_cpu_backup": True,
    }
    values.update(overrides)
    return SlimeArguments(**values)


@pytest.mark.property
def test_preparing_a_critic_separates_actor_and_critic_lambda():
    from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
    from reef.train.slime_backend.reef_adapters.train_groups import prepare_critic_args

    family = resolve_loss_family(SAO)
    for adaptive, actor, critic in product((False, True), (0.0, 0.95, 1.0), (0.0, 0.5, 1.0)):
        options = ["--sao-length-adaptive-lambda", "--sao-lambda-alpha", "2.0"] if adaptive else []
        settings, native = family.parse_driver_options(
            [*options, "--loss-type", "policy_loss", f"--sao-critic-lambda={critic}"]
        )
        assert native == ["--loss-type", "policy_loss"]
        args = critic_prep_args(lambd=actor)
        family.apply_driver_options(args, settings)
        assert args.sao_lambda_alpha == (2.0 if adaptive else 1.5)
        configure_critic_args_hook(args)
        prepared = prepare_critic_args(args)
        assert prepared.sao_length_adaptive_lambda is False and prepared.lambd == critic
        assert (args.sao_length_adaptive_lambda, args.lambd) == (adaptive, actor)
        family.apply_driver_options(args, None)
        assert (args.sao_length_adaptive_lambda, args.sao_lambda_alpha) == (False, 1.5)


@pytest.mark.property
@given(
    untied=st.booleans(),
    pipeline_stages=st.integers(1, 4),
    lora_rank=st.sampled_from([0, 8]),
    has_role_file=st.booleans(),
)
def test_a_critic_never_ties_its_value_head_to_the_embeddings(
    tmp_path_factory: pytest.TempPathFactory, untied: bool, pipeline_stages: int, lora_rank: int, has_role_file: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
    from reef.train.slime_backend.reef_adapters.train_groups import prepare_critic_args

    config_path = None
    if has_role_file:
        install_slime_parser_stubs()
        config_path = tmp_path_factory.mktemp("roles") / "megatron.yaml"
        config_path.write_text("megatron:\n  - name: critic\n    role: critic\n    overrides: {}\n")
    args = critic_prep_args(
        untie_embeddings_and_output_weights=untied,
        pipeline_model_parallel_size=pipeline_stages,
        megatron_lora_rank=lora_rank,
        megatron_config_path=None if config_path is None else str(config_path),
    )
    configure_critic_args_hook(args)
    # Megatron reduces the gradients of the two ends of the pipeline together exactly when the embeddings are tied.
    assert prepare_critic_args(args).untie_embeddings_and_output_weights is True
    assert args.untie_embeddings_and_output_weights is untied


@pytest.mark.integration
def test_critic_boot_progresses_from_fallback_to_init_to_its_own_checkpoint_without_changing_actor(tmp_path) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
    from reef.train.slime_backend.reef_adapters.train_groups import prepare_critic_args

    critic_save, critic_init = tmp_path / "megatron-critic", tmp_path / "critic-init"
    install_slime_parser_stubs()
    config_path = tmp_path / "megatron.yaml"
    config_path.write_text("megatron:\n  - name: critic\n    role: critic\n    overrides: {}\n")
    args = critic_prep_args(critic_save=str(critic_save), megatron_config_path=str(config_path))
    configure_critic_args_hook(args)
    first = prepare_critic_args(args)
    assert first.save == str(critic_save)
    assert first.load == "/ckpt/megatron" and first.no_load_optim is True
    assert first.sao_length_adaptive_lambda is False and first.lambd == 1.0
    assert args.sao_length_adaptive_lambda is True and args.lambd == 0.95
    critic_init.mkdir()
    (critic_init / "latest_checkpointed_iteration.txt").write_text("23", encoding="utf-8")

    # No checkpoint of its own yet: the value model trained on an earlier
    # rollout is loaded, weights and optimizer, and saves go to the save root.
    args.critic_init = str(critic_init)
    critic_args = prepare_critic_args(args)
    assert (critic_args.load, critic_args.save) == (str(critic_init), str(critic_save))
    assert (critic_args.no_load_optim, critic_args.finetune) == (False, False)
    # The schedule is this run's: the earlier run's batch size sets a different iteration total.
    assert critic_args.override_opt_param_scheduler is True

    # Once the critic has saved, its own checkpoint wins over the init.
    critic_save.mkdir()
    (critic_save / "latest_checkpointed_iteration.txt").write_text("7", encoding="utf-8")
    critic_args = prepare_critic_args(args)
    assert critic_args.sao_length_adaptive_lambda is False and critic_args.lambd == 1.0
    assert args.load == args.save == "/ckpt/megatron" and args.no_load_optim is True
    assert critic_args.load == str(critic_save)

    # An explicitly requested initialization must not silently start cold.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match=r"critic-init.*has no latest"):
        prepare_critic_args(critic_prep_args(critic_save=str(tmp_path / "fresh"), critic_init=str(empty)))


@pytest.mark.property
def test_critic_scheduler_tracks_optimizer_availability_and_explicit_overrides(tmp_path):
    from reef.storage.durable_files import write_json
    from reef.train.slime_backend.reef_adapters.train_groups import apply_critic_checkpoint_roots
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import checkpoint_record_path

    save, init = tmp_path / "megatron-critic", tmp_path / "critic-init"
    init.mkdir()
    (init / "latest_checkpointed_iteration.txt").write_text("3")
    # A saved critic supersedes the init, including a save missing its optimizer.
    for source, available in ((init, True), (save, True), (save, False)):
        if source == save:
            (save / "iter_0000003").mkdir(parents=True, exist_ok=True)
            (save / "latest_checkpointed_iteration.txt").write_text("3")
            write_json(
                checkpoint_record_path(tmp_path, 3),
                {
                    "version": 1,
                    "status": "COMPLETE",
                    "job_id": "job",
                    "rollout_id": 3,
                    "bytes": 1,
                    "reward": None,
                    "has_optimizer_state": available,
                },
            )
        for requested, keep, disabled in product((None, False, True), (False, True), (False, True)):
            args = critic_prep_args(
                critic_save=str(save),
                critic_init=str(init),
                reef_load_optimizer_state=requested,
                override_opt_param_scheduler=False,
                use_checkpoint_opt_param_scheduler=keep,
                reef_override_opt_param_scheduler_disabled=disabled,
            )
            if requested and not available:
                with pytest.raises(ValueError, match="load_optimizer_state is true"):
                    apply_critic_checkpoint_roots(args)
                continue
            apply_critic_checkpoint_roots(args)
            loaded = available and requested is not False
            assert args.load == str(source) and args.save == str(save)
            assert args.no_load_optim is (not loaded)
            assert args.finetune is False and args.no_load_rng is False
            assert args.override_opt_param_scheduler is ((source == init or loaded) and not keep and not disabled)


@pytest.mark.property
@pytest.mark.parametrize("optimizer, load_optimizer_state", list(product((True, False, None), repeat=2)))
def test_the_next_job_on_a_live_critic_is_refused_as_in_a_new_driver(
    tmp_path, sao_stacks, optimizer, load_optimizer_state, caplog
) -> None:
    from reef.storage.durable_files import read_json, write_json
    from reef.train.slime_backend.reef_adapters import train_groups
    from reef.train.slime_backend.reef_adapters.train_groups import prepare_critic_args
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import checkpoint_record_path

    stack = sao_stacks(tmp_path, critic_save_interval=2)
    stack.actor.check_health = stack.critic.check_health = lambda: None
    stack.component.args.reef_load_optimizer_state = load_optimizer_state
    stack.run(0)
    # The critic has no checkpoint yet, which a new driver does not refuse either.
    stack.component.prepare_next_job()
    stack.run(1)
    stack.run(2)
    # The actor's latest checkpoint is rollout 2, and the critic's is rollout 1.
    assert stack.critic.saved == [(1, True)]
    path = checkpoint_record_path(tmp_path, 1)
    record = read_json(path)
    assert record is not None
    saved = {name: value for name, value in record.items() if name != "has_optimizer_state"}
    if optimizer is not None:
        saved["has_optimizer_state"] = optimizer
    write_json(path, saved)

    critic_args = critic_prep_args(
        critic_save=str(tmp_path / "megatron-critic"), reef_load_optimizer_state=load_optimizer_state
    )
    if load_optimizer_state is True and not optimizer:
        for prepare in (stack.component.prepare_next_job, lambda: prepare_critic_args(critic_args)):
            with pytest.raises(ValueError, match=r"load_optimizer_state is true, .* of rollout 1 in"):
                prepare()
        return

    stack.component.prepare_next_job()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=train_groups.__name__):
        prepared = prepare_critic_args(critic_args)
    expected_root = str(tmp_path / "megatron-critic")
    assert (prepared.save, prepared.load) == (expected_root, expected_root)
    is_loaded = optimizer is True and load_optimizer_state is not False
    assert (prepared.no_load_optim, prepared.no_load_rng, prepared.finetune) == (not is_loaded, False, False)
    assert [entry.levelno for entry in caplog.records] == ([] if is_loaded else [logging.WARNING])


@pytest.mark.property
def test_the_critic_learning_rate_defaults_to_the_policys():
    from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
    from reef.train.slime_backend.reef_adapters.train_groups import prepare_critic_args

    for rate, override in product((1e-6, 3e-5, 0.001), (None, 5e-6, 1e-4)):
        policy = critic_prep_args(critic_lr=override, lr=rate)
        configure_critic_args_hook(policy)
        first = prepare_critic_args(policy)
        expected = rate if override is None else override
        assert first.lr == expected
        first.lr = 0.0
        assert prepare_critic_args(policy).lr == expected and policy.lr == rate


@pytest.mark.property
def test_critic_uses_the_requested_adapter_or_unwraps_the_original_provider():
    from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
    from reef.train.slime_backend.reef_adapters.slime_arguments import REEF_MODEL_PROVIDER_PATH
    from reef.train.slime_backend.reef_adapters.train_groups import prepare_critic_args

    for rank, provider in product(
        (0, 8, 32), (None, "my.provider:build", "recipes.sao.examples.servelearnbench.long_context.provide_model")
    ):
        # Disabled adapters can arrive with Reef still wrapping the provider of a previous job.
        for wrapped in (False, True) if not rank else (True,):
            original = REEF_MODEL_PROVIDER_PATH if wrapped else provider
            args = critic_prep_args(
                megatron_lora_rank=rank,
                megatron_lora_alpha=rank or None,
                megatron_lora_dropout=0.0,
                megatron_lora_target_modules=["linear_qkv", "linear_fc1"],
                custom_model_provider_path=original,
                reef_chained_model_provider_path=provider if wrapped else None,
            )
            configure_critic_args_hook(args)
            critic = prepare_critic_args(args)
            assert critic.megatron_lora_rank == rank and critic.megatron_lora_alpha == (rank or None)
            assert critic.custom_model_provider_path == (REEF_MODEL_PROVIDER_PATH if rank else provider)
            if rank:
                assert critic.megatron_lora_target_modules == ["linear_qkv", "linear_fc1"]
            assert args.custom_model_provider_path == original
