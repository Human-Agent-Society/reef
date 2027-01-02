"""The built-in ``openclawrl`` algorithm on Slime: the worker hooks, the wire row and the top-K loss modes."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from tests.support.trajectories import policy_trajectory

#: The built-in name of the OpenClaw-RL algorithm on Slime: each job's objective, and the workers' loss family.
OPENCLAWRL = "openclawrl"

pytestmark = pytest.mark.integration


@pytest.fixture
def topk_objective(monkeypatch, without_torch_compile):
    """Load the Megatron worker objective with only its device glue stubbed.

    The tensor kernel and runtime PPO helpers remain real.  Megatron is
    unavailable on the CPU CI host, so the fixture supplies the two worker
    seams the objective reads: the TP group and the runtime's response slicing.
    """
    torch = pytest.importorskip("torch")
    core = ModuleType("megatron.core")
    core.mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: None)
    megatron = ModuleType("megatron")
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)

    loss_module = ModuleType("slime.backends.megatron_utils.loss")

    def get_log_probs_and_entropy(logits, **kwargs):
        log_probs = logits.log_softmax(dim=-1)[:, 0]
        output = {"log_probs": [log_probs]}
        if kwargs.get("with_entropy"):
            probabilities = logits.softmax(dim=-1)
            output["entropy"] = [-(probabilities * logits.log_softmax(dim=-1)).sum(dim=-1)]
        return torch.empty(0), output

    def get_responses(logits, **_kwargs):
        yield logits, torch.empty(0, dtype=torch.long)

    loss_module.get_log_probs_and_entropy = get_log_probs_and_entropy
    loss_module.get_responses = get_responses
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.loss", loss_module)

    module_name = "reef.train.slime_backend.objectives.openclawrl.worker"
    previous = sys.modules.pop(module_name, None)
    try:
        yield importlib.import_module(module_name)
    finally:
        sys.modules.pop(module_name, None)
        if previous is not None:
            sys.modules[module_name] = previous


def _anchor(tokens: tuple) -> tuple:
    """The rendered un-enhanced anchor candidate for ``tokens``: its teacher reads the student's own sequence
    (upstream ships one per RL-only sample; every trained sample carries at least one)."""
    return ({"hint": "", "teacher_tokens": [int(v) for v in tokens]},)


def _sample(reward: float, cands: tuple | None = None, n: int = 3) -> TrajectorySample:
    """A sample as the training component renders it: tokens, loss mask, and rendered teacher candidates."""
    tokens = tuple(range(10, 10 + n + 2))
    if cands is None:
        cands = _anchor(tokens)
    return policy_trajectory(
        source_agent_record_id="src",
        tokens=tokens,
        loss_mask=(1,) * n,
        rollout_log_probs=(-1.0,) * n,
        reward=reward,
    ).with_training(teacher_candidates=[dict(cand) for cand in cands])


class _FakeBackuper:
    """slime's TensorBackuper surface, over dicts of CPU tensors."""

    def __init__(self, live):
        self.live = live
        self.backups: dict[str, dict] = {}

    @property
    def backup_tags(self):
        return list(self.backups)

    def get(self, tag):
        return self.backups[tag]

    def backup(self, tag):
        self.backups[tag] = {name: tensor.clone() for name, tensor in self.live.items()}

    def restore(self, tag):
        for name, tensor in self.backups[tag].items():
            self.live[name].copy_(tensor)


class _FakeActor:
    """The two slime actor calls the init hook makes, over a fake model."""

    def __init__(self, load, hf_checkpoint, base, trained):
        torch = pytest.importorskip("torch")
        self.args = SimpleNamespace(load=load, hf_checkpoint=hf_checkpoint)
        self._base = base
        self.live = {"w": torch.tensor(trained)}
        self.weights_backuper = _FakeBackuper(self.live)
        self.weights_backuper.backup("actor")  # what init leaves behind
        self.calls: list = []

    def load_frozen_checkpoint(self, tag, path):
        torch = pytest.importorskip("torch")
        self.calls.append(("load", tag, path))
        self.live["w"].copy_(torch.tensor(self._base))
        self.weights_backuper.backup(tag)

    def _switch_model(self, tag):
        self.calls.append(("switch", tag))
        self.weights_backuper.restore(tag)


@pytest.fixture
def megatron_checkpoint_probe(monkeypatch):
    """The one slime checkpoint helper the init hook imports, without Megatron."""
    checkpoint = ModuleType("slime.backends.megatron_utils.checkpoint")
    checkpoint._is_megatron_checkpoint = lambda path: (Path(path) / "latest_checkpointed_iteration.txt").is_file()
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.checkpoint", checkpoint)


def test_actor_init_keeps_the_original_teacher_across_training_and_resume(
    tmp_path, topk_objective, megatron_checkpoint_probe
):
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "megatron"
    checkpoint.mkdir()
    base = [1.0, 2.0]
    fresh = _FakeActor(str(checkpoint), str(tmp_path / "hf"), base=base, trained=base)
    topk_objective.openclawrl_actor_init(fresh)
    assert fresh.calls == []
    teacher = fresh.weights_backuper.get("openclaw_teacher")["w"]
    for step in range(1, 5):
        fresh.live["w"].add_(0.5)
        (checkpoint / "latest_checkpointed_iteration.txt").write_text(str(step))
        restored = _FakeActor(str(checkpoint), str(tmp_path / "hf"), base=base, trained=fresh.live["w"].tolist())
        topk_objective.openclawrl_actor_init(restored)
        assert restored.calls == [("load", "openclaw_teacher", str(tmp_path / "hf")), ("switch", "actor")]
        assert torch.equal(restored.live["w"], fresh.live["w"])
        assert torch.equal(restored.weights_backuper.get("openclaw_teacher")["w"], teacher)
        assert teacher.tolist() == base


def test_actor_init_keeps_the_original_teacher_when_it_resumes_an_export(
    tmp_path, topk_objective, megatron_checkpoint_probe
):
    # The Megatron save of the first rollout was lost: the save root has no checkpoint, and the workers loaded the export.
    actor = _FakeActor(str(tmp_path / "megatron"), str(tmp_path / "hf"), base=[1.0], trained=[2.0])
    actor.args.ckpt_step = 0
    topk_objective.openclawrl_actor_init(actor)
    assert actor.weights_backuper.get("openclaw_teacher")["w"].tolist() == [1.0]
    assert actor.live["w"].tolist() == [2.0]


def test_actor_init_on_resume_needs_the_base_checkpoint(tmp_path, topk_objective, megatron_checkpoint_probe) -> None:
    load = tmp_path / "megatron"
    load.mkdir()
    (load / "latest_checkpointed_iteration.txt").write_text("1")
    actor = _FakeActor(str(load), None, base=[1.0], trained=[2.0])

    with pytest.raises(RuntimeError, match="--hf-checkpoint"):
        topk_objective.openclawrl_actor_init(actor)
    assert actor.calls == []
    assert actor.live["w"].tolist() == [2.0] and "openclaw_teacher" not in actor.weights_backuper.backup_tags
    actor.args.hf_checkpoint = str(tmp_path / "hf")
    topk_objective.openclawrl_actor_init(actor)
    assert actor.live["w"].tolist() == [2.0] and actor.weights_backuper.get("openclaw_teacher")["w"].tolist() == [1.0]


def test_topk_preserves_external_advantages_through_slime_hook(topk_objective) -> None:
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family, resolve_objective_paths
    from reef.train.slime_backend.preparation import to_slime_rollout_data

    # The driver stamps the family's reference, which a worker imports.
    args = SimpleNamespace(loss_family="openclawrl", loss_family_ref=OPENCLAWRL)
    resolve_objective_paths(args)

    assert args.custom_advantage_function_path.endswith("objectives.openclawrl.worker.openclawrl_advantages")

    batch = JobData("advantages", (_sample(1.0, n=1), _sample(-1.0, n=4)))
    step = prepare_slime_job(batch, OPENCLAWRL, {}, StepScheduling(), step_size=2)
    rollout_data = to_slime_rollout_data(step.payload, resolve_loss_family(OPENCLAWRL))
    advantages = rollout_data["advantages"]
    assert advantages == [[1.0], [-1.0] * 4]
    topk_objective.openclawrl_advantages(args, rollout_data)
    assert rollout_data["advantages"] is advantages
    assert rollout_data["returns"] is advantages


class TestOpenclawrlWireRow:
    def test_rendered_candidates_and_advantages_reach_the_worker(self):
        from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

        spec = resolve_loss_family(OPENCLAWRL)
        cand = {"hint": "h", "teacher_tokens": [7, 8, 12, 13, 14]}
        batch = JobData(
            "s:openclawrl:0",
            (
                _sample(1.0, cands=(cand, {"hint": "extra", "teacher_tokens": [9, 12, 13, 14]})),
                _sample(-1.0),
            ),
        )
        step = prepare_slime_job(batch, OPENCLAWRL, {}, StepScheduling(), step_size=2)
        assert step.payload["loss"] == "openclawrl"
        assert step.payload["advantages"] == [1.0, -1.0]
        # The family's wire row: policy 5-tuple + the teacher candidates; the actor computes the student's top-K.
        rows = step.payload["samples"]
        assert [len(row) for row in rows] == [6, 6]
        assert rows[0][5][0] == cand
        # The RL-only row carries the anchor: every sample ships >= 1 candidate.
        assert rows[1][5] == [{"hint": "", "teacher_tokens": [10, 11, 12, 13, 14]}]

        data = spec.build_rollout_data(step.payload, rows)
        assert data["teacher_tokens_cand"] == [[[7, 8, 12, 13, 14], [9, 12, 13, 14]], [[10, 11, 12, 13, 14]]]
        assert data["advantages"] == [[1.0] * 3, [-1.0] * 3]
        assert "topk_indices" not in data and "prm_teacher_topk_log_probs_cand" not in data
        # Corrupt one field of a real, valid row. No synthetic payload can drift from this schema.
        for bad, message in (
            ([], "no teacher candidate"),
            ([{"hint": "h", "teacher_tokens": [12, 13, 14]}], "longer than its 3-token response"),
        ):
            malformed = [[*rows[0][:5], bad], rows[1]]
            with pytest.raises(ValueError, match=message):
                spec.build_rollout_data({**step.payload, "samples": malformed}, malformed)
        for width in (5, 7, 8):
            malformed = [rows[0], (rows[1] + [[], []])[:width]]
            with pytest.raises(ValueError, match=r"teacher_cands\]"):
                spec.build_rollout_data({**step.payload, "samples": malformed}, malformed)
