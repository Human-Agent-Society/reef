# ruff: noqa: RUF019 — verbatim upstream loss, style kept as-is
"""GPU workers: OpenClaw-RL's four hooks, the frozen teacher's passes and the loss of an optimizer step.

Each Megatron worker imports this module when it starts (``OpenclawrlAlgorithm.worker_module``) and calls:

1. ``openclawrl_actor_init``, once: the worker keeps a copy of the base weights as the frozen teacher.
2. ``openclawrl_actor_pre_train``, before each optimizer step, with the samples of the step. The student gives
   its K most probable ids at each token of each reply. The frozen teacher then reads each teacher candidate and
   gives its log-probabilities at those ids.
3. ``openclawrl_advantages``, in Slime's pass that computes the old-policy log-probabilities: the advantages of
   ``OpenclawrlAlgorithm.prepare_job`` stay as they are.
4. ``openclawrl_loss``, for each micro-batch, with the logits of the training forward pass.

A sample is one judged turn (``recipes/openclawrl/samples.py``). It holds two signals, and the loss has one term
for each:

- the reward term: the judge's score of the turn, +1, -1 or 0, is the advantage of the tokens of the reply;
- the distillation term: at each token, the student's distribution on its own top-K ids moves toward the frozen
  teacher's. The teacher read the request with a hint that the judge wrote after it saw the next state. A turn
  without a hint has one candidate, the student's own sequence.

``loss = w_rl * reward term + w_opd * distillation term``. The parts of the method that this module calls:

- ``teacher.py``: the frozen teacher's forward passes over the candidates;
- ``selection.py``: which candidate each token learns from;
- ``distillation.py``: the distillation term, a surrogate on the top-K ids;
- ``vocab_parallel.py``: the student's log-probabilities at chosen ids under tensor parallelism.

The loss is a port of Gen-Verse/OpenClaw-RL's paper objective (Eq. 1), ``openclaw-combine/
openclaw_topk_select_loss.py``. Mechanical adaptations: vendored import paths; the ``max_seq_lens`` keyword
dropped (older ``get_log_probs_and_entropy`` signature); and the options that upstream reads from
``OPENCLAW_TOPK_*`` environment variables come from ``args`` (Reef passes them as ``--openclawrl-*`` flags, and
``OpenclawrlAlgorithm.apply_driver_options`` writes them as ``args.openclawrl_*``). A worker can then never run
another value than the configured one. The tensor arithmetic is unchanged.
"""

from __future__ import annotations

import logging
from argparse import Namespace
from collections.abc import Callable
from typing import Any

import torch
from megatron.core import mpu
from slime.backends.megatron_utils.loss import get_log_probs_and_entropy, get_responses
from slime.utils.ppo_utils import compute_approx_kl, compute_policy_loss

from recipes.openclawrl.slime.distillation import PPO_KL_CLAMP, DistillationTerm, distillation_term
from reef.train.slime_backend.algorithm import worker_hook
from reef.train.slime_backend.distill.teacher import student_topk

logger = logging.getLogger(__name__)


@worker_hook("reef_actor_init_hook_path")
def openclawrl_actor_init(actor: Any) -> None:
    """Back up the frozen base weights as the Megatron teacher.

    The topk-select objective requires the frozen-base Megatron teacher
    (upstream forces OPENCLAW_COMBINE_OPD_TEACHER_SOURCE=megatron). A fresh
    init just bridge-loaded exactly those weights, so the backup IS the
    frozen PRM. A resumed Megatron checkpoint holds trained weights instead —
    backing those up would silently swap the teacher for the student — so a
    resume bridge-loads the base HF weights (``--hf-checkpoint``) into the
    model, backs them up as the teacher, and puts the trained weights back
    from the actor backup init took. Without this a stack could never be
    restarted once it had trained. Fresh-vs-resumed is the loader's own
    dispatch (the bridge path reports iteration 0, so the returned rollout
    id cannot tell).
    """
    from slime.backends.megatron_utils.checkpoint import _is_megatron_checkpoint

    if not (actor.args.load and _is_megatron_checkpoint(actor.args.load)):
        actor.weights_backuper.backup("openclaw_teacher")
        return
    base = getattr(actor.args, "hf_checkpoint", None)
    if not base:
        raise RuntimeError(
            "openclawrl resumed from a Megatron checkpoint, so the current weights are not the "
            "frozen base; reloading the base as the teacher needs --hf-checkpoint"
        )
    # slime's tagged loader: load ``base`` into the model, back it up under
    # the tag and leave it active. The actor backup init took still holds the
    # trained weights, so switching back restores them.
    actor.load_other_checkpoint("openclaw_teacher", base)
    actor._switch_model("actor")
    if same_weights(actor.weights_backuper, "openclaw_teacher", "actor"):
        logger.warning(
            "openclawrl: the frozen-base teacher reloaded from %s equals the actor resumed from %s",
            base,
            actor.args.load,
        )
    else:
        logger.info("openclawrl: resumed from %s; frozen-base teacher reloaded from %s", actor.args.load, base)


def same_weights(backuper: Any, left: str, right: str) -> bool:
    """Whether two weight backups hold identical tensors (stops at the first difference)."""
    left_weights = backuper.get(left)
    right_weights = backuper.get(right)
    if set(left_weights) != set(right_weights):
        return False
    return all(torch.equal(left_weights[name], right_weights[name]) for name in left_weights)


@worker_hook("reef_actor_pre_train_hook_path")
def openclawrl_actor_pre_train(actor: Any, rollout_data: dict) -> None:
    """Before each optimizer step: the student's top-K at each token of each reply, then the frozen teacher's
    log-probabilities at those ids for each teacher candidate.

    ``rollout_data`` holds the samples of the step. The hook adds ``topk_indices`` and ``topk_log_probs``, and
    the teacher's pass replaces ``teacher_tokens_cand`` with the three ``prm_teacher_*_cand`` tensors.
    """
    if not rollout_data.get("teacher_tokens_cand"):
        return
    from slime.observability.timer import timer

    # The teacher's module imports Megatron's forward pass, which only a GPU worker has.
    from recipes.openclawrl.slime.teacher import compute_openclaw_teacher_cands

    # 1. The student's K most probable ids at each token of its reply (S^q), and its log-probabilities at them.
    #    One forward-only pass on the weights that the step starts from gives them: the old policy of the step,
    #    never the serving engine.
    args = actor.args
    budget = int(getattr(args, "max_tokens_per_gpu", 0) or args.seq_length)
    with timer("openclaw_student_topk"):
        topk_indices, topk_log_probs = student_topk(actor, rollout_data, budget, top_k=int(args.openclawrl_topk))
    rollout_data["topk_indices"] = topk_indices
    rollout_data["topk_log_probs"] = topk_log_probs

    # 2. The frozen teacher reads each candidate of each sample: the request with one hint, then the student's
    #    reply tokens. It keeps its log-probabilities at S^q and its own top-K ids. After the passes the model
    #    holds the trained weights again.
    with timer("openclaw_teacher"):
        compute_openclaw_teacher_cands(actor, rollout_data)


@worker_hook("custom_advantage_function_path")
def openclawrl_advantages(args: Namespace, rollout_data: dict) -> None:
    """Keep Reef's advantages through Slime's old-policy preparation pass."""
    advantages = rollout_data.get("advantages")
    if advantages is None:
        raise ValueError("OpenClaw-RL top-K requires externally supplied advantages")
    # Slime's custom-advantage contract requires both keys. The top-K loss
    # consumes only advantages; matching returns keep its rollout metrics
    # well-defined without changing the policy signal.
    rollout_data.setdefault("returns", advantages)


@worker_hook("custom_loss_function_path")
def openclawrl_loss(
    args: Namespace,
    batch: dict,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Each optimizer step: the reward term and the distillation term of one micro-batch.

    ``batch`` is one micro-batch, with the top-K tensors that ``openclawrl_actor_pre_train`` kept. ``logits`` is
    the training forward pass over the students' sequences. ``sum_of_sample_mean`` takes the mean over the tokens
    of each sample and adds the means. Returns the loss and the metrics of the micro-batch.

    ``args.openclawrl_subset_mode`` names the ids that the distillation term compares, and
    ``args.openclawrl_hint_selection`` names the rule that selects a teacher candidate for each token:

      * ``subset_mode in {student, overlap}``: the batch holds one tensor for each candidate (the ``*_cand``
        keys), and the term selects k*(t) itself. Under ``student`` the teacher's log-probabilities are
        GATHERED at S^q (constant indices across k); the per-(k, t) selection signal travels in
        ``prm_teacher_native_topk_indices_cand``.
      * ``subset_mode == "teacher"``: the term reads single-candidate keys (``prm_teacher_topk_log_probs``,
        ``prm_teacher_topk_indices``), which upstream's actor makes after it selects k* and gathers the
        student's old log-probabilities at the chosen S^p.
    """
    hint_selection = args.openclawrl_hint_selection
    subset_mode = args.openclawrl_subset_mode
    if hint_selection not in ("shortest", "token_optimal", "sequence_optimal"):
        raise ValueError(
            f"Unknown --openclawrl-hint-selection: {hint_selection!r}. Expected one of "
            "'shortest', 'token_optimal', 'sequence_optimal'."
        )
    if subset_mode not in ("student", "teacher", "overlap"):
        raise ValueError(
            f"Unknown --openclawrl-subset-mode: {subset_mode!r}. Expected one of 'student', 'teacher', 'overlap'."
        )

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]

    w_rl = float(args.openclawrl_w_rl)
    w_opd = float(args.openclawrl_w_opd)
    eps_lo = float(args.eps_clip)
    eps_hi = float(args.eps_clip_high)
    configured_diff_clip = float(args.openclawrl_adv_diff_clip)
    diff_clip = configured_diff_clip if configured_diff_clip > 0.0 else None
    entropy_coef = float(getattr(args, "entropy_coef", 0.0) or 0.0)
    need_entropy_for_loss = entropy_coef != 0.0

    # 1. The trained policy's log-probability of each sampled token of the replies, and its entropy when the
    #    loss has an entropy term.
    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=need_entropy_for_loss,
    )
    new_log_probs = torch.cat(log_probs_and_entropy["log_probs"], dim=0)

    # Old-policy log-probs come from the Megatron old-actor recompute: for the
    # sampled-token GRPO branch, and for the OPD branch's ell_old on S^q, which
    # the pre-train hook gathers with the old actor's top-K (upstream semantics).

    # 2. The reward term (``w_rl``, upstream's GRPO branch): PPO's clipped surrogate on the sampled tokens. The
    #    advantage of a token is the judge's score of its turn, as ``prepare_job`` gave it.
    grpo_pg_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    grpo_pg_clipfrac = torch.zeros((), device=logits.device, dtype=torch.float32)
    ppo_kl_mean_sampled = torch.zeros((), device=logits.device, dtype=torch.float32)
    if w_rl != 0.0:
        old_log_probs = torch.cat(batch["log_probs"], dim=0)
        # Match the OPD branch's verl-style guard before compute_policy_loss()
        # exponentiates the log-ratio. Without this, a deterministic outlier
        # batch can produce inf * 0 -> NaN for OPD-only / zero-advantage tokens.
        ppo_kl_sampled = (old_log_probs - new_log_probs).clamp(
            min=-PPO_KL_CLAMP,
            max=PPO_KL_CLAMP,
        )
        rl_advantages = torch.cat(batch["advantages"], dim=0)
        pg_loss_tokens, pg_clipfrac_tokens = compute_policy_loss(ppo_kl_sampled, rl_advantages, eps_lo, eps_hi)
        grpo_pg_loss = sum_of_sample_mean(pg_loss_tokens)
        grpo_pg_clipfrac = sum_of_sample_mean(pg_clipfrac_tokens)
        ppo_kl_mean_sampled = sum_of_sample_mean(ppo_kl_sampled)

    # 3. The distillation term (``w_opd``, upstream's OPD branch). For each token of each reply it selects one
    #    teacher candidate (``selection.py``). Its surrogate then moves the student's distribution on the top-K
    #    ids toward that teacher's (``distillation.py``).
    opd_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    opd_clipfrac_scalar = torch.zeros((), device=logits.device, dtype=torch.float32)
    distillation: DistillationTerm | None = None
    if w_opd != 0.0:
        distillation = distillation_term(
            batch,
            get_responses(
                logits,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
            ),
            sum_of_sample_mean,
            subset_mode=subset_mode,
            hint_selection=hint_selection,
            eps_lo=eps_lo,
            eps_hi=eps_hi,
            diff_clip=diff_clip,
            tp_group=mpu.get_tensor_model_parallel_group(),
        )
        opd_loss = distillation.loss
        opd_clipfrac_scalar = distillation.clip_fraction

    # 4. The loss: the two terms with their weights, less the entropy bonus when ``entropy_coef`` is not 0.
    if need_entropy_for_loss:
        entropy = torch.cat(log_probs_and_entropy["entropy"], dim=0)
        entropy_loss = sum_of_sample_mean(entropy)
    else:
        entropy_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    loss = w_rl * grpo_pg_loss + w_opd * opd_loss
    if entropy_coef != 0.0:
        loss = loss - entropy_coef * entropy_loss

    # 5. Slime's KL term toward its reference model, when the deployment turns it on (``--use-kl-loss``).
    kl_loss = torch.tensor(0.0, device=logits.device)
    kl_loss_coef = float(getattr(args, "kl_loss_coef", 0.0) or 0.0)
    if args.use_kl_loss and batch.get("ref_log_probs") is not None and kl_loss_coef != 0.0:
        ref_log_probs = torch.cat(batch["ref_log_probs"], dim=0)
        kl = compute_approx_kl(
            new_log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
        )
        kl_loss = sum_of_sample_mean(kl)
        loss = loss + kl_loss_coef * kl_loss

    if new_log_probs.numel() == 0:
        loss = loss + 0 * logits.sum()

    # 6. The metrics of the micro-batch.
    train_rollout_logprob_abs_diff = None
    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_lp = torch.cat(batch["rollout_log_probs"], dim=0)
        train_rollout_logprob_abs_diff = sum_of_sample_mean((new_log_probs.detach() - rollout_lp).abs())

    reported: dict[str, torch.Tensor] = {
        "loss": loss.clone().detach(),
        "grpo_pg_loss": grpo_pg_loss.clone().detach(),
        "opd_loss": opd_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "grpo_pg_clipfrac": grpo_pg_clipfrac.clone().detach(),
        "opd_pg_clipfrac": opd_clipfrac_scalar.clone().detach(),
        "ppo_kl_sampled": ppo_kl_mean_sampled.clone().detach(),
        "w_rl": torch.tensor(w_rl, device=loss.device),
        "w_opd": torch.tensor(w_opd, device=loss.device),
    }
    if distillation is not None:
        reported["opd_teacher_student_logp_topk_abs_mean"] = distillation.teacher_gap.clone().detach()
        # How far the pre-train hook's log-probabilities (``topk_log_probs``) sit from this forward pass. The
        # value does not enter the surrogate.
        reported["opd_capture_vs_actor_logp_abs_mean"] = distillation.capture_drift.clone().detach()
        reported["opd_subset_size"] = distillation.subset_size.clone().detach()
        reported["sel_overlap_at_k_star"] = distillation.selected_overlap.clone().detach()
        reported["sel_k_star_mean"] = distillation.selected_candidate.clone().detach()
    if train_rollout_logprob_abs_diff is not None:
        reported["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()
    if args.use_kl_loss:
        reported["kl_loss"] = kl_loss.clone().detach()

    # Embed selection-mode / subset-mode tags as constant ints for wandb
    # grouping without needing the run config.
    mode_id = {"shortest": 0, "token_optimal": 1, "sequence_optimal": 2}[hint_selection]
    subset_id = {"student": 0, "overlap": 1, "teacher": 2}[subset_mode]
    reported["hint_selection_mode_id"] = torch.tensor(mode_id, device=loss.device)
    reported["distill_subset_mode_id"] = torch.tensor(subset_id, device=loss.device)

    return loss, reported
