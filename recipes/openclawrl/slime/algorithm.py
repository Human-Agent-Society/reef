"""Training, in the training service: OpenClaw-RL's algorithm on Slime, and its settings.

The training service resolves ``OpenclawrlAlgorithm`` when it starts, and so does each GPU worker. Once for each
job, the service calls ``prepare_job`` with the job's complete data: every job trains, and the advantage of a
sample is the judge's score of its turn. For each optimizer step, the class parses the options of
``recipe.algorithm``, the ``--openclawrl-*`` flags, into ``OpenclawrlSettings``, checks the backend's arguments,
and shapes each sample into the row that the workers get: the student's tokens and reward, with the token sequence
of each teacher candidate beside them. This module imports no torch. The frozen teacher's passes and the loss run
on the GPU workers, in the four functions of ``worker.py`` that the class names.
"""

from __future__ import annotations

import argparse
import math
from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from reef.core.job_data import JobData, TrajectorySample, trajectories
from reef.core.trajectories import source_record_id, trajectory_reward
from reef.train.slime_backend.algorithm import SlimeAlgorithm
from reef.train.slime_backend.policy_rows import build_policy_rollout_data
from reef.train.slime_backend.schedule import next_steps
from reef.train.slime_backend.signals import TrainingSignal

HINT_SELECTIONS = ("shortest", "token_optimal", "sequence_optimal")
SUBSET_MODES = ("student", "overlap", "teacher")
ROW_SHAPE = "[source_id, tokens, loss_mask, rollout_log_probs, reward, teacher_cands]"


@dataclass(frozen=True)
class OpenclawrlSettings:
    """The options of OpenClaw-RL's loss, parsed from the ``--openclawrl-*`` flags.

    Values: ``w_rl`` and ``w_opd`` are the weights of the reward term and of the distillation term, and
    ``adv_diff_clip`` bounds the teacher's advantage of one id (0 or less sets no bound); each is a finite number.
    ``hint_selection`` is one of ``HINT_SELECTIONS``: the rule that selects the teacher candidate of each token
    (``selection.py``). ``subset_mode`` is one of ``SUBSET_MODES``: the ids that the distillation term compares.
    ``topk`` is a positive int: K of the student's top-K ids at each token (``S^q``), which the worker computes
    from the weights that the step starts from. The constructor refuses other values.
    Purpose: ``OpenclawrlAlgorithm.parse_specific_options`` makes it from the training service's arguments, and
    ``apply_driver_options`` writes each value onto ``args`` as ``args.openclawrl_*``, where the worker hooks read
    it. Upstream ships these through ray's runtime-env; carrying them on the driver's argv and stamping them onto
    ``args`` means a Megatron actor can never silently run a different value than the one configured. The defaults
    match the paper launcher.
    """

    w_rl: float = 1.0
    w_opd: float = 1.0
    adv_diff_clip: float = 1.0
    hint_selection: str = "sequence_optimal"
    subset_mode: str = "student"
    topk: int = 4

    def __post_init__(self) -> None:
        for name, value in (("w_rl", self.w_rl), ("w_opd", self.w_opd), ("adv_diff_clip", self.adv_diff_clip)):
            if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"openclawrl {name} must be a finite number")
        if self.hint_selection not in HINT_SELECTIONS:
            raise ValueError(f"openclawrl hint_selection must be one of: {', '.join(HINT_SELECTIONS)}")
        if self.subset_mode not in SUBSET_MODES:
            raise ValueError(f"openclawrl subset_mode must be one of: {', '.join(SUBSET_MODES)}")
        if isinstance(self.topk, bool) or not isinstance(self.topk, int) or self.topk <= 0:
            raise ValueError("openclawrl topk must be a positive int")


class OpenclawrlAlgorithm(SlimeAlgorithm):
    """The ``openclawrl`` algorithm: the judge's reward and distillation toward the frozen teacher that read a hint.

    Values: the attributes of ``SlimeAlgorithm``; ``name`` is ``openclawrl``, the loss is a custom loss,
    each sample has an advantage, and a job trains its data once. The settings are ``OpenclawrlSettings``.
    Purpose: ``OpenClawRLRecipe.algorithm`` names it, and a job's ``objective`` parameter ``openclawrl`` selects
    it. Each worker imports the four functions that the class names: the frozen teacher at the worker's start
    (``at_worker_start``), the student's top-K and the teacher's passes before the worker trains the job's samples
    (``before_train``), the advantages (``token_advantages``), and the loss of each optimizer step (``loss``).
    """

    name = "openclawrl"
    loss_type = "custom_loss"
    advantages = "required"
    # The OPD branch takes its old-policy log-probs from the same actor forward
    # that produces the current ones, so a second pass would train against the
    # wrong policy; ``validate_specific_args`` refuses --num-steps-per-rollout>1 for the same reason.
    supports_multiple_epochs = False
    # The worker's pre-train pass recomputes old-actor log-probabilities for
    # the GRPO branch. The objective's custom-advantage hook preserves the
    # externally supplied advantages while allowing that recomputation to run.
    allows_slime_advantage_computation = True
    # GPU workers, once when a worker starts: the frozen teacher.
    at_worker_start = "recipes.openclawrl.slime.worker:openclawrl_actor_init"
    # GPU workers, before they train the job's samples: the student's top-K and the teacher's passes.
    before_train = "recipes.openclawrl.slime.worker:openclawrl_actor_pre_train"
    # GPU workers, in Slime's advantage pass: keep the advantages of the payload.
    token_advantages = "recipes.openclawrl.slime.worker:openclawrl_advantages"
    # GPU workers, at each optimizer step: the reward term plus the distillation term toward the teacher.
    loss = "recipes.openclawrl.slime.worker:openclawrl_loss"

    # Wire surface the adapter layer serves generically: per-sample payload
    # keys, their tensor dtypes, the keys Megatron's get_batch forwards, and
    # the non-scalar keys hidden from Slime's rollout logger.
    # ``teacher_tokens_cand`` is ragged (K_i variable-length candidate token
    # lists per sample), so it rides as plain lists with no declared dtype.
    rollout_data_keys = (
        "topk_log_probs",
        "topk_indices",
        "prm_teacher_topk_log_probs_cand",
        "prm_teacher_topk_indices_cand",
        "prm_teacher_native_topk_indices_cand",
        "teacher_tokens_cand",
    )
    rollout_tensor_dtypes: Mapping[str, str] = {
        "topk_log_probs": "float32",
        "topk_indices": "long",
        "prm_teacher_topk_log_probs_cand": "float32",
        "prm_teacher_topk_indices_cand": "long",
        "prm_teacher_native_topk_indices_cand": "long",
    }
    external_batch_keys = tuple(rollout_tensor_dtypes)
    rollout_log_skip_keys = tuple(rollout_tensor_dtypes)

    # --- once for each job ---

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """Every job trains. The advantage of each sample is the judge's score of its turn, as the judge gave it.

        A sample is one judged turn, alone: the method has no groups of attempts at one prompt (upstream
        ``--n-samples-per-prompt 1``). So the job's complete data gives no group statistics, and the state only
        counts the jobs.
        """
        samples = trajectories(data)
        # The upstream top-K loss consumes raw rewards without normalization.
        advantages = tuple(trajectory_reward(sample) for sample in samples)
        steps = next_steps(state)
        return TrainingSignal(
            "train",
            {"steps": steps},
            {"advantages": advantages, "steps": steps},
            advantages,
        )

    # --- the options of the loss, and the backend's arguments ---

    def parse_specific_options(self, arguments: Sequence[str]) -> tuple[OpenclawrlSettings, list[str]]:
        # Canonical flags carry the package-name prefix (--openclawrl-*); the
        # historical --openclaw-topk-* spellings remain as deprecated aliases.
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("--openclawrl-w-rl", "--openclaw-topk-w-rl", dest="w_rl", type=float)
        parser.add_argument("--openclawrl-w-opd", "--openclaw-topk-w-opd", dest="w_opd", type=float)
        parser.add_argument(
            "--openclawrl-adv-diff-clip",
            "--openclaw-topk-adv-diff-clip",
            dest="adv_diff_clip",
            type=float,
        )
        parser.add_argument(
            "--openclawrl-hint-selection",
            "--openclaw-topk-hint-selection",
            dest="hint_selection",
            choices=list(HINT_SELECTIONS),
        )
        parser.add_argument(
            "--openclawrl-subset-mode",
            "--openclaw-topk-subset-mode",
            dest="subset_mode",
            choices=list(SUBSET_MODES),
        )
        parser.add_argument("--openclawrl-topk", dest="topk", type=int)
        options, remaining = parser.parse_known_args(list(arguments))
        return OpenclawrlSettings(**vars(options)), remaining

    def apply_driver_options(self, args: Namespace, options: object | None) -> None:
        super().apply_driver_options(args, options)
        settings = options if isinstance(options, OpenclawrlSettings) else OpenclawrlSettings()
        args.openclawrl_w_rl = settings.w_rl
        args.openclawrl_w_opd = settings.w_opd
        args.openclawrl_adv_diff_clip = settings.adv_diff_clip
        args.openclawrl_hint_selection = settings.hint_selection
        args.openclawrl_subset_mode = settings.subset_mode
        args.openclawrl_topk = settings.topk

    def bind(
        self,
        config: object | None = None,
        *,
        critic_steps_per_actor: int | None = None,
        critic_only_steps: int = 0,
    ) -> OpenclawrlAlgorithm:
        # The component forwards whatever parse_specific_options returned; the
        # knobs themselves travel on args, so the bound instance stays
        # stateless (same pattern as sao).
        if config is not None and not isinstance(config, OpenclawrlSettings):
            raise TypeError("openclawrl algorithm config must be OpenclawrlSettings")
        return self

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        # The OPD branch gathers ell_old on S^q from the actor forward that
        # also produces ell_cur, which is exact only while the old actor IS
        # the current actor. Upstream holds the same invariant with an assert
        # in the loss; here the configurations that would break it are
        # refused up front rather than silently pinning rho to 1.
        if int(getattr(args, "num_steps_per_rollout", 1) or 1) != 1:
            raise RuntimeError(
                f"{source} requires --num-steps-per-rollout=1: the OPD branch's "
                "old-policy log-probs come from the actor forward, so a second optimizer "
                "step per rollout would make them the wrong policy's."
            )
        if getattr(args, "keep_old_actor", False):
            raise RuntimeError(
                f"{source} does not support --keep-old-actor: the OPD branch reads "
                "old-policy log-probs from the current actor forward."
            )

    def configure_backend_args(self, args: Namespace) -> None:
        # The top-K objective needs an old-actor log-probability pass. Its
        # registered custom-advantage hook preserves the values supplied by
        # Reef.
        args.compute_advantages_and_returns = True

    # --- each optimizer step: the row of a sample, and the batch of the workers ---

    def shape_sample_row(self, sample: TrajectorySample) -> list[Any]:
        """Shape one Reef sample into this family's 6-column wire row.

        Outbound mirror of ``build_rollout_data``. The teacher candidates are those that the component rendered
        (``reef.core.chat_rendering.rendered_job_data``).
        """
        return [
            source_record_id(sample),
            list(sample.training.get("tokens", [])),
            list(sample.training.get("loss_mask", [])),
            list(sample.training.get("rollout_log_probs", [])),
            trajectory_reward(sample),
            [dict(cand) for cand in sample.training.get("teacher_candidates", ())],
        ]

    def build_rollout_data(self, payload: Mapping[str, Any], samples: Sequence) -> dict:
        """Validate and convert the family's rows into Slime's external rollout payload.

        The teacher candidates ride the family's wire row as column 5 after the
        shared policy 5-tuple (``shape_sample_row``); the builder unpacks them
        back into Slime's per-sample rollout keys. The student's top-K vocab ids and
        log-probs per response token (S^q and ``ell_old`` on it) are not on the wire:
        the actor computes them from the weights the step starts from, before the
        teacher pass, as upstream does.

        * ``teacher_cands`` (``sample.training["teacher_candidates"]``) — per
          candidate (accepted hints, shortest-first, up to the recipe's
          ``prm_max_hint_candidates``; or the un-enhanced anchor upstream ships for
          every RL-only turn), the candidate TOKEN SEQUENCE (upstream's
          ``teacher_tokens_candidates``: hint-enhanced prompt ids plus the native
          response ids verbatim). The train actor's Megatron teacher pass computes
          the ``prm_teacher_*_cand`` tensors from these before the loss runs;
          nothing numeric about the teacher rides the wire.

        Every sample carries at least one candidate — the samples class retires
        candidate-less turns, matching upstream, so the builder treats an empty
        candidate list as a contract violation rather than something to repair.
        """
        base_rows: list[list[Any]] = []
        cand_rows: list[Any] = []
        for index, row in enumerate(samples):
            if not isinstance(row, Sequence) or isinstance(row, str | bytes) or len(row) != 6:
                raise ValueError(f"sample {index} must be {ROW_SHAPE}")
            base_rows.append(list(row[:5]))
            cand_rows.append(row[5])

        data = build_policy_rollout_data({**payload, "samples": base_rows}, base_rows, self.loss_family)
        response_lengths = data["response_lengths"]

        teacher_tokens_cand: list[list[list[int]]] = []

        for index, (cands, response_length) in enumerate(zip(cand_rows, response_lengths, strict=True)):
            if not cands:
                raise ValueError(
                    f"sample {index} carries no teacher candidate; the samples class must retire such turns"
                )
            sample_tokens: list[list[int]] = []
            for cand in cands:
                tokens = cand.get("teacher_tokens")
                if not tokens or len(tokens) <= response_length:
                    raise ValueError(
                        f"sample {index} candidate must be a token sequence longer than its {response_length}-token response"
                    )
                sample_tokens.append([int(v) for v in tokens])
            teacher_tokens_cand.append(sample_tokens)

        # The student's top-K and the numeric prm_teacher_*_cand tensors are filled trainer-side by the
        # Megatron teacher pass (recipes/openclawrl/slime/teacher.py);
        # the wire carries only the candidate sequences it forwards.
        data["teacher_tokens_cand"] = teacher_tokens_cand
        return data


__all__ = ["OpenclawrlAlgorithm", "OpenclawrlSettings"]
