"""The driver side of a distillation family: its settings, its wire row and the base every family subclasses.

A distillation family, such as the built-in ``sdft``, ``opd`` and ``sdpo``, is a thin subclass of :class:`DistillAlgorithm`: it names
itself (``loss_family``), carries its defaults in a :class:`DistillAlgorithmSettings`
subclass, and its worker module forwards the worker hooks to
:mod:`.objective` or writes them with that module's step functions.
Everything else, the wire row, the flags, the validation,
lives here, so SDFT, SDPO and OPD differ only in their prefix, their
defaults and how their stages build the teacher's prompt.

The wire row is the policy row plus the sample's ``teacher_tokens``, the
teacher's prompt ids followed by the student's response ids verbatim (for
a teacher that reads no privileged prefix, the student's own sequence), and
its ``sample_weight``, the factor the loss puts on that sample's mean token
divergence (1 for an ordinary sample; SDPO gives a rollout whose teacher
read no privileged information 0, so it stays in the step's mean without
a target). Alignment is exact by construction and checked here: a sequence
whose tail is not the student's response would make the teacher pass score
the wrong positions. Torch-free: the driver imports this module, the
workers the other two.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from numbers import Integral
from typing import Any, ClassVar
from urllib.parse import urlsplit

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.samples import TrajectorySample
from reef.train.slime_backend.objectives.base import PolicyGradientWeight, SlimeAlgorithm, is_finite_number
from reef.train.slime_backend.objectives.distill.teacher_engine import (
    ENGINE_TEACHER_BATCH_KEYS,
    TeacherEngine,
    validate_teacher_tokenizer,
)
from reef.train.slime_backend.policy_rows import policy_rollout_with_log_probs

#: ``self``: the student's own weights read a privileged prefix (the current
#: weights at update rate 1, an EMA of them below 1, a frozen snapshot at 0).
#: ``separate``: another model with the same tokenizer scores the student's
#: sequence; its checkpoint is named by ``teacher_checkpoint``.
TEACHER_SOURCES = ("self", "separate")
#: ``forward`` is KL(teacher || student), the SDFT reference's default and
#: what its paper's results used (GKD-style); ``reverse`` is KL(student ||
#: teacher); ``jsd`` is the generalized Jensen-Shannon divergence with
#: ``jsd_beta`` as the teacher's mixture weight.
DIVERGENCES = ("forward", "reverse", "jsd")


@dataclass(frozen=True)
class DistillAlgorithmSettings:
    """Driver options of a distillation family, parsed from its ``--<family>-*`` flags.

    Each distillation algorithm subclasses this with its own defaults. ``top_k`` selects
    the teacher's representation: 0 keeps the teacher's whole next-token
    distribution at every response position (exact divergences, one
    ``[R, V_local]`` block per sample on the host); a positive value keeps
    the teacher's log-probs at K ids per position and at the sampled token.
    ``top_k_source`` says who picks the K ids, the teacher (its own top-K) or
    the current student (its top-K, from one more forward before the step);
    ``top_k_distribution`` says how the two distributions are compared on
    them, ``renormalized`` over the K ids (the reverse KL then estimated at
    the sampled token) or with a ``tail`` bucket for the rest of the
    vocabulary. ``importance_sampling_level`` averages the truncated
    importance weight over the response (``sequence``) or applies it at each
    token (``token``).
    """

    #: Who scores the student's samples: 'self' is the student's own weights reading the privileged prefix,
    #: 'separate' another model with the same tokenizer (see teacher_checkpoint).
    teacher: str = "self"
    #: The per-token divergence: 'forward' is KL(teacher || student), 'reverse' is KL(student || teacher), 'jsd'
    #: the generalized Jensen-Shannon divergence.
    divergence: str = "forward"
    #: Keep the teacher's log-probs at K ids per position (see top_k_source) and at the sampled token instead of its
    #: whole distribution; 0 keeps the whole distribution.
    top_k: int = 0
    #: Select the top-K ids with the teacher or with the current student before the optimizer step.
    top_k_source: str = "teacher"
    #: Renormalize the selected K entries, or keep the rest of the vocabulary's mass as a tail bucket.
    top_k_distribution: str = "renormalized"
    #: For a 'self' teacher: the fraction of the current policy mixed into the teacher's weights after every step
    #: (the SDFT reference's ref_model_mixup_alpha). 1 makes the current policy the teacher, 0 freezes the initial
    #: weights.
    teacher_update_rate: float = 0.01
    #: For a 'separate' teacher: its checkpoint, loaded into the actor's layout beside the student's weights.
    teacher_checkpoint: str = ""
    #: The teacher engine's base URL.
    teacher_url: str = ""
    #: The teacher engine's HF model directory, for the check of its tokenizer.
    teacher_model_path: str = ""
    #: The deadline of one scoring request of the teacher engine, in seconds.
    teacher_timeout: float = 300.0
    #: The cap of the truncated importance-sampling weight between the policy and the rollout engine's log-probs,
    #: averaged over the response. 0 turns it off.
    importance_sampling_cap: float = 2.0
    #: Average the correction weights over each sequence, or apply them at each token.
    importance_sampling_level: str = "sequence"
    #: Symmetric bound on the sampled reverse-KL teacher/student log-prob difference in the gradient. 0 turns
    #: clipping off.
    advantage_clip: float = 0.0
    #: Response tokens at the start of every sample left out of the loss and its denominator.
    skip_response_tokens: int = 0
    #: For 'jsd': the teacher's weight in the mixture.
    jsd_beta: float = 0.5

    def __post_init__(self) -> None:
        if self.teacher not in TEACHER_SOURCES:
            raise ValueError(f"distill teacher must be one of: {', '.join(TEACHER_SOURCES)}")
        if self.divergence not in DIVERGENCES:
            raise ValueError(f"distill divergence must be one of: {', '.join(DIVERGENCES)}")
        if not _is_integer(self.top_k) or self.top_k < 0:
            raise ValueError("distill top_k must be a non-negative integer (0 keeps the whole distribution)")
        if self.top_k_source not in ("teacher", "student"):
            raise ValueError("distill top_k_source must be teacher or student")
        if self.top_k_distribution not in ("renormalized", "tail"):
            raise ValueError("distill top_k_distribution must be renormalized or tail")
        if self.importance_sampling_level not in ("sequence", "token"):
            raise ValueError("distill importance_sampling_level must be sequence or token")
        if not is_finite_number(self.advantage_clip) or self.advantage_clip < 0:
            raise ValueError("distill advantage_clip must be a finite number >= 0 (0 disables clipping)")
        if self.advantage_clip > 0 and (
            self.exact or self.divergence != "reverse" or self.top_k_distribution != "renormalized"
        ):
            raise ValueError(
                "distill advantage_clip requires sampled reverse KL with top_k > 0 and renormalized support"
            )
        if not is_finite_number(self.teacher_update_rate) or not 0 <= self.teacher_update_rate <= 1:
            raise ValueError("distill teacher_update_rate must be a number in [0, 1]")
        if not isinstance(self.teacher_checkpoint, str):
            raise ValueError("distill teacher_checkpoint must be a path string")
        if not isinstance(self.teacher_url, str) or not isinstance(self.teacher_model_path, str):
            raise ValueError("teacher_url and teacher_model_path must be strings")
        if not is_finite_number(self.teacher_timeout) or self.teacher_timeout <= 0:
            raise ValueError("teacher_timeout must be finite and positive")
        if self.teacher_url:
            address = urlsplit(self.teacher_url)
            if address.scheme not in ("http", "https") or not address.hostname or address.query or address.fragment:
                raise ValueError("teacher_url must be an HTTP(S) base URL")
            if address.username or address.password:
                raise ValueError("teacher_url must not contain credentials")
            if self.teacher != "separate" or self.teacher_checkpoint:
                raise ValueError("teacher_url requires teacher separate and replaces teacher_checkpoint")
            if not self.teacher_model_path.strip():
                raise ValueError("teacher_url requires teacher_model_path for tokenizer validation")
            if self.top_k == 0 or self.top_k_source != "teacher":
                raise ValueError(
                    "a teacher engine needs positive top_k and top_k_source teacher; the exact and "
                    "student-selected representations use the checkpoint teacher"
                )
        elif self.teacher_model_path:
            raise ValueError("teacher_model_path requires teacher_url")
        if self.teacher == "separate" and not self.teacher_checkpoint.strip() and not self.teacher_url:
            raise ValueError("distill teacher 'separate' needs teacher_checkpoint, the teacher's checkpoint directory")
        if not is_finite_number(self.importance_sampling_cap) or self.importance_sampling_cap < 0:
            raise ValueError(
                "distill importance_sampling_cap must be a finite number >= 0 (0 disables the correction)"
            )
        if not _is_integer(self.skip_response_tokens) or self.skip_response_tokens < 0:
            raise ValueError("distill skip_response_tokens must be a non-negative integer")
        if not is_finite_number(self.jsd_beta) or not 0 < self.jsd_beta < 1:
            raise ValueError("distill jsd_beta must be a number in (0, 1)")

    @property
    def exact(self) -> bool:
        """Whether the teacher's whole distribution is kept (``top_k == 0``)."""
        return self.top_k == 0

    @property
    def score_centering_weight(self) -> PolicyGradientWeight:
        """The sampled reverse-KL weight, refusing losses with a different gradient."""
        if self.exact or self.divergence != "reverse" or self.top_k_distribution != "renormalized":
            raise RuntimeError(
                "score centering for distillation requires sampled reverse KL: set the family's "
                "divergence=reverse, top-k>0 and top-k-distribution=renormalized"
            )
        if self.importance_sampling_cap == 0:
            return PolicyGradientWeight("none")
        if self.importance_sampling_level != "token":
            raise RuntimeError(
                "score centering for distillation requires importance-sampling-level=token "
                "or importance-sampling-cap=0; sequence weights depend on other sampled tokens"
            )
        return PolicyGradientWeight("truncated", upper=self.importance_sampling_cap)


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


ROW_SHAPE = "[source_id, tokens, loss_mask, rollout_log_probs, reward, teacher_tokens, sample_weight]"


def distill_sample_row(sample: TrajectorySample) -> list[Any]:
    """Shape one Reef sample into the family's 7-element wire row.

    A sample without a ``distill_sample_weight`` in its training data
    carries weight 1: the plain per-sample mean of the divergence.
    """
    return [
        source_record_id(sample),
        list(sample.training.get("tokens", [])),
        list(sample.training.get("loss_mask", [])),
        list(sample.training.get("rollout_log_probs", [])),
        trajectory_reward(sample),
        list(sample.training.get("teacher_tokens", [])),
        float(sample.training.get("distill_sample_weight", 1.0)),
    ]


def build_distill_rollout_data(payload: Mapping[str, Any], samples: Sequence, spec: SlimeAlgorithm) -> dict:
    """Validate and convert the family's rows into Slime's external rollout payload."""
    name = spec.loss_family
    base_rows: list[list[Any]] = []
    teacher_rows: list[Any] = []
    sample_weights: list[float] = []
    for index, row in enumerate(samples):
        if not isinstance(row, Sequence) or isinstance(row, str | bytes) or len(row) != 7:
            raise ValueError(f"{name} sample {index} must be {ROW_SHAPE}")
        if not is_finite_number(row[6]) or row[6] < 0:
            raise ValueError(f"{name} sample {index} sample_weight must be a finite number >= 0")
        base_rows.append(list(row[:5]))
        teacher_rows.append(row[5])
        sample_weights.append(float(row[6]))

    data, recorded = policy_rollout_with_log_probs(
        {**dict(payload), "samples": base_rows}, base_rows, spec.loss_family
    )
    if "rollout_log_probs" not in data and any(recorded):
        # Mixed batches need a full-length tensor per sample for context-parallel slicing. A row flag
        # distinguishes padding from actual zero log-probabilities, even on a rank with no local tokens.
        data["distill_sampler_present"] = [bool(values) for values in recorded]
        data["distill_sampler_log_probs"] = [
            values or [0.0] * length for values, length in zip(recorded, data["response_lengths"], strict=True)
        ]
    teacher_tokens: list[list[int]] = []
    for index, (row_teacher, tokens, response_length) in enumerate(
        zip(teacher_rows, data["tokens"], data["response_lengths"], strict=True)
    ):
        if (
            not isinstance(row_teacher, Sequence)
            or isinstance(row_teacher, str | bytes)
            or any(not isinstance(value, Integral) or isinstance(value, bool) for value in row_teacher)
        ):
            raise ValueError(f"{name} sample {index} teacher_tokens must be a sequence of integers")
        ids = [int(value) for value in row_teacher]
        if len(ids) <= response_length:
            raise ValueError(
                f"{name} sample {index} teacher sequence must carry a prompt before its {response_length}-token response"
            )
        if ids[-response_length:] != tokens[-response_length:]:
            raise ValueError(f"{name} sample {index} teacher sequence must end with the student's response ids")
        teacher_tokens.append(ids)
    data["teacher_tokens"] = teacher_tokens
    data["distill_sample_weights"] = sample_weights
    return data


#: Only mixed batches need these transient columns. Slime's shared sampler column never has holes.
MIXED_SAMPLER_KEYS = ("distill_sampler_present", "distill_sampler_log_probs")


#: The batch keys the teacher pass fills; the loss reads the ones its representation needs.
TEACHER_BATCH_KEYS = (
    "distill_teacher_log_probs",
    "distill_teacher_topk_ids",
    "distill_teacher_topk_log_probs",
    "distill_teacher_sampled_log_probs",
)


class DistillAlgorithm(SlimeAlgorithm):
    """A per-token divergence between the student and a teacher on the student's own samples.

    Before the workers train the samples of a job, ``before_train`` scores every sample's teacher sequence
    with the teacher (the student's own weights reading a privileged prefix,
    or a separate model); the loss then puts the student's distribution at the
    same positions, from the training forward over the plain request, against
    it. The family's settings travel on ``args`` under ``distill_*`` names,
    whatever the family's flag prefix, so the hooks read one contract.

    ``teacher`` is the ``TeacherEngine`` that scores the samples in the driver, or None when the actor scores
    them. ``bind`` sets it from the job's teacher settings.

    ``validate_specific_args(args, source)`` returns None when the parsed Slime options are valid. ``source``
    names the caller in the errors. It raises ``RuntimeError`` unless a rollout has one optimizer step (None
    or 0 selects one), unless per-token loss (``--calculate-per-token-loss``) skips no response tokens, and
    unless student-selected top-K has zero attention and hidden dropout. It raises ``ValueError`` for invalid
    ``distill_*`` settings, and for a teacher engine without rollout temperature 1 or a matching tokenizer. It
    compares the tokenizers only for arguments that name the student model (``--hf-checkpoint``): those of a
    deployment that names no model name none until each job's driver adds its scenario's model.
    """

    loss_type = "custom_loss"
    loss_terms = frozenset()
    advantages = "forbidden"
    forbidden_advantages_message = (
        "a distillation family distils its teacher's distribution; the Reef payload must omit advantages"
    )
    # The teacher pass and the loss read each sample's whole response on one worker.
    supports_context_parallel = False
    single_step_rollout = True
    rollout_data_keys = ("teacher_tokens", "distill_sample_weights", *MIXED_SAMPLER_KEYS, *ENGINE_TEACHER_BATCH_KEYS)
    response_aligned_keys = ("distill_sampler_log_probs",)
    rollout_tensor_dtypes: Mapping[str, str] = {
        "teacher_tokens": "long",
        "distill_sampler_log_probs": "float32",
        "distill_teacher_topk_ids": "long",
        "distill_teacher_topk_log_probs": "float32",
        "distill_teacher_sampled_log_probs": "float32",
    }
    # The two tuples have an open length, so a distillation algorithm with a batch key of its own extends them.
    external_batch_keys: tuple[str, ...] = ("distill_sample_weights", *MIXED_SAMPLER_KEYS, *TEACHER_BATCH_KEYS)
    rollout_log_skip_keys: tuple[str, ...] = ("teacher_tokens", *external_batch_keys)
    # A distillation algorithm names both: the teacher's pass before training, and the loss that reads it.
    required_worker_functions = ("loss", "before_train")
    #: The algorithm's settings type, with its defaults.
    settings_type: ClassVar[type[DistillAlgorithmSettings]] = DistillAlgorithmSettings
    # Every distillation algorithm's workers read the options as ``args.distill_<name>``.
    settings_attribute_prefix: ClassVar[str] = "distill"

    def __init__(self, teacher: TeacherEngine | None = None) -> None:
        #: The teacher engine a bound instance scores with; None leaves scoring to the actor.
        self.teacher = teacher

    # --- stage 1: configure ---

    def policy_gradient_weight(self, args: Namespace) -> PolicyGradientWeight:
        return settings_from_args(args).score_centering_weight

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        # The teacher is scored once before the step; a second optimizer step
        # per rollout would distil distributions the first step already moved
        # away from.
        # Slime leaves the option None for its default of one step.
        if int(args.num_steps_per_rollout or 1) != 1:
            raise RuntimeError(
                f"{source} requires --num-steps-per-rollout=1: the teacher's distributions are computed once "
                "before the step"
            )
        settings = settings_from_args(args)
        # Slime's per-token loss divides by the tokens of the batch's own loss masks, which still count the
        # skipped tokens, so the skip would scale the loss down instead of leaving the tokens out.
        if settings.skip_response_tokens and args.calculate_per_token_loss:
            raise RuntimeError(
                f"{source} cannot combine per-token loss with skipped response tokens. "
                "Set the skip count to zero or disable --calculate-per-token-loss."
            )
        if settings.teacher_url:
            if args.rollout_temperature != 1.0:
                raise ValueError(
                    "a teacher engine requires --rollout-temperature 1: SGLang's input log-probs are untempered"
                )
            # The training service checks a deployment that names no model with stand-in arguments, without
            # --hf-checkpoint. Each job's driver parses the arguments again with its scenario's model and runs
            # this check before its workers start, so a teacher of another vocabulary fails the job there.
            if args.hf_checkpoint is not None:
                validate_teacher_tokenizer(args.hf_checkpoint, settings.teacher_model_path)
        # The student's top-K ids come from a forward-only pass before the
        # step; the training forward must put the same distribution at them,
        # so dropout would let the loss compare the teacher against ids the
        # trained student never ranked highest.
        student_selects = not settings.exact and settings.top_k_source == "student"
        if student_selects and (args.attention_dropout != 0 or args.hidden_dropout != 0):
            raise RuntimeError(
                f"{source} selects the top-K ids with the student and needs --attention-dropout 0 and "
                "--hidden-dropout 0: the ids come from a forward before the step"
            )

    def bind(
        self,
        config: object | None = None,
        *,
        critic_steps_per_actor: int | None = None,
        critic_only_steps: int = 0,
    ) -> DistillAlgorithm:
        # A checkpoint teacher travels on args; a teacher engine is scored by the bound instance.
        self.check_settings(config)
        if isinstance(config, DistillAlgorithmSettings) and config.teacher_url:
            teacher = TeacherEngine(
                url=config.teacher_url,
                model_path=config.teacher_model_path,
                timeout_seconds=config.teacher_timeout,
                top_k=config.top_k,
            )
            return self.__class__(teacher=teacher)
        return self

    def prepare_rollout(self, rollout_data: dict[str, Any]) -> dict[str, Any]:
        """Score with the teacher engine before tensorization."""
        if self.teacher is None:
            return {}
        return self.teacher.prepare(rollout_data)

    def close(self) -> None:
        """Close the bound teacher engine's pooled HTTP client, if present."""
        if self.teacher is not None:
            self.teacher.close()

    # --- stage 2: shape row ---

    def shape_sample_row(self, sample: TrajectorySample) -> list[Any]:
        return distill_sample_row(sample)

    # --- stage 3: build batch ---

    def build_rollout_data(self, payload: Mapping[str, Any], samples: Sequence) -> dict:
        return build_distill_rollout_data(payload, samples, self)


def settings_from_args(args: Namespace) -> DistillAlgorithmSettings:
    """The family's settings as the training component stamped them on ``args`` (worker side)."""
    return DistillAlgorithmSettings(
        **{option.name: getattr(args, f"distill_{option.name}") for option in fields(DistillAlgorithmSettings)}
    )


__all__ = [
    "DIVERGENCES",
    "TEACHER_BATCH_KEYS",
    "TEACHER_SOURCES",
    "DistillAlgorithm",
    "DistillAlgorithmSettings",
    "build_distill_rollout_data",
    "distill_sample_row",
    "settings_from_args",
]
