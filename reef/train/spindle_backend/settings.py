"""CPU-only configuration of the Spindle full-parameter training component."""

from __future__ import annotations

from dataclasses import dataclass

from reef.artifact.sources import HuggingFaceRevision
from reef.core.config import config_option
from reef.train.tinker_backend.settings import ScoreCentering, TinkerServiceSettings


@dataclass(frozen=True, kw_only=True)
class SpindleFullSettings(TinkerServiceSettings):
    """The ``training.options`` of the Spindle full-parameter training component (RFC #996).

    Values: those of ``TinkerServiceSettings``, with ``base_url`` set to the Spindle deployment. ``base`` is
    ``hf://<repo>@<commit>`` with a full 40-digit commit SHA (``HuggingFaceRevision``), the weights that the
    deployment's full-parameter engine for ``<repo>`` trains. ``release_repo`` is the ``org/name`` Hugging Face
    repo that each saved checkpoint's weights are exported to, one commit each. ``checkpoint_volume`` and
    ``modal_environment`` name the Modal Volume where the Spindle deployment keeps its checkpoints (``None``: the
    profile's default environment), and ``hf_secret`` the Modal Secret there whose ``HF_TOKEN`` may write
    ``release_repo`` and read the base. ``score_centering`` turns score centering on; the four
    ``score_centering_*`` values make a ``ScoreCentering`` whether it is on or not. Purpose:
    ``SpindleFullDeployment.service_settings`` parses it; the component, its SDK client, its sampler and its exporter read it, and
    ``SpindleFullDeployment`` derives serving from it.
    """

    base: str = config_option(
        help="hf://<repo>@<commit>: the Hugging Face revision that the Spindle full-parameter engine trains."
    )
    release_repo: str = config_option(
        help="org/name: the Hugging Face repo that each saved checkpoint's weights are exported to, one commit each."
    )
    checkpoint_volume: str = config_option(
        "spindle-checkpoints", help="The Modal Volume where the Spindle deployment saves its checkpoints."
    )
    modal_environment: str | None = config_option(
        None, help="The Modal environment of the Spindle deployment; unset is the profile's default."
    )
    hf_secret: str = config_option(
        "huggingface-secret", help="The Modal Secret whose HF_TOKEN may write release_repo and read the base."
    )
    score_centering: bool = config_option(
        False,
        help=(
            "Train importance_sampling jobs as Spindle's cispo loss with score centering, and record the "
            "sampler's top-k log probabilities in task rollouts."
        ),
    )
    score_centering_top_k: int = config_option(
        128, help="Sampler log probabilities per sampled token that score centering reads."
    )
    score_centering_min_tail_mass: float = config_option(
        1e-6, help="Floor of the sampler's and the trainer's tail masses before score centering takes their ratio."
    )
    score_centering_weight_low: float = config_option(
        1.0, help="Lower bound of the score-centered token weight clamp(p / q); 1 with a high bound of 1 is REINFORCE."
    )
    score_centering_weight_high: float = config_option(
        1.0, help="Upper bound of the score-centered token weight clamp(p / q)."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.base_url is None:
            raise ValueError("Spindle full-parameter training requires base_url, the Spindle deployment")
        HuggingFaceRevision.parse(self.base)
        owner, separator, name = self.release_repo.partition("/")
        if not separator or not owner or not name or "/" in name:
            raise ValueError(f"Spindle full-parameter release_repo is org/name, got {self.release_repo!r}")
        if not self.checkpoint_volume or not self.hf_secret:
            raise ValueError("Spindle full-parameter training requires checkpoint_volume and hf_secret")
        self.score_centering_values()

    def score_centering_values(self) -> ScoreCentering:
        """The four ``score_centering_*`` values as a ``ScoreCentering``; ``ValueError`` when they are not one."""
        return ScoreCentering(
            self.score_centering_top_k,
            self.score_centering_min_tail_mass,
            self.score_centering_weight_low,
            self.score_centering_weight_high,
        )

    @property
    def score_centering_settings(self) -> ScoreCentering | None:
        """The score centering of the component's policy-gradient jobs, or None when it is off."""
        return self.score_centering_values() if self.score_centering else None

    @property
    def base_revision(self) -> HuggingFaceRevision:
        """``base`` as a revision."""
        return HuggingFaceRevision.parse(self.base)
