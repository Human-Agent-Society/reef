"""Samples: what a report becomes in the CORAL recipe, one attempt as one sample, held until its group is complete.

The samples service calls ``make_sample`` once for each stored report, with the report and the model calls that
it references. A report is one finalized CORAL attempt, as ``recipes.beta.coral.reporter`` posts it: the grader's
``score``, the ordered inference ``references``, and ``metadata.coral`` with ``agent_id``, ``commit_hash`` and
``parent_hash``. The sample is the attempt's calls as one trajectory, with the score as its reward. An attempt is
a trajectory of several calls, so the stage makes multi-turn samples by default.

An attempt does not train by itself. CORAL's attempt tree already has the shape of a comparison: every attempt
names its parent commit, so the attempts of one parent started from the same code and diverged. They are
siblings, and they form one group. Root attempts have no parent. They all diverged from the task seed, so they
form one group too (``ROOT_GROUP``). ``CoralGrouping`` holds the samples of a group until ``group_size`` siblings
have a score. It discards a group whose attempts come from more than one artifact.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from reef.core.config import config_option
from reef.samples import GroupDecision, ReportContext, ReportGrouping, ReportSamples
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings
from reef.samples.context import PipelineContext
from reef.train.types import TrajectorySample

logger = logging.getLogger(__name__)

#: Group key for attempts without a parent commit: first-generation attempts
#: all diverged from the task seed, so they are each other's siblings.
ROOT_GROUP = "__coral_root__"


def coral_metadata(context: ReportContext) -> Mapping[str, Any] | None:
    """The report's ``metadata.coral``, or None when it has no commit hash."""
    metadata = context.report.payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    coral = metadata.get("coral")
    if not isinstance(coral, Mapping):
        return None
    if not isinstance(coral.get("commit_hash"), str) or not coral["commit_hash"]:
        return None
    return coral


def sibling_group(context: ReportContext) -> tuple[str, str]:
    """The attempt's sibling group (its parent commit, or ``ROOT_GROUP``) and its own commit hash."""
    coral = coral_metadata(context)
    if coral is None:
        raise ValueError("CoralJobData requires metadata.coral with a commit_hash")
    parent = coral.get("parent_hash")
    return (parent if isinstance(parent, str) and parent else ROOT_GROUP), coral["commit_hash"]


def attempt_artifact_ids(context: ReportContext) -> set[str]:
    """The artifacts that served the attempt's inference records."""
    return {inference.artifact_id for inference in context.inferences if inference.artifact_id is not None}


class CoralGrouping(ReportGrouping):
    """When the attempts of a parent train: the siblings of one parent commit are one group, and each attempt's
    commit hash is its slot.

    Values: ``group_size`` is the ``group_size`` of ``CoralSettings``. ``mixed_artifact_groups`` maps each
    discarded group to the artifacts that its attempts came from.
    Purpose: ``CoralSamples`` makes one for its base class, which calls ``placement`` for each report and
    ``decide`` with the reports of one group. A group is ready once ``group_size`` siblings are present. A ready
    group trains as it is, and later siblings of its parent form a new group. A group whose attempts span
    artifacts is discarded, and ``status`` lists it under ``discarded_groups``.
    """

    def __init__(self, group_size: int) -> None:
        self.group_size = group_size
        self.mixed_artifact_groups: dict[str, tuple[str, ...]] = {}

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        return sibling_group(context)

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        # 1. The barrier: a parent trains only when ``group_size`` of its attempts have a score.
        if len(members) < self.group_size:
            return GroupDecision.INCOMPLETE
        # 2. The rewards of attempts from different artifacts are not comparable, so a group whose attempts span
        #    artifacts is discarded.
        versions = {artifact_id for member in members for artifact_id in attempt_artifact_ids(member)}
        if len(versions) <= 1:
            return GroupDecision.READY
        ordered = tuple(sorted(versions))
        self.mixed_artifact_groups[str(key)] = ordered
        logger.error(
            "CORAL sibling group %s discarded: %d attempts span artifacts %s",
            key,
            len(members),
            list(ordered),
        )
        return GroupDecision.DISCARD

    def status(self) -> Mapping[str, Any]:
        return {
            "discarded_groups": [
                {"parent": parent, "reason": "mixed_artifact_ids", "artifact_ids": list(versions)}
                for parent, versions in sorted(self.mixed_artifact_groups.items())
            ],
        }


@dataclass(frozen=True)
class CoralSettings(SampleAssemblySettings):
    """The settings of ``CoralSamples``, which a deployment sets under ``recipe.samples``: the size of a group.

    Values: ``group_size`` is an int of at least two; the other keys are as in ``SampleAssemblySettings``, with
    multi-turn samples on by default. The constructor refuses other values.
    Purpose: ``CoralSamples`` parses its config with it and reads it as ``self.settings``.
    """

    group_size: int = config_option(
        4,
        help=(
            "The scored siblings of one parent commit that complete its group. "
            "A parent with fewer scored children never trains."
        ),
    )
    accept_multi_turn_policy_samples: bool = config_option(
        True, help="Train on an attempt that references several model calls as one multi-turn sample."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.group_size < 2:
            raise ValueError("group_size must be at least two (relative rewards need contrast)")


class CoralSamples(ReportSamples):
    """CORAL's samples stage: one scored attempt becomes one sample, and a complete sibling group becomes ready
    as a whole.

    Values: the fields of ``ReportSamples``; ``settings`` is a ``CoralSettings``. The grouping is a
    ``CoralGrouping`` of its ``group_size``. A report that ends owns its inference records.
    Purpose: ``CoralRecipe.samples`` names it. ``make_sample`` returns the attempt as a trajectory sample whose
    metadata ``coral`` holds the report's ``metadata.coral``, the sibling group and the artifact. It raises
    ``ValueError`` for a report without ``metadata.coral`` and a commit hash, for one without a finite score, and
    for an attempt whose calls span artifacts. CORAL's sibling counts are dynamic, so the barrier ``group_size``
    is a setting of the recipe, not an invariant of CORAL.

    The stage has a constructor of its own because its grouping needs the ``group_size`` of the settings.
    """

    settings_type: ClassVar[type[CoralSettings]] = CoralSettings
    settings: CoralSettings

    def __init__(self, context: PipelineContext, settings: CoralSettings) -> None:
        super().__init__(context, CoralGrouping(settings.group_size), exclusive_sources=True)
        self.settings = settings
        self.assembly = SampleAssembly(settings)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        return cls(context, cls.settings_type.parse(config, plugin_class=cls))

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        coral = coral_metadata(context)
        if coral is None:
            raise ValueError("CoralJobData requires metadata.coral with a commit_hash")
        # 1. The sample is the attempt: its model calls as one trajectory, with the grader's score as the reward.
        sample = self.assembly.build(context, context.require_score())
        # 2. One artifact served the attempt: an attempt whose calls span artifacts is refused.
        artifact_ids = attempt_artifact_ids(context)
        if len(artifact_ids) > 1:
            raise ValueError(f"attempt {coral['commit_hash'][:12]} spans artifacts {sorted(artifact_ids)}")
        # 3. The sample keeps CORAL's coordinates, its sibling group and its artifact.
        return sample.with_metadata(
            coral={**coral, "group": sibling_group(context)[0], "artifact_id": next(iter(artifact_ids), None)}
        )


__all__ = ["ROOT_GROUP", "CoralGrouping", "CoralSamples", "CoralSettings"]
