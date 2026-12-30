"""Replay one reported task on two harness artifacts. Imports alone never change what serves."""

import hashlib
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path

from algorithm import SKILL_ROOT, Replay, ReplayOutcome, Settings, Skill
from reef_client import ReefClientError
from reef_client.recipe import Evaluation, Reef


class WaitingError(Exception):
    """The round can end until the evaluation with this key finishes."""


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:32]


def mean_score(evaluation: Evaluation, task: str) -> float | None:
    """Average completed rollouts only. Missing scores are not zeroes."""
    if len(evaluation.tasks) != 1 or evaluation.tasks[0]["task"] != task:
        raise ValueError("Reef returned a different task")
    scores = [
        run["score"]
        for run in evaluation.tasks[0]["rollouts"]
        if run["state"] == "scored" and run["score"] is not None and math.isfinite(run["score"])
    ]
    return sum(scores) / len(scores) if scores else None


class Replays(Replay):
    """The benchmark, parent harness and comparison budget of a batch."""

    def __init__(self, reef: Reef, settings: Settings, parent: str, step: int) -> None:
        self.reef, self.settings, self.parent, self.step = reef, settings, parent, step
        self.files = reef.artifact_tree(parent).files
        self.others = {path: text for path, text in self.files.items() if not path.startswith(SKILL_ROOT)}
        self.comparisons = 0
        self.refusal: str | None = None
        self.artifacts: dict[str, str] = {}
        self.started: list[str] = []

    @cached_property
    def tasks(self) -> Mapping[str, str | None]:
        """Index exact Harbor instructions. Two IDs with the same instruction are ambiguous."""
        found: dict[str, str | None] = {}
        tasks = list(self.reef.tasks(self.settings.benchmark))
        if not tasks or any(list(task["splits"]) != ["train"] for task in tasks):
            self.refusal = "replay needs a nonempty benchmark used only in train"
            return {}
        for task in tasks:
            with tempfile.TemporaryDirectory() as root:
                directory = self.reef.download_task(task["id"], root)
                instruction = (Path(directory) / "instruction.md").read_text(encoding="utf-8")
            found[instruction] = None if instruction in found else task["id"]
        return found

    def task_of(self, asked: str) -> str | None:
        if not self.settings.benchmark or self.refusal is not None:
            return None
        try:
            return self.tasks.get(asked)
        except ReefClientError as exc:
            if exc.status not in (400, 403, 404, 413):
                raise
            self.refusal = str(exc)
            return None

    def artifact(self, skills: Sequence[Skill]) -> str:
        """Import and validate a whole tree once, reusing the serving ID for an unchanged tree."""
        files = {**self.others, **{skill.path: skill.skill() for skill in skills}}
        if files == self.files:
            return self.parent
        key = "harness-" + digest([self.parent, files])
        if key not in self.artifacts:
            self.artifacts[key] = self.reef.import_artifact(files, key=key, parent_artifact_id=self.parent)
        return self.artifacts[key]

    def validate(self, skills: Sequence[Skill]) -> str | None:
        try:
            self.artifact(skills)
        except ReefClientError as exc:
            if exc.status not in (400, 413):
                raise
            return f"refused: {exc}"
        return None

    def evaluate(self, task: str, skills: Sequence[Skill], side: str) -> Evaluation:
        artifact = self.artifact(skills)
        key = f"sl-{self.step}-{self.comparisons}-{side}-{digest([task, artifact])}"
        if key in self.started:
            evaluation = self.reef.evaluation(key)
        else:
            evaluation = self.reef.evaluate(
                key=key,
                artifact_id=artifact,
                model="active",
                benchmark=self.settings.benchmark,
                task_names=[task],
                rollouts_per_task=self.settings.repeats or 1,
            )
            self.started.append(key)
        if not evaluation.ended:
            raise WaitingError(key)
        return evaluation

    def compare(self, task: str, challenger: Sequence[Skill], reference: Sequence[Skill]) -> ReplayOutcome:
        """A refused comparison stops later replays. A retry finds the same two evaluations by key."""
        self.comparisons += 1
        undecided = ReplayOutcome.of_means(None, None, self.settings.min_margin)
        if self.refusal is not None:
            return undecided
        try:
            left = self.evaluate(task, challenger, "challenger")
            right = self.evaluate(task, reference, "reference")
        except ReefClientError as exc:
            if exc.status not in (400, 403, 404, 413, 422):
                raise
            self.refusal = str(exc)
            return undecided
        if (left.model_artifact_id or left.model) != (right.model_artifact_id or right.model):
            self.refusal = "the serving model changed during replay"
            return undecided
        return ReplayOutcome.of_means(mean_score(left, task), mean_score(right, task), self.settings.min_margin)
