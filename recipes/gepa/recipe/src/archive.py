"""GEPA's candidate pool: the scores and the lineage of each candidate, the Pareto fronts, the draws and the budget.

The rules are those of Reef's built-in method ``gepa`` (``methods/gepa/archive.py``), which reproduces
``gepa.optimize`` 0.1.2, draw for draw:

- A strictly better score on a validation task takes that task's front, and an equal score joins it.
- The parent is sampled from the candidates whose fronts no other candidate covers, weighted by the number of their
  fronts. So the search also explores from the specialists.
- One generator gives the parent of an iteration, and then a new order of the train tasks when an epoch starts.
- A child inherits the place of its parent in the round of the components.

A candidate names the artifact that holds its texts. The state of the run keeps one value for each candidate
(``Candidate.to_json``) and one for the rest (``Archive.to_index``).
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field


@dataclass
class Candidate:
    """One harness of the search.

    Values: ``artifact`` is its artifact. ``parent`` is the number of the candidate that it was made from, None for a
    seed. ``runs`` holds the scores of its validation pass, a list for each validation task with one score for each
    rollout, None for a failed one; it is None before that pass ended. ``model`` is the model that the pass ran on
    (``evaluations.evaluated_model``), None when no evaluation of it finished: the state keeps both in one value, so
    that no attempt finds the scores without it. ``minibatch_scores`` are the scores with which it beat its parent.
    ``cursor`` is its place in the round of the components, and ``discovered_at`` the metric calls that the search had
    spent when it found the candidate.
    """

    artifact: str
    parent: int | None = None
    runs: list[list[float | None]] | None = None
    model: dict | None = None
    minibatch_scores: list[float] | None = None
    discovered_at: int = 0
    cursor: int = 0

    def to_json(self) -> dict:
        """The candidate's own value of the state. ``Archive.to_index`` holds its cursor, which moves."""
        return {name: value for name, value in asdict(self).items() if name != "cursor"}


@dataclass
class Archive:
    """Every candidate, and the budget that the search spent.

    Values: ``served`` is the number of the candidate that serves. ``metric_calls`` counts the rollouts that GEPA
    scored. ``steps`` counts the children that were compared with their parent and ``rejections`` those that lost.
    ``proposals`` counts the reflections. ``seed``, ``rng_state``, ``iteration``, ``order`` and ``epoch`` are the state
    of the draws. ``changed`` holds the numbers of the candidates that the state does not hold as they are.
    """

    seed: int
    candidates: list[Candidate] = field(default_factory=list)
    served: int | None = None
    metric_calls: int = 0
    steps: int = 0
    rejections: int = 0
    proposals: int = 0
    rng_state: list | None = None
    iteration: int = 0
    order: list[int] = field(default_factory=list)
    epoch: int = -1
    changed: set[int] = field(default_factory=set)

    @classmethod
    def from_index(cls, index: Mapping, candidates: Sequence[Mapping]) -> "Archive":
        """The archive whose ``to_index`` is ``index`` and whose candidates' values are ``candidates``."""
        values = {name: value for name, value in index.items() if name != "cursors"}
        rows = zip(candidates, index["cursors"], strict=True)
        return cls(candidates=[Candidate(**value, cursor=cursor) for value, cursor in rows], **values)

    def to_index(self) -> dict:
        """The archive without its candidates, whose cursors it holds."""
        value = {name: value for name, value in vars(self).items() if name not in ("candidates", "changed")}
        return {**value, "cursors": [candidate.cursor for candidate in self.candidates]}

    def add_seed(self, artifact: str) -> int:
        """Add the harness ``artifact``, which nothing of the search made, as the candidate that serves."""
        self.candidates.append(Candidate(artifact, discovered_at=self.metric_calls))
        self.served = len(self.candidates) - 1
        self.changed.add(self.served)
        return self.served

    def add_child(self, artifact: str, parent: int, minibatch_scores: Sequence[float]) -> int:
        """Add the child ``artifact``, which beat ``parent`` on the minibatch, and return its number."""
        self.candidates.append(
            Candidate(
                artifact,
                parent=parent,
                minibatch_scores=list(minibatch_scores),
                discovered_at=self.metric_calls,
                cursor=self.candidates[parent].cursor,
            )
        )
        self.steps += 1
        self.changed.add(len(self.candidates) - 1)
        return len(self.candidates) - 1

    def reject(self) -> None:
        """Count a child that lost the minibatch comparison."""
        self.steps += 1
        self.rejections += 1

    def record_validation(
        self, number: int, runs: Sequence[Sequence[float | None]], model: dict | None = None
    ) -> None:
        """Keep ``runs`` and ``model`` (``Candidate``) as the validation pass of the candidate ``number``."""
        self.candidates[number].runs = [list(task) for task in runs]
        self.candidates[number].model = model
        self.changed.add(number)

    def is_validated(self, number: int) -> bool:
        """Whether the validation pass of the candidate ``number`` ended with a score of at least one rollout."""
        return any(score is not None for scores in self.candidates[number].runs or () for score in scores)

    def scored_runs(self, number: int) -> list[list[float]] | None:
        """The validation pass of the candidate ``number`` with a score for each rollout; None without a pass.

        A failed rollout counts as 0, or as the lowest score that a candidate has for the same rollout when that is
        lower. So a failure is never better than what another candidate did. The candidate itself can cause it, such as
        with an agent whose work keeps the verifier busy until its time is over, and Reef does not tell such a failure
        from one outside the harness."""
        runs = self.candidates[number].runs
        if runs is None:
            return None
        passes = [candidate.runs for candidate in self.candidates if candidate.runs is not None]
        return [
            [
                min([0.0, *(held[task][rollout] or 0.0 for held in passes)]) if score is None else score
                for rollout, score in enumerate(scores)
            ]
            for task, scores in enumerate(runs)
        ]

    def val_scores(self, number: int) -> list[float]:
        """The mean of ``scored_runs`` for each validation task; empty without a pass."""
        return [sum(scores) / len(scores) for scores in self.scored_runs(number) or ()]

    def fronts(self) -> dict[int, set[int]]:
        """The candidates that hold the best score of each validation task, by the task's index."""
        fronts: dict[int, set[int]] = {}
        best: dict[int, float] = {}
        for number in range(len(self.candidates)):
            for task, score in enumerate(self.val_scores(number)):
                if task not in best or score > best[task]:
                    best[task] = score
                    fronts[task] = {number}
                elif score == best[task]:
                    fronts[task].add(number)
        return fronts

    def mean_val(self, number: int) -> float:
        """The mean validation score of the candidate ``number``; 0 before its pass."""
        scores = self.val_scores(number)
        return sum(scores) / len(scores) if scores else 0.0

    def plan(self, train_size: int, validation_size: int, minibatch_size: int) -> tuple[int, list[int]]:
        """Draw the parent and the minibatch of the next iteration, as indexes of the candidates and the train tasks."""
        rng = random.Random(self.seed)
        if self.rng_state is not None:
            version, internal, gauss = self.rng_state
            rng.setstate((version, tuple(internal), gauss))
        parent = self.select_parent(rng, validation_size)
        base = self.iteration * minibatch_size
        epoch = 0 if self.epoch == -1 else base // max(len(self.order), 1)
        if not self.order or epoch > self.epoch:
            self.epoch = epoch
            self.order = shuffled_epoch(train_size, minibatch_size, rng)
        start = base % len(self.order)
        version, internal, gauss = rng.getstate()
        self.rng_state = [version, list(internal), gauss]
        self.iteration += 1
        return parent, self.order[start : start + minibatch_size]

    def select_parent(self, rng: random.Random, validation_size: int) -> int:
        """Sample a parent from the Pareto fronts. The list to sample from has upstream's order: the fronts in task
        order, each one ascending, the candidates by their first place. Before the seed has its validation pass, the
        draw is over ``validation_size`` copies of it: upstream has validated its seed by then, which is on every front.
        """
        survivors = remove_dominated(self.fronts(), [self.mean_val(number) for number in range(len(self.candidates))])
        frequency: dict[int, int] = {}
        for task in sorted(survivors):
            for number in sorted(survivors[task]):
                frequency[number] = frequency.get(number, 0) + 1
        sampling = [number for number, count in frequency.items() for _ in range(count)]
        return rng.choice(sampling or [self.served or 0] * validation_size)

    def component(self, number: int, paths: Sequence[str]) -> str:
        """The next of ``paths``, the files that GEPA may rewrite, for the candidate ``number``."""
        return paths[self.candidates[number].cursor % len(paths)]

    def pass_component(self, number: int, paths: Sequence[str]) -> None:
        """Move the candidate ``number`` past its ``component``."""
        candidate = self.candidates[number]
        candidate.cursor = (candidate.cursor % len(paths) + 1) % len(paths)


def shuffled_epoch(size: int, minibatch_size: int, rng: random.Random) -> list[int]:
    """One epoch of upstream's ``EpochShuffledBatchSampler``: a shuffle, filled up to a whole number of minibatches with
    the least frequent index, of several the one that came last."""
    order = list(range(size))
    rng.shuffle(order)
    frequency = dict.fromkeys(order, 1)
    remainder = size % minibatch_size
    for _ in range(minibatch_size - remainder if remainder else 0):
        least = min(reversed(list(frequency)), key=lambda index: frequency[index])
        order.append(least)
        frequency[least] += 1
    return order


def is_dominated(candidate: int, others: set[int], fronts: Mapping[int, set[int]]) -> bool:
    """Whether each front of ``candidate`` also holds one of ``others``."""
    return all(any(other in front for other in others) for front in fronts.values() if candidate in front)


def remove_dominated(fronts: Mapping[int, set[int]], scores: Sequence[float]) -> dict[int, set[int]]:
    """Upstream's ``remove_dominated_programs``: ``fronts`` without the covered candidates. The one with the lowest of
    ``scores`` goes first, so it is the one that goes when two candidates cover each other."""
    frequency: dict[int, int] = {}
    for front in fronts.values():
        for number in front:
            frequency[number] = frequency.get(number, 0) + 1
    programs = sorted(frequency, key=lambda number: scores[number])
    dominated: set[int] = set()
    removing = True
    while removing:
        removing = False
        for candidate in programs:
            if candidate not in dominated and is_dominated(candidate, set(programs) - {candidate} - dominated, fronts):
                dominated.add(candidate)
                removing = True
                break
    return {task: front - dominated for task, front in fronts.items()}
