"""GEPA's reflective search as a harness evolution method: the training service's part of each GEPA iteration.

One GEPA iteration on Reef runs in two jobs and three places. Read them in this order:

1. ``GEPA.run``, in job N (this file): the reflective mutation. It samples a parent from the archive's Pareto
   front, takes the parent's minibatch, reflects on one component with the feedback that the minibatch produced,
   runs the child on the same minibatch, and accepts only a strict improvement. The accepted child is the job's
   candidate: the method writes it to ``harness/``.
2. The job's evaluation, in job N after ``run`` returns: GEPA's validation pass, the ``compare`` policy on the
   ``mean`` (``GEPA.check_recipe`` requires it). The harness training component runs it. It scores the child on
   every evaluation task and keeps it only when its mean is strictly above the served tree's. The served tree's scores come from the
   history's score cache, so they are the scores it was validated with, as GEPA keeps them. A job whose ``run``
   left no child has no evaluation.
3. ``archive_for_job``, at the start of ``GEPA.run`` in job N+1 (this file): the archive update. It reads the
   validation scores and the decision of job N from the scenario's history and folds them into the archive, before
   the next parent is sampled. So the archive that job N commits holds its child as a pending candidate without
   validation scores, and the last child of a search gets them only when one more job runs.

The parent's minibatch costs no runs when the parent is the served
tree: the job's traces are that tree's own run, scores included. Any other
parent and every child run through ``services.evaluate``. The archive counts
metric calls the way GEPA does, whatever the cache saves: the seed's
validation, every parent and child minibatch, and every accepted candidate's
validation. So a budget means what it means upstream. With
``evolution.evaluation.repeats`` above 1, a validation pass costs one call
per run, and a task's validation score is the mean of its repeats.

GEPA's merge (the crossover of two candidates) is not implemented: every child comes from one parent by reflection.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from reef.core.config import config_option
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.evaluation.harness.history import History
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.tree.tree import HarnessTree
from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob, Services
from reef.train.harness_backend.methods.gepa.archive import Archive
from reef.train.harness_backend.methods.gepa.components import candidate_tree, texts_of
from reef.train.harness_backend.methods.gepa.feedback import Example, Feedback, ScoreFeedback, reflective_dataset
from reef.train.harness_backend.methods.gepa.reflection import extract_new_text, render_prompt
from reef.train.harness_backend.workspace import Trace, Workspace

#: The archive's file in the method's ``state/`` directory.
ARCHIVE_FILE = "archive.json"
#: GEPA's validation pass: the ``evolution.evaluation`` policy and statistic that keep a candidate by its mean.
MEAN_POLICY = "compare"
MEAN_STATISTIC = "mean"


@dataclass(frozen=True)
class GEPASettings(PluginSettings):
    """The configuration of ``GEPA``.

    Values: ``minibatch_size`` > 0 is the number of examples a parent and its
    child are compared on; the recipe also gives it to the job stage (``GEPA.job_samples``), so a job holds one
    minibatch.
    ``seed`` seeds the archive's random generator.
    ``skip_perfect_score`` skips an iteration whose parent scored at least
    ``perfect_score`` on every example. ``max_metric_calls`` > 0 is the
    metric-call budget, ``None`` for none. ``components`` names the parts
    of the adapter's tree GEPA may rewrite, distinct, each of a free text
    format (``EVOLVABLE_FORMATS``).
    ``trainset_size`` > 0, when set, plans each iteration over a training set
    of that size in GEPA's epoch-shuffled order (``Archive.plan``), so a
    driver that sends the planned problems as traffic walks GEPA's own order.
    ``reflection_model`` names the model binding that reflects; the served
    model reflects when the deployment declares no model of that name.
    ``feedback`` is a plugin setting that names a ``Feedback``, ``None`` for
    ``ScoreFeedback``.
    Purpose: ``GEPA.from_config`` parses it from ``evolution.method.config``;
    ``GEPA.run`` runs by it.
    """

    minibatch_size: int = config_option(3, help="The examples a parent and its child are compared on.")
    seed: int = config_option(0, help="The seed of the random generator that draws parents and minibatches.")
    skip_perfect_score: bool = config_option(
        True, help="Skip an iteration whose parent scored perfect_score on every example."
    )
    perfect_score: float = config_option(1.0, help="The score that counts as perfect.")
    max_metric_calls: int | None = config_option(None, help="The metric-call budget. None sets no budget.")
    components: tuple[str, ...] = config_option(("rules", "skill"), help="The parts of the tree GEPA may rewrite.")
    trainset_size: int | None = config_option(
        None, help="Plan each iteration over a training set of this size, in GEPA's order."
    )
    reflection_model: str = config_option(
        "reflection", help="The model that reflects. The served model reflects when none has this name."
    )
    feedback: str | Mapping[str, Any] | None = config_option(
        None, help="The Feedback that explains each example to the reflection model. None restates the score."
    )

    def __post_init__(self) -> None:
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        if not self.components or len(set(self.components)) != len(self.components):
            raise ValueError("components must name one or more distinct parts of the tree")
        if self.max_metric_calls is not None and self.max_metric_calls <= 0:
            raise ValueError("max_metric_calls must be positive when set")
        if self.trainset_size is not None and self.trainset_size <= 0:
            raise ValueError("trainset_size must be positive when set")


class GEPA(HarnessAlgorithm):
    """GEPA's reflective search, one iteration per job.

    Values: ``settings`` is the configuration, and ``feedback`` writes the
    feedback sentence of each reflective record.
    Purpose: a recipe names it as ``evolution.method: gepa``, and the backend calls ``run`` once per job. The
    search lives in the archive, ``state/archive.json``, which the backend commits with each job.
    """

    def __init__(self, settings: GEPASettings | None = None, feedback: Feedback | None = None) -> None:
        if feedback is not None and not isinstance(feedback, Feedback):
            raise TypeError("GEPA feedback must inherit Feedback")
        self.settings = GEPASettings() if settings is None else settings
        self.feedback = ScoreFeedback() if feedback is None else feedback

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        settings = GEPASettings.parse(config, plugin_class=cls)
        feedback = (
            None if settings.feedback is None else Feedback.from_setting(settings.feedback, setting="GEPA.feedback")
        )
        return cls(settings, feedback)

    @classmethod
    def check_recipe(
        cls, config: Mapping[str, Any], descriptor: AdapterDescriptor, evaluation: EvaluationSettings
    ) -> None:
        """Refuse a config that ``GEPASettings`` refuses, and an evaluation that is not GEPA's validation pass: the
        ``compare`` policy on the ``mean``. The archive reads the validation scores of the candidate and of the
        served tree from that evaluation, and GEPA's result is the candidate with the highest mean validation
        score. ``wins`` counts task pairings, which order candidates in another way than the mean when a score is
        not 0 or 1."""
        GEPASettings.parse(config, plugin_class=cls)
        if evaluation.policy != MEAN_POLICY:
            raise PluginConfigError(
                f"GEPA keeps a candidate by GEPA's validation pass: evolution.evaluation.policy must be "
                f"{MEAN_POLICY}, not {evaluation.policy}. The archive reads the validation scores of both trees "
                "from that evaluation"
            )
        if evaluation.statistic != MEAN_STATISTIC:
            raise PluginConfigError(
                f"GEPA keeps a candidate by its mean validation score: evolution.evaluation.statistic must be "
                f"{MEAN_STATISTIC}, not {evaluation.statistic}"
            )

    @classmethod
    def job_samples(cls, config: Mapping[str, Any]) -> int:
        """``minibatch_size``: one job of GEPA is one minibatch."""
        return GEPASettings.parse(config, plugin_class=cls).minibatch_size

    def run(self, job: HarnessJob) -> None:
        """One GEPA iteration on the job's runs: the steps below, in GEPA's order.

        An accepted child goes to ``harness/``, and the job's evaluation then runs GEPA's validation pass on it
        (``check_recipe``). Every other ending leaves ``harness/`` as it is, so the backend skips the job.
        Each ending commits the archive and says what the iteration did (``finish``).
        """
        workspace, services, settings = job.workspace, job.services, self.settings
        tasks, head = workspace.tasks(), workspace.tree()
        path = workspace.state / ARCHIVE_FILE

        # Step 1, the archive update of the iteration before this one. The evaluation of the job that proposed the
        # pending candidate was its validation pass: its scores join the archive, and with them the Pareto fronts.
        archive = archive_for_job(
            path.read_text(encoding="utf-8") if path.is_file() else None,
            workspace.history(),
            tasks,
            texts_of(head, get_adapter(str(workspace.host()["adapter"])).layout, settings.components),
            # The evaluation's runs per task and tree: 0 without a scorer, and GEPA's count needs at least 1.
            repeats=max(1, workspace.evaluation_repeats()),
            rng_seed=settings.seed,
        )

        # Step 2, the budget. The search stops when the archive has spent its metric calls.
        if settings.max_metric_calls is not None and archive.metric_calls >= settings.max_metric_calls:
            reason = f"the budget of {settings.max_metric_calls} metric calls is spent"
            return self.finish(workspace, archive, reason, {"stopped": reason})

        # Step 3, the selection. Sample a parent from the Pareto front of the archive (``Archive.select_parent``).
        if settings.trainset_size is None:
            parent = archive.take_parent(len(tasks))
        else:
            parent = int(archive.plan(settings.trainset_size, len(tasks), settings.minibatch_size)["parent"])

        # Step 4, the minibatch. Which runs make one step is control's concern: an automatic job holds one
        # minibatch (``job_samples``). A request's job can hold more runs, so the first ``minibatch_size`` of them
        # are the minibatch.
        # A trace without a task (a request with no user prompt) is no example: there is nothing to run again.
        traces = [(task, trace) for trace in workspace.traces() if (task := trace.task)][: settings.minibatch_size]
        if not traces:
            reason = "the step's traces hold no task to run"
            return self.finish(workspace, archive, reason, {"skipped": reason})
        minibatch = self.minibatch(archive, parent, traces, services, head)
        if settings.skip_perfect_score and all(example.score >= settings.perfect_score for example in minibatch):
            reason = "the parent scored perfectly on the minibatch"
            return self.finish(workspace, archive, reason, {"skipped": reason})

        # Step 5, the reflective mutation. One component of the parent, round robin (``Archive.next_component``),
        # is rewritten by the reflection model from the minibatch's records (``reflection.py``).
        parent_texts = archive.candidates[parent].texts
        keys = sorted(parent_texts)
        if not keys:
            reason = "the served tree holds no evolvable file"
            return self.finish(workspace, archive, reason, {"skipped": reason})
        component = archive.next_component(parent, keys)
        # The feedback text of a record is computed from one run alone. That is the concern of the samples service;
        # ``feedback.py`` says why the training service computes it.
        prompt = render_prompt(parent_texts[component], reflective_dataset(minibatch, self.feedback))
        reflection = services.models.get(settings.reflection_model, services.models.served)
        reply = reflection.chat([{"role": "user", "content": prompt}])
        new_text = extract_new_text(reply)
        # The job's calls.json keeps the prompt and the reply. The record leaves them out: it goes into the archive,
        # which every job commits whole, and into the job's notes.
        record: dict[str, Any] = {
            "parent": parent,
            "served": archive.served,
            "component": component,
            "parent_scores": [example.score for example in minibatch],
            "child_scores": None,
            "accepted": False,
            "candidate": None,
        }
        if not new_text.strip():
            archive.log_proposal(record)
            return self.finish(workspace, archive, f"the reflection on {component} wrote no new text", record)
        child_texts = {**parent_texts, component: new_text}
        child = candidate_tree(head, child_texts)
        validation = services.check(child)
        if not validation.passed:
            record["problems"] = list(validation.problems)
            archive.log_proposal(record)
            return self.finish(workspace, archive, f"the child fails validation: {validation.message()}", record)

        # Step 6, the acceptance on the minibatch. The child runs the parent's tasks, and only a strictly higher
        # sum of scores accepts it.
        task_runs = services.evaluate(child, [example.task for example in minibatch])
        archive.charge(len(task_runs))
        child_scores = task_scores([task_run.score.value for task_run in task_runs], repeats=1)
        record["child_scores"] = child_scores
        parent_total, child_total = sum(record["parent_scores"]), sum(child_scores)
        if child_total <= parent_total:
            # The one ending GEPA counts as a spent iteration: a child that lost the minibatch comparison.
            archive.reject()
            archive.log_proposal(record)
            summary = f"the child scored {child_total:g} on the minibatch and its parent {parent_total:g}"
            return self.finish(workspace, archive, summary, record)
        if child == head:
            # The child differs from its parent but not from the served tree: there is no candidate to evaluate.
            archive.log_proposal(record)
            return self.finish(workspace, archive, "the child holds the texts of the served tree", record)

        # Step 7, the candidate. The child joins the archive as the pending candidate and becomes the job's tree.
        # The validation pass is the evaluation's part (``check_recipe``), which runs after this method
        # returns; step 1 of the next job reads its result.
        record["accepted"] = True
        record["candidate"] = archive.add(child_texts, parent, child_scores, workspace.step)
        archive.log_proposal(record)
        workspace.write_tree(child)
        summary = (
            f"rewrote {component} of candidate {parent}: the child scored {child_total:g} on the minibatch "
            f"and its parent {parent_total:g}, so candidate {record['candidate']} goes to validation"
        )
        return self.finish(workspace, archive, summary, record)

    def minibatch(
        self, archive: Archive, parent: int, traces: Sequence[tuple[str, Trace]], services: Services, head: HarnessTree
    ) -> list[Example]:
        """The parent's run on the tasks of ``traces``, charged as GEPA charges its evaluation of the parent.

        The served parent's run is the traces themselves: free of runs,
        not of budget. Any other parent's tree runs the tasks as runs.
        """
        if parent == archive.served:
            archive.charge(len(traces))
            return [
                Example(task, trace.reply or "", 0.0 if trace.score is None else trace.score, trace.failure or "")
                for task, trace in traces
            ]
        tasks = [task for task, _ in traces]
        task_runs = services.evaluate(candidate_tree(head, archive.candidates[parent].texts), tasks)
        archive.charge(len(task_runs))
        return [
            Example(
                task,
                task_run.reply or "",
                0.0 if task_run.score.value is None else task_run.score.value,
                "" if task_run.failure is None else task_run.failure.cause,
            )
            for task, task_run in zip(tasks, task_runs, strict=True)
        ]

    def finish(self, workspace: Workspace, archive: Archive, summary: str, record: Mapping[str, Any]) -> None:
        """End the iteration: write ``archive`` to ``state/``, which the backend commits with the job, and say what
        the iteration did: ``summary``, and ``record`` with the archive's metric calls as the job's notes."""
        (workspace.state / ARCHIVE_FILE).write_text(json.dumps(archive.to_state(), indent=2) + "\n", encoding="utf-8")
        workspace.write_output(summary, {**record, "metric_calls": archive.metric_calls})


def archive_for_job(
    text: str | None,
    history: History,
    tasks: Sequence[str],
    served_texts: Mapping[str, str],
    *,
    repeats: int,
    rng_seed: int = 0,
) -> Archive:
    """The archive as a job starts: the committed one, its pending candidate settled, its served candidate current.

    This is the archive update of a GEPA iteration, which runs one job after the iteration's proposal.

    ``text`` is the committed ``archive.json``, ``None`` before the first
    job. The pending candidate's validation pass is the evaluation of the
    job that proposed it: ``history`` holds its scores on ``tasks``, the
    scores of the tree that job served, and the job's decision. The
    evaluation runs ``repeats`` ≥ 1 runs per task and tree, so a task's
    score is the mean of its repeats, and a failed run reads as a zero,
    never as a gap. A pending candidate whose job reached no decision (the
    backend skipped the job) is dropped.

    ``served_texts`` are the evolvable texts of the tree the job serves. A
    tree that does not hold the served candidate's texts moved without the
    method: a first boot, an operator edit or a new training start. It becomes a new
    parentless candidate, never a descendant of the last served one, and it
    costs GEPA's seed validation, one metric call per run:
    ``len(tasks) * repeats``. A driver that plans an iteration reads the same
    inputs, so it draws the plan the method draws.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    archive = Archive.from_state(None if text is None else json.loads(text), rng_seed=rng_seed)
    if archive.pending_step is not None:
        decision = history.decision(archive.pending_step)
        if decision is None:
            archive.clear_pending()
        else:
            archive.settle(
                task_scores(history.scores(decision.tree, tasks, repeats=repeats), repeats=repeats),
                task_scores(history.scores(decision.head, tasks, repeats=repeats), repeats=repeats),
                decision.selected,
                repeats=repeats,
            )
    if archive.served is None or archive.candidates[archive.served].texts != dict(served_texts):
        # GEPA scores its seed on the validation set before its first iteration; the job's evaluation runs that
        # pass later, at the same price.
        archive.seed(served_texts)
        archive.charge(len(tasks) * repeats)
    return archive


def task_scores(values: Sequence[float | None], *, repeats: int) -> list[float]:
    """One score per task from ``values``, task by task and repeat by repeat: each task's mean over its ``repeats``
    values, with a failed run (``None``) read as zero, never as missing."""
    zeroed = [0.0 if value is None else float(value) for value in values]
    return [sum(zeroed[start : start + repeats]) / repeats for start in range(0, len(zeroed), repeats)]


__all__ = ["ARCHIVE_FILE", "GEPA", "GEPASettings", "archive_for_job"]
