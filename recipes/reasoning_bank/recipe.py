"""The ReasoningBank recipe: ReasoningBank (Ouyang et al., arXiv 2509.25140) on Reef.

The agent's own runs become a memory of strategies and lessons, without ground truth. Each memory item is one
Agent Skill of the harness tree.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in this
order to follow one run to one published tree:

1. ``samples.py`` — the model call that ends a run becomes one trace sample.
2. ``algorithm.py`` — one job labels its runs, extracts memory items, screens them, consolidates the bank, and
   writes the bank as skills.
3. ``memory.py`` — the memory item, the bank's file, and the skill that serves an item.

Retrieval is no step of the recipe and no Reef code. The harness lists the name and the description of each skill
to the agent, and the agent opens the skills that fit its task. The paper retrieves the most similar items by
embedding and puts them into the system prompt.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.reasoning_bank.algorithm import ReasoningBank
from recipes.reasoning_bank.samples import RunSamples
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.harness import NoEvaluationPolicy
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.train.sample2job.traces import TraceJobData


@dataclass(frozen=True)
class ReasoningBankRecipe(HarnessEvolutionRecipe):
    """ReasoningBank: the agent's finished runs become memory items, which the harness tree serves as skills.

    Values: the fields of ``HarnessEvolutionRecipe``; the recipe adds none. The classes below are the defaults of
    the deployment's sections: ``evolution.method`` is ``ReasoningBank``, and ``evolution.evaluation.policy`` is
    ``none``.
    Purpose: a deployment selects it as ``recipes.reasoning_bank.recipe:ReasoningBankRecipe``. Each model call
    that ends a run becomes one sample, each sample starts one job, and each job publishes the bank as the skills
    ``skills/rb-<slug>/SKILL.md``. A deployment sets the method's options under ``evolution.method.config``
    (``ReasoningBankSettings``).
    """

    # control: what a report holds. The method needs no report: it learns from the recorded model calls. A
    # deployment whose clients report a score for each run names reef.samples.traces:TraceSamples in
    # pipeline.record2sample; a report then holds the score of the run that its references name.
    report = ScoredRolloutReport
    # samples: what the traffic becomes. RunSamples.make_samples makes one unscored trace sample of each model
    # call that ends a run, and none of a call in the middle of a run. It gives the run no label: see algorithm.
    samples = RunSamples
    # control: the runs of one step. TraceJobData starts a job for each sample, so one finished run makes one
    # step: the paper extracts the memory items when a task is completed. recipe.jobs.job-samples sets more runs.
    jobs = TraceJobData
    # training: ReasoningBank.run makes the step's tree. It labels each run a success or a failure (by its score,
    # else by a judge model), extracts memory items from the run, screens them, consolidates the bank, and writes
    # each item of the bank as one skill.
    algorithm = ReasoningBank
    # evaluation: every tree that passes validation is kept, and no task runs. The paper adds new items to the
    # memory with "a simple addition operation", without a check of an item before it is kept.
    evaluation = NoEvaluationPolicy
