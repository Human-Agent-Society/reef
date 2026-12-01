"""Reefine's recipe: refine a coding harness from a person's requests.

``ReefineRecipe`` names one class for each Reef service. Read the files in this order to follow one request to
one tree:

1. ``recipe.py``: the five classes, the defaults of the ``evolution`` section, and the checks of a deployment.
2. ``algorithm.py``: ``ReefineMethod.run``, one job step by step.
3. ``agent.py`` and ``answer.py``: the two ways the method answers a request, the coding agent on pi and the
   served model in text.
4. ``scorer.py``: ``AnswerScorer``, which scores the health task for the evaluation.

Reefine's own code is the method. The report, the samples, the jobs and the publication policy are Reef's
classes: the recipe names them and sets ``training_mode`` to ``manual``, so a job runs once per request.

The recipe builds nothing. The class attributes and ``section_defaults`` declare the defaults that the loader
merges under the deployment's ``evolution`` section. The defaults that depend on the adapter are set when the
recipe is made (``__post_init__``): the health task directory, the agent on pi alone, and the activation rule
by which a person activates a tree that changes an extension.

``evolution.agent`` says where the coding agent that answers a request on pi runs
(``reef.train.harness_backend.agent.settings``); Reefine runs its agent on the harness's own binary unless the
section names another. ``ReefineMethod`` reads its own two settings from ``evolution.method.config``:
``trial_timeout_s``, the limit of each trial, and ``multimodal``, the gateway for images, embeddings, speech and
decisions (``recipes.beta.reefine.multimodal``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from recipes.beta.reefine.algorithm import ReefineMethod
from recipes.beta.reefine.answer import EXTENSION_ADAPTER
from recipes.beta.reefine.scorer import HEALTH_TASK_DIRECTORY, AnswerScorer
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.activation import activation_reference
from reef.evaluation.harness import FloorPolicy
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import DescriptorError
from reef.recipe.config_fields import config_field
from reef.recipe.errors import RecipeConfigError
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.samples.traces import TraceSamples
from reef.train.objectives import class_reference
from reef.train.sample2job.traces import TraceJobData

#: The first tree of a new Reefine scenario: the starter skill.
SEED_DIRECTORY = Path(__file__).with_name("seed")
#: The parts whose change waits for a person when the adapter's tree has them: an extension runs in the harness's
#: process.
REVIEWED_PARTS = ("extension",)


@dataclass(frozen=True, kw_only=True)
class ReefineRecipe(HarnessEvolutionRecipe):
    """Refine a harness once per request; a person activates a tree that changes an extension.

    Values: the fields of ``HarnessEvolutionRecipe``; the recipe adds none, and ``training_mode`` defaults to
    ``manual``. A recipe that the loader makes has the defaults of the class under the deployment's keys: the
    method and the policy that the class attributes name, and the ``section_defaults``. Every value also meets
    these conditions, which ``__post_init__`` sets: on an adapter that plays task directories, a ``[health]``
    evaluation task is the health task directory (``HEALTH_TASK_DIRECTORY``). ``evolution.agent`` is ``None`` off
    pi, where no agent answers requests; on pi its adapter is pi, and its ``binary`` is ``evolution.binary``
    unless the section names one. ``activation`` is never ``None``: without an ``activation`` section it is the
    ``always`` rule whose ``review_kinds`` are the ``REVIEWED_PARTS`` of the adapter's tree.
    Purpose: a deployment selects it as ``recipes.beta.reefine.recipe:ReefineRecipe``. A person sends a request
    (``POST /reef/train``), and each request starts one job that ``ReefineMethod`` answers with a change to the
    tree. A deployment may set ``evolution.evaluation.policy`` to ``compare`` to compare scores against the head
    tree, and ``training-mode`` to ``auto`` to learn from reports too. It gives the method's own settings in
    ``evolution.method.config``, and names no other method.
    """

    # control: what a report holds. A client reports a run with its score and, when it has one, feedback text;
    # the report's references name the requests of the run. Reefine needs no report to answer a request.
    report = ScoredRolloutReport
    # samples: what one reported run becomes. TraceSamples makes one trace: the requests as Reef served them, with
    # the reported score and feedback. The method shows the traces beside a request, and learns a skill from them.
    samples = TraceSamples
    # control: the data of one job. TraceJobData holds the request of a person and the traces that the request
    # names, possibly none. With training_mode auto, each report also starts a job with its one trace.
    jobs = TraceJobData
    # training: ReefineMethod.run makes the tree of the job. It answers the request with a change to the tree:
    # the coding agent on pi, else the served model in text. A job without a request learns one skill.
    algorithm = ReefineMethod
    # evaluation: whether the job's tree is kept. FloorPolicy runs the candidate alone on the deployment's tasks
    # and keeps it when every task meets the floor. On the health task this checks that the tree still works,
    # not that the change does what the person asked: the job's design and review and the person judge that.
    # The class is the default: a deployment may set evolution.evaluation.policy to compare.
    evaluation = FloorPolicy

    #: The defaults that no class attribute names; the deployment's keys win. The seed is the starter skill
    #: beside this module. The agent runs unless ``evolution.agent`` is null. The scorer is a class of the
    #: evaluation service that a recipe has no attribute for: ``AnswerScorer`` scores the health task.
    section_defaults: ClassVar[Mapping[str, Any]] = {
        "evolution": {
            "seed": str(SEED_DIRECTORY),
            "agent": {},
            "evaluation": {"scorer": class_reference(AnswerScorer)},
        }
    }

    name: str = field(default="reefine", kw_only=True)
    # control: a job runs once per request of a person, not once per report.
    training_mode: str = config_field("manual")

    def __post_init__(self) -> None:
        evolution, evaluation = self.evolution, self.evaluation_settings
        try:
            descriptor = get_adapter(evolution.adapter)
        except DescriptorError as exc:
            raise RecipeConfigError(str(exc)) from exc
        if descriptor.takes_task_directory:
            # The adapter's prompt is a Harbor task directory, so the health prompt runs as the same check in
            # that form, scored by its verifier.
            tasks = tuple(HEALTH_TASK_DIRECTORY if task.startswith("[health]") else task for task in evaluation.tasks)
            if tasks != evaluation.tasks:
                object.__setattr__(self, "evaluation_settings", replace(evaluation, tasks=tasks))
        # The agent answers requests on pi alone; on another adapter the served model does, so no agent is
        # built, jailed or warned about. On pi it runs unless the section is null, on the harness's own binary.
        agent = evolution.agent if evolution.adapter == EXTENSION_ADAPTER else None
        if agent is not None:
            if not isinstance(agent, Mapping):
                raise RecipeConfigError("evolution.agent must be a mapping")
            if agent.get("adapter", EXTENSION_ADAPTER) != EXTENSION_ADAPTER:
                raise RecipeConfigError(f"Reefine's agent is {EXTENSION_ADAPTER}: evolution.agent.adapter must be it")
            if "trial_timeout_s" in agent:
                raise RecipeConfigError(
                    "evolution.agent has no trial_timeout_s: the limit of a trial is the method's setting "
                    "evolution.method.config.trial_timeout_s"
                )
            if evolution.binary and "binary" not in agent:
                agent = {"binary": evolution.binary, **agent}
        if agent != evolution.agent:
            object.__setattr__(self, "evolution", replace(evolution, agent=agent))
        if self.activation is None:
            # An extension runs in the harness's process with the user's privileges, so by default a person
            # activates a tree that changes one.
            reviewed = [part for part in REVIEWED_PARTS if part in descriptor.layout.parts]
            try:
                rule = activation_reference({"module": "always", "config": {"review_kinds": reviewed}})
            except PluginConfigError as exc:
                raise RecipeConfigError(str(exc)) from exc
            object.__setattr__(self, "activation", rule)
        super().__post_init__()


__all__ = ["SEED_DIRECTORY", "ReefineRecipe"]
