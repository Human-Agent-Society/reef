"""The OpenClaw-RL recipe: OpenClaw-RL (arXiv:2603.10165) on Reef, a next-state binary reward with hindsight hints.

The agent uses Reef as its inference endpoint and sends no report. A judge model, the process reward model (PRM),
reads the next state of each turn as feedback on the reply. Its score, +1 or -1, is the turn's reward; a turn
with an accepted hint and no such score has the reward 0. The hindsight hint goes into the request that a frozen
copy of the base model reads, and the loss distills that teacher's distribution over the reply into the served
model. The whole method runs on the server.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in this
order to follow one recorded turn to one optimizer step:

1. ``samples.py`` — the turns of a session, the judge's score and hints for each turn, and the sample of a judged
   turn. ``sessions.py``, ``turns.py`` and ``prm.py`` hold the parts that it calls.
2. ``jobs.py`` — a job holds the judged turns as they come, and the PRM record file gets one line for each job.
3. ``reef.train.slime_backend.objectives.openclawrl.algorithm`` — the built-in ``openclawrl`` algorithm of the
   Slime backend: every job trains with the judge's score as the advantage; the options of the loss, and the row
   that a sample becomes.
4. ``reef.train.slime_backend.objectives.openclawrl.worker`` — the frozen teacher's passes before each step, and
   the loss of each step.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.openclawrl.jobs import OpenClawRLJobData
from recipes.openclawrl.samples import OpenClawRLSamples
from reef.control.recipe.base import WeightTrainingRecipe
from reef.evaluation.activation import AlwaysActivate


@dataclass(frozen=True, kw_only=True)
class OpenClawRLRecipe(WeightTrainingRecipe):
    """OpenClaw-RL: the served model learns from what follows each of its turns.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``openclawrl``.
    Purpose: a deployment selects it as ``recipes.openclawrl.recipe:OpenClawRLRecipe``. Each judged turn becomes
    one sample, and each job trains the built-in ``openclawrl`` algorithm on its samples with Slime. A deployment
    sets the sessions and the PRM judge under ``recipe.samples`` (``OpenClawRLJudgingSettings``), the job size and
    the PRM record file under ``recipe.jobs`` (``OpenClawRLJobSettings``), and the options of the loss under
    ``recipe.algorithm`` (``OpenclawrlSettings``, the ``--openclawrl-*`` flags of Slime). Without ``prm_url`` the
    recipe is correlate-only: sessions resolve, nothing trains, and records stay compactable. A job holds Slime's
    ``--global-batch-size`` of judged turns (each turn-sample is its own rollout). Teacher scoring is on the
    trainer: the Megatron teacher pass computes exact log-probs on the trainer's own tempered scale.
    """

    name: str = "openclawrl"

    # control: what a report holds. OpenClaw-RL takes no report type: the feedback on a turn is the next state of
    # its session, which the recorded traffic holds. A report that arrives trains nothing.
    report = None
    # samples: what the records become. OpenClawRLSamples finds the session of each main turn, sends each turn
    # with its next state to the PRM judge, and makes one sample of each judged turn: the turn's call, the
    # judge's score as its reward, and the request with each accepted hint as a teacher candidate.
    samples = OpenClawRLSamples
    # samples, the data of one job: OpenClawRLJobData holds the judged turns as they come, each as its own
    # sample, and adds one line for each job to the PRM record file.
    jobs = OpenClawRLJobData
    # training: the built-in openclawrl algorithm of the Slime backend trains every job, with the judge's score as
    # the advantage of each sample. Its worker module holds the frozen teacher's passes over the hint candidates
    # before each step, and the loss of the step: the reward term plus the distillation term toward the teacher.
    algorithm = "openclawrl"
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate
