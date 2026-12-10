"""OpenClaw-RL (arXiv:2603.10165): one method, one package, one file for each service.

- ``recipe`` — ``OpenClawRLRecipe``: the class of each step of the loop. The recipe takes no report type: the
  feedback on a turn is the next state of its session.
- ``samples`` — the samples service: ``OpenClawRLSamples`` finds the session of each turn, gives each turn with
  its next state to the PRM judge, and makes one sample of each judged turn.
- ``sessions`` / ``turns`` / ``prm`` — the parts that ``samples`` calls: how a session is recognized, what one
  turn's judgment gets and answers, and what one call of the PRM judge does.
- ``jobs`` — control: ``OpenClawRLJobData`` holds the judged turns of a job as they come, and writes the PRM
  record file.

Each job trains the Slime backend's built-in ``openclawrl`` algorithm
(``reef.train.slime_backend.objectives.openclawrl``): it holds the options and the row of a sample, and its worker
module holds the frozen Megatron teacher and the loss.
"""

from recipes.openclawrl.jobs import OpenClawRLJobData, OpenClawRLJobSettings
from recipes.openclawrl.recipe import OpenClawRLRecipe
from recipes.openclawrl.samples import OpenClawRLJudgingSettings, OpenClawRLSamples

__all__ = [
    "OpenClawRLJobData",
    "OpenClawRLJobSettings",
    "OpenClawRLJudgingSettings",
    "OpenClawRLRecipe",
    "OpenClawRLSamples",
]
