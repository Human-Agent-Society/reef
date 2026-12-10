"""A scripted judge for the OpenClaw-RL tests: the samples class judges each turn with it in place of the PRM."""

from __future__ import annotations

from recipes.openclawrl.samples import OpenClawRLJudgingSettings, OpenClawRLSamples
from recipes.openclawrl.turns import TurnJob, TurnJudgment


class ScriptedJudge:
    """Step 2 with scripted answers: the judgment of each turn by its receipt, given before the turn ends. A turn
    without an answer is declined. ``jobs`` lists the turns that the samples class judged, in order."""

    def __init__(self) -> None:
        self.jobs: list[TurnJob] = []
        self.answers: dict[str, TurnJudgment] = {}

    def answer(self, judgment: TurnJudgment) -> None:
        self.answers[judgment.receipt] = judgment

    async def judge(self, job: TurnJob) -> TurnJudgment:
        self.jobs.append(job)
        return self.answers.get(job.receipt, TurnJudgment(job.receipt))


def scripted_samples(judge: ScriptedJudge, settings: OpenClawRLJudgingSettings | None = None) -> OpenClawRLSamples:
    """The samples class of ``settings``, whose step 2 asks ``judge``."""
    samples = OpenClawRLSamples(settings or OpenClawRLJudgingSettings(), clients=(judge, None))
    samples.openclawrl_judging.judge = judge.judge  # type: ignore[method-assign]
    return samples
