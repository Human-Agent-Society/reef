"""One Harbor trial, one stage of the skill stream: the stage runner in the task container.

The agent makes no model calls of its own. ``stage.py`` in the task's image
samples, reports and waits for training against the Reef server on the
host, and asks the task's judge to score the served model on both skills.
This class runs it, hands it the stage settings from the host environment
(every ``SDFT_*`` variable), and keeps its output in the trial's agent log. It
ends the stage when the recipe's run cannot train the next step.
Harbor runs the verifier afterwards, which asks the judge for the final
result; reef-eval stores that and the judge's per-submission scores.
"""

from __future__ import annotations

import asyncio
import os

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from reef_client import ReefClient

from .recipe_run import jobs_failed_before, watch_recipe_run

#: The runner the task image ships; its output streams into the trial's agent log.
STAGE_COMMAND = (
    "bash -c 'set -o pipefail; mkdir -p /logs/agent; python3 /opt/skills/stage.py 2>&1 | tee -a /logs/agent/stage.log'"
)
#: Host environment forwarded into the stage: the runner's settings (epochs, the most steps, ...).
FORWARDED_PREFIX = "SDFT_"
#: A stage is up to 252 steps, each a checkpoint save; the ceiling matches the task's agent timeout.
DEFAULT_STAGE_TIMEOUT_S = 172_800.0


class HarborAgent(BaseAgent):
    """The stage runner, executed in the task container with the host's stage settings."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        environ = os.environ
        self.stage_environment = {key: value for key, value in environ.items() if key.startswith(FORWARDED_PREFIX)}
        self.scenario = environ["REEF_SCENARIO"]
        # The service token stays in this process; the task's compose file gives its containers the client token.
        self.reef = ReefClient(environ["SDFT_RECIPE_API_URL"], token=environ["REEF_TOKEN"], timeout_s=30)
        self.timeout_s = float(environ.get("SDFT_STAGE_TIMEOUT_S", "") or DEFAULT_STAGE_TIMEOUT_S)

    @staticmethod
    def name() -> str:
        return "reef-sdft-skill-stream"

    def version(self) -> str | None:
        return None

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: the image carries the runner and the reference datasets."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logger.info("running the stage with %s", sorted(self.stage_environment) or "the runner's defaults")
        known = await jobs_failed_before(self.reef, self.scenario)
        stage = asyncio.ensure_future(
            environment.exec(STAGE_COMMAND, env=self.stage_environment, timeout_sec=int(self.timeout_s))
        )
        watch = asyncio.ensure_future(watch_recipe_run(self.reef, self.scenario, known))
        try:
            await asyncio.wait({stage, watch}, return_when=asyncio.FIRST_COMPLETED)
            if not stage.done():
                await watch  # raises why the stage waits for nothing
            result = await stage
        finally:
            stage.cancel()
            watch.cancel()
            await asyncio.gather(stage, watch, return_exceptions=True)
        if result.return_code != 0:
            tail = (result.stderr or result.stdout or "")[-2000:]
            raise RuntimeError(f"the stage runner exited {result.return_code}: {tail}")
        self.logger.info("the stage finished; the judge holds its scores")
