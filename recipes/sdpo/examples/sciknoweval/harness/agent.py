"""One Harbor trial, one SDPO run on Chemistry: the stage runner in the task container.

The agent makes no model calls of its own. ``stage.py`` in the task's image
samples, reports and waits for training against the Reef server on the host,
evaluates avg@n on the test split every few steps, and writes the curve where
the verifier reads it. This class runs it, hands it the run's settings from the
host environment (every ``SDPO_*`` variable, and how to reach Reef), and keeps
its output in the trial's agent log. The stage gets a client token of the
scenario, never the service token.

The runner already reports every rollout as training feedback, so this harness
posts no report of its own: the Harbor reward is the run's last avg@16 and
stays in the trial result as an evaluation.
"""

from __future__ import annotations

import asyncio
import os

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from reef_client import ReefClient

from .recipe_run import watch_recipe_run

#: The runner the task image ships; its output streams into the trial's agent log.
STAGE_COMMAND = (
    "bash -c 'set -o pipefail; mkdir -p /logs/agent; "
    "python3 /opt/chemistry/stage.py 2>&1 | tee -a /logs/agent/stage.log'"
)
#: Host variables forwarded into the container: the run's settings.
FORWARDED_PREFIX = "SDPO_"
#: A run is many steps, each a grid, an optimizer step and a weight artifact; the
#: ceiling matches the task's agent timeout.
DEFAULT_STAGE_TIMEOUT_S = 172_800.0


class HarborAgent(BaseAgent):
    """The stage runner, executed in the task container with the host's run settings."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        environ = os.environ
        self.scenario = environ["REEF_SCENARIO"]
        self.stage_environment = {
            **{key: value for key, value in environ.items() if key.startswith(FORWARDED_PREFIX)},
            "REEF_SERVICE_URL": environ["REEF_SERVICE_URL"],
            "REEF_SCENARIO": self.scenario,
            # The container's Reef token opens the calls, reports and reads of this scenario only.
            "REEF_TOKEN": environ["REEF_CLIENT_TOKEN"],
        }
        self.reef = ReefClient(f"http://127.0.0.1:{environ['REEF_PORT']}", token=environ["REEF_TOKEN"], timeout_s=30)
        self.timeout_s = float(environ.get("SDPO_STAGE_TIMEOUT_S", "") or DEFAULT_STAGE_TIMEOUT_S)

    @staticmethod
    def name() -> str:
        return "reef-sdpo-sciknoweval"

    def version(self) -> str | None:
        return None

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: the image carries the runner and the reference's split."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logger.info("running the stage with %s", sorted(self.stage_environment) or "the runner's defaults")
        stage = asyncio.ensure_future(
            environment.exec(STAGE_COMMAND, env=self.stage_environment, timeout_sec=int(self.timeout_s))
        )
        watch = asyncio.ensure_future(watch_recipe_run(self.reef, self.scenario))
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
        self.logger.info("the stage finished; the verifier reads its curve")
