"""Harbor ``BaseAgent`` subclass for TTT-Discover.

This module depends on the external ``harbor`` package and is only imported
when Harbor/reef-eval loads the agent at runtime. The remaining harness modules
have no Harbor dependency and can be imported standalone (e.g. in tests).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from reef_client import ReefClient

from .agent import ReefTTTDiscoverHarness
from .run_controller import ReefTrainingStatusClient, TTTDRunController, TTTDRunIdentity, TTTDRunStateStore
from .scorer import JudgeScorer, _codeblock_body
from .search import TTTDChatRequestBuilder

SERVICE_URL = "http://127.0.0.1:8900"  # the Reef run.sh started
RECIPE = "tttd"  # the recipe directory that run.sh runs
TOKEN = os.environ["REEF_TOKEN"]  # the service token of serve.yaml
JUDGE_URL = "http://127.0.0.1:8082"  # the task's judge, published by its compose file
SOLUTION_PATH = "/workspace/solution.py"

# Everything that follows the chosen task, derived from run.sh's one variable.
TASK = os.environ.get("TTTD_TASK", "erdos_min_overlap")
SCENARIO = "tttd-" + TASK.replace("_", "-")
SEARCH_STATE_PATH = Path(__file__).resolve().parents[1] / "work" / TASK / "tttd-search-state.json"

# The step grid, read from the run's config rather than repeated here: Reef
# trains only after exactly groups_per_step x rollouts_per_group reports
# arrive, so a harness that disagreed would fail on the training timeout.
# TTTD_STACK selects another stack file beside serve.yaml (serve-tinker.yaml runs on Tinker); its recipe config is
# the one beside it (config-tinker.json).
_STACK_NAME = os.environ.get("TTTD_STACK", "serve.yaml")
_STACK = yaml.safe_load((Path(__file__).resolve().parents[1] / _STACK_NAME).read_text())
_RECIPE_CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / f"config{Path(_STACK_NAME).stem.removeprefix('serve')}.json").read_text()
)
GROUPS_PER_STEP = _RECIPE_CONFIG["groups_per_step"]
ROLLOUTS_PER_GROUP = _RECIPE_CONFIG["rollouts_per_group"]
STEPS = _STACK["training"]["config"]["steps"]
MAX_NEW_TOKENS = _STACK["training"]["config"]["max_new_tokens"]
# A reduced smoke turns thinking off so a short completion emits a program.
ENABLE_THINKING = bool(_STACK["training"]["config"].get("enable_thinking", True))
MAX_WORKERS = 256 if TASK.startswith("circle_packing") else 512  # packing needs the headroom


class HarborAgent(BaseAgent):
    """A Harbor agent that runs TTT-Discover PUCT search through Reef."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._client = ReefClient(SERVICE_URL, token=TOKEN, timeout_s=7200)

    @staticmethod
    def name() -> str:
        return "reef-tttd"

    def version(self) -> str | None:
        return None

    async def setup(self, environment: BaseEnvironment) -> None:
        """Create the scenario if it does not exist yet: the inference routes serve only a scenario that exists."""
        await asyncio.to_thread(self._client.post, "/reef/scenarios", SCENARIO, {"name": SCENARIO})

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        inference_path = "/v1/chat/completions"
        temperature = 1.0
        top_p = 1.0
        top_k = -1
        enable_thinking = ENABLE_THINKING
        exploration = 1.0
        invalid_reward = 0.0

        harness = ReefTTTDiscoverHarness(
            self._client,
            JudgeScorer(JUDGE_URL),
            instruction,
            scenario=SCENARIO,
            model=self.model_name,
            inference_path=inference_path,
            groups_per_step=GROUPS_PER_STEP,
            rollouts_per_group=ROLLOUTS_PER_GROUP,
            exploration=exploration,
            invalid_reward=invalid_reward,
            max_workers=MAX_WORKERS,
            request_builder=TTTDChatRequestBuilder(
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_thinking=enable_thinking,
            ),
        )
        identity = TTTDRunIdentity(
            scenario=SCENARIO,
            model=self.model_name,
            recipe=RECIPE,
            inference_path=inference_path,
            instruction_sha256=hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
            groups_per_step=GROUPS_PER_STEP,
            rollouts_per_group=ROLLOUTS_PER_GROUP,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            enable_thinking=enable_thinking,
            exploration=exploration,
            invalid_reward=invalid_reward,
        )
        controller = TTTDRunController(
            harness,
            ReefTrainingStatusClient(SERVICE_URL, token=TOKEN),
            TTTDRunStateStore(SEARCH_STATE_PATH, identity),
            emit=lambda event: self.logger.info("TTTD event: %s", event),
        )
        outcome = await asyncio.to_thread(controller.run, STEPS)

        best = harness.archive.best()
        program_code = _codeblock_body(best.solution)

        result = await environment.exec(
            f"cat > {SOLUTION_PATH} <<'REEF_TTTD_EOF'\n{program_code}\nREEF_TTTD_EOF",
        )
        if result.return_code != 0:
            raise RuntimeError(f"writing {SOLUTION_PATH} failed: {result.stderr}")

        valid_receipts = [r.agent_record_id for r in outcome.results if r.agent_record_id and r.solution]
        metadata = dict(context.metadata or {})
        metadata["reef"] = {
            "agent_record_ids": valid_receipts,
            "start_step": outcome.start_step,
            "next_step": outcome.next_step,
            "served_artifact_id": outcome.served_artifact_id,
        }
        context.metadata = metadata
