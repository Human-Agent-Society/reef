"""Harbor ``BaseAgent`` subclass for TTT-Discover.

This module depends on the external ``harbor`` package and is only imported
when Harbor/reef-eval loads the agent at runtime. The remaining harness modules
have no Harbor dependency and can be imported standalone (e.g. in tests).
"""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import math
import os
import urllib.error
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from reef_client import ReefClient

from .agent import ReefTTTDiscoverHarness
from .config import RunConfig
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
RUN_CONFIG = RunConfig.load(Path(__file__).resolve().parents[1] / os.environ.get("TTTD_STACK", "serve.yaml"))
GROUPS_PER_STEP = RUN_CONFIG.groups_per_step
ROLLOUTS_PER_GROUP = RUN_CONFIG.rollouts_per_group
MAX_WORKERS = 256 if TASK.startswith("circle_packing") else 512  # packing needs the headroom
FINAL_RESUBMIT_ATTEMPTS = 3
FINAL_RESUBMIT_BACKOFF_S = 1.0
FINAL_RESUBMIT_MAX_RETRY_DELAY_S = 60.0
RETRYABLE_JUDGE_STATUSES = frozenset({500, 502, 503, 504})


def retry_delay_for_http_error(exc: urllib.error.HTTPError, attempt: int) -> float | None:
    """Return the delay before retrying a transient judge HTTP error, or ``None`` if non-retryable."""
    if exc.code in RETRYABLE_JUDGE_STATUSES:
        return FINAL_RESUBMIT_BACKOFF_S * (2 ** (attempt - 1))
    if exc.code == 429:
        try:
            body = json.loads(exc.read())
        except (OSError, ValueError):
            return None
        retry_after = body.get("retry_after_sec") if isinstance(body, dict) else None
        if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool) and math.isfinite(retry_after):
            return min(max(float(retry_after), 0.0), FINAL_RESUBMIT_MAX_RETRY_DELAY_S)
    return None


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
        enable_thinking = RUN_CONFIG.enable_thinking
        exploration = 1.0
        invalid_reward = 0.0

        scorer = JudgeScorer(JUDGE_URL)
        harness = ReefTTTDiscoverHarness(
            self._client,
            scorer,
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
                max_new_tokens=RUN_CONFIG.max_new_tokens,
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
            max_new_tokens=RUN_CONFIG.max_new_tokens,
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
        outcome = await asyncio.to_thread(controller.run, RUN_CONFIG.steps)

        best = harness.archive.best()
        program_code = _codeblock_body(best.solution)

        result = await environment.exec(
            f"cat > {SOLUTION_PATH} <<'REEF_TTTD_EOF'\n{program_code}\nREEF_TTTD_EOF",
        )
        if result.return_code != 0:
            raise RuntimeError(f"writing {SOLUTION_PATH} failed: {result.stderr}")

        # A resumed trial starts with a fresh judge whose in-memory log lacks earlier steps' submissions.
        if outcome.start_step > 0 and not any(
            rollout.solution == best.solution and rollout.search_value is not None for rollout in outcome.results
        ):
            for attempt in range(1, FINAL_RESUBMIT_ATTEMPTS + 1):
                try:
                    await asyncio.to_thread(scorer, best.solution)
                    break
                except urllib.error.HTTPError as exc:
                    delay = retry_delay_for_http_error(exc, attempt)
                    exc.close()
                    if delay is None or attempt == FINAL_RESUBMIT_ATTEMPTS:
                        raise
                    self.logger.warning(
                        "Final resubmission to judge returned HTTP %s (attempt %s/%s); retrying in %.1fs",
                        exc.code,
                        attempt,
                        FINAL_RESUBMIT_ATTEMPTS,
                        delay,
                    )
                    await asyncio.sleep(delay)
                except (http.client.HTTPException, OSError, json.JSONDecodeError) as exc:
                    if attempt == FINAL_RESUBMIT_ATTEMPTS:
                        raise
                    delay = FINAL_RESUBMIT_BACKOFF_S * (2 ** (attempt - 1))
                    self.logger.warning(
                        "Final resubmission to judge failed transiently (%s, attempt %s/%s); retrying in %.1fs",
                        exc,
                        attempt,
                        FINAL_RESUBMIT_ATTEMPTS,
                        delay,
                    )
                    await asyncio.sleep(delay)
                except ValueError as exc:
                    # JudgeScorer does not distinguish a timeout from a permanent rejection, so retry within the
                    # attempt limit and only swallow a final rejection when this trial has an accepted rollout.
                    if attempt < FINAL_RESUBMIT_ATTEMPTS:
                        delay = FINAL_RESUBMIT_BACKOFF_S * (2 ** (attempt - 1))
                        self.logger.warning(
                            "Final resubmission of archived best solution was rejected by the judge "
                            "(%s, attempt %s/%s); retrying in %.1fs",
                            exc,
                            attempt,
                            FINAL_RESUBMIT_ATTEMPTS,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    if any(rollout.search_value is not None for rollout in outcome.results):
                        self.logger.warning(
                            "Final resubmission of archived best solution was rejected by the judge; "
                            "preserving existing judge result: %s",
                            exc,
                        )
                        break
                    raise

        valid_receipts = [r.agent_record_id for r in outcome.results if r.agent_record_id and r.solution]
        metadata = dict(context.metadata or {})
        metadata["reef"] = {
            "agent_record_ids": valid_receipts,
            "start_step": outcome.start_step,
            "next_step": outcome.next_step,
            "served_artifact_id": outcome.served_artifact_id,
        }
        context.metadata = metadata
