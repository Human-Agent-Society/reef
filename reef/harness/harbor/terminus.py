"""Terminus 2 whose run ends for the verifier when its context is full.

Harbor runs a task's verifier after the agent only when the agent finished, timed out or exited nonzero; any other
agent error skips it, so the rollout has no reward. :class:`ContextEndedTerminus2` ends the run instead when the agent
filled its context window, so the verifier scores the workspace as the agent left it. A Slime task job that names no
agent selects it by ``import_path`` (``reef.train.slime_backend.rollouts.TRAINING_AGENT``), and the generator's
``VerifiedTerminus2`` extends it. Only Harbor and the generator's Terminus module import it, so Reef never needs harbor
to load.
"""

from __future__ import annotations

from harbor.agents.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import ContextLengthExceededError
from harbor.models.agent.context import AgentContext

#: The agent context metadata key that names why a verified rollout ended early.
ROLLOUT_END_KEY = "reef_rollout_end"


class ContextEndedTerminus2(Terminus2):
    """Terminus 2 whose run ends, instead of failing, when its context is full.

    Such a run keeps its context metadata and adds ``ROLLOUT_END_KEY``: ``context_length_exceeded``. Every other
    error still fails the trial. With Harbor's summarization on (``enable_summarize``), Terminus 2 answers a full
    context itself, so only a configuration that turns it off ends the run here.
    """

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        try:
            await super().run(instruction, environment, context)
        except ContextLengthExceededError:
            self.end_for_verification(context, "context_length_exceeded")

    def end_for_verification(self, context: AgentContext, reason: str) -> None:
        """Record ``reason`` under ``ROLLOUT_END_KEY`` in ``context``'s metadata, keeping the other entries."""
        self.logger.warning("ending the rollout for verification: %s", reason)
        context.metadata = {**(context.metadata or {}), ROLLOUT_END_KEY: reason}
