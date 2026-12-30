"""Harbor Terminus 2 for artifact evaluations and training.

An artifact that requests dependencies selects Terminus2WithDeps. It stages executables for the session
and keeps the rest of Harbor's setup and run behavior.

Harbor runs a task's verifier after the agent only when the agent finished, timed out or exited nonzero; any other
agent error skips it, so the rollout has no reward. :class:`ContextEndedTerminus2` ends the run instead when the agent
filled its context window, so the verifier scores the workspace as the agent left it. A Slime task job that names no
agent selects it by ``import_path`` (``reef.train.slime_backend.rollouts.TRAINING_AGENT``), an evaluation with the option
``score_full_context`` does too (``reef.evaluation.service.harnesses.terminus_agent``).

:class:`VerifiedTerminus2` also ends the run when a send-keys to its tmux pane failed. Every other error still fails the
trial. A deployment selects it with ``import_path: reef.plugins.harbor_task:VerifiedTerminus2`` in place of
``name: terminus-2``. Only Harbor and that plugin module import this module, so Reef never needs harbor to load.
"""

from __future__ import annotations

from harbor.agents.terminus_2 import Terminus2
from harbor.agents.terminus_2.terminus_2 import Terminus2Options
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import ContextLengthExceededError
from harbor.models.agent.context import AgentContext

from reef.harness.harbor.deps import DEP_PATH, install_deps

#: The agent context metadata key that names why a verified rollout ended early.
ROLLOUT_END_KEY = "reef_rollout_end"


class Terminus2DependencyOptions(Terminus2Options):
    """Harbor's Terminus settings plus the distinct supported command names from an artifact.

    Harbor parses these options before Terminus2WithDeps starts its terminal.
    """

    deps: tuple[str, ...]


class Terminus2WithDeps(Terminus2):
    """Run an uploaded profile with dependencies in its terminal, without changing the verifier's PATH."""

    options_model = Terminus2DependencyOptions
    options: Terminus2DependencyOptions

    async def setup(self, environment: BaseEnvironment) -> None:
        await install_deps(environment, self.options.deps)
        await super().setup(environment)
        # Harbor starts a login shell, which can replace the PATH passed to tmux.
        if self._session is None:
            raise RuntimeError("Terminus did not start its terminal")
        await self._session.send_keys([DEP_PATH, "Enter"], block=True)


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


class VerifiedTerminus2(ContextEndedTerminus2):
    """Terminus 2 whose run ends, instead of failing, when its context is full or a send-keys to its pane fails."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        try:
            await super().run(instruction, environment, context)
        except RuntimeError as error:
            # Harbor raises a plain RuntimeError for any failed send-keys (TmuxSession._send_keys_error), such as
            # one to a tmux server that went away; its message is the only mark.
            message = str(error)
            if ": failed to send " not in message or " keys: command=" not in message:
                raise
            self.end_for_verification(context, "terminal_lost")


class ContextEndedTerminus2WithDeps(ContextEndedTerminus2, Terminus2WithDeps):
    """``Terminus2WithDeps`` whose run ends for the verifier when its context is full (``ContextEndedTerminus2``)."""
