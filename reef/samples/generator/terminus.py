"""Terminus 2 for the generator's rollouts: a rollout the agent itself ends badly is still verified.

Harbor runs a task's verifier after the agent only when the agent finished, timed out or exited nonzero; any
other agent error skips it, so the rollout has no reward and the rollout runner files no report.
:class:`VerifiedTerminus2` ends the run instead on two such errors, so the verifier scores the workspace as the
agent left it: the agent filled its context window (``reef.harness.harbor.terminus.ContextEndedTerminus2``), or a
send-keys to its tmux pane failed. Every other error still fails the trial.

A deployment selects it with ``import_path: reef.samples.generator.terminus:VerifiedTerminus2`` in place of
``name: terminus-2``. Nothing else in Reef imports this module, so Reef never needs harbor to load.
"""

from __future__ import annotations

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from reef.harness.harbor.terminus import ROLLOUT_END_KEY, ContextEndedTerminus2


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


__all__ = ["ROLLOUT_END_KEY", "VerifiedTerminus2"]
