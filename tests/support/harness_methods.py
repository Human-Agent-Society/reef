"""Shared pieces of the harness method tests: ``QueueChat``, a model that answers canned replies, which the ACE and
ReasoningBank tests give to their method, and ``served_runtime``, the runtime of the model that a scenario serves."""

from __future__ import annotations

from reef.harness.runs.model_binding import ModelBinding
from reef.inference.http import InferenceProxyRuntime


class QueueChat(ModelBinding):
    """A method's model: it answers the canned replies in order and keeps every prompt it was asked."""

    def __init__(self, *replies: str) -> None:
        super().__init__(base_url="http://127.0.0.1:9", model="proposer", api_key="dummy")
        object.__setattr__(self, "replies", list(replies))
        object.__setattr__(self, "prompts", [])

    def chat(self, messages, **params):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0)


def served_runtime(api: str = "openai") -> InferenceProxyRuntime:
    return InferenceProxyRuntime(model_path="served-model", base_url="http://127.0.0.1:9", api_key="dummy", api=api)


__all__ = ["QueueChat", "served_runtime"]
