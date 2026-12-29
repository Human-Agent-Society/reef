"""Which rollouts of this example the recipe trains: those whose reply ended as the model chose."""

#: The finish reasons of a chat completion with which a reply does not train: its token limit, an abort of the engine,
#: a filter, an error. The recipe leaves such a rollout out (``recipe/src/replies.py``).
UNTRAINED_FINISH_REASONS = frozenset({"length", "abort", "content_filter", "error"})


def reply_trains(response: dict) -> bool:
    """Whether the recipe trains the reply of ``response``, a chat completion with one choice."""
    return response["choices"][0].get("finish_reason") not in UNTRAINED_FINISH_REASONS
