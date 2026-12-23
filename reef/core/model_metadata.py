"""Model capabilities used when configuring a harness for a served model."""

from dataclasses import dataclass

from reef.core.config import folded_keys


@dataclass(frozen=True)
class ModelMetadata:
    """The context window in tokens and whether the endpoint accepts reasoning effort."""

    context_window: int
    reasoning: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.context_window, bool)
            or not isinstance(self.context_window, int)
            or self.context_window <= 0
        ):
            raise ValueError("model metadata context-window must be a positive integer")
        if not isinstance(self.reasoning, bool):
            raise ValueError("model metadata reasoning must be a boolean")

    @classmethod
    def from_config(cls, value: object) -> "ModelMetadata":
        """Read explicit capabilities, in the hyphen or the field spelling. Raise ``ValueError`` for a missing or
        misspelled field."""
        section = folded_keys(value, setting="model metadata", known=("context_window", "reasoning"))
        if len(section) != 2:
            raise ValueError("model metadata requires context-window and reasoning")
        return cls(context_window=section["context_window"], reasoning=section["reasoning"])
