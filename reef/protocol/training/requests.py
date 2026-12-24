"""The request available to a training component through its job data."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Self

from reef.protocol.base import JsonValue, MessageError
from reef.protocol.training.requirements import parse_requires

MAX_PARAMETERS_BYTES = 16384


@dataclass(frozen=True)
class TrainingRequest:
    """A change requested by a user, as seen by a learning method.

    The text describes the desired behavior. The session and artifact identify
    the run, requires constrains the change and parameters customize the job.
    An isolated job must name the artifact it starts from.
    """

    text: str
    session: str
    artifact_id: str
    id: str = ""
    # Out of the hash: the items are dicts, and the frozen contract is what the other fields carry.
    requires: tuple[Mapping[str, str], ...] = field(default=(), hash=False)
    _: KW_ONLY
    parameters: Mapping[str, Any] = field(default_factory=dict, hash=False)
    train_from: str | None = None
    isolated: bool = False

    def __post_init__(self) -> None:
        for key, text in (
            ("text", self.text),
            ("session", self.session),
            ("artifact_id", self.artifact_id),
            ("id", self.id),
        ):
            if not isinstance(text, str):
                raise MessageError(f"{key} must be a string")
        if not self.text.strip():
            raise MessageError("text must be a non-empty string")
        if len(self.text) > 4000:
            raise MessageError("text must not exceed 4000 characters")
        try:
            requires = parse_requires(self.requires)
        except ValueError as exc:
            raise MessageError(str(exc)) from exc
        object.__setattr__(self, "requires", tuple(requires))
        if not isinstance(self.parameters, Mapping) or not all(isinstance(key, str) for key in self.parameters):
            raise MessageError("parameters must be a JSON object")
        try:
            encoded = json.dumps(self.parameters, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise MessageError(f"parameters must be JSON: {exc}") from exc
        if len(encoded.encode()) > MAX_PARAMETERS_BYTES:
            raise MessageError(f"parameters must not exceed {MAX_PARAMETERS_BYTES} bytes of JSON")
        object.__setattr__(self, "parameters", json.loads(encoded))
        if self.train_from is not None and (not isinstance(self.train_from, str) or not self.train_from):
            raise MessageError("train_from must be a non-empty artifact ID")
        if not isinstance(self.isolated, bool):
            raise MessageError("isolated must be a boolean")
        if self.isolated and self.train_from is None:
            raise MessageError("isolated training requires train_from")

    @classmethod
    def from_json(cls, value: Mapping[str, Any], *, request_id: str = "") -> Self:
        """Read the learning fields. The caller supplies the request ID separately."""
        if "train_from" in value and value["train_from"] is None:
            raise MessageError("train_from must be a non-empty artifact ID")
        return cls(
            text=value.get("text", None),
            session=value.get("session", None),
            artifact_id=value.get("artifact_id", None),
            id=request_id,
            requires=value.get("requires", ()),
            parameters=value.get("parameters", {}),
            train_from=value.get("train_from"),
            isolated=value.get("isolated", False),
        )

    def to_json(self) -> dict[str, JsonValue]:
        """Encode the learning fields without the caller-supplied identifier."""
        return {
            "text": self.text,
            "session": self.session,
            "artifact_id": self.artifact_id,
            "requires": [dict(item) for item in self.requires],
            **({"parameters": dict(self.parameters)} if self.parameters else {}),
            **({"train_from": self.train_from} if self.train_from else {}),
            **({"isolated": True} if self.isolated else {}),
        }
