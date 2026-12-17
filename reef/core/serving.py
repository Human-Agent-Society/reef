"""Model routes and startup phases shared by inference, coordination and storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args
from urllib.parse import urlparse

from reef.protocol.base import require_text
from reef.protocol.message import MessageError

#: The phases of an artifact's startup, in their order (RFC #1283): ``prepare`` (the serving work waits, deploys the
#: engine, and converts or quantizes the weights), ``start`` (a machine and the weights) and ``load`` (GPU memory,
#: kernels, CUDA graphs and warm-up). ``reef.inference.startup`` reports them.
StartupPhase = Literal["prepare", "start", "load"]
#: The phases, in the order of a startup.
PHASES: tuple[StartupPhase, ...] = get_args(StartupPhase)


@dataclass(frozen=True)
class ServedArtifact:
    """The route of one artifact of a scenario: the address and name that answer requests for it.

    Values: ``artifact_id`` is a non-empty ID of an artifact of a scenario. ``url`` is an HTTP(S) base URL without
    credentials, query or fragment: the engine outside the Reef process. ``model_name`` is a non-empty name that the
    engine answers under. For an artifact with weights, the engine served that artifact's weights under ``model_name``
    when the runtime made the value. The value does not keep that binding for a request; an immutable revision or a
    receiver that pins requests does (``InferenceRuntime.served_artifact``). For an artifact of a scenario without a
    weight component, such as a record-only or harness scenario, ``model_name`` is the deployment's configured model:
    the value associates that model with the artifact and identifies no weights.

    Purpose: a runtime makes it for the weights that it serves (``InferenceRuntime.served_artifact`` and
    ``serve_artifact``), and the inference worker makes it for each artifact that a scenario without a weight
    component serves (``InferenceRuntime.endpoint_model_name``); inference writes it to ``served_models``, and
    inference replicas send requests with it.
    """

    artifact_id: str
    url: str
    model_name: str

    def __post_init__(self) -> None:
        require_text(self.artifact_id, "artifact_id")
        require_text(self.model_name, "model_name")
        parsed = urlparse(require_text(self.url, "url"))
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"url must be an HTTP(S) URL, not {self.url!r}")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("url must not carry credentials, a query or a fragment")
        object.__setattr__(self, "url", self.url.rstrip("/"))

    def to_json(self) -> dict[str, str]:
        """The value as a JSON object with the three fields."""
        return {"artifact_id": self.artifact_id, "url": self.url, "model_name": self.model_name}

    @classmethod
    def from_json(cls, value: object) -> ServedArtifact:
        """The value that ``to_json`` wrote; ``MessageError``, a ``ValueError``, for any other object."""
        if not isinstance(value, dict) or set(value) != {"artifact_id", "url", "model_name"}:
            raise MessageError("a served artifact is an object with artifact_id, url and model_name")
        try:
            return cls(value["artifact_id"], value["url"], value["model_name"])
        except ValueError as error:
            raise MessageError(f"a served artifact is not valid: {error}") from error
