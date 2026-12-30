"""The harness backend's algorithm state, the part of a commit record the backend owns.

The tree itself is not here: it is the git snapshot the commit recorded, and
the trees a job tried are in the scenario's history. The state keeps what
crosses jobs and must commit with them: the method's own files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class HarnessState:
    """The harness backend's state after one job.

    Values: ``method_files`` maps each relative path of the method's ``state/``
    directory to its text.
    Purpose: ``HarnessBackend`` reads it from the committed algorithm state
    with ``from_json`` and returns ``to_json`` of the next one in each
    ``TrainingCommit``.
    """

    method_files: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(not isinstance(text, str) for text in self.method_files.values()):
            raise ValueError("HarnessState.method_files must map paths to text")
        object.__setattr__(self, "method_files", MappingProxyType(dict(self.method_files)))

    def to_json(self) -> dict[str, Any]:
        """The commit record's form of this state; ``from_json`` reads it back as an equal value."""
        return {"method_files": dict(self.method_files)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> HarnessState:
        """The state a commit record holds. A record without ``method_files`` gives the initial state, and any other key
        of the record is ignored."""
        return cls({str(path): str(text) for path, text in dict(value.get("method_files", {})).items()})


__all__ = ["HarnessState"]
