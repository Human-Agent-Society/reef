"""What the script keeps from one round to the next: its progress, larger documents, and who used a name first.

Reef takes at most 1 MiB for one value of the state. The progress can be larger, such as with a large pool of tasks,
and so can the sessions of a run. So the JSON text of each document is stored in pieces.
"""

import hashlib
import json
from typing import Any

from reef_client.recipe import ScriptState

#: The most characters of one piece. Reef counts the bytes of the piece as a JSON string: at most two for each
#: character of a text that is ASCII JSON, and two quotes. So this is the longest piece that always fits in 1 MiB.
PIECE_CHARACTERS = 512 * 1024 - 1


class ProgressStore:
    """The progress of the script in ``state``, whatever its size, and the documents that it names.

    A document is a JSON value whose text is the state values ``<name>-<0 ... n - 1>`` in order. Whoever saves one keeps
    its number of pieces, ``n``.

    The state value ``progress`` is ``{"copy": 0 | 1, "pieces": n}``: the progress is the document
    ``progress-<copy>``. ``save`` writes the document of the other copy first and ``progress`` last. So a save that
    stops at any call leaves the progress of the save before it, and the next save writes over the pieces that it left.
    """

    def __init__(self, state: ScriptState) -> None:
        self.state = state
        self.head: dict[str, int] = state.get("progress", {"copy": 1, "pieces": 0})

    def load(self) -> dict[str, Any]:
        """The progress of the last ``save`` of the run, or an empty object before the first one."""
        if not self.head["pieces"]:
            return {}
        return self.load_document(f"progress-{self.head['copy']}", self.head["pieces"])

    def save(self, progress: dict[str, Any]) -> None:
        copy = 1 - self.head["copy"]
        self.head = {"copy": copy, "pieces": self.save_document(f"progress-{copy}", progress)}
        self.state.set("progress", self.head)

    def save_document(self, name: str, value: Any) -> int:
        """Write ``value`` as the document ``name``, and return the number of its pieces. The pieces of a longer document
        of this name go, such as one of a round that stopped before it kept their number: the last one first, so a stop
        in between leaves none that a later save does not find."""
        text = json.dumps(value)
        pieces = [text[start : start + PIECE_CHARACTERS] for start in range(0, len(text), PIECE_CHARACTERS)]
        for index, piece in enumerate(pieces):
            self.state.set(f"{name}-{index}", piece)
        end = len(pieces)
        while self.state.get(f"{name}-{end}") is not None:
            end += 1
        for index in reversed(range(len(pieces), end)):
            self.state.delete(f"{name}-{index}")
        return len(pieces)

    def load_document(self, name: str, pieces: int) -> Any:
        return json.loads("".join(self.state.get(f"{name}-{index}") for index in range(pieces)))

    def delete_document(self, name: str, pieces: int) -> None:
        """Remove the document ``name``. Pieces that are gone change nothing, so a stop repeats it safely."""
        for index in range(pieces):
            self.state.delete(f"{name}-{index}")

    def first_use(self, kind: str, name: str, user: str) -> bool:
        """Whether ``user`` is the first of the run to use ``name``, a name of ``kind``. Each name has a state value of its
        own that keeps its first user, so the run never forgets one. The same user gets the same answer again, as an
        attempt after a stop does."""
        key = f"{kind}-{hashlib.sha256(name.encode()).hexdigest()}"
        first = self.state.get(key)
        if first is None:
            self.state.set(key, user)
        return first in (None, user)
