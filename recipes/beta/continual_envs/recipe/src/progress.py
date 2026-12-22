"""What the script keeps from one round to the next: its progress, and who used a name first.

Reef takes at most 1 MiB for one value of the state. The progress can be larger, such as with a large pool of tasks, so
its JSON text is stored in pieces.
"""

import hashlib
import json
from typing import Any

from reef_client.recipe import ScriptState

#: The most characters of one piece. Reef counts the bytes of the piece as a JSON string: at most two for each
#: character of a text that is ASCII JSON, and two quotes. So this is the longest piece that always fits in 1 MiB.
PIECE_CHARACTERS = 512 * 1024 - 1


class ProgressStore:
    """The progress of the script in ``state``, whatever its size.

    The state value ``progress`` is ``{"copy": 0 | 1, "pieces": n}``. The JSON text of the progress is the values
    ``progress-<copy>-<0 ... n - 1>`` in order. ``save`` writes the pieces of the other copy first and ``progress``
    last. So a save that stops at any call leaves the progress of the save before it, and the next save writes over the
    pieces that it left.
    """

    def __init__(self, state: ScriptState) -> None:
        self.state = state
        self.head: dict[str, int] = state.get("progress", {"copy": 1, "pieces": 0})

    def load(self) -> dict[str, Any]:
        """The progress of the last ``save`` of the run, or an empty object before the first one."""
        copy, count = self.head["copy"], self.head["pieces"]
        text = "".join(self.state.get(f"progress-{copy}-{index}") for index in range(count))
        return json.loads(text or "{}")

    def save(self, progress: dict[str, Any]) -> None:
        text, copy = json.dumps(progress), 1 - self.head["copy"]
        pieces = [text[start : start + PIECE_CHARACTERS] for start in range(0, len(text), PIECE_CHARACTERS)]
        for index, piece in enumerate(pieces):
            self.state.set(f"progress-{copy}-{index}", piece)
        self.head = {"copy": copy, "pieces": len(pieces)}
        self.state.set("progress", self.head)

    def first_use(self, kind: str, name: str, user: str) -> bool:
        """Whether ``user`` is the first of the run to use ``name``, a name of ``kind``. Each name has a state value of its
        own that keeps its first user, so the run never forgets one. The same user gets the same answer again, as an
        attempt after a stop does."""
        key = f"{kind}-{hashlib.sha256(name.encode()).hexdigest()}"
        first = self.state.get(key)
        if first is None:
            self.state.set(key, user)
        return first in (None, user)
