"""Stop the script of a round right after a call, as a container that is killed does.

A run can stop after several calls in turn: the attempt after a stop goes on, and the next stop waits for its own call. So
one run covers many places where a script can stop, and takes no longer than a run with one stop. Reef gives a round three
attempts, so the last one never stops: a stop then comes at such a call of the next round. An evaluation that a stopped attempt started
ends before the next attempt, which then goes on in the same round.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from reef.control.recipe.rounds.loop import MAX_ATTEMPTS

#: Runs the script ``argv[1]``. It counts down in the file ``argv[5]`` the calls ``argv[2]`` of a round route that starts
#: with ``argv[3]`` and whose ``key`` starts with ``argv[4]``, over the attempts of a run: the script stops with an error
#: right after the call that brings the number to 0. ``argv[6]`` is the lowest number that this attempt may bring it to.
STOPPED_SCRIPT = """\
import runpy, sys
from pathlib import Path
from reef_client.recipe import Reef

script, method, prefix, key, counter, lowest = *sys.argv[1:5], Path(sys.argv[5]), int(sys.argv[6])
send = Reef.request

def request(self, called, path, body=None):
    answer = send(self, called, path, body)
    if called == method and path.startswith(prefix) and str((body or {}).get("key", "")).startswith(key):
        left = max(int(counter.read_text()) - 1, lowest)
        counter.write_text(str(left))
        if left == 0:
            raise SystemExit("stopped after " + path)
    return answer

Reef.request = request
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
"""


@dataclass(frozen=True)
class Stop:
    """The end of an attempt right after a call: the call number ``count``, from the stop before on, of ``method`` on a
    round route that starts with ``prefix``, with a ``key`` in its body that starts with ``key``."""

    method: str
    prefix: str
    count: int = 1
    key: str = ""


class ScriptStops:
    """The stops of the scripts of one run. ``count`` is the number of the attempts that stopped, and ``waiting`` holds
    the stops to come. ``directory`` gets the number of the calls that are left before the next one."""

    def __init__(self, directory: Path) -> None:
        self.counter = directory / "calls-left"
        self.count = 0
        self.waiting: list[Stop] = []

    def add(self, *stops: Stop) -> None:
        """Stop after ``stops`` too, in turn."""
        is_first = not self.waiting
        self.waiting += stops
        if is_first:
            self.start_count()

    def start_count(self) -> None:
        if self.waiting:
            self.counter.write_text(str(self.waiting[0].count))

    def arguments(self, script: Path, attempt: int) -> list[str]:
        """What ``python`` gets to run ``script``, up to the next stop or, in the last ``attempt`` of a round, to its
        end."""
        if not self.waiting:
            return [str(script)]
        stop, lowest = self.waiting[0], str(int(attempt == MAX_ATTEMPTS))
        return ["-c", STOPPED_SCRIPT, str(script), stop.method, stop.prefix, stop.key, str(self.counter), lowest]

    def took(self, finished: subprocess.CompletedProcess[str]) -> bool:
        """Whether the script of ``finished`` stopped, also at a stop of a service that a test runs. Then the next stop
        waits."""
        if "stopped after" not in finished.stderr:
            return False
        self.count += 1
        if self.waiting and self.counter.read_text() == "0":
            self.waiting.pop(0)
            self.start_count()
        return True
