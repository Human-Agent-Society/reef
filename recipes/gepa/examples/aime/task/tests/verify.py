"""Score 1 when the last ``### <answer>`` of the agent's last reply is the integer that the task expects, else 0.

GEPA's AIME quickstart scores a reply that contains the text of the expected answer. The train and the validation split
write some answers with leading zeros, such as ``033``. So that rule refuses a correct ``### 33`` and accepts
``### 0335``. This verifier compares the integers instead.

The reply comes from the ATIF trajectory that Reef's harness agents leave in ``/logs/agent``. A run that left none
scores 0, and so does one whose command failed or did not end: Reef leaves the exit code of each command that ended in
``command.json`` beside the trajectory.
"""

import json
import re
import string
from pathlib import Path

#: The first word after an answer marker, on the marker's line and up to the next ``#``. A marker with nothing after it
#: gives no answer. The lookbehind tries each run of ``#`` once, so a reply of many ``#`` stays fast.
ANSWER = re.compile(r"(?<!#)#{3,}[^\S\r\n]*([^\s#]+)")


def last_reply(logs: Path) -> str:
    """The text of the agent's last step that has one, in the last document of the trajectory."""
    path = logs / "trajectory.json"
    replies = []
    while path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
        for step in document["steps"]:
            message = step.get("message") or ""
            if isinstance(message, list):
                message = "\n".join(part["text"] for part in message if part.get("type") == "text")
            if step.get("source") == "agent" and message.strip():
                replies.append(message)
        following = document.get("continued_trajectory_ref")
        if not following:
            break
        path = logs / following
    return replies[-1] if replies else ""


def integer_answer(text: str) -> str | None:
    """The integer after the last answer marker of ``text``, without leading zeros. None when ``text`` has no marker with
    an answer, or when the word after the last one is no integer. Punctuation after the integer does not count."""
    answers = ANSWER.findall(text)
    word = answers[-1].rstrip(string.punctuation) if answers else ""
    return (word.lstrip("0") or "0") if word.isdecimal() else None


def reward_of(logs: Path, answer: str) -> int:
    """1 for a command that ended without an error and whose last reply gives the integer of ``answer``, else 0.
    ``answer`` is ``### <integer>``, as ``tasks.py`` writes it; ``ValueError`` when it has no integer."""
    expected = integer_answer(answer)
    if expected is None:
        raise ValueError(f"the expected answer {answer!r} is no integer after ###")
    command = logs / "command.json"
    if not command.is_file() or json.loads(command.read_text(encoding="utf-8"))["exit_code"] != 0:
        return 0
    return int(integer_answer(last_reply(logs)) == expected)


if __name__ == "__main__":
    answer = Path(__file__).with_name("answer.txt").read_text(encoding="utf-8")
    reward = reward_of(Path("/logs/agent"), answer)
    Path("/logs/verifier/reward.txt").write_text(f"{reward}\n", encoding="utf-8")
