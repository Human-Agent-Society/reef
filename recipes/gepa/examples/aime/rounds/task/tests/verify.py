"""Score 1 when the agent's last reply contains the answer, else 0, as GEPA's AIME quickstart does.

The reply comes from the ATIF trajectory that Reef's harness agents leave in ``/logs/agent``. A run that left none
scores 0.
"""

import json
from pathlib import Path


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


if __name__ == "__main__":
    answer = Path(__file__).with_name("answer.txt").read_text(encoding="utf-8")
    reward = 1 if answer in last_reply(Path("/logs/agent")) else 0
    Path("/logs/verifier/reward.txt").write_text(f"{reward}\n", encoding="utf-8")
