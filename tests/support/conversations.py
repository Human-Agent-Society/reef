"""Inferences of one agent conversation, whose requests resend the earlier turns (RFC #1054), and their record
items (``calls``)."""

from __future__ import annotations

from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.items import NewItem
from reef.storage.scenario.record_items import record_item


def turn(index: int, filler: str = "") -> dict[str, str]:
    """Turn ``index`` of the conversation: users have the even turns and the assistant the odd ones."""
    return {"role": ("user", "assistant")[index % 2], "content": f"turn {index} 海{filler}"}


def conversation(
    record_id: str,
    turns: int,
    *,
    scenario: str = "math",
    field: str = "messages",
    created_at: float = 123.0,
    filler: str = "",
    tools: tuple[str, ...] = ("read_file", "bash"),
) -> AgentRecord:
    """The inference whose request holds a system message and turns ``0 .. turns - 1`` in ``field``, and whose reply
    is turn ``turns``.

    Turn ``t`` has the same content in each call, so a call continues the call with one turn less. ``filler`` is
    appended to each message, to make the messages larger. ``tools`` names the function tools of the request.
    """
    messages = [{"role": "system", "content": "be brief" + filler}, *(turn(index, filler) for index in range(turns))]
    return AgentRecord.create(
        agent_record_id=record_id,
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={
            "model": "m",
            field: messages,
            # A response request names its function tools without the ``function`` wrapper.
            "tools": [
                (
                    {"type": "function", "name": name, "parameters": {}}
                    if field == "input"
                    else {"type": "function", "function": {"name": name, "parameters": {}}}
                )
                for name in tools
            ],
            "temperature": 0.5,
            "response": {"choices": [{"message": {**turn(turns, filler), "refusal": None}}]},
        },
        created_at=created_at,
    )


def calls(*turns: int) -> list[NewItem]:
    """The record items of calls of one conversation of the scenario ``coding``, with ``turns`` turns each."""
    return [record_item(conversation(f"call-{count}", count, scenario="coding")) for count in turns]
