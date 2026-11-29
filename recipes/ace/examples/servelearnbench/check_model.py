"""Check native streaming tools and Reef's method client before a benchmark run.

Only synthetic prompts are sent. This checks transport compatibility, not
benchmark performance or quality at the model's maximum context length.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from uuid import uuid4

from servelearnbench import llm

from reef.harness.tasks.model_binding import ModelBinding


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-url", required=True, help="Provider URL before /v1.")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    base_url = args.upstream_url.rstrip("/")
    api_key = os.environ.get("REEF_UPSTREAM_API_KEY") or None
    config = llm.ModelConfig(
        model=args.model,
        base_url=f"{base_url}/v1",
        api_key=api_key or "EMPTY",
        reasoning_effort=None,
        retries=1,
        stall_retries=0,
    )
    model = llm.LLM(config)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_probe_value",
                "description": "Read the value of a synthetic connectivity probe.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        }
    ]
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": "Call read_probe_value with key reef_probe exactly once, then reply with only its value.",
        }
    ]
    started = time.monotonic()
    llm.usage_reset()
    try:
        response = model.complete(messages, tools=tools)
        if response.finish_reason != "tool_calls" or len(response.tool_calls) != 1:
            raise RuntimeError("The endpoint did not return one native tool call")
        call = response.tool_calls[0]
        if call["name"] != "read_probe_value" or json.loads(call["arguments"]) != {"key": "reef_probe"}:
            raise RuntimeError("The endpoint returned the wrong probe tool or arguments")
        probe_value = uuid4().hex
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {"name": call["name"], "arguments": call["arguments"]},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call["id"], "content": probe_value},
            ]
        )
        response = model.complete(messages, tools=tools)
        if response.finish_reason != "stop" or response.tool_calls or response.content.strip() != probe_value:
            raise RuntimeError("The endpoint did not complete the native tool round trip")
        actor_usage = llm.agent_usage()
        if actor_usage["calls"] != 2 or actor_usage["input"] <= 0 or actor_usage["output"] <= 0:
            raise RuntimeError("Both streamed actor calls must report token usage")
    finally:
        model.client.close()

    binding = ModelBinding(base_url, args.model, api_key=api_key)
    reply = binding.chat([{"role": "user", "content": 'Return only this JSON object: {"ready":true}'}])
    if json.loads(reply) != {"ready": True}:
        raise RuntimeError("The method client did not receive the requested JSON object")
    print(
        json.dumps(
            {
                "model": args.model,
                "streaming_tool_round_trip": "passed",
                "method_client": "passed",
                "actor_max_tokens": config.max_tokens,
                "actor_usage": actor_usage,
                "method_usage": binding.last_usage(),
                "elapsed_seconds": time.monotonic() - started,
            }
        )
    )


if __name__ == "__main__":
    main()
