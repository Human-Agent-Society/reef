"""A Harbor agent that makes short calls, or long ones for the task "slow", and writes its last reply."""

import asyncio
import json
import urllib.request

from harbor.agents.base import BaseAgent

STORY = "Write a very long and detailed story about a lighthouse keeper. Use at least 3000 words."


class OverlapAgent(BaseAgent):
    def __init__(self, *args, base_url, slow_calls=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_url, self.slow_calls = base_url, slow_calls

    @staticmethod
    def name():
        return "overlap"

    def version(self):
        return "1"

    async def setup(self, environment):
        return None

    async def run(self, instruction, environment, context):
        is_slow = instruction.startswith("SLOW")
        messages = []
        for index in range(self.slow_calls if is_slow else 2):
            text = STORY if is_slow else (instruction if not index else "Now add 1 to your answer.")
            messages.append({"role": "user", "content": text if not (is_slow and index) else "Continue the story at length."})
            body = {"model": "m", "messages": messages, "max_tokens": 1500 if is_slow else 48}
            answer = await asyncio.to_thread(self.call, body)
            messages.append({"role": "assistant", "content": answer})
        path = self.logs_dir / "answer.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(answer)
        await environment.upload_file(path, "/workspace/answer.txt")

    def call(self, body):
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
            {"content-type": "application/json", "authorization": "Bearer x"},
        )
        with urllib.request.urlopen(request, timeout=600) as reply:
            return json.load(reply)["choices"][0]["message"]["content"]
