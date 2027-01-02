"""Sessions, labs, chats and samples for tests of Slime's Harbor rollouts."""

from __future__ import annotations

import asyncio
import json
import math
import urllib.error
import urllib.request
from enum import Enum
from pathlib import Path
from typing import Any

from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.train.slime_backend.engine_chat import EngineChat
from reef.train.slime_backend.parameters import SlimeHarborSettings
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    RolloutFields,
    SampleFields,
    SlimeSample,
    TaskJobSource,
    TaskRolloutResult,
)
from reef.train.slime_backend.rollouts import (
    HarborRolloutSession,
)

DISTRIBUTION = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}


class Chat(EngineChat):
    """An engine chat whose template renders ``len(messages)`` prompt tokens per message, with a fixed answer."""

    def __init__(
        self,
        answer: tuple[int, Any],
        *,
        topk_logprobs: int = 0,
        max_response_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ):
        super().__init__(
            "http://router:3000",
            model_path="/models/m",
            timeout_s=10.0,
            runtime_load_id="slime:job",
            distribution=DISTRIBUTION,
            max_response_tokens=max_response_tokens,
            max_context_tokens=max_context_tokens,
            topk_logprobs=topk_logprobs,
        )
        self.reply = answer
        self.bodies: list[Any] = []

    def render(self, messages, template_kwargs):
        # A later call's prompt extends the earlier prompt and response: 1, 2, 3, 7, 8, then 9 for the new message.
        return [1, 2, 3] if len(messages) == 1 else [1, 2, 3, 7, 8, 9]

    def generate(self, body, *, routing_key=None):
        self.bodies.append(body)
        return self.reply


GENERATED: dict[str, Any] = {
    "text": "done",
    "meta_info": {
        "output_token_logprobs": [[-0.1, 7, None], [-0.2, 8, None]],
        "finish_reason": {"type": "stop"},
        "weight_version": "3",
    },
}
LIMITED = {**GENERATED, "meta_info": {**GENERATED["meta_info"], "finish_reason": {"type": "length"}}}
ROLES = {"system": 1, "user": 2, "assistant": 3}


class CharacterTokenizer:
    """A chat template of one token per character, for ``EngineChat.render``.

    Each message is its role's token (``ROLES``) and the code point of each character. A generation prompt adds the
    assistant's token, and with ``enable_thinking`` False an empty think block of two tokens (4, 4) after it. A
    prefill (``continue_final_message``) adds nothing after its last message.
    """

    def apply_chat_template(
        self, messages, *, tokenize, return_dict, add_generation_prompt, continue_final_message, enable_thinking=True
    ) -> list[int]:
        tokens = [token for message in messages for token in (ROLES[message["role"]], *map(ord, message["content"]))]
        if add_generation_prompt:
            tokens += [ROLES["assistant"]] if enable_thinking else [ROLES["assistant"], 4, 4]
        return tokens


class CharacterChat(EngineChat):
    """An engine chat over ``CharacterTokenizer`` whose engines answer ``reply``, cut to the call's response limit.

    A cut reply finishes with ``length``, a whole one with ``stop``. ``bodies`` keeps each request that reached the
    engines, in order.
    """

    def __init__(self, reply: str, *, max_context_tokens: int | None) -> None:
        super().__init__(
            "http://router:3000",
            model_path="/models/m",
            timeout_s=10.0,
            runtime_load_id="slime:job",
            distribution=DISTRIBUTION,
            max_context_tokens=max_context_tokens,
        )
        self.tokenizer = CharacterTokenizer()
        self.reply = reply
        self.bodies: list[dict[str, Any]] = []

    def generate(self, body, *, routing_key=None):
        self.bodies.append(body)
        text = self.reply[: body["sampling_params"]["max_new_tokens"]]
        pairs = [[-0.1, ord(character), None] for character in text]
        finish = "stop" if text == self.reply else "length"
        return 200, {"text": text, "meta_info": {"output_token_logprobs": pairs, "finish_reason": {"type": finish}}}


def post(agent: dict[str, Any], messages: list[dict[str, str]], **options: Any) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{agent['kwargs']['api_base']}/chat/completions",
        data=json.dumps({"model": "m", "messages": messages, "temperature": 0.7, **options}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


class AgentLab(TaskLab):
    """A Harbor lab fixture with a finite numeric verifier score, including zero, or None for no score.

    The model call count is a nonnegative integer. The run and build errors are strings, empty on success.
    A run with an error returns that message and empty rewards before calling the model.
    Otherwise it makes the configured number of calls and returns the score under ``reward``, or empty rewards
    when the score is None. An environment build records the task name and returns its configured error text.
    """

    def __init__(self, *, reward: float | None = 1.0, error: str = "", turns: int = 1, build_error: str = "") -> None:
        if reward is not None and (
            isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward)
        ):
            raise ValueError("the verifier reward must be a finite number or None")
        if type(turns) is not int or turns < 0:
            raise ValueError("the number of model calls must be a nonnegative integer")
        if not isinstance(error, str) or not isinstance(build_error, str):
            raise TypeError("the run and build errors must be strings")
        self.reward = reward
        self.error = error
        self.turns = turns
        self.build_error = build_error
        self.builds: list[str] = []
        self.runs = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.runs += 1
        if self.error:
            return RolloutRow(rewards={}, error=self.error)
        messages = [{"role": "user", "content": "first"}]
        for _ in range(self.turns):
            answer = post(agent, messages)
            messages += [answer["choices"][0]["message"], {"role": "user", "content": "next"}]
        return RolloutRow(rewards={"reward": self.reward} if self.reward is not None else {})

    async def build_environment(self, task_path, *, overrides) -> str:
        self.builds.append(task_path.name)
        return self.build_error


def source_of(tmp_path: Path, **harbor: Any) -> TaskJobSource:
    task = tmp_path / "tasks" / "add"
    task.mkdir(parents=True, exist_ok=True)
    (task / "task.toml").write_text('version = "1.0"\n')
    directory = tmp_path / "job"
    directory.mkdir(exist_ok=True)
    return TaskJobSource("job", "token", (("add", str(task)),), SlimeHarborSettings(**harbor), str(directory), 10.0, 0)


def run_one(session: HarborRolloutSession, source: TaskJobSource, group_index: int = 0) -> SampleFields:
    """The one row of a rollout of the source's task."""
    (row,) = run_rows(session, source, group_index).rows
    return row


def run_rows(session: HarborRolloutSession, source: TaskJobSource, group_index: int = 0) -> RolloutFields:
    ((name, path),) = source.tasks
    return asyncio.run(session.run(name, Path(path), group_index))


class FakeSample(SlimeSample):
    """A Slime sample as the data source makes it, before its rollout."""

    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"

    def __init__(self, *, index: int = 5, group_index: int = 2, metadata: dict[str, Any] | None = None) -> None:
        self.index = index
        self.group_index = group_index
        self.metadata = metadata or {}
        self.status = FakeSample.Status.PENDING
        self.rollout_topk_token_ids: list[list[int]] | None = None
        self.rollout_topk_log_probs: list[list[float]] | None = None
        self.remove_sample = False


class ForkChat(Chat):
    def render(self, messages, template_kwargs):
        return [1, 2, 3] if len(messages) == 1 else [40, 41, 42]


class Args(SlimeArguments):
    """Build the Slime options that task admission reads.

    The defaults describe a valid task job. ``global_batch_size`` counts trials per optimizer step.
    A valid size is a positive integer that divides ``rollout_batch_size * n_samples_per_prompt``.
    ``overrides`` replaces defaults without validation so rejection tests can construct invalid options.
    """

    def __init__(self, **overrides: Any) -> None:
        values = {
            "loss_family": "slime",
            "advantage_estimator": "grpo",
            "rewards_normalization": True,
            "n_samples_per_prompt": 2,
            "rollout_batch_size": 4,
            "global_batch_size": 4,
            "over_sampling_batch_size": 4,
            "group_rm": False,
            "reward_key": None,
            "custom_generate_function_path": None,
            "data_source_path": "reef.train.slime_backend.dataset_source.ReefDatasetSource",
            "rollout_function_path": "slime.rollout.sglang_rollout.generate_rollout",
            "partial_rollout": False,
            "colocate": False,
            "offload_rollout": False,
            "dynamic_sampling_filter_path": None,
            "rollout_top_p": 1.0,
            "use_rollout_routing_replay": False,
            "log_passrate": False,
            "use_score_centering": False,
            "score_centering_top_k": 2,
        }
        super().__init__(**{**values, **overrides})


def result(group_index: int, *, assembled: bool = True) -> TaskRolloutResult:
    return TaskRolloutResult("t", "add", group_index, 1.0, assembled, "" if assembled else "failed")


def assembled(reward: float) -> SampleFields:
    return SampleFields((1, 2, 7, 3, 8), 3, (1, 0, 1), (-0.1, 0.0, -0.2), reward, "completed", False)
