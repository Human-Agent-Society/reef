"""The PRM judge of the OpenClaw-RL recipe: its prompts, its vote rules, and one call of its SGLang server.

The prompts, the parsers and the vote rules are those of the method's reference servers (``openclaw_api_server.py``
and ``openclaw_opd_api_server.py``), as ``recipes/openclawrl/prm.py`` ports them; this file copies them, because a
recipe directory runs with its own files and ``reef-client`` only. Each request to the PRM's ``/generate`` has the
body that ``recipes/openclawrl/prm.py`` sends, byte for byte.

A failed or timed-out generation is a failed vote, which the same tie rules count: a PRM that fails gives the score
0 and no hint, and the turn does not train.
"""

from __future__ import annotations

import collections
import copy
import http.client
import json
import re
import urllib.request
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

BOXED = re.compile(r"\\boxed\{([-+]?\d)\}")
HINT = re.compile(r"\[HINT_START\](.*?)\[HINT_END\]", re.DOTALL)

HINT_JUDGE_SYSTEM_PROMPT = (
    "You are a process reward model used for hindsight hint extraction.\n"
    "You are given:\n"
    "1) The assistant response at turn t.\n"
    "2) The next state at turn t+1, along with its **role**.\n\n"
    "## Understanding the next state's role\n"
    "- role='user': A reply from the user (follow-up, correction, new request, etc.).\n"
    "- role='tool': The return value of a tool the assistant invoked. "
    "This content was NOT available before the assistant's action — "
    "it exists BECAUSE the assistant called the tool. "
    "A successful, non-error tool output generally means the assistant's "
    "action was appropriate; do NOT treat it as information the assistant "
    "should have already known.\n\n"
    "Your goal is to decide whether the next state reveals useful hindsight information\n"
    "that could have helped improve the assistant response at turn t.\n\n"
    "Output format rules (strict):\n"
    "- You MUST include exactly one final decision token: \\boxed{1} or \\boxed{-1}.\n"
    "- If and only if decision is \\boxed{1}, provide a concise, information-dense hint in 1-3 sentences,\n"
    "  wrapped between [HINT_START] and [HINT_END].\n"
    "- If decision is \\boxed{-1}, do not provide a hint block.\n"
    "- Hint must be concrete and actionable for improving the previous response."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a process reward model (PRM) evaluating an AI assistant.\n"
    "You will see the assistant's output and the subsequent next state.\n"
    "Your task: decide whether the assistant's output **successfully fulfilled** the user's intent "
    "at that step, using the next state as evidence.\n\n"
    "## Understanding the next state's role\n"
    "- role='user': A reply from the user.\n"
    "- role='tool': The return value of a tool the assistant invoked. "
    "This content was NOT available before the assistant's action — "
    "it exists BECAUSE the assistant called the tool. "
    "A successful, non-error tool output means the assistant's action worked correctly "
    "and should be scored positively.\n\n"
    "## Scoring rules\n"
    "- \\boxed{1} (good): The next state shows the task progressed as expected — "
    "e.g. the user moves on, says thanks, the environment confirms success, "
    "or a tool returns a successful, non-error result.\n"
    "- \\boxed{-1} (bad): The next state signals the assistant's output was wrong, "
    "incomplete, or unwanted. **Key negative signals include:**\n"
    "  * The user asks the assistant to **redo, retry, or repeat** the same action "
    '("do it again", "try again", "one more time").\n'
    "  * The user requests a **correction or modification** to what the assistant just did "
    '("change X to Y", "no, I meant …", "not that, …", "please fix …").\n'
    "  * The user **rephrases or restates** the same request, implying the assistant "
    "did not understand or execute it correctly.\n"
    "  * The environment returns an **error, failure, or unexpected result** caused "
    "by the assistant's action.\n"
    "- \\boxed{0} (neutral): The next state is ambiguous — e.g. the user gives an "
    "unrelated follow-up that neither confirms nor denies success, or there is "
    "insufficient information to judge.\n\n"
    "## Important\n"
    "A change request IS negative feedback — it means the previous output did not "
    "meet the user's need. Do NOT treat it as a neutral new instruction.\n\n"
    "Think step-by-step, then give your final score inside \\boxed{}."
)


def build_prm_judge_messages(
    response_text: str,
    next_state_text: str,
    next_state_role: str = "user",
) -> list[dict[str, str]]:
    """The reference's judge prompt, verbatim."""
    user = (
        f"## Assistant output\n{response_text}\n\n"
        f"## Next state [role: {next_state_role}]\n{next_state_text}\n\n"
        "First, classify the next state: is it (a) positive progression, "
        "(b) a correction / redo / change request, or (c) ambiguous? "
        "Then assign \\boxed{1}, \\boxed{-1}, or \\boxed{0}."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_hint_judge_messages(
    response_text: str,
    next_state_text: str,
    next_state_role: str = "user",
) -> list[dict[str, str]]:
    """The reference's hindsight hint-extraction prompt, verbatim."""
    user = (
        f"## Assistant response (turn t)\n{response_text}\n\n"
        f"## Next state (turn t+1) [role: {next_state_role}]\n{next_state_text}\n\n"
        "Now output your decision and (if positive) the hint in the required format."
    )
    return [
        {"role": "system", "content": HINT_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_prm_score(text: str) -> int | None:
    """The last \\boxed{1}, \\boxed{-1} or \\boxed{0} of a judge's answer, or None."""
    matches = BOXED.findall(text)
    if not matches:
        return None
    value = int(matches[-1])
    return value if value in (1, -1, 0) else None


def parse_hint_judgment(text: str) -> tuple[int | None, str]:
    """The decision, \\boxed{1} or \\boxed{-1} (else None), and the last hint of a hint judge's answer."""
    boxed = BOXED.findall(text)
    score = int(boxed[-1]) if boxed else None
    if score not in (1, -1):
        score = None
    hints = HINT.findall(text)
    return score, hints[-1].strip() if hints else ""


def majority_vote(scores: list[int | None]) -> float:
    """The reference's vote rule: the most frequent valid vote; a tie for the most, or no valid vote, is 0.0."""
    valid = [score for score in scores if score is not None]
    if not valid:
        return 0.0
    counter = collections.Counter(valid)
    top = counter.most_common(1)[0]
    if list(counter.values()).count(top[1]) > 1:
        return 0.0
    return float(top[0])


def collect_hint_candidates(votes: list[dict[str, Any]], max_cand: int = 3) -> list[str]:
    """The reference's hint rule: every accepted hint of more than 10 characters, without repeats, shortest first,
    at most ``max_cand``."""
    hints: list[str] = []
    for vote in votes:
        if vote.get("score") == 1 and isinstance(vote.get("hint"), str):
            hint = vote["hint"].strip()
            if len(hint) > 10 and hint not in hints:
                hints.append(hint)
    hints.sort(key=len)
    return hints[:max_cand]


def append_hint_to_messages(messages: list[dict], hint: str) -> list[dict]:
    """The reference's hint injection: the hint after the text of the last user message."""
    cloned = copy.deepcopy(messages)
    if not cloned:
        return [{"role": "user", "content": f"[user's hint / instruction]\n{hint}"}]
    target_idx = None
    for index in range(len(cloned) - 1, -1, -1):
        if cloned[index].get("role") == "user":
            target_idx = index
            break
    if target_idx is None:
        target_idx = len(cloned) - 1
    content = cloned[target_idx].get("content") or ""
    cloned[target_idx]["content"] = (content + f"\n\n[user's hint / instruction]\n{hint.strip()}").strip()
    return cloned


def render_response_fallback(message: Mapping[str, Any]) -> str:
    """The judged reply without a tokenizer: its text, then one line for each tool call."""
    text = message.get("content") or ""
    for call in message.get("tool_calls") or []:
        function = call["function"]
        text += f"\n[tool_call: {function.get('name')}({json.dumps(function.get('arguments', {}))})]"
    return text.strip()


def load_tokenizer(path: str) -> Any:
    """The PRM's tokenizer at ``path``, a directory of the image or a Hugging Face repository. The image installs
    ``transformers`` without torch: a tokenizer needs neither a model nor a GPU."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def render_response(tokenizer: Any, messages: list[dict], reply: Mapping[str, Any], tools: Any) -> str | None:
    """The reference's ``response_text``: the chat-template text of the whole reply (its reasoning, text and tool
    calls) after the request's generation prompt, or None when the template fails. The judges read it. The messages
    are those of the record's ``call``, which Reef normalized for a chat template."""
    answered = [*messages, {**reply, "content": reply.get("content") or ""}]
    try:
        prompt_text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(answered, tools=tools, tokenize=False, add_generation_prompt=False)
        if full_text.startswith(prompt_text):
            return full_text[len(prompt_text) :]
        return full_text
    except Exception as exc:  # A template may raise anything; the visible text is the fallback.
        print(f"openclawrl: the response render failed ({exc!r}); the judges read the visible text")
        return None


class PRMClient:
    """The PRM judge: ``m`` votes of each judge for each turn, on the PRM's SGLang server.

    Values: ``generate_url`` is the ``/generate`` route of the server, ``tokenizer`` the PRM's tokenizer (it renders
    each judge prompt). ``m`` is a positive number of votes; ``temperature`` (from 0) and ``max_tokens`` (from 1) are
    the sampling of each vote, and ``timeout_s`` (above 0) the seconds of one vote. ``max_hint_candidates`` is the
    most hints that a turn keeps, from 1.
    Purpose: the round script makes one, and calls ``judge`` for each turn with its next state.
    """

    def __init__(
        self,
        generate_url: str,
        tokenizer: Any,
        *,
        m: int,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        max_hint_candidates: int,
    ) -> None:
        self.generate_url = generate_url
        self.tokenizer = tokenizer
        self.m = m
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_hint_candidates = max_hint_candidates

    def judge(self, response_text: str, next_state_text: str, next_state_role: str) -> tuple[float, list[str]]:
        """The score of a turn, the majority of ``m`` votes of the evaluative judge (a tie is 0.0), and its
        accepted hints (``collect_hint_candidates`` of ``m`` votes of the hint judge). All ``2 m`` votes run at
        once, as the reference runs them."""
        judge = build_prm_judge_messages(response_text, next_state_text, next_state_role)
        hint = build_hint_judge_messages(response_text, next_state_text, next_state_role)
        with ThreadPoolExecutor(max_workers=2 * self.m) as votes:
            evaluations = [votes.submit(self.generate, judge) for _ in range(self.m)]
            hints = [votes.submit(self.generate, hint) for _ in range(self.m)]
            score = majority_vote([parse_prm_score(vote.result()) for vote in evaluations])
            parsed = [parse_hint_judgment(vote.result()) for vote in hints]
        candidates = collect_hint_candidates(
            [{"score": decision, "hint": text} for decision, text in parsed], max_cand=self.max_hint_candidates
        )
        return score, candidates

    def generate(self, messages: list[dict[str, str]]) -> str:
        """One judge generation, with the reference's request body; "" when the call fails: no connection or a
        timeout (``OSError``), a broken answer, or one that is no JSON."""
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        payload = {
            "text": prompt,
            "sampling_params": {
                "temperature": self.temperature,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": self.max_tokens,
                "skip_special_tokens": False,
                "no_stop_trim": True,
                "spaces_between_special_tokens": False,
            },
            "return_logprob": False,
        }
        request = urllib.request.Request(
            self.generate_url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode())
        except (OSError, http.client.HTTPException, ValueError):
            return ""
        if not isinstance(data, dict):
            return ""
        return str(data.get("text", ""))
