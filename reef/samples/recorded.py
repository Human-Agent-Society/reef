"""Readers of recorded inferences, and the builders of policy samples.

The report reader ``report_score`` lives in ``reef.samples.report_context``.
``recorded_response_message`` reads the final assistant message of a
recorded inference; the sample builders turn one inference
record into a ``TrajectorySample`` with the tensors the training component requires, and an ordered multi-call
rollout into one or more of them (``make_policy_rows``). ``SampleAssembly`` uses these builders: a recipe round's
``register_set`` calls it for its reports, and a training component's task rollouts (``reef.train.task_rollouts``) call it for the
calls of each rollout.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import flatten_content
from reef.protocol.records import AgentRecord
from reef.protocol.samples import TrajectorySample
from reef.samples.report_context import ReportContext, reported_task

#: One response position's sampler top-k: token ids and their log-probs.
TopkRow = tuple[list[int], list[float]]


def recorded_training(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """The ``response.training`` section of an inference: what a training component's own rollout engine attached
    for training, such as the calls of a task rollout.

    Empty for a record that serving made, which carries no training tensors, and for a harness that ships its
    policy tensors at the top level of the payload.
    """
    response = payload.get("response")
    training = response.get("training") if isinstance(response, Mapping) else None
    return training if isinstance(training, Mapping) else {}


def recorded_response_message(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the final assistant message of a recorded inference's response, or None if there is no message.

    For a completion choice without a message, return an assistant message with the text of the choice.
    """
    message = recorded_training(payload).get("response_message")
    if isinstance(message, Mapping):
        return message
    response = payload.get("response")
    if not isinstance(response, Mapping):
        return None
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        if isinstance(message, Mapping):
            return message
        return {"role": "assistant", "content": flatten_content(choices[0].get("text"))}
    return None


def recorded_response(payload: Mapping[str, Any]) -> str:
    """The text of a recorded inference's response: the final assistant message, or empty when it has none."""
    message = recorded_response_message(payload)
    return "" if message is None else flatten_content(message.get("content"))


def common_prefix_length(left: list[int], right: list[int]) -> int:
    """The number of leading tokens that ``left`` and ``right`` share.

    Both can be a whole prompt, so the function compares slices and not one token at a time. ``right`` usually starts
    with all of ``left``; otherwise a binary search finds the first difference.
    """
    if right[: len(left)] == left:
        return len(left)
    shared, end = 0, min(len(left), len(right))
    while shared < end:
        middle = (shared + end + 1) // 2
        if left[shared:middle] == right[shared:middle]:
            shared = middle
        else:
            end = middle - 1
    return shared


@dataclass(frozen=True)
class PolicyTensors:
    """The policy tensors of one recorded call, which its inference backend attached in ``response.training``.

    Values: ``tokens`` is a list of ints, the prompt and then the output. ``loss_mask`` is a list of ints and
    ``rollout_log_probs`` a list of floats. ``topk_indices`` holds one list of ints and ``topk_log_probs`` one list of
    floats for each row. A list that the call did not record is empty. The lengths and the numbers are those of the
    record, so they can disagree or be out of range: ``policy_turn_tokens`` checks them. ``artifact_id`` is the
    non-empty ID of the artifact that sampled the call, or None when the call names none.
    Purpose: ``recorded_tensors`` makes it. ``make_policy_trajectory`` writes it into a sample, and
    ``make_policy_rows`` reads one for each call of a rollout.
    """

    tokens: list[int]
    loss_mask: list[int]
    rollout_log_probs: list[float]
    artifact_id: str | None
    topk_indices: list[list[int]]
    topk_log_probs: list[list[float]]

    def __post_init__(self) -> None:
        if self.artifact_id == "":
            raise ValueError("PolicyTensors.artifact_id must be a non-empty string or None")


def int_list(values: Iterable[Any]) -> list[int]:
    """A new list of ``int(value)`` for each of ``values``, in order. Values that are all ints already are copied at
    once: each call of a rollout records its whole prompt, so a rollout holds many times its own number of tokens."""
    copied = list(values)
    return copied if set(map(type, copied)) <= {int} else [int(value) for value in copied]


def recorded_tensors(item: AgentRecord) -> PolicyTensors:
    """The policy tensors of the inference ``item``.

    ``response.training`` attached by an inference backend is authoritative
    for policy tensors. The record's ``artifact_id``, which the inference
    service writes, names the artifact that produced the tokens; a rollout of
    Reef's own names it in its ``training`` block. Missing tensors stay empty and are
    rejected at the training boundary; Reef never reconstructs sampled ids from
    decoded text. A value that ``int`` or ``float`` refuses raises the error of that call: ``ValueError``,
    ``TypeError`` or, for an infinite token, ``OverflowError``.
    """
    training = recorded_training(item.payload)
    artifact_id = item.artifact_id or training.get("artifact_id")
    return PolicyTensors(
        tokens=int_list(training.get("tokens", ())),
        loss_mask=int_list(training.get("loss_mask", ())),
        rollout_log_probs=[float(value) for value in training.get("rollout_log_probs", ())],
        artifact_id=artifact_id if isinstance(artifact_id, str) and artifact_id else None,
        topk_indices=[int_list(row) for row in training.get("topk_indices") or ()],
        topk_log_probs=[[float(value) for value in row] for row in training.get("topk_log_probs") or ()],
    )


def policy_turn_tokens(turn: PolicyTensors) -> tuple[list[int], list[int]] | None:
    """The prompt and the output tokens of one call of a multi-turn rollout, or None when the call cannot train.

    Input: ``turn``, the tensors of the call. Output: the call's tokens split before its last ``len(loss_mask)``
    tokens, the output. None when the loss mask is empty or holds a value other than 0 and 1, when no prompt token
    comes before the output, or when the call has log probabilities that are not one finite value for each output
    token.
    """
    response_length = len(turn.loss_mask)
    if (
        response_length == 0
        or len(turn.tokens) <= response_length
        or any(value not in (0, 1) for value in turn.loss_mask)
        or (turn.rollout_log_probs and len(turn.rollout_log_probs) != response_length)
        or any(not math.isfinite(value) for value in turn.rollout_log_probs)
    ):
        return None
    return turn.tokens[:-response_length], turn.tokens[-response_length:]


class PolicyRow:
    """One training row of a multi-turn rollout, which ``make_policy_rows`` builds call by call.

    Values: ``calls`` are the calls whose outputs the row holds, in order. ``tokens``, ``token_mask`` and, when
    ``retain_log_probs``, ``token_log_probs`` have one entry for each token of the row; so does ``token_topk`` when it
    is not None. A context token has mask 0, log probability 0.0 and an empty top-k row. The first ``prompt_length``
    tokens are the whole prompt of the first call. ``previous_call`` is the last call as its sampler saw it: its first
    ``previous_prompt_length`` tokens are the prompt, and the rest are the output.
    Purpose: a row only grows, at its end. So the output of each call stays behind the prompt that its sampler read,
    and every sampled token keeps its loss mask.
    """

    def __init__(
        self,
        item: AgentRecord,
        turn: PolicyTensors,
        prompt: list[int],
        output: list[int],
        *,
        retain_log_probs: bool,
        retain_topk: bool,
    ) -> None:
        self.retain_log_probs = retain_log_probs
        self.calls: list[AgentRecord] = []
        self.tokens: list[int] = []
        self.token_mask: list[int] = []
        self.token_log_probs: list[float] = []
        self.token_topk: list[TopkRow] | None = [] if retain_topk else None
        self.prompt_length = len(prompt)
        self.append_call(item, turn, prompt, output)

    def continuation(self, prompt: list[int], scaffold_tolerance: int) -> list[int] | None:
        """The tokens that a later call's ``prompt`` adds after this row, or None when it does not continue the row.

        A prompt that repeats the whole previous call continues the row. So does a prompt that drops 1 to
        ``scaffold_tolerance`` tokens at the end of the previous prompt and then repeats the previous output: the row
        keeps the dropped tokens.
        """
        common_prefix = common_prefix_length(self.previous_call, prompt)
        if common_prefix == len(self.previous_call):
            return prompt[common_prefix:]
        previous_output = self.previous_call[self.previous_prompt_length :]
        history_end = common_prefix + len(previous_output)
        dropped = self.previous_prompt_length - common_prefix
        if 0 < dropped <= scaffold_tolerance and prompt[common_prefix:history_end] == previous_output:
            return prompt[history_end:]
        return None

    def append_call(self, item: AgentRecord, turn: PolicyTensors, context: list[int], output: list[int]) -> None:
        """Append ``context``, the tokens of the call's prompt that the row does not hold yet, as masked context, and
        then the ``output`` of the call ``turn`` with its loss mask, log probabilities and top-k rows."""
        self.calls.append(item)
        self.previous_call, self.previous_prompt_length = turn.tokens, len(turn.tokens) - len(output)
        self.tokens += context + output
        self.token_mask += [0] * len(context) + turn.loss_mask
        if self.retain_log_probs:
            self.token_log_probs += [0.0] * len(context) + turn.rollout_log_probs
        if self.token_topk is not None:
            self.token_topk.extend(([], []) for _ in context)
            self.token_topk.extend(zip(turn.topk_indices, turn.topk_log_probs, strict=True))

    def sample(self, reward: float, source_agent_record_id: str, artifact_id: str) -> TrajectorySample:
        """The row as a sample that holds its own calls and the rollout's ``reward``."""
        topk = [] if self.token_topk is None else self.token_topk[self.prompt_length :]
        return (
            make_trajectory(self.calls, reward)
            .with_metadata(source_agent_record_id=source_agent_record_id)
            .with_training(
                tokens=self.tokens,
                loss_mask=self.token_mask[self.prompt_length :],
                rollout_log_probs=self.token_log_probs[self.prompt_length :],
                artifact_id=artifact_id,
                turn_count=len(self.calls),
                topk_indices=[list(indices) for indices, _ in topk],
                topk_log_probs=[list(log_probs) for _, log_probs in topk],
            )
        )


def make_policy_trajectory(
    item: AgentRecord,
    reward: float,
) -> TrajectorySample:
    """Convert inference data and its evaluated reward into a sample that holds its tensors (``recorded_tensors``)."""
    sample = make_trajectory((item,), reward)
    tensors = recorded_tensors(item)
    return sample.with_training(
        tokens=tensors.tokens,
        loss_mask=tensors.loss_mask,
        rollout_log_probs=tensors.rollout_log_probs,
        artifact_id=tensors.artifact_id,
        topk_indices=tensors.topk_indices,
        topk_log_probs=tensors.topk_log_probs,
    )


def make_policy_rows(
    items: Sequence[AgentRecord],
    reward: float,
    *,
    source_agent_record_id: str,
    scaffold_tolerance: int = 0,
) -> tuple[TrajectorySample, ...]:
    """Assemble the ordered calls of one rollout into one or more training rows, which share the rollout's reward.

    A call whose prompt continues the row of the call before it (``PolicyRow.continuation``) appends to that row: the
    rest of its prompt as masked context, and its output. Any other call starts a row with its full prompt, as after a
    chat template that drops earlier thinking or an agent that compacts its history. So each sampled token trains
    exactly once, in the row of its own call and after the prompt that its sampler read. ``n >= 2`` rows are
    consecutive samples marked ``segment``: ``{"index": i, "count": n}``, which ``group_attempts`` reads as one attempt.

    With a ``scaffold_tolerance``, a prompt may also drop that many tokens at the end of the previous prompt, when it
    then repeats the previous output exactly. Qwen3.5 with thinking off needs this, because each generation prompt
    ends with an empty think block that the next call's history drops. The row keeps the dropped tokens, so a later
    output then trains in a context that holds them, which its sampler did not see.

    Reef never reconstructs training tokens or log probabilities from decoded text. ``ValueError``: the rollout has no
    call, a reward that is not finite, or no trained token; its calls name no artifact, or several; a call cannot train
    (``policy_turn_tokens``); only some calls have log probabilities; or the tolerance is negative.
    """
    if not items:
        raise ValueError("a rollout needs at least one model call")
    if not math.isfinite(reward):
        raise ValueError(f"a rollout needs a finite reward, got {reward!r}")
    if scaffold_tolerance < 0:
        raise ValueError("scaffold_tolerance must be non-negative")
    turns = [recorded_tensors(item) for item in items]
    # One rollout is one policy: every turn must come from the same artifact.
    versions = {turn.artifact_id for turn in turns}
    artifact_id = versions.pop()
    if versions or artifact_id is None:
        raise ValueError("the model calls of a rollout must name one artifact")
    retain_log_probs = bool(turns[0].rollout_log_probs)
    if any(bool(turn.rollout_log_probs) != retain_log_probs for turn in turns):
        raise ValueError("only some model calls of the rollout recorded log probabilities")
    # Sampler top-k rows ride along only when every turn recorded them, one
    # row per response token; a masked context position gets an empty row.
    retain_topk = all(0 < len(turn.topk_indices) == len(turn.topk_log_probs) == len(turn.loss_mask) for turn in turns)

    rows: list[PolicyRow] = []
    for index, (item, turn) in enumerate(zip(items, turns, strict=True)):
        prompt_and_output = policy_turn_tokens(turn)
        if prompt_and_output is None:
            raise ValueError(f"model call {index} of the rollout has no tensors that can train")
        prompt, output = prompt_and_output
        context = rows[-1].continuation(prompt, scaffold_tolerance) if rows else None
        if context is None:
            rows.append(
                PolicyRow(item, turn, prompt, output, retain_log_probs=retain_log_probs, retain_topk=retain_topk)
            )
        else:
            rows[-1].append_call(item, turn, context, output)
    if not any(any(row.token_mask) for row in rows):
        raise ValueError("no token of the rollout trains")
    samples = tuple(row.sample(reward, source_agent_record_id, artifact_id) for row in rows)
    if len(samples) == 1:
        return samples
    return tuple(
        sample.with_training(segment={"index": index, "count": len(samples)}) for index, sample in enumerate(samples)
    )


@dataclass(frozen=True)
class SampleAssemblySettings(PluginSettings):
    """How ``SampleAssembly`` makes samples.

    Values: ``scaffold_tolerance`` is non-negative; the constructor refuses another value.
    Purpose: the code that builds policy samples gives it to ``SampleAssembly``.
    """

    accept_multi_turn_policy_samples: bool = config_option(
        False,
        help=(
            "Train every model call of a report's trajectory; otherwise the report trains only the last call of its "
            "trajectory."
        ),
    )
    scaffold_tolerance: int = config_option(
        0,
        help=(
            "Tokens at the end of a prompt that the next prompt's history may drop, such as a thinking template's "
            "scaffold; the training row keeps them and continues."
        ),
    )

    def __post_init__(self) -> None:
        if self.scaffold_tolerance < 0:
            raise ValueError("scaffold_tolerance must be non-negative")


class SampleAssembly:
    """Shape a resolved report into a policy sample.

    ``build`` makes the ATIF sample of a report that serving recorded, which the training component renders: the
    trajectory's last call, or with ``accept_multi_turn_policy_samples`` every call. ``assemble`` builds the tensor
    samples of the calls of a training component's own task rollout, which carry the tokens that its engine sampled:
    one call becomes one sample (``single_sample``), and the ordered calls of a rollout one or more training rows
    (``make_policy_rows`` with ``scaffold_tolerance``). Calls that cannot train raise a training data error.
    """

    def __init__(self, settings: SampleAssemblySettings) -> None:
        self.settings = settings

    def assemble(
        self, inferences: tuple[AgentRecord, ...], score: float, *, source_id: str
    ) -> tuple[TrajectorySample, ...]:
        """Assemble ordered model calls and their score into one or more training rows, raising if they cannot be used.

        ``source_id`` names what the calls came from: a report, or a rollout, whose calls are
        in-memory values that Reef never stored.
        """
        if len(inferences) == 1:
            return (self.single_sample(inferences[0], score),)
        if not self.settings.accept_multi_turn_policy_samples:
            raise ValueError("training data requires accept_multi_turn_policy_samples for this trajectory")
        return make_policy_rows(
            inferences,
            score,
            source_agent_record_id=source_id,
            scaffold_tolerance=self.settings.scaffold_tolerance,
        )

    def single_sample(self, record: AgentRecord, score: float) -> TrajectorySample:
        """One model call as one sample: the shared tensor reader."""
        return make_policy_trajectory(record, score)

    def build(self, context: ReportContext, score: float) -> TrajectorySample:
        """The report's trajectory as one ATIF sample with the reward ``score``, which the training component renders.

        Without ``accept_multi_turn_policy_samples``, the sample is the trajectory's last call: its earlier turns are
        context (``is_copied_context``), and only its reply trains. With it, the sample is every call of the report's
        trajectories, and every reply trains. ``ValueError``: a report of several trajectories without
        ``accept_multi_turn_policy_samples``.
        """
        if self.settings.accept_multi_turn_policy_samples:
            calls = context.inferences
        elif len(context.ends) == 1:
            calls = context.ends
        else:
            raise ValueError(
                "training data requires accept_multi_turn_policy_samples for a report of several trajectories"
            )
        return self.with_report(make_trajectory(calls, score), context)

    def with_report(self, sample: TrajectorySample, context: ReportContext) -> TrajectorySample:
        """``sample`` with the report's feedback, ID, references and task in its metadata."""
        fields: dict[str, Any] = {
            "feedback": context.report.payload.get("feedback"),
            "report_agent_record_id": context.report.agent_record_id,
            "references": list(context.references),
        }
        task = reported_task(context.report.payload.get("metadata"))
        if task is not None:
            fields["task"] = task
        return sample.with_metadata(**fields)
