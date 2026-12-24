"""Readers of recorded inferences, and the policy sample builders that samples classes use.

The report reader ``report_score`` lives in ``reef.samples.reports``.
``recorded_response_message`` reads the final assistant message of a
recorded inference; the sample builders turn one inference
record — or an ordered multi-call rollout — into a ``TrajectorySample`` with the
tensors the training component requires. ``SampleAssembly`` uses these builders: the report samples classes call
it in ``make_sample``, and a training component's task rollouts (``reef.train.task_rollouts``) call it for the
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
from reef.samples.reports import ReportContext, SkippedReport, reported_task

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


def last_call_sample(context: ReportContext, score: float) -> TrajectorySample | SkippedReport:
    """The one call that a report references, as a trajectory with ``score`` whose last step is the recorded reply.
    ``SkippedReport`` when the report references several calls, or when the call has no recorded reply."""
    if len(context.ends) != 1:
        return SkippedReport(f"it must reference one recorded request, and it references {len(context.ends)}")
    sample = make_trajectory(context.ends, score)
    last = sample.trajectory["steps"][-1]
    if last["source"] != "agent" or last.get("is_copied_context"):
        return SkippedReport("the recorded request that it references has no reply")
    return sample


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


def drift_is_realignable(
    common_prefix: int,
    previous_prompt_length: int,
    previous_call_length: int,
    realign_threshold: int,
    scaffold_tolerance: int,
) -> bool:
    """Whether a new prompt that first differs from the previous call (its prompt and output, ``previous_call_length``
    tokens) at ``common_prefix`` differs at most ``scaffold_tolerance`` tokens before that call's output, and at most
    ``realign_threshold`` tokens before the call's end."""
    if common_prefix < previous_prompt_length - scaffold_tolerance:
        return False
    return previous_call_length - common_prefix <= realign_threshold


@dataclass(frozen=True)
class PolicyTensors:
    """The policy tensors of one recorded call, which its inference backend attached in ``response.training``.

    Values: ``tokens`` is a list of ints, the prompt and then the output. ``loss_mask`` is a list of ints and
    ``rollout_log_probs`` a list of floats. ``topk_indices`` holds one list of ints and ``topk_log_probs`` one list of
    floats for each row. A list that the call did not record is empty. The lengths and the numbers are those of the
    record, so they can disagree or be out of range: ``policy_turn_tokens`` checks them. ``artifact_id`` is the
    non-empty ID of the artifact that sampled the call, or None when the call names none.
    Purpose: ``recorded_tensors`` makes it. ``make_policy_trajectory`` writes it into a sample, and
    ``make_multi_turn_policy_trajectory`` reads one for each call of a rollout.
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


class PolicyTranscript:
    """The token transcript of a multi-turn rollout, which ``make_multi_turn_policy_trajectory`` builds call by call.

    Values: ``tokens``, ``token_mask`` and, when ``retain_log_probs``, ``token_log_probs`` have one entry for each
    transcript token; so does ``token_topk`` when it is not None. A masked context token has mask 0, log probability
    0.0 and an empty top-k row. ``previous_call`` is the previous call as its sampler saw it: its first
    ``previous_prompt_length`` tokens are the prompt, and the rest are the output. The transcript also keeps the
    scaffold that later prompts dropped: from index ``aligned_start`` on, transcript token ``i`` is the previous call's
    token ``i - offset``.
    Purpose: ``make_multi_turn_policy_trajectory`` makes one for each rollout and reads its lists into the sample.
    """

    def __init__(self, retain_log_probs: bool, retain_topk: bool) -> None:
        self.retain_log_probs = retain_log_probs
        self.tokens: list[int] = []
        self.token_mask: list[int] = []
        self.token_log_probs: list[float] = []
        self.token_topk: list[TopkRow] | None = [] if retain_topk else None
        self.previous_call: list[int] = []
        self.previous_prompt_length = 0
        self.offset = 0
        self.aligned_start = 0

    def append_context(self, context: list[int]) -> None:
        """Append ``context``, such as the tokens that a new prompt adds after the history that it repeats, as masked
        context."""
        self.tokens.extend(context)
        self.token_mask.extend([0] * len(context))
        if self.retain_log_probs:
            self.token_log_probs.extend([0.0] * len(context))
        if self.token_topk is not None:
            self.token_topk.extend(([], []) for _ in context)

    def append_prompt(self, prompt: list[int], realign_threshold: int, scaffold_tolerance: int) -> bool:
        """Add the part of a later call's ``prompt`` that the transcript does not hold yet, as masked context.

        Input: the prompt of the call after ``previous_call``. Output: True when the prompt continues the transcript,
        False when it is a fork. A prompt that repeats the whole previous call appends the rest. A prompt that drops 1
        to ``scaffold_tolerance`` tokens at the end of the previous prompt and then repeats the previous output also
        appends only the rest: the transcript keeps the dropped tokens. Other drift that ``drift_is_realignable``
        accepts replaces the end of the transcript, from the first difference or from the latest output, whichever
        comes first, with the prompt's tokens as masked context. Any other drift, or drift that reaches tokens which an
        earlier prompt dropped, is a fork.
        """
        previous_output = self.previous_call[self.previous_prompt_length :]
        common_prefix = common_prefix_length(self.previous_call, prompt)
        dropped = self.previous_prompt_length - common_prefix
        history_end = common_prefix + len(previous_output)
        if common_prefix == len(self.previous_call):
            self.append_context(prompt[common_prefix:])
            return True
        if 0 < dropped <= scaffold_tolerance and prompt[common_prefix:history_end] == previous_output:
            # The history dropped the end of the previous prompt and repeats its output: keep both, so the output
            # trains.
            self.aligned_start = self.offset + self.previous_prompt_length
            self.offset += dropped
            self.append_context(prompt[history_end:])
            return True
        realign_start = min(self.previous_prompt_length, common_prefix)
        if self.offset + realign_start < self.aligned_start or not drift_is_realignable(
            common_prefix, self.previous_prompt_length, len(self.previous_call), realign_threshold, scaffold_tolerance
        ):
            # A genuine fork: the divergence reaches further back than the tolerance, into scaffold that an earlier
            # prompt dropped, or past the realign budget.
            return False
        # The latest response, and at most the scaffold tolerance of context before it, become the new prompt's
        # rendering of it as masked context: that response does not train.
        replacement = prompt[realign_start:]
        start = self.offset + realign_start
        self.tokens[start:] = replacement
        self.token_mask[start:] = [0] * len(replacement)
        if self.retain_log_probs:
            self.token_log_probs[start:] = [0.0] * len(replacement)
        if self.token_topk is not None:
            self.token_topk[start:] = [([], []) for _ in replacement]
        return True

    def append_output(self, turn: PolicyTensors, output: list[int]) -> None:
        """Append the ``output`` of the call ``turn`` with its loss mask, log probabilities and top-k rows, and make
        the call the previous call."""
        self.previous_call, self.previous_prompt_length = turn.tokens, len(turn.tokens) - len(output)
        self.tokens.extend(output)
        self.token_mask.extend(turn.loss_mask)
        if self.retain_log_probs:
            self.token_log_probs.extend(turn.rollout_log_probs)
        if self.token_topk is not None:
            self.token_topk.extend(zip(turn.topk_indices, turn.topk_log_probs, strict=True))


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


def make_multi_turn_policy_trajectory(
    items: Sequence[AgentRecord],
    reward: float,
    *,
    source_agent_record_id: str,
    realign_threshold: int = 1024,
    scaffold_tolerance: int = 0,
) -> TrajectorySample | None:
    """Assemble one linear, terminally selected rollout into one sample.

    Each call's prompt is compared with the previous call as its sampler saw it: the previous prompt and output. A
    prompt that repeats the whole previous call appends the rest of it as masked context. A prompt that drops at most
    ``scaffold_tolerance`` tokens at the end of the previous prompt and then repeats the previous output exactly also
    appends only the rest of it: the sample keeps the dropped tokens and the sampled output, and that output trains.
    Qwen3.5 with thinking off needs this, because each generation prompt ends with an empty think block that the next
    call's history drops. A later output then trains in a context that holds the dropped tokens, which its sampler did
    not see.

    Other drift that starts at most ``scaffold_tolerance`` tokens before the previous output, and at most
    ``realign_threshold`` tokens before the previous call's end, realigns as in slime's trajectory builder: the
    prompt's tokens from the first difference or from the latest output, whichever comes first, replace the end of the
    sample as masked context, so the latest output does not train. Any other prompt is a fork and returns ``None``, as
    does drift that reaches tokens which an earlier prompt dropped; Reef never reconstructs training tokens or log
    probabilities from decoded text. With the default ``scaffold_tolerance`` 0, a prompt that does not repeat the whole
    previous prompt is a fork.
    """
    if not items or not math.isfinite(reward) or realign_threshold < 0 or scaffold_tolerance < 0:
        return None

    turns = [recorded_tensors(item) for item in items]
    # One rollout is one policy: every turn must come from the same artifact.
    versions = {turn.artifact_id for turn in turns}
    if len(versions) != 1 or None in versions:
        return None
    has_log_probs = [bool(turn.rollout_log_probs) for turn in turns]
    if any(has_log_probs) and not all(has_log_probs):
        return None
    retain_log_probs = all(has_log_probs)
    # Sampler top-k rows ride along only when every turn recorded them, one
    # row per response token; a masked context position gets an empty row.
    retain_topk = all(0 < len(turn.topk_indices) == len(turn.topk_log_probs) == len(turn.loss_mask) for turn in turns)

    transcript = PolicyTranscript(retain_log_probs, retain_topk)
    leading_prompt_length = 0
    for turn_index, turn in enumerate(turns):
        prompt_and_output = policy_turn_tokens(turn)
        if prompt_and_output is None:
            return None
        prompt, output = prompt_and_output
        if turn_index == 0:
            transcript.append_context(prompt)
            leading_prompt_length = len(prompt)
        elif not transcript.append_prompt(prompt, realign_threshold, scaffold_tolerance):
            return None
        transcript.append_output(turn, output)

    loss_mask = transcript.token_mask[leading_prompt_length:]
    if not loss_mask or sum(loss_mask) == 0:
        return None
    response_topk = [] if transcript.token_topk is None else transcript.token_topk[leading_prompt_length:]
    return (
        make_trajectory(items, reward)
        .with_metadata(source_agent_record_id=source_agent_record_id)
        .with_training(
            tokens=transcript.tokens,
            loss_mask=loss_mask,
            rollout_log_probs=transcript.token_log_probs[leading_prompt_length:] if retain_log_probs else [],
            artifact_id=versions.pop(),
            turn_count=len(turns),
            topk_indices=[list(indices) for indices, _ in response_topk],
            topk_log_probs=[list(log_probs) for _, log_probs in response_topk],
        )
    )


@dataclass(frozen=True)
class SampleAssemblySettings(PluginSettings):
    """The sample-assembly keys of a samples class's config. A stage's settings extend this class.

    Values: ``realign_threshold`` and ``scaffold_tolerance`` are non-negative; the constructor refuses other values.
    Purpose: a stage that builds policy samples parses it and gives it to ``SampleAssembly``.
    """

    accept_multi_turn_policy_samples: bool = config_option(
        False,
        help=(
            "Train a report's trajectory of several model calls as one multi-turn sample; otherwise the report "
            "trains only the last call of its trajectory."
        ),
    )
    realign_threshold: int = config_option(
        1024, help="Tokens a multi-turn sample may realign where a later prompt rewrote an earlier response."
    )
    scaffold_tolerance: int = config_option(
        0,
        help=(
            "Tokens at the end of a prompt that the next prompt's history may drop, such as a thinking template's "
            "scaffold; the sample keeps them, and the response after them trains."
        ),
    )

    def __post_init__(self) -> None:
        if self.realign_threshold < 0:
            raise ValueError("realign_threshold must be non-negative")
        if self.scaffold_tolerance < 0:
            raise ValueError("scaffold_tolerance must be non-negative")


class SampleAssembly:
    """Shape a resolved report into a policy sample, without recipe policy.

    ``build`` makes the ATIF sample of a report that serving recorded, which the training component renders: the
    trajectory's last call, or with ``accept_multi_turn_policy_samples`` every call. ``assemble`` builds the tensor
    sample of the calls of a training component's own task rollout, which carry the tokens that its engine sampled:
    one call becomes one sample (``single_sample``), and the ordered calls of a trajectory one multi-turn sample
    (``make_multi_turn_policy_trajectory`` with ``realign_threshold`` and ``scaffold_tolerance``). An unassemblable
    trajectory raises a training data error. A recipe whose single sample carries more fields overrides
    ``single_sample``.
    """

    def __init__(self, settings: SampleAssemblySettings) -> None:
        self.settings = settings

    def assemble(self, inferences: tuple[AgentRecord, ...], score: float, *, source_id: str) -> TrajectorySample:
        """Assemble ordered model calls and their score into one sample, raising if they cannot be used.

        ``source_id`` names what the calls came from: a report, or a rollout, whose calls are
        in-memory values that Reef never stored.
        """
        if len(inferences) == 1:
            sample: TrajectorySample | None = self.single_sample(inferences[0], score)
        else:
            sample = make_multi_turn_policy_trajectory(
                inferences,
                score,
                source_agent_record_id=source_id,
                realign_threshold=self.settings.realign_threshold,
                scaffold_tolerance=self.settings.scaffold_tolerance,
            )
        if sample is None:
            raise ValueError("training data cannot assemble the recorded multi-turn trajectory")
        if sample.training.get("turn_count", 1) > 1 and not self.settings.accept_multi_turn_policy_samples:
            raise ValueError("training data requires accept_multi_turn_policy_samples for this trajectory")
        return sample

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
