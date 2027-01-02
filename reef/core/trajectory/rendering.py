"""Convert ATIF trajectories to training tokens and loss masks.

A training component trains a recorded reply on the token IDs that the scenario's model read and sampled, when its
call recorded them, and renders any other reply with its model's chat template (``trajectory_segments``). When a
teacher scores the student's own sequence and the call requested token IDs, both models use the sampled IDs.
The component computes log-probabilities with its own engine. A trajectory whose calls do not extend each other's
tokens, as with a template that drops earlier turns' reasoning, trains as several segments, one sample each.

``ChatTemplate`` is the interface of a chat template, and ``TokenizerChatTemplate`` the one of a Hugging Face
tokenizer. The message helpers bring provider messages into the form that chat templates expect.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise
from typing import Any

from reef.core.chat_requests import prompt_text_parts
from reef.core.control_tokens import ControlTokens
from reef.core.prompt_encoding import PromptEncoder, PromptTokens, copied_prompt_encoder, shapes_only_text
from reef.core.trajectory.atif import atif_messages, recorded_payloads, step_finish_reason
from reef.core.trajectory.atif_calls import ABNORMAL_FINISH_REASONS, SAMPLED_PREFIX_FINISH_REASONS
from reef.core.trajectory.payloads import arguments_value, reef_extension, wrapped_arguments
from reef.core.trajectory.source_calls import (
    CallSettings,
    SampledTokens,
    SourceCall,
    function_tools,
    recorded_arguments,
    sampled_tokens,
    source_calls,
)
from reef.protocol.base import ReefError
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.images import IMAGE_TYPES, check_training_image
from reef.protocol.training.job_data import JobData

logger = logging.getLogger(__name__)


class SampleLeftOutError(ReefError, ValueError):
    """A trajectory sample that a job leaves out of its data; the message is the reason.

    Purpose: ``rendered_samples`` raises it, and ``render_job_data`` keeps the reason beside the sample's index.
    """


def flatten_content(content: Any) -> str:
    """The plain text of an OpenAI-style message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, Mapping) and item.get("type") == "text"]
        return "".join(parts)
    return str(content) if content is not None else ""


def merge_leading_system(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The messages with their consecutive leading system messages folded into the first one.

    A client may send both a system and a developer message, and a chat template reads the developer message as
    system. Some templates, such as Qwen's, refuse a system message that is not the first one, so the leading ones
    become one, their texts joined by a blank line. Only a message whose content is None or a string folds, so a
    template's own content parts stay as they are; the first message keeps its other fields.

    Purpose: ``normalize_messages_for_template`` applies this to training's messages, and the serving handler
    (``reef.inference.chat``) to a request's, so a served prompt and the prompt its sample trains on agree.
    """
    merged: list[dict[str, Any]] = []
    for message in messages:
        entry = dict(message)
        first = merged[0] if len(merged) == 1 else None
        if (
            first is not None
            and first.get("role") == "system"
            and entry.get("role") == "system"
            and isinstance(first.get("content"), str | None)
            and isinstance(entry.get("content"), str | None)
        ):
            first["content"] = f"{first.get('content') or ''}\n\n{entry.get('content') or ''}"
            continue
        merged.append(entry)
    return merged


def normalize_messages_for_template(
    messages: Sequence[Mapping[str, Any]], *, keep_images: bool = False, strict_arguments: bool = False
) -> list[dict[str, Any]]:
    """Messages as a chat template expects them: text content, chat roles, tool arguments as objects, one leading
    system message (``merge_leading_system``).

    Text parts of a request use the line breaks of ``prompt_text_parts``. A trajectory's generated replies
    must already be joined as they were sampled (``atif_messages`` with ``fold_replies``).
    With ``strict_arguments``, reject malformed tool arguments in an incoming request.
    With ``keep_images``, the content of a message with an image stays a list of its text and ``image_url`` parts.
    ``ValueError``: a message holds an image without ``keep_images``, so its text alone would train; or, with it, an
    image that cannot train (``check_training_image``), or one in a message that is not a user or tool message.
    """
    normalized: list[dict[str, Any]] = []
    for message in messages:
        entry = dict(message)
        if entry.get("role") == "developer":
            entry["role"] = "system"
        content = entry.get("content")
        parts = [part for part in content if isinstance(part, Mapping)] if isinstance(content, list) else []
        images = [part for part in parts if part.get("type") in IMAGE_TYPES]
        if images and not keep_images:
            raise ValueError("a message holds an image, and this training reads text only")
        if images:
            if entry.get("role") not in ("user", "tool"):
                raise ValueError(
                    f"an image trains in a user or tool message, not in a message of the role {entry.get('role')}"
                )
            for part in images:
                check_training_image(part)
            entry["content"] = [part for part in parts if part.get("type") in ("text", *IMAGE_TYPES)]
        elif content is not None and not isinstance(content, str):
            text = prompt_text_parts(content)
            entry["content"] = text if text is not None else flatten_content(content)
        if entry.get("tool_calls"):
            entry["tool_calls"] = [
                normalize_tool_call(call, strict_arguments=strict_arguments) for call in entry["tool_calls"]
            ]
        normalized.append(entry)
    return merge_leading_system(normalized)


def normalize_tool_call(call: Mapping[str, Any], *, strict_arguments: bool = False) -> dict[str, Any]:
    """A tool call with its function arguments as an object, as chat templates render them."""
    normalized = dict(call)
    function = normalized.get("function")
    if isinstance(function, Mapping):
        function = dict(function)
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                function["arguments"] = arguments_value(arguments)
            except ValueError as error:
                if strict_arguments:
                    raise ValueError("assistant tool-call arguments must be valid JSON") from error
                function["arguments"] = {}
            # The recorded call keeps the raw text. Jinja templates can require a mapping
            # even for an invalid call that only supplies context for a later reply.
            if not isinstance(function["arguments"], Mapping):
                function["arguments"] = {}
        normalized["function"] = function
    return normalized


class ChatTemplate(ABC):
    """A model's chat template: messages and tools in, token IDs out.

    Purpose: ``render_trajectory`` renders an ATIF trajectory with it; a training component makes one from its
    model's tokenizer.
    """

    @abstractmethod
    def render(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None, *, prompt: bool
    ) -> list[int]:
        """The token IDs of ``messages`` with ``tools``; with ``prompt``, followed by the generation prompt of the
        next assistant turn. ``ValueError``: the template cannot render them."""

    def render_next(
        self,
        tokens: PromptTokens,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        prompt: bool,
    ) -> list[int] | None:
        """Make ``tokens`` those of ``render``. Returns the IDs that it had when the new ones do not start with them,
        else None."""
        return tokens.replace(0, self.render(messages, tools, prompt=prompt))

    @abstractmethod
    def with_arguments(self, arguments: Mapping[str, Any]) -> ChatTemplate:
        """This template with ``arguments`` over its own template arguments, key by key, as a request's
        ``chat_template_kwargs`` override the serving engine's."""

    @property
    def vocabulary_size(self) -> int | None:
        """The number of token IDs of the model's tokenizer, or None when the template does not know it. A recorded
        call with an ID at or above it trains on its text."""
        return None


class TemplateEncoder:
    """The prompt encoder of a tokenizer, made at its first use.

    Values: ``encoder`` is the ``copied_prompt_encoder`` of ``tokenizer``, None when it needs the full encode.
    Purpose: every ``TokenizerChatTemplate`` of one tokenizer shares one, so that they share its cache.
    """

    def __init__(self, tokenizer: object) -> None:
        self.tokenizer = tokenizer

    @cached_property
    def encoder(self) -> PromptEncoder | None:
        return copied_prompt_encoder(self.tokenizer)

    @cached_property
    def control_tokens(self) -> ControlTokens:
        """The control tokens of ``tokenizer``, which a render keeps out of the messages."""
        return ControlTokens(self.tokenizer)


class TokenizerChatTemplate(ChatTemplate):
    """The chat template of a Hugging Face tokenizer, with fixed template arguments.

    Values: ``tokenizer`` has ``apply_chat_template``; ``template_kwargs`` are the arguments of every render, such as
    ``{"enable_thinking": False}``. They must equal the arguments that the serving engine rendered with.
    ``shared_encoder`` is the ``TemplateEncoder`` of ``tokenizer``; by default the template makes one.

    Each turn of a trajectory renders the conversation before it again. When the tokenizer allows it, ``render_next``
    encodes only the text after that, with the IDs of one full encode (``reef.core.prompt_encoding``).
    """

    def __init__(
        self,
        tokenizer: Any,
        template_kwargs: Mapping[str, Any] | None = None,
        *,
        shared_encoder: TemplateEncoder | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.template_kwargs = dict(template_kwargs or {})
        self.shared_encoder = TemplateEncoder(tokenizer) if shared_encoder is None else shared_encoder

    def with_arguments(self, arguments: Mapping[str, Any]) -> TokenizerChatTemplate:
        return TokenizerChatTemplate(
            self.tokenizer, {**self.template_kwargs, **arguments}, shared_encoder=self.shared_encoder
        )

    @property
    def vocabulary_size(self) -> int | None:
        return len(self.tokenizer) if isinstance(self.tokenizer, Sized) else None

    def render(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None, *, prompt: bool
    ) -> list[int]:
        tokens = PromptTokens()
        self.render_next(tokens, messages, tools, prompt=prompt)
        return tokens.ids

    def render_next(
        self,
        tokens: PromptTokens,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        prompt: bool,
    ) -> list[int] | None:
        encoder = self.shared_encoder.encoder
        if encoder is not None and not shapes_only_text(self.tokenizer.apply_chat_template, self.template_kwargs):
            encoder = None
        # return_dict=False returns a flat list of token IDs, or the text without tokenize. A template raises what its
        # Jinja code raises, and an encode refuses text with a lone surrogate, so every failure becomes the ValueError
        # of a conversation that cannot render.
        try:
            arguments = {
                **self.template_kwargs,
                "tools": list(tools) if tools else None,
                "add_generation_prompt": prompt,
                "return_dict": False,
            }
            control_tokens = self.shared_encoder.control_tokens
            if encoder is None:
                ids = control_tokens.full_encode(self.tokenizer.apply_chat_template, messages, arguments)
                return tokens.replace(0, [int(token) for token in ids])
            text_messages, text_arguments = control_tokens.as_text(messages, arguments)
            rendered = self.tokenizer.apply_chat_template(text_messages, tokenize=False, **text_arguments)
            return encoder.encode_next(tokens, rendered)
        except Exception as exc:
            raise ValueError(f"the chat template cannot render the conversation: {exc}") from exc


@dataclass(frozen=True)
class RenderedTrajectory:
    """The token IDs of a rendered trajectory and the loss mask of its trained turns.

    Values: ``tokens`` is a non-empty list of token IDs. ``loss_mask`` holds one 0 or 1 for each token after the
    generation prompt of the first trained turn, so ``0 < len(loss_mask) < len(tokens)``: 1 on the tokens of each
    trained turn, 0 on the tokens between them. ``is_recorded`` says whether the tokens are the IDs that the engine
    recorded, and not rendered text. The constructor checks the lengths.
    Purpose: ``trajectory_segments`` makes one for each segment of a trajectory; a training component writes it into
    the sample's ``extra.reef.training`` as ``tokens`` and ``loss_mask``.
    """

    tokens: list[int]
    loss_mask: list[int]
    is_recorded: bool = False

    def __post_init__(self) -> None:
        if not 0 < len(self.loss_mask) < len(self.tokens):
            raise ValueError("a rendered trajectory has a prompt and one or more trained tokens")


def trajectory_tools(trajectory: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The tools of an ATIF trajectory, as a chat template takes them: its agent's ``tool_definitions``, or None."""
    agent = trajectory.get("agent")
    return function_tools(agent.get("tool_definitions")) if isinstance(agent, Mapping) else None


@dataclass(frozen=True)
class AgentTurn:
    """One agent step of a trajectory as a turn of its chat conversation.

    Values: ``position`` is the index of its message in the conversation, at least 0. ``call`` is the
    recorded call that generated it, or None when the trajectory does not name one, as an older or an imported one.
    ``settings`` are those of ``call``; without one, they are the agent's ``tool_definitions`` and the arguments of the
    last recorded call (``recorded_template_arguments``). ``sampled`` holds the token IDs of its call when the step
    carries valid ones, else None. ``ends_reply`` says whether the step names its call itself, as the last step of each
    reply does. ``is_trained`` says whether the turn trains (``trained_turns``).
    Purpose: ``agent_turns`` makes one for each agent step; ``render_trajectory`` renders the trained ones.
    """

    position: int
    call: SourceCall | None
    settings: CallSettings
    sampled: SampledTokens | None
    ends_reply: bool
    is_trained: bool


def trained_turns(
    trajectory: Mapping[str, Any], *, keep_images: bool = False
) -> tuple[list[dict[str, Any]], list[int]]:
    """The chat messages of an ATIF trajectory, normalized for a chat template, and the positions of its trained
    turns: the agent steps that are not copied context and whose call did not end abnormally (``render_trajectory``).

    A call ended abnormally when its step's ``metrics.extra.finish_reason`` is in ``ABNORMAL_FINISH_REASONS``: a
    truncated or stop-string-ended reply, for example, would train as a complete turn with the template's end of turn
    after it. A step without a finish reason trains, as in an uploaded trajectory.

    A caller that trains on images sets ``keep_images``, and gets a message with an image as a list of parts
    (``normalize_messages_for_template``).

    ``ValueError``: a message holds an image that ``normalize_messages_for_template`` refuses; ``is_copied_context``
    is not a boolean; the trajectory has no agent step that trains, or its first trained step has no step before it. A trajectory that passes may still fail to render, with a chat template that
    does not render a trained turn after its own generation prompt.
    """
    conversation, turns = agent_turns(trajectory, keep_images=keep_images)
    return conversation, [turn.position for turn in turns if turn.is_trained]


def agent_turns(
    trajectory: Mapping[str, Any], *, keep_images: bool = False
) -> tuple[list[dict[str, Any]], list[AgentTurn]]:
    """The chat messages of ``trained_turns`` and every agent turn among them, in order, with the same errors."""
    steps = trajectory.get("steps") or []
    conversation = normalize_messages_for_template(
        atif_messages(trajectory, fold_replies=True), keep_images=keep_images
    )
    # atif_messages turns each agent step into exactly one assistant message, in step order.
    agent_steps = [step for step in steps if step["source"] == "agent"]
    copied = [step.get("is_copied_context", False) for step in agent_steps]
    if any(not isinstance(value, bool) for value in copied):
        raise ValueError("ATIF is_copied_context must be a boolean")
    # An empty argument string means no arguments. A nonempty value that was not an object cannot train
    # as the synthetic object that ATIF uses to carry it. The original text stays in the recorded call.
    invalid_arguments = [
        any(
            wrapped_arguments(call) and call["arguments"].get("raw_arguments") not in ("", None)
            for call in step.get("tool_calls") or ()
        )
        for step in agent_steps
    ]
    abnormal = [
        invalid or step_finish_reason(step) in ABNORMAL_FINISH_REASONS
        for step, invalid in zip(agent_steps, invalid_arguments, strict=True)
    ]
    positions = [index for index, message in enumerate(conversation) if message["role"] == "assistant"]
    sampled = [tokens for step, tokens in zip(steps, sampled_tokens(steps), strict=True) if step["source"] == "agent"]
    unnamed = CallSettings(last_call_arguments(trajectory), trajectory_tools(trajectory))
    turns = [
        AgentTurn(
            position,
            call,
            unnamed if call is None else call.settings,
            None if call is None else tokens,
            isinstance(reef_extension(step).get("agent_record_id"), str),
            not is_copied and not is_abnormal,
        )
        for position, step, call, tokens, is_copied, is_abnormal in zip(
            positions,
            agent_steps,
            source_calls(trajectory),
            sampled,
            copied,
            abnormal,
            strict=True,
        )
    ]
    trained = [turn.position for turn in turns if turn.is_trained]
    if not trained:
        reasons = sorted(
            {
                "invalid tool arguments" if invalid else str(step_finish_reason(step))
                for step, ended, invalid in zip(agent_steps, abnormal, invalid_arguments, strict=True)
                if ended
            }
        )
        raise ValueError(
            "a trajectory needs one or more agent steps to train; copied context steps and steps whose call ended "
            f"abnormally train nothing (finish reasons of the abnormal ends: {', '.join(reasons) or 'none'})"
        )
    if trained[0] == 0:
        raise ValueError("a trajectory needs a system or user step before its first trained agent step")
    return conversation, turns


def render_trajectory(template: ChatTemplate, trajectory: Mapping[str, Any]) -> tuple[RenderedTrajectory, ...]:
    """Render an ATIF trajectory with ``template`` as the serving engine rendered each call, in one or more segments.

    Each agent step that is not copied context trains, unless its call ended abnormally (``trained_turns``). An
    agent step with ``is_copied_context: true`` (ATIF's mark for a step copied from earlier context), or whose call
    ended abnormally, is context: it renders, and it trains nothing. The steps after the last trained turn train nothing
    and are left out.

    Each trained turn renders as its call did: the conversation before it with the generation prompt, then the turn,
    with the tools of that call and its ``chat_template_kwargs`` over the arguments of ``template``
    (``AgentTurn.settings``).
    A turn continues the segment of the turn before it when its call's prompt extends that segment's tokens. Else it
    starts a new segment, as with a template that drops earlier turns' reasoning. Each segment's loss mask covers
    the tokens after its first generation prompt (``RenderedTrajectory``). A template that renders each turn as a
    prefix of the whole conversation gives one segment.

    ``ValueError``: ``is_copied_context`` is not a boolean; the trajectory has no agent step that trains, or its first
    trained step has no step before it; or the chat template does not render a trained turn after its own generation
    prompt.
    """
    return trajectory_segments(template, trajectory, use_recorded_ids=False)


def recorded_reply(turns: Sequence[AgentTurn], template: ChatTemplate) -> SampledTokens | None:
    """The recorded tokens of the call whose turns are ``turns``, or None when the call trains on its text: when the
    scenario's own model did not answer it (``SourceCall.artifact_id``), when one of its turns does not train, or when
    it has no valid IDs of the template's vocabulary."""
    call, sampled = turns[-1].call, turns[-1].sampled
    if call is None or call.artifact_id is None or sampled is None or not all(turn.is_trained for turn in turns):
        return None
    return sampled if sampled.fits(template.vocabulary_size) else None


def replies(turns: Iterable[AgentTurn]) -> Iterator[list[AgentTurn]]:
    """``turns`` by the reply that they belong to, in order. A reply with several steps has one prompt and one
    completion in the record."""
    reply: list[AgentTurn] = []
    for turn in turns:
        reply.append(turn)
        if turn.call is None or turn.ends_reply:
            yield reply
            reply = []


def rendered_segment(tokens: list[int], spans: Sequence[tuple[int, int]], *, is_recorded: bool) -> RenderedTrajectory:
    """The segment ``tokens`` whose trained turns are at ``spans``, in order."""
    prompt_length = spans[0][0]
    loss_mask = [0] * (len(tokens) - prompt_length)
    for start, end in spans:
        loss_mask[start - prompt_length : end - prompt_length] = [1] * (end - start)
    return RenderedTrajectory(tokens, loss_mask, is_recorded)


class TrajectorySegments:
    """The segments of one trajectory, made from its trained replies in order.

    Values: ``finished`` are the segments that no later reply continues. ``spans`` are the trained turns of the open
    segment, each with its first and its last position in the tokens; empty before the first reply. Its tokens are
    ``recorded``, or the IDs of ``rendered`` when that is None. ``rendered`` holds the last rendered turn, so that the
    next one renders only what comes after it.
    Use: ``add_recorded`` or ``add_rendered`` for each reply, then ``all`` once.
    """

    def __init__(self) -> None:
        self.finished: list[RenderedTrajectory] = []
        self.spans: list[tuple[int, int]] = []
        self.recorded: SampledTokens | None = None
        self.rendered = PromptTokens()

    def finish(self, rendered: list[int]) -> None:
        """End the open segment; ``rendered`` are its tokens when it is not recorded."""
        if self.spans:
            is_recorded = self.recorded is not None
            tokens = rendered if self.recorded is None else self.recorded.tokens()
            self.finished.append(rendered_segment(tokens, self.spans, is_recorded=is_recorded))
        self.spans, self.recorded = [], None

    def add_recorded(self, sampled: SampledTokens) -> None:
        if self.recorded is None or not sampled.extends(self.recorded):
            self.finish(list(self.rendered.ids))
        self.recorded = sampled
        self.spans.append((sampled.prompt_length, sampled.length))

    def add_rendered(self, template: ChatTemplate, conversation: Sequence[Mapping[str, Any]], turn: AgentTurn) -> None:
        """Add ``turn`` rendered with the settings of its call; ``ValueError`` when ``template`` does not render it
        after its own generation prompt."""
        arguments, tools = turn.settings.arguments, turn.settings.tools
        call_template = template.with_arguments(arguments) if arguments else template
        earlier = call_template.render_next(self.rendered, conversation[: turn.position], tools, prompt=True)
        if earlier is not None or self.recorded is not None:
            self.finish(earlier or [])
        prompt_length = len(self.rendered.ids)
        prompt = call_template.render_next(self.rendered, conversation[: turn.position + 1], tools, prompt=False)
        if prompt is not None or len(self.rendered.ids) <= prompt_length:
            raise ValueError(
                "the chat template does not render each turn as a prefix extension of its generation prompt, "
                "so its agent turns cannot all train"
            )
        self.spans.append((prompt_length, len(self.rendered.ids)))

    def all(self) -> tuple[RenderedTrajectory, ...]:
        self.finish(self.rendered.ids)
        return tuple(self.finished)


def trajectory_segments(
    template: ChatTemplate, trajectory: Mapping[str, Any], *, use_recorded_ids: bool
) -> tuple[RenderedTrajectory, ...]:
    """The training segments of a trajectory; ``render_trajectory`` says which turns train and how each renders.

    With ``use_recorded_ids``, a reply of the scenario's own model trains on the token IDs that its call recorded, and
    does not render (``recorded_reply``). A reply continues the segment before it only when its prompt starts with all
    tokens of that segment and both come from the same source, so no segment mixes recorded and rendered tokens.
    ``ValueError``: as for ``render_trajectory``."""
    conversation, turns = agent_turns(trajectory)
    segments = TrajectorySegments()
    for reply in replies(turns):
        recorded = recorded_reply(reply, template) if use_recorded_ids else None
        if recorded is not None:
            segments.add_recorded(recorded)
            continue
        for turn in reply:
            if turn.is_trained:
                segments.add_rendered(template, conversation, turn)
    return segments.all()


@dataclass(frozen=True)
class TeacherRequest:
    """What a distillation teacher reads before the student's reply, as a sample's ``extra.reef.teacher`` holds it.

    Values: ``messages`` is None, for a teacher that reads the student's own sequence, or a list of chat messages
    that a chat template takes; ``tools`` is None or a list of tools; ``max_prompt_tokens`` and ``max_tokens`` are
    non-negative ints, 0 for no limit. The constructor checks the types.
    Purpose: a distillation recipe writes it into a sample (``as_json``); the training component reads it
    (``of_sample``) and renders the teacher sequence (``teacher_tokens``).
    """

    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    max_prompt_tokens: int = 0
    max_tokens: int = 0

    def __post_init__(self) -> None:
        if self.messages is not None and not isinstance(self.messages, list):
            raise ValueError("teacher messages must be a list or None")
        if self.tools is not None and not isinstance(self.tools, list):
            raise ValueError("teacher tools must be a list or None")
        for limit in (self.max_prompt_tokens, self.max_tokens):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("teacher token limits must be non-negative ints")

    def as_json(self) -> dict[str, Any]:
        """The JSON object of the request, as ``extra.reef.teacher``."""
        return {
            "messages": self.messages,
            "tools": self.tools,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_tokens": self.max_tokens,
        }

    @classmethod
    def of_sample(cls, sample: TrajectorySample) -> TeacherRequest | None:
        """The teacher request of ``sample``, or None for a sample that distils from no teacher."""
        teacher = sample.metadata.get("teacher")
        if teacher is None:
            return None
        if not isinstance(teacher, Mapping):
            raise ValueError("extra.reef.teacher must be an object")
        return cls(
            teacher.get("messages"),
            teacher.get("tools"),
            teacher.get("max_prompt_tokens", 0),
            teacher.get("max_tokens", 0),
        )

    def teacher_tokens(self, template: ChatTemplate, student: RenderedTrajectory) -> list[int] | None:
        """The teacher sequence of the rendered student: the student's tokens for ``messages`` None, else
        ``messages`` rendered with the generation prompt, cut to ``max_prompt_tokens``, then the student's reply
        tokens verbatim, so a teacher pass scores the student's own tokens; None when it is longer than
        ``max_tokens``."""
        if self.messages is None:
            tokens = list(student.tokens)
        else:
            prompt = template.render(self.messages, self.tools, prompt=True)
            if self.max_prompt_tokens:
                prompt = prompt[: self.max_prompt_tokens]
            tokens = [*prompt, *student.tokens[-len(student.loss_mask) :]]
        return None if self.max_tokens and len(tokens) > self.max_tokens else tokens


def teacher_candidates(sample: TrajectorySample) -> tuple[tuple[str, TeacherRequest], ...]:
    """The teacher candidates of ``sample`` (``extra.reef.teacher_candidates``): each a hint and the request that a
    teacher reads with it, as a list of ``{"hint", **TeacherRequest.as_json()}`` objects; empty when it names none.

    A recipe whose teacher reads one of several prompts, such as OpenClaw-RL's hint candidates, writes them; the
    training component renders each (``rendered_job_data``).
    """
    candidates = sample.metadata.get("teacher_candidates")
    if candidates is None:
        return ()
    if not isinstance(candidates, list) or not all(isinstance(candidate, Mapping) for candidate in candidates):
        raise ValueError("extra.reef.teacher_candidates must be a list of objects")
    return tuple(
        (
            str(candidate.get("hint", "")),
            TeacherRequest(
                candidate.get("messages"),
                candidate.get("tools"),
                candidate.get("max_prompt_tokens", 0),
                candidate.get("max_tokens", 0),
            ),
        )
        for candidate in candidates
    )


def recorded_template_arguments(sample: TrajectorySample) -> Mapping[str, Any]:
    """The ``chat_template_kwargs`` of the request of the last call that ``sample`` recorded (``extra.reef.records``),
    or none: the arguments with which the serving engine rendered that call over its own."""
    return last_call_arguments(sample.trajectory)


def last_call_arguments(trajectory: Mapping[str, Any]) -> Mapping[str, Any]:
    """``recorded_template_arguments`` of an ATIF document."""
    records = reef_extension(trajectory).get("records")
    return recorded_arguments(records[-1]) if isinstance(records, list) and records else {}


def needs_rendering(data: JobData) -> bool:
    """Whether ``data`` holds a trajectory sample without ``tokens``, which ``rendered_job_data`` renders."""
    return any(isinstance(sample, TrajectorySample) and not sample.training.get("tokens") for sample in data.samples)


def rendered_job_data(data: JobData, template: ChatTemplate) -> tuple[JobData, tuple[int, ...]]:
    """Return the tokenized samples and the indices of trajectories left out of the job.

    A reply of the scenario's own model trains on the token IDs that its call recorded. A reply without valid IDs, or
    of another model, renders from its text (``trajectory_segments``), and so does every reply of a sample that no
    model sampled (``policy_sampled``). A sample with a teacher renders from text, except when the teacher reads the
    student's own sequence, a model sampled the reply and a single call has ``return_token_ids``: that uses the
    recorded prompt and reply IDs, and missing or invalid IDs leave the sample out.

    A rendered sample gets ``tokens`` and ``loss_mask`` in its ``extra.reef.training`` and no log-probabilities: the
    training component computes them with its own weights. A trajectory that renders as ``n > 1`` segments becomes
    ``n`` consecutive samples, each with ``segment``: ``{"index": i, "count": n}`` with ``0 <= i < n``, and each with
    the trajectory's group, reward and records. Each recipe decides how its objective counts the segments. A sample
    with a teacher request (``TeacherRequest``) also gets its ``teacher_tokens``; one whose teacher sequence is longer
    than the request allows is left out, as is one with a segment longer than its ``extra.reef.max_tokens``, when it
    names a positive one. A sample with teacher candidates (``teacher_candidates``) gets ``teacher_candidates``: each
    candidate's hint and teacher sequence; a candidate whose request fails to render drops, and a sample whose
    candidates all drop is left out. A teacher reads one student reply, so a sample with a teacher request or teacher
    candidates that renders as several segments is left out. A trajectory with tokens, such as a task rollout of the
    component, and a task sample stay as they are. A teacher's request renders with the last request's
    ``chat_template_kwargs`` over the template's own arguments (``recorded_template_arguments``). Samples that share
    one document, as the times that a job trains one trajectory do (``read_job_data``), render once and share the
    result.
    """
    rendered = render_job_data(data, template)
    return rendered.data, tuple(rendered.left_out)


@dataclass(frozen=True)
class TokenSources:
    """Where the trained tokens of rendered samples come from.

    Values: each is a count of at least 0. ``recorded_tokens`` are the trained tokens that the engine recorded, and
    ``rendered_tokens`` those rendered from text. ``prompt_splits`` are the segments that started because a prompt did
    not extend the segment before it, which a change between the two sources does not count as.
    Purpose: ``render_job_data`` adds them up, and a training component reports them (``metrics``).
    """

    recorded_tokens: int = 0
    rendered_tokens: int = 0
    prompt_splits: int = 0

    @classmethod
    def of_segments(cls, segments: Sequence[RenderedTrajectory]) -> TokenSources:
        return cls(
            sum(sum(part.loss_mask) for part in segments if part.is_recorded),
            sum(sum(part.loss_mask) for part in segments if not part.is_recorded),
            sum(before.is_recorded == after.is_recorded for before, after in pairwise(segments)),
        )

    def __add__(self, other: TokenSources) -> TokenSources:
        return TokenSources(
            self.recorded_tokens + other.recorded_tokens,
            self.rendered_tokens + other.rendered_tokens,
            self.prompt_splits + other.prompt_splits,
        )

    def metrics(self) -> dict[str, int]:
        """The job metrics of these counts."""
        return {
            "trained_tokens_recorded": self.recorded_tokens,
            "trained_tokens_rendered": self.rendered_tokens,
            "prompt_split_segments": self.prompt_splits,
        }


@dataclass(frozen=True)
class RenderedSample:
    """The samples that one trajectory trains as, one for each segment, and where their tokens come from."""

    segments: tuple[TrajectorySample, ...]
    sources: TokenSources


@dataclass(frozen=True)
class RenderedJobData:
    """What ``render_job_data`` made of a job's data.

    Values: ``data`` holds the samples that train. ``left_out`` maps the index of each sample of the job that was left
    out, in increasing order, to the non-empty reason. ``sources`` counts the trained tokens of the samples that were
    rendered, by their source.
    Purpose: a training component trains ``data``, and says why the others do not train (``reasons``).
    """

    data: JobData
    left_out: Mapping[int, str]
    sources: TokenSources = field(default_factory=TokenSources)

    def reasons(self) -> str:
        """Each distinct reason with its number of samples, the most frequent first."""
        return "; ".join(f"{reason} ({count})" for reason, count in Counter(self.left_out.values()).most_common())


def render_job_data(data: JobData, template: ChatTemplate) -> RenderedJobData:
    """``rendered_job_data`` with the reason of each trajectory that is left out, which it also logs."""
    samples: list[Sample] = []
    left_out: dict[int, str] = {}
    # The samples of ``data`` keep each document alive, so an ID names one document during the call.
    uses = Counter(id(sample.trajectory) for sample in data.samples if isinstance(sample, TrajectorySample))
    shared: dict[int, RenderedSample | str] = {}
    sources = TokenSources()
    for index, sample in enumerate(data.samples):
        if not isinstance(sample, TrajectorySample) or sample.training.get("tokens"):
            samples.append(sample)
            continue
        document = id(sample.trajectory)
        rendered = shared[document] if document in shared else samples_or_reason(sample, template)
        if uses[document] > 1:
            shared[document] = rendered
        if isinstance(rendered, str):
            left_out[index] = rendered
        else:
            records = sample.source_agent_record_ids
            sources += rendered.sources
            samples.extend(
                replace(segment, group_id=sample.group_id, source_agent_record_ids=records)
                for segment in rendered.segments
            )
    result = RenderedJobData(JobData(data.data_id, tuple(samples), request=data.request), left_out, sources)
    if left_out:
        logger.warning(
            "job data %s: %d of %d samples do not train: %s",
            data.data_id,
            len(left_out),
            len(data.samples),
            result.reasons(),
        )
    return result


def sampled_student_sequence(trajectory: Mapping[str, Any]) -> RenderedTrajectory:
    """One recorded call's prompt and reply, by the token IDs that the engine returned.

    A token limit or stop string leaves a genuine sampled prefix. Using its IDs avoids adding a closing tag or a stop
    token. ``SampleLeftOutError``: the call failed, or its record is ambiguous or incomplete.
    """
    steps = trajectory.get("steps")
    if (
        not isinstance(steps, list)
        or len(steps) < 2
        or any(not isinstance(step, Mapping) or not isinstance(step.get("source"), str) for step in steps)
        or steps[-1]["source"] != "agent"
        or steps[-1].get("is_copied_context", False) is not False
        or any(step["source"] == "agent" and step.get("is_copied_context") is not True for step in steps[:-1])
    ):
        raise SampleLeftOutError("the call asked for token IDs, and its trajectory does not end in its one reply")
    reply = steps[-1]
    reason = step_finish_reason(reply)
    if reason in ABNORMAL_FINISH_REASONS and reason not in SAMPLED_PREFIX_FINISH_REASONS:
        raise SampleLeftOutError(f"the sampled reply ended abnormally (finish reason: {reason})")
    sampled = sampled_tokens(steps)[-1]
    if sampled is None:
        raise SampleLeftOutError("the call asked for token IDs, and its record has no valid ones")
    return RenderedTrajectory(sampled.tokens(), [1] * (sampled.length - sampled.prompt_length), is_recorded=True)


def samples_or_reason(sample: TrajectorySample, template: ChatTemplate) -> RenderedSample | str:
    """The ``rendered_samples`` of ``sample``, or the reason why it is left out. Only the text stays: the
    error would keep the tokens of its frames alive while ``render_job_data`` shares the result."""
    try:
        return rendered_samples(sample, template)
    except SampleLeftOutError as exc:
        return str(exc)


def rendered_samples(sample: TrajectorySample, template: ChatTemplate) -> RenderedSample:
    """The samples of ``sample`` rendered with ``template``, one for each segment; ``SampleLeftOutError`` when it is
    left out (``rendered_job_data``)."""
    arguments = recorded_template_arguments(sample)
    sample_template = template.with_arguments(arguments) if arguments else template
    teacher = TeacherRequest.of_sample(sample)
    candidates = teacher_candidates(sample)
    records = sample.metadata.get("records")
    # The sampled IDs are the student's own tokens: they apply when every teacher of the sample reads the student's
    # own sequence, the singular teacher or each candidate, so the teacher scores exactly what the student sampled.
    requests = [teacher] if teacher is not None else [request for _, request in candidates]
    own_sequence = bool(requests) and all(request.messages is None for request in requests)
    use_sampled_ids = False
    if own_sequence and sample.policy_sampled and isinstance(records, list) and len(records) == 1:
        try:
            payload = recorded_payloads(sample)[0]
        except ValueError as exc:
            raise SampleLeftOutError(str(exc)) from exc
        use_sampled_ids = payload.get("return_token_ids") is True
    if use_sampled_ids:
        segments: tuple[RenderedTrajectory, ...] = (sampled_student_sequence(sample.trajectory),)
    else:
        try:
            segments = trajectory_segments(
                template, sample.trajectory, use_recorded_ids=not requests and sample.policy_sampled
            )
        except ValueError as exc:
            raise SampleLeftOutError(str(exc)) from exc
    sources = TokenSources.of_segments(segments)
    max_tokens = sample.metadata.get("max_tokens")
    if isinstance(max_tokens, int) and max_tokens > 0 and any(len(part.tokens) > max_tokens for part in segments):
        raise SampleLeftOutError(f"the rendered trajectory is longer than its max_tokens, {max_tokens}")
    if len(segments) > 1:
        if teacher is not None or candidates:
            raise SampleLeftOutError("a teacher reads one reply, and the trajectory renders as several segments")
        marked = (
            sample.with_training(
                tokens=part.tokens, loss_mask=part.loss_mask, segment={"index": index, "count": len(segments)}
            )
            for index, part in enumerate(segments)
        )
        return RenderedSample(tuple(marked), sources)
    (rendered,) = segments
    fields: dict[str, Any] = {"tokens": rendered.tokens, "loss_mask": rendered.loss_mask}
    if teacher is not None:
        teacher_tokens = teacher.teacher_tokens(sample_template, rendered)
        if teacher_tokens is None:
            raise SampleLeftOutError(f"the teacher sequence is longer than its max_tokens, {teacher.max_tokens}")
        fields["teacher_tokens"] = teacher_tokens
    if candidates:
        rendered_candidates = []
        failures: Counter[str] = Counter()
        for hint, request in candidates:
            # A candidate whose prompt the template cannot render drops, as a failed hint does.
            try:
                candidate_tokens = request.teacher_tokens(sample_template, rendered)
            except ValueError as exc:
                failures[str(exc)] += 1
                continue
            if candidate_tokens is None:
                failures[f"its sequence is longer than its max_tokens, {request.max_tokens}"] += 1
            else:
                rendered_candidates.append({"hint": hint, "teacher_tokens": candidate_tokens})
        if not rendered_candidates:
            causes = "; ".join(f"{cause} ({count})" for cause, count in failures.most_common())
            raise SampleLeftOutError(f"no teacher candidate can be used: {causes}")
        fields["teacher_candidates"] = rendered_candidates
    return RenderedSample((sample.with_training(**fields),), sources)


__all__ = [
    "ChatTemplate",
    "RenderedTrajectory",
    "TeacherRequest",
    "TokenizerChatTemplate",
    "flatten_content",
    "merge_leading_system",
    "needs_rendering",
    "normalize_messages_for_template",
    "normalize_tool_call",
    "recorded_template_arguments",
    "render_trajectory",
    "rendered_job_data",
    "teacher_candidates",
    "trained_turns",
    "trajectory_tools",
]
