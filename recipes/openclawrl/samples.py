"""Samples: what recorded traffic becomes in OpenClaw-RL, one judged turn as one sample.

The agent sends no report. The method reads its whole signal from the model calls that Reef records. The samples
service gives each record to the stage of ``OpenClawRLSamples`` in store order. The stage of the base class
``JudgedSamples`` (``JudgedStage``, ``reef.samples.judging``) holds each record until its judgment is ready. The method is three steps, which this
file holds in this order:

1. ``OpenClawRLJudging.observe``, for each record: find the session of a main turn (``sessions.py``). The next
   request of the session holds the turn's next state: the user's next message, or the result of a tool. When
   that request arrives, the turn before it goes to the judge.
2. ``OpenClawRLJudging.judge``, on the stage's PRM worker: the judge model reads the turn's reply and its next
   state (``prm.py``). The judge is a process reward model (PRM) on its own SGLang server. Its votes give the
   turn a score of +1, -1 or 0, and hindsight hints: what the next state shows would have improved the reply.
3. ``OpenClawRLSamples.make_sample``: a judged turn becomes one trajectory sample. Its reward is the score. Its
   teacher candidates are the turn's request with one accepted hint each. The frozen teacher reads them on the GPU
   workers (``slime/teacher.py``).

A turn trains when the judge scores it +1 or -1, or accepts a hint. Without ``prm_url`` the stage only finds
sessions: nothing is judged, and nothing trains.

No proxy and no judgment on the wire: the method derives every judgment
from the traffic the agent already produces. Correlation prefers a
harness-stamped ``x-reef-tag-session`` and falls back to trace matching,
which holds only for agents that resend their transcript each turn.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from recipes.openclawrl.prm import (
    PRMJudge,
    ResponseRenderer,
    append_hint_to_messages,
    collect_hint_candidates,
    render_response_fallback,
)
from recipes.openclawrl.sessions import DEFAULT_MAX_SESSIONS, CorrelationWarnings, SessionIndex
from recipes.openclawrl.turns import (
    TurnJob,
    TurnJudgment,
    main_turn_message,
    session_tag,
    turn_job,
    turn_request_messages,
)
from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.records_types import AgentRecord, RequestType
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import TeacherRequest, trajectory_tools
from reef.execution.jobs import BackgroundJobWorker
from reef.samples import JudgedSamples, JudgedStage, RecordJudging
from reef.samples.context import PipelineContext
from reef.train.types import TrajectorySample


@dataclass(frozen=True)
class OpenClawRLJudgingSettings(PluginSettings):
    """The settings of ``OpenClawRLSamples``, which a deployment sets under ``recipe.samples``: session correlation
    and the PRM judge.

    An empty ``prm_url`` is correlate-only mode: sessions resolve, nothing is
    judged, and nothing trains.
    """

    session_ttl_s: float = config_option(900.0, help="The idle time in seconds before a session expires.")
    # The trace-matching fallback opens one session for each request that it
    # cannot match, so without a ceiling an unmatched client grows the table
    # with the request rate for a whole TTL.
    max_open_sessions: int = config_option(
        DEFAULT_MAX_SESSIONS, help="The live sessions, at most; the least recently active are evicted above it."
    )
    prm_url: str = config_option("", help="The PRM's SGLang server; empty is correlate-only mode.")
    prm_tokenizer_path: str = config_option("", help="The PRM's tokenizer. Required when prm_url is set.")
    prm_m: int = config_option(3, help="The judge votes for each turn.")
    prm_temperature: float = config_option(0.6, help="The judge sampling temperature.")
    prm_max_tokens: int = config_option(8192, help="The judge generation budget in tokens.")
    prm_timeout_s: float = config_option(120.0, help="The timeout of one judge call in seconds.")
    prm_concurrency: int = config_option(8, help="The turns judged at the same time.")
    prm_max_hint_candidates: int = config_option(3, help="The hint candidates collected for each turn, at most.")

    def __post_init__(self) -> None:
        if self.session_ttl_s <= 0:
            raise ValueError("session_ttl_s must be positive")
        if self.max_open_sessions <= 0:
            raise ValueError("max_open_sessions must be positive")
        if self.prm_url.strip() and not self.prm_tokenizer_path.strip():
            raise ValueError("OpenClaw-RL judging requires prm_tokenizer_path next to prm_url")
        if self.prm_m <= 0:
            raise ValueError("prm_m must be positive")
        if self.prm_temperature < 0:
            raise ValueError("prm_temperature must be non-negative")
        if self.prm_max_tokens <= 0:
            raise ValueError("prm_max_tokens must be positive")
        if self.prm_timeout_s <= 0:
            raise ValueError("prm_timeout_s must be positive")
        if self.prm_concurrency <= 0:
            raise ValueError("prm_concurrency must be positive")
        if self.prm_max_hint_candidates <= 0:
            raise ValueError("prm_max_hint_candidates must be positive")


def prm_clients(settings: OpenClawRLJudgingSettings) -> tuple[Any, Any]:
    """The PRM judge and the response renderer that ``settings`` describe.

    Without ``prm_url`` both are ``None``: correlate-only mode.
    """
    url = settings.prm_url.strip()
    if not url:
        return None, None
    tokenizer_path = settings.prm_tokenizer_path.strip()
    prm = PRMJudge(
        generate_url=url.rstrip("/") + "/generate",
        tokenizer_path=tokenizer_path,
        m=settings.prm_m,
        temperature=settings.prm_temperature,
        max_tokens=settings.prm_max_tokens,
        timeout_s=settings.prm_timeout_s,
    )
    return prm, ResponseRenderer(tokenizer_path)


class OpenClawRLJudging(RecordJudging):
    """Steps 1 and 2 of the method: turns judged by their next state; terminal exclusions mirror upstream.

    Side calls, retried turns, session-final turns, and reports retire
    terminal instead of ever being judged. ``clients`` (PRM judge, renderer)
    overrides the configured clients for tests.
    """

    def __init__(self, settings: OpenClawRLJudgingSettings, clients: tuple[Any, Any] | None = None) -> None:
        self.prm, self.renderer = clients if clients is not None else prm_clients(settings)
        self.max_hint_candidates = settings.prm_max_hint_candidates
        self.index = SessionIndex(settings.session_ttl_s, max_sessions=settings.max_open_sessions)
        # Correlation reports itself through the log, not the record file:
        # the failure worth catching is "nothing ever bound", and a run in
        # that state never produces the batch that would write a line.
        self.correlation_warnings = CorrelationWarnings()
        # What the judge actually saw, since the jobs class last wrote the PRM record file.
        self.judged: collections.Counter[str] = collections.Counter()

    def observe(self, item: AgentRecord, now: float, stage: JudgedStage) -> None:
        """Step 1, for each record: the session of a main turn, and the turn that just got its next state.

        Runs on the thread that reads the records and must not block. ``stage`` gives the verbs: ``retire`` a
        record that never trains, ``dispatch`` a turn to the judging worker, ``track`` a turn that waits.
        """
        # 1. The stage has caught up: expiry ran before this read, so an
        #    expired session can never capture this request as its successor.
        # 2. Reports never train here; owning them keeps the store
        #    compactable (nothing else would ever release them).
        if item.request_type is not RequestType.INFERENCE:
            stage.retire(item.agent_record_id)
            return
        # 3. Side calls (titles, compaction — no tools) never train.
        payload = item.payload
        if main_turn_message(payload) is None:
            stage.retire(item.agent_record_id)
            return
        # 4. Correlate into a session: a retry is terminal; the request that
        #    follows a turn delivers its next state — send that turn to the
        #    judging worker. A harness-stamped ``session`` tag names the
        #    conversation outright; without one this falls back to trace
        #    matching, which only holds for agents that resend their whole
        #    transcript every turn. Every main turn is judged against
        #    whatever arrived next — a tool result is a next state, and its
        #    role is an input to the judge rather than a filter.
        observation = self.index.observe(
            item.agent_record_id,
            turn_request_messages(payload),
            now,
            session_tag=session_tag(payload),
        )
        if observation.duplicate:
            stage.retire(item.agent_record_id)
            return
        if observation.binding is not None:
            record = stage.tracked_record(observation.binding.receipt)
            if record is not None:
                stage.dispatch(turn_job(record, observation.binding))
        # 5. This turn now awaits its own next state.
        stage.track(item)

    async def judge(self, job: TurnJob) -> TurnJudgment:
        """Step 2, on the judging worker: the PRM's score and hints for one turn with its next state.

        Upstream combine dispatch: evaluative and directive judges per turn.

        ┌────────────────┬──────────────┬──────────────────────────────────┐
        │ hint accepted? │ eval = ±1?   │ judgment                         │
        ├────────────────┼──────────────┼──────────────────────────────────┤
        │ yes            │ yes          │ score=eval + teacher signal      │
        │ yes            │ no           │ score=0.0 + teacher signal       │
        │ no             │ yes          │ score=eval + un-enhanced anchor  │
        │ no             │ no           │ terminal                         │
        └────────────────┴──────────────┴──────────────────────────────────┘

        Runs on the judging worker's thread, never the trainer's. The
        un-enhanced anchor is upstream's RL-only convention
        (``teacher_tokens_candidates = [un_enhanced]``): every RL sample
        carries the frozen PRM's log-probs under the PLAIN prompt as a
        single OPD candidate, so the distillation term keeps pulling the
        policy toward the frozen base distribution on its top-K.
        """
        # 1. The judges and teacher see the same text upstream does: the
        #    chat-template re-render of the FULL assistant turn (reasoning +
        #    content + native tool calls); the visible render is the fallback.
        response_text = None
        if self.renderer is not None:
            response_text = await asyncio.to_thread(
                self.renderer.render,
                list(job.request_messages),
                dict(job.response_message),
                tools=job.request_tools,
            )
        response_text = response_text or render_response_fallback(job.response_message)
        # 2. Both PRM judges vote.
        eval_score, hint_votes = await asyncio.gather(
            self.prm.evaluate(response_text, job.next_state_text, job.next_state_role),
            self.prm.evaluate_hint_votes(response_text, job.next_state_text, job.next_state_role),
        )
        # 3. The accepted hindsight hints, shortest first, capped.
        candidates = collect_hint_candidates(hint_votes, max_cand=self.max_hint_candidates)
        # 4. Every candidate ships as a hint-enhanced REQUEST, which the
        #    training component renders into upstream's
        #    ``teacher_tokens_candidates`` (the enhanced prompt's tokens, then
        #    the student's reply tokens verbatim) for the train actor's
        #    Megatron teacher pass; an RL-only turn ships the un-enhanced
        #    anchor, whose teacher reads the student's own sequence.
        messages = list(job.request_messages)
        teacher_cands: list[dict[str, Any]] = []
        if candidates and messages:
            teacher_cands = [
                {"hint": candidate, "messages": append_hint_to_messages(messages, candidate)}
                for candidate in candidates
            ]
        if not teacher_cands and eval_score in (1.0, -1.0):
            teacher_cands.append({"hint": "", "messages": None})
        # 5. The dispatch table decides.
        has_rl = eval_score in (1.0, -1.0)
        self.judged[f"next_state:{job.next_state_role}"] += 1
        self.judged[f"eval:{eval_score:+.0f}" if has_rl else "eval:0"] += 1
        self.judged["hint_accepted" if candidates else "hint_declined"] += 1
        self.judged["anchor_only" if (not candidates and teacher_cands) else "teacher_cands"] += 1
        if not has_rl and not teacher_cands:
            self.judged["declined"] += 1
            return TurnJudgment(job.receipt)
        return TurnJudgment(job.receipt, score=eval_score if has_rl else 0.0, teacher_cands=tuple(teacher_cands))

    def expire(self, now: float) -> tuple[str, ...]:
        """Sessions idle past the TTL are over: drop them from the index and
        retire the turn each was still holding.

        Only a session's newest turn is ever unbound — every earlier one was
        dispatched the moment its successor arrived — so what comes back is
        one turn per dead session, a turn whose next state will never come.
        Without this the index would grow for the life of the process and
        those records would stay protected from compaction forever.
        """
        retired = self.index.expire(now)
        self.correlation_warnings.warn(self.index.stats, now)
        return retired


class OpenClawRLSamples(JudgedSamples):
    """Step 3 of the method, and the samples class whose stage runs all three: one judged turn becomes one sample.

    The sample is the turn's call as an ATIF trajectory, whose reply trains, with its teacher candidates in
    ``extra.reef.teacher_candidates`` (``reef.core.trajectory.rendering.teacher_candidates``). Every trained sample carries
    at least one teacher candidate; a declined or candidate-less judgment retires the turn. The training component
    renders the sample and its candidates, and the actor computes the student's top-K.

    Values: ``settings`` is the stage's ``OpenClawRLJudgingSettings``. ``openclawrl_judging`` is the judging of
    steps 1 and 2. ``worker`` runs its ``judge`` in the background, ``prm_concurrency`` turns at a time, or is
    None: then nothing is judged.
    Purpose: ``OpenClawRLRecipe.samples`` names it. The stage has a constructor of its own because it holds live
    objects: the PRM's clients and the judging worker. Without a ``worker``, the stage starts one when the settings
    name a PRM judge. ``worker`` and ``clients`` (PRM judge, renderer) replace the configured ones in tests.
    """

    settings_type: ClassVar[type[OpenClawRLJudgingSettings]] = OpenClawRLJudgingSettings

    def __init__(
        self,
        settings: OpenClawRLJudgingSettings,
        *,
        worker: BackgroundJobWorker | None = None,
        clients: tuple[Any, Any] | None = None,
    ) -> None:
        self.settings = settings
        #: The judging that the job data reads for the PRM record file.
        self.openclawrl_judging = OpenClawRLJudging(settings, clients)
        if worker is None and self.openclawrl_judging.prm is not None:
            worker = BackgroundJobWorker(
                self.openclawrl_judging, thread_name="openclawrl-judging", concurrency=settings.prm_concurrency
            )
        super().__init__(self.openclawrl_judging, worker)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        return cls(cls.settings_type.parse(config, plugin_class=cls))

    def make_sample(self, record: AgentRecord, judgment: TurnJudgment) -> TrajectorySample | None:
        """Step 3: the sample of one judged turn, or None for a turn that does not train."""
        # 1. A declined judgment never trains. (Narrow on the score itself.)
        if judgment.score is None:
            return None
        # 2. Every trained sample carries at least one teacher candidate — upstream constructs one per sample by
        #    design (RL-only turns get the anchor), so a candidate-less judgment means candidate construction failed
        #    and the turn retires instead of training a shape the reference never produces.
        if not judgment.teacher_cands:
            return None
        # 3. The turn's call, whose reply trains; the training component renders it and each candidate, and the
        #    actor computes the student's top-K from the weights the step starts from.
        sample = make_trajectory((record,), judgment.score)
        tools = trajectory_tools(sample.trajectory)
        candidates = [
            {"hint": str(candidate.get("hint", "")), **TeacherRequest(candidate.get("messages"), tools).as_json()}
            for candidate in judgment.teacher_cands
        ]
        return sample.with_metadata(teacher_candidates=candidates)


__all__ = ["OpenClawRLJudging", "OpenClawRLJudgingSettings", "OpenClawRLSamples", "prm_clients"]
