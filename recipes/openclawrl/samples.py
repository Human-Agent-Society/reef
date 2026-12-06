"""Samples: what recorded traffic becomes in OpenClaw-RL, one judged turn as one sample.

The agent sends no report. The method reads its whole signal from the model calls that Reef records. The samples
service gives each record to the stage of ``OpenClawRLSamples``, a ``TrajectorySamples``, in store order. The method
is three steps, which this file holds in this order:

1. ``OpenClawRLSamples.follows`` and ``run_ends_after``, for each record: each main turn is a run that ends when the
   turn after it arrives. The next request holds the turn's next state: the user's next message, or the result of a
   tool. The turn after is the one that names it in ``x-reef-parent``, else the next turn of its
   ``x-reef-tag-session`` session (``sessions.py``), else the turn whose messages continue it.
2. ``OpenClawRLJudging.judge``, on the stage's PRM worker (``judge_job``): the judge model reads the turn's reply and
   its next state (``prm.py``). The judge is a process reward model (PRM) on its own SGLang server. Its votes give
   the turn a score of +1, -1 or 0, and hindsight hints: what the next state shows would have improved the reply.
3. ``OpenClawRLSamples.trajectory_sample``: a judged turn becomes one trajectory sample. Its reward is the score.
   Its teacher candidates are the turn's request with one accepted hint each. The frozen teacher reads them on the
   GPU workers (``slime/teacher.py``).

A turn trains when the judge scores it +1 or -1, or accepts a hint. Without ``prm_url`` the stage only finds
next states: nothing is judged, and nothing trains.

No proxy and no judgment on the wire: the method derives every judgment from the traffic the agent already
produces. An agent that keeps or rewrites its history locally links no turn by content, so it sends ``x-reef-parent``
or ``x-reef-tag-session``.
"""

from __future__ import annotations

import asyncio
import collections
import time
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
from recipes.openclawrl.sessions import DEFAULT_MAX_SESSIONS, CorrelationWarnings, SessionTags, Stats, request_key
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
from reef.core.records_types import AgentRecord
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.index import declared_parent
from reef.core.trajectory.rendering import TeacherRequest, trajectory_tools
from reef.execution.jobs import BackgroundJobRunner, BackgroundJobWorker, SupportsReceipt
from reef.samples import TrajectorySamples
from reef.samples.context import PipelineContext
from reef.samples.trajectories import TrajectorySet
from reef.train.types import TrajectorySample


@dataclass(frozen=True)
class OpenClawRLJudgingSettings(PluginSettings):
    """The settings of ``OpenClawRLSamples``, which a deployment sets under ``recipe.samples``: how long a turn waits
    for its next state, and the PRM judge.

    An empty ``prm_url`` is correlate-only mode: turns find their next state, nothing is
    judged, and nothing trains.
    """

    session_ttl_s: float = config_option(
        900.0, help="The time in seconds that a turn waits for its next state, and that a tagged session stays open."
    )
    max_open_sessions: int = config_option(
        DEFAULT_MAX_SESSIONS,
        help="The live x-reef-tag-session sessions, at most; the least recently active are evicted above it.",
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


class OpenClawRLJudging(BackgroundJobRunner):
    """Step 2 of the method, and what correlation counts: the PRM's judgment of a turn by its next state.

    ``clients`` (PRM judge, renderer) overrides the configured clients for tests. ``tags`` follows the turns of tagged
    sessions (``SessionTags``). ``judged`` counts what the judge saw since the jobs class last wrote the PRM record
    file; ``stats`` counts correlation for the whole run.
    """

    def __init__(self, settings: OpenClawRLJudgingSettings, clients: tuple[Any, Any] | None = None) -> None:
        self.prm, self.renderer = clients if clients is not None else prm_clients(settings)
        self.max_hint_candidates = settings.prm_max_hint_candidates
        self.tags = SessionTags(settings.session_ttl_s, max_sessions=settings.max_open_sessions)
        # Correlation reports itself through the log, not the record file:
        # the failure worth catching is "nothing ever bound", and a run in
        # that state never produces the batch that would write a line.
        self.correlation_warnings = CorrelationWarnings()
        self.counts: collections.Counter[str] = collections.Counter()
        # What the judge actually saw, since the jobs class last wrote the PRM record file.
        self.judged: collections.Counter[str] = collections.Counter()

    @property
    def stats(self) -> Stats:
        """Correlation counters since this judging was built."""
        return Stats(
            tagged=self.counts["tagged"],
            untagged=self.counts["untagged"],
            bound=self.counts["bound"],
            dropped_unbound=self.counts["dropped_unbound"],
            evicted=self.tags.evicted,
        )

    def count(self, name: str) -> None:
        """Count one correlation event, and say out loud when correlation produces nothing."""
        self.counts[name] += 1
        self.correlation_warnings.warn(self.stats, time.monotonic())

    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        """Run one job on the worker: the judgment of one turn."""
        if not isinstance(job, TurnJob):
            raise TypeError(f"OpenClaw-RL judges turn jobs, not {type(job).__name__}")
        return await self.judge(job)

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


class OpenClawRLSamples(TrajectorySamples):
    """The samples class of the method: each main turn is a run that ends when its next turn arrives, the PRM judges it
    by the next turn's trailing message (its next state), and one judged turn becomes one sample.

    A main turn is a call that ships its toolset, or that the harness declares main (``main_turn_message``); a side
    call (a title, a compaction summary) and a report end at once. The turn that a turn follows is, in this order: the
    turn that it names in ``x-reef-parent``; the newest turn of its ``x-reef-tag-session`` session, for a harness that
    rewrites its transcript; else the turn that its messages continue (``reef.core.trajectory.index``). A turn whose
    request repeats the turn before it is a client retry, and so is not its next state: in a tagged session the first
    turn keeps the slot and the retry ends without a sample; without a tag the retry takes the original's place. A
    request that only adds the turn's own reply is no next state either: a turn is never judged against its own
    reply. A turn that gets no next state within ``session_ttl_s`` ends without a sample.

    The sample is the turn's call as an ATIF trajectory, whose reply trains, with its teacher candidates in
    ``extra.reef.teacher_candidates`` (``reef.core.trajectory.rendering.teacher_candidates``). Every trained sample
    carries at least one teacher candidate; a declined or candidate-less judgment retires the turn. The training
    component renders the sample and its candidates, and the actor computes the student's top-K.

    Values: ``settings`` is the stage's ``OpenClawRLJudgingSettings``. ``openclawrl_judging`` is the judging of
    step 2 and the correlation counters. ``worker`` runs its ``judge`` in the background, ``prm_concurrency`` turns
    at a time, or is None: then nothing is judged. ``retries`` holds the tagged turns that retry the turn before, and
    ``followed`` the turns that are the next state of a bound turn.
    Purpose: ``OpenClawRLRecipe.samples`` names it. The class has a constructor of its own because it holds live
    objects: the PRM's clients and the judging worker. Without a ``worker``, it starts one when the settings name a
    PRM judge. ``worker`` and ``clients`` (PRM judge, renderer) replace the configured ones in tests.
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
        self.trajectory_idle_seconds = settings.session_ttl_s
        #: The judging that the job data reads for the PRM record file.
        self.openclawrl_judging = OpenClawRLJudging(settings, clients)
        if worker is None and self.openclawrl_judging.prm is not None:
            worker = BackgroundJobWorker(
                self.openclawrl_judging, thread_name="openclawrl-judging", concurrency=settings.prm_concurrency
            )
        self.worker = worker
        self.retries: set[str] = set()
        #: The turns that are the next state of a bound turn, until they end.
        self.followed: set[str] = set()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        return cls(cls.settings_type.parse(config, plugin_class=cls))

    def admits(self, record: AgentRecord) -> bool:
        """Step 1: only a main turn is a run; a side call never trains."""
        return main_turn_message(record.payload) is not None

    def follows(self, record: AgentRecord) -> str | None:
        """Step 1: the turn that ``record`` follows when its messages need not continue it: the turn that it names,
        else the newest turn of its tagged session. A tagged retry follows nothing."""
        named = declared_parent(record.payload)
        tag = session_tag(record.payload)
        self.openclawrl_judging.count("tagged" if tag else "untagged")
        if tag is None:
            return named
        previous, retry = self.openclawrl_judging.tags.follow(
            tag, record.agent_record_id, turn_request_messages(record.payload), time.monotonic()
        )
        if retry:
            self.retries.add(record.agent_record_id)
            return None
        return named or previous

    def next_state(self, turn: AgentRecord, next_call: AgentRecord | None) -> AgentRecord | None:
        """``next_call`` when it gives ``turn`` its next state, else None: a retry repeats the turn's request, and an
        extension that only adds the turn's own reply has no next state."""
        if next_call is None or turn.agent_record_id in self.retries:
            return None
        key, following = request_key(turn_request_messages(turn.payload)), request_key(
            turn_request_messages(next_call.payload)
        )
        if following == key or (following[:-1] == key and following[-1:] and following[-1][0] == "assistant"):
            return None
        return next_call

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float:
        """A turn ends as its next state arrives, and a tagged retry at once; one that gets no next state ends after
        ``session_ttl_s``."""
        if last_call.agent_record_id in self.retries or self.next_state(last_call, next_call) is not None:
            return 0.0
        return self.settings.session_ttl_s

    def judge_job(self, run: TrajectorySet, next_call: AgentRecord | None) -> SupportsReceipt | None:
        """Step 2: the PRM's job for the turn and its next state, or None for a turn that got no next state. A turn
        that ends unbound, and that was no turn's next state either, bound nothing at all: correlation counts it
        apart from a conversation's ordinary last turn."""
        turn = run.calls[-1]
        if turn.agent_record_id in self.retries:
            self.retries.discard(turn.agent_record_id)
            return None
        following = self.next_state(turn, next_call)
        if following is None:
            if turn.agent_record_id not in self.followed:
                self.openclawrl_judging.count("dropped_unbound")
            self.followed.discard(turn.agent_record_id)
            return None
        self.followed.discard(turn.agent_record_id)
        self.followed.add(following.agent_record_id)
        self.openclawrl_judging.count("bound")
        return turn_job(turn, following)

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        """Step 3: the sample of one judged turn, or None for a turn that does not train."""
        judgment = record_set.judgment
        # 1. A turn without a judgment, or with a declined one, never trains. (Narrow on the score itself.)
        if not isinstance(judgment, TurnJudgment) or judgment.score is None:
            return None
        # 2. Every trained sample carries at least one teacher candidate — upstream constructs one per sample by
        #    design (RL-only turns get the anchor), so a candidate-less judgment means candidate construction failed
        #    and the turn retires instead of training a shape the reference never produces.
        if not judgment.teacher_cands:
            return None
        # 3. The turn's call, whose reply trains; the training component renders it and each candidate, and the
        #    actor computes the student's top-K from the weights the step starts from.
        sample = make_trajectory(record_set.calls[-1:], judgment.score)
        tools = trajectory_tools(sample.trajectory)
        candidates = [
            {"hint": str(candidate.get("hint", "")), **TeacherRequest(candidate.get("messages"), tools).as_json()}
            for candidate in judgment.teacher_cands
        ]
        return sample.with_metadata(teacher_candidates=candidates)


__all__ = ["OpenClawRLJudging", "OpenClawRLJudgingSettings", "OpenClawRLSamples", "prm_clients"]
