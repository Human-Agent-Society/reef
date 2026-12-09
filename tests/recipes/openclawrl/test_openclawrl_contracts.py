"""OpenClaw-RL method tests: hint judging, dispatch, combine feed."""

from __future__ import annotations

import asyncio

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.trajectories import recorded_trajectory

from recipes.openclawrl.jobs import OpenClawRLJobData, OpenClawRLJobSettings
from recipes.openclawrl.prm import (
    append_hint_to_messages,
    build_hint_judge_messages,
    collect_hint_candidates,
    parse_hint_judgment,
)
from recipes.openclawrl.samples import OpenClawRLJudgingSettings, OpenClawRLSamples
from recipes.openclawrl.turns import TurnJob
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.trajectory.atif import source_record_id
from reef.core.trajectory.rendering import rendered_job_data
from reef.train.types import JobData

pytestmark = pytest.mark.unit


class TestHintJudging:
    def test_parse_positive_with_hint(self):
        score, hint = parse_hint_judgment(
            "Thinking...\\boxed{1}\n[HINT_START]Use plain prose, no bullet lists.[HINT_END]"
        )
        assert score == 1
        assert hint == "Use plain prose, no bullet lists."

    def test_parse_negative_has_no_hint(self):
        score, hint = parse_hint_judgment("nah \\boxed{-1}")
        assert score == -1
        assert hint == ""

    def test_parse_garbage_is_none(self):
        assert parse_hint_judgment("no decision here") == (None, "")

    def test_collect_candidates_keeps_substantive_accepted_hints_shortest_first(self):
        votes = [
            {"score": 1, "hint": "short tip"},  # <= 10 chars: not substantive
            {"score": 1, "hint": "a much longer, information-dense hint"},
            {"score": -1, "hint": "ignored because negative"},
            {"score": 1, "hint": "medium-size hint text"},
            {"score": 1, "hint": "medium-size hint text"},  # duplicate
        ]
        assert collect_hint_candidates(votes) == [
            "medium-size hint text",
            "a much longer, information-dense hint",
        ]

    def test_collect_candidates_caps_at_max_cand(self):
        votes = [{"score": 1, "hint": f"hint number {n} with substance"} for n in range(5)]
        assert len(collect_hint_candidates(votes, max_cand=2)) == 2

    def test_collect_candidates_empty_when_no_positive(self):
        assert collect_hint_candidates([{"score": -1, "hint": "x" * 40}]) == []

    def test_append_hint_targets_last_user_message(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
        enhanced = append_hint_to_messages(messages, "keep all steps")
        assert enhanced[3]["content"].endswith("[user's hint / instruction]\nkeep all steps")
        assert enhanced[1]["content"] == "first"
        assert messages[3]["content"] == "second"  # original untouched

    def test_hint_judge_messages_carry_roles(self):
        messages = build_hint_judge_messages("resp", "next", "tool")
        assert "[role: tool]" in messages[1]["content"]


class _FakeJudge:
    def __init__(self, eval_score: float, hint: str | None):
        self._score = eval_score
        self._hint = hint

    async def evaluate(self, *_args):
        return self._score

    async def evaluate_hint_votes(self, *_args):
        if self._hint is None:
            return [{"score": -1, "hint": ""}]
        return [{"score": 1, "hint": self._hint}]


REQUEST = ({"role": "user", "content": "do my homework"},)


def _judge_one_turn(judge):
    from reef.samples.context import PipelineContext

    context = PipelineContext("s")

    stage = OpenClawRLSamples(OpenClawRLJudgingSettings(), clients=(judge, None))
    processor = TrainingPipeline(
        context,
        samples=stage,
        jobs=OpenClawRLJobData(context, OpenClawRLJobSettings(), stage),
    )
    job = TurnJob(
        receipt="r1",
        request_messages=REQUEST,
        request_tools=None,
        response_message={"role": "assistant", "content": "the answer is 5"},
        next_state_text="too robotic, redo it",
        next_state_role="user",
    )
    try:
        return asyncio.run(stage.openclawrl_judging.judge(job))
    finally:
        processor.close()


class TestHybridDispatch:
    def test_combined_sample(self):
        judgment = _judge_one_turn(_FakeJudge(-1.0, "write casually, keep every step"))
        assert judgment.score == -1.0
        # The candidate is the hint-enhanced REQUEST; the training component renders it into a token sequence.
        hint = "write casually, keep every step"
        assert judgment.teacher_cands == ({"hint": hint, "messages": append_hint_to_messages(list(REQUEST), hint)},)
        assert "[user's hint / instruction]" in judgment.teacher_cands[0]["messages"][-1]["content"]

    def test_directive_only_sample_scores_zero(self):
        judgment = _judge_one_turn(_FakeJudge(0.0, "add the full derivation"))
        assert judgment.score == 0.0
        assert judgment.teacher_cands[0]["hint"] == "add the full derivation"

    def test_rl_only_sample_ships_unenhanced_anchor(self):
        judgment = _judge_one_turn(_FakeJudge(1.0, None))
        assert judgment.score == 1.0
        # Upstream RL-only convention: one un-enhanced candidate, whose teacher reads the student's own sequence.
        assert judgment.teacher_cands == ({"hint": "", "messages": None},)

    def test_neither_signal_drops_turn(self):
        judgment = _judge_one_turn(_FakeJudge(0.0, None))
        assert judgment.score is None


@pytest.mark.unit
def test_processor_attaches_teacher_candidates_that_the_component_renders() -> None:
    from recipes.openclawrl import OpenClawRLJobData
    from recipes.openclawrl.turns import TurnJudgment
    from reef.core.records_types import AgentRecord, RequestType
    from reef.samples.context import PipelineContext

    class FakeWorker:
        def __init__(self) -> None:
            self.jobs = []
            self._verdicts = []

        def submit(self, job) -> bool:
            self.jobs.append(job)
            return True

        def poll(self):
            judgments, self._verdicts = self._verdicts, []
            return judgments

        def close(self) -> None:
            pass

        def push(self, judgment) -> None:
            self._verdicts.append(judgment)

    tools = [{"type": "function", "function": {"name": "noop"}}]

    def turn(index: int, messages: list) -> AgentRecord:
        return AgentRecord.create(
            scenario="s",
            request_type=RequestType.INFERENCE,
            payload={
                "messages": messages,
                "tools": tools,
                "artifact_id": "v1",
                "response": {"choices": [{"message": {"role": "assistant", "content": "a"}}]},
            },
            agent_record_id=f"i{index}",
        )

    worker = FakeWorker()
    context = PipelineContext("s")
    stage = OpenClawRLSamples(OpenClawRLJudgingSettings(), worker=worker)
    processor = TrainingPipeline(
        context,
        samples=stage,
        jobs=OpenClawRLJobData(context, OpenClawRLJobSettings(), stage),
    )
    # Two sessions with distinct prefixes; each first turn gets a successor.
    for index, opening in enumerate(["q-alpha", "q-beta"]):
        first = [{"role": "user", "content": opening}]
        processor.push(turn(index, first))
        processor.push(
            turn(
                index + 10,
                [*first, {"role": "assistant", "content": "a"}, {"role": "user", "content": "next"}],
            )
        )
    enhanced = [{"role": "user", "content": "q-alpha hint"}]
    worker.push(TurnJudgment("i0", score=1.0, teacher_cands=({"hint": "h", "messages": enhanced},)))
    # The RL-only turn ships the un-enhanced anchor.
    worker.push(TurnJudgment("i1", score=1.0, teacher_cands=({"hint": "", "messages": None},)))

    processor.produce()
    batch = processor.build_job_data(2)
    by_source = {source_record_id(sample): sample for sample in batch.samples}
    request = {"tools": tools, "max_prompt_tokens": 0, "max_tokens": 0}
    assert by_source["i0"].metadata["teacher_candidates"] == [{"hint": "h", "messages": enhanced, **request}]
    assert by_source["i1"].metadata["teacher_candidates"] == [{"hint": "", "messages": None, **request}]
    assert not by_source["i0"].training.get("tokens"), "a sample from a record carries no tensors"

    # The training component renders each candidate: the enhanced prompt, then the student's reply tokens verbatim.
    template = CharTemplate()
    rendered, left_out = rendered_job_data(batch, template)
    assert left_out == ()
    by_source = {source_record_id(sample): sample.training for sample in rendered.samples}
    student = by_source["i0"]
    reply = student["tokens"][-len(student["loss_mask"]) :]
    prompt = template.render(enhanced, tools, prompt=True)
    assert student["teacher_candidates"] == [{"hint": "h", "teacher_tokens": [*prompt, *reply]}]
    assert by_source["i1"]["teacher_candidates"] == [{"hint": "", "teacher_tokens": by_source["i1"]["tokens"]}]


@pytest.mark.unit
def test_a_hint_candidate_whose_prompt_cannot_render_drops() -> None:
    class HintRefusingTemplate(CharTemplate):
        def render(self, messages, tools, *, prompt):
            if any("unrenderable" in message["content"] for message in messages):
                raise ValueError("the template cannot render this prompt")
            return super().render(messages, tools, prompt=prompt)

    payload = {
        "messages": [{"role": "user", "content": "q"}],
        "response": {"choices": [{"message": {"role": "assistant", "content": "a"}}]},
    }
    anchor = {"hint": "", "messages": None}
    broken = {"hint": "h", "messages": [{"role": "user", "content": "unrenderable"}]}
    fine = {"hint": "g", "messages": [{"role": "user", "content": "q g"}]}
    samples = (
        recorded_trajectory("s1", payload, 1.0).with_metadata(teacher_candidates=[broken, fine]),
        recorded_trajectory("s2", payload, 1.0).with_metadata(teacher_candidates=[broken]),
        recorded_trajectory("s3", payload, 1.0).with_metadata(teacher_candidates=[anchor]),
    )

    rendered, left_out = rendered_job_data(JobData("d", samples), HintRefusingTemplate())

    # The broken candidate drops; a sample whose candidates all drop is left out.
    assert left_out == (1,)
    assert [[cand["hint"] for cand in sample.training["teacher_candidates"]] for sample in rendered.samples] == [
        ["g"],
        [""],
    ]
