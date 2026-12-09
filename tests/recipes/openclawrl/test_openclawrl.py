"""OpenClaw-RL pipeline (judging in the samples class), backend preparation, and recipe."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT, job_sized_stages, live_objects
from tests.support.trainers import recipe_trainer
from tests.support.trajectories import policy_trajectory

from recipes.openclawrl import OpenClawRLJobData, OpenClawRLRecipe
from recipes.openclawrl.jobs import OpenClawRLJobSettings
from recipes.openclawrl.prm import PRMJudge
from recipes.openclawrl.samples import OpenClawRLJudgingSettings, OpenClawRLSamples
from recipes.openclawrl.sessions import SessionTags
from recipes.openclawrl.turns import TurnJudgment
from reef.config.training import training_recipe_config
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.control.scenario.live_objects import scenario_components
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core import AgentRecord, RequestType
from reef.core.plugins import PluginConfigError
from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.core.trajectory.rendering import rendered_job_data
from reef.execution.jobs import BackgroundJobRunner, BackgroundJobWorker, SupportsReceipt
from reef.samples.context import PipelineContext
from reef.samples.staleness import ServedArtifacts
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from reef.train.types import JobData

#: The reference of the OpenClaw-RL algorithm on Slime: each job's objective, and the workers' loss family.
OPENCLAWRL = "openclawrl"


class FakeWorker:
    """Duck-typed BackgroundJobWorker: captures jobs, replays scripted judgments."""

    def __init__(self) -> None:
        self.jobs = []
        self.closed = False
        self._verdicts = []

    def submit(self, job) -> bool:
        self.jobs.append(job)
        return True

    def poll(self):
        judgments, self._verdicts = self._verdicts, []
        return judgments

    def close(self) -> None:
        self.closed = True

    def push(self, judgment) -> None:
        self._verdicts.append(judgment)


def _turn(
    agent_record_id: str,
    messages,
    *,
    tools=({"type": "function", "function": {"name": "write"}},),
    artifact_id="v1",
    session=None,
):
    """A main turn as the inference service records it: no training tensors, and the answering artifact's ID."""
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={
            "messages": list(messages),
            "tools": list(tools),
            "artifact_id": artifact_id,
            # What the request plane stores for x-reef-tag-session.
            **({"metadata": {"tags": {"session": session}}} if session else {}),
            "response": {"choices": [{"message": {"role": "assistant", "content": "a"}}]},
        },
        agent_record_id=agent_record_id,
    )


def _successor(prior_messages, next_state: str):
    return [*prior_messages, {"role": "assistant", "content": "a"}, {"role": "user", "content": next_state}]


def _processor(*, worker=None, ttl_s: float = 900.0, clients=None, **judging):
    context = PipelineContext("s")
    settings = OpenClawRLJudgingSettings(session_ttl_s=ttl_s, **judging)
    stage = OpenClawRLSamples(settings, worker=worker, clients=clients)
    return TrainingPipeline(
        context,
        samples=stage,
        jobs=OpenClawRLJobData(context, OpenClawRLJobSettings(), stage),
    )


Q1 = [{"role": "user", "content": "q1"}]
Q2 = [{"role": "user", "content": "q2"}]
#: The un-enhanced anchor, whose teacher reads the student's own sequence — every trained sample carries at least
#: one candidate, so scoring judgments ship this.
ANCHOR = ({"hint": "", "messages": None},)


@pytest.mark.unit
def test_next_state_binds_by_trace_matching_and_verdicts_batch() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("t1", Q1))
    assert not worker.jobs  # no successor yet
    processor.push(_turn("t2", _successor(Q1, "Great, that works!")))

    assert [job.receipt for job in worker.jobs] == ["t1"]
    assert worker.jobs[0].next_state_text == "Great, that works!"
    assert worker.jobs[0].next_state_role == "user"
    processor.produce()
    assert not processor.ready(1)

    worker.push(TurnJudgment("t1", score=1.0, teacher_cands=ANCHOR))
    processor.produce()
    assert processor.ready(1)
    batch = processor.build_job_data(1)
    assert isinstance(batch, JobData)
    assert [trajectory_reward(sample) for sample in batch.samples] == [1.0]
    assert source_record_id(batch.samples[0]) == "t1"
    processor.acknowledge(batch.data_id)
    processor.produce()
    assert not processor.ready(1)
    decision = processor.stage.releasable_record_ids()
    assert "t1" in decision
    assert "t2" not in decision  # still the session's open turn


@pytest.mark.unit
def test_interleaved_sessions_with_distinct_prefixes_stay_separate() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("a1", Q1))
    processor.push(_turn("b1", Q2))
    processor.push(_turn("b2", _successor(Q2, "that crashes")))
    processor.push(_turn("a2", _successor(Q1, "works great")))

    bound = {job.receipt: job.next_state_text for job in worker.jobs}
    assert bound == {"b1": "that crashes", "a1": "works great"}


@pytest.mark.unit
def test_side_calls_are_terminal_and_an_untagged_retry_takes_the_turns_place() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    side = AgentRecord.create(
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={
            "messages": [{"role": "user", "content": "summarize the session"}],
            "response": {"choices": [{"message": {"role": "assistant", "content": "title"}}]},
        },
        agent_record_id="side",
    )
    processor.push(side)  # no tools: auxiliary call
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t1-retry", Q1))  # identical request: retried logical turn

    assert "side" in processor.stage.releasable_record_ids()
    assert not worker.jobs, "a retry is no next state"
    # Without a tag, the retry takes the turn's place: the next turn resends the newest answer, so the retry is judged,
    # and the turn that it replaced never trains twice.
    processor.push(_turn("t2", _successor(Q1, "thanks")))
    assert [job.receipt for job in worker.jobs] == ["t1-retry"]


@pytest.mark.unit
def test_session_ttl_flushes_the_final_turn_terminal() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker, ttl_s=1e-6)
    processor.push(_turn("t1", Q1))
    time.sleep(0.001)
    processor.produce()
    assert not processor.ready(1)  # catches up: the TTL pass runs
    decision = processor.stage.releasable_record_ids()
    assert "t1" in decision
    assert not processor.background_jobs_running()


@pytest.mark.unit
def test_untrainable_verdicts_are_terminal() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("declined", Q1))
    processor.push(_turn("cont1", _successor(Q1, "meh")))
    worker.push(TurnJudgment("declined"))  # judge declined: no RL, no directive
    processor.produce()
    assert not processor.ready(1)
    assert "declined" in processor.stage.releasable_record_ids()

    # A scored judgment without a teacher candidate: candidate construction failed, so the turn never trains.
    processor.push(_turn("no-candidates", Q2))
    processor.push(_turn("cont2", _successor(Q2, "ok")))
    worker.push(TurnJudgment("no-candidates", score=-1.0))
    processor.produce()
    assert not processor.ready(1)
    assert "no-candidates" in processor.stage.releasable_record_ids()


@pytest.mark.unit
def test_candidates_behind_the_served_artifact_leave_the_buffer() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("old", Q1, artifact_id="v1"))
    processor.push(_turn("cont1", _successor(Q1, "ok")))
    processor.push(_turn("new", Q2, artifact_id="v2"))
    processor.push(_turn("cont2", _successor(Q2, "ok")))
    worker.push(TurnJudgment("old", score=1.0, teacher_cands=ANCHOR))
    worker.push(TurnJudgment("new", score=1.0, teacher_cands=ANCHOR))
    processor.produce()
    # The samples service judges the stored candidates against the served artifacts, and marks the old one stale.
    processor.mark_stale(ServedArtifacts(("v1", "v2")))
    assert not processor.ready(2)  # the stale candidate is not in the buffer, 1 < 2
    assert {"old", "new"} <= processor.stage.releasable_record_ids()
    assert [source_record_id(sample) for sample in processor.build_job_data(1).samples] == ["new"]


@pytest.mark.unit
def test_correlate_only_mode_never_trains_and_releases_everything() -> None:
    processor = _processor(worker=None)  # no prm_url, no injected worker
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t2", _successor(Q1, "ok")))
    processor.produce()
    assert not processor.ready(1)
    assert "t1" in processor.stage.releasable_record_ids()


@pytest.mark.unit
def test_background_jobs_running_and_close_propagation() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    assert not processor.background_jobs_running()
    processor.push(_turn("t1", Q1))
    assert not processor.background_jobs_running()  # an idle tracked turn does not keep the training thread polling
    processor.push(_turn("t2", _successor(Q1, "ok")))
    assert processor.background_jobs_running()  # the judgment of t1 runs
    processor.close()
    assert worker.closed


@pytest.mark.unit
def test_a_tool_result_is_the_next_state_whatever_the_reply_calls_its_tool_call() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("t1", [{"role": "user", "content": "q"}]))
    successor = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_REWRITTEN", "function": {"name": "write", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "ok"},
    ]
    processor.push(_turn("t2", successor))
    # The request of t2 extends t1's: the tool result is t1's next state, and the judge decides what it means.
    assert [(job.receipt, job.next_state_role) for job in worker.jobs] == [("t1", "tool")]


@pytest.mark.unit
def test_scoring_worker_threads_the_combine_dispatch() -> None:
    """End to end through a real worker thread with scripted judge/teacher."""

    class ScriptedJudge:
        async def evaluate(self, response_text, next_state, role):
            return 1.0

        async def evaluate_hint_votes(self, response_text, next_state, role):
            return []  # no hints accepted → RL-only → un-enhanced anchor

    # clients (not a scripted worker): the REAL worker thread runs the
    # processor's own judge against the scripted PRM judge, without a renderer.
    processor = _processor(clients=(ScriptedJudge(), None))
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t2", _successor(Q1, "Great, that works!")))

    deadline = time.monotonic() + 10.0
    processor.produce()
    while not processor.ready(1) and time.monotonic() < deadline:
        time.sleep(0.01)
        processor.produce()
    assert processor.ready(1), "worker judgment never landed"
    batch = processor.build_job_data(1)
    sample = batch.samples[0]
    assert trajectory_reward(sample) == 1.0
    # The RL-only anchor is a request without messages: its teacher reads the student's own sequence.
    tools = [{"type": "function", "function": {"name": "write"}}]
    assert sample.metadata["teacher_candidates"] == [
        {"hint": "", "messages": None, "tools": tools, "max_prompt_tokens": 0, "max_tokens": 0}
    ]
    # The training component renders the sample, and the anchor becomes the student's tokens verbatim.
    rendered, left_out = rendered_job_data(batch, CharTemplate())
    assert left_out == ()
    training = rendered.samples[0].training
    assert training["teacher_candidates"] == [{"hint": "", "teacher_tokens": training["tokens"]}]
    processor.close()


@pytest.mark.unit
def test_backend_passes_raw_rewards_through_without_normalization() -> None:
    samples = tuple(
        policy_trajectory(
            str(index),
            (1, 2),
            (1,),
            (-0.1,),
            reward,
            topk_indices=((1, 2),),
            topk_log_probs=((-0.1, -0.9),),
        )
        for index, reward in enumerate((1.0, -1.0, 0.0, 1.0))
    )
    batch = JobData("s:openclawrl:1", tuple(sample for sample in samples))
    result = prepare_slime_job(batch, OPENCLAWRL, {}, StepScheduling(), step_size=4)
    assert result.payload is not None
    assert result.payload["advantages"] == [1.0, -1.0, 0.0, 1.0]
    assert result.payload["loss"] == "openclawrl"
    assert result.next_algorithm_state == {"steps": 1}


@pytest.mark.unit
def test_recipe_serves_loaded_weights_and_builds_a_trainer() -> None:
    recipe = OpenClawRLRecipe(pipeline_stages=job_sized_stages(OpenClawRLRecipe.pipeline_spec()))
    live = live_objects()
    components = scenario_components(live)
    assert components.loaded_component == "weights"
    trainer = recipe_trainer(recipe, live, "s", memory_records("s"), root=STUB_ROOT)
    assert trainer.job_loop is not None
    assert trainer.pipeline.context.job_parameters["trajectory"]["objective"] == OPENCLAWRL
    trainer.close()


@pytest.mark.unit
def test_each_job_names_the_built_in_algorithm_with_the_recipes_algorithm_options() -> None:
    recipe = load_recipe(OpenClawRLRecipe, {"data": {}, "algorithm": {"w-rl": 0.5, "topk": 8}}, {})
    expected = {"objective": OPENCLAWRL, "algorithm_options": {"w-rl": 0.5, "topk": 8}}
    assert recipe.parameters_by_kind("slime") == {"trajectory": expected, "task": expected}
    # The bound of the algorithm class that the recipe named before: on-policy data only.
    assert recipe.max_artifact_lag == 0


def openclawrl_recipe(pipeline: dict | None = None, **data) -> OpenClawRLRecipe:
    """The recipe as a deployment file configures it: recipe fields in ``data``, stages in ``pipeline``."""
    config: dict = {"data": data}
    if pipeline is not None:
        config["pipeline"] = pipeline
    recipe = load_recipe(OpenClawRLRecipe, config, {})
    assert isinstance(recipe, OpenClawRLRecipe)
    return recipe


@pytest.mark.unit
def test_the_pipeline_section_configures_the_stages() -> None:
    recipe = openclawrl_recipe(
        {
            "samples": {
                "config": {
                    "prm_url": "http://prm:23001",
                    "prm_tokenizer_path": "/models/prm",
                    "prm_timeout_s": 3600,
                    "prm_concurrency": 2,
                    "prm_max_hint_candidates": 2,
                    "session_ttl_s": 60.0,
                    "max_open_sessions": 16,
                }
            },
            "jobs": {"config": {"job_samples": 2, "buffer_size": 8, "prm_record_file": "/tmp/prm-records.jsonl"}},
        }
    )
    built = TrainingPipeline.of(recipe.stages(), PipelineContext("s"))
    try:
        assert isinstance(built.samples, OpenClawRLSamples)
        assert isinstance(built.jobs, OpenClawRLJobData)
        judging = built.samples.openclawrl_judging
        assert isinstance(judging.prm, PRMJudge)
        assert judging.prm.generate_url == "http://prm:23001/generate"
        assert judging.prm.timeout_s == 3600.0
        assert judging.max_hint_candidates == 2
        assert judging.tags.ttl_s == 60.0 and judging.tags.max_sessions == 16
        assert isinstance(built.samples.worker, BackgroundJobWorker), "a PRM judge starts the judging worker"
        assert (built.jobs.job_samples, built.buffer_size) == (2, 8)
        assert built.jobs.openclawrl_judging is judging, "the job data reports what the sample stage judged"
        assert str(built.jobs.record_path) == "/tmp/prm-records.jsonl"
    finally:
        built.close()


@pytest.mark.unit
def test_the_default_stages_are_correlate_only_and_buffer_one_job() -> None:
    built = TrainingPipeline.of(
        openclawrl_recipe({"jobs": {"config": {"job_samples": 16}}}).stages(), PipelineContext("s")
    )
    assert isinstance(built.samples, OpenClawRLSamples)
    assert built.samples.openclawrl_judging.prm is None and built.samples.worker is None
    assert built.buffer_size == 16
    assert isinstance(built.jobs, OpenClawRLJobData) and built.jobs.record_path is None
    built.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "stage"),
    [("batch_size", "jobs"), ("prm_timeout_s", "samples"), ("prm-url", "samples")],
)
def test_a_stage_setting_in_the_recipe_config_is_refused(key: str, stage: str) -> None:
    with pytest.raises(RecipeConfigError, match="does not consume"):
        openclawrl_recipe(**{key: 1})


@pytest.mark.unit
def test_the_retired_teacher_settings_are_refused() -> None:
    with pytest.raises(RecipeConfigError, match=r"does not consume reef\.prm_teacher_timeout_s"):
        training_recipe_config(OpenClawRLRecipe, {"prm_teacher_timeout_s": 5.0}, model_path="/models/policy")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pipeline", "match"),
    [
        ({"samples": {"config": {"prm_url": "http://prm:23001"}}}, "prm_tokenizer_path"),
        ({"samples": {"config": {"prm_concurrency": 0}}}, "prm_concurrency must be positive"),
        ({"samples": {"config": {"batch_size": 2}}}, "batch_size"),
        ({"jobs": {"config": {"batch_size": 16}}}, "OpenClawRLJobData: unknown config fields: batch_size"),
        ({"jobs": {"config": {"buffer_size": 0}}}, "buffer_size must be None or a positive int"),
        ({"jobs": {"config": {"prm_url": "http://prm:23001"}}}, "prm_url"),
    ],
)
def test_the_recipe_refuses_a_bad_stage_config_when_the_pipeline_builds(pipeline: dict, match: str) -> None:
    recipe = openclawrl_recipe(pipeline)
    with pytest.raises(PluginConfigError, match=match):
        TrainingPipeline.of(recipe.stages(), PipelineContext("s"))


@pytest.mark.unit
def test_the_batches_need_the_openclawrl_sample_stage() -> None:
    recipe = openclawrl_recipe({"samples": {"module": "reef.samples:NoSamples"}})
    with pytest.raises(PluginConfigError, match="OpenClawRLJobData needs OpenClawRLSamples"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("s"))


@pytest.mark.unit
def test_echo_only_extension_never_binds_a_turn_to_its_own_reply() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("t1", Q1))
    # Continue/prefill shape: the successor carries ONLY the assistant echo.
    processor.push(_turn("t2", [*Q1, {"role": "assistant", "content": "the answer is"}]))
    assert not worker.jobs


@pytest.mark.unit
def test_sequential_sessions_with_identical_openers_stay_separate() -> None:
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("a1", Q1))
    processor.push(_turn("a2", _successor(Q1, "session A feedback")))
    # Session B re-opens with the canonically identical first request. A has
    # progressed (its last request is longer), so this is a new session, not
    # a retry — and B's successor binds B's opener, never A's tail.
    processor.push(_turn("b1", Q1))
    processor.push(_turn("b2", _successor(Q1, "session B feedback")))
    bound = {job.receipt: job.next_state_text for job in worker.jobs}
    assert bound == {"a1": "session A feedback", "b1": "session B feedback"}


@pytest.mark.unit
def test_reports_are_terminal_on_sight() -> None:
    processor = _processor(worker=FakeWorker())
    processor.push(AgentRecord.create(scenario="s", request_type=RequestType.REPORT, payload={}, agent_record_id="r1"))
    releasable = processor.stage.releasable_record_ids()
    assert "r1" in set(releasable)


@pytest.mark.unit
def test_rejected_submission_retires_the_turn() -> None:
    class RefusingWorker(FakeWorker):
        def submit(self, job) -> bool:
            return False

    processor = _processor(worker=RefusingWorker())
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t2", _successor(Q1, "ok")))
    assert "t1" in processor.stage.releasable_record_ids()


@pytest.mark.unit
def test_broken_worker_rejects_submissions() -> None:
    class NeverRuns(BackgroundJobRunner):
        async def run(self, job: SupportsReceipt) -> SupportsReceipt:
            raise AssertionError("a broken worker runs no job")

    worker = BackgroundJobWorker(NeverRuns(), thread_name="test-jobs")  # The worker is broken before it gets a job.
    worker.broken = True
    from recipes.openclawrl.turns import TurnJob

    job = TurnJob(
        receipt="t1",
        request_messages=(),
        request_tools=None,
        response_message={},
        next_state_text="",
        next_state_role="user",
    )
    assert worker.submit(job) is False


@pytest.mark.unit
def test_session_tag_binds_across_a_client_that_restarts_its_transcript() -> None:
    """A tagged conversation binds turns that the messages cannot link.

    Hermes keeps history locally: every turn starts a fresh
    ``[system, user]`` request, so no request extends the one before it and
    the content links nothing across the student reply — the one message
    that carries this method's reward. The tag names the conversation, so
    binding follows arrival order instead.
    """

    def request(student: str, *, replied: bool = False) -> list[dict]:
        messages = [{"role": "system", "content": "hermes"}, {"role": "user", "content": student}]
        if replied:
            messages += [{"role": "assistant", "content": "a"}, {"role": "tool", "content": "file contents"}]
        return messages

    calls = [
        ("c1", request("solve homework/0.txt")),
        ("c2", request("solve homework/0.txt", replied=True)),
        ("c3", request("too AI-written, redo it naturally")),
    ]

    def jobs(session: str | None) -> list:
        worker = FakeWorker()
        processor = _processor(worker=worker)
        for receipt, messages in calls:
            processor.push(_turn(receipt, messages, session=session))
        return worker.jobs

    # Without a tag, only the intra-turn tool step extends its predecessor. The student reply is invisible to the
    # content — which is the whole reason the tag exists.
    assert [(job.receipt, job.next_state_role) for job in jobs(None)] == [("c1", "tool")]
    # Every main turn is judged against whatever arrived next: c1 by its own tool result, c2 by the student's reaction.
    tagged = jobs("hw-0")
    assert [(job.receipt, job.next_state_role) for job in tagged] == [("c1", "tool"), ("c2", "user")]
    assert tagged[1].next_state_text.startswith("too AI-written")


@pytest.mark.unit
def test_x_reef_parent_binds_across_a_client_that_restarts_its_transcript() -> None:
    """A client that names the turn before (``x-reef-parent``) binds it without a tag, also across a restart."""
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("c1", [{"role": "user", "content": "solve homework/0.txt"}]))
    restart = _turn("c2", [{"role": "user", "content": "too AI-written, redo it naturally"}])
    processor.push(replace(restart, payload={**restart.payload, "metadata": {"parent": "c1"}}))
    assert [(job.receipt, job.next_state_text) for job in worker.jobs] == [("c1", "too AI-written, redo it naturally")]


@pytest.mark.unit
def test_the_prm_record_file_reports_the_judged_population(tmp_path) -> None:
    """A batch mean cannot tell "the judges disagree" from "they never ran"."""
    record = tmp_path / "prm-records.jsonl"
    worker = FakeWorker()
    context = PipelineContext("s")
    stage = OpenClawRLSamples(OpenClawRLJudgingSettings(), worker=worker)
    processor = TrainingPipeline(
        context,
        samples=stage,
        jobs=OpenClawRLJobData(context, OpenClawRLJobSettings(prm_record_file=str(record)), stage),
    )
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t2", _successor(Q1, "that works")))
    worker.push(TurnJudgment("t1", score=1.0, teacher_cands=ANCHOR))
    processor.produce()
    assert processor.ready(1)
    processor.build_job_data(1)

    line = json.loads(record.read_text().splitlines()[0])
    assert line["data_id"] == "s:data:1"
    assert line["samples"] == 1
    assert line["rewards"] == {"+1": 1}


@pytest.mark.unit
def test_every_main_turn_is_judged_whatever_its_next_state_is() -> None:
    """call → tool → call → user reply: two judgments, one per model call.

    Upstream fires its judge on ``messages[-1]`` with no role test, and both
    judge prompts branch on the role — a tool error is a ``\\boxed{-1}``. One
    LLM call is one training datum, so a turn that iterates the tool loop N
    times contributes N samples, not one.
    """
    worker = FakeWorker()
    processor = _processor(worker=worker)
    tool_step = [*Q1, {"role": "assistant", "content": ""}, {"role": "tool", "content": "file contents"}]
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t2", tool_step))
    assert [(job.receipt, job.next_state_role) for job in worker.jobs] == [("t1", "tool")]
    processor.push(_turn("t3", _successor(tool_step, "too AI-written, redo it")))
    assert [(job.receipt, job.next_state_role) for job in worker.jobs] == [("t1", "tool"), ("t2", "user")]
    assert worker.jobs[1].next_state_text == "too AI-written, redo it"


@pytest.mark.unit
def test_session_tag_treats_a_repeated_request_as_a_retry() -> None:
    """In a tagged session the first turn keeps its slot: the retry ends at once, untrained, and the next turn is the
    first turn's next state."""
    worker = FakeWorker()
    processor = _processor(worker=worker)
    messages = [{"role": "user", "content": "same"}]
    processor.push(_turn("first", messages, session="hw-1"))
    processor.push(_turn("second", messages, session="hw-1"))
    assert not worker.jobs
    assert "second" in processor.stage.releasable_record_ids()
    processor.push(_turn("third", _successor(messages, "next"), session="hw-1"))
    assert [job.receipt for job in worker.jobs] == ["first"]


@pytest.mark.unit
def test_a_turn_binds_the_turn_whose_whole_conversation_it_continues() -> None:
    """Two conversations open alike, and the later turn continues the longer one: it binds that conversation's newest
    turn, the longest prefix of its request, not the other conversation's opener."""
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("a1", Q1))
    processor.push(_turn("a2", _successor(Q1, "reply")))  # conversation A: [u, a, u]
    processor.push(_turn("b1", Q1))  # conversation B opens alike
    processor.push(_turn("c1", _successor(_successor(Q1, "reply"), "and then")))
    assert [(job.receipt, job.next_state_text) for job in worker.jobs] == [("a1", "reply"), ("a2", "and then")]


@pytest.mark.unit
def test_a_retry_is_never_judged_as_a_next_state() -> None:
    """A request identical to a turn's request is a retry, not the turn's next state, or a retry would train twice."""
    worker = FakeWorker()
    processor = _processor(worker=worker)
    processor.push(_turn("a1", Q1))
    processor.push(_turn("a2", _successor(Q1, "reply")))
    processor.push(_turn("a2-retry", _successor(Q1, "reply")))
    assert [job.receipt for job in worker.jobs] == ["a1"]


@pytest.mark.unit
def test_the_session_tag_table_is_capped_at_max_sessions() -> None:
    """Tags that are not stable for a conversation must not grow the table forever."""
    tags = SessionTags(900.0, max_sessions=2)
    for i in range(3):
        tags.follow(f"tag-{i}", f"r{i}", [{"role": "user", "content": f"unrelated {i}"}], float(i))
    assert list(tags.sessions) == ["tag-1", "tag-2"]  # the least recently active went
    assert tags.evicted == 1


@pytest.mark.unit
def test_sessions_that_never_bind_are_counted_apart_from_ordinary_final_turns() -> None:
    """A conversation's last turn is unbound by nature; a turn that bound nothing at all is the signature of
    correlation failing."""
    processor = _processor(worker=FakeWorker())
    processor.push(_turn("t1", Q1))
    processor.push(_turn("t2", _successor(Q1, "ok")))  # binds t1
    processor.push(_turn("lonely", Q2))  # never gets a successor
    processor.stage.advance(time.monotonic() + 10_000.0)
    stats = processor.samples.openclawrl_judging.stats
    assert stats.bound == 1
    assert stats.dropped_unbound == 1  # only "lonely"; t2 is an ordinary tail
    assert (stats.tagged, stats.untagged) == (0, 3)


@pytest.mark.unit
def test_traffic_without_a_session_tag_says_so_instead_of_training_on_nothing(caplog) -> None:
    """The silent case: an agent that keeps history locally binds nothing.

    Every turn waits for a next state that never comes and ends untrained. Without a log
    line the only symptom is a training set that never fills, diagnosable
    solely by reading the processor.
    """
    processor = _processor(worker=FakeWorker())
    with caplog.at_level("WARNING"):
        for i in range(9):  # Hermes shape: each turn restarts the transcript
            processor.push(_turn(f"t{i}", [{"role": "user", "content": f"homework {i}"}]))
        assert "x-reef-tag-session" in caplog.text  # the content fallback announced itself
        caplog.clear()
        processor.stage.advance(time.monotonic() + 10_000.0)  # every turn times out unbound
    assert "without a next state" in caplog.text
    assert "x-reef-tag-session" in caplog.text


@pytest.mark.unit
def test_a_tagged_run_stays_quiet(caplog) -> None:
    processor = _processor(worker=FakeWorker())
    with caplog.at_level("WARNING"):
        processor.push(_turn("t1", Q1, session="hw-1"))
        processor.push(_turn("t2", Q2, session="hw-1"))
        processor.stage.advance(time.monotonic() + 10_000.0)
    assert caplog.text == ""


def test_truncated_reasoning_never_comes_back_as_the_reply() -> None:
    """A thinking model that runs out of tokens mid-thought yields no content.

    Qwen3-*-Thinking templates pre-open ``<think>``, so the sample carries
    only the closing tag — and a sample without one is reasoning that hit the
    cap, not an answer. Handing it back as content is what makes a judge score
    chain-of-thought as the agent's reply.
    """
    from reef.inference.engines.sglang.chat import SGLangInferenceHandler

    truncated = "Okay, the user wants me to solve this. First I should read the file"
    leaked, _ = SGLangInferenceHandler._assistant_message(truncated, None)
    assert leaked["content"] == truncated  # unguarded default is unchanged

    caught, _ = SGLangInferenceHandler._assistant_message(truncated, None, force_reasoning=True)
    assert caught["content"] == ""
    assert caught["reasoning_content"] == truncated

    closed = "<think>pondering</think>The answer is 36."
    parsed, _ = SGLangInferenceHandler._assistant_message(closed, None, force_reasoning=True)
    assert parsed["content"] == "The answer is 36."
    assert parsed["reasoning_content"] == "pondering"
