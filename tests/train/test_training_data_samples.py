"""ATIF-only training data: serialization, consumer fidelity, and mixed batching."""

import json
import pickle
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.samples import made_task
from tests.support.trajectories import policy_trajectory, recorded_trajectory

from reef.core.training_request import TrainingRequest
from reef.core.trajectory.atif import (
    make_trajectory,
    recorded_payload,
    recorded_payloads,
    source_record_id,
    trajectory_reward,
)
from reef.core.trajectory.rendering import trained_turns
from reef.inference.api.streaming import stream_record
from reef.inference.contracts import InferenceStream
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData, trajectories, trajectory_groups
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling


def captured_trajectory(record_id="inference-1", reward=1.0):
    return policy_trajectory(
        record_id,
        (10, 11, 12, 13),
        (1, 0, 1),
        (-0.2, -0.3, -0.4),
        reward,
        artifact_id="weights-1",
        action_mask=(1, 0, 1),
        rollout_created_at=123.0,
        turn_count=2,
        topk_indices=((11, 20), (12, 21), (13, 22)),
        topk_log_probs=((-0.2, -1.2), (-0.3, -1.3), (-0.4, -1.4)),
        extras={"teacher_cands": [{"hint": "", "teacher_tokens": [10, 11, 12, 13]}]},
    )


def atif_item():
    return TrajectorySample(
        {
            "schema_version": "ATIF-v1.7",
            "session_id": "rollout-1",
            "agent": {"name": "test", "version": "1.0"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Solve the task."},
                {"step_id": 2, "source": "agent", "message": "The answer is 42."},
            ],
            "extra": {"reef": {"reward": 1.0, "feedback": "correct"}, "external": {"keep": True}},
        }
    )


def test_mixed_items_survive_worker_serialization():
    batch = JobData("mixed", (captured_trajectory(), TaskSample(Path("tasks/example")), atif_item()))
    assert pickle.loads(pickle.dumps(batch)) == batch
    assert isinstance(batch.samples[1], TaskSample)


#: The step schedule of a job without a ``scheduling`` parameter, as the cookbook recipes submit them.
SCHEDULING = StepScheduling()
#: The rollouts in one optimizer step: each batch here trains as one step.
STEP_SIZE = 3


@pytest.mark.parametrize("algorithm", ["sao", "openclawrl", "tttd"])
def test_algorithms_consume_json_roundtripped_atif_with_identical_payloads(algorithm):
    items = tuple(replace(captured_trajectory(str(index), float(index)), group_id="group") for index in range(3))
    original = JobData("batch", items)
    loaded = JobData(
        "batch", tuple(replace(item, trajectory=json.loads(json.dumps(item.trajectory))) for item in items)
    )
    prepared = prepare_slime_job(
        loaded, SLIME_ALGORITHMS.get(algorithm, algorithm), {}, SCHEDULING, step_size=STEP_SIZE
    )
    assert prepared == prepare_slime_job(
        original, SLIME_ALGORITHMS.get(algorithm, algorithm), {}, SCHEDULING, step_size=STEP_SIZE
    )
    assert loaded.samples[0].training["artifact_id"] == "weights-1"


def test_harness_projection_reads_external_atif_without_reef_records():
    item = atif_item()
    payload = recorded_payload(item)
    assert payload["messages"] == [{"role": "user", "content": "Solve the task."}]
    assert payload["response"]["choices"][0]["message"] == {"role": "assistant", "content": "The answer is 42."}
    assert item.metadata["feedback"] == "correct"
    assert source_record_id(item) == "rollout-1"


def test_call_settings_and_feedback_survive_json_roundtrip():
    first = {"messages": [{"role": "user", "content": "hi"}], "provider_specific": {"opaque": [1, 2]}}
    last = {"messages": [{"role": "user", "content": "next"}], "response": {"content": "done"}}
    item = recorded_trajectory("record", last, 0.0, {"detail": "feedback"}, (first, last))
    loaded = TrajectorySample(json.loads(json.dumps(item.trajectory)))
    # Each call keeps its settings; the conversation and the answer come from the steps.
    assert recorded_payloads(loaded) == ({"provider_specific": {"opaque": [1, 2]}}, {})
    assert recorded_payload(loaded)["messages"][-1] == {"role": "user", "content": "next"}
    assert recorded_payload(loaded)["response"]["choices"][0]["message"]["content"] == "done"
    assert loaded.metadata["feedback"] == {"detail": "feedback"}


def test_a_trajectory_that_kept_whole_payloads_or_only_ids_reads_as_it_was_stored():
    item = recorded_trajectory("record", {"messages": [{"role": "user", "content": "q"}]}, 1.0)
    whole = {"model": "m", "messages": [{"role": "user", "content": "q"}], "chat_template_kwargs": {"x": 1}}
    kept = item.with_metadata(records=[{"agent_record_id": "record", "artifact_id": "a1", "payload": whole}])
    # A whole payload, which trajectories kept before call summaries, is the last call as served.
    assert recorded_payloads(kept) == (whole,) and recorded_payload(kept) == whole
    assert kept.artifact_id == "a1"
    # A summary without a payload names the call and its artifact; the steps give the exchange.
    named = item.with_metadata(records=[{"agent_record_id": "record", "created_at": 1.0, "artifact_id": "a1"}])
    assert recorded_payloads(named) == ({},)
    assert recorded_payload(named)["messages"] == [{"role": "user", "content": "q"}]
    assert named.artifact_id == "a1"
    with pytest.raises(ValueError, match="non-empty list of objects"):
        recorded_payloads(item.with_metadata(records=["record"]))


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_completed_stream_messages_survive_multiturn_atif_conversion(provider: str) -> None:
    records = []
    messages = []
    for question, answer in (("First question", "First answer"), ("Next question", "Next answer")):
        if provider == "openai":
            event = {"choices": [{"index": 0, "delta": {"content": answer}}]}
            terminal = "[DONE]"
        else:
            event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": answer}}
            terminal = json.dumps({"type": "message_stop"})
        body = f"data: {json.dumps(event)}\n\ndata: {terminal}\n\n".encode()

        async def _chunks(body: bytes = body) -> AsyncIterator[bytes]:
            yield body

        stream = InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=_chunks())
        response = stream_record(stream, body, complete=True)
        messages.append({"role": "user", "content": question})
        records.append(
            AgentRecord.create(
                scenario="stream",
                request_type=RequestType.INFERENCE,
                payload={"messages": list(messages), "response": response},
            )
        )
        messages.append({"role": "assistant", "content": answer})

    item = make_trajectory(records, reward=1.0)
    loaded = TrajectorySample(json.loads(json.dumps(item.trajectory)))

    assert [(step["source"], step["message"]) for step in loaded.trajectory["steps"]] == [
        ("user", "First question"),
        ("agent", "First answer"),
        ("user", "Next question"),
        ("agent", "Next answer"),
    ]
    assert recorded_payloads(loaded) == ({}, {})
    assert item.source_agent_record_ids == tuple(record.agent_record_id for record in records)
    assert trajectory_reward(loaded) == 1.0
    assert loaded.training == {}


def test_training_response_message_takes_precedence_over_stream_summary() -> None:
    item = recorded_trajectory(
        "stream",
        {
            "response": {
                "message": {"role": "assistant", "content": "Stream summary"},
                "training": {"response_message": {"role": "assistant", "content": "Captured answer"}},
            }
        },
        1.0,
    )

    assert item.trajectory["steps"][0]["message"] == "Captured answer"


@pytest.mark.parametrize("algorithm", ["sao", "openclawrl", "tttd"])
def test_existing_algorithms_reject_tasks_without_consuming_or_changing_state(algorithm):
    batch = JobData("mixed", (replace(captured_trajectory(), group_id="a"), TaskSample(Path("tasks/example"))))
    state = {"steps": 3}
    with pytest.raises(TypeError, match="unsupported sample 1"):
        prepare_slime_job(batch, SLIME_ALGORITHMS.get(algorithm, algorithm), state, SCHEDULING, step_size=STEP_SIZE)
    assert state == {"steps": 3}
    assert isinstance(batch.samples[1], TaskSample)


def test_policy_backend_reports_missing_training_data_without_inventing_tokens():
    item = atif_item()
    prepared = prepare_slime_job(
        JobData("plain", (item,)), SLIME_ALGORITHMS["sao"], {}, SCHEDULING, step_size=STEP_SIZE
    )
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
    from reef.train.slime_backend.preparation import to_slime_rollout_data

    with pytest.raises(ValueError, match="training tensors"):
        to_slime_rollout_data(prepared.payload, resolve_loss_family(SLIME_ALGORITHMS["sao"]))
    assert item.training == {}


def test_groups_preserve_row_and_advantage_order():
    items = tuple(
        replace(captured_trajectory(str(index), reward), group_id="z" if index < 3 else "a")
        for index, reward in enumerate((0.0, 2.0, 1.0, 3.0, 1.0, 0.0))
    )
    batch = JobData("groups", items)
    assert trajectories(batch) == items
    assert trajectory_groups(batch) == (items[:3], items[3:])
    from reef.train.entropic_advantages import adaptive_entropic_advantages
    from reef.train.slime_backend.objectives.tttd.algorithm import TttdAlgorithm

    algorithm = TttdAlgorithm()
    expected = tuple(
        value
        for group in (items[:3], items[3:])
        for value in adaptive_entropic_advantages([trajectory_reward(item) for item in group])[0]
    )
    assert algorithm.prepare_job(batch, {}).advantages == expected


def test_noncontiguous_groups_fail_before_misaligned_training():
    batch = JobData(
        "groups",
        tuple(replace(captured_trajectory(str(index)), group_id=group) for index, group in enumerate(("a", "b", "a"))),
    )
    with pytest.raises(ValueError, match="contiguous"):
        trajectory_groups(batch)


def test_non_atif_payloads_are_not_accepted_as_trajectories():
    with pytest.raises(TypeError, match="ATIF"):
        TrajectorySample(object())
    with pytest.raises(TypeError, match="TrajectorySample or TaskSample"):
        JobData("invalid", ({"tokens": [1]},))


def test_request_only_batch_preserves_manual_training_contract():
    request = TrainingRequest("Improve the harness", "session", "artifact-1", id="request")
    batch = JobData("manual", request=request)
    assert trajectories(batch) == ()
    assert replace(batch, data_id="next").request is request


def test_report_processor_reserves_and_acknowledges_mixed_data_one_kind_per_job():
    from reef.control.trainers.pipeline import TrainingPipeline
    from reef.samples.context import PipelineContext
    from reef.samples.reports import ReportSamples
    from reef.train.jobs.base import Jobs

    class MixedTasks(ReportSamples):
        exclusive_sources = True

        def make_sample(self, context):
            source = context.inferences[0]
            return (
                made_task(source.payload["task_path"])
                if "task_path" in source.payload
                else make_trajectory(context.inferences)
            )

    class MixedJobData(Jobs):
        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    context = PipelineContext("mixed")
    processor = TrainingPipeline(
        context,
        samples=MixedTasks(context),
        jobs=MixedJobData(context, None, None),
    )
    for index, payload in enumerate(
        ({"messages": [{"role": "user", "content": "hi"}]}, {"task_path": "tasks/example"})
    ):
        processor.push(
            AgentRecord.create(
                scenario="mixed",
                request_type=RequestType.INFERENCE,
                agent_record_id=f"inference-{index}",
                payload=payload,
            )
        )
        processor.push(
            AgentRecord.create(
                scenario="mixed",
                request_type=RequestType.REPORT,
                agent_record_id=f"report-{index}",
                payload={"references": [f"inference-{index}"], "score": 1.0},
            )
        )
    ids = frozenset({"inference-0", "report-0", "inference-1", "report-1"})
    assert ids <= processor.classic_recipe.stage.releasable_record_ids()
    # One job's data holds samples of one kind, in store order: the trajectory first, then the task.
    assert not processor.ready(2)
    batch = processor.build_job_data(1)
    assert processor.build_job_data(1) is batch
    assert [type(sample) for sample in batch.samples] == [TrajectorySample]
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:mixed.report-0:0"}
    batch = processor.build_job_data(1)
    assert [type(sample) for sample in batch.samples] == [TaskSample]
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:mixed.report-1:0"}
    assert not processor.ready(1)


@pytest.mark.parametrize("algorithm", ["sao", "openclawrl"])
def test_independent_algorithms_ignore_group_metadata(algorithm):
    batch = JobData("grouped", tuple(replace(captured_trajectory(str(index)), group_id="a") for index in range(2)))
    result = prepare_slime_job(batch, SLIME_ALGORITHMS.get(algorithm, algorithm), {}, SCHEDULING, step_size=STEP_SIZE)
    assert result.payload["rollout_ids"] == [0, 1]
    assert result.payload["producing_artifact_ids"] == ["weights-1", "weights-1"]


def test_extension_updates_preserve_unknown_metadata_and_leave_input_unchanged():
    original = atif_item()
    updated = original.with_training(tokens=[1, 2]).with_metadata(reward=0.5)
    assert updated.trajectory["extra"]["external"] == {"keep": True}
    assert original.training == {}
    assert original.metadata["reward"] == 1.0


def test_atif_multiturn_tools_preserve_history_observations_and_provider_fields():
    user = {"role": "user", "content": "Read the file"}
    call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "read-1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.txt"}'}}
        ],
    }
    result = {"role": "tool", "tool_call_id": "read-1", "content": "file contents"}
    first = {"messages": [user], "response": {"choices": [{"message": call}]}, "opaque": {"x": 7}}
    second = {
        "messages": [user, call, result],
        "response": {
            "choices": [{"message": {"role": "assistant", "content": "Done", "reasoning_content": "File read"}}]
        },
    }
    item = recorded_trajectory("record", second, 1.0, trajectory=(first, second))
    steps = item.trajectory["steps"]
    assert [step["step_id"] for step in steps] == [1, 2, 3]
    assert [step["source"] for step in steps] == ["user", "agent", "agent"]
    assert steps[1]["tool_calls"] == [
        {"tool_call_id": "read-1", "function_name": "read", "arguments": {"path": "a.txt"}}
    ]
    assert steps[1]["observation"]["results"][0]["content"] == "file contents"
    assert steps[1]["observation"]["results"][0]["source_call_id"] == "read-1"
    assert steps[2]["reasoning_content"] == "File read"
    assert "is_copied_context" not in steps[1]
    assert recorded_payloads(TrajectorySample(json.loads(json.dumps(item.trajectory)))) == ({"opaque": {"x": 7}}, {})


@pytest.mark.parametrize("provider", ["anthropic", "responses"])
def test_atif_provider_tool_calls_and_multimodal_context(provider):
    if provider == "anthropic":
        payload = {
            "system": "Be precise",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call-1", "name": "inspect", "input": {"x": 1}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call-1", "content": "ok"}]},
            ],
            "response": {
                "content": [{"type": "thinking", "thinking": "Looks good"}, {"type": "text", "text": "Done"}]
            },
        }
    else:
        payload = {
            "instructions": "Be precise",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Inspect"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                    ],
                },
                {"type": "function_call", "call_id": "call-1", "name": "inspect", "arguments": '{"x":1}'},
                {"type": "function_call_output", "call_id": "call-1", "output": "ok"},
            ],
            "response": {
                "output": [
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}
                ]
            },
        }
    item = recorded_trajectory("record", payload, 1.0)
    steps = item.trajectory["steps"]
    assert [step["source"] for step in steps] == ["system", "user", "agent", "agent"]
    assert steps[1]["message"][1] == {
        "type": "image",
        "source": {"media_type": "image/png", "path": "data:image/png;base64,AAAA"},
    }
    assert steps[2]["is_copied_context"] is True
    assert steps[2]["tool_calls"][0]["arguments"] == {"x": 1}
    assert steps[2]["observation"]["results"][0]["content"] == "ok"
    assert steps[3]["message"] == "Done"
    # The payload holds only the conversation, so the call keeps no settings and the steps give the exchange.
    assert recorded_payloads(item) == ({},)
    served = recorded_payload(item)
    assert served["messages"][0] == {"role": "system", "content": "Be precise"}
    assert served["response"]["choices"][0]["message"]["content"] == "Done"


def test_external_atif_projection_preserves_images_reasoning_and_tool_results():
    document = dict(atif_item().trajectory)
    document["steps"] = [
        {
            "step_id": 1,
            "source": "user",
            "message": [
                {"type": "text", "text": "Inspect"},
                {"type": "image", "source": {"media_type": "image/png", "path": "data:image/png;base64,AAAA"}},
            ],
        },
        {
            "step_id": 2,
            "source": "agent",
            "message": "",
            "reasoning_content": "Read it first",
            "tool_calls": [{"tool_call_id": "read-1", "function_name": "read", "arguments": {"path": "a"}}],
            "observation": {"results": [{"source_call_id": "read-1", "content": "ok"}]},
        },
        {"step_id": 3, "source": "agent", "message": "Done"},
    ]
    payload = recorded_payload(TrajectorySample(document))
    assert payload["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }
    assert payload["messages"][1]["reasoning_content"] == "Read it first"
    assert payload["messages"][1]["tool_calls"][0]["function"] == {"name": "read", "arguments": '{"path": "a"}'}
    assert payload["messages"][2] == {"role": "tool", "tool_call_id": "read-1", "content": "ok"}
    assert payload["response"]["choices"][0]["message"]["content"] == "Done"


@pytest.mark.parametrize(
    ("part", "reason"),
    [
        ({"type": "image"}, "image part needs source.path"),
        ({"type": "image", "source": {"media_type": "image/png"}}, "image part needs source.path"),
        ({"type": "image", "source": "data:image/png;base64,AAAA"}, "image part needs source.path"),
        ("data:image/png;base64,AAAA", "content parts must be objects"),
        ({"type": "text", "text": None}, "text part needs a string text"),
        ({"type": "text", "text": 1}, "text part needs a string text"),
    ],
)
@pytest.mark.parametrize("place", ["message", "observation"])
def test_external_atif_projection_refuses_a_malformed_content_part(part, reason, place):
    document = dict(atif_item().trajectory)
    content = [{"type": "text", "text": "Inspect"}, part]
    first = {"step_id": 1, "source": "user", "message": content}
    if place == "observation":
        first = {
            "step_id": 1,
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "read-1", "function_name": "read", "arguments": {}}],
            "observation": {"results": [{"source_call_id": "read-1", "content": content}]},
        }
    document["steps"] = [first, {"step_id": 2, "source": "agent", "message": "Done"}]
    with pytest.raises(ValueError, match=reason):
        recorded_payload(TrajectorySample(document))


@pytest.mark.parametrize("observation", ["ok", ["ok"], 1, True])
def test_external_atif_projection_refuses_an_observation_that_is_not_an_object(observation):
    document = dict(atif_item().trajectory)
    document["steps"] = [
        {"step_id": 1, "source": "user", "message": "Inspect"},
        {"step_id": 2, "source": "agent", "message": "Done", "observation": observation},
    ]
    with pytest.raises(ValueError, match="observation must be an object"):
        recorded_payload(TrajectorySample(document))


PNG = "data:image/png;base64,AAAA"


def image_document(path: str = PNG, source: str = "user", media_type: str = "image/png") -> dict:
    image = {"type": "image", "source": {"media_type": media_type, "path": path}}
    content = [{"type": "text", "text": "Inspect"}, image]
    steps = [
        {"step_id": 1, "source": "user", "message": "Hi"},
        {"step_id": 2, "source": source, "message": content},
        {"step_id": 3, "source": "agent", "message": "Done"},
    ]
    return {**atif_item().trajectory, "steps": steps}


def test_a_reader_of_text_refuses_an_image_and_does_not_train_on_the_text_alone():
    with pytest.raises(ValueError, match="reads text only"):
        trained_turns(image_document())


def test_a_reader_of_images_gets_the_parts_of_the_message():
    conversation, trained = trained_turns(image_document(), keep_images=True)
    assert conversation[1]["content"] == [
        {"type": "text", "text": "Inspect"},
        {"type": "image_url", "image_url": {"url": PNG}},
    ]
    assert conversation[0]["content"] == "Hi" and trained == [2]


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        (image_document("https://example.com/a.png"), "not an address or a path"),
        (image_document("images/a.png"), "not an address or a path"),
        (image_document("data:image/png;base64,A"), "valid base64"),
        (image_document("data:image/png;base64,"), "not empty"),
        (image_document("data:image/bmp;base64,AAAA", media_type="image/bmp"), "one of image/jpeg"),
        (image_document(source="agent"), "role assistant"),
        (image_document(source="system"), "role system"),
    ],
)
def test_a_reader_of_images_refuses_an_image_that_cannot_train(document, reason):
    with pytest.raises(ValueError, match=reason):
        trained_turns(document, keep_images=True)
