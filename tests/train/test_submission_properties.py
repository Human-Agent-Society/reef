"""A request may name many samples and an accepted submission may have lost its reply."""

from contextlib import closing
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.trainers import request_job_data
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.request_job_data import RequestInputs, RequestJobData
from reef.core.training_request import TrainingRequest
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import MessageError
from reef.protocol.training.job_data import JobData
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import job_data_key
from reef.storage.scenario.samples import consumed_sample_id
from reef.train.service.job_queue import JobQueueComponent
from tests.support.coordination import memory_coordination
from tests.support.job_data import submit_data
from tests.support.request_training import atif
from tests.support.samples import open_sample_store
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import recorded_trajectory

pytestmark = pytest.mark.property


# Fixes: f207af6ce
@settings(deadline=None, max_examples=18)
@given(st.integers(1, 8), st.integers(1, 4), st.booleans())
@example(3, 2, True)
def test_lost_replies_freeze_the_accepted_payload_across_restarts(count, retries, changed):
    ids = tuple(f"r{i}" for i in range(count))
    request = TrainingRequest("fit", "session", "artifact", id="request", samples=ids)
    data = JobData("first", tuple(recorded_trajectory(name, {}, 1.0) for name in ids), request=request)
    with closing(memory_coordination()) as coordination:
        view = JobQueueComponent(LocalFacts(), coordination.work_queue)
        view.require_checked = Mock(side_effect=lambda job: job)
        view.check_draft = Mock(return_value=frozenset({"text"}))
        submit = view.submit

        def lose_reply(job):
            submit(job)
            raise TimeoutError("reply lost")

        view.submit = lose_reply
        with closing(JobLoop(view, scenario="s")) as loop:
            with pytest.raises(TimeoutError, match="reply lost"):
                submit_data(loop, JobLoopState("base"), data, {"objective": "sft"})
            job_id = loop.job_id(request)
            [original] = coordination.work_queue.items(JOBS_QUEUE)
            assert original.payload["parameters"] == {"objective": "sft"}
        for attempt in range(retries):
            with closing(JobLoop(view, scenario="s")) as loop:
                written = Mock(side_effect=AssertionError("duplicate read"))
                state = JobLoopState("new" if changed else "base")
                commit = loop.submit(state, request, {"seed": attempt}, written)
                assert commit.result.training_job_id == job_id
                assert commit.consumed_ids == {request.id, *map(consumed_sample_id, ids)}
                [running] = JobLoopState.from_dict(commit.result.state).jobs
                assert running.start == "base" and running.cancelled is changed
                [item] = coordination.work_queue.items(JOBS_QUEUE)
                assert item.id == job_id and item.payload == original.payload
                written.assert_not_called()
        view.require_checked.assert_called_once()
        view.check_draft.assert_called_once()


# Fixes: 5ab30d088
@settings(max_examples=12, deadline=None)
@given(st.integers(9999, 15000), st.integers(0, 9998))
@example(10001, 0)
def test_large_request_wire_roundtrips_own_distinct_ordered_samples(count, repeat):
    samples = [f"sample-{index}" for index in range(count)]
    body = {"text": "train", "session": "s", "artifact_id": "a", "samples": samples}
    request = TrainingRequest.from_json(body, request_id="r")
    assert request.to_json()["samples"] == samples
    assert request.trained_count == count
    wire = request.to_json()
    assert TrainingRequest.from_json(wire, request_id="r") == request
    wire["samples"].clear()
    assert request.to_json()["samples"] == samples
    with pytest.raises(MessageError, match="distinct"):
        TrainingRequest.from_json({**body, "samples": [*samples, samples[repeat]]}, request_id="r")


# Fixes: 5637d0b09, 7b1e39cd9
@settings(max_examples=15, deadline=None)
@given(st.integers(2, 28), st.integers(1, 7))
@example(17, 3)
@example(3, 3)
def test_bounded_request_writes_reuse_only_the_listed_content_until_consumption(count, width):
    session, samples = open_sample_store(None, "s")
    with closing(session), pytest.MonkeyPatch.context() as patch:
        patch.setattr(request_job_data, "REQUEST_BATCH_SAMPLES", width)
        names = tuple(f"r{i}" for i in range(count))
        meta = {"kind": "trajectory", "scenarios": {"s": "train"}}
        samples.data.create(samples.owner, [NewItem(name, atif(name), meta) for name in names])
        trainer = samples.for_trainer("")
        job = RequestJobData(trainer, RequestInputs())
        read = Mock(wraps=trainer.read)
        patch.setattr(type(trainer), "read", read)
        request = TrainingRequest("train", "session", "artifact", id="r", samples=names)
        job.check_request(request)
        job.requests.refresh([request], None)
        read.assert_not_called()
        written = job.write(request)
        batches = [call.args[0] for call in read.call_args_list]
        assert sorted(map(len, batches)) == sorted(len(names[i : i + width]) for i in range(0, count, width))
        assert sorted(item for batch in batches for item in batch) == sorted(names)
        rows = written.directory.read().samples
        assert [row.trajectory["session_id"] for row in rows] == list(written.sample_ids)
        assert written.directory.key == job_data_key(JobData("renamed", rows))
        assert written.directory.key != job_data_key(JobData("renamed", rows[:-1]))

        read.reset_mock()
        assert job.write(request) is written and written.sample_ids == names
        read.assert_not_called()
        samples.data.update(samples.owner, [names[0]], {"group_id": "g1"})
        changed = job.write(request)
        assert read.called and changed.directory.key != written.directory.key
        assert changed.directory.read().samples[0].group_id == "g1"
        assert written.directory.read().samples[0].group_id is None

        # A refresh may omit a reserved request, then return a stale listing.
        job.requests.refresh([], None)
        job.consume(request.id)
        assert job.written is None
        job.requests.refresh([request], None)
        assert job.next_request() is None
