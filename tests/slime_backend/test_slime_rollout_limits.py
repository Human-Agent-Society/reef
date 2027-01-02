"""Exercise the training image's patched Slime generation path without starting a GPU server."""

import asyncio
import importlib.util
import sys
from types import SimpleNamespace

import httpx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.support.polling import WAIT_SECONDS


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.property
@settings(deadline=None, max_examples=16)
@given(st.integers(400, 599), st.integers(1, 8), st.integers(0, 3))
@example(400, 60, 0)
@example(503, 60, 0)
@example(429, 3, 1)
@example(401, 2, 3)
def test_only_failures_before_sending_a_rollout_request_retry(patched_slime, status, attempts, failures):
    http = load_module("http_utils", patched_slime / "slime/utils/http_utils.py")
    calls = []
    delays = []

    async def request(req):
        calls.append(req)
        if len(calls) <= failures:
            raise httpx.ConnectTimeout("not sent")
        return httpx.Response(status)

    async def delay(seconds):
        delays.append(seconds)

    http.asyncio = SimpleNamespace(sleep=delay, timeout=asyncio.timeout)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(request), timeout=None) as client:
            http._http_client = client
            with pytest.raises(httpx.ConnectTimeout if failures >= min(attempts, 3) else httpx.HTTPStatusError):
                await http.post("https://engine/generate", {"input_ids": [1]}, max_retries=attempts)

    asyncio.run(run())
    assert len(calls) == min(attempts, 3, failures + 1)
    assert all(req.extensions["timeout"]["read"] == 1800 for req in calls)
    assert delays == [1] * (len(calls) - 1)


@pytest.mark.integration
@pytest.mark.parametrize("failure", [httpx.ReadError, httpx.ReadTimeout, httpx.WriteError, httpx.RemoteProtocolError])
def test_an_ambiguous_post_failure_is_never_replayed(patched_slime, failure):
    http = load_module("http_utils", patched_slime / "slime/utils/http_utils.py")
    events = []

    async def request(req):
        events.append(req.method)
        raise failure("unknown generation outcome", request=req)

    async def delay(seconds):
        events.append("delay")

    http.asyncio = SimpleNamespace(sleep=delay, timeout=asyncio.timeout)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
            http._http_client = client
            with pytest.raises(failure, match="unknown generation outcome"):
                await http.post("https://engine/generate", {})

    asyncio.run(run())
    assert events == ["POST"]


@pytest.mark.integration
def test_distributed_errors_do_not_replay_locally_and_both_paths_have_a_deadline(patched_slime):
    http = load_module("http_utils", patched_slime / "slime/utils/http_utils.py")
    events = []

    async def dispatch(*args, **kwargs):
        events.append("remote")
        raise RuntimeError("worker lost")

    async def stall(*args, **kwargs):
        events.append("waiting")
        await asyncio.Event().wait()

    def timeout(seconds):
        events.append(seconds)
        return asyncio.timeout(seconds)

    async def run():
        http.POST_DEADLINE_SECONDS = 0.01
        http.asyncio = SimpleNamespace(sleep=asyncio.sleep, timeout=timeout)
        http._distributed_post_enabled = True
        http._http_client = SimpleNamespace(post=stall)
        actor = SimpleNamespace(do_post=SimpleNamespace(remote=dispatch))
        http._post_actors = [actor]
        with pytest.raises(RuntimeError, match="worker lost"):
            await http.post("https://engine/generate", {})
        actor.do_post.remote = stall
        with pytest.raises(TimeoutError):
            await http.post("https://engine/generate", {})
        http._post_actors.clear()
        with pytest.raises(TimeoutError):
            await http.post("https://engine/generate", {})

    asyncio.run(asyncio.wait_for(run(), timeout=WAIT_SECONDS))
    assert events == [0.01, "remote", 0.01, "waiting", 0.01, "waiting"]


@pytest.fixture
def rollout(patched_slime, monkeypatch):
    # Reward functions depend on optional math libraries. Supply scores directly on each sample.
    monkeypatch.setitem(sys.modules, "slime.rollout.rm_hub", SimpleNamespace(async_rm=None, batched_async_rm=None))
    module = load_module("slime.rollout.sglang_rollout", patched_slime / "slime/rollout/sglang_rollout.py")
    state = object.__new__(module.GenerateState)
    state.args = SimpleNamespace(
        dynamic_sampling_filter_path="filter",
        rollout_batch_size=3,
        over_sampling_batch_size=2,
        n_samples_per_prompt=1,
        rollout_all_samples_process_path=None,
        rollout_sample_filter_path=None,
        rollout_data_transport="object_store",
        partial_rollout=False,
        group_rm=False,
        reward_key=None,
    )
    state.sampling_params = {}
    state.reset()
    module.GenerateState = lambda args: state
    return module, state


@pytest.mark.integration
@pytest.mark.parametrize("asynchronous", [True, False])
def test_an_exhausted_filter_fails_and_the_next_rollout_starts_fresh(rollout, asynchronous):
    module, state = rollout
    generated = []

    async def generate(args, sample, *a, **kw):
        return sample

    module.generate_and_rm = generate
    module.load_function = lambda path: lambda args, group: False

    class Source:
        def get_samples(self, count):
            assert len(generated) + count <= 30
            start = len(generated)
            generated.extend(range(start, start + count))
            return [[module.Sample(index=i, prompt="p", response="r", reward=1.0)] for i in generated[start:]]

    class AsyncSource(Source):
        async def get_samples_async(self, count):
            return self.get_samples(count)

    source = AsyncSource() if asynchronous else Source()

    async def run():
        with pytest.raises(RuntimeError, match="30-group sampling budget"):
            await module.generate_rollout_async(state.args, 1, source.get_samples)
        assert generated == list(range(30))
        assert not state.pendings and not state.aborted and state.remaining_batch_size == 0
        generated.clear()
        module.load_function = lambda path: lambda args, group: group[0].index >= 2
        batch, _ = await module.generate_rollout_async(state.args, 2, source.get_samples)
        assert len(batch.samples) == 3
        assert all(group[0].index >= 2 for group in batch.samples)

    asyncio.run(asyncio.wait_for(run(), timeout=WAIT_SECONDS))


@pytest.mark.integration
def test_a_failed_generation_cancels_its_siblings_before_the_next_rollout(rollout):
    module, state = rollout
    state.args.n_samples_per_prompt = 2
    state.args.rollout_batch_size = state.args.over_sampling_batch_size = 1
    module.load_function = lambda path: lambda args, group: True
    cancelled = []
    waiting = asyncio.Event()

    async def generate(args, sample, *a, **kw):
        if sample.index == 0:
            await waiting.wait()
            raise httpx.ReadError("lost response")
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(sample.index)
            raise

    def source(count):
        return [[module.Sample(index=i, prompt="p", response="r", reward=1.0) for i in range(2)]]

    module.generate_and_rm = generate

    async def run():
        with pytest.raises(httpx.ReadError, match="lost response"):
            await module.generate_rollout_async(state.args, 1, source)
        assert cancelled == [1]
        assert not state.pendings and not state.aborted and state.remaining_batch_size == 0

    asyncio.run(asyncio.wait_for(run(), timeout=WAIT_SECONDS))


@pytest.mark.integration
def test_a_failed_server_abort_drains_unfinished_groups_before_reusing_the_manager(rollout):
    module, state = rollout
    state.args.rollout_batch_size = 1
    module.load_function = lambda path: lambda args, group: True
    pending = asyncio.Event()
    cleanup = []

    async def generate(args, sample, *a, **kw):
        if sample.index == 0:
            await pending.wait()
            return sample
        pending.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup.append(state.aborted)

    async def broken_abort(args, rollout_id):
        state.aborted = True
        raise RuntimeError("server abort failed")

    def source(count):
        return [[module.Sample(index=i, prompt="p", response="r", reward=1.0)] for i in range(count)]

    async def run():
        module.generate_and_rm = generate
        abort = module.abort
        module.abort = broken_abort
        with pytest.raises(RuntimeError, match="server abort failed"):
            await module.generate_rollout_async(state.args, 1, source)
        assert cleanup == [True]
        assert not state.pendings and not state.aborted and state.remaining_batch_size == 0
        module.abort = abort
        state.args.over_sampling_batch_size = 1
        batch, _ = await module.generate_rollout_async(state.args, 2, source)
        assert [group[0].index for group in batch.samples] == [0]

    asyncio.run(asyncio.wait_for(run(), timeout=WAIT_SECONDS))
