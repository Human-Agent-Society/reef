"""Task rollouts that overlap training, on Slime's own group generation and Reef's data source, without an engine."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("slime.rollout.sglang_rollout", reason="requires the Slime runtime")

from slime.rollout import sglang_rollout
from slime.rollout.base_types import iter_samples
from slime.utils.async_utils import get_async_loop

from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.dataset_source import ReefDatasetSource
from reef.train.slime_backend.engine_chat import EngineChat
from reef.train.slime_backend.fully_async_tasks import generate_task_batch, run_group
from reef.train.slime_backend.parameters import SlimeHarborSettings
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    RolloutCursorState,
    RolloutFields,
    SampleFields,
    TaskBatch,
    TaskJobSource,
    apply_rollout,
    task_batch_count,
)
from reef.train.slime_backend.rollouts import GENERATE_FUNCTION_PATH


class TaskRuns:
    """Stand in for the Harbor rollouts of a job: what each task's rollout does, and how often it started.

    A rollout that trains gives two training rows.

    ``failing`` names tasks whose rollout never gives a sample. ``held`` maps a task to the event that its rollouts
    wait for. ``turns`` is the number of event loop turns that another rollout takes, by task name. ``version`` is
    the weight version that samples a rollout that starts now. ``cleaned`` counts the cancelled rollouts that
    finished their cleanup.
    """

    def __init__(self) -> None:
        self.failing: set[str] = set()
        self.held: dict[str, asyncio.Event] = {}
        self.turns: dict[str, int] = {}
        self.started: Counter[str] = Counter()
        self.version = 1
        self.cleaned = 0

    async def generate(self, args: SlimeArguments, sample: Any, sampling_params: dict[str, Any]) -> Any:
        task = sample.metadata["task"]
        self.started[task] += 1
        version = str(self.version)
        try:
            if task in self.held:
                await self.held[task].wait()
            for _ in range(self.turns.get(task, 0)):
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.cleaned += 1
            raise
        if task == "broken":
            raise RuntimeError("the rollout function is broken")
        row = SampleFields((1, 2), 1, (1,), (-0.5,), 1.0, "completed", False, weight_versions=(version,))
        failed = task in self.failing
        return apply_rollout(
            sample, RolloutFields.removed("the sandbox did not start", 0) if failed else RolloutFields((row, row))
        )


class Job:
    """One overlapping task job in a save root, driven as ``SlimeJobRunner`` does."""

    def __init__(
        self,
        root: Path,
        names: list[str],
        *,
        batch_size: int,
        factor: int = 1,
        shuffle: bool = False,
        age: int | None = None,
    ) -> None:
        self.harbor = SlimeHarborSettings(max_weights_age=age)
        self.root, self.names, self.batch_size, self.factor = root, names, batch_size, factor
        self.args = SlimeArguments(
            save_hf=str(root / "hf" / "{rollout_id}"),
            prompt_data=None,
            hf_checkpoint="/models/m",
            rollout_batch_size=batch_size,
            n_samples_per_prompt=2,
            rollout_seed=5,
            rollout_shuffle=shuffle,
            buffer_filter_path=None,
            fully_async_group_prefetch_factor=factor,
            sglang_server_concurrency=512,
            rollout_num_engines=1,
            sglang_dp_size=1,
            rollout_temperature=1.0,
            rollout_top_p=1.0,
            rollout_top_k=-1,
            rollout_max_response_len=8,
            rollout_stop=None,
            rollout_stop_token_ids=None,
            rollout_skip_special_tokens=False,
            partial_rollout=False,
            group_rm=False,
            custom_generate_function_path=None,
            custom_rm_path=None,
            sglang_enable_deterministic_inference=False,
            rollout_sample_hook_path=None,
            rollout_sample_filter_path=None,
            rollout_data_transport="object-store",
        )
        self.source = ReefDatasetSource(self.args)
        self.token = ""

    @property
    def steps(self) -> int:
        return task_batch_count(len(self.names), self.batch_size)

    def start_driver(self, token: str, cursor: RolloutCursorState) -> None:
        """Record the job for a new driver that continues from ``cursor``."""
        self.token = token
        tasks = tuple((name, str(self.root / name)) for name in self.names)
        source = TaskJobSource("job", token, tasks, self.harbor, str(self.root), 30.0, 0, cursor)
        (self.root / DATASET_FILE).write_text(json.dumps(source.to_record()))

    def batch(self, rollout_id: int) -> tuple[TaskBatch, list[Any]]:
        output = generate_task_batch(self.args, rollout_id, self.source)
        recorded = TaskBatch.read(self.root, token=self.token, rollout_id=rollout_id)
        assert isinstance(output.samples, list) and len(output.samples) == self.batch_size
        assert {sample.metadata["prompt_id"] for sample in iter_samples(output.samples)} == {
            group.prompt_id for group in recorded.groups
        }
        assert len(self.pool.running) <= self.batch_size * (1 + self.factor)
        return recorded, output.samples

    @property
    def pool(self) -> Any:
        return self.source.consumers["fully_async"]


@contextlib.contextmanager
def task_runs() -> Iterator[TaskRuns]:
    runs = TaskRuns()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sglang_rollout, "load_tokenizer", lambda *args, **kwargs: None)
        patch.setattr(sglang_rollout, "load_processor", lambda *args, **kwargs: None)
        # Slime caches the functions that it loads, so the test replaces the loader instead of the function.
        functions = {GENERATE_FUNCTION_PATH: runs.generate}
        patch.setattr(sglang_rollout, "load_function", functions.__getitem__)
        sglang_rollout.GenerateState.clear_instances()
        try:
            yield runs
        finally:
            sglang_rollout.GenerateState.clear_instances()


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    count=st.integers(1, 9),
    batch_size=st.integers(1, 4),
    factor=st.integers(1, 2),
    shuffle=st.booleans(),
    turns=st.lists(st.integers(0, 6), min_size=9, max_size=9),
    failing=st.sets(st.integers(0, 8)),
    restarts=st.lists(st.tuples(st.integers(1, 9), st.integers(0, 9)), max_size=3),
)
@example(7, 2, 1, False, [0, 6, 0, 0, 0, 0, 0, 0, 0], {3}, [(2, 1)])
@example(5, 3, 2, True, [3, 0, 2, 0, 1, 0, 0, 0, 0], set(), [(1, 0), (2, 1)])
def test_every_planned_group_trains_once_whatever_finishes_first_and_wherever_a_driver_restarts(
    count, batch_size, factor, shuffle, turns, failing, restarts
) -> None:
    """Each restart stops the job after ``stop`` steps and goes on from the checkpoint of an earlier step."""
    with TemporaryDirectory() as directory, task_runs() as runs:
        names = [f"t{index}" for index in range(count)]
        runs.failing = {f"t{index}" for index in failing}
        runs.turns = {f"t{index}": count for index, count in enumerate(turns)}
        job = Job(Path(directory), names, batch_size=batch_size, factor=factor, shuffle=shuffle)
        job.start_driver("driver-0", RolloutCursorState())
        # What the checkpoint of each step holds: the groups trained so far, and the recorded cursor.
        checkpoints: list[tuple[list[str], Any]] = [([], RolloutCursorState().to_record())]
        stops = list(restarts)
        driver = 0
        while len(checkpoints) <= job.steps:
            step = len(checkpoints)
            if stops and stops[0][0] == step:
                _, back = stops.pop(0)
                del checkpoints[max(1, step - back) :]
                driver += 1
                cursor = RolloutCursorState.from_record(json.loads(json.dumps(checkpoints[-1][1])))
                assert cursor.finished(count) == (len(checkpoints) - 1) * batch_size
                job.start_driver(f"driver-{driver}", cursor)
                step = len(checkpoints)
            recorded, _ = job.batch(step)
            checkpoints.append(
                ([*checkpoints[-1][0], *(group.prompt_id for group in recorded.groups)], recorded.cursor)
            )
        trained, cursor = checkpoints[-1]
        planned = math.ceil(count / batch_size) * batch_size
        assert sorted(trained) == sorted(f"e{index // count}-c{index % count}" for index in range(planned))
        # The last step leaves no group behind, in the record or in the manager.
        assert cursor["pending"] == [] and not job.pool.running
        if not driver:
            assert sum(runs.started.values()) == 2 * planned
        job.pool.close()


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    count=st.integers(1, 24),
    batch_size=st.integers(1, 4),
    factor=st.integers(0, 3),
    slack=st.integers(0, 3),
    turns=st.lists(st.integers(0, 40), min_size=24, max_size=24),
)
@example(16, 2, 1, 1, [0, 40, 0, 40, 0, 40, *[0] * 18])
@example(8, 2, 1, 0, [40, *[0] * 23])
def test_no_group_trains_past_the_age_limit_and_every_group_still_trains_once(
    count, batch_size, factor, slack, turns
) -> None:
    """The least limit, ``1 + factor``, leaves no choice between groups, and each further step leaves more."""
    limit = 1 + factor + slack
    with TemporaryDirectory() as directory, task_runs() as runs:
        names = [f"t{index}" for index in range(count)]
        runs.turns = dict(zip(names, turns, strict=False))
        job = Job(Path(directory), names, batch_size=batch_size, factor=factor, age=limit)
        job.start_driver("driver", RolloutCursorState())
        trained = []
        for step in range(1, job.steps + 1):
            runs.version = step
            recorded, _ = job.batch(step)
            trained += [group.prompt_id for group in recorded.groups]
            assert all(step - min(group.weight_versions) <= limit for group in recorded.groups)
        assert len(set(trained)) == len(trained) == job.steps * batch_size
        job.pool.close()


@pytest.mark.integration
def test_a_step_waits_for_a_slow_task_only_when_the_age_limit_needs_it(tmp_path) -> None:
    with task_runs() as runs:
        runs.held["t1"] = asyncio.Event()
        job = Job(tmp_path, [f"t{index}" for index in range(12)], batch_size=2, age=3)
        job.start_driver("driver", RolloutCursorState())
        for step in range(1, 4):
            assert "t1" not in [group.task for group in job.batch(step)[0].groups]
        loop = get_async_loop().loop
        loop.call_soon_threadsafe(loop.call_later, 0.2, runs.held["t1"].set)
        assert "t1" in [group.task for group in job.batch(4)[0].groups]
        assert runs.held["t1"].is_set()
        job.pool.close()


@pytest.mark.integration
def test_a_slow_task_holds_up_neither_the_steps_nor_their_checkpoints_and_trains_with_its_old_weights(
    tmp_path,
) -> None:
    with task_runs() as runs:
        runs.held["t1"] = asyncio.Event()
        runs.failing = {"t2"}
        job = Job(tmp_path, [f"t{index}" for index in range(8)], batch_size=2)
        job.start_driver("driver", RolloutCursorState())
        batches = []
        for step in range(1, 4):
            runs.version = step
            batches.append(job.batch(step)[0])
            # The checkpoint of the step holds the slow task as unfinished.
            assert "e0-c1" in [record["prompt_id"] for record in batches[-1].cursor["pending"]]
        assert "t1" not in {group.task for batch in batches for group in batch.groups}
        runs.version = 4
        get_async_loop().loop.call_soon_threadsafe(runs.held["t1"].set)
        last, samples = job.batch(4)
        slow = next(group for group in last.groups if group.task == "t1")
        assert slow.weight_versions == (1,)
        assert all(sample.weight_versions == ["1"] for sample in iter_samples(samples) if sample.prompt == "t1")
        # Slime's own asynchronous functions start a failed task again without end.
        assert runs.started == Counter({f"t{index}": 2 for index in range(8)})
        failed = [group for batch in [*batches, last] for group in batch.groups if group.task == "t2"]
        assert [group.weight_versions for group in failed] == [()]


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["detach", "new driver", "broken rollout", "dispose"])
def test_the_running_groups_end_with_their_driver(tmp_path, ending) -> None:
    with task_runs() as runs:
        runs.held = {"t2": asyncio.Event(), "t3": asyncio.Event()}
        if ending == "broken rollout":
            runs.held["t5"] = asyncio.Event()
        names = ["t0", "t1", "t2", "t3", "broken" if ending == "broken rollout" else "t4", "t5"]
        job = Job(tmp_path, names, batch_size=2)
        job.start_driver("first", RolloutCursorState())
        recorded, _ = job.batch(0)
        if ending == "detach":
            assert job.pool.pause(drain=False)
            job.pool.resume()
        elif ending == "broken rollout":
            # The other groups never complete, and the batch does not wait for them.
            with pytest.raises(RuntimeError, match="rollout function is broken"):
                job.batch(1)
        elif ending == "new driver":
            del runs.held["t2"], runs.held["t3"]
            job.start_driver("second", RolloutCursorState.from_record(recorded.cursor))
            assert {group.task for group in job.batch(1)[0].groups} == {"t2", "t3"}
        job.pool.close()
        assert runs.cleaned == (6 if ending == "broken rollout" else 4)
        assert not job.pool.running and not job.pool.ending


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["a rollout fails", "cancel"])
def test_a_group_ends_only_after_each_of_its_rollouts_removed_its_sandbox(monkeypatch, ending) -> None:
    removed: list[int] = []
    running = asyncio.Event()

    async def rollout(args: SlimeArguments, sample: Any, sampling_params: dict[str, Any]) -> Any:
        if sample.index == 0 and ending == "a rollout fails":
            await running.wait()
            raise RuntimeError("one rollout failed")
        try:
            if sample.index == 1:
                running.set()
            await asyncio.Event().wait()
        finally:
            # The second sandbox takes longer, and a second cancel would interrupt its removal.
            for _ in range(10 * sample.index):
                await asyncio.sleep(0)
            removed.append(sample.index)

    async def run_and_end() -> None:
        samples = [SimpleNamespace(index=index, session_id=None) for index in range(2)]
        args = SlimeArguments(sglang_enable_deterministic_inference=False)
        group = asyncio.ensure_future(run_group(args, samples, SimpleNamespace(sampling_params={})))
        await running.wait()
        if ending == "cancel":
            group.cancel()
        await asyncio.wait({group})
        assert removed == ([0, 1] if ending == "cancel" else [1])
        with pytest.raises(asyncio.CancelledError if ending == "cancel" else RuntimeError):
            group.result()

    monkeypatch.setattr("reef.train.slime_backend.fully_async_tasks.generate_and_rm", rollout)
    asyncio.run(run_and_end())


@pytest.mark.integration
def test_a_snapshot_neither_waits_for_the_running_groups_nor_stops_them(tmp_path) -> None:
    with task_runs() as runs:
        runs.held["t1"] = asyncio.Event()
        job = Job(tmp_path, ["t0", "t1", "t2", "t3"], batch_size=2)
        job.start_driver("driver", RolloutCursorState())
        job.batch(0)
        state = job.source.state_dict()
        assert [record["prompt_id"] for record in state["metadata"]["reef_cursor_state"]["pending"]] == [
            "e0-c1",
            "e0-c3",
        ]
        get_async_loop().loop.call_soon_threadsafe(runs.held["t1"].set)
        assert {group.task for group in job.batch(1)[0].groups} == {"t1", "t3"}
        with pytest.raises(ValueError, match="training batches only"):
            generate_task_batch(job.args, 2, job.source, evaluation=True)
        with pytest.raises(RuntimeError, match="fill no batch"):
            job.batch(2)
        with pytest.raises(RuntimeError, match="no task batch of rollout 2"):
            TaskBatch.read(tmp_path, token="driver", rollout_id=2)


class Utf8Tokenizer:
    """One token per UTF-8 byte, so that a character can have tokens in two parts of a reply."""

    def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
        return bytes(tokens).decode(errors="replace")


class UpdatingChat(EngineChat):
    """Engines that sample ``reply`` and abort each call after the next number of tokens of ``cuts``.

    Each abort is a weight update, so it raises the weight version by one.
    """

    def __init__(self, reply: str, cuts: list[int], **options: Any) -> None:
        super().__init__(
            "http://router",
            model_path="m",
            timeout_s=options.pop("timeout_s", 30.0),
            runtime_load_id="load",
            distribution={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            topk_logprobs=2,
            **options,
        )
        self.tokenizer = Utf8Tokenizer()
        self.reply = reply.encode()
        self.cuts = list(cuts)
        self.version = 1
        self.sampled: list[str] = []

    def render(self, messages, template_kwargs) -> list[int]:
        return [1, 2, 3]

    def generate(self, body, *, routing_key=None) -> tuple[int, Any]:
        assert body["input_ids"][:3] == [1, 2, 3]
        sampled = len(body["input_ids"]) - 3
        assert bytes(body["input_ids"][3:]) == self.reply[:sampled]
        limit = body["sampling_params"]["max_new_tokens"]
        assert limit > 0
        rest = self.reply[sampled:]
        finish = "stop" if len(rest) <= limit else "length"
        tokens = rest[:limit]
        if self.cuts:
            cut = self.cuts.pop(0)
            if cut < len(tokens):
                tokens, finish = tokens[:cut], "abort"
        version, meta = self.version, {}
        if finish == "abort":
            self.version += 1
        if tokens:
            self.sampled.append(str(version))
        if tokens or finish != "abort":
            pairs = [[-(sampled + index + 1) / 8, token, None] for index, token in enumerate(tokens)]
            heads = [[[value, token, None], [-9.0, 0, None]] for value, token, _ in pairs]
            meta = {"output_token_logprobs": pairs, "output_top_logprobs": heads}
        return 200, {
            "text": tokens.decode(errors="replace"),
            "meta_info": {**meta, "finish_reason": {"type": finish}, "weight_version": str(version)},
        }


def ask(chat: EngineChat, limit: int) -> tuple[int, Any]:
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": limit}
    return chat.answer("/v1/chat/completions", payload)


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(st.text(min_size=1, max_size=8), st.lists(st.integers(0, 6), max_size=5), st.integers(1, 30))
@example("né€", [2, 0, 2], 30)
@example("abcdef", [3, 2], 4)
def test_a_call_that_weight_updates_interrupt_equals_an_uninterrupted_one_and_names_every_version(
    reply, cuts, limit
) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("reef.train.slime_backend.engine_chat.ABORT_RETRY_SECONDS", 0)
        status, whole = ask(UpdatingChat(reply, [], continue_aborted=True), limit)
        chat = UpdatingChat(reply, cuts, continue_aborted=True)
        assert (status, 200) == (200, ask(chat, limit)[0])
        chat = UpdatingChat(reply, cuts, continue_aborted=True)
        _, answer = ask(chat, limit)
    versions = answer["training"].pop("weight_versions", None)
    version = answer["training"].pop("weight_version")
    assert whole["training"].pop("weight_version") == "1"
    assert answer["training"] == whole["training"]
    assert answer["choices"] == whole["choices"] and answer["usage"] == whole["usage"]
    # Only an update that came after the first token of the reply leaves more than one version.
    assert versions is None or len(versions) > 1
    assert (versions or [version]) == chat.sampled and version == chat.sampled[-1]
    if chat.version == 1:
        assert versions is None and version == "1"


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(st.lists(st.integers(0, 6), min_size=1, max_size=4), st.booleans(), st.sampled_from(["END", ["zz", "END"]]))
@example([4], False, "END")
@example([6], True, "END")
def test_a_stop_string_that_a_weight_update_cuts_still_ends_the_reply(cuts, keep_stop, stop) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("reef.train.slime_backend.engine_chat.ABORT_RETRY_SECONDS", 0)
        # These engines miss the stop string, as SGLang does when its tokens belong to two requests.
        chat = UpdatingChat("abcENDtail", cuts, continue_aborted=True)
        reply = chat.sample(
            [1, 2, 3], {"max_new_tokens": 30, "stop": stop, "no_stop_trim": keep_stop}, routing_key=None
        )
    assert bytes(reply.tokens) == b"abcEND" and reply.finish == "stop"
    assert reply.text == ("abcEND" if keep_stop else "abc")
    assert reply.heads is not None
    assert len(reply.log_probs) == len(reply.heads[0]) == len(reply.heads[1]) == 6


@pytest.mark.integration
def test_an_aborted_call_ends_when_its_rollout_has_ended_or_its_time_is_up() -> None:
    # Without overlap, the abort means that Slime ended the rollout: the engines get no second request.
    chat = UpdatingChat("abcdef", [2, 2])
    status, answer = ask(chat, 10)
    assert status == 200 and answer["choices"][0]["finish_reason"] == "abort" and chat.cuts == [2]
    chat = UpdatingChat("abcdef", [0] * 10_000, timeout_s=0.2, continue_aborted=True)
    status, answer = ask(chat, 10)
    assert status == 502 and "weight updates interrupted the call" in answer["error"]["message"]
