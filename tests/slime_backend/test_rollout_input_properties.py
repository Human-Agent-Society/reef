"""The Slime engine request and wire payload preserve the training inputs."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import LocalJobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.slime_backend.arguments import slime_options
from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.engine_chat import EngineChat, TrialEngineChat, chat_request
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import CHAT_COMPLETIONS_PATH, HarborSettings
from tests.support.chat_templates import CharTemplate
from tests.support.polling import WAIT_SECONDS
from tests.support.request_training import atif

limit = st.one_of(st.none(), st.integers(1, 40))


@pytest.mark.property
@settings(deadline=None, max_examples=24)
@given(st.from_regex("[a-z]{1,8}/[a-z]{1,12}", fullmatch=True), st.booleans())
@example("run/options", False)
@example("run/options", True)
def test_worker_configuration_resolves_across_directory_changes_without_collapsing_link_parents(path, absolute):
    with TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp).resolve()
        patch.chdir(root)
        plain = slime_options(
            {"training_backend_options": {"sglang-config": path, "eval-config": path, "custom-rm-path": path}}
        )
        assert plain["sglang-config"] == plain["eval-config"] == str(root / path)
        assert plain["custom-rm-path"] == path
        alias = root / path
        alias.parent.mkdir(exist_ok=True)
        target = root / "target-dir"
        (target / "sub").mkdir(parents=True)
        alias.symlink_to(target / "sub")
        expected = target / "options"
        expected.touch()
        value = str(alias / ".." / "options") if absolute else f"./{path}/./../options"
        options = {"sglang-config": value, "eval-config": value, "custom-rm-path": value}
        resolved = slime_options({"training_backend_options": options})
        patch.chdir(target)
        for flag in ("sglang-config", "eval-config"):
            assert resolved[flag] == str(alias / ".." / "options")
            assert Path(resolved[flag]).samefile(expected)
        assert resolved["custom-rm-path"] == value


@pytest.mark.property
@given(st.lists(st.integers(0, 3), min_size=2, max_size=12))
@example([0, 1, 0])
def test_sticky_router_keys_are_per_trial_even_when_calls_interleave(order):
    engine = EngineChat(
        "http://router",
        model_path="m",
        runtime_load_id="weights",
        timeout_s=10,
        distribution={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )
    engine.render = Mock(return_value=[1])

    trials = [TrialEngineChat(engine, {"max_new_tokens": i + 1}) for i in range(4)]
    keys = {}
    healthy = MagicMock()
    healthy.__enter__.return_value = healthy
    healthy.status = 200
    healthy.read.return_value = json.dumps(
        {"text": "ok", "meta_info": {"output_token_logprobs": [[-0.2, 7]]}}
    ).encode()
    with patch("urllib.request.urlopen") as send:
        # Exercise each routing key across both failure and retry, reversing the interleaving.
        for attempts, error in ((order, True), (order[::-1], False)):
            send.side_effect = OSError("router unavailable") if error else None
            send.return_value = healthy
            for index in attempts:
                status, reply = trials[index].answer(
                    CHAT_COMPLETIONS_PATH, {"messages": [{"role": "user", "content": "go"}]}
                )
                assert status == (502 if error else 200)
                if not error:
                    assert reply["training"]["tokens"] == [1, 7]
                request = send.call_args.args[0]
                assert request.full_url == "http://router/generate" and send.call_args.kwargs["timeout"] == 10
                assert json.loads(request.data)["sampling_params"]["max_new_tokens"] == index + 1
                key = request.get_header("X-smg-routing-key")
                assert key and keys.setdefault(index, key) == key
    assert len(set(keys.values())) == len(set(order))


# Fixes: 14940c1d1, cab1e59e5, 177a0eced
@pytest.mark.property
@given(st.integers(1, 40), st.integers(1, 40), st.integers(1, 40), limit, limit, st.booleans())
@example(10, 10, 3, None, None, False)
@example(11, 10, 8, 3, 4, False)
def test_rollout_text_omits_the_end_token_but_training_uses_the_whole_response(
    context, prompt, agent, job, trial, skip
):
    engine = EngineChat(
        "http://router",
        model_path="m",
        runtime_load_id="weights",
        timeout_s=10,
        distribution={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        max_response_tokens=job,
        max_context_tokens=context,
        template_kwargs={"budget": job, "mode": "default"},
    )
    engine.render = Mock(return_value=[5] * prompt)

    def generate(body, *, routing_key=None):
        sampling = body["sampling_params"]
        assert sampling["stop"] == [f"end-{agent}"]
        assert engine.render.call_args.args[1] == {"budget": job, "mode": "override"}
        assert sampling.get("skip_special_tokens", True) is True
        assert sampling["max_new_tokens"] == room
        return 200, {
            "text": "a" * (room - 1),
            "meta_info": {
                "output_token_logprobs": [[-0.5, 7, None]] * (room - 1) + [[-0.25, 9, None]],
                "finish_reason": {"type": "stop"},
            },
        }

    engine.generate = Mock(side_effect=generate)
    options = {"max_new_tokens": trial, "skip_special_tokens": skip, "stop": [f"end-{agent}"]}
    chat = TrialEngineChat(engine, options)
    options["stop"].append("later")
    room = min(bound for bound in (context - prompt, agent, job, trial) if bound is not None)
    status, result = chat.answer(
        CHAT_COMPLETIONS_PATH,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": agent,
            "chat_template_kwargs": {"mode": "override"},
        },
    )
    if room <= 0:
        assert status == 400 and chat.context_refused
        engine.generate.assert_not_called()
        # A subsequent malformed request must clear this trial's context refusal.
        assert chat.answer(CHAT_COMPLETIONS_PATH, {})[0] == 400
        assert not chat.context_refused
        return
    assert status == 200 and not chat.context_refused
    assert result["usage"]["total_tokens"] == prompt + room
    assert result["choices"][0]["message"]["content"] == "a" * (room - 1)
    assert result["training"]["tokens"] == [5] * prompt + [7] * (room - 1) + [9]
    assert result["training"]["loss_mask"] == [1] * room
    assert result["training"]["rollout_log_probs"] == [-0.5] * (room - 1) + [-0.25]
    assert result["training"]["runtime_load_id"] == "weights"
    assert result["training"]["response_message"] == result["choices"][0]["message"]
    assert result["training"]["response_length"] == result["usage"]["completion_tokens"] == room
    assert result["training"]["prompt_length"] == result["usage"]["prompt_tokens"] == prompt


# Fixes: 065b6f72d, 2a4a0c9c0, 32a87270c
@pytest.mark.property
@given(st.lists(st.text(alphabet="abc!?01é猫", min_size=1, max_size=10), min_size=1, max_size=6), st.booleans())
def test_sft_trains_every_assistant_token_even_if_reward_is_absent_or_null(answers, dotted):
    samples = []
    for answer in answers:
        doc = atif("q")
        doc["steps"].append({"step_id": 2, "source": "agent", "message": answer})
        samples.extend([TrajectorySample(doc), TrajectorySample({**doc, "extra": {"reef": {"reward": None}}})])
    rendered, omitted = rendered_job_data(JobData("recorded", tuple(samples)), CharTemplate())
    assert not omitted
    objective = "reef.train.slime_backend.objectives.sft:SftAlgorithm" if dotted else "sft"
    payload = prepare_slime_job(rendered, objective, {}, StepScheduling(), step_size=1).payload
    rows = to_slime_rollout_data(payload, resolve_loss_family("sft"))
    assert rows["tokens"] == [[2, 213, 9, *(100 + ord(c) for c in answer)] for answer in answers for _ in range(2)]
    assert rows["loss_masks"] == [[1] * len(answer) for answer in answers for _ in range(2)]
    assert rows["rewards"] == [0.0] * len(samples)
    assert rows["response_lengths"] == [len(answer) for answer in answers for _ in range(2)]
    assert rows["rollout_ids"] == list(range(len(samples)))
    assert rows["external_step_sizes"] == [1] * len(samples)


# Fixes: a0dedd13d
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.lists(st.from_regex("[a-z]{1,8}", fullmatch=True), min_size=1, max_size=5, unique=True))
def test_rollout_manifest_names_tasks_through_their_job_mount(names):
    from reef.protocol.samples import TaskFiles
    from tests.support.slime_stack import Stack

    with TemporaryDirectory() as directory:
        root = Path(directory)
        stack = Stack(root)
        files = LocalTaskFileStore()
        with closing(stack.component), closing(SQLiteDataStore(None, files)) as store:
            samples = []
            for name in names:
                path = root / "copies" / name
                path.mkdir(parents=True)
                (path / "task.toml").write_text('version = "1.0"')
                samples.append(
                    TaskSample(
                        path, metadata={"task": {"name": name}}, files=TaskFiles("part", files.write("part", path))
                    )
                )
            mount = root / "task mount"
            mount.symlink_to(root / "copies")
            data = store.job_directories.write(JobData("tasks", tuple(samples)))
            data = replace(data, reader=LocalJobData(data.path, tuple(mount / name for name in names)))
            job = TrainingJob("job", "slime", stack.start, data, {}, scenario="s")
            stack.component.run_slime_loop = Mock(return_value={})
            stack.component.run_task_job(job, root, HarborSettings(), None)
            from reef.train.slime_backend.rollout_state import TaskJobSource

            record = read_json(root / DATASET_FILE)
            assert record["tasks"] == [[name, str(mount / name)] for name in names]
            restored = TaskJobSource.from_record(record)
            assert restored.job_id == job.job_id and restored.skip_rollouts == 0
            assert [name for name, _ in restored.tasks] == names
            assert all(Path(path).samefile(root / "copies" / name) for name, path in restored.tasks)


# Fixes: 5b94174a2
@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=8))
@example([False, True])
def test_failed_builds_are_shared_within_a_group_and_retried_between_groups(outcomes):
    import asyncio
    from types import SimpleNamespace

    from reef.train.slime_backend.rollouts import HarborRolloutSession

    builds = []
    started, release = asyncio.Event(), asyncio.Event()

    async def build(path):
        started.set()
        await release.wait()
        builds.append(path)
        return ("", None) if outcomes[len(builds) - 1] else ("failed", "sandbox_start_failed")

    async def scenario():
        task = Path("task")
        session = SimpleNamespace(
            runner=SimpleNamespace(builds_environment_first=lambda path: True),
            builds={},
            build=build,
            on_own_loop=lambda work: work,
        )
        cancelled = asyncio.create_task(HarborRolloutSession.built(session, task, 0))
        await asyncio.wait_for(started.wait(), timeout=WAIT_SECONDS)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        release.set()
        for group in range(len(outcomes)):
            results = await asyncio.gather(*(HarborRolloutSession.built(session, task, group) for _ in range(3)))
            expected = ("", None) if any(outcomes[: group + 1]) else ("failed", "sandbox_start_failed")
            assert results == [expected] * 3
        attempts = outcomes.index(True) + 1 if True in outcomes else len(outcomes)
        assert builds == [task] * attempts

    asyncio.run(scenario())


@pytest.mark.property
@given(
    st.integers(1, 100),
    st.sampled_from(["max_tokens", "max_completion_tokens"]),
    st.text(alphabet="abc", min_size=1, max_size=8),
)
def test_null_chat_settings_preserve_alias_training_data_and_the_effective_token_limit(limit, key, model):
    messages = [{"role": "user", "content": "go"}]
    body = {"messages": messages, key: limit}
    nulls = dict.fromkeys(["max_tokens", "max_completion_tokens", "temperature", "n", "model"])
    assert chat_request({**nulls, **body}) == chat_request(body)
    engine = EngineChat(
        "http://router",
        model_path=model,
        runtime_load_id="weights",
        timeout_s=10,
        distribution={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )
    engine.render = Mock(return_value=[1])
    engine.generate = Mock(return_value=(200, {"text": "yes", "meta_info": {"output_token_logprobs": [[-0.1, 2]]}}))

    def complete(request):
        status, response = engine.answer(CHAT_COMPLETIONS_PATH, request)
        assert status == 200
        return response["model"], response["training"], engine.generate.call_args.args[0]

    first = complete(body)
    assert first[0] == model and first[2]["sampling_params"]["max_new_tokens"] == limit
    assert complete({**nulls, **body}) == first
    assert complete({**body, "model": "alias"}) == ("alias", *first[1:])
    assert complete({"messages": messages}) == complete({**nulls, "messages": messages})
