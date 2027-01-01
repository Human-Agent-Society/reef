"""The Slime engine request and wire payload preserve the training inputs."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.chat_templates import CharTemplate
from tests.support.request_training import atif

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

pytestmark = pytest.mark.property
limit = st.one_of(st.none(), st.integers(1, 40))


@given(st.from_regex("[a-z]{1,8}/[a-z]+", fullmatch=True))
@example("run/options")
def test_slime_configuration_files_are_resolved_before_starting_workers(path):
    options = {"sglang-config": path, "eval-config": path, "custom-rm-path": path}
    resolved = slime_options({"training_backend_options": options})
    assert resolved["sglang-config"] == resolved["eval-config"] == str(Path.cwd() / path)
    assert resolved["custom-rm-path"] == path


@given(st.sampled_from(["sglang-config", "eval-config"]), st.booleans())
def test_worker_paths_follow_links_before_parent_components(option, absolute):
    with TemporaryDirectory(dir=Path.cwd()) as scratch:
        root = Path(scratch)
        (root / "real/sub").mkdir(parents=True)
        (root / "alias").symlink_to("real/sub")
        expected = root / "real/options"
        expected.touch()
        path = root / "alias/../options"
        value = path if absolute else path.relative_to(Path.cwd())
        resolved = slime_options({"training_backend_options": {option: str(value)}})
        assert Path(resolved[option]).is_absolute()
        assert Path(resolved[option]).samefile(expected)


@given(st.from_regex("[a-z]{1,10}", fullmatch=True))
def test_anchored_worker_paths_remove_current_directory_but_keep_parent_steps(name):
    options = {"sglang-config": f"./{name}/./../worker.yaml"}
    resolved = slime_options({"training_backend_options": options})
    assert resolved["sglang-config"] == str(Path.cwd() / name / ".." / "worker.yaml")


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
    trials = [TrialEngineChat(engine, {}) for _ in range(4)]
    keys = {}
    with patch("urllib.request.urlopen", side_effect=OSError("router unavailable")) as send:
        for index in order:
            status, _ = trials[index].answer(CHAT_COMPLETIONS_PATH, {"messages": [{"role": "user", "content": "go"}]})
            assert status == 502
            key = send.call_args.args[0].get_header("X-smg-routing-key")
            assert key and keys.setdefault(index, key) == key
    assert len(set(keys.values())) == len(keys)


# Fixes: 14940c1d1, cab1e59e5, 177a0eced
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
    chat = TrialEngineChat(engine, {"max_new_tokens": trial, "skip_special_tokens": skip, "stop": [f"end-{agent}"]})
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
        return
    assert status == 200 and not chat.context_refused
    assert result["usage"]["total_tokens"] == prompt + room
    assert result["choices"][0]["message"]["content"] == "a" * (room - 1)
    assert result["training"]["tokens"] == [5] * prompt + [7] * (room - 1) + [9]
    assert result["training"]["loss_mask"] == [1] * room
    assert result["training"]["rollout_log_probs"] == [-0.5] * (room - 1) + [-0.25]
    assert result["training"]["runtime_load_id"] == "weights"


# Fixes: 065b6f72d, 2a4a0c9c0, 32a87270c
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


# Fixes: a0dedd13d
@settings(max_examples=10, deadline=None)
@given(st.lists(st.from_regex("[a-z]{1,8}", fullmatch=True), min_size=1, max_size=5, unique=True))
def test_rollout_manifest_names_tasks_through_their_job_mount(names):
    from tests.support.slime_stack import Stack

    from reef.protocol.samples import TaskFiles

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
            assert read_json(root / DATASET_FILE)["tasks"] == [[name, str(mount / name)] for name in names]


# Fixes: 5b94174a2
@settings(max_examples=18, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=8))
@example([False, True])
def test_failed_builds_are_shared_within_a_group_and_retried_between_groups(outcomes):
    import asyncio
    from types import SimpleNamespace
    from reef.train.slime_backend.rollouts import HarborRolloutSession

    builds = []

    async def build(path):
        await asyncio.sleep(0)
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
        for group in range(len(outcomes)):
            results = await asyncio.gather(*(HarborRolloutSession.built(session, task, group) for _ in range(3)))
            expected = ("", None) if any(outcomes[: group + 1]) else ("failed", "sandbox_start_failed")
            assert results == [expected] * 3
        attempts = outcomes.index(True) + 1 if True in outcomes else len(outcomes)
        assert builds == [task] * attempts

    asyncio.run(scenario())


@given(st.integers(1, 100), st.sampled_from(["max_tokens", "max_completion_tokens"]))
def test_null_rollout_options_are_equivalent_to_omission(limit, key):
    body = {"messages": [{"role": "user", "content": "go"}], key: limit}
    nulls = dict.fromkeys(["max_tokens", "max_completion_tokens", "temperature", "n"])
    assert chat_request({**nulls, **body}) == chat_request(body)


@given(st.text(alphabet="abc", min_size=1, max_size=8))
def test_slime_completion_uses_the_same_model_for_null_and_absent_fields(model):
    engine = EngineChat(
        "http://router",
        model_path=model,
        runtime_load_id="weights",
        timeout_s=10,
        distribution={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )
    engine.render = Mock(return_value=[1])
    engine.generate = Mock(return_value=(200, {"text": "yes", "meta_info": {"output_token_logprobs": [[-0.1, 2]]}}))
    messages = [{"role": "user", "content": "go"}]
    for options, expected in [
        ({}, model),
        ({"model": None, "max_tokens": None}, model),
        ({"model": "alias"}, "alias"),
    ]:
        status, response = engine.answer(CHAT_COMPLETIONS_PATH, {"messages": messages, **options})
        assert status == 200
        assert response["model"] == expected
