from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recipes.tttd.examples.tttd.harness import _result_codec
from recipes.tttd.examples.tttd.harness.agent import ReefTTTDiscoverHarness
from recipes.tttd.examples.tttd.harness.config import RunConfig
from recipes.tttd.examples.tttd.harness.sandbox import ProgramExecutionError, execute_program
from recipes.tttd.examples.tttd.harness.search import (
    Candidate,
    PUCTArchive,
    ScoredSolution,
    TTTDChatRequestBuilder,
    TTTDiscoverHarness,
    build_prompt,
    extract_solution,
)

EXAMPLE = REPO_ROOT / "recipes" / "tttd" / "examples" / "tttd"


@pytest.mark.integration
def test_loading_both_backends_in_either_order_preserves_grid_and_generation_settings():
    slime, tinker = RunConfig.load(EXAMPLE / "serve.yaml"), RunConfig.load(EXAMPLE / "serve-tinker.yaml")
    assert (slime.groups_per_step, slime.rollouts_per_group, slime.steps) == (8, 64, 1)
    assert (tinker.groups_per_step, tinker.rollouts_per_group, tinker.steps) == (2, 3, 1)
    assert slime.max_new_tokens == tinker.max_new_tokens == 26000 and slime.enable_thinking

    for name, original in (("serve-tinker.yaml", tinker), ("serve.yaml", slime)):
        reread = RunConfig.load(EXAMPLE / name)
        assert (
            reread.groups_per_step,
            reread.rollouts_per_group,
            reread.steps,
            reread.max_new_tokens,
            reread.enable_thinking,
        ) == (
            original.groups_per_step,
            original.rollouts_per_group,
            original.steps,
            original.max_new_tokens,
            original.enable_thinking,
        )
        assert reread.groups_per_step * reread.rollouts_per_group * reread.steps == (6 if "tinker" in name else 512)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stack", "stack_values", "recipe_values", "error"),
    [
        (
            "serve",
            {},
            {"rollouts_per_group": 32},
            "global-batch-size 512 of config.json must equal groups_per_step 8 x rollouts_per_group 32 = 256",
        ),
        (
            "serve",
            {"steps": 5},
            {},
            "num-rollout 1 of config.json must equal training.config.steps 5 of serve.yaml",
        ),
        (
            "serve-tinker",
            {},
            {"groups_per_step": 1},
            "batch-size 6 of serve-tinker.yaml must be at most groups_per_step 1 x rollouts_per_group 3 = 3",
        ),
        # The files agree on a grid that the recipe refuses.
        (
            "serve-tinker",
            {},
            {"groups_per_step": 3, "rollouts_per_group": 2},
            "rollouts_per_group is an integer from 3, not 2",
        ),
    ],
)
def test_a_refused_stack_and_recipe_load_after_repair_without_changing_their_paths(
    tmp_path, stack, stack_values, recipe_values, error
):
    settings = yaml.safe_load((EXAMPLE / f"{stack}.yaml").read_text())
    settings["training"]["config"].update(stack_values)
    (tmp_path / f"{stack}.yaml").write_text(yaml.safe_dump(settings))
    config_name = f"{stack.replace('serve', 'config')}.json"
    recipe = json.loads((EXAMPLE / config_name).read_text())
    (tmp_path / config_name).write_text(json.dumps({**recipe, **recipe_values}))
    with pytest.raises(ValueError, match=re.escape(error)):
        RunConfig.load(tmp_path / f"{stack}.yaml")

    (tmp_path / config_name).write_text(json.dumps(recipe))
    (tmp_path / f"{stack}.yaml").write_text((EXAMPLE / f"{stack}.yaml").read_text())
    recovered = RunConfig.load(tmp_path / f"{stack}.yaml")
    original = RunConfig.load(EXAMPLE / f"{stack}.yaml")
    assert (recovered.steps, recovered.rollouts_per_group, recovered.groups_per_step) == (
        original.steps,
        original.rollouts_per_group,
        original.groups_per_step,
    )


@pytest.mark.property
@pytest.mark.parametrize(
    ("values", "error"),
    [
        ({"groups_per_step": 0}, "groups_per_step is an integer from 1, not 0"),
        ({"rollouts_per_group": 2}, "rollouts_per_group is an integer from 3, not 2"),
        ({"steps": True}, "steps is an integer from 1, not True"),
        ({"max_new_tokens": "26000"}, "max_new_tokens is an integer from 1, not '26000'"),
        ({"enable_thinking": "false"}, "enable_thinking is true or false, not 'false'"),
        ({"groups_per_step": 334}, "groups_per_step times rollouts_per_group is at most 1000"),
    ],
)
def test_the_run_config_refuses_a_value_outside_its_domain(values, error):
    for rollouts in range(3, 10):
        config = RunConfig(
            groups_per_step=1, rollouts_per_group=rollouts, steps=1, max_new_tokens=1, enable_thinking=False
        )
        with pytest.raises(ValueError, match=re.escape(error)):
            replace(config, **values)


@pytest.mark.property
def test_the_largest_admitted_grid_respects_the_judge_submission_limit():
    for rollouts in range(3, 1001):
        groups = 1000 // rollouts
        config = RunConfig(groups, rollouts, steps=1, max_new_tokens=1, enable_thinking=False)
        assert config.groups_per_step * config.rollouts_per_group <= 1000
        with pytest.raises(ValueError, match="at most 1000"):
            replace(config, groups_per_step=groups + 1)


def test_puct_records_top_children_and_backpropagates_visits():
    archive = PUCTArchive(max_size=10, top_children=2)
    root = archive.add_seed("root", 1.0)
    children = archive.record_expansion(root.candidate_id, [("low", 2.0, 2.0), ("best", 4.0, 4.0), ("mid", 3.0, 3.0)])

    assert [child.reward for child in children] == [4.0, 3.0]
    assert root.best_child_reward == 4.0
    assert root.q == 4.0
    assert root.visits == 3
    assert archive.total_expansions == 3

    archive.record_expansion(children[0].candidate_id, [("grandchild", 5.0, 5.0)])
    assert root.visits == 4
    assert children[0].visits == 1


def test_puct_archive_snapshot_round_trip_preserves_search_state():
    archive = PUCTArchive(max_size=10, top_children=2)
    root = archive.add_seed("seed-solution", 1.0)
    archive.record_expansion(
        root.candidate_id,
        [
            ("first", 3.0, 3.0),
            ("second", 2.0, 2.0),
        ],
        failed_rollouts=1,
    )
    snapshot = archive.state_dict()

    restored = PUCTArchive()
    restored.load_state_dict(snapshot)

    assert restored.state_dict() == snapshot
    assert restored.scores() == archive.scores()
    assert restored.best().solution == "first"


def test_puct_pruning_always_retains_seeds():
    archive = PUCTArchive(max_size=2)
    seed = archive.add_seed("seed", -10.0)
    archive.record_expansion(seed.candidate_id, [("one", 1.0, 1.0), ("two", 2.0, 2.0)])

    assert seed.candidate_id in {candidate.candidate_id for candidate in archive.candidates}
    assert len(archive.candidates) == 2
    assert archive.best().solution == "two"


def test_parent_prompt_reuses_the_normalized_code_block_without_nesting():
    solution = "```python\nprint('parent')\n```"
    parent = Candidate("state-1", solution, 2.5, 2.5, output="finished")

    prompt = build_prompt("Solve the task.", parent)[0]["content"]

    assert "## Selected parent (reward=2.500000)" in prompt
    assert prompt.count("```python") == 1
    assert "```\n```python" not in prompt
    assert "--- Previous Program Output ---\nfinished\n--- End Output ---" in prompt


def test_solution_extraction_matches_official_unclosed_final_block_behavior():
    response = "Reasoning first.\n```python\nprint('complete even without a closing fence')"

    assert extract_solution(response) == "```python\nprint('complete even without a closing fence')\n```"


def test_erdos_instruction_and_judge_use_the_same_program_budget():
    task = REPO_ROOT / "recipes/tttd/examples/tttd/harbor/erdos_min_overlap"
    instruction = (task / "instruction.md").read_text()
    scorer = (task / "environment/score.py").read_text()

    assert "budget_s=1000" in instruction
    assert "budget_s=1000" in scorer
    assert "budget_s=900" not in scorer


def _erdos_reward(result):
    _h_values, c5_bound, n_points = result
    c5_bound = float(c5_bound)
    if c5_bound <= 0 or math.isnan(c5_bound) or math.isinf(c5_bound):
        raise ValueError("C5 bound must be positive and finite")
    reward = 1.0 / (1e-8 + c5_bound)
    return reward, -c5_bound, {"c5_bound": c5_bound, "n_points": int(n_points)}


def test_erdos_scorer_scores_valid_construction():
    from recipes.tttd.examples.tttd.harness.scorer import ProgramScorer

    scorer = ProgramScorer(_erdos_reward, eval_timeout_s=30, num_cpus=1, prelude="import numpy as np")

    values = [0.4] * 20 + [0.6] * 20
    solution = (
        "```python\n"
        "def run(seed=42, budget_s=1000, **kwargs):\n"
        f"    h_values = np.array({values!r})\n"
        "    dx = 2.0 / len(h_values)\n"
        "    c5_bound = float(np.max(np.correlate(h_values, 1-h_values, mode='full') * dx))\n"
        "    return h_values, c5_bound, len(h_values)\n"
        "```"
    )
    scored = scorer(solution)

    assert scored.reward == pytest.approx(1.0 / (1e-8 + scored.metrics["c5_bound"]))
    assert scored.value == pytest.approx(-scored.metrics["c5_bound"])
    assert scored.metrics["n_points"] == 40


def test_erdos_scorer_rejects_invalid_solution():
    from recipes.tttd.examples.tttd.harness.scorer import ProgramScorer

    scorer = ProgramScorer(_erdos_reward, eval_timeout_s=30)
    with pytest.raises(ValueError, match="cannot extract Python code"):
        scorer("no code here")


def _scorer():
    """A simple scorer for harness tests: extracts a number from a code block."""

    def score(solution: str) -> ScoredSolution:
        match = re.search(r"```python\s+(\d+)\s*```", solution)
        if not match:
            raise ValueError("no number in code block")
        value = int(match.group(1))
        return ScoredSolution(solution=solution, reward=float(value), value=float(value))

    return score


class _Model:
    def __init__(self):
        self.index = 0
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        self.index += 1
        content = "bad" if self.index == 2 else f"```python\n{self.index}\n```"
        return {"choices": [{"message": {"content": content}}]}


def test_ordinary_harness_calls_model_evaluates_and_archives():
    model = _Model()
    harness = TTTDiscoverHarness(
        model,
        _scorer(),
        "Improve the number.",
        model="test-model",
        groups_per_step=1,
        rollouts_per_group=3,
        max_workers=1,
    )

    results = harness.run_step(0)

    assert [result.reward for result in results] == [1.0, 0.0, 3.0]
    assert results[1].solution == ""
    assert len(model.payloads) == 3
    assert model.payloads[0]["model"] == "test-model"
    assert harness.archive.best().reward == 3.0


class _Client:
    def __init__(self, expected_path):
        self.expected_path = expected_path
        self.index = 0
        self.reports = []

    def inference_with_record(self, scenario, path, payload, *, recipe=None, extra_headers=None):
        assert (scenario, path, recipe, extra_headers) == (
            "discovery",
            self.expected_path,
            None,
            None,
        )
        self.index += 1
        content = "bad" if self.index == 2 else f"```python\n{self.index}\n```"
        return {"choices": [{"message": {"content": content}}]}, f"agent-record-{self.index}"

    def report(self, scenario, payload, *, recipe=None, extra_headers=None):
        self.reports.append((scenario, payload, recipe, extra_headers))
        return {}


@pytest.mark.parametrize(
    ("artifact_id", "expected_path"),
    [
        (None, "/v1/chat/completions"),
        ("artifact:v1", "/reef/scenarios/discovery/artifacts/artifact%3Av1/v1/chat/completions"),
    ],
)
def test_reef_harness_reports_each_result_against_exact_inference(artifact_id, expected_path):
    client = _Client(expected_path)
    harness = ReefTTTDiscoverHarness(
        client,
        _scorer(),
        "Improve the number.",
        scenario="discovery",
        artifact_id=artifact_id,
        model="reef",
        groups_per_step=1,
        rollouts_per_group=3,
        max_workers=1,
    )

    results = harness.run_step(2)

    assert [result.reward for result in results] == [1.0, 0.0, 3.0]
    assert all(report[3] is None for report in client.reports)
    assert [report[1]["references"] for report in client.reports] == [
        ["agent-record-1"],
        ["agent-record-2"],
        ["agent-record-3"],
    ]
    assert {report[1]["metadata"]["comparison_set"] for report in client.reports} == {"tttd-step-2-group-0"}
    assert [report[1]["metadata"]["rollout"] for report in client.reports] == [0, 1, 2]
    assert all(report[1]["metadata"]["groups_per_step"] == 1 for report in client.reports)
    assert all(report[1]["metadata"]["rollouts_per_group"] == 3 for report in client.reports)
    assert client.reports[1][1]["feedback"] == "ValueError: response does not contain a Python code block"


def test_tttd_chat_request_builder_leaves_token_capture_to_backend():
    builder = TTTDChatRequestBuilder(max_new_tokens=64)

    payload = builder("qwen", [{"role": "user", "content": "discover"}], {})

    assert payload["model"] == "qwen"
    assert payload["messages"] == [{"role": "user", "content": "discover"}]
    assert payload["max_completion_tokens"] == 64
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 1.0
    assert payload["top_k"] == -1
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}
    # Reef's inference routing names the served adapter; the harness never does.
    assert "lora_path" not in payload


def test_tttd_chat_request_builder_rejects_adapter_override():
    builder = TTTDChatRequestBuilder()

    with pytest.raises(ValueError, match="inference routing"):
        builder("model", [{"role": "user", "content": "hi"}], {"lora_path": None})


def test_sandbox_environment_excludes_operator_secrets(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "leak-me")
    source = "import os\ndef entrypoint():\n    return {'token': os.environ.get('HF_TOKEN'), 'path': bool(os.environ.get('PATH'))}\n"
    result = execute_program(source, entrypoint="entrypoint", timeout_s=30, max_cpus=1)
    assert result.result["token"] is None
    assert result.result["path"] is True


def test_sandbox_preserves_array_dtype_shape_and_container_types():
    source = """
import numpy as np

def run(*, rows):
    values = np.arange(rows * 6, dtype=">i2").reshape(rows, 6)[:, ::2]
    print("finished")
    return {"tuple": (values, [np.int64(rows), True, None])}
"""
    execution = execute_program(source, entrypoint_kwargs={"rows": 2}, timeout_s=30)
    values, metadata = execution.result["tuple"]
    assert isinstance(execution.result["tuple"], tuple)
    assert isinstance(metadata, list)
    assert metadata == [2, True, None]
    assert values.dtype == np.dtype(">i2")
    np.testing.assert_array_equal(values, [[0, 2, 4], [6, 8, 10]])
    assert execution.stdout == "finished\n"


@pytest.mark.parametrize("expression", ["object()", "np.array([None], dtype=object)"])
def test_sandbox_rejects_unsupported_result_before_scoring(expression):
    from recipes.tttd.examples.tttd.harness.scorer import ProgramScorer

    def reward(_result):
        pytest.fail("invalid result reached the reward function")

    scorer = ProgramScorer(reward, prelude="import numpy as np", eval_timeout_s=30)
    with pytest.raises(ValueError, match="unsupported"):
        scorer(f"```python\ndef run():\n    return {expression}\n```")


def test_sandbox_preserves_child_exception():
    with pytest.raises(ProgramExecutionError, match="ValueError: invalid construction"):
        execute_program("def run(): raise ValueError('invalid construction')", timeout_s=30)


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        (b'{"ok":1,"value":null}', "envelope is invalid"),
        (b'{"ok":true,"ok":false,"value":null}', "duplicate"),
        (b'{"ok":false,"value":[]}', "error must be text"),
        (b'{"ok":true,"value":{"array":["|O",[1],""]}}', "unsupported result array dtype"),
        (b'{"ok":true,"value":{"array":["<f8",[-1],""]}}', "invalid result array shape"),
        (b'{"ok":true,"value":{"array":["<f8",[2000000],""]}}', "array is too large"),
        (b'{"ok":true,"value":{"array":["<f8",[1],"AAAA"]}}', "invalid result array byte length"),
    ],
)
def test_result_decoder_rejects_invalid_data(payload, error):
    with pytest.raises(ValueError, match=error):
        _result_codec.read_result(BytesIO(payload))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"score": 0.0, "reason": "sum of radii = 0.000000000000", "valid": True}, None),
        ({"score": 1.0, "reason": "legacy success"}, None),
        ({"score": 0.0, "reason": "program failed", "valid": False}, "program failed"),
        ({"score": 1.0, "reason": "rejected", "valid": False}, "rejected"),
        ({"score": 0.0, "reason": "legacy failure"}, "legacy failure"),
        ({"score": -1.0, "reason": "negative score"}, "negative score"),
        ({"score": float("nan"), "reason": "bad number", "valid": True}, "bad number"),
    ],
)
def test_judge_scorer_checks_the_result_of_a_real_submission(payload, error):
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from recipes.tttd.examples.tttd.harness.scorer import JudgeScorer

    posts = []

    async def submit(request):
        posts.append((request.content_type, await request.text()))
        return web.json_response(payload)

    async def check():
        app = web.Application()
        app.router.add_post("/submit", submit)
        async with TestServer(app) as server:
            score = JudgeScorer(str(server.make_url("/")), timeout_s=10)
            solution = "```python\nx = 1\n```"
            if error is not None:
                with pytest.raises(ValueError, match=re.escape(error)):
                    await asyncio.to_thread(score, solution)
            else:
                result = await asyncio.to_thread(score, solution)
                assert result.reward == result.value == payload["score"]
                assert (result.solution, result.output) == (solution, payload["reason"])
        assert posts == [("text/plain", "x = 1")]

    asyncio.run(check())


def test_judge_rejected_programs_stay_out_of_puct_archive(monkeypatch, tmp_path):
    import importlib.util
    import threading
    from http.server import ThreadingHTTPServer

    from recipes.tttd.examples.tttd.harness.scorer import JudgeScorer

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    judge_path = EXAMPLE / "harbor" / "circle_packing_26" / "environment" / "judge_server.py"
    spec = importlib.util.spec_from_file_location("test_tttd_archive_judge", judge_path)
    assert spec is not None and spec.loader is not None
    judge_server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge_server)
    server = ThreadingHTTPServer(("127.0.0.1", 0), judge_server.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    valid_code = (
        "def run_packing():  # VALID\n"
        "    centers = [[(2 * i + 1) / 12, (2 * j + 1) / 12] for i in range(6) for j in range(6)][:26]\n"
        "    return centers, [1 / 12] * 26, 26 / 12\n"
    )
    crash_code = "def run_packing():  # CRASH\n    raise RuntimeError('attempt %d')\n"
    parents: list[str] = []

    def generate(request):
        prompt = request["messages"][0]["content"]
        parents.append("valid" if "# VALID" in prompt else "CRASHED" if "# CRASH" in prompt else "seed")
        code = valid_code if len(parents) == 1 else crash_code % len(parents)
        return {"choices": [{"message": {"content": f"```python\n{code}\n```"}}]}

    try:
        harness = TTTDiscoverHarness(
            generate,
            JudgeScorer(f"http://127.0.0.1:{server.server_port}", timeout_s=60),
            "Pack 26 circles.",
            model="test-model",
            groups_per_step=2,
            rollouts_per_group=3,
            max_workers=1,
        )
        for step in range(3):
            harness.run_step(step)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    stored = [item for item in harness.archive.candidates if not item.seed]
    assert len(stored) == 1
    assert "# VALID" in stored[0].solution
    assert stored[0].q == pytest.approx(26 / 12)
    assert "CRASHED" not in parents
