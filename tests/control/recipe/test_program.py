"""Replay a recipe program from its inputs and completed action results, with no event loop."""

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import pytest
import yaml
from tests.support.guide_code_blocks import code_blocks

import reef.protocol
from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Invocation
from reef.control.recipe.history import action_json
from reef.control.recipe.program import Program, RunResult, Sequence, advance
from reef.core.plugins import PluginConfigError
from reef.protocol.base import JsonValue
from reef.protocol.recipe import Action, Entry, RunRecipe, Step, call


@pytest.mark.unit
def test_recipe_calls_belong_to_the_recipe_namespace() -> None:
    assert call("evaluate", artifact_id="base") == Step("evaluate", {"artifact_id": "base"})
    assert not hasattr(reef.protocol, "call")


class Compare(Recipe):
    """Ask a child for a baseline, train, and use the score to decide whether to process the evaluation."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    async def run(self, ctx: Invocation) -> JsonValue:
        baseline = await call("recipe.run", name="baseline")
        job = await call("train", train_from=baseline, **ctx.inputs)
        score = await call("evaluate", artifact_id=job["artifact_id"])
        if score["improved"]:
            processed = await call("process", evaluation_id=score["evaluation_id"])
            return await call("recipe.run", name="report", inputs={"set": processed["set"]})
        return None


@pytest.mark.unit
def test_each_replay_returns_only_the_next_action_and_then_the_program_result() -> None:
    inputs: dict[str, JsonValue] = {"sets": [{"name": "s"}]}
    history: list[dict[str, JsonValue]] = []
    actions: list[tuple[Action, JsonValue]] = [
        (RunRecipe("baseline", {}), "m0"),
        (Step("train", {"train_from": "m0", "sets": [{"name": "s"}]}), {"artifact_id": "m1"}),
        (Step("evaluate", {"artifact_id": "m1"}), {"improved": True, "evaluation_id": "e1"}),
        (Step("process", {"evaluation_id": "e1"}), {"set": "kept"}),
        (RunRecipe("report", {"set": "kept"}), ["m1", 0.75]),
    ]
    for expected, result in actions:
        action = advance(Compare.from_config({}), inputs, history)
        assert action == expected
        history.append({"action": action_json(expected), "result": result})
    assert history[-1]["action"] == {"kind": "recipe", "request": {"name": "report", "inputs": {"set": "kept"}}}
    assert history[1]["action"] == {"kind": "train", "request": {"train_from": "m0", "sets": [{"name": "s"}]}}
    assert advance(Compare(), inputs, history) == RunResult(["m1", 0.75])

    history[2]["result"] = {"improved": False}
    assert advance(Compare(), inputs, history[:3]) == RunResult(None)
    with pytest.raises(ValueError, match="ended before"):
        advance(Compare(), inputs, history)


@pytest.mark.unit
@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"action": {"kind": "recipe", "request": {"name": "baseline", "inputs": {}}}},
        {"action": {"kind": "train", "request": {"name": "baseline", "inputs": {}}}, "result": None},
        {"action": {"kind": "recipe", "request": {"name": "other", "inputs": {}}}, "result": None},
    ],
)
def test_replay_refuses_an_incomplete_entry_or_a_different_action(entry: dict[str, JsonValue]) -> None:
    with pytest.raises(ValueError, match="history"):
        advance(Compare(), {}, [entry])


@pytest.mark.unit
def test_replay_compares_json_types_and_requires_object_results_for_steps() -> None:
    history: list[dict[str, JsonValue]] = [
        {"action": action_json(RunRecipe("baseline", {})), "result": None},
        {"action": action_json(Step("train", {"parameters": {"n": 1}, "train_from": None})), "result": None},
    ]
    with pytest.raises(ValueError, match="differs from history at index 1"):
        advance(Compare(), {"parameters": {"n": True}}, history)
    with pytest.raises(ValueError, match="result of a train step"):
        advance(Compare(), {"parameters": {"n": 1}}, history)


@pytest.mark.unit
@pytest.mark.parametrize("field", ["samples", "sample_ids", "sources"])
def test_recipe_cannot_submit_member_ids(field: str) -> None:
    history: list[dict[str, JsonValue]] = [{"action": action_json(RunRecipe("baseline", {})), "result": "m0"}]
    with pytest.raises(ValueError, match="select training data with sets"):
        advance(Compare(), {"sets": [{"name": "s"}], field: ["x"]}, history)


class ChangeLocalCopies(Compare):
    """Modify private copies of the inputs and a child result, including during coroutine cleanup."""

    async def run(self, ctx: Invocation) -> JsonValue:
        items = ctx.inputs["items"]
        assert isinstance(items, list)
        try:
            items.append(2)
            answer = await call("recipe.run", name="child", inputs={"items": items})
            assert isinstance(answer, list)
            answer.append(4)
            return answer
        finally:
            items.clear()


@pytest.mark.unit
def test_the_program_cannot_change_inputs_history_or_pending_requests_through_aliases() -> None:
    inputs: dict[str, JsonValue] = {"items": [1]}
    program = ChangeLocalCopies()
    child = advance(program, inputs, [])
    assert child == RunRecipe("child", {"items": [1, 2]})
    action = action_json(child)
    history: list[dict[str, JsonValue]] = [{"action": action, "result": [3]}]
    assert advance(program, inputs, history) == RunResult([3, 4])
    assert inputs == {"items": [1]}
    assert history[0]["result"] == [3]
    assert isinstance(action["request"], dict)
    action["request"]["inputs"] = {}
    assert child == RunRecipe("child", {"items": [1, 2]})


class OutsideContext(Compare):
    """Attempt a suspension that the SDK cannot replay."""

    def __init__(self) -> None:
        self.closed = False

    async def run(self, ctx: Invocation) -> JsonValue:
        try:
            await call("recipe.run", name="child")
            await asyncio.sleep(0)
            return None
        finally:
            self.closed = True


@pytest.mark.unit
def test_replay_closes_suspended_coroutines_including_on_errors() -> None:
    program = OutsideContext()
    child = RunRecipe("child", {})
    assert advance(program, {}, []) == child
    assert program.closed
    program = OutsideContext()
    with pytest.raises(ValueError, match="protocol call"):
        advance(program, {}, [{"action": action_json(child), "result": None}])
    assert program.closed


@pytest.mark.unit
@pytest.mark.parametrize("invalid", [float("nan"), float("-inf"), {1: "text"}, (1, 2), object()])
def test_inputs_requests_history_and_return_values_require_json(invalid: Any) -> None:
    with pytest.raises(ValueError, match="JSON object"):
        RunRecipe("child", invalid)
    with pytest.raises(ValueError, match="JSON"):
        advance(Compare(), {"inputs": [invalid]}, [])
    with pytest.raises(ValueError, match="JSON"):
        action_json(Step("process", {"value": invalid}))
    with pytest.raises(ValueError, match="JSON"):
        advance(Compare(), {}, [{"action": action_json(RunRecipe("baseline", {})), "result": invalid}])
    with pytest.raises(ValueError, match="JSON"):
        RunResult(invalid)


@pytest.mark.unit
def test_a_recipe_call_requires_a_name() -> None:
    with pytest.raises(ValueError, match="recipe name"):
        RunRecipe(" ", {})


@pytest.mark.unit
def test_program_inputs_must_be_acyclic() -> None:
    values: list[JsonValue] = []
    values.append(values)
    with pytest.raises(ValueError, match="cyclic"):
        advance(Compare(), {"items": values}, [])


@pytest.mark.unit
def test_sequence_forwards_inputs_to_children_and_uses_fixed_requests() -> None:
    sets = [{"name": "s1"}]
    program = Sequence.from_config(
        {
            "steps": [
                {"kind": "evaluate", "request": {"artifact_id": "m0"}},
                {"kind": "recipe", "name": "child"},
                {"kind": "process", "request": {"evaluation_id": "e0"}},
                {"kind": "train", "request": {"sets": sets}},
            ]
        }
    )
    sets.append({"name": "s2"})
    inputs: dict[str, JsonValue] = {"evaluation_id": "e1"}
    history: list[dict[str, JsonValue]] = []
    actions: list[tuple[Action, JsonValue]] = [
        (Step("evaluate", {"artifact_id": "m0"}), {"evaluation_id": "e2"}),
        (RunRecipe("child", inputs), None),
        (Step("process", {"evaluation_id": "e0"}), {"set": "s3"}),
        (Step("train", {"sets": [{"name": "s1"}]}), {"artifact_id": "m1"}),
    ]
    for action, result in actions:
        assert advance(program, inputs, history) == action
        history.append({"action": action_json(action), "result": result})
    assert advance(program, inputs, history) == RunResult({"artifact_id": "m1"})


@pytest.mark.unit
def test_a_sequence_can_return_a_child_value() -> None:
    program = Sequence.from_config({"steps": [{"kind": "recipe", "name": "entry"}]})
    history: list[dict[str, JsonValue]] = [{"action": action_json(RunRecipe("entry", {})), "result": 0.75}]
    assert advance(program, {}, history) == RunResult(0.75)


@pytest.mark.unit
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"steps": []},
        {"steps": "child"},
        {"steps": [{"kind": "recipe", "name": "child"}], "other": 1},
        {"steps": ["child"]},
        {"steps": [{"kind": "recipe", "name": " "}]},
        {"steps": [{"kind": "recipe", "name": "child", "inputs": {}}]},
        {"steps": [{"kind": "unknown", "request": {}}]},
        {"steps": [{"kind": "evaluate", "request": {}, "name": "child"}]},
        {"steps": [{"kind": "process", "request": []}]},
        {"steps": [{"kind": "train", "request": {"rate": float("nan")}}]},
    ],
)
def test_sequence_checks_the_whole_config_before_execution(config: dict[str, Any]) -> None:
    with pytest.raises(PluginConfigError, match="Sequence"):
        Sequence.from_config(config)


@pytest.mark.unit
def test_documented_program_starts_each_job_from_the_preceding_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = (Path(__file__).resolve().parents[3] / "docs/user-guide/recipes/recipe-programs.rst").read_text(
        encoding="utf-8"
    )
    (tmp_path / "two_batches.py").write_text(code_blocks(page, "python")[0], encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    entries = yaml.safe_load(code_blocks(page, "yaml")[0])
    command = json.loads(code_blocks(page, "json")[0])["arguments"]
    recipe = Program.load(Entry.from_json(entries[command["name"]]).entrypoint)
    inputs = command["inputs"]
    history: list[dict[str, JsonValue]] = []
    for start, name, artifact in [("M0", "A", "M1"), ("M1", "B", "M2")]:
        action = advance(recipe, inputs, history)
        assert action == RunRecipe("fit", {"start": start, "sets": [{"name": name}]})
        history.append({"action": action_json(action), "result": {"job_id": name, "artifact_id": artifact}})
    assert advance(recipe, inputs, history) == RunResult({"job_id": "B", "artifact_id": "M2"})


@pytest.mark.unit
def test_cle_program_freezes_both_branches_before_scoring_the_same_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "docs/user-guide/recipes"))
    recipe = Program.load("cle_comparison:run")
    inputs: dict[str, JsonValue] = {
        "start": "base",
        "batches": [["a", "b"], ["c", "d"]],
        "parameters": {},
        "evaluation": {"task_names": ["x", "y"], "harness": {"name": "terminus-2"}},
    }
    history: list[dict[str, JsonValue]] = []
    for parent, names, child in [("base", "ab", "shared"), ("shared", "cd", "seq"), ("shared", "bd", "replay")]:
        action = advance(recipe, inputs, history)
        assert isinstance(action, Step) and action.kind == "train"
        assert action.request["train_from"] == parent
        assert action.request["sets"] == [{"name": name} for name in names]
        history.append({"action": action_json(action), "result": {"artifact_id": child, "job_id": child}})
    for artifact in ["base", "shared", "seq", "replay"]:
        action = advance(recipe, inputs, history)
        assert isinstance(action, Step)
        assert action == Step(
            "evaluate", {"artifact_id": artifact, "task_names": ["x", "y"], "harness": {"name": "terminus-2"}}
        )
        scores: list[JsonValue] = [{"task": "y", "scores": [1]}, {"task": "x", "scores": [int(artifact == "replay")]}]
        history.append(
            {"action": action_json(action), "result": {"evaluation_id": artifact, "evaluation": {"scores": scores}}}
        )
    result = advance(recipe, inputs, history)
    assert isinstance(result, RunResult) and isinstance(result.value, dict)
    assert result.value["branch_difference"] == 0.5
    rows = result.value["rows"]
    assert isinstance(rows, list) and isinstance(rows[0], dict) and rows[0]["scores"] == [0, 1]
    scores[0] = {"task": "y", "scores": [None]}
    with pytest.raises(ValueError, match="missing score"):
        advance(recipe, inputs, history)
