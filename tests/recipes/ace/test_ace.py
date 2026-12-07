"""ACE on the workspace protocol: traces grow a playbook in rules.md, with no run and no correct answer.

A queued fake model is the Reflector and the Curator. The first test runs two steps through the real harness
backend under the ``none`` policy, with no scorer. The other step tests run the method once on a workspace that
``Workspace.create`` builds over the pi seed. The last tests load ``ACERecipe``: the class of each service, the
example deployment, and the deployments that the recipe refuses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from tests.support.harness_jobs import (
    PI_SEED,
    TEST_METHOD,
    TreeArtifacts,
    build_harness_backend,
    configured_component,
    configured_live,
    job_services,
    objects_of,
    rebuilt_recipe,
    with_harness_component,
)
from tests.support.harness_methods import QueueChat
from tests.support.harness_service import backend_step, drive_job, harness_dispatcher, report_once
from tests.support.trajectories import recorded_trajectory

from recipes.ace import ACE, ACERecipe, ACESettings
from recipes.ace.traces import is_run, trace_text
from reef.control.recipe import RecipeConfigError, load_recipe_config
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import build_recipe, load_recipe
from reef.core.job_data import TrajectorySample
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.harness import EvaluationSettings, NoEvaluationPolicy
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.tree import HarnessTree, validate_tree
from reef.samples.reports import ReportSamples
from reef.train.harness_backend import HarnessJob, Workspace
from reef.train.harness_backend.settings import EvolutionSettings, HarnessDeploymentSettings
from reef.train.harness_backend.state import HarnessState
from reef.train.harness_backend.workspace import JobOutput
from reef.train.jobs.traces import TraceJobData
from reef.train.types import JobData

PI = get_adapter("pi")
EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "ace" / "examples" / "serve.yaml"


def session(record: str, task: str, score: float | None = None) -> TrajectorySample:
    """One recorded request and its reply, with a score only when ``score`` is given."""
    payload = {
        "messages": [{"role": "user", "content": task}],
        "response": {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
    }
    return recorded_trajectory(record, payload, score)


def tool_call(record: str, task: str) -> TrajectorySample:
    """One recorded request whose reply calls a tool: a model call in the middle of a run, without a score."""
    call = {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    payload = {
        "messages": [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": task}],
        "response": {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]},
    }
    return recorded_trajectory(record, payload, None)


def reflection(*tags: tuple[str, str]) -> str:
    """A Reflector reply that gives each ``(id, tag)``."""
    keys = ("reasoning", "error_identification", "root_cause_analysis", "correct_approach", "key_insight")
    return json.dumps({**dict.fromkeys(keys, "..."), "bullet_tags": [{"id": key, "tag": tag} for key, tag in tags]})


def curation(*operations: dict[str, str]) -> str:
    return json.dumps({"reasoning": "...", "operations": list(operations)})


def add(section: str, content: str) -> dict[str, str]:
    return {"type": "ADD", "section": section, "content": content}


def playbook_state(*bullets: tuple[str, str, int, int]) -> dict[str, str]:
    """``state/`` with a playbook of ``(section, content, helpful, harmful)`` bullets that step 1 added."""
    rows = [
        {
            "id": f"ace-{number:05d}",
            "section": section,
            "content": content,
            "helpful": helpful,
            "harmful": harmful,
            "step": 1,
        }
        for number, (section, content, helpful, harmful) in enumerate(bullets, start=1)
    ]
    return {"playbook.json": json.dumps({"next_number": len(rows) + 1, "bullets": rows})}


def ace_step(
    tmp_path: Path, chat: QueueChat, settings: ACESettings, *samples: TrajectorySample, state: dict[str, str]
) -> tuple[Workspace, JobOutput]:
    """One ACE step on a workspace over the pi seed, with ``chat`` as the served model, and what it wrote to ``output/``."""
    workspace = Workspace.create(
        tmp_path / "step",
        history_dir=tmp_path / "history",
        step=2,
        tree=PI_SEED,
        descriptor=PI,
        tasks=(),
        repeats=0,
        task_directories=False,
        samples=samples,
        state_files=state,
    )
    services = job_services(workspace, ModelBindings(served=chat))
    ACE(settings).run(HarnessJob(workspace, services))
    return workspace, workspace.read_output()


def test_two_steps_grow_the_playbook_that_pi_serves_with_no_run(tmp_path: Path) -> None:
    chat = QueueChat(
        reflection(),
        curation(add("Strategies and insights", "Read the failing test before you edit the code.")),
        reflection(("ace-00001", "helpful")),
        curation(add("Common mistakes to avoid", "Do not report a fix before the tests pass.")),
    )
    recipe = HarnessEvolutionRecipe(
        evolution=EvolutionSettings(method=TEST_METHOD),
        evaluation_settings=EvaluationSettings(policy="none"),
        seed=PI_SEED,
    )
    live = with_harness_component(
        recipe,
        ACE(ACESettings(model="ace")),
        score=None,
        deployment=HarnessDeploymentSettings(state_dir=str(tmp_path / "harness")),
        models={"ace": chat},
    )
    artifacts = TreeArtifacts(recipe.seed)
    backend = build_harness_backend(recipe, live, "demo", artifacts)
    # The first trace has no score and no feedback: ACE needs no correct answer.
    first = backend_step(
        backend,
        JobData("demo:1", (session("i1", "Fix the failing test."),)),
        HarnessState().to_json(),
        NoEvaluationPolicy(),
    )
    assert first.metrics["selected"] is True and first.metrics["method_runs"] == 0
    assert "[BEGIN recorded trace" in chat.prompts[0] and "[user] Fix the failing test." in chat.prompts[0]
    tree = HarnessTree.read(first.artifact.local_path)
    assert validate_tree(tree, PI).passed
    assert tree.files["rules.md"].startswith("Answer briefly.\n\n<!-- ace playbook: begin -->\n## Playbook\n")
    artifacts.publish("r1", tree)

    second = backend_step(
        backend, JobData("demo:2", (session("i2", "Fix the lint error.", 0.0),)), first.state, NoEvaluationPolicy()
    )
    # The second Reflector read the playbook that the first step committed, and the trace's score.
    assert "- [ace-00001] helpful=0 harmful=0 :: Read the failing test" in chat.prompts[2]
    assert "score: 0.0" in chat.prompts[2]
    rules = HarnessTree.read(second.artifact.local_path).files["rules.md"]
    assert "### Strategies and insights\n- [ace-00001] helpful=1 harmful=0 :: Read the failing test" in rules
    assert "### Common mistakes to avoid\n- [ace-00002] helpful=0 harmful=0 :: Do not report a fix" in rules
    saved = json.loads(HarnessState.from_json(second.state).method_files["playbook.json"])
    assert [(bullet["id"], bullet["step"]) for bullet in saved["bullets"]] == [("ace-00001", 1), ("ace-00002", 2)]
    assert backend.history.runs == []


def test_tags_count_and_the_merge_drops_duplicates_harmful_bullets_and_the_excess(tmp_path: Path) -> None:
    state = playbook_state(
        ("Strategies and insights", "Keep answers short.", 0, 1),
        ("Strategies and insights", "Name the file you changed.", 3, 0),
        ("Others", "Prefer tabs.", 0, 0),
    )
    chat = QueueChat(
        reflection(
            ("ace-00001", "harmful"), ("[ace-00002]", "helpful"), ("ace-00003", "useful"), ("ace-00009", "helpful")
        ),
        curation(
            add("strategies AND insights", "keep  answers SHORT."),
            add("Strategies and insights", "Run the linter before you commit."),
            add("Common mistakes to avoid", "Check the diff\nbefore you push."),
            add("Unknown", "Use a section that exists."),
            {"type": "UPDATE", "section": "Others", "content": "Prefer spaces."},
            add("Others", "Log in with sk-" + "0" * 24 + "."),
            # A marker line of the block in a bullet would end the block early when the next step reads rules.md.
            add("Others", "Keep the block with <!--  ace playbook: end --> as its last line."),
        ),
    )
    settings = ACESettings(max_bullets=3, prune_margin=2)
    workspace, result = ace_step(tmp_path, chat, settings, session("i1", "Fix it."), state=state)
    # ace-00001 now has two harmful tags more than helpful ones. Of the four bullets left, the cap of three drops
    # the oldest bullet with the lowest helpful minus harmful count.
    saved = json.loads((workspace.state / "playbook.json").read_text())
    assert saved["next_number"] == 6
    assert [(bullet["id"], bullet["content"], bullet["helpful"]) for bullet in saved["bullets"]] == [
        ("ace-00002", "Name the file you changed.", 4),
        ("ace-00004", "Run the linter before you commit.", 0),
        ("ace-00005", "Check the diff before you push.", 0),
    ]
    assert {key: value for key, value in result.notes.items() if key != "skipped"} == {
        "traces": 1,
        "runs": 1,
        "read": 1,
        "helpful_tags": 1,
        "harmful_tags": 1,
        "added": 2,
        "duplicates": 1,
        "refused": 2,
        "ignored": 2,
        "pruned": 1,
        "capped": 1,
        "bullets": 3,
    }
    assert workspace.tree().files["rules.md"] == (
        "Answer briefly.\n\n"
        "<!-- ace playbook: begin -->\n"
        "## Playbook\n\n"
        "Lessons from earlier sessions: use the ones that fit your task. "
        "The counts say how often a review found a lesson helpful or harmful.\n\n"
        "### Strategies and insights\n"
        "- [ace-00002] helpful=4 harmful=0 :: Name the file you changed.\n"
        "- [ace-00004] helpful=0 harmful=0 :: Run the linter before you commit.\n\n"
        "### Common mistakes to avoid\n"
        "- [ace-00005] helpful=0 harmful=0 :: Check the diff before you push.\n"
        "<!-- ace playbook: end -->\n"
    )


def test_a_reply_that_is_not_the_asked_json_skips_its_trace(tmp_path: Path) -> None:
    chat = QueueChat(
        "I cannot judge this session.",
        "My analysis:\n```json\n" + reflection(("ace-00001", "helpful")) + "\n```",
        '{"reasoning": "nothing new", "operations": "none"}',
        '{"key_insight": "Check the exit code."}',
        curation(add("Others", "Check the exit code of each command.")),
    )
    state = playbook_state(("Others", "Prefer tabs.", 0, 0))
    traces = (session("i1", "First task."), session("i2", "Second task."), session("i3", "Third task."))
    workspace, result = ace_step(tmp_path, chat, ACESettings(), *traces, state=state)
    assert result.notes["skipped"] == [
        {"trace": "i1", "reason": "the Reflector's reply is not the asked JSON"},
        {"trace": "i2", "reason": "the Curator's reply is not the asked JSON"},
    ]
    # The second reflection was read from its code fence, so its tag counts although the Curator's reply failed.
    # The third reflection judged no bullet, and its lesson still became a bullet.
    assert (
        workspace.tree()
        .files["rules.md"]
        .endswith(
            "### Others\n"
            "- [ace-00001] helpful=1 harmful=0 :: Prefer tabs.\n"
            "- [ace-00002] helpful=0 harmful=0 :: Check the exit code of each command.\n"
            "<!-- ace playbook: end -->\n"
        )
    )


def test_a_job_reads_the_runs_among_its_traces_and_at_most_the_cap(tmp_path: Path) -> None:
    chat = QueueChat(reflection(), curation(add("Others", "Check the exit code of each command.")))
    traces = (tool_call("i1", "Zeroth task."), session("i2", "First task.", 1.0), session("i3", "Second task."))
    settings = ACESettings(max_traces_per_step=1)
    workspace, result = ace_step(tmp_path, chat, settings, *traces, state={})
    # A model call that ends on a tool call is the middle of a run: it has no reply and no score, so it is no run.
    assert [is_run(trace) for trace in workspace.traces()] == [False, True, True]
    assert (result.notes["traces"], result.notes["runs"], result.notes["read"]) == (3, 2, 1)
    # The Reflector and the Curator ran once, on the first run.
    assert len(chat.prompts) == 2 and "[user] First task." in chat.prompts[0]
    assert result.notes["bullets"] == 1


def test_the_reflector_reads_the_score_the_feedback_and_the_conversation_of_a_run(tmp_path: Path) -> None:
    call = tool_call("i1", "List the files.")
    scored = recorded_trajectory("i2", {"messages": [{"role": "user", "content": "x" * 40_000}]}, 0.5, "too slow")
    # The scored trace is the job's one run; the Reflector's reply is not the asked JSON, so the job adds nothing.
    workspace, _ = ace_step(tmp_path, QueueChat("no lesson"), ACESettings(), call, scored, state={})
    first, second = workspace.traces()
    # The conversation without the system prompt: one line for each message and for each tool call.
    assert trace_text(first) == '[user] List the files.\n[tool call] bash {"command": "ls"}'
    text = trace_text(second)
    assert text.startswith("score: 0.5\nfeedback: too slow\n[user] xxx")
    # A long trace keeps its start and its end.
    assert "characters cut ...]" in text and len(text) < 30_100


def test_the_example_serves_ace_on_pi_with_no_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    # reef serve runs the example from the repository root, where its paths start.
    monkeypatch.chdir(EXAMPLE.parents[3])
    # The recipe file beside the deployment file, which a scenario mounts.
    config = load_recipe_config(EXAMPLE.with_name("recipe.yaml"))
    # The example names the recipe class, and neither the method nor the policy: the class fixes them.
    assert config["implementation"] == "recipes.ace.recipe:ACERecipe"
    assert "module" not in config["evolution"]["method"] and "evaluation" not in config["evolution"]
    recipe = build_recipe(config["implementation"], {}, config=config)
    assert isinstance(recipe, ACERecipe)
    component = configured_component(recipe, harness=yaml.safe_load(EXAMPLE.read_text())["harness"])
    assert isinstance(objects_of(component).method, ACE)
    assert objects_of(component).method.settings == ACESettings(max_bullets=100, prune_margin=2)
    assert (recipe.adapter, recipe.evaluation_settings.policy, objects_of(component).scorer) == ("pi", "none", None)
    assert set(recipe.seed.files) == {"rules.md"}


def test_the_recipe_class_names_one_class_for_each_service() -> None:
    # A deployment of the recipe needs no method, no policy and no task: the class has them.
    recipe = load_recipe(ACERecipe, {"evolution": {}}, {})
    assert isinstance(recipe, ACERecipe)
    # control and samples: one reported run is one trace, and one trace is one step.
    assert (ACERecipe.report, recipe.report_type) == (ScoredRolloutReport, ScoredRolloutReport)
    stages = recipe.stages()
    assert (stages.samples.plugin_class, stages.jobs.plugin_class) == (ReportSamples, TraceJobData)
    assert (ACERecipe.samples, ACERecipe.jobs, recipe.training_mode) == (ReportSamples, TraceJobData, "auto")
    # training: the recipe's method, with the settings' defaults.
    component = configured_component(recipe)
    assert ACERecipe.algorithm is ACE and type(objects_of(component).method) is ACE
    assert objects_of(component).method.settings == ACESettings()
    # evaluation: each valid playbook is kept, and no task runs.
    assert ACERecipe.evaluation is NoEvaluationPolicy and recipe.publication_policy() is NoEvaluationPolicy
    assert (recipe.evaluation_settings.policy, objects_of(component).scorer) == ("none", None)


def test_a_reported_run_grows_the_playbook_through_the_recipe_class(tmp_path: Path) -> None:
    PI_SEED.write(tmp_path / "seed")
    evolution = {"seed": str(tmp_path / "seed"), "method": {"config": {"model": "reflector"}}}
    harness = {
        "state_dir": str(tmp_path / "harness"),
        "models": {"reflector": {"url": "http://127.0.0.1:9", "model": "m"}},
    }
    recipe = load_recipe(ACERecipe, {"evolution": evolution, "harness": harness}, {})
    chat = QueueChat(reflection(), curation(add("Others", "Check the exit code of each command.")))
    recipe, live = rebuilt_recipe(recipe, configured_live(recipe, harness=harness), models={"reflector": chat})
    dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
    try:
        scenario = dispatcher.get_or_create_scenario("sessions")
        # samples and control: one report is one trace, and one trace starts one job.
        report_once(scenario, "1", prompt="Fix the failing test.", score=1.0)
        result = drive_job(scenario)
        # training: the Reflector read the reported run with its score.
        assert "score: 1.0" in chat.prompts[0] and "[user] Fix the failing test." in chat.prompts[0]
        # evaluation: the playbook is kept, and no task ran.
        assert result.metrics["selected"] is True and result.metrics["selection"]["policy"] == "none"
        assert result.changed_kinds == {"rules"}
        bullet = "### Others\n- [ace-00001] helpful=0 harmful=0 :: Check the exit code of each command."
        assert any(bullet in rules.read_text() for rules in (tmp_path / "repository").rglob("rules.md"))
    finally:
        dispatcher.close()


def test_the_recipe_refuses_a_deployment_on_which_ace_cannot_run() -> None:
    def load(harness: dict[str, object] | None = None, **evolution: object) -> HarnessEvolutionRecipe:
        recipe = load_recipe(ACERecipe, {"evolution": evolution, "harness": harness or {}}, {})
        assert isinstance(recipe, ACERecipe)
        return recipe

    # The playbook is a block of rules.md, and the codex tree has no rules.
    with pytest.raises(RecipeConfigError, match="the codex harness tree takes no such file"):
        load({"adapter": "codex"})
    with pytest.raises(RecipeConfigError, match="max_bullets and prune_margin must be at least 1"):
        load(method={"config": {"max_bullets": 0}})
    with pytest.raises(RecipeConfigError, match="ACERecipe runs the method ACE"):
        load(method="tests.support.harness_jobs:IdleMethod")
    # A deployment may select on its own tasks: another policy name gives the built-in policy.
    selecting = load(
        evaluation={"policy": "floor", "tasks": ["t"], "scorer": "tests.support.harness_jobs:FixedScorer"}
    )
    assert selecting.evaluation_settings.policy == "floor" and selecting.publication_policy() is None
