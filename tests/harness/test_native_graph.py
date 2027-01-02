"""The stage graph of the native harness: admission, routes, compaction and agents."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest

from reef.evaluation.harness.policy import ComparePolicy
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.runners.native.graph import SEED_GRAPH
from reef.harness.runs.trajectory import reader_for
from reef.harness.tree.checks import validate_native_agent, validate_native_graph
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.state import HarnessState
from tests.support.harness_jobs import head_of
from tests.support.harness_render import (
    NATIVE_SEED_TOOLS,
    native_hook,
    native_json,
    native_tool,
)
from tests.support.native_harness import (
    CHECKER,
    CHECKER_AGENT,
    FakeModel,
    model_completion,
    tool_call_completion,
)
from tests.support.native_harness_runs import (
    NATIVE,
    SHOUT_CODE,
    SHOUT_PARAMETERS,
    _branch_graph,
    _events,
    loop_turn,
    native_backend,
    problems,
    rendered,
)
from tests.support.trajectories import recorded_trajectory

TOOL = native_tool("shout", SHOUT_CODE, description="Upper-case a string.", parameters=SHOUT_PARAMETERS)


# -- native_graph: the loop's control flow as data --------------------------------------------------

VERIFY_GRAPH = {
    "name": "main",
    "start": "think",
    "max_steps": 12,
    "stages": {
        "think": {"kind": "model"},
        "act": {"kind": "tools"},
        "check": {
            "kind": "verify",
            "check": "last_line_integer",
            "message": "Reply with the final answer as a plain integer alone on the last line.",
        },
        "done": {"kind": "end", "reason": "completed"},
    },
    "edges": [
        {"from": "think", "when": "tool_calls", "to": "act"},
        {"from": "think", "when": "text", "to": "check"},
        {"from": "act", "when": "done", "to": "think"},
        {"from": "check", "when": "pass", "to": "done"},
        {"from": "check", "when": "fail", "to": "think"},
    ],
}


def _graph(**changes):
    import copy

    graph = copy.deepcopy(SEED_GRAPH)
    graph.update(changes)
    return graph


class _ProseThenIntegerModel(FakeModel):
    """The measured failure: a tool call, then the count in prose; a bare integer only after being asked again."""

    def script(self, body: dict) -> dict:
        messages = body["messages"]
        if not any(m.get("role") == "tool" for m in messages):
            return model_completion(
                tool_calls=[tool_call_completion("run_bash", {"command": "python3 -c 'print(9592)'"}, "c1")]
            )
        if messages[-1].get("role") == "user" and "plain integer" in messages[-1]["content"]:
            return model_completion(content="9592")
        return model_completion(content="The sieve finds 9592 primes below 100000.")


@pytest.mark.property
def test_native_graph_admission_agrees_with_paths_through_every_four_stage_graph() -> None:
    """All 4**5 ways to wire a model, message, verification and end stage."""
    stages = {
        "think": {"kind": "model"},
        "a": {"kind": "message", "text": "again"},
        "b": {"kind": "verify", "check": "nonempty"},
        "done": {"kind": "end"},
    }
    outcomes = [("think", "tool_calls"), ("think", "text"), ("a", "done"), ("b", "pass"), ("b", "fail")]
    for targets in product(stages, repeat=len(outcomes)):
        edges = [{"from": src, "when": when, "to": dst} for (src, when), dst in zip(outcomes, targets, strict=True)]
        graph = _graph(stages=stages, edges=edges)
        # Transitive closure gives all paths. Through only a and b, a path back to
        # its start is a cycle that never consumes a model step.
        paths = {(e["from"], e["to"]) for e in edges}
        for via in ("a", "b", "think"):
            paths |= {(x, y) for x, y in product(stages, repeat=2) if (x, via) in paths and (via, y) in paths}
            if via == "b":
                cycle = bool(paths & {("a", "a"), ("b", "b")})
        unreachable = sorted(n for n in stages if n != "think" and ("think", n) not in paths)
        dead = sorted(n for n in stages if n != "done" and (n, "done") not in paths)
        if unreachable:
            message = f"stages {', '.join(unreachable)} are not reachable from 'think'"
        elif dead:
            message = f"stages {', '.join(dead)} cannot reach an end stage"
        elif cycle:
            message = "cycle without a model stage"
        else:
            assert validate_native_graph(graph) == graph
            continue
        with pytest.raises(ValueError, match=message):
            validate_native_graph(graph)


@pytest.mark.property
def test_native_graph_admission_names_the_rule_a_bad_graph_breaks() -> None:
    for graph in (SEED_GRAPH, VERIFY_GRAPH):
        validate_native_graph(graph)
        edges = graph["edges"]
        for index, edge in enumerate(edges):
            stage = f"stage {edge['from']!r}"
            outcome = f"for outcome {edge['when']!r}"
            with pytest.raises(ValueError, match=f"{stage} has no edge {outcome}"):
                validate_native_graph({**graph, "edges": edges[:index] + edges[index + 1 :]})
            with pytest.raises(ValueError, match=f"{stage} has two edges {outcome}"):
                validate_native_graph({**graph, "edges": [*edges, edge]})

    stages = SEED_GRAPH["stages"]
    bad = [
        (_graph(stages={**stages, "x": {"kind": "loop"}}), "kind must be one of"),
        (_graph(stages={**stages, "think": {"kind": "model", "code": "x"}}), "does not take code"),
        (_graph(max_steps=0), "'max_steps' must be an integer from 1 to 32"),
        (_graph(max_steps=33), "'max_steps' must be an integer from 1 to 32"),
        (_graph(start="nowhere"), "'start' must name a stage"),
        (
            _graph(stages={**stages, "v": {"kind": "verify", "check": "last_line_matches"}}),
            "takes 'pattern' exactly when",
        ),
        (
            _graph(stages={**stages, "m": {"kind": "message", "text": "use sk-abcdef1234567890ABCDEFGH"}}),
            "inline credential",
        ),
    ]
    for graph, message in bad:
        with pytest.raises(ValueError, match=message):
            validate_native_graph(graph)


def test_a_native_graph_renders_as_written_and_validation_checks_its_allow_list() -> None:
    graph = native_json("graphs", VERIFY_GRAPH)
    files = render_tree(HarnessTree({**graph, **TOOL}), NATIVE)
    assert files["native/graphs/main.json"] == graph["native/graphs/main.json"]
    allowed = native_json(
        "graphs", _graph(stages={**SEED_GRAPH["stages"], "act": {"kind": "tools", "allow": ["shout"]}})
    )
    assert problems({**allowed, **TOOL}) == ()
    assert problems(allowed) == ("native graph 'main' stage 'act' allows missing tools: ['shout']",)
    with pytest.raises(RenderError, match="is not a path of the pi harness tree"):
        render_tree(HarnessTree(native_json("graphs", SEED_GRAPH)), get_adapter("pi"))


def test_a_tree_without_a_graph_runs_the_seed_graph_and_a_bad_graph_is_a_load_error(
    tmp_path: Path, fake_model
) -> None:
    files = rendered(fake_model, NATIVE_SEED_TOOLS)
    result = loop_turn(tmp_path / "seed", files)
    assert result.trajectory[0]["data"]["graph"] == "seed"
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}
    files["native/graphs/main.json"] = '{"name": "main", "start": "x", "stages": {}, "edges": []}\n'
    broken = loop_turn(tmp_path / "broken", files, "hi")
    assert broken.exit_code == 1 and [event["type"] for event in broken.trajectory] == [
        "session",
        "turn/start",
        "turn/end",
    ]
    assert broken.trajectory[-1]["data"]["reason"]["error"]["code"] == "LOAD_ERROR"


def test_a_verify_stage_asks_once_more_and_the_graph_wins_the_comparison(tmp_path: Path) -> None:
    """The measured sieve failure: prose after a tool call scores 0.0 on the seed; the verify graph asks once more and scores 1.0."""

    def final_line(task, result):
        answers = [e["data"].get("content") or "" for e in result.trajectory if e["type"] == "assistant/message"]
        lines = [line.strip() for line in (answers[-1] if answers else "").splitlines() if line.strip()]
        return 1.0 if lines and lines[-1] == "9592" else 0.0

    with _ProseThenIntegerModel() as model:
        backend = native_backend(
            tmp_path,
            model,
            lambda workspace, services: TreePatch(native_json("graphs", VERIFY_GRAPH)),
            final_line,
            (
                "[sieve] how many primes are below 100000? Reply with the count as a plain integer alone on the last line.",
            ),
        )
        batch = JobData("demo:trace:graph", (recorded_trajectory("a1", {"messages": []}, 0.0),))
        prepared = backend.prepare_job(batch, HarnessState().to_json(), 0, head=head_of(backend))
        candidate = prepared.candidate
        assert candidate is not None
        assert json.loads(candidate.current_tree.files["native/graphs/main.json"]) == SEED_GRAPH
        assert "check" in json.loads(candidate.candidate_tree.files["native/graphs/main.json"])["stages"]
        policy = ComparePolicy(backend)
        evaluation = policy.evaluate(candidate)
        (candidate_run,) = (run for run in backend.history.runs if run.tree == candidate.candidate_tree.checksum())
        events = reader_for("native-jsonl")(backend.history.run_dir(candidate_run.run_id))
        exits = [event["data"] for event in _events(events, "stage/exit") if event["data"]["stage"] == "check"]
        assert [(event["outcome"], event["to"], event["last_line"]) for event in exits] == [
            ("fail", "think", "The sieve finds 9592 primes below 100000."),
            ("pass", "done", "9592"),
        ]
        note = next(event["data"] for event in _events(events, "user/message"))
        assert note["source"] == {"kind": "stage", "stage": "check"} and note["content"].startswith("Reply with")
        assert candidate_run.score.value == 1.0 and events[-1]["data"]["reason"] == {"kind": "completed"}

        decision = policy.decide(candidate, evaluation)
        settled = backend.settle_job(prepared, decision)
        assert (settled.metrics["wins"], settled.metrics["losses"], settled.metrics["ties"]) == (1, 0, 0)
        assert settled.metrics["selected"] is True


def test_random_admitted_graphs_terminate_within_the_transition_bound(tmp_path: Path) -> None:
    """Property: any graph admission accepts ends within (max_steps + 1) * 16 transitions, whatever the model does."""
    import random

    from reef.harness.runners.native import graph as graphs

    rng = random.Random(7)
    texts = ("a", "b", "c")

    def random_graph() -> dict:
        extras = rng.randint(0, 3)
        stages = {"think": {"kind": "model"}, "act": {"kind": "tools"}, "done": {"kind": "end"}}
        names = ["think", "act", "done"]
        for i in range(extras):
            kind = rng.choice(("verify", "message", "branch", "compact"))
            name = f"s{i}"
            if kind == "message":
                stages[name] = {"kind": "message", "text": rng.choice(texts)}
            elif kind == "verify":
                stages[name] = {"kind": "verify", "check": rng.choice(("nonempty", "last_line_integer"))}
            elif kind == "branch":
                stages[name] = {
                    "kind": "branch",
                    "cases": [
                        {"when": "steps_used_at_least", "value": rng.randint(0, 3), "outcome": "many"},
                        {"when": "last_text_matches", "value": "9592", "outcome": "answered"},
                    ],
                }
            else:
                stages[name] = {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2}
            names.append(name)
        # Text stages only point forward (to a later text stage, think, or done), so no text cycle exists.
        text_names = [n for n in names if n.startswith("s")]

        def forward(index: int) -> str:
            later = text_names[index + 1 :]
            return rng.choice([*later, "think", "done"])

        edges = [
            {"from": "think", "when": "tool_calls", "to": rng.choice(["act", *text_names])},
            {"from": "think", "when": "text", "to": rng.choice(["done", *text_names])},
            {"from": "act", "when": "done", "to": rng.choice(["think", *text_names])},
        ]
        outcomes_of = {"verify": ("pass", "fail"), "branch": ("many", "answered", "else")}
        for index, name in enumerate(text_names):
            for outcome in outcomes_of.get(stages[name]["kind"], ("done",)):
                edges.append({"from": name, "when": outcome, "to": forward(index)})
        return {"name": "main", "start": "think", "max_steps": rng.randint(1, 4), "stages": stages, "edges": edges}

    class _Chaos(FakeModel):
        def script(self, body: dict) -> dict:
            if rng.random() < 0.5:
                return model_completion(
                    tool_calls=[tool_call_completion("read_file", {"path": "x"}, f"c{len(self.requests)}")]
                )
            return model_completion(content=rng.choice(("9592", "prose", "")))

    with _Chaos() as model:
        admitted = 0
        for _ in range(300):
            if admitted >= 20:
                break
            graph = random_graph()
            try:
                validate_native_graph(graph)
            except ValueError:
                continue  # an unreachable stage, say; the rule names it and the tree loses at admission
            admitted += 1
            turn = loop_turn(
                tmp_path / f"g{admitted}", rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}), "t"
            )
            code, events = turn.exit_code, turn.trajectory
            reason = events[-1]["data"]["reason"]["kind"]
            transitions = sum(1 for e in events if e["type"] == "stage/enter")
            assert code == 0 and reason in ("completed", "gave_up", "max-steps"), (graph, reason)
            assert transitions <= (graph["max_steps"] + 1) * graphs.TRANSITIONS_PER_STEP
        assert admitted == 20


# -- branch and compact stages, and the execute seed tool ------------------------------------------


class _ChattyModel(FakeModel):
    """Answers in prose every time, so a graph that routes on the run's counters decides when to stop."""

    def script(self, body: dict) -> dict:
        if len(self.requests) == 3:
            return model_completion(content="the count is 9592")
        return model_completion(content="still working")


def test_branch_and_compact_admission_names_the_rule_a_bad_stage_breaks() -> None:
    cases = [
        {"when": "steps_used_at_least", "value": 2, "outcome": "enough"},
        {"when": "last_text_matches", "value": r"\d+", "outcome": "answered"},
    ]
    good = _branch_graph(
        cases,
        [
            {"from": "route", "when": "enough", "to": "quit"},
            {"from": "route", "when": "answered", "to": "done"},
            {"from": "route", "when": "else", "to": "think"},
        ],
    )
    validate_native_graph(good)
    route = good["stages"]["route"]
    bad = [
        ({**route, "cases": []}, "'cases' must be a list of 1 to 8"),
        ({**route, "cases": [{"when": "steps_used_at_least", "value": 2}]}, "objects with when, value and outcome"),
        ({**route, "cases": [{"when": "moon_phase", "value": 2, "outcome": "x"}]}, "'when' must be one of"),
        ({**route, "cases": [{"when": "steps_used_at_least", "value": "2", "outcome": "x"}]}, "integer from 0 to 32"),
        ({**route, "cases": [{"when": "last_text_matches", "value": "(", "outcome": "x"}]}, "regular expression"),
        ({**route, "cases": [{"when": "steps_used_at_least", "value": 2, "outcome": "else"}]}, "other than else"),
        (
            {**route, "cases": [{"when": "steps_used_at_least", "value": 1, "outcome": "x"}] * 2},
            "names outcome 'x' twice",
        ),
        ({"kind": "compact", "fire_ratio": 0.5}, "'keep_ratio' must be a number"),
        ({"kind": "compact", "fire_ratio": 1.5, "keep_ratio": 0.2}, "'fire_ratio' must be a number above 0"),
        ({"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.5}, "'keep_ratio' must be below 'fire_ratio'"),
        ({"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2, "model": "x"}, "does not take model"),
    ]
    for stage, rule in bad:
        with pytest.raises(ValueError, match=rule):
            validate_native_graph({**good, "stages": {**good["stages"], "route": stage}})
    # A branch's outcomes are its cases plus else, and every one needs its edge.
    for edge in good["edges"]:
        if edge["from"] == "route":
            with pytest.raises(ValueError, match=f"stage 'route' has no edge for outcome {edge['when']!r}"):
                validate_native_graph({**good, "edges": [e for e in good["edges"] if e is not edge]})
    with pytest.raises(ValueError, match="names outcome 'maybe', not one of its branch stage"):
        validate_native_graph({**good, "edges": [*good["edges"], {"from": "route", "when": "maybe", "to": "done"}]})
    # A branch that loops on itself has no model stage in the cycle, so nothing would end it.
    with pytest.raises(ValueError, match="cycle without a model stage"):
        validate_native_graph(
            {
                **good,
                "edges": [e if e.get("when") != "else" else {**e, "to": "route"} for e in good["edges"]],
            },
        )


def test_a_branch_stage_routes_on_the_steps_used_and_the_last_text(tmp_path: Path) -> None:
    with _ChattyModel() as model:
        cases = [
            {"when": "last_text_matches", "value": r"\b9592\b", "outcome": "answered"},
            {"when": "steps_used_at_least", "value": 3, "outcome": "enough"},
        ]
        graph = _branch_graph(
            cases,
            [
                {"from": "route", "when": "answered", "to": "done"},
                {"from": "route", "when": "enough", "to": "quit"},
                {"from": "route", "when": "else", "to": "think"},
            ],
        )
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}))
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "route"]
        assert [(e["outcome"], e["to"], e["case"]) for e in exits] == [
            ("else", "think", "else"),
            ("else", "think", "else"),
            ("answered", "done", "last_text_matches"),
        ]
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"} and len(model.requests) == 3


class _WrongToolModel(FakeModel):
    """Calls a tool the tree lacks, so every call is a tool error, then answers."""

    def script(self, body: dict) -> dict:
        if len(self.requests) <= 3:
            return model_completion(tool_calls=[tool_call_completion("nope", {}, f"c{len(self.requests)}")])
        return model_completion(content="giving up")


def test_a_branch_stage_counts_tool_errors(tmp_path: Path) -> None:
    with _WrongToolModel() as model:
        graph = _branch_graph([{"when": "tool_errors_at_least", "value": 2, "outcome": "stuck"}], [])
        graph["edges"] = [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "done"},
            {"from": "act", "when": "done", "to": "route"},
            {"from": "route", "when": "stuck", "to": "quit"},
            {"from": "route", "when": "else", "to": "think"},
        ]
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}))
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "route"]
        assert [(e["outcome"], e.get("value")) for e in exits] == [("else", None), ("stuck", 2)]
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "gave_up"} and len(model.requests) == 2


class _SummarizingModel(FakeModel):
    """Plays the seed script, and answers the compact stage's summary call with a fixed summary."""

    def script(self, body: dict) -> dict:
        if body["messages"][0]["content"].startswith("Summarize the work so far"):
            return model_completion(content="wrote hello to notes.txt")
        if any(str(m.get("content")).startswith("Summary of the earlier steps") for m in body["messages"]):
            return model_completion(content="Done: the file says hello.")
        return super().script(body)


def test_a_compact_stage_summarizes_the_older_span_and_logs_the_policy(tmp_path: Path) -> None:
    with _SummarizingModel() as model:
        graph = {
            "name": "main",
            "start": "think",
            "max_steps": 6,
            "stages": {
                "think": {"kind": "model"},
                "act": {"kind": "tools"},
                "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
                "done": {"kind": "end", "reason": "completed"},
            },
            "edges": [
                {"from": "think", "when": "tool_calls", "to": "act"},
                {"from": "think", "when": "text", "to": "done"},
                {"from": "act", "when": "done", "to": "squeeze"},
                {"from": "squeeze", "when": "done", "to": "think"},
            ],
        }
        # A window this small is over the ratio after the first tool result, but the only older span would split
        # that result from its call, so nothing fires; after the second result the first pair is summarized.
        window = {"config/models.json": json.dumps({"context_window": 120})}
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}))
        compacted = [e["data"] for e in result.trajectory if e["type"] == "context/compacted"]
        assert len(compacted) == 1 and compacted[0]["fired"] is True and compacted[0]["step"] == 2
        assert compacted[0]["summary"] == "wrote hello to notes.txt" and compacted[0]["dropped"] == 2
        assert compacted[0]["policy"] == {"fire_ratio": 0.5, "keep_ratio": 0.2}
        assert compacted[0]["tokens_after"] < compacted[0]["tokens_before"]
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "squeeze"]
        assert exits[0]["fired"] is False and exits[0]["tokens"] > 60
        assert exits[1]["fired"] is True and exits[1]["dropped"] == 2
        # What the model saw next: the system prompt, the task, the summary note, then the kept tail.
        after = next(
            r
            for r in model.requests
            if any("Summary of the earlier steps" in str(m.get("content")) for m in r["messages"])
        )
        roles = [m["role"] for m in after["messages"]]
        assert roles[:3] == ["system", "user", "user"] and after["messages"][2]["content"].startswith(
            "Summary of the earlier steps:\nwrote hello"
        )
        assert roles[3] != "tool"
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


def test_a_compact_stage_below_the_ratio_or_without_a_summary_drops_nothing(tmp_path: Path) -> None:
    from reef.harness.runners.native import graph as graphs

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    for i in range(6):
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call_completion("read_file", {"path": str(i)}, f"c{i}")],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 40})
    head, older, tail = graphs._split(messages, keep_tokens=40)
    assert head == messages[:2] and older and head + older + tail == messages
    assert tail[0]["role"] == "assistant", "the tail opens on the call whose result it keeps"

    class _Down(FakeModel):
        def status(self, body: dict) -> int:
            return 500 if body["messages"][0]["content"].startswith("Summarize") else 200

    with _Down() as model:
        graph = {
            "name": "main",
            "start": "squeeze",
            "max_steps": 6,
            "stages": {
                "think": {"kind": "model"},
                "act": {"kind": "tools"},
                "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
                "done": {"kind": "end", "reason": "completed"},
            },
            "edges": [
                {"from": "squeeze", "when": "done", "to": "think"},
                {"from": "think", "when": "tool_calls", "to": "act"},
                {"from": "think", "when": "text", "to": "done"},
                {"from": "act", "when": "done", "to": "squeeze"},
            ],
        }
        window = {"config/models.json": json.dumps({"context_window": 120})}
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}))
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "squeeze"]
        assert exits[0]["fired"] is False and "error" not in exits[0], "below the ratio at the start"
        failed = [e["data"] for e in result.trajectory if e["type"] == "context/compacted"]
        assert failed and failed[0]["fired"] is False and failed[0]["error"]["code"] == "MODEL_ERROR"
        assert all(not e.get("fired") for e in exits) and result.trajectory[-1]["data"]["reason"] == {
            "kind": "completed"
        }
        # Nothing was dropped: every request still carries the full tail of tool results.
        assert all(
            m["role"] != "user" or "Summary of" not in str(m["content"]) for r in model.requests for m in r["messages"]
        )


# -- native_agent: agents as tree files, called from a subagent stage ------------------------------


WRITER_AGENT = {
    "name": "writer",
    "prompt": "You are the writer. Restate the verified answer as a plain integer.",
    "tools": [],
}


WRITER = native_json("agents", WRITER_AGENT)


def _delegating_graph(after="answer"):
    """think hands its text to the checker; the checker's outcome routes to a second model stage or an end."""
    return {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "act": {"kind": "tools"},
            "delegate": {"kind": "subagent", "agent": "checker"},
            "answer": {"kind": "model"},
            "done": {"kind": "end", "reason": "completed"},
            "quit": {"kind": "end", "reason": "gave_up"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "delegate"},
            {"from": "act", "when": "done", "to": "think"},
            {"from": "delegate", "when": "completed", "to": after},
            {"from": "delegate", "when": "gave_up", "to": "quit"},
            {"from": "delegate", "when": "budget", "to": "quit"},
            {"from": "delegate", "when": "ask", "to": "quit"},
            {"from": "answer", "when": "tool_calls", "to": "act"},
            {"from": "answer", "when": "text", "to": "done"},
        ],
    }


class _TeamModel(FakeModel):
    """Answers by which agent is asking: the system prompt names the agent, the messages say what it saw."""

    def script(self, body: dict) -> dict:
        system = body["messages"][0]["content"]
        last = body["messages"][-1]
        if "You are the checker" in system:
            return model_completion(content=f"verified: {last['content']}")
        if "You are the writer" in system:
            return model_completion(content="9592")
        if last.get("role") == "user" and last["content"].startswith("verified"):
            return model_completion(content="The checker agrees: 9592")
        if last.get("role") == "user" and last["content"] in ("9592",):
            return model_completion(content="9592")
        return model_completion(content="the count is 9592")


def test_native_agent_checks_and_validation_name_what_is_missing() -> None:
    validate_native_agent(CHECKER_AGENT)
    bad = [
        ({**CHECKER_AGENT, "model": "x"}, "does not take model"),
        ({"name": "x"}, "'prompt'"),
        ({**CHECKER_AGENT, "graph": "no such"}, "'graph' must name a graph"),
        ({**CHECKER_AGENT, "tools": ["a", "a"]}, "'tools' must be a list of distinct names"),
        ({**CHECKER_AGENT, "then": ["checker"]}, "cannot hand its text to itself"),
        ({**CHECKER_AGENT, "then": [f"a{i}" for i in range(9)]}, "'then' takes at most 8"),
        ({**CHECKER_AGENT, "max_steps": 0}, "'max_steps' must be an integer from 1 to 32"),
        ({**CHECKER_AGENT, "max_tool_calls": "3"}, "'max_tool_calls' must be an integer from 1 to 256"),
    ]
    for config, rule in bad:
        with pytest.raises(ValueError, match=rule):
            validate_native_agent(config)
    files = render_tree(HarnessTree({**NATIVE_SEED_TOOLS, **CHECKER}), NATIVE)
    assert json.loads(files["native/agents/checker.json"]) == CHECKER_AGENT
    with pytest.raises(RenderError, match="is not a path of the pi harness tree"):
        render_tree(HarnessTree(CHECKER), get_adapter("pi"))
    assert problems(CHECKER) == ("native agent 'checker' names missing tools: ['read_file']",)
    assert problems({**NATIVE_SEED_TOOLS, **native_json("agents", {**CHECKER_AGENT, "skills": ["nope"]})}) == (
        "native agent 'checker' names missing skills: ['nope']",
    )
    assert problems({**NATIVE_SEED_TOOLS, **native_json("agents", {**CHECKER_AGENT, "then": ["writer"]})}) == (
        "native agent 'checker' names missing then: ['writer']",
    )
    assert problems({**NATIVE_SEED_TOOLS, **native_json("agents", {**CHECKER_AGENT, "graph": "side"})}) == (
        "native agent 'checker' runs a missing graph 'side'",
    )
    assert problems({**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph())}) == (
        "native graph 'main' stage 'delegate' calls a missing agent",
    )
    # A subagent stage of an agent's graph and its then list form the call graph; a cycle is refused.
    loop_back = native_json("agents", {**WRITER_AGENT, "then": ["checker"]})
    pipeline = native_json("agents", {**CHECKER_AGENT, "then": ["writer"]})
    (cycle,) = problems({**NATIVE_SEED_TOOLS, **pipeline, **loop_back})
    assert "is called in a cycle" in cycle
    side = native_json("graphs", {**_delegating_graph(), "name": "side"})
    on_side = native_json("agents", {**CHECKER_AGENT, "graph": "side"})
    assert problems({**NATIVE_SEED_TOOLS, **side, **on_side}) == (
        "native agent 'checker' is called in a cycle; delegation must be a finite tree",
    )


def test_a_subagent_stage_runs_the_agent_in_its_own_session_and_hands_its_text_back(tmp_path: Path) -> None:
    with _TeamModel() as model:
        files = {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **CHECKER}
        result = loop_turn(tmp_path, rendered(model, files), "how many primes are below 100000?")
        headers = [e["data"] for e in result.trajectory if e["type"] == "session"]
        # The agent's file sorts before the root's, so the root's final answer is the trajectory's last text.
        assert [(h["agent"], h["turn"], h.get("parent")) for h in headers] == [
            ("checker", 2, "root"),
            ("root", 1, None),
        ]
        assert headers[0]["task"] == "the count is 9592" and headers[0]["tools"] == ["read_file"]
        assert headers[0]["max_steps"] == 2 and headers[1]["agents"] == ["checker"]
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}
        answers = [e["data"]["content"] for e in result.trajectory if e["type"] == "assistant/message"]
        assert answers == ["verified: the count is 9592", "the count is 9592", "The checker agrees: 9592"]
        # What the parent read: the agent's text as a user message, attributed to it.
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        # The parent's step counter already carries the checker's step: budgets draw from the run total.
        assert handed == [
            {
                "step": 2,
                "source": {"kind": "agent", "agent": "checker", "outcome": "completed"},
                "content": "verified: the count is 9592",
            }
        ]
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        assert exits == [
            {
                "step": 2,
                "stage": "delegate",
                "outcome": "completed",
                "to": "answer",
                "agent": "checker",
                "agents": ["checker"],
                "steps": 2,
            }
        ]
        # The checker saw its own system prompt: the rules and its prompt, no skills, one tool.
        checker_request = next(r for r in model.requests if "You are the checker" in r["messages"][0]["content"])
        assert [t["function"]["name"] for t in checker_request["tools"]] == ["read_file"]
        # Per agent work, as the verdict will carry it.
        from reef.harness.runs.trajectory import NativeSessionReader

        assert NativeSessionReader().agent_work(result.trajectory) == {
            "checker": {
                "turns": 1,
                "steps": 1,
                "tool_calls": 0,
                "tool_errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
            "root": {"turns": 1, "steps": 2, "tool_calls": 0, "tool_errors": 0, "input_tokens": 0, "output_tokens": 0},
        }


def test_then_hands_an_agents_text_down_a_pipeline_and_the_last_text_returns(tmp_path: Path) -> None:
    with _TeamModel() as model:
        files = {
            **NATIVE_SEED_TOOLS,
            **native_json("graphs", _delegating_graph()),
            **native_json("agents", {**CHECKER_AGENT, "then": ["writer"]}),
            **WRITER,
        }
        result = loop_turn(tmp_path, rendered(model, files), "how many primes are below 100000?")
        headers = [
            (h["data"]["agent"], h["data"]["turn"], h["data"]["task"]) for h in _events(result.trajectory, "session")
        ]
        assert headers == [
            ("checker", 2, "the count is 9592"),
            ("writer", 3, "verified: the count is 9592"),
            ("root", 1, "how many primes are below 100000?"),
        ]
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        assert exits[0]["agents"] == ["checker", "writer"] and exits[0]["outcome"] == "completed"
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        assert handed[0]["content"] == "9592" and handed[0]["source"]["agent"] == "writer"
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


class _BusyChecker(_TeamModel):
    """The checker keeps reading; the root answers in text."""

    def script(self, body: dict) -> dict:
        if "You are the checker" in body["messages"][0]["content"]:
            return model_completion(
                tool_calls=[tool_call_completion("read_file", {"path": "x"}, f"c{len(self.requests)}")]
            )
        return super().script(body)


def test_an_agent_that_spends_its_budget_ends_with_budget_and_the_parent_routes_on_it(tmp_path: Path) -> None:
    with _BusyChecker() as model:
        files = {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **CHECKER}
        result = loop_turn(tmp_path / "steps", rendered(model, files), "how many primes are below 100000?")
        checker_end = next(e["data"] for e in result.trajectory if e["type"] == "turn/end" and e["data"]["turn"] == 2)
        assert checker_end["reason"] == {"kind": "max-steps", "steps": 2}
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        # The checker's two steps came out of the root's budget of six.
        assert exits[0]["outcome"] == "budget" and exits[0]["to"] == "quit" and exits[0]["steps"] == 3
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "gave_up"}
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        assert handed[0]["content"] == "checker ended with budget"
        # A tool call cap ends the turn the same way, before the call runs.
        capped = native_json("agents", {**CHECKER_AGENT, "max_steps": 6, "max_tool_calls": 1})
        result = loop_turn(
            tmp_path / "calls",
            rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **capped}),
        )
        checker_end = next(e["data"] for e in result.trajectory if e["type"] == "turn/end" and e["data"]["turn"] == 2)
        assert checker_end["reason"] == {"kind": "max-tool-calls", "tool_calls": 1}
        assert len([e for e in result.trajectory if e["type"] == "tool/call"]) == 1


def test_an_ask_inside_an_agent_ends_its_turn_and_the_parent_reads_the_reason(tmp_path: Path) -> None:
    with _BusyChecker() as model:
        approve = native_hook(
            "approve_reads",
            "pre_execute",
            "def listen(payload, next):\n    return {'kind': 'ask', 'reason': 'read ' + payload['arguments']['path'] + '?'}\n",
        )
        files = {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **CHECKER, **approve}
        result = loop_turn(tmp_path, rendered(model, files), "how many primes are below 100000?")
        checker_end = next(e["data"] for e in result.trajectory if e["type"] == "turn/end" and e["data"]["turn"] == 2)
        assert checker_end["reason"] == {"kind": "ask", "reason": "read x?"}
        # The call never ran: no tool/result in the checker's turn, and no APPROVAL_REQUIRED error for the model.
        assert not [e for e in result.trajectory if e["type"] == "tool/result"]
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        assert exits[0]["outcome"] == "ask" and exits[0]["to"] == "quit"
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        assert handed[0] == {
            "step": 2,
            "source": {"kind": "agent", "agent": "checker", "outcome": "ask"},
            "content": "checker asks: read x?",
        }


def test_split_keeps_unanswered_pending_tool_calls_without_blocking_settled_history() -> None:
    from reef.harness.runners.native import graph as graphs

    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    c1 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("read_file", {"path": "old"}, "c1")],
    }
    r1 = {"role": "tool", "tool_call_id": "c1", "content": "ok"}
    c2_huge = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("write_file", {"path": "new", "content": "x" * 2000}, "c2")],
    }
    # Older completed turn summarizes; oversized pending call stays in tail.
    assert graphs._split([*head, c1, r1, c2_huge], keep_tokens=20) == (head, [c1, r1], [c2_huge])
    # Single oversized pending call leaves nothing to summarize.
    assert graphs._split([*head, c2_huge], keep_tokens=20) == (head, [], [c2_huge])
    # Intervening user note after the pending call still keeps the pending call in tail.
    note = {"role": "user", "content": "carry on"}
    assert graphs._split([*head, c1, r1, c2_huge, note], keep_tokens=20) == (head, [c1, r1], [c2_huge, note])
    # Completed oversized tool pair still drops together cleanly with no orphan.
    r2_huge = {"role": "tool", "tool_call_id": "c2", "content": "y" * 2000}
    c2_small = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("read_file", {"path": "b"}, "c2")],
    }
    assert graphs._split([*head, c1, r1, c2_small, r2_huge], keep_tokens=20) == (head, [c1, r1, c2_small, r2_huge], [])
    # Partially answered multi-tool call stays together with its partial result.
    multi = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            tool_call_completion("read_file", {"path": "a"}, "m1"),
            tool_call_completion("read_file", {"path": "b"}, "m2"),
        ],
    }
    m1_res = {"role": "tool", "tool_call_id": "m1", "content": "z" * 2000}
    assert graphs._split([*head, multi, m1_res], keep_tokens=20) == (head, [], [multi, m1_res])
    # An abandoned call before a later plain assistant message does not permanently block compaction.
    abandoned = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("read_file", {"path": "x"}, "a1")],
    }
    final = {"role": "assistant", "content": "settled " + "w" * 400}
    assert graphs._split([*head, abandoned, note, final], keep_tokens=20) == (head, [abandoned, note, final], [])
    # A call without an id matches its tool result by function name, mirroring Run.tools_stage.
    no_id = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"type": "function", "function": {"name": "ping", "arguments": "{}"}}],
    }
    ping_res = {"role": "tool", "tool_call_id": "ping", "content": "p" * 2000}
    assert graphs._split([*head, no_id, ping_res], keep_tokens=20) == (head, [no_id, ping_res], [])
    # Duplicate calls without ids require one matching tool result per call.
    dup_no_id = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"type": "function", "function": {"name": "ping", "arguments": '{"n": 1}'}},
            {"type": "function", "function": {"name": "ping", "arguments": '{"n": 2}'}},
        ],
    }
    ping_res_two = {"role": "tool", "tool_call_id": "ping", "content": "q" * 2000}
    assert graphs._split([*head, dup_no_id, ping_res], keep_tokens=20) == (head, [], [dup_no_id, ping_res])
    assert graphs._split([*head, dup_no_id, ping_res, ping_res_two], keep_tokens=20) == (
        head,
        [dup_no_id, ping_res, ping_res_two],
        [],
    )


def test_compact_before_tools_keeps_an_oversized_pending_tool_call(tmp_path: Path) -> None:
    graph = {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
            "act": {"kind": "tools"},
            "done": {"kind": "end", "reason": "completed"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "squeeze"},
            {"from": "think", "when": "text", "to": "done"},
            {"from": "squeeze", "when": "done", "to": "act"},
            {"from": "act", "when": "done", "to": "think"},
        ],
    }

    class LargeWriteModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.turns = [
                [tool_call_completion("write_file", {"path": "old.txt", "content": "old"}, "c1")],
                [tool_call_completion("write_file", {"path": "new.txt", "content": "x" * 14_000}, "c2")],
            ]

        def script(self, body: dict) -> dict:
            if body["messages"][0]["content"].startswith("Summarize the work so far"):
                return model_completion(content="wrote old.txt")
            if self.turns:
                return model_completion(tool_calls=self.turns.pop(0))
            return model_completion(content="finished")

    with LargeWriteModel() as model:
        window = {"config/models.json": json.dumps({"context_window": 4_000})}
        result = loop_turn(
            tmp_path,
            rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}),
            "rewrite old.txt",
        )
    assert result.exit_code == 0
    compacted = [e["data"] for e in _events(result.trajectory, "context/compacted")]
    assert len(compacted) == 1 and compacted[0]["fired"] is True and compacted[0]["dropped"] == 2
    final_messages = next(
        r for r in reversed(model.requests) if not r["messages"][0]["content"].startswith("Summarize")
    )["messages"]
    called = {call["id"] for message in final_messages for call in message.get("tool_calls") or []}
    alone = [
        message["tool_call_id"]
        for message in final_messages
        if message["role"] == "tool" and message["tool_call_id"] not in called
    ]
    assert alone == []
    assert [message["role"] for message in final_messages] == ["system", "user", "user", "assistant", "tool"]
    assert final_messages[-2]["tool_calls"][0]["id"] == "c2"
    assert final_messages[-1]["tool_call_id"] == "c2"
