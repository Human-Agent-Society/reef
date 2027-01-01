"""The page of the recipe script API: its signatures and fields are those of ``reef_client.recipe``, and its examples
print what the page shows."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import reef_client.recipe as script_api
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.support.guide_code_blocks import code_blocks

PAGE = Path(__file__).resolve().parents[2] / "docs" / "reference" / "recipe-script-api.rst"
#: ``request`` and ``fetch`` call a route by its path, which the page of the round routes describes.
ROUTE_METHODS = {"request", "fetch"}
VALUES = (
    script_api.RoundContext,
    script_api.RoundSummary,
    script_api.TrajectorySet,
    script_api.TaskSet,
    script_api.Training,
    script_api.Evaluation,
    script_api.ArtifactTree,
)
FINISHED = {"evaluation_id": "e", "state": "finished", "error": None, "mean_score": 0.5}


def entries() -> dict[str, str]:
    """The text of each ``~`` section of the page, by its heading."""
    parts = re.split(r"^(\S+)\n~{3,}\n", PAGE.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {
        name: re.split(r"^[^\n]+\n-{3,}\n", text, flags=re.MULTILINE)[0]
        for name, text in zip(parts[1::2], parts[2::2], strict=True)
    }


def field_names(text: str) -> list[str]:
    return re.findall(r"^   ``(\w+)`` : ", text, re.MULTILINE)


@pytest.mark.integration
def test_documented_signatures_and_value_fields_are_complete_and_unambiguous():
    headings = re.findall(r"^(\S+)\n~{3,}\n", PAGE.read_text(), re.MULTILINE)
    assert len(headings) == len(set(headings))
    page = entries()
    public = {name for name in vars(script_api.Reef) if not name.startswith("_")} - ROUTE_METHODS
    assert public - set(page) == set()
    for name in public:
        member = inspect.getattr_static(script_api.Reef, name)
        if isinstance(member, property):
            continue
        bound = getattr(script_api.Reef, name)
        parameters = [value for key, value in inspect.signature(bound).parameters.items() if key != "self"]
        signature = inspect.signature(bound).replace(parameters=parameters)
        owner = "Reef" if isinstance(member, classmethod) else "reef"
        wanted = f"{owner}.{name}{signature}".replace("'", "")
        shown = code_blocks(page[name], "python")[0]
        # The page breaks a long signature after each parameter, with a comma after the last one.
        assert re.sub(r"\s+", "", shown).replace(",)", ")") == re.sub(r"\s+", "", wanted), name
        listed = field_names(page[name])
        assert listed[: len(parameters)] == [parameter.name for parameter in parameters], name
        assert len(listed) == len(set(listed)), name
    for value in VALUES:
        fields = {field.name for field in dataclasses.fields(value) if field.repr}
        computed = {
            name for name, member in vars(value).items() if hasattr(member, "__get__") and not callable(member)
        }
        computed -= {name for name in computed if isinstance(vars(value)[name], classmethod)} | fields
        computed = {name for name in computed if not name.startswith("_")}
        assert set(field_names(page[value.__name__])) == fields | computed
        names = field_names(page[value.__name__])
        assert len(names) == len(set(names)), value


class ExampleRound(script_api.Reef):
    """A round with fixed answers in the shape of the round routes, for the examples of the page."""

    def request(self, method: str, path: str, body=None) -> dict:
        path = path.partition("?")[0]
        if method == "POST" and path == "/evaluations":
            # The script ``src`` names a benchmark (``reef.control.operations.recipe_evaluations``).
            assert "benchmark" in body and "collection" not in body
        if path.startswith("/state/"):
            kept = self.__dict__.setdefault("kept", {})
            key = path.split("/")[3] if path.count("/") == 3 else None
            if method == "PUT":
                kept[key] = body["value"]
            return {"keys": sorted(kept)} if key is None else {"value": kept.get(key)}
        if path == "/sets/runs-9":
            raise script_api.ReefClientError(404, "no set")
        rollouts = [{"repeat": 0, "score": score} for score in (1.0, 0.0)]
        tasks = [{"task": f"task-{7 + i}", "task_index": i, "rollouts": [r]} for i, r in enumerate(rollouts)]
        reports = [(41, 1.0), (44, 0.0)]
        answers: dict[str, dict] = {
            "GET /round": {"candidates": ["artifact:new"]},
            "POST /propose": {"candidates": ["artifact:new"]},
            "GET /records": {
                "records": [
                    {"sequence": n, "agent_record_id": f"rec-{n}", "score": score, "references": ["call-40"]}
                    for n, score in reports
                ]
            },
            "GET /records/rec-41": {"references": ["call-40"]},
            "GET /records/call-40": {
                "call": {"messages": [{"role": "user", "content": "What is 6 x 7?"}], "reply": "42"}
            },
            "POST /sets": {"set": "demo-runs-3", "records": 2, "trajectory_count": 2, "skipped": []},
            "POST /tasks": {"set": "demo-tasks-3", "tasks": {"add-numbers": "task-1"}},
            "GET /tasks": {"tasks": [{"id": "task-1", "name": "add-numbers", "splits": ["train"]}], "next": None},
            "GET /train/job-3": {"request_id": "r", "state": "finished", "artifact_id": "artifact:new"},
            "GET /evaluations/eval-3": {**FINISHED, "tasks": tasks, "next": None},
            "GET /evaluations/eval-3/rollouts/1/0": {"score": 0.0, "reply": "The answer is 41."},
            "GET /artifacts/artifact%3Abase/tree": {
                "artifact_id": "artifact:base",
                "files": {"rules.md": ""},
                "adapter": "pi",
                "parts": {},
            },
            "POST /artifacts": {"artifact_id": "artifact:rules"},
        }
        if method == "POST" and path in ("/train", "/evaluations"):
            self.started = path
            return {}
        started = self.__dict__.pop("started", None)
        if started == "/train":
            return {"request_id": "r", "state": "queued"}
        if started == "/evaluations":
            return {**FINISHED, "state": "running", "mean_score": None}
        if method == "POST" and path in ("/resume", "/finish"):
            return {}
        return answers[f"{method} {path}"]

    def fetch(self, method: str, path: str, body=None) -> bytes:
        assert path == "/tasks/task-1/archive"
        return script_api.pack_tasks(["work/add-numbers"])


class RunOfRounds(ExampleRound):
    """The rounds of one run in which one more report passed before each attempt. A key keeps its first request, as in
    Reef: the same key with another body is refused."""

    keys: dict[tuple[str, str], dict]
    proposed: list[str]
    resumed: list[dict]
    kept: dict[str, object]
    passed: list[int]

    def request(self, method: str, path: str, body=None) -> dict:
        if path.startswith("/state/"):
            self.__dict__["kept"] = type(self).kept
            return super().request(method, path, body)
        if path.startswith("/records"):
            return {"records": [{"sequence": n, "agent_record_id": f"rec-{n}", "score": 1.0} for n in self.passed]}
        if path == "/resume":
            self.resumed.append(body)
            return {}
        if path.startswith("/train/"):
            return {"request_id": "r", "state": "finished", "artifact_id": f"artifact:{path.split('/')[-1]}"}
        if path == "/propose":
            self.proposed.append(body["artifact_id"])
            return {"candidates": self.proposed}
        if self.keys.setdefault((path, body["key"]), body) != body:
            raise script_api.ReefClientError(409, "action_conflict")
        return {"set": f"demo-{body['key']}", "records": 1, "trajectory_count": 1, "skipped": []}


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.integers(1, 4), min_size=1, max_size=5))
@example([2, 1])
def test_published_training_round_reuses_each_chosen_set_across_any_number_of_retries(attempts):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        example = code_blocks(PAGE.read_text(encoding="utf-8"), "python")[0]
        for name, empty in {"keys": {}, "proposed": [], "resumed": [], "kept": {}, "passed": []}.items():
            monkeypatch.setattr(RunOfRounds, name, empty, raising=False)
        monkeypatch.setattr(script_api, "Reef", RunOfRounds)
        monkeypatch.setenv("REEF_RECIPE_API_URL", "http://reef.example")
        monkeypatch.setenv("REEF_RECIPE_TOKEN", "token")
        monkeypatch.setenv("REEF_ROUND_FILE", str(tmp_path / "round.json"))
        rounds = [(0, 1)] + [
            (number, attempt) for number, count in enumerate(attempts, 1) for attempt in range(1, count + 1)
        ]
        proposed = []
        for number, attempt in rounds:
            context = {"recipe": {"name": "my-recipe", "version": "1"}, "round": number, "attempt": attempt}
            context |= {"serving_artifact": "artifact:base", "config": {}}
            (tmp_path / "round.json").write_text(json.dumps(context))
            exec(compile(example, f"{PAGE.name}: round {number}", "exec"), {})
            if number:
                proposed.append(f"artifact:job-{number}")
                assert RunOfRounds.proposed == proposed
                start = 1 + sum(attempts[: number - 1])
                assert RunOfRounds.kept[f"runs-{number}"] == [f"rec-{i}" for i in range(start)]
            RunOfRounds.passed.append(len(RunOfRounds.passed))
        assert [condition["new_records"] for condition in RunOfRounds.resumed] == [1]
        assert len(RunOfRounds.keys) == 2 * len(attempts)


@pytest.mark.integration
def test_published_examples_produce_their_shown_outputs_and_materialize_the_task_archive(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "work" / "add-numbers").mkdir(parents=True)
    (tmp_path / "work" / "add-numbers" / "task.toml").write_text("")
    monkeypatch.setitem(script_api.Reef.decide.__kwdefaults__, "logs_dir", tmp_path / "logs")
    context = {
        "recipe": {"name": "my-recipe", "version": "1"},
        "round": 3,
        "attempt": 1,
        "serving_artifact": "artifact:base",
        "config": {"min_score": 1.0},
    }
    (tmp_path / "round.json").write_text(json.dumps(context))
    names = {"reef": ExampleRound("http://reef.example", "token", tmp_path / "round.json")}
    ran = 0
    for name, text in entries().items():
        examples = [block for block in code_blocks(text, "python") if ") -> " not in block]
        if name in ("from_env", "model_url", "REEF_MODELS_URL") or not examples:
            continue
        (example,), shown = examples, code_blocks(text, "text")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(example, f"{PAGE.name}: {name}", "exec"), names)
        assert printed.getvalue() == (shown[0] if shown else ""), name
        ran += 1
    assert ran >= 24

    assert json.loads((tmp_path / "round.json").read_text()) == context
    (downloaded,) = (tmp_path / "seeds").rglob("task.toml")
    assert downloaded.read_bytes() == (tmp_path / "work" / "add-numbers" / "task.toml").read_bytes()
