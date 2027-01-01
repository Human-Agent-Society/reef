"""A recipe directory (RFC #2370): its manifest, the Harbor task of one round, and the result of the round's tests."""

from __future__ import annotations

import calendar
import json
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pytest
from harbor.models.task.config import NetworkMode, VerifierEnvironmentMode
from harbor.models.task.id import LocalTaskId
from harbor.models.task.task import Task
from harbor.models.trial.config import TaskConfig as TrialTaskConfig
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import AgentInfo, ExceptionInfo, TrialResult
from harbor.models.verifier.result import VerifierResult
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.recipe_rounds.manifest import RecipeBudget, RecipeManifestError, read_recipe_manifest
from reef.core.recipe_rounds.report_schema import check_report_body, read_report_schema
from reef.core.recipe_rounds.round_result import read_round_check
from reef.core.recipe_rounds.round_task import (
    RoundContext,
    RoundNetwork,
    RoundSummary,
    RoundTaskError,
    write_round_task,
)
from reef.core.work.recipe_rounds import MAX_OUTPUT_BYTES, RoundOutput, RoundTrialResult, ScriptOutput
from reef.protocol.reports import ReportValidationError

MANIFEST = """\
schema: reef.recipe/1
name: acme/researcher
version: "0.4.0"
target: weights
environment: {cpus: 2, memory_mb: 4096}
src:
  entry: src/run.sh
  timeout_sec: 3600
  egress: [prm.internal]
  secrets: [E2B_API_KEY]
tests: {entry: tests/test.sh, timeout_sec: 600}
carry: [/workspace/notes]
config: {agent: {harness: opencode, model: glm5.3}}
permissions: {actions: [train, evaluate], objectives: [sft], models: [glm5.3]}
budget: {gpu_hours: 200, deadline: 2026-12-31T00:00:00Z}
report: report.schema.json
"""
BUDGET = RecipeBudget(gpu_hours=200.0, deadline=datetime(2026, 12, 31, tzinfo=UTC))
NETWORK = RoundNetwork(
    "https://recipe-api.reef.internal/v1", "https://models.reef.internal/models", "https://llm-gateway.reef.internal"
)


def recipe_directory(root: Path, manifest: str = MANIFEST, *, tests: bool = True) -> Path:
    """Write a recipe directory with ``manifest`` under ``root`` and return it."""
    directory = root / "recipe"
    (directory / "environment").mkdir(parents=True)
    (directory / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (directory / "src").mkdir()
    (directory / "src" / "run.sh").write_text("#!/bin/bash\necho src\n")
    (directory / "instructions").mkdir()
    (directory / "instructions" / "explore.md").write_text("Explore.\n")
    (directory / "report.schema.json").write_text('{"type": "object"}')
    if tests:
        (directory / "tests").mkdir()
        (directory / "tests" / "test.sh").write_text("#!/bin/bash\necho tests\n")
    (directory / "recipe.yml").write_text(manifest)
    return directory


def context(manifest_name: str = "acme/researcher", version: str = "0.4.0") -> RoundContext:
    """The context of attempt 1 of round 2, after a served round 0 and a kept round 1."""
    return RoundContext(
        recipe_name=manifest_name,
        recipe_version=version,
        round=2,
        attempt=1,
        start_artifact="art-1",
        serving_artifact="art-1",
        config={"agent": {"harness": "opencode", "model": "glm5.3"}},
        budget=BUDGET,
        gpu_hours_used=12.5,
        history=(
            RoundSummary(0, "served", ("art-1",), "art-1", {"improved": True}, {"heldout": 0.6}, "first version"),
            RoundSummary(1, "kept", ("art-2",), None, {"improved": False}, {"heldout": 0.55}, "worse on heldout"),
        ),
    )


def nested(levels: int) -> str:
    """A schema of ``levels`` levels, as JSON text."""
    return '{"items": ' * (levels - 1) + "{}" + "}" * (levels - 1)


@pytest.mark.property
@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ('{"$ref": "https://example.com/report.json"}', "the schema has ['$ref'], which Reef does not check"),
        ('{"properties": {"score": {"minimum": 0}}}', "the schema.properties.score has ['minimum']"),
        ('{"properties": {"score": true}}', "the schema.properties.score is an object"),
        ('{"type": "float"}', "the schema.type is one or more of object"),
        ('{"type": []}', "the schema.type is one or more of object"),
        ('{"required": "score"}', "the schema.required is a list of strings"),
        ('{"properties": []}', "the schema.properties is an object"),
        ('{"items": false}', "the schema.items is an object"),
        ('{"anyOf": []}', "the schema.anyOf is a list of one or more schemas"),
        ('{"additionalProperties": {"pattern": "(a+)+$"}}', "the schema.additionalProperties has ['pattern']"),
        ('{"properties": {"a": {"anyOf": [' + ", ".join(["{}"] * 17) + "]}}}", "17 options, more than 16"),
        (nested(33), "a schema has at most 32 levels"),
        ("[" * 30_000, "is nested too deeply"),
        ('{"default": NaN}', "finite"),
        ('{"properties": {"score": {"default": 1e999}}}', "finite"),
        ('{"title": "%s"}' % ("a" * (64 * 1024)), "more than 65536 bytes"),
        ("{", "is not a JSON file"),
        ("[]", "the schema is an object"),
    ],
)
def test_a_report_schema_that_reef_cannot_check_in_full_is_refused(tmp_path, schema, message):
    directory = recipe_directory(tmp_path)
    manifest = read_recipe_manifest(directory)
    (directory / "report.schema.json").write_text(schema)
    with pytest.raises(RecipeManifestError, match=r"report names report\.schema\.json") as error:
        read_report_schema(directory, manifest)
    assert message in str(error.value)
    # A broken submission must not poison the next schema read in the same directory.
    valid = {"type": "object", "required": ["score"], "properties": {"score": {"type": "number"}}}
    (directory / "report.schema.json").write_text(json.dumps(valid))
    recovered = read_report_schema(directory, manifest)
    check_report_body({"score": 0}, recovered)
    with pytest.raises(ReportValidationError, match="score must be a number"):
        check_report_body({"score": "0"}, recovered)


@pytest.fixture(scope="module")
def report_schema(tmp_path_factory):
    directory = recipe_directory(tmp_path_factory.mktemp("report"))
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "report",
        "type": "object",
        "required": ["score", "metadata"],
        "additionalProperties": False,
        "properties": {
            "score": {"type": ["number", "null"], "description": "the check's score", "default": 0},
            "references": {"type": "array", "items": {"type": "string"}},
            "metadata": {
                "required": ["step"],
                "properties": {"step": {"anyOf": [{"type": "integer"}, {"type": "string"}]}},
            },
        },
    }
    (directory / "report.schema.json").write_text(json.dumps(schema))
    loaded = read_report_schema(directory, read_recipe_manifest(directory))
    assert loaded == schema
    return loaded


@pytest.mark.unit
@given(
    score=st.none() | st.floats(-100, 100),
    step=st.integers(-100, 100) | st.text(max_size=16),
    references=st.lists(st.text(max_size=16), max_size=8),
)
@example(score=None, step=1, references=["r"])
@example(score=1, step="end", references=[])
def test_a_report_schema_reads_every_keyword_and_names_the_wrong_field(report_schema, score, step, references):
    body = {"score": score, "references": references, "metadata": {"step": step, "more": True}}
    check_report_body(body, report_schema)
    # Each error must name the faulty field or array index in this report.
    for invalid, message in (
        ({"score": score}, "metadata.step is required"),
        ({**body, "score": "1"}, "score must be a number or null"),
        ({**body, "scores": 2}, "scores is not allowed"),
        ({**body, "references": [*references, 1]}, f"references[{len(references)}] must be a string"),
        ({**body, "metadata": {"step": None}}, "metadata.step matches no allowed schema"),
    ):
        with pytest.raises(ReportValidationError, match=re.escape(message)):
            check_report_body(invalid, report_schema)


@pytest.mark.unit
def test_the_manifest_reads_a_running_runs_report_schema_that_a_start_refuses(tmp_path):
    # A run that started before Reef checked the keywords reads its directory again in each round.
    directory = recipe_directory(tmp_path)
    (directory / "report.schema.json").write_text('{"minimum": 0}')
    manifest = read_recipe_manifest(directory)
    assert manifest.report_schema == PurePosixPath("report.schema.json")
    with pytest.raises(RecipeManifestError, match="minimum"):
        read_report_schema(directory, manifest)
    (directory / "report.schema.json").write_text("[" * 30_000)
    with pytest.raises(RecipeManifestError, match="is not a JSON file"):
        read_recipe_manifest(directory)


@pytest.mark.unit
@settings(max_examples=12, deadline=None)
@given(cpus=st.integers(1, 32), memory=st.integers(1024, 65536), timeout=st.integers(1, 3600))
@example(cpus=2, memory=4096, timeout=600)
def test_a_manifest_reads_every_section(cpus, memory, timeout):
    text = MANIFEST.replace("cpus: 2", f"cpus: {cpus}").replace("memory_mb: 4096", f"memory_mb: {memory}")
    with TemporaryDirectory() as root:
        directory = recipe_directory(Path(root), text.replace("timeout_sec: 600", f"timeout_sec: {timeout}"))
        manifest = read_recipe_manifest(directory)
        task = write_round_task(directory, manifest, context(), NETWORK, Path(root) / "round")
        config = Task(task.directory).config

    assert (manifest.name, manifest.version, manifest.target) == ("acme/researcher", "0.4.0", "weights")
    assert (manifest.environment.cpus, manifest.environment.memory_mb) == (cpus, memory)
    assert (config.environment.cpus, config.environment.memory_mb) == (cpus, memory)
    assert manifest.src.entry == PurePosixPath("src/run.sh") and manifest.src.egress == ("prm.internal",)
    assert manifest.tests is not None and manifest.tests.timeout_seconds == config.verifier.timeout_sec == timeout
    assert config.agent.timeout_sec == 3600
    assert manifest.carry == (PurePosixPath("/workspace/notes"),)
    assert manifest.permissions.actions == frozenset({"train", "evaluate"})
    assert manifest.budget == BUDGET
    assert manifest.report_schema == PurePosixPath("report.schema.json")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("schema: reef.recipe/1", "schema: reef.recipe/2"), "schema is 'reef.recipe/1'"),
        (("target: weights", "target: weights\nplan: []"), "unknown keys ['plan']"),
        (("target: weights", "target: none"), "a recipe with target none only reads"),
        (('version: "0.4.0"', "version: 1"), "version"),
        (("entry: src/run.sh", "entry: tests/test.sh"), "src.entry is a file below src/"),
        (("egress: [prm.internal]", "egress: [prm.internal:30000]"), "src.egress"),
        (("actions: [train, evaluate]", "actions: [train, deploy]"), "unknown actions ['deploy']"),
        (("deadline: 2026-12-31T00:00:00Z", "deadline: 2026-12-31T00:00:00"), "time zone"),
        (("carry: [/workspace/notes]", "carry: [workspace/notes]"), "absolute container path"),
        (("carry: [/workspace/notes]", "carry: [/work/notes/text, /work]"), "carry paths overlap"),
        (("  timeout_sec: 3600\n", ""), "src.timeout_sec is a number"),
        (("secrets: [E2B_API_KEY]", "secrets: [REEF_RECIPE_TESTS_TOKEN]"), "names that start with REEF_ are Reef's"),
    ],
)
def test_a_manifest_refuses_a_value_out_of_format(tmp_path, change, message):
    old, new = change
    directory = recipe_directory(tmp_path)
    path = directory / "recipe.yml"
    original = read_recipe_manifest(directory)
    assert old in MANIFEST
    path.write_text(MANIFEST.replace(old, new, 1))
    with pytest.raises(RecipeManifestError, match=re.escape(message)):
        read_recipe_manifest(directory)
    path.write_text(MANIFEST)
    assert read_recipe_manifest(directory) == original


@pytest.mark.unit
def test_tests_need_a_section_and_the_section_needs_tests(tmp_path):
    without_section = MANIFEST.replace("tests: {entry: tests/test.sh, timeout_sec: 600}\n", "")
    directory = recipe_directory(tmp_path, without_section, tests=False)
    assert read_recipe_manifest(directory).tests is None
    path = directory / "recipe.yml"
    path.write_text(MANIFEST)
    with pytest.raises(RecipeManifestError, match=re.escape("tests.entry names tests/test.sh")):
        read_recipe_manifest(directory)
    (directory / "tests").mkdir()
    (directory / "tests" / "test.sh").write_text("exit 0\n")
    assert read_recipe_manifest(directory).tests.entry == PurePosixPath("tests/test.sh")
    path.write_text(without_section)
    with pytest.raises(RecipeManifestError, match="no tests section"):
        read_recipe_manifest(directory)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("deadline", "reason"),
    [
        ("2027-02-29T00:00:00Z", "day is out of range for month"),
        ("2027-01-31T24:00:00Z", "hour must be in 0..23"),
    ],
)
def test_unquoted_invalid_yaml_timestamp_reports_file_and_position(tmp_path, capsys, deadline, reason):
    from reef.cli import main as cli_main

    manifest_text = MANIFEST.replace("deadline: 2026-12-31T00:00:00Z", f"deadline: {deadline}", 1)
    expected_line, line_text = next(
        (idx, line) for idx, line in enumerate(manifest_text.splitlines(), 1) if f"deadline: {deadline}" in line
    )
    expected_column = line_text.index(deadline) + 1
    directory = recipe_directory(tmp_path, manifest_text)

    with pytest.raises(RecipeManifestError, match=re.escape(reason)) as caught:
        read_recipe_manifest(directory)
    assert f"recipe.yml is not valid YAML at line {expected_line}, column {expected_column}:" in str(caught.value)

    with pytest.raises(SystemExit) as exited:
        cli_main(["recipe", "run", "demo", str(directory), "--url", "http://127.0.0.1:9"])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "[reef] ERROR:" in err
    assert "recipe.yml" in err
    assert f"line {expected_line}, column {expected_column}" in err
    assert reason in err


@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(
    year=st.integers(1900, 2100),
    month=st.integers(1, 12),
    indent=st.integers(1, 8),
    padding=st.integers(0, 8),
    offset=st.integers(1, 2),
)
@example(year=2027, month=2, indent=2, padding=0, offset=2)
@example(year=2000, month=2, indent=4, padding=2, offset=1)
def test_load_config_reports_invalid_unquoted_yaml_date_as_config_error(year, month, indent, padding, offset):
    from reef.config.loading import load_config
    from reef.core.errors import DeployConfigError

    invalid = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1] + offset:02d}"
    prefix = " " * indent + "when: "
    with TemporaryDirectory() as root:
        path = Path(root) / "stack.yaml"
        path.write_text("\n" * padding + f"reef:\n{prefix}{invalid}\n", encoding="utf-8")
        with pytest.raises(DeployConfigError, match="day is out of range for month") as caught:
            load_config(path)
    assert str(path) in str(caught.value)
    assert f"line {padding + 2}, column {len(prefix) + 1}" in str(caught.value)


@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(
    tag=st.sampled_from(["float", "int", "bool", "timestamp"]),
    secret=st.from_regex("secret_[a-zA-Z0-9]{1,48}", fullmatch=True),
)
@example(tag="float", secret="hunter2_secret")
@example(tag="int", secret="token_secret_99")
@example(tag="bool", secret="maybe_secret")
@example(tag="timestamp", secret="soon_secret")
def test_invalid_tagged_scalar_does_not_echo_value(tag, secret):
    from reef.config.loading import load_config
    from reef.core.errors import DeployConfigError

    tagged = f"!!{tag} {secret}"
    reason = f"invalid {tag} value"
    with TemporaryDirectory() as root:
        directory = recipe_directory(Path(root), MANIFEST.replace("gpu_hours: 200", f"gpu_hours: {tagged}", 1))
        with pytest.raises(RecipeManifestError, match=reason) as caught:
            read_recipe_manifest(directory)
        config_path = Path(root) / "stack.yaml"
        config_path.write_text(f"reef:\n  value: {tagged}\n", encoding="utf-8")
        with pytest.raises(DeployConfigError, match=reason) as config_caught:
            load_config(config_path)
    assert secret not in str(caught.value) and secret not in str(config_caught.value)


@pytest.mark.unit
def test_a_round_task_is_a_harbor_task_with_a_separate_verifier(tmp_path):
    directory = recipe_directory(tmp_path)
    manifest = read_recipe_manifest(directory)
    notes = tmp_path / "previous" / "notes"
    notes.mkdir(parents=True)
    (notes / "idea.md").write_text("try a lower lr\n")

    round_task = write_round_task(
        directory, manifest, context(), NETWORK, tmp_path / "round", {PurePosixPath("/workspace/notes"): notes}
    )

    task = Task(round_task.directory)
    assert round_task.runs_tests
    assert task.config.agent.timeout_sec == 3600
    assert task.config.agent.network_mode == NetworkMode.ALLOWLIST
    assert task.config.agent.allowed_hosts == [
        "recipe-api.reef.internal",
        "models.reef.internal",
        "llm-gateway.reef.internal",
        "prm.internal",
    ]
    assert task.config.verifier.environment_mode == VerifierEnvironmentMode.SEPARATE
    # Only src calls models: the tests get neither their addresses nor their hosts.
    assert task.config.verifier.allowed_hosts == ["recipe-api.reef.internal"]
    assert task.config.environment.allowed_hosts == ["recipe-api.reef.internal"]
    assert task.config.solution.env["REEF_MODEL_GATEWAY_URL"] == "https://llm-gateway.reef.internal"
    assert "REEF_MODEL_GATEWAY_URL" not in task.config.verifier.env
    assert task.config.solution.env["REEF_MODELS_URL"] == "https://models.reef.internal/models"
    assert "REEF_MODELS_URL" not in task.config.verifier.env
    assert task.config.artifacts == ["/workspace/notes"]
    # The tokens and secrets are names of the trial process's variables, never their values.
    assert task.config.solution.env["REEF_RECIPE_TOKEN"] == "${REEF_RECIPE_SRC_TOKEN}"
    assert task.config.solution.env["E2B_API_KEY"] == "${E2B_API_KEY}"
    assert task.config.verifier.env["REEF_RECIPE_TOKEN"] == "${REEF_RECIPE_TESTS_TOKEN}"

    solution, tests = round_task.directory / "solution", round_task.directory / "tests"
    # src sees the recipe without tests/, the carried notes, and a history without the tests' metrics.
    assert (solution / "recipe" / "instructions" / "explore.md").is_file()
    assert not (solution / "recipe" / "tests").exists()
    assert (solution / "carry" / "workspace" / "notes" / "idea.md").read_text() == "try a lower lr\n"
    src_round = json.loads((solution / "round.json").read_text())
    assert src_round["round"] == 2 and src_round["budget"]["used"]["gpu_hours"] == 12.5
    assert src_round["history"][1] == {
        "round": 1,
        "outcome": "kept",
        "candidates": ["art-2"],
        "served_artifact": None,
        "feedback": {"improved": False},
    }
    tests_round = json.loads((tests / "round.json").read_text())
    assert tests_round["history"][1]["metrics"] == {"heldout": 0.55}
    assert (tests / "recipe" / "tests" / "test.sh").is_file()
    solve = (solution / "solve.sh").read_text()
    assert "cp -a /solution/carry/workspace/notes /workspace/notes" in solve
    assert solve.rstrip().endswith("exec ./src/run.sh")


@pytest.mark.unit
def test_a_round_task_of_a_recipe_without_tests_runs_no_verifier(tmp_path):
    manifest_text = MANIFEST.replace("tests: {entry: tests/test.sh, timeout_sec: 600}\n", "")
    directory = recipe_directory(tmp_path, manifest_text, tests=False)

    round_task = write_round_task(directory, read_recipe_manifest(directory), context(), NETWORK, tmp_path / "round")

    assert not round_task.runs_tests
    assert Task(round_task.directory).config.verifier.environment_mode is None


@pytest.mark.unit
def test_a_round_task_refuses_another_recipe_and_unknown_carried_paths(tmp_path):
    directory = recipe_directory(tmp_path)
    manifest = read_recipe_manifest(directory)
    with pytest.raises(RoundTaskError, match="another recipe version"):
        write_round_task(directory, manifest, context(version="0.3.0"), NETWORK, tmp_path / "a")
    with pytest.raises(RoundTaskError, match="not carry paths"):
        write_round_task(directory, manifest, context(), NETWORK, tmp_path / "b", {PurePosixPath("/etc"): tmp_path})


def trial_directory(root: Path, *, rewards=None, decision=None, error=None) -> Path:
    """Write the directory of one Harbor trial with ``rewards``, ``decision.json`` and an exception."""
    directory = root / "trial"
    (directory / "verifier").mkdir(parents=True)
    result = TrialResult(
        task_name="round",
        trial_name="round__1",
        trial_uri=directory.as_uri(),
        task_id=LocalTaskId(path=root / "round"),
        task_checksum="0",
        config=TrialConfig(task=TrialTaskConfig(path=root / "round")),
        agent_info=AgentInfo(name="oracle", version="1"),
        verifier_result=None if rewards is None else VerifierResult(rewards=rewards),
        exception_info=(
            None
            if error is None
            else ExceptionInfo(
                exception_type="AgentTimeoutError",
                exception_message=error,
                exception_traceback="",
                occurred_at=datetime(2026, 12, 20, tzinfo=UTC),
            )
        ),
    )
    (directory / "result.json").write_text(result.model_dump_json())
    if decision is not None:
        (directory / "verifier" / "decision.json").write_text(json.dumps(decision))
    return directory


@pytest.mark.unit
@settings(max_examples=24, deadline=None)
@given(
    scores=st.dictionaries(
        st.sampled_from(["reward", "serving", "heldout"]),
        st.integers(-4096, 4096).map(lambda value: value / 16),
        min_size=1,
    ),
    artifact=st.none() | st.from_regex("art-[0-9]{1,6}", fullmatch=True),
    improved=st.booleans(),
)
@example(scores={"reward": 0.71, "serving": 0.69}, artifact="art-3", improved=True)
@example(scores={"heldout": 1.5}, artifact=None, improved=False)
@example(scores={"heldout": 1.5, "serving": 0.3}, artifact=None, improved=True)
def test_the_round_check_reads_the_decision_and_the_rewards(scores, artifact, improved):
    decision = {"activate": artifact, "reason": "heldout +0.02", "feedback": {"improved": improved}}
    with TemporaryDirectory() as root:
        result = read_round_check(trial_directory(Path(root), rewards=scores, decision=decision))
    primary = next(iter(scores.values())) if len(scores) == 1 else scores.get("reward")
    assert (result.activate, result.reason, result.error) == (artifact, decision["reason"], None)
    assert result.reward == primary and result.metrics == scores
    assert result.feedback == decision["feedback"]
    # The decision survives the worker-to-control message, including a decision to keep the current artifact.
    message = RoundTrialResult(None, check=result)
    assert RoundTrialResult.from_json(json.loads(json.dumps(message.to_json()))) == message


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "decision", "error", "reason"),
    [
        ({"reward": 1.0}, {"activate": "art-3", "reason": "ok"}, "src ran out of time", "the round's trial failed"),
        (None, {"activate": "art-3", "reason": "ok"}, None, "no reward.json"),
        ({"reward": 1.0}, None, None, "no decision.json"),
        ({"reward": 1.0}, {"activate": "art-3"}, None, "an object with activate, reason"),
        ({"reward": 1.0}, {"activate": 3, "reason": "ok"}, None, "an artifact ID or null"),
        ({"reward": 1.0}, {"activate": "art-3", "reason": "ok", "feedback": []}, None, "feedback of decision.json"),
    ],
)
def test_the_round_check_serves_nothing_when_the_tests_did_not_decide(tmp_path, rewards, decision, error, reason):
    directory = trial_directory(tmp_path, rewards=rewards, decision=decision, error=error)
    result = read_round_check(directory)
    assert result.activate is None and reason in result.reason
    assert result.metrics == (rewards or {}) and result.feedback == {}
    assert result.error == (f"AgentTimeoutError: {error}" if error else None)
    # A repaired decision is sufficient only when Harbor has also supplied rewards and no trial error.
    (directory / "verifier" / "decision.json").write_text(json.dumps({"activate": "art-4", "reason": "ok"}))
    repaired = read_round_check(directory)
    if rewards is None or error:
        assert repaired == result
    else:
        assert repaired.activate == "art-4" and repaired.reward == rewards["reward"]


@pytest.mark.unit
def test_the_round_check_does_not_follow_a_link_left_in_the_trial_directory(tmp_path):
    # The tests run in a container that can write the trial directory, so a link there can point at a host file.
    # A decision that is a link reads as no decision, and the outside file is not read.
    directory = trial_directory(tmp_path, rewards={"reward": 1.0}, decision=None)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"activate": "art-9", "reason": "pulled from the host"}))
    (directory / "verifier" / "decision.json").symlink_to(outside)
    result = read_round_check(directory)
    assert result.activate is None
    assert "no decision.json" in result.reason


@pytest.mark.unit
def test_a_round_task_for_a_local_environment_leaves_the_network_public(tmp_path):
    directory = recipe_directory(tmp_path)
    local = RoundNetwork("http://127.0.0.1:8900", "http://127.0.0.1:8900/models", restricted=False)

    task = Task(
        write_round_task(directory, read_recipe_manifest(directory), context(), local, tmp_path / "round").directory
    )

    assert task.config.agent.network_mode == NetworkMode.PUBLIC
    assert task.config.verifier.network_mode == NetworkMode.PUBLIC
    assert task.config.solution.env["REEF_RECIPE_API_URL"] == "http://127.0.0.1:8900"
    assert task.config.solution.env["REEF_MODELS_URL"] == "http://127.0.0.1:8900/models"
    assert "REEF_MODELS_URL" not in task.config.verifier.env
    # A scenario that serves no model gives src no address.
    assert "REEF_MODEL_GATEWAY_URL" not in task.config.solution.env


@pytest.mark.property
def test_a_round_result_with_and_without_output_reads_back_as_it_was() -> None:
    for text in ("", "printed\n", "二", "a\0b"):
        for truncated in (False, True):
            output = RoundOutput(ScriptOutput(text, truncated), None)
            result = RoundTrialResult("src failed", output=output)
            assert RoundTrialResult.from_json(json.loads(json.dumps(result.to_json()))) == result
    # The form of a release that keeps no output is the form of a result without one.
    without = RoundTrialResult("src failed").to_json()
    assert set(without) == {"error", "check", "carry"} and RoundTrialResult.from_json(without).output is None


@pytest.mark.property
def test_the_output_of_a_script_keeps_the_end_that_fits() -> None:
    for character in ("x", "é", "二", "🔧"):
        for suffix in ("", "!", "ab", "abc"):
            source = character * MAX_OUTPUT_BYTES + suffix
            kept = ScriptOutput.end_of(source)
            assert kept.text == source.encode()[-MAX_OUTPUT_BYTES:].decode(errors="ignore")
            assert kept.truncated is (len(source.encode()) > MAX_OUTPUT_BYTES)
    text = "é" * MAX_OUTPUT_BYTES + "!"
    output = ScriptOutput.end_of(text)
    assert output.truncated and text.endswith(output.text) and len(output.text.encode()) == MAX_OUTPUT_BYTES - 1
    # The result stays below the 1 MiB of a stored value, also when JSON escapes each byte.
    control = ScriptOutput("\0" * MAX_OUTPUT_BYTES)
    assert len(json.dumps(RoundOutput(control, control).document())) < 1 << 20
    # A release with a higher limit can have written more.
    assert ScriptOutput.from_document({"text": text, "truncated": False}) == output
    with pytest.raises(ValueError, match="at most"):
        ScriptOutput(text)


@pytest.mark.unit
@given(key=st.sampled_from(["agent", "parameters", "lr"]))
@example(key="lr")
def test_manifest_refuses_duplicate_nested_settings(key):
    with TemporaryDirectory() as root:
        manifest = MANIFEST.replace(
            "config: {agent: {harness: opencode, model: glm5.3}}", f"config:\n  {key}: 1\n  {key}: 2"
        )
        with pytest.raises(RecipeManifestError, match=rf"config.{key} .*lines"):
            read_recipe_manifest(recipe_directory(Path(root), manifest))


@pytest.fixture(scope="module")
def valid_manifest(tmp_path_factory):
    return read_recipe_manifest(recipe_directory(tmp_path_factory.mktemp("carry")))


@pytest.mark.unit
@given(child=st.from_regex("[a-z]{1,10}", fullmatch=True), reverse=st.booleans())
@example(child="a", reverse=True)
def test_carry_roots_are_disjoint_in_either_order(valid_manifest, child, reverse):
    root = PurePosixPath("/work")
    paths = (root, root / child)
    with pytest.raises(RecipeManifestError, match="overlap"):
        replace(valid_manifest, carry=paths[::-1] if reverse else paths)

    siblings = (root, PurePosixPath(f"/work{child}"))
    assert replace(valid_manifest, carry=siblings).carry == siblings
