"""A recipe directory (RFC #2370): its manifest, the Harbor task of one round, and the result of the round's tests."""

from __future__ import annotations

import calendar
import io
import json
import re
from contextlib import redirect_stderr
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
from reef.core.recipe_rounds.report_schema import check_report_body, read_report_schema, request_body_schema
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


@pytest.mark.property
@given(
    score=st.none() | st.floats(-100, 100),
    step=st.integers(-100, 100) | st.text(max_size=16),
    references=st.lists(st.text(max_size=16), max_size=8),
)
@example(score=None, step=1, references=["r"])
@example(score=1, step="end", references=[])
def test_report_validation_agrees_before_and_after_attaching_the_receipt(report_schema, score, step, references):
    body = {"score": score, "references": references, "metadata": {"step": step, "more": True}}
    published = request_body_schema(report_schema)
    check_report_body(body, report_schema)
    check_report_body({**body, "agent_record_id": "receipt"}, published)
    with pytest.raises(ReportValidationError, match="agent_record_id is not allowed"):
        check_report_body({**body, "agent_record_id": "receipt"}, report_schema)
    with pytest.raises(ReportValidationError, match="agent_record_id must be a string"):
        check_report_body({**body, "agent_record_id": 1}, published)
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
        with pytest.raises(ReportValidationError, match=re.escape(message)):
            check_report_body({**invalid, "agent_record_id": "receipt"}, published)


@pytest.mark.integration
def test_rechecking_a_running_recipe_cannot_corrupt_the_schema_of_the_admitted_round(tmp_path):
    # A run that started before Reef checked the keywords reads its directory again in each round.
    directory = recipe_directory(tmp_path)
    admitted = read_report_schema(directory, read_recipe_manifest(directory))
    (directory / "report.schema.json").write_text('{"minimum": 0}')
    manifest = read_recipe_manifest(directory)
    assert manifest.report_schema == PurePosixPath("report.schema.json")
    with pytest.raises(RecipeManifestError, match="minimum"):
        read_report_schema(directory, manifest)
    (directory / "report.schema.json").write_text("[" * 30_000)
    with pytest.raises(RecipeManifestError, match="is not a JSON file"):
        read_recipe_manifest(directory)
    (directory / "report.schema.json").write_text('{"required":["score"]}')
    current = read_report_schema(directory, read_recipe_manifest(directory))
    assert admitted == {"type": "object"} and current == {"required": ["score"]}
    check_report_body({}, admitted)
    with pytest.raises(ReportValidationError, match="score is required"):
        check_report_body({}, current)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(cpus=st.integers(1, 32), memory=st.integers(1024, 65536), timeout=st.integers(1, 3600))
@example(cpus=2, memory=4096, timeout=600)
def test_resources_follow_the_manifest_while_verifier_permissions_follow_the_network(cpus, memory, timeout):
    text = MANIFEST.replace("cpus: 2", f"cpus: {cpus}").replace("memory_mb: 4096", f"memory_mb: {memory}")
    with TemporaryDirectory() as root:
        directory = recipe_directory(Path(root), text.replace("timeout_sec: 600", f"timeout_sec: {timeout}"))
        manifest = read_recipe_manifest(directory)
        task = write_round_task(directory, manifest, context(), NETWORK, Path(root) / "round")
        config = Task(task.directory).config
        local = RoundNetwork("http://127.0.0.1:8900", "http://127.0.0.1:8900/models", restricted=False)
        public = Task(write_round_task(directory, manifest, context(), local, Path(root) / "local").directory).config
        assert (public.environment.cpus, public.environment.memory_mb, public.verifier.timeout_sec) == (
            cpus,
            memory,
            timeout,
        )
        assert config.agent.network_mode == NetworkMode.ALLOWLIST
        assert public.agent.network_mode == public.verifier.network_mode == NetworkMode.PUBLIC
        assert public.solution.env["REEF_RECIPE_API_URL"] == "http://127.0.0.1:8900"
        assert public.solution.env["REEF_MODELS_URL"] == "http://127.0.0.1:8900/models"
        assert "REEF_MODEL_GATEWAY_URL" not in public.solution.env
        assert config.solution.env["REEF_MODEL_GATEWAY_URL"] == "https://llm-gateway.reef.internal"
        for verifier in (config.verifier, public.verifier):
            assert verifier.environment_mode == VerifierEnvironmentMode.SEPARATE
            assert verifier.env["REEF_RECIPE_TOKEN"] == "${REEF_RECIPE_TESTS_TOKEN}"
            assert not {"REEF_MODELS_URL", "REEF_MODEL_GATEWAY_URL", "E2B_API_KEY"} & verifier.env.keys()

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


@pytest.mark.integration
def test_adding_a_verifier_requires_matching_manifest_and_script_and_leaves_the_prior_task_untouched(tmp_path):
    without_section = MANIFEST.replace("tests: {entry: tests/test.sh, timeout_sec: 600}\n", "")
    directory = recipe_directory(tmp_path, without_section, tests=False)
    initial = read_recipe_manifest(directory)
    assert initial.tests is None
    first = write_round_task(directory, initial, context(), NETWORK, tmp_path / "initial")
    assert not first.runs_tests and Task(first.directory).config.verifier.environment_mode is None
    path = directory / "recipe.yml"
    path.write_text(MANIFEST)
    with pytest.raises(RecipeManifestError, match=re.escape("tests.entry names tests/test.sh")):
        read_recipe_manifest(directory)
    (directory / "tests").mkdir()
    (directory / "tests" / "test.sh").write_text("exit 0\n")
    repaired = read_recipe_manifest(directory)
    assert repaired.tests.entry == PurePosixPath("tests/test.sh")
    next_task = write_round_task(directory, repaired, context(), NETWORK, tmp_path / "repaired")
    assert (
        next_task.runs_tests
        and Task(next_task.directory).config.verifier.environment_mode == VerifierEnvironmentMode.SEPARATE
    )
    assert not (first.directory / "tests/recipe/tests").exists()
    path.write_text(without_section)
    with pytest.raises(RecipeManifestError, match="no tests section"):
        read_recipe_manifest(directory)


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.integers(1900, 2100), st.integers(1, 12), st.integers(0, 8), st.booleans())
@example(2027, 2, 0, True)
@example(2027, 1, 0, False)
def test_recipe_loader_and_cli_agree_on_invalid_deadlines_and_recover_after_repair(year, month, padding, bad_day):
    from reef.cli import main as cli_main

    day = calendar.monthrange(year, month)[1] + int(bad_day)
    deadline = f"{year}-{month:02}-{day:02}T{'00' if bad_day else '24'}:00:00Z"
    reason = "day is out of range for month" if bad_day else "hour must be in 0..23"
    manifest = "\n" * padding + MANIFEST.replace("2026-12-31T00:00:00Z", deadline)
    line, text = next((i, t) for i, t in enumerate(manifest.splitlines(), 1) if deadline in t)
    where = f"recipe.yml is not valid YAML at line {line}, column {text.index(deadline) + 1}:"
    with TemporaryDirectory() as root:
        directory = recipe_directory(Path(root), manifest)
        with pytest.raises(RecipeManifestError, match=re.escape(reason)) as caught:
            read_recipe_manifest(directory)
        assert where in str(caught.value)
        with redirect_stderr(io.StringIO()) as errors, pytest.raises(SystemExit) as exited:
            cli_main(["recipe", "run", "demo", str(directory), "--url", "http://127.0.0.1:9"])
        err = errors.getvalue()
        assert exited.value.code == 2 and "Traceback" not in err and "[reef] ERROR:" in err
        assert where in err and reason in err
        (directory / "recipe.yml").write_text(MANIFEST)
        assert read_recipe_manifest(directory).budget == BUDGET


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    tag=st.sampled_from(["float", "int", "bool", "timestamp"]),
    secret=st.from_regex("secret_[a-zA-Z0-9]{1,48}", fullmatch=True),
)
@example(tag="float", secret="hunter2_secret")
@example(tag="int", secret="token_secret_99")
@example(tag="bool", secret="maybe_secret")
@example(tag="timestamp", secret="soon_secret")
def test_config_and_manifest_hide_invalid_tagged_values_but_preserve_quoted_secrets(tag, secret):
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
        config_path.write_text(f"reef:\n  value: '{tagged}'\n")
        assert load_config(config_path)["reef"]["value"] == tagged
        (directory / "recipe.yml").write_text(MANIFEST.replace("model: glm5.3", f"model: '{tagged}'"))
        assert read_recipe_manifest(directory).config["agent"]["model"] == tagged


@pytest.mark.integration
def test_a_refused_round_leaves_no_partial_task_and_the_corrected_task_isolates_carried_files(tmp_path):
    directory = recipe_directory(tmp_path)
    manifest = read_recipe_manifest(directory)
    destination = tmp_path / "round"
    with pytest.raises(RoundTaskError, match="another recipe version"):
        write_round_task(directory, manifest, context(version="0.3.0"), NETWORK, destination)
    with pytest.raises(RoundTaskError, match="not carry paths"):
        write_round_task(directory, manifest, context(), NETWORK, destination, {PurePosixPath("/etc"): tmp_path})
    assert not destination.exists()
    notes = tmp_path / "previous" / "notes"
    notes.mkdir(parents=True)
    (notes / "idea.md").write_text("try a lower lr\n")

    round_task = write_round_task(
        directory, manifest, context(), NETWORK, tmp_path / "round", {PurePosixPath("/workspace/notes"): notes}
    )

    (notes / "idea.md").write_text("a later edit")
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


def trial_directory(root: Path, *, rewards, decision, error=None) -> Path:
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
        verifier_result=VerifierResult(rewards=rewards),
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
    (directory / "verifier" / "decision.json").write_text(json.dumps(decision))
    return directory


@pytest.mark.property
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
def test_only_a_complete_trial_can_publish_a_decision_and_it_survives_the_wire(scores, artifact, improved):
    decision = {"activate": artifact, "reason": "heldout +0.02", "feedback": {"improved": improved}}
    with TemporaryDirectory() as root:
        trial = trial_directory(Path(root), rewards=scores, decision=decision)
        result = read_round_check(trial)
        path = trial / "verifier" / "decision.json"
        path.unlink()
        outside = Path(root) / "outside.json"
        outside.write_text(json.dumps({"activate": "art-9", "reason": "pulled from the host"}))
        path.symlink_to(outside)
        linked = read_round_check(trial)
        path.unlink()
        assert linked == read_round_check(trial)
        assert linked.activate is None and "no decision.json" in linked.reason
        assert linked.metrics == scores and linked.feedback == {}
        path.write_text(json.dumps(decision))
        assert read_round_check(trial) == result
    primary = next(iter(scores.values())) if len(scores) == 1 else scores.get("reward")
    assert (result.activate, result.reason, result.error) == (artifact, decision["reason"], None)
    assert result.reward == primary and result.metrics == scores
    assert result.feedback == decision["feedback"]
    # The decision survives the worker-to-control message, including a decision to keep the current artifact.
    message = RoundTrialResult(None, check=result)
    assert RoundTrialResult.from_json(json.loads(json.dumps(message.to_json()))) == message


@pytest.mark.property
@settings(deadline=None, max_examples=16)
@given(st.integers(-100, 100), st.integers(1, 9999))
@example(1, 4)
def test_a_repaired_decision_cannot_override_a_trial_failure_or_missing_rewards(score, number):
    decision = {"activate": "art-3", "reason": "ok"}
    repaired = {"activate": f"art-{number}", "reason": "ok"}
    rewards = {"reward": float(score)}
    with TemporaryDirectory() as root:
        directory = trial_directory(Path(root), rewards=rewards, decision=decision, error="src ran out of time")
        path = directory / "verifier" / "decision.json"
        failed = read_round_check(directory)
        assert failed.activate is None and "the round's trial failed" in failed.reason
        assert (
            failed.error == "AgentTimeoutError: src ran out of time"
            and failed.metrics == rewards
            and failed.feedback == {}
        )
        path.write_text(json.dumps(repaired))
        assert read_round_check(directory) == failed

        # Repair the result independently of the verifier file. Neither one alone can publish a decision.
        result = directory / "result.json"
        recovered = TrialResult.model_validate_json(result.read_text()).model_copy(update={"exception_info": None})
        pending = recovered.model_copy(update={"verifier_result": None})
        result.write_text(pending.model_dump_json())
        waiting = read_round_check(directory)
        assert waiting.activate is waiting.error is None and "no reward.json" in waiting.reason
        assert waiting.metrics == waiting.feedback == {}
        path.write_text(json.dumps(decision))
        assert read_round_check(directory) == waiting
        result.write_text(recovered.model_dump_json())
        for invalid, reason in (
            (None, "no decision.json"),
            ({"activate": "art-3"}, "an object with activate, reason"),
            ({"activate": 3, "reason": "ok"}, "an artifact ID or null"),
            ({**decision, "feedback": []}, "feedback of decision.json"),
            ({**decision, "reason": " "}, "a non-empty string"),
        ):
            path.unlink()
            if invalid is not None:
                path.write_text(json.dumps(invalid))
            rejected = read_round_check(directory)
            assert rejected.activate is rejected.error is None and reason in rejected.reason
            assert rejected.metrics == rewards and rejected.feedback == {}
            path.write_text(json.dumps(repaired))
            accepted = read_round_check(directory)
            assert accepted.activate == repaired["activate"] and accepted.reward == score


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


@pytest.mark.property
@given(key=st.sampled_from(["agent", "parameters", "lr"]), gap=st.integers(0, 12))
@example(key="lr", gap=0)
def test_each_nested_duplicate_names_both_lines_and_the_unique_value_survives_task_generation(key, gap):
    with TemporaryDirectory() as root:
        manifest = MANIFEST.replace(
            "config: {agent: {harness: opencode, model: glm5.3}}",
            f"config:\n  {key}: 1\n" + "\n" * gap + f"  {key}: 2",
        )
        directory = recipe_directory(Path(root), manifest)
        line = manifest.splitlines().index(f"  {key}: 1") + 1
        with pytest.raises(RecipeManifestError) as err:
            read_recipe_manifest(directory)
        assert f"config.{key} (lines {line} and {line + gap + 1})" in str(err.value)
        (directory / "recipe.yml").write_text(manifest.replace(f"  {key}: 1", ""))
        loaded = read_recipe_manifest(directory)
        assert loaded.config == {key: 2}
        task = write_round_task(
            directory, loaded, replace(context(), config=loaded.config), NETWORK, Path(root) / "round"
        )
        assert json.loads((task.directory / "solution/round.json").read_text())["config"] == {key: 2}


@pytest.fixture(scope="module")
def valid_manifest(tmp_path_factory):
    return read_recipe_manifest(recipe_directory(tmp_path_factory.mktemp("carry")))


@pytest.mark.property
@given(child=st.from_regex("[a-z]{1,10}", fullmatch=True), reverse=st.booleans())
@example(child="a", reverse=True)
def test_carry_overlap_depends_on_whole_path_components_at_every_depth(valid_manifest, child, reverse):
    root = PurePosixPath("/work")
    paths = (root, root / child)
    with pytest.raises(RecipeManifestError, match="overlap"):
        replace(valid_manifest, carry=paths[::-1] if reverse else paths)

    siblings = (root, PurePosixPath(f"/work{child}"))
    assert replace(valid_manifest, carry=siblings).carry == siblings
    nested = (*siblings, root / child / "notes")
    with pytest.raises(RecipeManifestError, match="overlap"):
        replace(valid_manifest, carry=nested[::-1] if reverse else nested)
    assert replace(valid_manifest, carry=nested[1:]).carry == nested[1:]
