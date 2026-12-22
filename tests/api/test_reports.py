"""Report schemas: contracts, violations, and their wiring (#266)."""

from __future__ import annotations

import importlib
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from recipes.sdpo.report import GridRolloutReport
from recipes.tttd import TTTDGroupedRolloutReport, TTTDJobData, TTTDSamples, TTTDSettings
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import FixedRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.http.records import normalize_request_payload
from reef.core.reports.any_component import AnyComponentReport, any_component_report
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import JSON_SCHEMA_DIALECT, Report, ReportValidationError
from reef.samples.context import PipelineContext
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@dataclass(frozen=True)
class TaskOutcome(Report):
    """A benchmark-style outcome with typed method metadata."""

    score: float
    task_id: str | None = None
    resolved: bool | None = None
    failure_mode: str | None = None
    parser_results: Mapping[str, str] | None = None
    trajectory: str | None = None


# ------------------------------------------------------------------ round trips


def test_fields_need_no_wire_location_by_default() -> None:
    # score rides the score channel; every other bare field lands at
    # metadata.<name>.
    from dataclasses import dataclass

    from reef.protocol.reports import Report

    @dataclass(frozen=True)
    class _Outcome(Report):
        score: float
        passed: bool = False

    body = _Outcome(score=1.0, passed=True).to_dict()
    assert body == {"score": 1.0, "metadata": {"passed": True}}
    assert _Outcome.from_dict(body) == _Outcome(score=1.0, passed=True)


def test_scored_rollout_round_trip() -> None:
    schema = ScoredRolloutReport(score=0.83)
    body = schema.to_dict(references=["receipt-1"])
    assert body == {"score": 0.83, "references": ["receipt-1"]}
    assert ScoredRolloutReport.from_dict(body) == schema


def test_teacher_context_round_trip() -> None:
    # The distilling recipes' contract: the teacher context rides metadata, the score is optional.
    schema = TeacherContextReport(teacher_context="100 degrees Celsius.")
    body = schema.to_dict(references=["receipt-1"])
    assert body == {"metadata": {"teacher_context": "100 degrees Celsius."}, "references": ["receipt-1"]}
    assert TeacherContextReport.from_dict(body) == schema
    scored = TeacherContextReport.from_dict({"score": 0.5, "metadata": {"teacher_context": "demo"}})
    assert scored == TeacherContextReport(teacher_context="demo", score=0.5)
    # A teacher that reads no privileged text (on-policy distillation) leaves the teacher context empty,
    # and a field at its default is not serialized.
    assert TeacherContextReport.from_dict({"metadata": {}}) == TeacherContextReport()
    assert TeacherContextReport().to_dict(references=["receipt-1"]) == {"references": ["receipt-1"]}


def test_grouped_rollout_round_trip() -> None:
    schema = TTTDGroupedRolloutReport(score=0.5, step=4, group=1, rollout=17, groups_per_step=8, rollouts_per_group=64)
    body = schema.to_dict()
    assert isinstance(schema, ScoredRolloutReport)
    assert body["metadata"]["comparison_set"] == "tttd-step-4-group-1"
    assert TTTDGroupedRolloutReport.from_dict(body) == schema


def test_task_outcome_round_trip() -> None:
    schema = TaskOutcome(
        score=1.0,
        task_id="fix-git",
        resolved=True,
        failure_mode="none",
        parser_results={"test_push": "passed"},
        trajectory="final transcript tail",
    )
    body = schema.to_dict(references=["receipt-1"])
    assert body["metadata"]["task_id"] == "fix-git"
    assert body["metadata"]["trajectory"] == "final transcript tail"
    assert TaskOutcome.from_dict(body) == schema


def test_minimal_score_only_report_is_a_valid_task_outcome() -> None:
    # Back-compat floor: plain scored reports parse with all context absent.
    assert TaskOutcome.from_dict({"score": 0.0}) == TaskOutcome(score=0.0)


# ------------------------------------------------------------------- violations


@pytest.mark.parametrize(
    ("report_type", "payload", "fragment"),
    [
        (ScoredRolloutReport, {}, "score is required"),
        (ScoredRolloutReport, {"score": True}, "score must be a number"),
        (ScoredRolloutReport, {"score": float("nan")}, "score must be finite"),
        (TTTDGroupedRolloutReport, {"score": 1.0}, "metadata.step is required"),
        (
            TTTDGroupedRolloutReport,
            {
                "score": 1.0,
                "metadata": {
                    "algorithm": "grpo",
                    "step": 0,
                    "group": 0,
                    "rollout": 0,
                    "groups_per_step": 2,
                    "rollouts_per_group": 3,
                },
            },
            "metadata.algorithm",
        ),
        (TaskOutcome, {"score": 1.0, "metadata": {"resolved": "yes"}}, "resolved must be a boolean"),
        (TeacherContextReport, {"metadata": {"teacher_context": 3}}, "metadata.teacher_context must be a string"),
    ],
)
def test_violations_name_the_broken_field(report_type: type[Report], payload: dict, fragment: str) -> None:
    with pytest.raises(ReportValidationError) as excinfo:
        report_type.from_dict(payload)
    assert fragment in str(excinfo.value)


def test_tttd_coordinates_must_sit_inside_their_announced_grid() -> None:
    body = TTTDGroupedRolloutReport(
        score=1.0, step=0, group=0, rollout=0, groups_per_step=2, rollouts_per_group=3
    ).to_dict()
    body["metadata"]["group"] = 2  # == groups_per_step
    body["metadata"]["comparison_set"] = "tttd-step-0-group-2"
    with pytest.raises(ReportValidationError, match="group"):
        TTTDGroupedRolloutReport.from_dict(body)


def test_tttd_comparison_set_must_echo_coordinates() -> None:
    body = TTTDGroupedRolloutReport(
        score=1.0, step=0, group=0, rollout=0, groups_per_step=2, rollouts_per_group=3
    ).to_dict()
    body["metadata"]["comparison_set"] = "tttd-step-9-group-9"
    with pytest.raises(ReportValidationError, match="comparison_set"):
        TTTDGroupedRolloutReport.from_dict(body)


# --------------------------------------------------------- floor, not a ceiling


def test_extra_keys_pass_through_untouched() -> None:
    # The schema only owns its fields: producers add extras on the returned
    # dict, and from_dict ignores them — untyped keys ride along freely.
    body = ScoredRolloutReport(score=0.5).to_dict(references=["receipt-1"])
    body["metadata"] = {"run_id": "run-7"}
    body["feedback"] = {"notes": "next state unchanged"}
    assert ScoredRolloutReport.from_dict(body).score == 0.5


# ------------------------------------------------------------------ declarations


@pytest.mark.parametrize(
    "annotation",
    [list[str], int | str, Mapping[str, int]],
)
def test_report_declarations_reject_unsupported_annotations(annotation: Any) -> None:
    UnsupportedReport = make_dataclass("UnsupportedReport", [("value", annotation)], bases=(Report,), frozen=True)

    with pytest.raises(TypeError, match=r"UnsupportedReport\.value has unsupported report annotation"):
        UnsupportedReport.from_dict({"metadata": {"value": "anything"}})


def test_report_spec_cache_does_not_mutate_the_report_class() -> None:
    ScoredRolloutReport.from_dict({"score": 1.0})
    assert "_wire_specs_cache" not in ScoredRolloutReport.__dict__


def test_report_type_is_not_recipe_configuration() -> None:
    assert "report_type" not in Recipe.__dataclass_fields__
    assert Recipe().report_type is None


# ------------------------------------------------------------------ JSON Schema


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (float, {"type": "number"}),
        (int, {"type": "integer"}),
        (str, {"type": "string"}),
        (bool, {"type": "boolean"}),
        (Mapping[str, str], {"type": "object", "additionalProperties": {"type": "string"}}),
        (int | None, {"type": ["integer", "null"]}),
        (Mapping[str, str] | None, {"type": ["object", "null"], "additionalProperties": {"type": "string"}}),
    ],
)
def test_json_schema_gives_each_annotation_its_json_type(annotation: Any, expected: dict) -> None:
    Declared = make_dataclass("Declared", [("value", annotation)], bases=(Report,), frozen=True)
    schema = Declared.json_schema()
    assert schema["properties"]["metadata"]["properties"] == {"value": expected}
    assert schema["properties"]["metadata"]["required"] == ["value"]
    assert schema["required"] == ["metadata"]


def test_json_schema_marks_defaults_and_required_fields() -> None:
    schema = TaskOutcome.json_schema()
    assert schema["$schema"] == JSON_SCHEMA_DIALECT
    assert schema["title"] == "TaskOutcome"
    assert schema["description"] == "A benchmark-style outcome with typed method metadata."
    assert schema["required"] == ["score"], "no metadata field is required, so metadata is not"
    assert schema["properties"]["score"] == {"type": "number"}
    metadata = schema["properties"]["metadata"]
    assert "required" not in metadata
    assert metadata["properties"]["resolved"] == {"type": ["boolean", "null"], "default": None}
    assert TeacherContextReport.json_schema()["properties"]["metadata"]["properties"] == {
        "teacher_context": {"type": "string", "default": ""}
    }
    Labeled = make_dataclass(
        "Labeled", [("labels", Mapping[str, str], field(default_factory=dict))], bases=(Report,), frozen=True
    )
    assert Labeled.json_schema()["properties"]["metadata"]["properties"]["labels"]["default"] == {}


def test_json_schema_score_is_optional_with_a_default_and_null_means_the_default() -> None:
    @dataclass(frozen=True)
    class Defaulted(Report):
        score: float = 0.0

    @dataclass(frozen=True)
    class Unscored(Report):
        label: str = ""

    assert Defaulted.json_schema()["properties"]["score"] == {"type": ["number", "null"], "default": 0.0}
    assert "required" not in Defaulted.json_schema()
    # A type without a score field keeps the rule of every report.
    # The docstring that dataclass() writes for a class without one is no description.
    unscored = Unscored.json_schema()
    assert unscored["properties"]["score"] == {"type": ["number", "null"]}
    assert "description" not in unscored and "required" not in unscored


def test_json_schema_of_any_component_report_is_any_of_the_component_schemas() -> None:
    report_type = any_component_report((ScoredRolloutReport, TeacherContextReport))
    members = []
    for member in (ScoredRolloutReport, TeacherContextReport):
        member_schema = member.json_schema()
        member_schema.pop("$schema")
        members.append(member_schema)
    assert report_type.json_schema() == {
        "$schema": JSON_SCHEMA_DIALECT,
        "title": "AnyOfScoredRolloutReportTeacherContextReport",
        "anyOf": members,
    }
    validator = jsonschema.Draft202012Validator(report_type.json_schema())
    assert validator.is_valid({"score": 1.0}) and validator.is_valid({"metadata": {"teacher_context": "demo"}})
    assert not validator.is_valid({"metadata": {"teacher_context": 3}})
    assert not jsonschema.Draft202012Validator(AnyComponentReport.json_schema()).is_valid({"score": 1.0})


#: A body that control takes for each concrete report type that Reef and the recipes ship.
SHIPPED_REPORT_BODIES: dict[str, dict[str, Any]] = {
    "ScoredRolloutReport": {"score": 0.5},
    "TeacherContextReport": {"score": 0.5, "metadata": {"teacher_context": "demo"}},
    "TTTDGroupedRolloutReport": TTTDGroupedRolloutReport(
        score=1.0, step=0, group=1, rollout=2, groups_per_step=2, rollouts_per_group=3
    ).to_dict(),
    "GridRolloutReport": GridRolloutReport(
        teacher_context="feedback", score=0.5, step=0, group=1, rollout=2
    ).to_dict(),
}


def shipped_report_types() -> list[type[Report]]:
    """Each concrete report type that a module of ``reef/core/reports`` or ``recipes/`` declares."""
    root = Path(__file__).resolve().parents[2]
    declaration = re.compile(r"^class \w+\((Report|\w+Report)\)", re.MULTILINE)
    for path in [*(root / "reef/core/reports").glob("*.py"), *(root / "recipes").rglob("*.py")]:
        if declaration.search(path.read_text(encoding="utf-8")):
            importlib.import_module(".".join(path.relative_to(root).with_suffix("").parts))
    found: list[type[Report]] = []
    pending = list(Report.__subclasses__())
    while pending:
        report_type = pending.pop()
        pending.extend(report_type.__subclasses__())
        if report_type.__module__.startswith(("reef.", "recipes.")) and not issubclass(
            report_type, AnyComponentReport
        ):
            found.append(report_type)
    return sorted(set(found), key=lambda report_type: report_type.__name__)


def control_accepts(report_type: type[Report], body: dict[str, Any]) -> bool:
    """Whether control takes ``body`` for ``report_type``, by the rules that the schema can express."""
    try:
        normalized, _ = normalize_request_payload(RequestType.REPORT, body)
        report_type.from_dict(normalized)
    except (ValueError, ReportValidationError):
        return False
    return True


def test_json_schema_agrees_with_control_for_each_shipped_report_type() -> None:
    report_types = shipped_report_types()
    assert {report_type.__name__ for report_type in report_types} == set(SHIPPED_REPORT_BODIES)
    for report_type in report_types:
        schema = report_type.json_schema()
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)
        valid = {
            **SHIPPED_REPORT_BODIES[report_type.__name__],
            "references": ["receipt-1"],
            "feedback": {"notes": "extra keys pass"},
            "agent_record_id": "report-1",
            "extra": True,
        }
        valid["metadata"] = {**valid.get("metadata", {}), "run_id": "run-7"}
        assert control_accepts(report_type, valid) and validator.is_valid(valid), report_type
        bodies = []
        for spec in report_type._wire_specs():
            for value in (None, [], ...):
                body = {**valid, "metadata": dict(valid["metadata"])}
                owner = body if spec.name == "score" else body["metadata"]
                owner.pop(spec.name, None)
                if value is not ...:
                    owner[spec.name] = value
                bodies.append(body)
        # A body without a field, with null for it, or with a list for it: the schema and control agree.
        for body in bodies:
            assert validator.is_valid(body) == control_accepts(report_type, body), (report_type, body)
        assert any(not validator.is_valid(body) for body in bodies), report_type
        for broken in (
            {"references": "receipt-1"},
            {"references": ["receipt-1", "receipt-1"]},
            {"feedback": 3},
            {"metadata": None},
            {"metadata": {**valid["metadata"], "training": {"eligible": True}}},
            {"agent_record_id": " "},
        ):
            assert not validator.is_valid({**valid, **broken}), (report_type, broken)


# ------------------------------------------------------------ ingress (mandatory)


def _dispatcher(recipe: Recipe, name: str, *, record_dir: Path | None = None) -> Dispatcher:
    root = Path(tempfile.mkdtemp(prefix="reef-artifacts-"))
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=root / "repository"),
        scenario_storage=SQLiteScenarioStorage(record_dir),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    ).start()


def _report_record(agent_record_id: str, payload: dict) -> AgentRecord:
    return AgentRecord.create(
        scenario="workload",
        request_type=RequestType.REPORT,
        agent_record_id=agent_record_id,
        payload=payload,
    )


def test_declared_schema_is_enforced_at_ingress(dispatcher_stack) -> None:
    class _ScoredRecipe(Recipe):
        @property
        def report_type(self) -> type[Report]:
            return ScoredRolloutReport

    dispatcher = dispatcher_stack.enter_context(_dispatcher(_ScoredRecipe(name="scored"), "scored"))
    with pytest.raises(ReportValidationError, match="score must be a number"):
        dispatcher.records.accept_record(_report_record("bad", {"score": "high"}))
    # A compliant report on the same scenario still lands.
    stored = dispatcher.records.accept_record(_report_record("good", {"score": 1.0}))
    assert stored.agent_record_id == "good"
    scenario = dispatcher.lifecycle.registry.get_or_create("workload")
    assert scenario is not None
    assert scenario.trainer.pipeline.context.report_type is ScoredRolloutReport


def test_undeclared_recipe_keeps_open_ingress_via_anyreport(dispatcher_stack) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher(Recipe(), "recipe"))
    stored = dispatcher.records.accept_record(_report_record("open", {"feedback": "no score at all"}))
    assert stored.agent_record_id == "open"


# ------------------------------------------------- processors parse and name


# openclawrl is absent: its processor consumes the (already
# ingress-validated) hint text directly and derives every verdict itself, so
# there is no report parse for it to name a violation against.


def test_tttd_raises_for_grid_mismatch_and_schema_violations() -> None:
    context = PipelineContext("discovery", report_type=TTTDGroupedRolloutReport)
    samples = TTTDSamples(context, TTTDSettings(groups_per_step=2, rollouts_per_group=3))
    processor = TrainingPipeline(
        context,
        samples=samples,
        jobs=TTTDJobData(context, samples, None, None),
    )
    processor.push(
        AgentRecord.create(
            scenario="discovery",
            request_type=RequestType.INFERENCE,
            agent_record_id="inference-a",
            payload={},
        )
    )
    mismatched = TTTDGroupedRolloutReport(
        score=1.0,
        step=0,
        group=0,
        rollout=0,
        groups_per_step=8,
        rollouts_per_group=64,
    ).to_dict(references=["inference-a"])
    with pytest.raises(ValueError, match="8x64"):
        processor.push(
            AgentRecord.create(
                scenario="discovery",
                request_type=RequestType.REPORT,
                agent_record_id="mismatch",
                payload=mismatched,
            )
        )
    with pytest.raises(ReportValidationError, match="metadata"):
        processor.push(
            AgentRecord.create(
                scenario="discovery",
                request_type=RequestType.REPORT,
                agent_record_id="uncoordinated",
                payload={"score": 1.0, "references": ["inference-a"]},
            )
        )


def test_report_references_are_checked_against_storage_not_processor_cache() -> None:
    dispatcher = _dispatcher(Recipe(), "recipe")
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("workload")
        source = AgentRecord.create(
            scenario="workload",
            request_type=RequestType.INFERENCE,
            agent_record_id="source",
            payload={},
        )
        scenario.records.append(source)  # Stored, but deliberately not pushed to the processor.
        stored = dispatcher.records.accept_record(_report_record("feedback", {"references": ["source"], "score": 0.0}))
        assert stored.references == ("source",)
    finally:
        dispatcher.close()


@pytest.mark.parametrize("references", [["missing"], ["foreign"], ["report-source"], ["source", "source"]])
def test_invalid_report_references_are_not_persisted(references: list[str]) -> None:
    dispatcher = _dispatcher(Recipe(), "recipe")
    try:
        for scenario_name, record_id, request_type in (
            ("workload", "source", RequestType.INFERENCE),
            ("other", "foreign", RequestType.INFERENCE),
            ("workload", "report-source", RequestType.REPORT),
        ):
            dispatcher.records.accept_record(
                AgentRecord.create(
                    scenario=scenario_name,
                    request_type=request_type,
                    agent_record_id=record_id,
                    payload={},
                )
            )
        scenario = dispatcher.lifecycle.registry.get_or_create("workload")
        with pytest.raises(ReportValidationError, match="reference"):
            dispatcher.records.accept_record(_report_record("invalid", {"references": references, "score": 1.0}))
        assert scenario.records.read_for_audit("workload", "invalid") is None
    finally:
        dispatcher.close()


def test_missing_reference_rejection_does_not_queue_or_reserve_the_report_id() -> None:
    dispatcher = _dispatcher(Recipe(), "recipe")
    try:
        record = _report_record("feedback", {"references": ["source"], "score": 1.0})
        with pytest.raises(ReportValidationError):
            dispatcher.records.accept_record(record)
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="workload",
                request_type=RequestType.INFERENCE,
                agent_record_id="source",
                payload={},
            )
        )
        scenario = dispatcher.lifecycle.registry.get_or_create("workload")
        assert scenario.records.read("workload", "feedback") is None
        assert dispatcher.records.accept_record(record).agent_record_id == "feedback"
    finally:
        dispatcher.close()


@pytest.mark.parametrize("eligible", [True, False])
def test_report_eligibility_flag_is_rejected_at_ingress(eligible: bool) -> None:
    dispatcher = _dispatcher(Recipe(), "recipe")
    try:
        with pytest.raises(ReportValidationError, match="eligible"):
            dispatcher.records.accept_record(
                _report_record("invalid", {"metadata": {"training": {"eligible": eligible}}})
            )
        scenario = dispatcher.lifecycle.registry.get_or_create("workload")
        assert scenario.records.read_for_audit("workload", "invalid") is None
    finally:
        dispatcher.close()
