import pytest

from reef.core.work.inference import StartupReport
from reef.inference.replicas import StartupStep, StartupSteps
from reef.inference.startup import StartupReporter, report_startup, reported_steps, reporting_startup


def entry(artifact_id: str, phase: str, at: float, detail: str | None = None, estimate: float | None = None) -> dict:
    return {
        "startup": {
            "artifact_id": artifact_id,
            "phase": phase,
            "detail": detail,
            "estimate_seconds": estimate,
            "at": at,
        }
    }


@pytest.mark.property
def test_startup_steps_ignore_other_artifacts_at_every_insertion_point() -> None:
    from itertools import combinations

    own = [
        entry("a", "prepare", 11.0, "Quantizing to NVFP4"),
        entry("a", "start", 20.0, "Waiting for a B200"),
        entry("a", "start", 25.0, "Downloading weights", 400.0),
        entry("a", "prepare", 26.0, "late"),
    ]
    first = StartupStep("prepare", 10.0, 20.0, "Quantizing to NVFP4")
    for final in (False, True):
        current = own[:3] if final else own
        end = 30.0 if final else None
        last = StartupStep("start", 20.0, end, "Downloading weights" if final else "late")
        expected = StartupSteps((first, last), 400.0 if final else None)
        for left, right in combinations(range(len(current) + 2), 2):
            entries = list(current)
            entries.insert(left, entry("b", "prepare", 10.0, "setup"))
            entries.insert(right, entry("b", "start", 12.0, "another artifact", 99.0))
            progress = [StartupReport.from_json(stored) for stored in entries]
            assert [report.to_json() for report in progress] == entries
            assert reported_steps(progress, "a", 10.0, end) == expected
            assert reported_steps(progress, "c", 10.0, None).steps == (StartupStep("prepare", 10.0),)


@pytest.mark.property
@pytest.mark.parametrize(
    ("steps", "estimate", "message"),
    [
        ((("idle", 1.0, None),), None, "one of"),
        ((("prepare", 2.0, 1.0),), None, "ends at or after"),
        ((("start", 1.0, 2.0), ("prepare", 2.0, None)), None, "distinct phases"),
        ((("prepare", 2.0, 3.0), ("start", 1.0, None)), None, "start in the order"),
        ((("prepare", 1.0, None), ("start", 2.0, None)), None, "only the last"),
        ((("prepare", 1.0, None),), -1.0, "at least 0"),
    ],
)
def test_startup_steps_refuse_a_value_outside_their_definition(steps, estimate, message) -> None:
    for origin in (0, 10, 1_800_000_000):
        with pytest.raises(ValueError, match=message):
            shifted = tuple(
                StartupStep(phase, origin + start, None if end is None else origin + end)
                for phase, start, end in steps
            )
            StartupSteps(shifted, estimate)


@pytest.mark.integration
def test_startup_reports_belong_only_to_the_innermost_serving_work() -> None:
    reports = []

    class Recorder(StartupReporter):
        def add(self, report: StartupReport) -> None:
            reports.append(report)

    recorder = Recorder()
    with reporting_startup(recorder, "a"):
        report_startup("prepare")
        with reporting_startup(recorder, "b"):
            report_startup("load", "Compiling kernels")
        report_startup("start")
    report_startup("load")
    with pytest.raises(ValueError, match="one of"):
        report_startup("compile")
    assert [report.artifact_id for report in reports] == ["a", "b", "a"]
    assert [step.phase for step in reported_steps(reports, "a", 0, None).steps] == ["prepare", "start"]
    assert reported_steps(reports, "b", 0, None).steps[-1].detail == "Compiling kernels"
