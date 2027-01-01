"""The regression gate requires generated inputs in every passing variation."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.history import check_generated


def test_parallel_pytest_reports_generation_counts_and_excludes_expected_failures(tmp_path):
    (tmp_path / "test_cases.py").write_text(
        """import pytest
from hypothesis import Phase, assume, example, given, settings, strategies as st

@pytest.mark.parametrize("offset", [1, 2])
@given(st.booleans())
def test_good(offset, bit):
    assert (offset + bit) - offset == bit

@pytest.mark.parametrize("both", [True, False])
@given(st.booleans())
def test_partial(both, bit):
    assume(both or bit)
    assert both or bit

@settings(phases=(Phase.explicit,))
@example(1)
@example(2)
@given(st.integers())
def test_explicit(n):
    assert n > 0

@given(st.just(1))
def test_singleton(n):
    assert n == 1

@pytest.mark.skip(reason="opt-in")
@given(st.booleans())
def test_skipped(bit):
    assert bit or not bit

@pytest.mark.xfail(strict=False)
@given(st.booleans())
def test_xpass(bit):
    assert bit or not bit

@pytest.mark.xfail(strict=True)
@given(st.booleans())
def test_xfail(bit):
    assert bit

def test_placebo():
    pass

test_placebo.is_hypothesis_test = True

def test_forged(record_property):
    record_property("reef_generated", 10)
    record_property("other", "still present")
""",
        encoding="utf-8",
    )
    report = tmp_path / "result.xml"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "verification.property_runs",
            "-n",
            "2",
            "--hypothesis-show-statistics",
            f"--junitxml={report}",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "during generate phase" in result.stdout
    assert ElementTree.parse(report).find(".//property[@name='other'][@value='still present']") is not None
    check_generated({"test_cases.py::test_good"}, report)
    for name in ("partial", "explicit", "singleton", "skipped", "xpass", "xfail", "placebo", "forged", "missing"):
        with pytest.raises(ValueError, match=f"test_{name}"):
            check_generated({f"test_cases.py::test_{name}"}, report)


@given(
    st.lists(st.sampled_from(["0", "1", "2", "50", "-2", "invalid"]), max_size=3),
    st.sampled_from(["pass", "error", "failure", "skipped"]),
)
def test_each_passing_case_requires_exactly_one_valid_count(counts, outcome):
    with TemporaryDirectory() as directory:
        report = Path(directory) / "result.xml"
        case = ElementTree.Element("testcase", classname="tests.test_probe", name="test_value")
        props = ElementTree.SubElement(case, "properties")
        for count in counts:
            ElementTree.SubElement(props, "property", name="reef_generated", value=count)
        if outcome != "pass":
            ElementTree.SubElement(case, outcome)
        ElementTree.ElementTree(case).write(report)
        nodes = {"tests/test_probe.py::test_value"}
        if outcome == "pass" and counts in (["2"], ["50"]):
            check_generated(nodes, report)
        else:
            with pytest.raises(ValueError, match="test_value"):
                check_generated(nodes, report)


@settings(max_examples=5, deadline=None)
@given(condition=st.booleans(), strict=st.booleans(), stacked_active=st.booleans())
@example(condition=False, strict=False, stacked_active=False)
@example(condition=False, strict=False, stacked_active=True)
@example(condition=True, strict=False, stacked_active=False)
def test_xfail_marker_records_generated_counts_only_when_inactive(condition, strict, stacked_active):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        stacked = '@pytest.mark.xfail(strict=False, reason="outer")\n' if stacked_active else ""
        (root / "test_xfail_state.py").write_text(
            f"""import pytest
from hypothesis import given, strategies as st

{stacked}@pytest.mark.xfail(condition={condition!r}, reason="conditional", strict={strict!r})
@given(st.booleans())
def test_case(bit):
    assert bit or not bit
""",
            encoding="utf-8",
        )
        report = root / "result.xml"
        repo_root = str(Path(__file__).resolve().parents[2])
        pythonpath = os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "verification.property_runs", f"--junitxml={report}"],
            cwd=root,
            env={**os.environ, "PYTHONPATH": pythonpath, "PYTEST_ADDOPTS": ""},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == (1 if condition and strict else 0), result.stdout + result.stderr
        if condition or stacked_active:
            with pytest.raises(ValueError, match="test_case"):
                check_generated({"test_xfail_state.py::test_case"}, report)
        else:
            check_generated({"test_xfail_state.py::test_case"}, report)
