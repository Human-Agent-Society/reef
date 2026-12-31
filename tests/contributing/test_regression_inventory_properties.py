"""Negative controls for the fix inventory and its CI result check."""

from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import pytest
from hypothesis import given
from hypothesis import strategies as st

from verification import history


@given(st.from_regex("[a-f0-9]{9}", fullmatch=True), st.booleans())
def test_a_link_requires_an_executed_generator(ref, local):
    file = Path("tests/core/test_property.py")
    label = f"# Fixes: {ref}\n"
    if local:
        source = (
            "def test_value(tmp_path):\n    @given(values)\n    def check(value):\n        assert value\n    check()\n"
        )
        inactive = source.removesuffix("    check()\n")
    else:
        source = "@given(values)\ndef test_value(value):\n    assert value\n"
        inactive = source.replace("@given(values)", "@pytest.mark.unit")
    assert history.property_references(file, label + source) == {ref: [f"{file}::test_value"]}
    for invalid in (label + inactive, label + "\n" + source, label.replace(ref, ref[1:]) + source):
        with pytest.raises(ValueError):
            history.property_references(file, invalid)


@given(st.lists(st.sampled_from(["pass", "skipped", "error", "failure"]), max_size=6))
def test_a_linked_test_must_run_and_pass_each_reported_variation(outcomes):
    with TemporaryDirectory() as temporary:
        report = Path(temporary) / "result.xml"
        suite = ElementTree.Element("testsuite")
        for i, status in enumerate(outcomes):
            case = ElementTree.SubElement(
                suite, "testcase", classname="tests.core.test_contract", name=f"test_value[{i}]"
            )
            if status != "pass":
                ElementTree.SubElement(case, status)
        ElementTree.ElementTree(suite).write(report)
        properties = {"123456789": ["tests/core/test_contract.py::test_value"]}
        if outcomes and all(outcome == "pass" for outcome in outcomes):
            history.check_results(properties, [report])
        else:
            with pytest.raises(ValueError, match="test_value"):
                history.check_results(properties, [report])


@given(st.lists(st.sampled_from(["pass", "skipped", "error", "failure"]), max_size=5))
def test_a_linked_browser_title_must_have_one_unambiguous_passing_result(outcomes):
    with TemporaryDirectory() as temporary:
        report = Path(temporary) / "result.xml"
        suite = ElementTree.Element("testsuite")
        for status in outcomes:
            case = ElementTree.SubElement(suite, "testcase", name="text & focus")
            if status != "pass":
                ElementTree.SubElement(case, status)
        ElementTree.ElementTree(suite).write(report)
        links = {"123456789": ["docs/site/scripts/site.test.mjs::text%20%26%20focus"]}
        if outcomes == ["pass"]:
            history.check_node_results(links, report)
        else:
            with pytest.raises(ValueError, match="text & focus"):
                history.check_node_results(links, report)


@given(st.lists(st.sampled_from(["pass", "skipped", "error", "failure"]), max_size=5))
def test_required_module_cannot_be_missing_shadowed_or_partially_skipped(outcomes):
    with TemporaryDirectory() as temporary:
        report = Path(temporary) / "result.xml"
        suite = ElementTree.Element("testsuite")
        ElementTree.SubElement(suite, "testcase", classname="tests.test_sdk_extra", name="test_ok")
        for i, status in enumerate(outcomes):
            case = ElementTree.SubElement(
                suite, "testcase", classname="tests.test_sdk.TestClient", name=f"test_read[{i}]"
            )
            if status != "pass":
                ElementTree.SubElement(case, status)
        ElementTree.ElementTree(suite).write(report)
        modules = [Path("tests/test_sdk.py")]
        if outcomes and all(status == "pass" for status in outcomes):
            history.check_required_modules(report, modules)
        else:
            with pytest.raises(ValueError, match=r"tests\.test_sdk"):
                history.check_required_modules(report, modules)
