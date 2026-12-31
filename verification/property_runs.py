"""Report each Hypothesis test's successful generation count in the pytest JUnit report."""

import pytest
from hypothesis import is_hypothesis_test
from hypothesis.statistics import collector


def _drop_generated(properties):
    if properties:
        properties[:] = [pair for pair in properties if pair[0] != "reef_generated"]


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_call(item):
    """Run inside Hypothesis's own wrapper so its statistics reporter still receives each run."""
    generated = None
    if isinstance(item, pytest.Function) and is_hypothesis_test(item.obj):
        previous = collector.value

        def collect(stats):
            nonlocal generated
            cases = stats.get("generate-phase", {}).get("test-cases", ())
            generated = sum(case["status"] == "valid" for case in cases)
            if previous is not None:
                previous(stats)

        with collector.with_value(collect):
            result = yield
    else:
        result = yield
    # Reserve this key for the collector. A test's own record_property cannot supply it.
    _drop_generated(item.user_properties)
    if generated is not None:
        item.user_properties.append(("reef_generated", generated))
    return result


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """Non-strict XPASS appears as a successful case in JUnit. Exclude active xfail reports."""
    report = yield
    if hasattr(report, "wasxfail"):
        _drop_generated(item.user_properties)
        _drop_generated(report.user_properties)
    return report
