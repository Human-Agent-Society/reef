"""Report each Hypothesis test's successful generation count in the pytest JUnit report."""

import pytest
from hypothesis import is_hypothesis_test
from hypothesis.statistics import collector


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
    if item.user_properties:
        item.user_properties[:] = [pair for pair in item.user_properties if pair[0] != "reef_generated"]
    # Non-strict XPASS appears as a successful case in JUnit. It cannot guard a fix.
    if generated is not None and item.get_closest_marker("xfail") is None:
        item.user_properties.append(("reef_generated", generated))
    return result
