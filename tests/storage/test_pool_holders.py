"""A store reports the threads that hold the connections of its pool when the pool gives none (``PoolHolders``)."""

from __future__ import annotations

import re
import threading

from reef.storage.sql.pool_holders import PoolHolders


def test_the_report_names_each_holder_with_its_stack_and_is_not_repeated_at_once(caplog):
    holders, inside, release = PoolHolders("the data store reef_data"), threading.Event(), threading.Event()

    def waits_for_something_slow() -> None:
        with holders.holding():
            inside.set()
            assert release.wait(30)

    thread = threading.Thread(target=waits_for_something_slow, name="a-slow-reader")
    thread.start()
    assert inside.wait(30)
    with caplog.at_level("ERROR"):
        assert holders.report() is True
        # Many callers time out together: the next report is due after REPORT_SECONDS.
        assert holders.report() is False
    release.set()
    thread.join(30)
    [record] = caplog.records
    text = record.getMessage()
    assert "the pool of the data store reef_data gave no connection; 1 are held:" in text
    assert re.search(r"thread a-slow-reader, for \d+ s:", text)
    # The stack is the holder's at the time of the report: the function that it is in.
    assert "waits_for_something_slow" in text
    assert holders.held == {}
