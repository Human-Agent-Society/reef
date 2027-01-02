"""One control instance writes the commits of a scenario, also when an older one does not know that it lost the lease."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.snapshot import SnapshotRef
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.store import CommitWriterError, ControlWriter, ScenarioStore, ScenarioStoreConflictError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def commit(number: int) -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=number,
        snapshot=SnapshotRef(f"snapshot:{number}", "base"),
        checkpoint=True,
        algorithm_state={"step": number},
        high_water_sequence=number,
        high_water_offset=number,
        recorded_at=1000.0 + number,
    )


@dataclass
class Lease:
    """The holder in the coordination store. The newest instance has the greatest index."""

    holder: int = 0

    def around_read(self, moment: str) -> None:
        """What other instances do ``before`` or ``after`` one reads the holder."""


@dataclass
class Control(ControlWriter):
    """A control instance with the index ``index``, which can hold a scenario loaded as ``session``."""

    lease: Lease
    index: int
    session: ScenarioStore | None = None
    seen: tuple[CommitRecord, ...] = ()

    @property
    def writer_id(self) -> str:
        return f"control-{self.index}"

    def holds_lease(self) -> bool:
        self.lease.around_read("before")
        held = self.lease.holder == self.index
        self.lease.around_read("after")
        return held

    def load(self, storage: SQLiteScenarioStorage, sessions: ExitStack) -> bool:
        self.session = None
        opened = sessions.enter_context(closing(storage.open("math")))
        try:
            opened.take_commits(self)
        except CommitWriterError:
            return False
        self.session, self.seen = opened, opened.history()
        return True

    def append(self) -> bool:
        assert self.session is not None
        number = len(self.seen)
        try:
            added = self.session.append_commit(expected_commit_number=number, commit=commit(number + 1))
        except ScenarioStoreConflictError:
            self.session = None
            return False
        self.seen = (*self.seen, added)
        return True


STEP = st.tuples(st.sampled_from(["take", "load", "append"]), st.integers(0, 2))


@pytest.mark.property
@settings(max_examples=150, deadline=None)
@given(
    steps=st.lists(STEP, max_size=14),
    between=st.lists(st.tuples(st.sampled_from(["before", "after"]), STEP), max_size=4),
)
@example(steps=[("load", 0), ("append", 0), ("take", 0), ("load", 1), ("append", 0), ("append", 1)], between=[])
@example(steps=[("load", 0), ("append", 1)], between=[("after", ("take", 0)), ("after", ("load", 1))])
def test_no_commit_of_an_earlier_control_lands_once_the_next_one_loaded_the_scenario(steps, between):
    """``between`` are steps of the instances while another one checks the lease in a load."""
    with closing(SQLiteScenarioStorage(None)) as storage, ExitStack() as sessions:
        pending = list(between)

        class BusyLease(Lease):
            def around_read(self, moment: str) -> None:
                while pending and pending[0][0] == moment:
                    run(*pending.pop(0)[1])

        lease = BusyLease()
        controls = [Control(lease, index) for index in range(3)]

        def check() -> None:
            newest = controls[lease.holder]
            if newest.session is not None:
                with closing(storage.open("math")) as reader:
                    assert newest.seen == reader.history()

        def run(step: str, index: int) -> None:
            control = controls[index]
            if step == "take":
                lease.holder = min(lease.holder + 1, 2)
            elif index > lease.holder:
                return
            elif step == "load":
                loaded = control.load(storage, sessions)
                # The instance that has the lease always gets the scenario.
                assert loaded or index != lease.holder
            elif control.session is not None:
                landed = control.append()
                assert landed or index != lease.holder
            check()

        for step in steps:
            run(*step)

        # After any of this, the instance that has the lease loads the scenario and commits to it.
        pending.clear()
        assert controls[lease.holder].load(storage, sessions)
        assert controls[lease.holder].append()
        check()


def test_a_commit_and_a_takeover_at_the_same_time_leave_the_new_writer_every_commit(open_durable_storage):
    with closing(open_durable_storage()) as storage, ExitStack() as sessions, ThreadPoolExecutor(1) as pool:
        lease = Lease()
        for index in range(8):
            lease.holder = index
            old = Control(lease, index)
            assert old.load(storage, sessions)

            def append_until_refused(old: Control = old) -> bool:
                for _ in range(1000):
                    if not old.append():
                        return True
                    # SQLite gives its lock to no waiter in particular, so leave a gap for the new writer.
                    time.sleep(0.002)
                return False

            appending = pool.submit(append_until_refused)
            lease.holder = index + 1
            new = Control(lease, index + 1)
            assert new.load(storage, sessions)
            assert appending.result(30)
            assert new.seen == new.session.history()
            assert new.append()


def test_a_retry_of_a_commit_that_landed_still_gets_it_after_a_takeover(session, storage):
    lease = Lease()
    session.take_commits(Control(lease, 0))
    landed = session.append_commit(expected_commit_number=0, commit=commit(1))
    lease.holder = 1
    with closing(storage.open("math")) as other:
        other.take_commits(Control(lease, 1))
        assert session.append_commit(expected_commit_number=0, commit=commit(1)) == landed
        with pytest.raises(CommitWriterError, match="control-1"):
            session.append_commit(expected_commit_number=1, commit=commit(2))
        with pytest.raises(CommitWriterError, match="lost the control lease"):
            session.take_commits(Control(lease, 0))
        assert other.append_commit(expected_commit_number=1, commit=commit(2)) == commit(2)
