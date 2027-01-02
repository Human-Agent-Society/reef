"""Replaces of a task's files under the digest that the writer read (RFC #1557), with a counterexample search."""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from reef.storage.data.item_kinds import TaskFilesReference, task_partition
from reef.storage.data.items import ItemDigestConflictError, ItemNotFoundError, NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore

USED = {"kind": "task", "scenarios": {"coding": "train"}}


def task_files(root: Path, version: str, name: str = "fix-bug") -> Path:
    directory = root / version / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "instruction.md").write_text(f"{version}\n")
    return directory


def uses(store: DataStore) -> list[tuple[int, str]]:
    return [(use.sequence, use.item.digest) for use in store.uses.page("acme", "coding", kinds=("task",))]


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def store(request, tmp_path):
    with closing(LocalTaskFileStore(tmp_path / "task-files")) as files:
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            opened: DataStore = PostgresDataStore(url, files, schema=schema)
        else:
            opened = SQLiteDataStore(None if request.param == "sqlite-memory" else tmp_path / "data", files)
        with closing(opened):
            yield opened


def test_a_delayed_repeat_of_the_first_writer_leaves_the_second_writers_files(store, tmp_path):
    a, b, c = (task_files(tmp_path, version) for version in "abc")
    (item,) = store.create("acme", [NewItem("fix-bug", a, USED)])
    written = store.replace_task("acme", "fix-bug", b, expected_digest=item.digest)
    current = store.replace_task("acme", "fix-bug", c, expected_digest=written.digest)
    before = uses(store)
    with pytest.raises(ItemDigestConflictError) as refused:
        store.replace_task("acme", "fix-bug", b, expected_digest=item.digest)
    assert (refused.value.status, refused.value.code, refused.value.retryable) == (412, "precondition_failed", False)
    # The condition holds also when the new files are the current ones.
    with pytest.raises(ItemDigestConflictError):
        store.replace_task("acme", "fix-bug", c, expected_digest=item.digest)
    assert store.read("acme", "fix-bug").digest == current.digest and uses(store) == before


def test_a_condition_on_an_absent_item_fails_and_without_one_the_item_is_unknown(store, tmp_path):
    files = task_files(tmp_path, "a")
    with pytest.raises(ItemDigestConflictError):
        store.replace_task("acme", "fix-bug", files, expected_digest="0" * 64)
    with pytest.raises(ItemNotFoundError):
        store.replace_task("acme", "fix-bug", files)


def test_a_refused_replace_copies_no_files(store, tmp_path):
    store.create("acme", [NewItem("fix-bug", task_files(tmp_path, "a"), USED)])
    with pytest.raises(ItemDigestConflictError):
        store.replace_task("acme", "fix-bug", task_files(tmp_path, "b"), expected_digest="0" * 64)
    (kept,) = (tmp_path / "task-files").rglob("instruction.md")
    assert kept.read_text() == "a\n"


def test_of_concurrent_writers_that_read_one_version_exactly_one_writes(store, tmp_path):
    (item,) = store.create("acme", [NewItem("fix-bug", task_files(tmp_path, "start"), USED)])
    digest = item.digest
    for round_number in range(4):
        versions = [task_files(tmp_path, f"{round_number}-{writer}") for writer in range(4)]
        barrier = Barrier(len(versions))

        def write(files: Path, expected: str = digest, start: Barrier = barrier) -> str | None:
            start.wait()
            try:
                return store.replace_task("acme", "fix-bug", files, expected_digest=expected).digest
            except ItemDigestConflictError:
                return None

        with ThreadPoolExecutor(len(versions)) as pool:
            written = [result for result in pool.map(write, versions) if result is not None]
        assert len(written) == 1
        digest = store.read("acme", "fix-bug").digest
        assert written == [digest]


VERSIONS = st.sampled_from("abc")
WRITERS = st.sampled_from((0, 1))


@pytest.mark.property
class ConditionalReplaces(RuleBasedStateMachine):
    """Two writers read, replace and repeat in any order, and the item can be deleted, restored and created again.

    The model is the current version. A conditional replace writes exactly when the writer's digest is the current
    one, and a refused one changes neither the files nor the use sequences."""

    def __init__(self) -> None:
        super().__init__()
        self.directory = tempfile.TemporaryDirectory(prefix="reef-task-replaces-")
        root = Path(self.directory.name)
        self.files = LocalTaskFileStore(root / "files")
        self.store = SQLiteDataStore(None, self.files)
        self.versions = {
            version: self.files.write(task_partition("acme"), task_files(root, version)) for version in "abc"
        }
        self.current: str | None = None
        self.deleted: str | None = None
        self.read: dict[int, str] = {}

    @initialize(version=VERSIONS)
    def create(self, version: str) -> None:
        self.store.create("acme", [NewItem("fix-bug", TaskFilesReference(self.versions[version]), USED)])
        self.current = version

    @rule(writer=WRITERS)
    def read_item(self, writer: int) -> None:
        item = self.store.read("acme", "fix-bug")
        if item is not None:
            self.read[writer] = item.digest

    @rule(writer=WRITERS, version=VERSIONS)
    def replace(self, writer: int, version: str) -> None:
        """The writer keeps its digest, as after a lost reply, so the same replace can come again at any time."""
        expected = self.read.get(writer, "0" * 64)
        before = uses(self.store)
        files = TaskFilesReference(self.versions[version])
        if self.current is None or self.versions[self.current] != expected:
            with pytest.raises(ItemDigestConflictError):
                self.store.replace_task("acme", "fix-bug", files, expected_digest=expected)
            assert uses(self.store) == before
            return
        changed = version != self.current
        assert self.store.replace_task("acme", "fix-bug", files, expected_digest=expected).digest == files.digest
        assert (uses(self.store) != before) == changed
        self.current = version

    @rule(version=VERSIONS)
    def replace_without_a_condition(self, version: str) -> None:
        files = TaskFilesReference(self.versions[version])
        if self.current is None:
            with pytest.raises(ItemNotFoundError):
                self.store.replace_task("acme", "fix-bug", files)
            return
        self.store.replace_task("acme", "fix-bug", files)
        self.current = version

    @rule()
    def delete(self) -> None:
        if self.store.delete("acme", "fix-bug"):
            self.current, self.deleted = None, self.current

    @rule(version=VERSIONS)
    def create_again(self, version: str) -> None:
        if self.current is None:
            self.create(version)

    @rule()
    def restore(self) -> None:
        if self.current is None and self.deleted is not None:
            self.store.deleted_items.restore("acme", ["fix-bug"])
            self.current, self.deleted = self.deleted, None

    @invariant()
    def the_item_has_the_models_version(self) -> None:
        item = self.store.read("acme", "fix-bug")
        assert (None if item is None else item.digest) == (
            None if self.current is None else self.versions[self.current]
        )

    def teardown(self) -> None:
        self.store.close()
        self.files.close()
        self.directory.cleanup()


ConditionalReplaces.TestCase.settings = settings(max_examples=60, stateful_step_count=25, deadline=None)
TestConditionalReplaces = ConditionalReplaces.TestCase
