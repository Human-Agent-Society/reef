from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactPublicationError, ArtifactSourceError
from reef.artifact.backend import RepositoryBackend, RepositoryBackendContext
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.artifact.sources import parse_huggingface_source
from reef.core.snapshot import SnapshotRef
from tests.support.artifact_backend_plugin import TestArtifactBackend


def root_tree(directory: Path, text: str = "base") -> Artifact:
    """An unpublished root snapshot in ``directory`` that holds ``model.txt`` = ``text``."""
    directory.mkdir()
    (directory / "model.txt").write_text(text)
    return Artifact.local(directory)


@pytest.mark.integration
def test_registered_scenarios_isolate_publications_but_lose_registration_after_restart(tmp_path):
    directory = tmp_path / "repository"
    factory = InMemoryRepositoryBackend.factory(directory=directory)
    math, code = factory("math"), factory("code")
    assert math is not code and math.metadata() is None
    root = math.register(root_tree(tmp_path / "math-root"), metadata={"scenario": "math"})
    neighbor = code.register(root_tree(tmp_path / "code-root"), metadata={"scenario": "code"})
    assert root.revision != neighbor.revision and root.parent_revision is None
    assert math.register(root_tree(tmp_path / "late", "late"), metadata={}) == root
    assert math.metadata() == {"scenario": "math"}
    candidate = root_tree(tmp_path / "candidate", "trained")
    published = math.publish(candidate, expected_parent=root)
    with pytest.raises(ArtifactConflictError):
        math.publish(candidate, expected_parent=root)
    assert math.current() == math.resolve_snapshot(published.revision) == published
    assert published.parent_revision == root.revision
    assert (math.materialize(root).local_path / "model.txt").read_text() == "base"
    assert (math.materialize(published).local_path / "model.txt").read_text() == "trained"
    assert code.current() == neighbor
    # Files survive, but a new in-memory factory has no way to restore the registrations.
    reopened = InMemoryRepositoryBackend.factory(directory=directory)
    assert reopened.list_registrations() == () and reopened("math").metadata() is None
    with pytest.raises(ValueError, match="keeps nothing across a restart"):
        type(reopened).from_config({}, context=RepositoryBackendContext(work_dir=tmp_path, cache_dir=tmp_path))


@pytest.mark.property
def test_repository_factory_caches_registration_misses(monkeypatch) -> None:
    class RegistrationProbeFactory(TestArtifactBackend):
        def __init__(self) -> None:
            super().__init__()
            self.probes: list[str] = []

        def build_backend(self, scenario: str) -> RepositoryBackend:
            raise AssertionError(f"unexpected backend construction for {scenario}")

        def has_persisted_registration(self, scenario: str) -> bool:
            self.probes.append(scenario)
            return scenario in registered

    now = 0.0
    monkeypatch.setattr("reef.artifact.backend.monotonic", lambda: now)
    for ttl in (0, 1, 5):
        now = 0
        factory = RegistrationProbeFactory()
        factory._REGISTRATION_MISS_TTL_SECONDS = ttl
        registered: set[str] = set()
        for name in ("a", "b"):
            assert not factory.has_registration(name)
            assert not factory.has_registration(name)
        assert factory.probes == (["a", "b"] if ttl else ["a", "a", "b", "b"])

        registered.update(("a", "b"))
        now = ttl / 2
        assert factory.has_registration("a") == (ttl == 0)
        assert factory.has_registration("a", fresh=True)
        assert factory.has_registration("a")
        assert factory.has_registration("b") == (ttl == 0)
        now = ttl
        assert factory.has_registration("b")


class HeldBuilds(TestArtifactBackend):
    """Builds in-memory backends. A build of ``held`` waits for ``release``, as a clone waits for an upload that runs
    in the scenario's work directory; ``started`` is set once it waits. ``builds`` counts the builds by scenario."""

    def __init__(self, held: str) -> None:
        super().__init__()
        self.held = held
        self.started, self.release = threading.Event(), threading.Event()
        self.builds: Counter[str] = Counter()
        self.failures = 0
        self.archived: set[str] = set()

    def build_backend(self, scenario: str) -> RepositoryBackend:
        self.builds[scenario] += 1
        if scenario == self.held:
            self.started.set()
            assert self.release.wait(60)
        if self.failures:
            self.failures -= 1
            raise ArtifactSourceError("the repository does not answer")
        return InMemoryRepositoryBackend(scenario)

    def archive_persisted_registration(self, scenario: str) -> tuple[str, ...]:
        self.archived.add(scenario)
        return ()

    def has_archived_registration(self, scenario: str) -> bool:
        return scenario in self.archived


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(8) as threads:
        yield threads


@pytest.mark.integration
@pytest.mark.parametrize("outcome", ["success", "retry", "deleted"])
def test_concurrent_builds_do_not_block_neighbors_and_cache_only_a_live_success(pool, outcome):
    factory = HeldBuilds("held")
    waiting = pool.submit(factory, "held")
    try:
        assert factory.started.wait(10)
        other = pool.submit(factory, "other").result(10)
        assert pool.submit(factory, "other").result(10) is other
        assert not pool.submit(factory.has_registration, "other").result(10)
        assert pool.submit(factory.list_registrations).result(10) == ()
        assert set(pool.submit(factory.local_scenarios).result(10)) == {"held", "other"}
        if outcome == "deleted":
            assert pool.submit(factory.archive_registration, "held").result(10) == ()
            pool.submit(factory.forget_scenario, "held").result(10)
        else:
            factory.failures = int(outcome == "retry")
            followers = [pool.submit(factory, "held") for _ in range(3)]
        assert not waiting.done()
    finally:
        factory.release.set()
    if outcome == "retry":
        with pytest.raises(ArtifactSourceError):
            waiting.result(10)
    elif outcome == "deleted":
        stale = waiting.result(10)
        assert stale is not other and factory.local_scenarios() == ("other",)
        followers = [pool.submit(factory, "held") for _ in range(3)]
        assert followers[0].result(10) is not stale
    else:
        assert waiting.result(10) is factory("held")
    assert all(call.result(10) is factory("held") for call in followers)
    assert factory("other") is other
    assert factory.builds == {"held": 1 if outcome == "success" else 2, "other": 1}


class LocalState(HeldBuilds):
    """As ``HeldBuilds`` for the scenario ``demo``, with local state beside the store: each build makes it once its own
    event of ``releases`` is set, and a build whose number is in ``failing`` raises after that. ``state`` holds the
    numbers of the builds whose state is there. A removal waits for ``remove``."""

    def __init__(self) -> None:
        super().__init__("demo")
        self.starts = [threading.Event() for _ in range(3)]
        self.releases = [threading.Event() for _ in range(3)]
        self.failing: set[int] = set()
        self.state: set[int] = set()
        self.removing, self.remove = threading.Event(), threading.Event()
        self.remove.set()

    def build_backend(self, scenario: str) -> RepositoryBackend:
        number = self.builds[scenario]
        self.builds[scenario] += 1
        self.starts[number].set()
        assert self.releases[number].wait(60)
        self.state.add(number)
        if number in self.failing:
            raise ArtifactSourceError("the repository does not answer")
        return InMemoryRepositoryBackend(scenario)

    def forget_local_state(self, scenario: str) -> None:
        self.removing.set()
        assert self.remove.wait(60)
        self.state.clear()


@pytest.mark.integration
@pytest.mark.parametrize("fails", [False, True])
def test_stale_build_cleanup_blocks_all_reopeners_until_the_old_state_is_gone(
    pool: ThreadPoolExecutor, fails: bool, monkeypatch
) -> None:
    factory = LocalState()
    if fails:
        factory.failing.add(0)
    build = pool.submit(factory, "demo")
    assert factory.starts[0].wait(60)
    factory.archive_registration("demo")
    factory.forget_scenario("demo")
    factory.removing.clear()
    factory.remove.clear()
    factory.releases[0].set()
    # The build made its state after the delete, and removes it. A call that comes now waits for the removal.
    assert factory.removing.wait(60) and factory.state == {0}
    build_ended = factory._builds["demo"].ended
    wait = build_ended.wait
    reached = threading.Barrier(5)

    def observe_wait(timeout=None):
        reached.wait(timeout=30)
        return wait(timeout)

    monkeypatch.setattr(build_ended, "wait", observe_wait)
    later = pool.submit(factory, "demo")
    followers = [pool.submit(factory, "demo") for _ in range(3)]
    factory.releases[1].set()
    try:
        reached.wait(timeout=30)
        assert not factory.starts[1].is_set()
        assert not any(call.done() for call in followers)
    finally:
        factory.remove.set()
    if fails:
        with pytest.raises(ArtifactSourceError):
            build.result(60)
    else:
        assert build.result(60) is not later.result(60)
    assert later.result(60) is factory("demo") and factory.state == {1}
    assert all(call.result(10) is later.result() for call in followers)
    assert factory.builds["demo"] == 2
    factory.forget_scenario("demo")
    assert not factory.state


@pytest.mark.integration
@pytest.mark.parametrize("cleanup_first", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cleanup_owns_a_deleted_scenarios_local_state_until_it_fails_or_is_forgotten(
    pool, cleanup_first, cleanup_fails
):
    factory = LocalState()
    if cleanup_fails:
        factory.failing.add(1)
    build = pool.submit(factory, "demo")
    assert factory.starts[0].wait(10)
    factory.archive_registration("demo")
    cleanup = pool.submit(factory.open_deleted, "demo")
    assert factory.starts[1].wait(10)
    factory.forget_scenario("demo")
    for index in (1, 0) if cleanup_first else (0, 1):
        factory.releases[index].set()
        if index == 1 and cleanup_fails:
            with pytest.raises(ArtifactSourceError):
                cleanup.result(10)
        else:
            (build, cleanup)[index].result(10)
        if (index == 1) == cleanup_first:
            assert factory.state == (set() if cleanup_first and cleanup_fails else {index})
    if not cleanup_fails:
        assert factory.state == {0, 1} and factory("demo") is cleanup.result() is not build.result()
        factory.forget_scenario("demo")
    assert not factory.state and factory.local_scenarios() == ()
    factory.releases[2].set()
    assert factory.open_deleted("demo") is not build.result()
    assert factory.state == {2}


@pytest.mark.integration
@pytest.mark.parametrize("fails", [True, False])
def test_registration_listing_discards_stale_answers_then_tracks_a_new_registration(
    pool: ThreadPoolExecutor, fails: bool
) -> None:
    started, release = threading.Event(), threading.Event()

    class SlowMetadata(InMemoryRepositoryBackend):
        """Reads its metadata only once an operation in its work directory ended."""

        def metadata(self) -> Mapping[str, object] | None:
            started.set()
            assert release.wait(60)
            if fails:
                raise ArtifactPublicationError("the clone is gone")
            return {}

    class Backends(TestArtifactBackend):
        def build_backend(self, scenario: str) -> RepositoryBackend:
            return SlowMetadata(scenario) if scenario == "slow" else InMemoryRepositoryBackend(scenario)

    factory = Backends()
    old = factory("slow")
    listed = pool.submit(factory.list_registrations)
    try:
        assert started.wait(60)
        other = pool.submit(factory, "other").result(60)
        assert other is factory("other")
        # The scenario is deleted during its read, so its work directory goes under the read.
        assert pool.submit(factory.archive_registration, "slow").result(60) == ()
        replacement = pool.submit(factory, "slow").result(10)
        assert replacement is not old and not listed.done()
    finally:
        release.set()
    assert listed.result(60) == ()
    assert factory("other") is other
    # The answer of a scenario that exists counts, and its error is raised.
    assert factory("slow") is replacement
    if fails:
        with pytest.raises(ArtifactPublicationError, match="the clone is gone"):
            factory.list_registrations()
    else:
        assert factory.list_registrations() == ("slow",)
    factory.archive_registration("slow")
    assert factory.list_registrations() == () and factory("other") is other


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.lists(st.text("abé123\n", max_size=24), min_size=2, max_size=6))
@example(["v1", "v2", "trained"])
def test_local_versions_remain_addressable_through_activation_and_publication(versions):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        backend = InMemoryRepositoryBackend("skills", directory=root / "repository")
        checkpoint = backend.register(root_tree(root / "root"), metadata={})
        repository = Repository(
            backend,
            checkpoint,
            current_artifact=checkpoint,
            checkpoint_artifact=checkpoint,
            local_dir=root / "serving",
        )
        assert repository.start_artifact == checkpoint
        candidate = root / "candidate"
        candidate.mkdir()
        staged = []
        active = checkpoint
        for index, text in enumerate(versions, 1):
            (candidate / "SKILL.md").write_text(text)
            version = repository.stage(index, Artifact.local(candidate, metadata={"loss": "sft"}), parent=checkpoint)
            assert version.ref.local
            repository.activate(version.ref, expected=active)
            active = version.ref
            with pytest.raises(ArtifactConflictError):
                repository.activate(checkpoint, expected=checkpoint)
            assert repository.current_artifact == active
            assert repository.checkpoint_artifact == backend.current() == checkpoint
            staged.append(version)
        (candidate / "SKILL.md").write_text("mutated")

        def contents(ref):
            return (Artifact(ref, repository).materialize().local_path / "SKILL.md").read_text()

        assert [contents(v.ref) for v in staged] == versions
        published = repository.publish(staged.pop(), expected_parent=checkpoint, metadata={"loss": "sft"})
        assert published.parent_revision == checkpoint.revision
        assert repository.current_artifact == repository.checkpoint_artifact == published
        assert contents(published) == versions[-1]
        assert [contents(v.ref) for v in staged] == versions[:-1]
        for version in staged:
            repository.discard(version)
        assert not any(repository.local_root.iterdir())


@pytest.mark.integration
def test_head_cache_recovers_after_an_outage_and_follows_the_winner_after_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = InMemoryRepositoryBackend("math", directory=tmp_path / "repository")
    root = backend.register(root_tree(tmp_path / "root"), metadata={})
    repository = Repository(
        backend, root, current_artifact=root, checkpoint_artifact=root, local_dir=tmp_path / "serving"
    )
    reads: list[SnapshotRef] = []
    read_head = InMemoryRepositoryBackend.current

    def _current(self: InMemoryRepositoryBackend) -> SnapshotRef:
        reads.append(read_head(self))
        return reads[-1]

    monkeypatch.setattr(InMemoryRepositoryBackend, "current", _current)
    trained = root_tree(tmp_path / "trained", "trained")

    def publish(parent: SnapshotRef, *, advance_heads: bool = True) -> SnapshotRef:
        return repository.publish(
            repository.stage(1, trained, parent=parent), expected_parent=parent, advance_heads=advance_heads
        )

    repository.synchronize_checkpoint()
    assert reads == [root]
    first = publish(root)
    publish(first, advance_heads=False)
    reads.clear()
    repository.synchronize_checkpoint()
    assert reads == []
    repository.synchronize_checkpoint(read_head=True)
    assert reads == [first]

    def _unavailable(self: InMemoryRepositoryBackend) -> SnapshotRef:
        raise ArtifactPublicationError("storage unavailable")

    # A failed read leaves the head unknown, so the next synchronization reads it.
    with monkeypatch.context() as patch:
        patch.setattr(InMemoryRepositoryBackend, "current", _unavailable)
        with pytest.raises(ArtifactPublicationError):
            repository.synchronize_checkpoint(read_head=True)
    reads.clear()
    repository.synchronize_checkpoint()
    assert reads == [first]
    # A follower learns of a commit whose snapshot another process published beside the chain: the head moves to it.
    second = backend.publish(trained, expected_parent=first, advance_head=False)
    repository.follow_commit(second, activates=True, trained_artifact=True)
    repository.synchronize_checkpoint()
    assert read_head(backend) == second
    # Another writer moved the head: the publication fails, and the next synchronization finds the conflict.
    foreign = backend.publish(trained, expected_parent=second)
    with pytest.raises(ArtifactConflictError):
        publish(second)
    with pytest.raises(ArtifactConflictError):
        repository.synchronize_checkpoint()
    assert read_head(backend) == foreign

    repository.follow_commit(foreign, activates=False, trained_artifact=True)
    reads.clear()
    repository.synchronize_checkpoint()
    repository.synchronize_checkpoint()
    assert reads == [foreign]
    assert repository.current_artifact == second and repository.checkpoint_artifact == foreign
    assert publish(foreign).parent_revision == foreign.revision


@pytest.mark.property
@pytest.mark.parametrize(("value", "message"), [("hf://model", "org/model syntax"), ("hf://org/model@", "non-empty")])
def test_parse_huggingface_source_refuses_another_form(value, message) -> None:
    for source in (value, value.removeprefix("hf://"), " " + value + " "):
        with pytest.raises(ValueError, match=message):
            parse_huggingface_source(source)


# Fixes: d53154c17, 63e0dbcaf
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 4), st.booleans(), st.booleans())
def test_deleting_a_stalled_build_never_blocks_or_invalidates_other_scenarios(count, fail, delete):
    factory = LocalState()
    original = factory.build_backend

    def build_backend(scenario):
        if scenario == "demo":
            return original(scenario)
        return InMemoryRepositoryBackend(scenario)

    with pytest.MonkeyPatch.context() as mp, ThreadPoolExecutor(3) as pool:
        mp.setattr(factory, "build_backend", build_backend)
        if fail:
            factory.failing.add(0)
        waiting = pool.submit(factory, "demo")
        try:
            assert factory.starts[0].wait(10)
            others = {f"other-{i}": pool.submit(factory, f"other-{i}").result(10) for i in range(count)}
            if delete:
                factory.archive_registration("demo")
                factory.forget_scenario("demo")
            assert not waiting.done()
        finally:
            factory.releases[0].set()
        if fail:
            with pytest.raises(ArtifactSourceError):
                waiting.result(10)
        else:
            waiting.result(10)
        if delete:
            assert factory.state == set() and "demo" not in factory.local_scenarios()
        assert all(factory(name) is repo for name, repo in others.items())
