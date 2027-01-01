from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.artifact_backend_plugin import TestArtifactBackend

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactPublicationError, ArtifactSourceError
from reef.artifact.backend import RepositoryBackend, RepositoryBackendContext
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.artifact.sources import parse_huggingface_source
from reef.core.snapshot import SnapshotRef


def root_tree(directory: Path, text: str = "base") -> Artifact:
    """An unpublished root snapshot in ``directory`` that holds ``model.txt`` = ``text``."""
    directory.mkdir()
    (directory / "model.txt").write_text(text)
    return Artifact.local(directory)


@pytest.mark.integration
def test_in_memory_repository_registers_materializes_and_publishes(tmp_path: Path) -> None:
    backend_factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    math_backend = backend_factory("math")
    code_backend = backend_factory("code")
    assert math_backend.metadata() is None

    math = math_backend.register(root_tree(tmp_path / "math-root"), metadata={"scenario": "math"})
    code = code_backend.register(root_tree(tmp_path / "code-root"), metadata={"scenario": "code"})

    # Two scenarios get distinct roots, each a snapshot with no parent and the root's content id.
    assert math.revision != code.revision
    assert math.parent_revision is None
    assert math_backend.metadata() == {"scenario": "math"}
    # A second registration stores nothing and gets the winner's head.
    assert math_backend.register(root_tree(tmp_path / "late-root", "late"), metadata={}) == math
    assert math_backend.materialize(math).local_path.joinpath("model.txt").read_text() == "base"

    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    (candidate_dir / "model.txt").write_text("trained")
    published = math_backend.publish(
        Artifact.local(candidate_dir, metadata={"loss": "sft"}),
        expected_parent=math,
    )

    assert published.parent_revision == math.revision
    assert math_backend.current() == published
    assert math_backend.resolve_snapshot(published.revision) == published
    assert math_backend.materialize(published).local_path.joinpath("model.txt").read_text() == "trained"
    # Each scenario keeps its own head; math's publish does not leak into code.
    assert code_backend.current() == code

    with pytest.raises(ArtifactConflictError):
        math_backend.publish(
            Artifact.local(candidate_dir),
            expected_parent=math,
        )

    assert math_backend is not code_backend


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
def test_a_build_of_one_scenario_holds_up_no_call_for_another(pool: ThreadPoolExecutor) -> None:
    factory = HeldBuilds("held")
    waiting = pool.submit(factory, "held")
    try:
        assert factory.started.wait(60)
        other = pool.submit(factory, "other").result(60)
        assert pool.submit(factory, "other").result(60) is other
        assert pool.submit(factory.has_registration, "other").result(60) is False
        assert pool.submit(factory.list_registrations).result(60) == ()
        assert set(pool.submit(factory.local_scenarios).result(60)) == {"held", "other"}
        # A delete, of the scenario itself too, does not wait for the build.
        assert pool.submit(factory.archive_registration, "held").result(60) == ()
        pool.submit(factory.forget_scenario, "held").result(60)
        assert not waiting.done()
    finally:
        factory.release.set()
    # The call that waited gets its backend, and the factory keeps none of the deleted scenario.
    assert waiting.result(60) is not other
    assert factory.local_scenarios() == ("other",)


@pytest.mark.integration
def test_calls_at_once_for_one_scenario_share_one_build(pool: ThreadPoolExecutor) -> None:
    factory = HeldBuilds("held")
    calls = [pool.submit(factory, "held")]
    assert factory.started.wait(60)
    calls += [pool.submit(factory, "held") for _ in range(3)]
    factory.release.set()
    assert len({id(call.result(60)) for call in calls}) == 1
    assert factory("held") is calls[0].result() and factory.builds["held"] == 1


@pytest.mark.integration
def test_a_build_that_fails_leaves_the_next_call_to_build_again(pool: ThreadPoolExecutor) -> None:
    factory = HeldBuilds("held")
    factory.failures = 1
    first = pool.submit(factory, "held")
    assert factory.started.wait(60)
    second = pool.submit(factory, "held")
    factory.release.set()
    with pytest.raises(ArtifactSourceError):
        first.result(60)
    assert second.result(60) is factory("held") and factory.builds["held"] == 2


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
def test_a_build_that_a_delete_did_not_wait_for_removes_its_local_state(pool: ThreadPoolExecutor, fails: bool) -> None:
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
    later = pool.submit(factory, "demo")
    factory.releases[1].set()
    assert not factory.starts[1].wait(0.1)
    factory.remove.set()
    if fails:
        with pytest.raises(ArtifactSourceError):
            build.result(60)
    else:
        assert build.result(60) is not later.result(60)
    assert later.result(60) is factory("demo") and factory.state == {1}


@pytest.mark.integration
@pytest.mark.parametrize("first", ["the build", "the cleanup"])
def test_a_build_leaves_the_local_state_of_the_cleanup_that_opened_the_deleted_scenario(
    pool: ThreadPoolExecutor, first: str
) -> None:
    factory = LocalState()
    build = pool.submit(factory, "demo")
    assert factory.starts[0].wait(60)
    factory.archive_registration("demo")
    cleanup = pool.submit(factory.open_deleted, "demo")
    assert factory.starts[1].wait(60)
    # Another service of the process learns of the delete while the cleanup opens the scenario.
    factory.forget_scenario("demo")
    ends = [(0, build), (1, cleanup)]
    for number, call in ends if first == "the build" else reversed(ends):
        factory.releases[number].set()
        call.result(60)
    assert factory.state == {0, 1} and factory("demo") is cleanup.result() is not build.result()
    factory.forget_scenario("demo")
    assert factory.state == set() and factory.local_scenarios() == ()


@pytest.mark.integration
def test_a_build_that_fails_for_the_cleanup_leaves_no_local_state(pool: ThreadPoolExecutor) -> None:
    factory = LocalState()
    factory.failing.add(1)
    build = pool.submit(factory, "demo")
    assert factory.starts[0].wait(60)
    factory.archive_registration("demo")
    cleanup = pool.submit(factory.open_deleted, "demo")
    assert factory.starts[1].wait(60)
    factory.releases[0].set()
    build.result(60)
    assert factory.state == {0}
    factory.releases[1].set()
    with pytest.raises(ArtifactSourceError):
        cleanup.result(60)
    assert factory.state == set() and factory.local_scenarios() == ()


@pytest.mark.integration
@pytest.mark.parametrize("fails", [True, False])
def test_a_list_of_the_registrations_holds_up_no_call_for_a_scenario(pool: ThreadPoolExecutor, fails: bool) -> None:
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
    factory("slow")
    listed = pool.submit(factory.list_registrations)
    try:
        assert started.wait(60)
        assert pool.submit(factory, "other").result(60) is factory("other")
        # The scenario is deleted during its read, so its work directory goes under the read.
        assert pool.submit(factory.archive_registration, "slow").result(60) == ()
        assert not listed.done()
    finally:
        release.set()
    assert listed.result(60) == ()
    # The answer of a scenario that exists counts, and its error is raised.
    factory("slow")
    if fails:
        with pytest.raises(ArtifactPublicationError, match="the clone is gone"):
            factory.list_registrations()
    else:
        assert factory.list_registrations() == ("slow",)


@pytest.mark.integration
def test_artifact_stages_serving_versions_and_publishes_checkpoints(tmp_path: Path) -> None:
    backend = InMemoryRepositoryBackend("math", directory=tmp_path / "repository")
    checkpoint = backend.register(root_tree(tmp_path / "root"), metadata={})
    repository = Repository(
        backend,
        checkpoint,
        current_artifact=checkpoint,
        checkpoint_artifact=checkpoint,
        local_dir=tmp_path / "serving",
    )

    assert repository.start_artifact == checkpoint

    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    (candidate_dir / "model.txt").write_text("trained")
    staged = repository.stage(
        1,
        Artifact.local(candidate_dir, metadata={"loss": "sft"}),
        parent=checkpoint,
    )
    (candidate_dir / "model.txt").write_text("mutated")

    assert staged.ref.local
    lazy = Artifact(staged.ref, repository)
    assert lazy.materialize().local_path.joinpath("model.txt").read_text() == "trained"

    published = repository.publish(
        staged,
        expected_parent=checkpoint,
        metadata={"loss": "sft"},
    )

    assert repository.current_artifact == repository.checkpoint_artifact == published
    assert published.parent_revision == checkpoint.revision
    assert repository.materialize(published).local_path.joinpath("model.txt").read_text() == "trained"
    assert not any(repository.local_root.iterdir())


@pytest.mark.integration
def test_the_backend_head_is_read_again_only_when_another_process_or_a_failure_can_have_moved_it(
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


@pytest.mark.integration
def test_repository_keeps_older_local_versions_addressable(tmp_path: Path) -> None:
    backend = InMemoryRepositoryBackend("skills", directory=tmp_path / "repository")
    checkpoint = backend.register(root_tree(tmp_path / "root"), metadata={})
    repository = Repository(
        backend,
        checkpoint,
        current_artifact=checkpoint,
        checkpoint_artifact=checkpoint,
        local_dir=tmp_path / "serving",
    )
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "SKILL.md").write_text("v1")

    first = repository.stage(1, Artifact.local(candidate), parent=checkpoint)
    repository.activate(first.ref, expected=checkpoint)
    (candidate / "SKILL.md").write_text("v2")
    second = repository.stage(2, Artifact.local(candidate), parent=checkpoint)
    repository.activate(second.ref, expected=first.ref)

    first_path = repository.materialize(first.ref).local_path
    assert first_path.joinpath("SKILL.md").read_text() == "v1"
    assert repository.materialize(second.ref).local_path.joinpath("SKILL.md").read_text() == "v2"


@pytest.mark.property
@pytest.mark.parametrize(("value", "message"), [("hf://model", "org/model syntax"), ("hf://org/model@", "non-empty")])
def test_parse_huggingface_source_refuses_another_form(value, message) -> None:
    for source in (value, value.removeprefix("hf://"), " " + value + " "):
        with pytest.raises(ValueError, match=message):
            parse_huggingface_source(source)


@pytest.mark.acceptance
def test_no_deployment_can_name_the_in_memory_artifact_backend(tmp_path) -> None:
    """A restart loses the registrations of the in-memory store, so ``storage.artifact_backend`` cannot name it."""
    backend_class = type(InMemoryRepositoryBackend.factory())
    with pytest.raises(ValueError, match="keeps nothing across a restart"):
        backend_class.from_config({}, context=RepositoryBackendContext(work_dir=tmp_path, cache_dir=tmp_path))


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
