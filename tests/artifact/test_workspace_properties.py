"""Reclamation after a scenario is deleted, including files recreated by a late writer, and checkouts of named files, and
file names with whitespace."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.files import DirectoryFiles
from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.artifact.git_lfs_refs import encoded_scenario


# Fixes: e44e7f6f4
@settings(max_examples=20, deadline=None)
@given(st.lists(st.sampled_from(["first", "second", "third"]), min_size=1, max_size=8))
def test_repeated_local_cleanup_reclaims_only_the_deleted_scenarios_clone(sequence):
    with TemporaryDirectory() as temporary:
        path = Path(temporary)
        backend = GitLFSArtifactBackend(
            GitLFSRepositoryBackend, path / "origin", work_dir=path / "work", cache_dir=path / "cache"
        )
        for name in ("first", "second", "third"):
            clone = path / "work" / encoded_scenario(name) / "repository"
            clone.mkdir(parents=True)
            (clone / "owned").write_text(name)
        remaining = {"first", "second", "third"}
        for name in sequence:
            target = path / "work" / encoded_scenario(name)
            (target / "repository" / ".git" / "lfs").mkdir(parents=True, exist_ok=True)
            backend.forget_local_state(name)
            remaining.discard(name)
            assert not target.exists()
            assert set(backend.persisted_local_scenarios()) == remaining
            for other in remaining:
                assert (path / "work" / encoded_scenario(other) / "repository" / "owned").read_text() == other


@settings(max_examples=15, deadline=None)
@given(
    st.sets(st.text("ab\n\r\\?*[ ", max_size=3).map("x{}.bin".format), min_size=1, max_size=6).flatmap(
        lambda names: st.tuples(st.just(names), st.sets(st.sampled_from(sorted(names)), min_size=1))
    )
)
@example(({"x\n.bin", "xa.bin"}, {"x\n.bin"}))
def test_a_checkout_of_named_files_holds_those_files_alone(names_and_named):
    names, named = names_and_named
    with TemporaryDirectory() as temporary:
        path = Path(temporary)
        (path / "root").mkdir()
        for name in names:
            (path / "root" / name).write_bytes(f"bytes of {name}".encode())
        writer, reader = (
            GitLFSRepositoryBackend("s", path / "origin", work_dir=base / "work", cache_dir=base / "cache")
            for base in (path / "writer", path / "reader")
        )
        ref = writer.register(Artifact.local(path / "root"), metadata={})
        read = reader.materialize_component_files(ref, None, tuple(sorted(named)))
        assert read.local_path is not None
        files = DirectoryFiles(read.local_path)
        assert {name: files.read_bytes(name) for name in files.paths()} == {
            name: f"bytes of {name}".encode() for name in named
        }


@settings(max_examples=15, deadline=None)
@given(st.sets(st.text("a \t\n\u00a0", min_size=1, max_size=3), min_size=1, max_size=5), st.booleans())
@example({" "}, False)
@example({" a", "a"}, True)
def test_a_snapshot_holds_each_file_under_its_own_name_whatever_whitespace_it_has(names, in_lfs):
    with TemporaryDirectory() as temporary:
        path = Path(temporary)
        (path / "root").mkdir()
        contents = {name: f"bytes of {name}".encode() for name in names}
        contents[".gitattributes"] = b"* filter=lfs\n.gitattributes -filter\n" if in_lfs else b""
        for name, content in contents.items():
            (path / "root" / name).write_bytes(content)
        backend = GitLFSRepositoryBackend("s", path / "origin", work_dir=path / "work", cache_dir=path / "cache")
        read = backend.materialize(backend.register(Artifact.local(path / "root"), metadata={}))
        assert read.local_path is not None
        files = DirectoryFiles(read.local_path)
        assert {name: files.read_bytes(name) for name in names} == {name: contents[name] for name in names}
        stored = list((path / "origin" / "lfs" / "objects").glob("??/??/*"))
        assert len(stored) == (len(names) if in_lfs else 0)
