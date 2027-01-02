"""Reclamation after a scenario is deleted, including files recreated by a late writer."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import given, settings
from hypothesis import strategies as st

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
