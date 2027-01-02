"""The software that a training commit names."""

from __future__ import annotations

from importlib.metadata import PathDistribution
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.training_jobs import SavedCheckpoint
from reef.train import local_jobs
from reef.train.software import git_commit, source_digest, training_software
from tests.support.job_queue import StepComponent

NAMES = st.sampled_from(["a.py", "b.py", "sub/a.py", "sub/b.py"])
TREES = st.dictionaries(NAMES, st.sampled_from([b"", b"x = 1\n", b"x = 2\n"]), min_size=1)


def write(root: Path, files: dict[str, bytes]) -> str:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return str(root)


@pytest.mark.property
@settings(deadline=None)
@given(TREES, TREES)
def test_two_sources_have_one_digest_exactly_when_their_files_are_the_same(left, right):
    with TemporaryDirectory() as first, TemporaryDirectory() as second:
        # Another file, such as compiled code, does not count.
        (Path(second) / "a.pyc").write_bytes(b"compiled")
        digests = source_digest([write(Path(first), left)]), source_digest([write(Path(second), right)])
    assert (digests[0] == digests[1]) == (left == right)


def test_the_first_directory_of_a_package_gives_the_module(tmp_path) -> None:
    patched = write(tmp_path / "patched", {"a.py": b"x = 2\n"})
    installed = write(tmp_path / "installed", {"a.py": b"x = 1\n", "b.py": b""})
    imported = write(tmp_path / "imported", {"a.py": b"x = 2\n", "b.py": b""})
    assert source_digest([patched, installed]) == source_digest([imported])
    assert source_digest([installed, patched]) == source_digest([installed])


def test_a_service_that_takes_a_job_over_keeps_the_software_of_its_checkpoints(tmp_path, monkeypatch) -> None:
    for step, version in enumerate(("1", "2"), start=1):
        monkeypatch.setattr(
            local_jobs, "training_software", lambda packages, version=version: {"versions": {"torch": version}}
        )
        service = StepComponent(tmp_path)
        service.save_checkpoint(tmp_path / "job", SavedCheckpoint(step, "start", "artifact", {"loss": 0.5}))
        service.close()
    assert [service.checkpoint_software("job", step) for step in (1, 2, 3)] == [
        {"versions": {"torch": "1"}},
        {"versions": {"torch": "2"}},
        None,
    ]


def test_the_software_names_this_python_and_the_source_of_reef() -> None:
    named = training_software(("reef", "no_such_package"))
    assert "python" in named["versions"]
    assert len(named["sources"]["reef"]) == 64
    assert named["sources"].keys() == {"reef"}
    assert source_digest([]) is None


def test_a_source_that_cannot_be_read_has_no_digest(tmp_path) -> None:
    write(tmp_path, {"a.py": b""})
    (tmp_path / "gone.py").symlink_to(tmp_path / "missing")
    assert source_digest([str(tmp_path)]) is None


@pytest.mark.parametrize(
    ("origin", "commit"),
    [
        (None, None),
        ('{"url": "file:///src", "dir_info": {"editable": true}}', None),
        ("{", None),
        ('{"url": "https://host/slime.git", "vcs_info": {"vcs": "git", "commit_id": "8a53b680"}}', "8a53b680"),
    ],
)
def test_the_commit_of_a_package_comes_from_its_install_record(tmp_path, origin, commit) -> None:
    if origin is not None:
        (tmp_path / "direct_url.json").write_text(origin)
    assert git_commit(PathDistribution(tmp_path)) == commit
