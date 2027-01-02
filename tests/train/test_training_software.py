"""The software that a training commit names."""

from __future__ import annotations

from importlib.metadata import PathDistribution
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.train.service import software
from reef.train.service.software import git_commit, source_digest, training_software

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


def test_the_software_names_this_python_and_the_source_of_reef() -> None:
    named = training_software()
    assert "python" in named["versions"]
    assert len(named["sources"]["reef"]) == 64
    assert source_digest([]) is None


def test_a_service_without_slime_does_not_look_for_its_packages(monkeypatch) -> None:
    looked_for = []
    monkeypatch.setattr(software, "distributions", list)
    monkeypatch.setattr(software, "package_locations", looked_for.append)
    assert training_software.__wrapped__()["sources"] == {}
    assert looked_for == []


@pytest.mark.parametrize(
    ("origin", "commit"),
    [
        (None, None),
        ('{"url": "file:///src", "dir_info": {"editable": true}}', None),
        ('{"url": "https://host/slime.git", "vcs_info": {"vcs": "git", "commit_id": "8a53b680"}}', "8a53b680"),
    ],
)
def test_the_commit_of_a_package_comes_from_its_install_record(tmp_path, origin, commit) -> None:
    if origin is not None:
        (tmp_path / "direct_url.json").write_text(origin)
    assert git_commit(PathDistribution(tmp_path)) == commit
