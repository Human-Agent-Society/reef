"""Exercise the incremental policy on real histories, including rebases and split commits."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification import fixes
from verification.history import git

FIRST = "@given(st.integers())\ndef test_first(n):\n    assert parse(encode(n)) == n\n"
SECOND = FIRST.replace("test_first", "test_second").replace("parse", "decode")
FILE = Path("tests/feature/test_contract.py")


@pytest.fixture
def commit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git("init", "-q", "-b", "main")
    git("config", "user.name", "Regression tests")
    git("config", "user.email", "test@example.org")
    FILE.parent.mkdir(parents=True)

    def write(subject, source=FIRST):
        FILE.write_text(source)
        git("add", "tests")
        git("commit", "--allow-empty", "-qm", subject)
        return fixes.revision("HEAD")

    write("initial", "")
    return write


@given(
    st.sampled_from(["fix", "fixes", "Bugfix", "BUG", "hotfix", "Fix"]),
    st.from_regex(r"[a-z][a-z0-9_-]{0,16}", fullmatch=True),
    st.sampled_from(["!", ""]),
)
def test_conventional_titles_always_identify_fixes(prefix, scope, breaking):
    assert fixes.declares_fix(f"{prefix}({scope}){breaking}: correct the result")
    assert not fixes.declares_fix(f"test({scope}){breaking}: broaden the domain")


@pytest.mark.parametrize("signal", [{"title": "fix: parsing"}, {"body": "Fixes #12"}, {"labels": [{"name": "bug"}]}])
def test_pr_signals_require_a_property_even_for_unmarked_commits(commit, signal):
    base = fixes.revision("HEAD")
    head = commit("refactor: parsing", "")
    pr = {"base": {"sha": base}, "head": {"sha": head}, "title": "", "body": None, "labels": [], **signal}
    assert not fixes.required(base, head)
    with pytest.raises(ValueError, match="pull request"):
        fixes.required(*fixes.event_range({"pull_request": pr}))


@pytest.mark.parametrize(
    "placeholder",
    [
        "",
        "def test_one(): assert parse('7') == 7",
        "pass",
        "if False: assert n",
        "assert True",
        "assert 1 == 1",
        "assert n == n",
        "return; assert n",
    ],
)
def test_unchanged_renamed_and_placeholder_tests_cannot_cover_a_fix(commit, placeholder):
    base = commit("test: establish property")
    moved = FIRST.replace("test_first", "test_renamed")
    extra = SECOND.replace("assert decode(encode(n)) == n", placeholder or "pass")
    head = commit("fix!: repair parsing", moved + extra)
    with pytest.raises(ValueError, match="distinct new"):
        fixes.required(*fixes.event_range({"before": base, "after": head}))


def test_split_fix_uses_the_pr_merge_base_and_must_survive_at_the_tip(commit):
    base = fixes.revision("HEAD")
    git("checkout", "-qb", "feature")
    commit("fix: change implementation", "")
    head = commit("test: document the counterexample")
    removed = commit("chore: remove tests", "")
    git("checkout", "-q", "main")
    advanced = commit("test: independent update", FIRST)
    assert fixes.required(advanced, head) == {f"{FILE}::test_first"}
    with pytest.raises(ValueError, match="distinct new"):
        fixes.required(base, removed)


def test_each_fix_needs_its_own_surviving_property(commit):
    base = fixes.revision("HEAD")
    commit("fix: first")
    both = commit("fix: second", FIRST + SECOND)
    assert fixes.required(base, both) == {f"{FILE}::test_first", f"{FILE}::test_second"}
    missing = commit("fix: third", FIRST + SECOND)
    with pytest.raises(ValueError, match=missing):
        fixes.required(base, missing)


def test_dispatch_observes_the_entire_requested_range_and_unknown_history_fails_closed(commit):
    base = fixes.revision("HEAD")
    commit("correct the output\n\nFixes #71", "")
    commit("docs: describe output", "")
    with pytest.raises(ValueError, match="distinct new"):
        fixes.required(*fixes.event_range({"inputs": {"fix_base": base}}))
    with pytest.raises(subprocess.CalledProcessError):
        fixes.required("0" * 40, "HEAD")


@pytest.mark.parametrize("complete", [False, True])
def test_a_squash_with_two_fix_bullets_needs_two_distinct_properties(commit, complete):
    base = fixes.revision("HEAD")
    head = commit(
        "release: update parsers\n\n* fix: first\n* fix(types): second", FIRST + (SECOND if complete else "")
    )
    if complete:
        assert len(fixes.required(base, head)) == 2
    else:
        with pytest.raises(ValueError, match="2 distinct new"):
            fixes.required(base, head)


@settings(max_examples=5, deadline=None)
@given(
    source_dir=st.sampled_from(["feature", "other", "nested/area"]),
    target_dir=st.sampled_from(["copied", "other", "deep/sub"]),
    renamed=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12),
)
@example(source_dir="feature", target_dir="copied", renamed="clone")
def test_copying_a_property_from_an_unchanged_file_cannot_cover_a_fix(source_dir, target_dir, renamed):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.chdir(directory)
        git("init", "-q", "-b", "main")
        git("config", "user.name", "Regression tests")
        git("config", "user.email", "test@example.org")
        original = Path("tests") / source_dir / "test_original.py"
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_text(FIRST)
        git("add", "tests")
        git("commit", "-qm", "test: baseline property")
        base = fixes.revision("HEAD")
        copy = Path("tests") / target_dir / f"test_{renamed}.py"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(FIRST.replace("test_first", f"test_{renamed}"))
        git("add", "tests")
        git("commit", "-qm", "fix: copy existing property")
        head = fixes.revision("HEAD")
        assert not fixes.added(base, head)
        with pytest.raises(ValueError, match="distinct new"):
            fixes.required(base, head)


def test_each_unchanged_blob_is_parsed_once_without_sharing_result_mutations():
    path = str(FILE)
    fixes.property_entries.cache_clear()
    original = fixes.parse_properties(path, FIRST)
    assert list(original) == [f"{path}::test_first"]
    original.clear()
    again = fixes.parse_properties(path, FIRST)
    assert list(again) == [f"{path}::test_first"]
    assert fixes.property_entries.cache_info().hits == 1
    assert list(fixes.parse_properties(path, SECOND)) == [f"{path}::test_second"]
    assert list(fixes.parse_properties("other.py", FIRST)) == ["other.py::test_first"]
