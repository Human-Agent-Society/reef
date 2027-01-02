"""Files in a directory that another program can write at the same time (issue #3322)."""

from __future__ import annotations

import errno
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.plain_files import (
    copy_plain_tree,
    keep_plain_files,
    open_plain,
    read_plain_bytes_below,
    read_plain_text,
    write_new_text,
)


@pytest.mark.integration
def test_only_regular_files_can_be_read_as_descriptors_or_text(tmp_path: Path) -> None:
    regular = tmp_path / "note.txt"
    regular.write_text("海\n", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(regular)
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    for path in (tmp_path / "missing", link, tmp_path, pipe):
        assert open_plain(path) is None, path
        assert read_plain_text(path) is None, path

    descriptor = open_plain(regular)
    assert descriptor is not None
    with os.fdopen(descriptor, encoding="utf-8") as file:
        assert file.read() == read_plain_text(regular) == "海\n"

    descriptor = open_plain(regular)
    assert descriptor is not None
    with os.fdopen(descriptor, encoding="utf-8") as opened:
        regular.unlink()
        regular.symlink_to(pipe)
        assert read_plain_text(regular) is None
        assert opened.read() == "海\n"


@pytest.mark.integration
def test_writing_new_text_replaces_the_entry_and_preserves_earlier_files(tmp_path: Path) -> None:
    original = tmp_path / "original"
    original.write_text("keep me", encoding="utf-8")
    path = tmp_path / "command.json"
    path.symlink_to(original)
    write_new_text(path, '{"exit_code": 0}\n')
    assert original.read_text(encoding="utf-8") == "keep me"
    assert not path.is_symlink()

    # A reader that already opened the first version still sees it after the next write.
    with path.open(encoding="utf-8") as first:
        write_new_text(path, "new")
        assert first.read() == '{"exit_code": 0}\n'
        assert read_plain_text(path) == "new"

    path.unlink()
    os.link(original, path)
    write_new_text(path, "new hardlink content")
    assert read_plain_text(original) == "keep me"
    assert read_plain_text(path) == "new hardlink content"
    assert not path.samefile(original)


@pytest.mark.integration
def test_copy_plain_tree_copies_regular_files_and_leaves_out_links(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / "session.jsonl").write_text('{"type": "session"}\n', encoding="utf-8")
    (source / "sub" / "nested.jsonl").write_text('{"type": "message"}\n', encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("not for the copy", encoding="utf-8")
    (source / "pulled").symlink_to(outside)
    (source / "sub" / "pulled").symlink_to(outside)
    (source / "dangling").symlink_to(tmp_path / "nowhere")
    pipe = source / "pipe"
    os.mkfifo(pipe)

    target = tmp_path / "target"
    copy_plain_tree(source, target)

    assert (target / "session.jsonl").read_text(encoding="utf-8") == '{"type": "session"}\n'
    assert (target / "sub" / "nested.jsonl").read_text(encoding="utf-8") == '{"type": "message"}\n'
    assert not (target / "pulled").exists()
    assert not (target / "sub" / "pulled").exists()
    assert not (target / "dangling").exists() and not (target / "dangling").is_symlink()
    assert not (target / "pipe").exists()
    assert outside.read_text(encoding="utf-8") == "not for the copy"

    (source / "session.jsonl").unlink()
    (source / "sub" / "nested.jsonl").write_text("changed")
    restored = tmp_path / "restored"
    copy_plain_tree(target, restored)
    assert sorted(str(p.relative_to(restored)) for p in restored.rglob("*")) == [
        "session.jsonl",
        "sub",
        "sub/nested.jsonl",
    ]
    assert read_plain_text(restored / "sub" / "nested.jsonl") == '{"type": "message"}\n'


@pytest.mark.integration
def test_copy_plain_tree_creates_a_target_only_for_a_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    regular = source / "session.jsonl"
    regular.write_text("{}")
    link = tmp_path / "link"
    link.symlink_to(source, target_is_directory=True)
    target = tmp_path / "target"
    for invalid in (tmp_path / "missing", link, regular):
        copy_plain_tree(invalid, target)
        assert not target.exists(), invalid

    copy_plain_tree(source, target)
    assert (target / regular.name).read_bytes() == regular.read_bytes()
    regular.write_text("new")
    copy_plain_tree(link, target)
    assert (target / regular.name).read_text() == "{}"


def test_open_plain_gives_none_for_a_directory_without_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> int:
        raise PermissionError(errno.EACCES, "Permission denied")

    regular = tmp_path / "file"
    regular.write_text("x", encoding="utf-8")
    # Root can open every entry, so the refusal is simulated.
    monkeypatch.setattr(os, "open", refuse)
    assert open_plain(tmp_path) is None
    with pytest.raises(PermissionError):
        open_plain(regular)


#: What a program can leave at a name: the kinds of entry, and links of both kinds to what it must not reach.
ENTRY_KINDS = (
    "file",
    "closed file",
    "directory",
    "closed directory",
    "link",
    "broken link",
    "directory link",
    "hard link",
    "closed hard link",
    "second name",
    "pipe",
)


@pytest.mark.property
@given(
    entries=st.lists(st.tuples(st.lists(st.sampled_from("abc"), min_size=1, max_size=3), st.sampled_from(ENTRY_KINDS)))
)
@example(entries=[(["a"], "link")])
@example(entries=[(["a"], "closed directory"), (["a", "b"], "link")])
@example(entries=[(["a"], "hard link")])
@example(entries=[(["a"], "closed directory"), (["a", "b"], "closed file")])
@example(entries=[(["a"], "closed file"), (["b"], "second name")])
@example(entries=[(["a"], "closed hard link"), (["b"], "closed hard link")])
def test_writes_below_a_kept_directory_never_reach_a_file_outside(entries: list[tuple[list[str], str]]) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary).resolve()
        outside, directory = base / "outside", base / "directory"
        outside.mkdir()
        directory.mkdir()
        (outside / "file").write_text("outside", encoding="utf-8")
        (outside / "closed").write_text("outside", encoding="utf-8")
        files, closed = {}, [outside / "closed"]
        for parts, kind in entries:
            path = directory.joinpath(*parts)
            if os.path.lexists(path) or any(not parent.is_dir() or parent.is_symlink() for parent in path.parents):
                continue
            if kind in ("directory", "closed directory"):
                path.mkdir()
                closed += [path] if kind == "closed directory" else []
            elif kind in ("file", "closed file"):
                path.write_text("agent", encoding="utf-8")
                closed += [path] if kind == "closed file" else []
                files[path] = "agent"
            elif kind == "hard link":
                os.link(outside / "file", path)
                files[path] = "outside"
            elif kind == "closed hard link":
                os.link(outside / "closed", path)
            elif kind == "second name":
                if files:
                    first = next(iter(files))
                    os.link(first, path)
                    files[path] = files[first]
            elif kind == "pipe":
                os.mkfifo(path)
            else:
                path.symlink_to({"link": outside / "file", "broken link": outside / "new"}.get(kind, outside))
        for path in reversed(closed):
            path.chmod(0)

        keep_plain_files(directory)

        kept = list(directory.rglob("*"))
        assert {path: path.read_text(encoding="utf-8") for path in kept if not path.is_dir()} == files
        assert not [path for path in kept if path.is_symlink()]
        for name in "abc":
            if not (directory / name).is_dir():
                (directory / name).write_text("reef", encoding="utf-8")
        assert (outside / "closed").stat().st_mode & 0o777 == 0
        (outside / "closed").chmod(0o600)
        assert [path.read_text(encoding="utf-8") for path in outside.iterdir()] == ["outside"] * 2
        assert sorted(path.name for path in base.iterdir()) == ["directory", "outside"]


@pytest.mark.integration
def test_a_link_in_place_of_a_kept_directory_becomes_an_empty_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("outside", encoding="utf-8")
    directory = tmp_path / "directory"
    for _ in range(2):
        keep_plain_files(directory)
        assert directory.is_dir() and not directory.is_symlink() and not list(directory.iterdir())
        directory.rmdir()
        directory.symlink_to(outside)
    assert (outside / "file").read_text(encoding="utf-8") == "outside"


@pytest.mark.property
@given(depth=st.integers(1, 4), linked=st.one_of(st.none(), st.integers(0, 3)))
@example(depth=3, linked=1)
def test_a_file_below_a_directory_is_read_through_no_link(depth: int, linked: int | None) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root, outside = Path(temporary) / "root", Path(temporary) / "outside"
        names = [f"d{i}" for i in range(depth - 1)] + ["file"]
        for base, text in ((root, "agent"), (outside, "outside")):
            base.joinpath(*names[:-1]).mkdir(parents=True)
            base.joinpath(*names).write_text(text, encoding="utf-8")
        is_linked = linked is not None and linked < depth
        if linked is not None and is_linked:
            entry = root.joinpath(*names[: linked + 1])
            entry.rename(Path(temporary) / "moved")
            entry.symlink_to(outside.joinpath(*names[: linked + 1]))
        assert read_plain_bytes_below(root, "/".join(names)) == (None if is_linked else b"agent")
        assert read_plain_bytes_below(root, "/".join([*names[:-1], "missing"])) is None


@pytest.mark.integration
@pytest.mark.parametrize("failing", ["unlock", "list", "install"])
def test_a_failure_leaves_the_directory_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    directory = tmp_path / "directory"
    (directory / "below").mkdir(parents=True)
    (directory / "below" / "file").write_text("agent", encoding="utf-8")
    rename, fwalk, walks = Path.rename, os.fwalk, iter(["unlock", "list"])

    def failing_rename(path: Path, target: Path) -> Path:
        if path.name == "copied":
            raise OSError(errno.EIO, "no disk")
        return rename(path, target)

    def failing_walk(top, *args, onerror=None, **kwargs):
        fails = next(walks) == failing
        for entry in fwalk(top, *args, onerror=onerror, **kwargs):
            yield entry
            if fails and onerror is not None:
                onerror(OSError(errno.EMFILE, "too many files"))

    if failing == "install":
        monkeypatch.setattr(Path, "rename", failing_rename)
    else:
        monkeypatch.setattr(os, "fwalk", failing_walk)
    with pytest.raises(OSError):
        keep_plain_files(directory)
    assert (directory / "below" / "file").read_text(encoding="utf-8") == "agent"
    assert list(tmp_path.iterdir()) == [directory]


@pytest.mark.integration
def test_a_kept_directory_loses_what_is_too_deep_or_has_too_long_a_path(tmp_path: Path) -> None:
    directory = tmp_path / "directory"
    for name, levels in (("d", 1500), ("n" * 250, 20)):
        directory.mkdir(exist_ok=True)
        opened = [os.open(directory, os.O_RDONLY)]
        for _ in range(levels):
            os.mkdir(name, dir_fd=opened[-1])
            opened.append(os.open(name, os.O_RDONLY, dir_fd=opened[-1]))
            os.close(opened.pop(-2))
        os.close(os.open("file", os.O_CREAT | os.O_WRONLY, 0, dir_fd=opened[-1]))
        os.fchmod(opened[-1], 0)
        os.close(opened[-1])
    (directory / "file").write_text("agent", encoding="utf-8")
    keep_plain_files(directory)
    assert [path for path in directory.rglob("*") if not path.is_dir()] == [directory / "file"]
    assert list(tmp_path.iterdir()) == [directory]
