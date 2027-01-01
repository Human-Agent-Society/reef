"""Files in a directory that another program can write at the same time (issue #3322)."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from reef.core.plain_files import copy_plain_tree, open_plain, read_plain_text, write_new_text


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
