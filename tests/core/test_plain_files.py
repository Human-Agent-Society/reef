"""Files in a directory that another program can write at the same time (issue #3322)."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from reef.core.plain_files import copy_plain_tree, open_plain, read_plain_text, write_new_text


@pytest.mark.unit
def test_read_plain_text_reads_a_regular_file(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("hello\n", encoding="utf-8")
    assert read_plain_text(path) == "hello\n"


@pytest.mark.unit
def test_read_plain_text_gives_none_for_a_missing_file(tmp_path: Path) -> None:
    assert read_plain_text(tmp_path / "missing.txt") is None


@pytest.mark.unit
def test_read_plain_text_gives_none_for_a_link_to_a_regular_file(tmp_path: Path) -> None:
    target = tmp_path / "secret.txt"
    target.write_text("not for the reader", encoding="utf-8")
    link = tmp_path / "note.txt"
    link.symlink_to(target)
    assert read_plain_text(link) is None


@pytest.mark.unit
def test_read_plain_text_gives_none_for_a_directory_and_a_pipe(tmp_path: Path) -> None:
    directory = tmp_path / "dir"
    directory.mkdir()
    assert read_plain_text(directory) is None
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    assert read_plain_text(pipe) is None


@pytest.mark.unit
def test_open_plain_gives_none_for_a_link_and_a_directory(tmp_path: Path) -> None:
    target = tmp_path / "secret.txt"
    target.write_text("not for the reader", encoding="utf-8")
    link = tmp_path / "note.txt"
    link.symlink_to(target)
    assert open_plain(link) is None
    assert open_plain(tmp_path) is None
    assert open_plain(tmp_path / "missing.txt") is None


@pytest.mark.unit
def test_open_plain_returns_a_descriptor_to_a_regular_file(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("hello\n", encoding="utf-8")
    descriptor = open_plain(path)
    assert descriptor is not None
    with os.fdopen(descriptor, encoding="utf-8") as file:
        assert file.read() == "hello\n"


@pytest.mark.unit
def test_write_new_text_replaces_a_link_without_touching_its_target(tmp_path: Path) -> None:
    target = tmp_path / "secret.txt"
    target.write_text("keep me", encoding="utf-8")
    link = tmp_path / "command.json"
    link.symlink_to(target)
    write_new_text(link, '{"exit_code": 0}\n')
    assert target.read_text(encoding="utf-8") == "keep me"
    assert not link.is_symlink()
    assert link.read_text(encoding="utf-8") == '{"exit_code": 0}\n'


@pytest.mark.unit
def test_write_new_text_replaces_a_regular_file(tmp_path: Path) -> None:
    path = tmp_path / "command.json"
    path.write_text("old", encoding="utf-8")
    write_new_text(path, "new")
    assert path.read_text(encoding="utf-8") == "new"


@pytest.mark.unit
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
    assert not (target / "dangling").exists()
    assert not (target / "pipe").exists()
    assert outside.read_text(encoding="utf-8") == "not for the copy"


@pytest.mark.unit
def test_copy_plain_tree_gives_no_target_for_a_missing_source(tmp_path: Path) -> None:
    target = tmp_path / "target"
    copy_plain_tree(tmp_path / "missing", target)
    assert not target.exists()


@pytest.mark.unit
def test_copy_plain_tree_gives_no_target_for_a_link_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "session.jsonl").write_text('{"type": "session"}\n', encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(source, target_is_directory=True)
    target = tmp_path / "target"
    copy_plain_tree(link, target)
    assert not target.exists()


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
