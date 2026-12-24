"""A task written as a Harbor directory: whole or not at all, read back, and refused once edited."""

from __future__ import annotations

import base64
import datetime
import os
import tomllib
from pathlib import Path

import pytest

from reef.core.http.generator import BINARY_FILE_KEY
from reef.core.tasks.harbor import (
    TASK_CONFIG_VERSION,
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    primary_reward,
    read_harbor_task,
    write_harbor_task,
)

VERIFIER = (
    "#!/bin/sh\nset -eu\n"
    '[ "$(cat /workspace/answer.txt)" = 391 ] && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n'
)


@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ({"accuracy": 1.0, "reward": 0.0}, 0.0),
        ({"accuracy": 0.5}, 0.5),
        ({"accuracy": 1.0, "style": 0.0}, None),
        ({}, None),
        ({"accuracy": 1.0, "reward": None}, None),
        ({"reward": "invalid"}, "invalid"),
    ],
)
def test_primary_reward_selection(rewards: dict[str, object], expected: object) -> None:
    assert primary_reward(rewards) == expected


def task(
    *,
    instruction: object = "Add 137 and 254 and write the sum to /workspace/answer.txt.",
    tests: dict[str, object] | None = None,
    environment: dict[str, object] | None = None,
    solution: dict[str, object] | None = None,
    extra_files: dict[str, object] | None = None,
    **overrides: object,
) -> HarborTask:
    """The test task, with its files given per directory: ``tests``, ``environment`` and ``solution`` map paths
    inside that directory, ``extra_files`` maps paths from the task root, and ``instruction=None`` leaves out
    ``instruction.md``."""
    trees = {
        "tests": {"test.sh": VERIFIER} if tests is None else tests,
        "environment": (
            {"Dockerfile": "FROM python:3.12-slim\nWORKDIR /workspace\n"} if environment is None else environment
        ),
        "solution": solution or {},
    }
    files: dict[str, object] = {} if instruction is None else {"instruction.md": instruction}
    for directory, tree in trees.items():
        files.update({f"{directory}/{path}": content for path, content in tree.items()})
    fields: dict[str, object] = {
        "name": "sum-391",
        "files": {**files, **(extra_files or {})},
        "config": {
            "verifier": {"timeout_sec": 30},
            "agent": {"timeout_sec": 300},
            "environment": {"cpus": 1, "memory_mb": 512, "storage_mb": 1024, "gpus": 0},
        },
        "metadata": {"author_name": "Reef", "tags": ["reef", "arithmetic"]},
        "source_agent_record_ids": ("rec-inference-1", "rec-report-1"),
    }
    fields.update(overrides)
    return HarborTask(**fields)  # type: ignore[arg-type]


def files_of(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


# ----------------------------------------------------------------------------------------------- writing


def test_write_lays_out_the_directory_harbor_loads(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path / "not-made" / "tasks")
    assert root == tmp_path / "not-made" / "tasks" / "sum-391"
    assert files_of(root) == ["environment/Dockerfile", "instruction.md", "task.toml", "tests/test.sh"]
    assert (root / "instruction.md").read_text() == task().files["instruction.md"]
    assert (root / "environment" / "Dockerfile").read_text().startswith("FROM python")
    assert (root / "tests" / "test.sh").read_text() == VERIFIER
    document = tomllib.loads((root / "task.toml").read_text())
    assert document["version"] == TASK_CONFIG_VERSION
    assert document["verifier"] == {"timeout_sec": 30.0}
    assert document["agent"] == {"timeout_sec": 300.0}
    assert document["environment"] == {"cpus": 1, "memory_mb": 512, "storage_mb": 1024, "gpus": 0}
    assert document["metadata"]["author_name"] == "Reef"
    assert document["metadata"]["tags"] == ["reef", "arithmetic"]
    assert document["metadata"]["reef"] == {
        "digest": task().digest,
        "source_agent_record_ids": ["rec-inference-1", "rec-report-1"],
    }


def test_the_published_directory_has_the_umask_mode_not_a_private_one(tmp_path: Path) -> None:
    mask = os.umask(0o022)
    os.umask(mask)
    root = write_harbor_task(task(), tmp_path)
    assert root.stat().st_mode & 0o777 == 0o777 & ~mask
    assert sorted(p.name for p in tmp_path.iterdir()) == [".staging", root.name]


def test_helpers_solution_and_nested_environment_files_are_written(tmp_path: Path) -> None:
    spec = task(
        tests={"test.sh": "#!/bin/sh\npython3 /tests/grade.py\n", "grade.py": "print('graded')\n"},
        environment={"Dockerfile": "FROM python:3.12-slim\n", "data/input.csv": "id,value\n1,2\n"},
        solution={"solve.sh": "#!/bin/sh\necho 391 > /workspace/answer.txt\n"},
    )
    root = write_harbor_task(spec, tmp_path)
    assert (root / "tests" / "grade.py").read_text() == "print('graded')\n"
    assert (root / "environment" / "data" / "input.csv").read_text() == "id,value\n1,2\n"
    assert (root / "solution" / "solve.sh").read_text().startswith("#!/bin/sh")
    restored = read_harbor_task(root)
    assert restored == spec and restored.digest == spec.digest


def test_carriage_returns_survive_the_round_trip(tmp_path: Path) -> None:
    spec = task(
        instruction="line one\r\nline two\r\n",
        tests={"test.sh": "#!/bin/sh\r\necho 1 > /logs/verifier/reward.txt\r\n"},
        environment={"Dockerfile": "FROM x\r\n", "data.csv": "a,b\rc,d\n"},
    )
    root = write_harbor_task(spec, tmp_path)
    assert (root / "instruction.md").read_bytes() == b"line one\r\nline two\r\n"
    assert read_harbor_task(root) == spec
    assert write_harbor_task(spec, tmp_path) == root


BINARY = b"\x89PNG\r\n\x1a\n\x00\xff"


def test_a_binary_file_is_written_and_read_back_byte_for_byte(tmp_path: Path) -> None:
    spec = task(environment={"Dockerfile": "FROM x\n", "assets/logo.png": BINARY}, solution={"model.bin": b"\xff"})
    root = write_harbor_task(spec, tmp_path)
    assert (root / "environment" / "assets" / "logo.png").read_bytes() == BINARY
    assert read_harbor_task(root) == spec
    assert write_harbor_task(spec, tmp_path) == root
    (root / "solution" / "model.bin").write_bytes(b"\xfe")
    with pytest.raises(HarborTaskError, match="does not match its digest"):
        read_harbor_task(root)


def test_bytes_that_are_utf8_become_text() -> None:
    spec = task(environment={"Dockerfile": b"FROM python:3.12-slim\nWORKDIR /workspace\n"})
    assert spec == task()
    assert spec.files["environment/Dockerfile"] == "FROM python:3.12-slim\nWORKDIR /workspace\n"


def test_a_binary_file_is_base64_in_the_document() -> None:
    spec = task(environment={"Dockerfile": "FROM x\n", "logo.png": BINARY})
    files = spec.document()["files"]
    assert isinstance(files, dict)
    assert files["environment/Dockerfile"] == "FROM x\n"
    assert files["environment/logo.png"] == {BINARY_FILE_KEY: base64.b64encode(BINARY).decode()}


def test_the_same_task_written_again_is_a_no_op(tmp_path: Path) -> None:
    first = write_harbor_task(task(), tmp_path)
    before = sorted((p.relative_to(first).as_posix(), p.stat().st_mtime_ns) for p in first.rglob("*") if p.is_file())
    again = write_harbor_task(task(), tmp_path)
    after = sorted((p.relative_to(again).as_posix(), p.stat().st_mtime_ns) for p in again.rglob("*") if p.is_file())
    assert again == first
    assert after == before


def test_a_different_task_under_the_same_name_is_a_conflict(tmp_path: Path) -> None:
    write_harbor_task(task(), tmp_path)
    with pytest.raises(HarborTaskConflictError, match="different task with the same name"):
        write_harbor_task(task(instruction="Add 1 and 1."), tmp_path)
    with pytest.raises(HarborTaskConflictError, match="different task with the same name"):
        write_harbor_task(task(source_agent_record_ids=("rec-other",)), tmp_path)


def test_a_foreign_directory_under_the_name_is_a_conflict(tmp_path: Path) -> None:
    (tmp_path / "sum-391").mkdir()
    (tmp_path / "sum-391" / "task.toml").write_text('version = "1.0"\n')
    with pytest.raises(HarborTaskConflictError, match="not a task reef wrote"):
        write_harbor_task(task(), tmp_path)


def test_an_unreadable_top_level_file_is_a_conflict_not_a_crash(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    (root / "instruction.md").write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(HarborTaskConflictError, match="Harbor cannot load the task"):
        write_harbor_task(task(), tmp_path)


def test_a_failed_write_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import reef.core.tasks.harbor as module

    def explode(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    spec = task()
    monkeypatch.setattr(module, "write_task_files", explode)
    with pytest.raises(OSError, match="disk full"):
        write_harbor_task(spec, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [".staging"]
    assert list((tmp_path / ".staging").iterdir()) == []


def test_a_rename_that_fails_for_its_own_reason_is_not_reported_as_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.core.tasks.harbor as module

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("read-only volume")

    monkeypatch.setattr(module.os, "rename", refuse)
    with pytest.raises(PermissionError, match="read-only volume"):
        write_harbor_task(task(), tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [".staging"]
    assert list((tmp_path / ".staging").iterdir()) == []


def test_a_writer_that_lost_the_race_accepts_the_same_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import reef.core.tasks.harbor as module

    real_rename = module.os.rename

    def race(source: object, destination: object) -> None:
        # The other writer lands the same task first, so this rename finds the target taken.
        winner = tmp_path / "winner-staging"
        winner.mkdir()
        module.write_task_files(task(), winner)
        real_rename(winner, destination)
        real_rename(source, destination)

    monkeypatch.setattr(module.os, "rename", race)
    assert write_harbor_task(task(), tmp_path) == tmp_path / "sum-391"
    assert read_harbor_task(tmp_path / "sum-391") == task()


# ----------------------------------------------------------------------------------------------- reading


@pytest.mark.parametrize(
    "edit",
    [
        ("instruction.md", "Add 1 and 1."),
        ("tests/test.sh", "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n"),
        ("environment/Dockerfile", "FROM ubuntu\n"),
    ],
)
def test_an_edited_file_is_refused(tmp_path: Path, edit: tuple[str, str]) -> None:
    root = write_harbor_task(task(), tmp_path)
    (root / edit[0]).write_text(edit[1])
    with pytest.raises(HarborTaskError, match="does not match its digest"):
        read_harbor_task(root)


def test_an_edited_task_toml_table_is_refused(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    text = (root / "task.toml").read_text().replace("timeout_sec = 300", "timeout_sec = 3")
    (root / "task.toml").write_text(text)
    with pytest.raises(HarborTaskError, match="does not match its digest"):
        read_harbor_task(root)


@pytest.mark.parametrize(
    "extra",
    [
        "README.md",
        "tests/helper.sh",
        "trajectory.json",
        "environment/notes.txt",
        "junk/task.toml",
        "steps/one/instruction.md",
        "solution",
    ],
)
def test_a_file_added_by_hand_is_refused(tmp_path: Path, extra: str) -> None:
    root = write_harbor_task(task(), tmp_path)
    (root / extra).parent.mkdir(parents=True, exist_ok=True)
    (root / extra).write_text("x")
    with pytest.raises(HarborTaskError, match="does not match its digest"):
        read_harbor_task(root)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ('[solution]\nenv = { LEAK = "1" }\n', "does not match its digest"),
        ('artifacts = ["/etc/passwd"]\n', "does not match its digest"),
        ('[[steps]]\nname = "hand"\n', "Harbor cannot load the task"),
        ('schema_version = "1.3"\n', "reef writes them"),
    ],
)
def test_a_task_toml_key_added_by_hand_is_refused(tmp_path: Path, table: str, message: str) -> None:
    root = write_harbor_task(task(), tmp_path)
    text = (root / "task.toml").read_text()
    (root / "task.toml").write_text(table + text if not table.startswith("[") else text + "\n" + table)
    with pytest.raises(HarborTaskError, match=message):
        read_harbor_task(root)


def test_a_directory_without_the_reef_table_is_refused(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    (root / "task.toml").write_text('version = "1.0"\n[metadata]\nauthor_name = "Reef"\n')
    with pytest.raises(HarborTaskError, match=r"no \[metadata\.reef\] table"):
        read_harbor_task(root)


def test_a_toml_date_in_metadata_is_refused_not_crashed(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    text = (root / "task.toml").read_text().replace('author_name = "Reef"', "author_name = 2026-01-01")
    (root / "task.toml").write_text(text)
    with pytest.raises(HarborTaskError, match="strings, numbers, booleans"):
        read_harbor_task(root)


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("task.toml", "task.toml is missing"),
        ("instruction.md", "Harbor cannot load the task"),
        ("tests/test.sh", "entries reef did not write: tests"),
        ("environment", "does not match its digest"),
    ],
)
def test_a_missing_part_is_named(tmp_path: Path, missing: str, message: str) -> None:
    root = write_harbor_task(task(), tmp_path)
    path = root / missing
    if path.is_dir():
        for child in path.iterdir():
            child.unlink()
        path.rmdir()
    else:
        path.unlink()
    with pytest.raises(HarborTaskError, match=message):
        read_harbor_task(root)


def test_read_refuses_a_path_that_is_not_a_directory(tmp_path: Path) -> None:
    with pytest.raises(HarborTaskError, match="not a task directory"):
        read_harbor_task(tmp_path / "nope")


# ----------------------------------------------------------------------------------------------- the spec


def test_digest_ignores_mapping_order_and_type() -> None:
    a = task(environment={"Dockerfile": "FROM x\n", "b.txt": "b", "a.txt": "a"}, metadata={"z": 1, "y": "2"})
    b = task(environment={"a.txt": "a", "b.txt": "b", "Dockerfile": "FROM x\n"}, metadata={"y": "2", "z": 1})
    assert a.digest == b.digest
    assert a.digest != task().digest


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": "Sum"}, "task name"),
        ({"name": "a/b"}, "task name"),
        ({"name": "a..b"}, "task name"),
        ({"name": "-lead"}, "task name"),
        ({"instruction": "bad \ud800 surrogate"}, "not valid Unicode"),
        ({"extra_files": {"../Dockerfile": "x"}}, "stay inside"),
        ({"extra_files": {"/etc/passwd": "x"}}, "stay inside"),
        ({"extra_files": {".": "x"}}, "stay inside"),
        ({"extra_files": {"task.toml": "x"}}, "reef's task.toml"),
        ({"extra_files": {"Task.TOML": "x"}}, "reef's task.toml"),
        ({"extra_files": {"task.toml/x": "x"}}, "reef's task.toml"),
        ({"environment": {"./Dockerfile": "x", "Dockerfile": "FROM x\n"}}, "written plainly"),
        ({"environment": {"a//b": "x", "Dockerfile": "FROM x\n"}}, "written plainly"),
        ({"environment": {"a\x00b": "x", "Dockerfile": "FROM x\n"}}, "control characters"),
        ({"environment": {"Dockerfile": "FROM x\n", "dockerfile": "x"}}, "fold together"),
        ({"environment": {"Dockerfile": "FROM x\n", "caf\u00e9.txt": "a", "cafe\u0301.txt": "b"}}, "fold together"),
        ({"environment": {"Dockerfile": "FROM x\n", "a": "x", "a/b": "y"}}, "fold together"),
        ({"environment": {"Dockerfile": "FROM x\n", "n.txt": 1}}, "text or bytes"),
        ({"environment": {"Dockerfile": "FROM x\n", "note.txt": "\udfff"}}, "not valid Unicode"),
        ({"solution": {"dir/../solve.sh": "x"}}, "stay inside"),
        ({"config": {"version": "2.0"}}, "reef writes them"),
        ({"config": {"metadata": {}}}, "reef writes them"),
        ({"config": {"source": datetime.date(2026, 1, 1)}}, "strings, numbers, booleans"),
        ({"metadata": {"reef": {}}}, "written by reef"),
        ({"metadata": {"when": object()}}, "strings, numbers, booleans"),
        ({"metadata": {"when": datetime.date(2026, 1, 1)}}, "strings, numbers, booleans"),
        ({"source_agent_record_ids": ("a", "a")}, "distinct"),
        ({"source_agent_record_ids": ["a"]}, "tuple"),
    ],
)
def test_a_bad_spec_is_refused_at_construction(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(HarborTaskError, match=message):
        task(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tests": {"helper.sh": "x"}},
        {"instruction": b"\xff\xfe"},
        {"config": {"steps": [{"name": "one"}]}},
        {"config": {"environment": {"os": "windows"}}},
        {"config": {"agent": {"timeout_sec": 10**400}}},
        {"config": {"environment": {"network_mode": "lan"}}},
        {"config": {"environment": {"allowed_hosts": ["a.example"]}}},
        {"config": {"environment": {"allowed_hosts": "a.example", "network_mode": "allowlist"}}},
        {"config": {"verifier": {"env": {"K": 1}}}},
        {"config": {"verifier": {"environment_mode": "elsewhere"}}},
        *(
            {"config": {"environment": {"network_mode": "allowlist", "allowed_hosts": [host]}}}
            for host in ("https://pypi.org", "pypi.org:443", "*", "a_b.example", "192.0.2.1/33", "fe80::1%eth0")
        ),
    ],
)
def test_a_task_harbor_cannot_load_is_refused_at_construction(overrides: dict[str, object]) -> None:
    with pytest.raises(HarborTaskError, match="Harbor cannot load the task"):
        task(**overrides)


def test_a_task_harbor_loads_is_written_without_reef_rules_of_its_own(tmp_path: Path) -> None:
    windows = task(
        tests={"test.bat": "echo 1 > C:\\logs\\verifier\\reward.txt\r\n"},
        environment={},
        config={"environment": {"os": "windows", "docker_image": "mcr.microsoft.com/windows/servercore"}},
    )
    root = write_harbor_task(windows, tmp_path)
    assert read_harbor_task(root) == windows


def test_root_files_and_a_multi_step_task_round_trip_and_harbor_loads_them(tmp_path: Path) -> None:
    from harbor.models.task.task import Task as HarborTaskLoader

    spec = task(
        name="two-steps",
        instruction=None,
        tests={},
        extra_files={
            "README.md": "Two steps.\n",
            "steps/one/instruction.md": "Write 1 to /workspace/one.txt.\n",
            "steps/one/tests/test.sh": VERIFIER,
            "steps/one/trajectory.json": "{}\n",
            "steps/two/instruction.md": "Write 2 to /workspace/two.txt.\n",
            "steps/two/tests/test.sh": VERIFIER,
        },
        config={"steps": [{"name": "one"}, {"name": "two"}]},
    )
    root = write_harbor_task(spec, tmp_path)
    assert read_harbor_task(root) == spec
    loaded = HarborTaskLoader(root)
    assert loaded.has_steps and [step.name for step in loaded.config.steps or []] == ["one", "two"]


# ----------------------------------------------------------------------------------------------- the consumer


def test_harbor_itself_loads_what_reef_wrote(tmp_path: Path) -> None:
    """The directory is read by Harbor's own task model, not only by reef's reader."""
    config_module = pytest.importorskip("harbor.models.task.config")
    paths_module = pytest.importorskip("harbor.models.task.paths")
    spec = task(
        config={
            "verifier": {"timeout_sec": 30},
            "agent": {"timeout_sec": 300},
            "environment": {"network_mode": "allowlist", "allowed_hosts": ["*.pythonhosted.org", "2001:db8::/32"]},
        }
    )
    root = write_harbor_task(spec, tmp_path)
    config = config_module.TaskConfig.model_validate_toml((root / "task.toml").read_text())
    assert config.schema_version == TASK_CONFIG_VERSION
    assert config.verifier.timeout_sec == 30.0
    assert config.agent.timeout_sec == 300.0
    assert config.environment.allowed_hosts == ["*.pythonhosted.org", "2001:db8::/32"]
    assert config.metadata["reef"]["digest"] == spec.digest
    paths = paths_module.TaskPaths(root)
    assert paths.instruction_path.is_file()
    assert paths.config_path.is_file()
    assert paths.environment_dir.is_dir()
    assert paths.test_path.is_file()


# ----------------------------------------------------------------------------------------------- round two


def test_a_prebuilt_image_task_with_no_environment_files_has_no_environment_directory(tmp_path: Path) -> None:
    spec = task(environment={}, config={"environment": {"docker_image": "python:3.12-slim"}})
    root = write_harbor_task(spec, tmp_path)
    assert not (root / "environment").exists()
    assert read_harbor_task(root) == spec


def test_entries_that_are_not_regular_files_are_refused(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    cases = {
        root / "gone": lambda p: p.symlink_to(tmp_path / "nowhere"),
        root / "tests" / "loop": lambda p: p.symlink_to(root),
        root / "tests" / "copy.sh": lambda p: p.symlink_to(root / "tests" / "test.sh"),
        root / "tests" / "pipe": lambda p: os.mkfifo(p),
    }
    for path, make in cases.items():
        make(path)
        with pytest.raises(HarborTaskError, match="not a regular file or directory"):
            read_harbor_task(root)
        path.unlink()
    assert read_harbor_task(root) == task()


def test_an_empty_foreign_directory_is_refused(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    (root / "tests" / "empty").mkdir()
    with pytest.raises(HarborTaskError, match="entries reef did not write: tests/empty"):
        read_harbor_task(root)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every directory")
def test_an_unreadable_directory_is_an_error_not_a_crash(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    (root / "tests").chmod(0)
    try:
        with pytest.raises(HarborTaskError, match="cannot be read"):
            read_harbor_task(root)
        with pytest.raises(HarborTaskConflictError, match=r"cannot be read|not a task reef wrote"):
            write_harbor_task(task(), tmp_path)
    finally:
        (root / "tests").chmod(0o755)


@pytest.mark.parametrize(
    "overrides",
    [
        {"metadata": {"note": "bad \ud800"}},
        {"metadata": {"bad \udc00": 1}},
        {"metadata": {"items": ["ok", "bad \ud800"]}},
        {"config": {"verifier": {"env": {"K": "bad \ud800"}}}},
        {"config": {"verifier": {"env": {"bad \ud800": "v"}}}},
        {"config": {"environment": {"docker_image": "img \ud800"}}},
        {"source_agent_record_ids": ("rec \ud800",)},
        {"environment": {"Dockerfile": "FROM x\n", "name \ud800.txt": "x"}},
    ],
)
def test_a_lone_surrogate_anywhere_is_refused_at_construction(overrides: dict[str, object]) -> None:
    with pytest.raises(HarborTaskError, match="not valid Unicode"):
        task(**overrides)


@pytest.mark.parametrize(
    "environment",
    [
        {"Dockerfile": "FROM x\n", "A/b": "x", "a": "y"},
        {"Dockerfile": "FROM x\n", "a": "y", "A/b": "x"},
        {"Dockerfile": "FROM x\n", "caf\u00e9/b": "x", "cafe\u0301": "y"},
    ],
)
def test_a_file_that_folds_onto_a_directory_is_refused(environment: dict[str, str]) -> None:
    with pytest.raises(HarborTaskError, match="fold together"):
        task(environment=environment)


@pytest.mark.parametrize("name", ["x" * 256, "a/" + "y" * 256, "/".join(["d"] * 600)])
def test_a_name_longer_than_a_filesystem_allows_is_refused(name: str) -> None:
    with pytest.raises(HarborTaskError, match="longer than a filesystem allows"):
        task(environment={"Dockerfile": "FROM x\n", name: "x"})


def test_staging_lives_under_a_hidden_directory_that_never_looks_like_a_task(tmp_path: Path) -> None:
    import reef.core.tasks.harbor as module

    leftover = tmp_path / module.STAGING_DIRECTORY / "sum-391.deadbeef"
    leftover.mkdir(parents=True)
    module.write_task_files(task(), leftover)
    root = write_harbor_task(task(), tmp_path)
    # The leftover of a killed writer is left alone, out of the way of a root listing, and blocks nothing.
    assert sorted(p.name for p in tmp_path.iterdir()) == [module.STAGING_DIRECTORY, root.name]
    assert leftover.is_dir()
    assert read_harbor_task(root) == task()


def test_the_staging_directory_stays_so_writers_never_pull_it_from_under_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.core.tasks.harbor as module

    write_harbor_task(task(), tmp_path)
    assert (tmp_path / module.STAGING_DIRECTORY).is_dir()
    # Another process removing the parent between two of our steps is survived: the leaf is made with parents.
    real_uuid4 = module.uuid.uuid4

    def uuid4_after_a_sweep() -> object:
        (tmp_path / module.STAGING_DIRECTORY).rmdir()
        return real_uuid4()

    monkeypatch.setattr(module.uuid, "uuid4", uuid4_after_a_sweep)
    assert write_harbor_task(task(name="sum-392"), tmp_path) == tmp_path / "sum-392"


def test_a_replay_and_a_conflict_create_no_staging_directory(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    (tmp_path / ".staging").rmdir()
    write_harbor_task(task(), tmp_path)
    with pytest.raises(HarborTaskConflictError):
        write_harbor_task(task(instruction="Add 1 and 1."), tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [root.name]


def test_a_task_directory_reads_as_itself_from_inside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = write_harbor_task(task(), tmp_path)
    monkeypatch.chdir(root)
    assert read_harbor_task(Path(".")) == task()
    assert read_harbor_task(Path("../sum-391")) == task()
    assert read_harbor_task(Path("tests/..")) == task()
    hop = tmp_path / "hop"
    hop.symlink_to(root / "tests")
    assert read_harbor_task(hop / "..") == task()


def test_a_numeric_record_id_written_by_hand_is_refused(tmp_path: Path) -> None:
    root = write_harbor_task(task(source_agent_record_ids=("1",)), tmp_path)
    text = (root / "task.toml").read_text()
    (root / "task.toml").write_text(text.replace('"1",', "1,"))
    with pytest.raises(HarborTaskError, match="must hold strings"):
        read_harbor_task(root)


def test_a_dangling_symlink_at_the_target_is_a_conflict(tmp_path: Path) -> None:
    (tmp_path / "sum-391").symlink_to(tmp_path / "nowhere")
    with pytest.raises(HarborTaskConflictError, match="not a directory"):
        write_harbor_task(task(), tmp_path)


def test_extra_keys_under_the_reef_table_are_refused(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    text = (root / "task.toml").read_text().replace("[metadata.reef]", '[metadata.reef]\nsigned = "yes"')
    (root / "task.toml").write_text(text)
    with pytest.raises(HarborTaskError, match="must hold exactly"):
        read_harbor_task(root)


def test_the_user_env_and_workdir_keys_harbor_reads_round_trip(tmp_path: Path) -> None:
    spec = task(
        config={
            "verifier": {"timeout_sec": 30, "user": "root"},
            "agent": {"timeout_sec": 300, "user": 1000},
            "environment": {"env": {"HOME": "/workspace"}, "workdir": "/workspace"},
        }
    )
    root = write_harbor_task(spec, tmp_path)
    document = tomllib.loads((root / "task.toml").read_text())
    assert document["agent"] == {"timeout_sec": 300.0, "user": 1000}
    assert document["verifier"] == {"timeout_sec": 30.0, "user": "root"}
    assert document["environment"] == {"env": {"HOME": "/workspace"}, "workdir": "/workspace"}
    assert read_harbor_task(root) == spec


def test_every_key_harbor_reads_round_trips_and_harbor_loads_it(tmp_path: Path) -> None:
    from harbor.models.task.task import Task as HarborTaskLoader

    spec = task(
        config={
            "source": "reef-tests",
            "verifier": {"timeout_sec": 30, "environment_mode": "shared"},
            "agent": {"timeout_sec": 300, "network_mode": "no-network"},
            "environment": {"os": "linux", "cpus": 2},
            "solution": {"env": {"MODE": "oracle"}},
            "artifacts": ["/workspace/answer.txt"],
        }
    )
    root = write_harbor_task(spec, tmp_path)
    assert read_harbor_task(root) == spec
    loaded = HarborTaskLoader(root).config
    assert loaded.source == "reef-tests" and loaded.verifier.environment_mode == "shared"
    assert loaded.solution.env == {"MODE": "oracle"} and loaded.artifacts == ["/workspace/answer.txt"]


@pytest.mark.parametrize(
    "environment",
    [
        {"Dockerfile": "FROM x\n", "A/x": "1", "a/y": "2"},
        {"Dockerfile": "FROM x\n", "caf\u00e9/x": "1", "cafe\u0301/y": "2"},
        {"Dockerfile": "FROM x\n", "lib/a/x": "1", "LIB/b/y": "2"},
    ],
)
def test_directory_spellings_that_fold_together_are_refused(environment: dict[str, str]) -> None:
    with pytest.raises(HarborTaskError, match="fold together"):
        task(environment=environment)


def test_a_volume_that_merges_names_is_reported_as_such(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import reef.core.tasks.harbor as module

    real_read = module.read_all_entries

    def merged(root: Path) -> tuple[dict[str, str], set[str]]:
        files, directories = real_read(root)
        files.pop("environment/Dockerfile", None)
        return files, directories

    monkeypatch.setattr(module, "read_all_entries", merged)
    with pytest.raises(HarborTaskError, match="is the volume case folding"):
        write_harbor_task(task(), tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [".staging"]


def test_a_renamed_task_directory_is_refused_with_the_reason(tmp_path: Path) -> None:
    root = write_harbor_task(task(), tmp_path)
    moved = root.rename(tmp_path / "sum-392")
    with pytest.raises(HarborTaskError, match="edited, renamed or read through another name"):
        read_harbor_task(moved)


def test_digest_is_cached_and_recomputed_after_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    import reef.core.tasks.harbor as module

    document_calls = 0
    real_document = HarborTask.document

    def counting_document(self: HarborTask) -> dict[str, object]:
        nonlocal document_calls
        document_calls += 1
        return real_document(self)

    monkeypatch.setattr(module.HarborTask, "document", counting_document)

    spec = task()
    assert document_calls == 1
    first = spec.digest
    second = spec.digest
    assert second == first
    assert document_calls == 1

    same = task()
    assert same == spec
    assert same.digest == first
    assert document_calls == 2

    replaced = dataclasses.replace(spec, name="sum-392")
    assert replaced.digest != first
    assert spec.digest == first
    assert document_calls == 3

    with pytest.raises(TypeError, match="unhashable type: 'dict'"):
        hash(spec)


def test_read_harbor_task_validates_directory_directly_without_tempdir_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.core.tasks.harbor as module

    spec = task()
    root = write_harbor_task(spec, tmp_path)
    verifier = root / "tests" / "test.sh"
    verifier.chmod(0o755)
    before = {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode & 0o777)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }

    def forbid_tempdir(*args: object, **kwargs: object) -> None:
        raise AssertionError("read_harbor_task must not copy into a TemporaryDirectory")

    def forbid_write(*args: object, **kwargs: object) -> None:
        raise AssertionError("read_harbor_task must not rewrite task files")

    monkeypatch.setattr(module.tempfile, "TemporaryDirectory", forbid_tempdir)
    monkeypatch.setattr(module, "write_task_files", forbid_write)

    restored = read_harbor_task(root)
    assert restored == spec
    assert restored.digest == spec.digest
    after = {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode & 0o777)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    assert after == before
    assert after["tests/test.sh"][2] == 0o755

    link = root / "tests" / "alias.sh"
    link.symlink_to(verifier)
    try:
        with pytest.raises(HarborTaskError, match="not a regular file or directory"):
            read_harbor_task(root)
    finally:
        link.unlink()

    instruction = root / "instruction.md"
    saved = instruction.read_bytes()
    instruction.unlink()
    try:
        with pytest.raises(HarborTaskError, match="Harbor cannot load the task"):
            read_harbor_task(root)
    finally:
        instruction.write_bytes(saved)
