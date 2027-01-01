"""``reef.execution.sandbox.prepared_images``: the prepared images of a task and their lookup by task path and
directory, and the manifest that a training process's deployment names (``task_images_from_environ``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from reef.core.work.images import PreparedImage, prepared_images_from_json
from reef.execution.sandbox.harbor_cli import harbor_command
from reef.execution.sandbox.prepared_images import TaskImages, select_prepared_image
from reef.execution.sandbox.task_environment import TASK_IMAGES_VARIABLE, task_images_from_environ

#: A synthetic image of a task's environment, by digest.
IMAGE = "registry.example:5000/tasks/add@sha256:" + "a" * 64
#: The JSON object of a prepared image with each optional field set.
ENTRY: dict[str, str | None] = {
    "directory": "environment",
    "source_image": None,
    "image": IMAGE,
    "template_id": "template-1",
    "start": "/usr/local/bin/serve",
    "ready": "test -f /run/ready",
}


@pytest.mark.integration
@pytest.mark.parametrize(
    "entry",
    [
        {**ENTRY, "image": "registry.example/tasks/add:latest"},
        {**ENTRY, "image": "registry.example/tasks/add:1@sha256:" + "a" * 64},
        {**ENTRY, "image": "registry.example/tasks/add@sha256:" + "A" * 64},
        {**ENTRY, "image": "add@sha256:" + "a" * 64},
        {**ENTRY, "directory": "../outside"},
        {**ENTRY, "directory": "/environment"},
        {**ENTRY, "directory": "steps//tests"},
        {**ENTRY, "directory": "./environment"},
        {**ENTRY, "directory": ""},
        {**ENTRY, "start": ""},
        {**ENTRY, "template_id": 7},
        {key: value for key, value in ENTRY.items() if key != "ready"},
        {**ENTRY, "user": "root"},
    ],
    ids=[
        "tag",
        "tag-and-digest",
        "uppercase-digest",
        "no-registry",
        "parent",
        "absolute",
        "empty-part",
        "dot-part",
        "empty-directory",
        "empty-command",
        "template-id-type",
        "missing-field",
        "unknown-field",
    ],
)
def test_a_forged_prepared_image_is_refused(tmp_path: Path, entry: dict[str, object]) -> None:
    manifest = tmp_path / "task-images.json"
    manifest.write_text(json.dumps({"/job/valid": [ENTRY], "/job/add": [entry]}))
    with pytest.raises(ValueError, match="prepared image") as error:
        task_images_from_environ("e2b", {TASK_IMAGES_VARIABLE: str(manifest)})
    assert str(error.value).startswith(f"{TASK_IMAGES_VARIABLE}: ")
    if entry.get("image") == "registry.example/tasks/add:latest":
        assert "digest" in str(error.value)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("image", "valid"),
    [
        ("registry.example/tasks/add@sha256:" + "a" * 64, True),
        ("registry:5000/add@sha256:" + "a" * 64, True),
        ("localhost/tasks/add@sha256:" + "a" * 64, True),
        ("localhost:5000/add@sha256:" + "a" * 64, True),
        # Without a dot, a port or localhost, the first part names no external registry: aenv/ is a sandbox
        # service's own local prefix, and team/ is not a registry either.
        ("aenv/example@sha256:" + "a" * 64, False),
        ("team/example@sha256:" + "a" * 64, False),
        ("sha256:" + "a" * 64, False),
    ],
)
def test_a_prepared_image_names_an_external_registry_host(tmp_path: Path, image: str, valid: bool) -> None:
    entry = {**ENTRY, "image": image}
    manifest = tmp_path / "task-images.json"
    manifest.write_text(json.dumps({str(tmp_path): [entry]}))
    env = {TASK_IMAGES_VARIABLE: str(manifest)}
    if valid:
        images = task_images_from_environ("e2b", env)
        assert images is not None
        prepared = images.for_task(tmp_path)
        assert prepared[0].to_json() == entry
        assert select_prepared_image(prepared, tmp_path, tmp_path / "environment", image) == prepared[0]
        return
    with pytest.raises(ValueError) as refused:
        task_images_from_environ("e2b", env)
    assert str(refused.value) == (
        f"{TASK_IMAGES_VARIABLE}: a prepared image must be host/repository@sha256:<digest>, whose registry host has a dot or a port or is "
        f"localhost, not {image!r}"
    )


@pytest.mark.integration
def test_a_list_with_one_environment_twice_or_no_list_is_refused(tmp_path: Path) -> None:
    manifest = tmp_path / "task-images.json"
    env = {TASK_IMAGES_VARIABLE: str(manifest)}
    for entries, reason in (
        ([ENTRY, {**ENTRY, "image": IMAGE.replace("add", "sort")}], "same directory and source image"),
        ({"environment": ENTRY}, "JSON list"),
    ):
        manifest.write_text(json.dumps({str(tmp_path): entries}))
        with pytest.raises(ValueError, match=reason):
            task_images_from_environ("e2b", env)


@pytest.mark.integration
def test_an_environment_selects_the_image_of_its_own_directory_and_source_image(tmp_path: Path) -> None:
    task = tmp_path / "task"
    for directory in ("environment", "tests", "steps/build/tests"):
        (task / directory).mkdir(parents=True)
    source = "registry.example/tasks/add:1"
    entries = [
        ENTRY,
        {**ENTRY, "source_image": source, "image": IMAGE.replace("add", "pinned")},
        {**ENTRY, "directory": "tests", "image": IMAGE.replace("add", "tests")},
        {**ENTRY, "directory": "steps/build/tests", "template_id": None, "start": None, "ready": None},
    ]
    images = prepared_images_from_json(entries)
    assert [image.to_json() for image in images] == entries
    assert images[-1] == PreparedImage("steps/build/tests", None, IMAGE, None, None, None)
    linked = tmp_path / "linked"
    linked.symlink_to(task)
    # Both the original reference and the rewritten digest select the same image, within its own directory.
    for image in images:
        for reference in (image.source_image, image.image):
            for root in (task, linked):
                assert select_prepared_image(images, root, task / image.directory, reference) == image
        assert select_prepared_image(images, task, task / image.directory, "registry.example/tasks/add:2") is None
        assert select_prepared_image(images, task, tmp_path / image.directory, image.source_image) is None
    assert select_prepared_image(images, task, task / "tests", images[1].image) is None
    assert select_prepared_image(images, task, task / "steps" / "build", None) is None

    from itertools import permutations

    for order in permutations(images):
        for expected in images:
            assert select_prepared_image(order, linked, task / expected.directory, expected.image) == expected

    # A digest shared by two sources in one directory cannot select between them.
    shared = prepared_images_from_json([ENTRY, {**ENTRY, "source_image": source}])
    assert select_prepared_image(shared, task, task / "environment", IMAGE) is None
    assert select_prepared_image(shared, task, task / "environment", source) == shared[1]


@pytest.mark.integration
def test_harbor_receives_only_the_prepared_image_bound_to_the_absolute_task_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images_file = tmp_path / "private" / "task-images.json"
    images_file.parent.mkdir()
    job = tmp_path / "job" / "tasks"
    images_file.write_text(json.dumps({f"{job}/./add": [ENTRY], f"{job}/sort/": []}))
    assert TASK_IMAGES_VARIABLE == "REEF_TASK_IMAGES"
    images = task_images_from_environ("e2b", {TASK_IMAGES_VARIABLE: str(images_file)})
    assert images is not None
    # The lookup normalizes both paths lexically, and keeps a link of the job's mount as it is.
    assert images.for_task(job / "add") == prepared_images_from_json([ENTRY])
    assert images.for_task(job / "sort") == ()
    for task_name in ("add", "sort"):
        (job / task_name).mkdir(parents=True)
        (job / task_name / "task.toml").write_text('version = "1.0"\n')

    def command(name):
        return harbor_command(
            "harbor", job / name, "oracle", tmp_path / "results", environment="e2b", task_images=images
        )

    flags = [arg for arg in command("add") if arg.startswith("prepared_images=")]
    assert len(flags) == 1 and json.loads(flags[0].split("=", 1)[1]) == [ENTRY]
    assert IMAGE not in " ".join(command("sort"))
    with pytest.raises(ValueError, match="list no task at"):
        command("other")
    assert (images.has_images(job / "add"), images.has_images(job / "sort")) == (True, False)
    assert task_images_from_environ("e2b", {TASK_IMAGES_VARIABLE: ""}) is None
    # A task is never found by its name alone: a relative path, or the same name in another directory, has no entry.
    monkeypatch.chdir(tmp_path)
    for path in (Path("add"), tmp_path / "other" / "add"):
        with pytest.raises(ValueError, match="list no task at"):
            images.for_task(path)
        assert images.has_images(path) is False
    # Without the variable, the process has no prepared images; nor has one whose trials start no prepared image.
    assert task_images_from_environ("e2b", {}) is None
    assert task_images_from_environ("e2b", {TASK_IMAGES_VARIABLE: " "}) is None
    for environment in ("docker", "modal"):
        assert task_images_from_environ(environment, {TASK_IMAGES_VARIABLE: str(images_file)}) is None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("content", "error", "match"),
    [
        (None, OSError, None),
        ("{not json", ValueError, "invalid JSON"),
        ('["add"]', ValueError, "not an object"),
        ('{"tasks/add": []}', ValueError, "not absolute"),
        ('{"/job/add": [], "/job/./add": []}', ValueError, "twice"),
        ('{"/job/add": [], "/job/add": []}', ValueError, "repeats a key"),
    ],
    ids=["missing", "not-json", "not-object", "relative", "twice", "duplicate-key"],
)
def test_a_training_process_fails_closed_on_a_bad_file_of_task_images(
    tmp_path: Path, content: str | None, error: type[Exception], match: str | None
) -> None:
    task = tmp_path / "tasks" / "add"
    images_file = tmp_path / "task-images.json"
    env = {TASK_IMAGES_VARIABLE: str(images_file)}
    images_file.write_text(json.dumps({str(task): [ENTRY]}))
    previous = task_images_from_environ("e2b", env)
    assert previous is not None and previous.for_task(task) == prepared_images_from_json([ENTRY])
    if content is None:
        images_file.unlink()
    else:
        images_file.write_text(content)
    assert task_images_from_environ("docker", env) is None
    with pytest.raises(error, match=match) as raised:
        task_images_from_environ("e2b", env)
    if isinstance(raised.value, OSError):
        assert raised.value.filename == str(images_file)
    else:
        assert str(raised.value).startswith(f"{TASK_IMAGES_VARIABLE}: ")

    # A retry reads the repaired manifest without reviving the previous image.
    updated = {**ENTRY, "image": IMAGE.replace("/add@", "/updated@")}
    images_file.write_text(json.dumps({str(task): [updated]}))
    repaired = task_images_from_environ("e2b", env)
    assert repaired is not None
    image = select_prepared_image(repaired.for_task(task), task, task / "environment", None)
    assert image is not None and image.to_json() == updated
    assert previous.for_task(task)[0].image == IMAGE


@pytest.mark.integration
def test_a_task_of_one_evaluation_has_its_images_under_its_absolute_path(tmp_path: Path) -> None:
    images = prepared_images_from_json([ENTRY])
    task_images = TaskImages.of_task(tmp_path / "tasks" / ".." / "tasks" / "add", images)
    assert task_images.by_task == {os.path.join(str(tmp_path), "tasks", "add"): images}
    with pytest.raises(ValueError, match="absolute normalized path"):
        TaskImages({"tasks/add": images})
    task = tmp_path / "tasks" / "add"
    directory = task / "environment"
    directory.mkdir(parents=True)
    assert select_prepared_image(task_images.for_task(task), task, directory, IMAGE) == images[0]
    assert not task_images.has_images(tmp_path / "another" / "add")
