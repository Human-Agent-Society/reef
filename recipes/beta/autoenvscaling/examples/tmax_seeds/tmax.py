"""Convert extracted TMax tasks into seed tasks: Harbor tasks that reef writes.

TMax (Ivison et al., 2026) releases TMax-15K as ``tasks.zip`` (``allenai/TMax-15K``). Unzip it yourself, then run::

    python -m recipes.beta.autoenvscaling.examples.tmax_seeds.tmax \
      --tasks <extracted dir> --out <seed dir> [--select ids.json]

Reimplemented from AutoEnvScaling's ``baselines/tmax.py`` (Apache 2.0) on reef's task writer. It reads only the
extracted directory and downloads nothing. Each task directory with a ``task.json`` becomes one Harbor task:

- ``container.def``, a Singularity definition bootstrapped from a Docker image, becomes ``environment/Dockerfile``:
  ``From:`` becomes ``FROM``, each ``%environment`` export an ``ENV`` line, each ``%files`` entry a ``COPY`` of its
  file in the task directory (:func:`fixture_file`), kept under ``fixtures/`` (:func:`fixture_name`), and ``%post``
  the build script ``tmax_build.sh``, which one ``RUN`` runs.
  The Dockerfile then installs tmux, which the solver's agent needs, and pytest, which the verifier needs: neither
  has network.
- ``task.json``'s ``description`` becomes ``instruction.md``, and ``test_final_state.py`` becomes
  ``tests/test_outputs.py``. ``tests/test.sh`` is ``tmax_verifier.sh``: the reward is the fraction of the tests
  that pass.
- TMax ships no reference solution, so ``solution/solve.sh`` does nothing: its oracle trial scores the untouched
  environment.

TMax v1.1 (``TMaxxx/tmax-13k-v1.1-harbor``) ships Harbor tasks already. With ``--harbor``, ``--tasks`` names its
extracted ``tasks.zip``, and each task directory with a ``task.toml`` becomes one seed (:func:`harbor_task_seed`): its
instruction, environment and verifier as they are, its own timeouts and environment settings, the tool steps added
to its Dockerfile, and the same do-nothing ``solution/solve.sh``. Its verifier is binary: 1 when every test
passes. The seed drops each setting that Harbor fills in from a variable of the machine that runs the trial
(:func:`without_runner_variables`). A task that the v1.1 audit did not validate, one with a known verifier defect,
one whose answer leak kept its original image, one with a binary file, or one whose ``docker-compose.yaml`` sets more
than the platform of its container is refused.

A task with a binary fixture (a reef task holds text files only), a fixture that no file or several files of the
task directory match, two fixtures with the same name under ``fixtures/``, no ``From:`` image, no description or no
final-state tests is refused. So is a task with an environment file that the recipe refuses in a variant,
which starts with its seed's environment, and a task directory that is or holds a symbolic link or another file
that is not a regular file or a directory: the seed must not take in a file from outside the task directory.
``test_initial_state.py`` is not used. ``conversion.json`` in the output directory lists the converted tasks with the
sections of ``container.def`` they leave out, and the refused tasks with the reason.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from harbor.utils.env import embedded_env_var_templates, is_env_template

from recipes.beta.autoenvscaling.recipe.src.admission import COMPOSE_FILES, FILE_PATTERN
from reef.core.tasks.harbor import TASK_NAME_PATTERN, HarborTask, HarborTaskError, write_harbor_task

#: The verifier of a converted task: the fraction of its tests that pass.
VERIFIER = Path(__file__).with_name("tmax_verifier.sh")
#: The file in the output directory that lists the converted and the refused tasks.
CONVERSION_FILE = "conversion.json"
#: The directory of a converted task's environment that holds the files of its ``%files`` entries.
FIXTURES_DIR = "fixtures"
#: The build script of a converted task's environment: the ``%post`` lines.
BUILD_SCRIPT = "tmax_build.sh"
#: The container.def sections the conversion reads; the others are listed as left out.
HANDLED_SECTIONS = ("files", "post", "environment")
#: The task.json keys that a converted task keeps in its metadata.
TASK_JSON_KEYS = ("domain", "tier", "skill_type")
#: The most characters of a converted task's name.
MAX_NAME_CHARS = 100
#: The most parts of a fixture's path in the task directory that its name under fixtures/ keeps: a file name of a
#: variant has at most four parts.
FIXTURE_PARTS = 3
#: A run of characters that a file name of a variant cannot hold.
FIXTURE_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
#: The start that each part of a file name of a variant needs.
FIXTURE_START = re.compile(r"\.?[A-Za-z0-9_]")
#: Upstream's limits of the agent, the verifier and the build.
TASK_CONFIG: dict[str, dict[str, object]] = {
    "agent": {"timeout_sec": 1200},
    "verifier": {"timeout_sec": 600},
    "environment": {"network_mode": "no-network", "build_timeout_sec": 900},
}
#: The agent's container and the verifier have no network, so the image carries what each one runs.
TOOL_STEPS = (
    "# Reef: the solver's agent needs tmux, and the verifier needs pytest; neither has network.",
    (
        "RUN command -v tmux >/dev/null 2>&1"
        " || (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y tmux)"
    ),
    (
        "RUN python3 -m pytest --version >/dev/null 2>&1 || python3 -m pip install -q pytest"
        " || python3 -m pip install -q --break-system-packages pytest"
        " || (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pytest)"
    ),
)
#: A v1.1 task has network, but its image may still lack tmux, which the solver's agent needs, or pytest.
HARBOR_TOOL_STEPS = ("# Reef: the solver's agent needs tmux, and the verifier needs pytest.", *TOOL_STEPS[1:])
#: The v1.1 task metadata a seed keeps, besides the task id.
HARBOR_METADATA_KEYS = ("domain", "skill_type")
#: A v1.1 task builds from its published image; this bounds the build like a v1 task's.
HARBOR_BUILD_TIMEOUT_SEC = 900
#: The reference solution of a converted task, which does nothing.
SOLVE_SCRIPT = """#!/bin/bash
# TMax ships no reference solution. This one does nothing, so its oracle trial scores the untouched environment.
exit 0
"""


@dataclass(frozen=True)
class ContainerDefinition:
    """What the conversion reads from a TMax task's ``container.def``.

    Values: ``image`` is the ``From:`` value of the header, or empty when there is none. ``files`` holds each
    ``%files`` entry as (source, destination), two non-empty strings; an entry with one path copies it to the same
    path. ``post`` holds the ``%post`` lines as written, and ``environment`` the ``%environment`` exports without
    ``export``. ``unhandled_sections`` names, in order, the sections not in :data:`HANDLED_SECTIONS`. The constructor
    refuses other values.
    Purpose: :func:`container_definition` makes it, and :func:`converted_task` writes the Dockerfile from it.
    """

    image: str
    files: tuple[tuple[str, str], ...]
    post: tuple[str, ...]
    environment: tuple[str, ...]
    unhandled_sections: tuple[str, ...]

    def __post_init__(self) -> None:
        for entry in self.files:
            if len(entry) != 2 or not all(isinstance(path, str) and path for path in entry):
                raise ValueError(f"a %files entry is a source and a destination path, got {entry!r}")
        handled = [section for section in self.unhandled_sections if section in HANDLED_SECTIONS]
        if handled:
            raise ValueError(f"the conversion reads the sections {handled}, so they are not left out")


def container_definition(text: str) -> ContainerDefinition:
    """The image, files, build lines and exports of a Singularity definition, and the sections it leaves out."""
    image = ""
    files: list[tuple[str, str]] = []
    post: list[str] = []
    environment: list[str] = []
    unhandled: list[str] = []
    section = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not section and stripped.lower().startswith("from:"):
            image = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("%"):
            section = stripped.split()[0][1:].lower()
            if section not in HANDLED_SECTIONS and section not in unhandled:
                unhandled.append(section)
        elif section == "files" and stripped:
            paths = stripped.split()
            files.append((paths[0], paths[1] if len(paths) > 1 else paths[0]))
        elif section == "post":
            post.append(line)
        elif section == "environment" and stripped.startswith("export "):
            environment.append(stripped.removeprefix("export ").strip())
    return ContainerDefinition(image, tuple(files), tuple(post), tuple(environment), tuple(unhandled))


def task_name(task_id: str) -> str:
    """The Harbor task name of a TMax task id: lowercase, each run of other characters one hyphen.

    Raises ``ValueError`` when nothing of the id is left.
    """
    name = re.sub(r"[^a-z0-9]+", "-", task_id.lower())[:MAX_NAME_CHARS].strip("-")
    if not TASK_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"the task id {task_id!r} gives no task name")
    return name


def text_file(path: Path) -> str:
    """The file's text as its bytes hold it. Raises ``ValueError`` for a file that is not UTF-8 text."""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name} is a binary file; a reef task holds text files only") from exc


def check_task_tree(task_dir: Path) -> None:
    """Raise ``ValueError`` unless ``task_dir`` is no symbolic link and holds only regular files and directories.

    A symbolic link in a downloaded task would let the conversion read a file of this machine into the seed.
    """
    if task_dir.is_symlink():
        raise ValueError("the task directory is a symbolic link; symbolic links are refused")
    for directory, directories, files in task_dir.walk():
        for name in (*directories, *files):
            path = directory / name
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                relative = path.relative_to(task_dir).as_posix()
                raise ValueError(f"{relative} is not a regular file or a directory; symbolic links are refused")


def fixture_file(task_dir: Path, source: str) -> Path:
    """The file in ``task_dir`` that a ``%files`` source names.

    The source is a path on the TMax authors' machine, and the file ships in the task directory: of the files with
    the source's name, the one whose path in the task directory ends with the most parts of the source path. Raises
    ``ValueError`` when no file has the name, or when several match equally well.
    """
    wanted = PurePosixPath(source).parts
    best: list[Path] = []
    best_shared = 0
    for path in sorted(task_dir.rglob("*")):
        if not wanted or path.name != wanted[-1] or not path.is_file():
            continue
        parts = path.relative_to(task_dir).parts
        shared = 0
        while shared < min(len(parts), len(wanted)) and parts[-1 - shared] == wanted[-1 - shared]:
            shared += 1
        if shared > best_shared:
            best, best_shared = [path], shared
        elif shared == best_shared:
            best.append(path)
    if not best:
        raise ValueError(f"the fixture {source} is not in the task directory")
    if len(best) > 1:
        found = ", ".join(path.relative_to(task_dir).as_posix() for path in best)
        raise ValueError(f"the fixture {source} matches several files in the task directory: {found}")
    return best[0]


def fixture_name(relative: Path) -> str:
    """The environment file of a fixture at ``relative`` in the task directory: ``fixtures/`` and the last
    :data:`FIXTURE_PARTS` parts of that path, each run of characters a variant's file name cannot hold made one
    underscore, so that a variant can keep the file."""
    parts = []
    for part in relative.parts[-FIXTURE_PARTS:]:
        safe = FIXTURE_UNSAFE.sub("_", part)
        parts.append(safe if FIXTURE_START.match(safe) else f"_{safe}")
    return "/".join((FIXTURES_DIR, *parts))


def converted_task(task_dir: Path, verifier: str) -> tuple[HarborTask, ContainerDefinition]:
    """The seed task of one extracted TMax task directory, with ``verifier`` as its ``tests/test.sh``, and its
    container definition. Raises ``ValueError`` for a task it refuses."""
    check_task_tree(task_dir)
    for required in ("container.def", "task.json", "test_final_state.py"):
        if not (task_dir / required).is_file():
            raise ValueError(f"the task has no {required}")
    definition = container_definition(text_file(task_dir / "container.def"))
    if not definition.image:
        raise ValueError("container.def has no From: image")
    task_json = json.loads(text_file(task_dir / "task.json"))
    description = task_json.get("description") if isinstance(task_json, dict) else None
    if not isinstance(description, str) or not description.strip():
        raise ValueError("task.json has no description")
    environment: dict[str, str] = {}
    copies: list[str] = []
    fixtures: dict[str, Path] = {}
    for source, destination in definition.files:
        local = fixture_file(task_dir, source)
        name = fixture_name(local.relative_to(task_dir))
        # Two entries may copy one file; two files must not share a name.
        if fixtures.setdefault(name, local) != local:
            first, second = (path.relative_to(task_dir).as_posix() for path in (fixtures[name], local))
            raise ValueError(f"the fixtures {first} and {second} share the name {name}")
        environment[name] = text_file(local)
        copies.append(f"COPY {name} {destination}")
    environment[BUILD_SCRIPT] = "#!/bin/bash\nset -e\n" + "".join(f"{line}\n" for line in definition.post)
    environment["Dockerfile"] = (
        "\n".join(
            (
                f"FROM {definition.image}",
                *(f"ENV {export}" for export in definition.environment),
                *copies,
                f"COPY {BUILD_SCRIPT} /tmp/{BUILD_SCRIPT}",
                f"RUN bash /tmp/{BUILD_SCRIPT} && rm -f /tmp/{BUILD_SCRIPT}",
                *TOOL_STEPS,
                "WORKDIR /app",
            )
        )
        + "\n"
    )
    # A variant starts with this environment, and the recipe checks the name of each of its files.
    for name in environment:
        if not FILE_PATTERN.fullmatch(name):
            raise ValueError(f"a variant could not keep the environment: the recipe refuses the file name {name!r}")
    metadata: dict[str, object] = {"tmax_task": task_dir.name}
    metadata.update({key: task_json[key] for key in TASK_JSON_KEYS if isinstance(task_json.get(key), str)})
    try:
        task = HarborTask(
            name=task_name(task_dir.name),
            files={
                "instruction.md": description,
                "tests/test.sh": verifier,
                "tests/test_outputs.py": text_file(task_dir / "test_final_state.py"),
                **{f"environment/{path}": text for path, text in environment.items()},
                "solution/solve.sh": SOLVE_SCRIPT,
            },
            config=TASK_CONFIG,
            metadata=metadata,
        )
    except HarborTaskError as exc:
        raise ValueError(str(exc)) from exc
    return task, definition


def without_runner_variables(table: dict[str, object]) -> dict[str, object]:
    """``table``, the ``[environment]`` or the ``[verifier]`` table of a task.toml, without the values that Harbor
    fills in from the variables of the process that runs the trial, such as Reef's token.

    These are an ``env`` value that is one ``${NAME}`` or ``${NAME:-default}`` reference, and an MCP server header
    that holds such a reference. The ``environment`` table of a ``[verifier]`` loses the same values.
    """
    cleaned = dict(table)
    env = cleaned.get("env")
    if isinstance(env, dict):
        cleaned["env"] = {
            name: value for name, value in env.items() if not (isinstance(value, str) and is_env_template(value))
        }
    servers = cleaned.get("mcp_servers")
    if isinstance(servers, list):
        cleaned["mcp_servers"] = [
            (
                {
                    **server,
                    "headers": {
                        name: value
                        for name, value in server["headers"].items()
                        if not (isinstance(value, str) and embedded_env_var_templates(value))
                    },
                }
                if isinstance(server, dict) and isinstance(server.get("headers"), dict)
                else server
            )
            for server in servers
        ]
    environment = cleaned.get("environment")
    if isinstance(environment, dict):
        cleaned["environment"] = without_runner_variables(environment)
    return cleaned


def only_names_platform(compose: str) -> bool:
    """Whether the Compose file ``compose`` holds the service ``main`` alone, with nothing but its platform."""
    try:
        document = yaml.safe_load(compose)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"its environment/docker-compose.yaml is no YAML: {exc}") from exc
    if not isinstance(document, dict) or set(document) != {"services"} or not isinstance(document["services"], dict):
        return False
    main = document["services"].get("main")
    return set(document["services"]) == {"main"} and isinstance(main, dict) and set(main) <= {"platform"}


def harbor_task_seed(task_dir: Path) -> HarborTask:
    """The seed task of one TMax v1.1 Harbor task directory. Raises ``ValueError`` for a task it refuses.

    The task keeps its instruction, its environment and its verifier; its Dockerfile gains the tool steps, and its
    solution does nothing. It keeps the audited execution settings except for the build timeout, the network
    setting's spelling and references to runner variables in environment assignments and MCP headers.
    """
    check_task_tree(task_dir)
    for required in ("task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh"):
        if not (task_dir / required).is_file():
            raise ValueError(f"the task has no {required}")
    config = tomllib.loads(text_file(task_dir / "task.toml"))
    audit = config.get("metadata", {})
    if audit.get("validation_status") != "validated":
        raise ValueError(f"the v1.1 audit did not validate the task: {audit.get('validation_status')}")
    if audit.get("known_verifier_defect"):
        raise ValueError("the v1.1 audit found a defect in its verifier")
    if audit.get("rubric_label") == "ANSWER-LEAK" and not audit.get("image_rebuilt"):
        raise ValueError("the task leaks its answer, and v1.1 kept its original image")
    environment = {
        path.relative_to(task_dir / "environment").as_posix(): text_file(path)
        for path in sorted((task_dir / "environment").rglob("*"))
        if path.is_file()
    }
    # A seed is one container, and the Dockerfile names its platform too.
    for name in tuple(environment):
        if name.casefold() == "docker-compose.yaml" and only_names_platform(environment[name]):
            del environment[name]
    environment["Dockerfile"] = environment["Dockerfile"].rstrip("\n") + "\n" + "\n".join(HARBOR_TOOL_STEPS) + "\n"
    tests = {
        path.relative_to(task_dir / "tests").as_posix(): text_file(path)
        for path in sorted((task_dir / "tests").rglob("*"))
        if path.is_file()
    }
    names = [*(f"environment/{path}" for path in environment), *(f"tests/{path}" for path in tests)]
    if any(name.casefold() in COMPOSE_FILES for name in names):
        raise ValueError("its docker-compose.yaml sets more than the platform of its one container")
    metadata: dict[str, object] = {"tmax_task": task_dir.name, "tmax_release": "v1.1"}
    metadata.update({key: audit[key] for key in HARBOR_METADATA_KEYS if isinstance(audit.get(key), str)})
    environment_config = without_runner_variables(config.get("environment", {}))
    # Normalize the older allow_internet setting to network_mode.
    if "allow_internet" in environment_config:
        environment_config["network_mode"] = "public" if environment_config.pop("allow_internet") else "no-network"
    task_config = {
        "agent": dict(config.get("agent", {})),
        "verifier": without_runner_variables(config.get("verifier", {})),
        "environment": {**environment_config, "build_timeout_sec": HARBOR_BUILD_TIMEOUT_SEC},
    }
    try:
        return HarborTask(
            name=task_name(task_dir.name),
            files={
                "instruction.md": text_file(task_dir / "instruction.md"),
                **{f"tests/{path}": text for path, text in tests.items()},
                **{f"environment/{path}": text for path, text in environment.items()},
                "solution/solve.sh": SOLVE_SCRIPT,
            },
            config=task_config,
            metadata=metadata,
        )
    except HarborTaskError as exc:
        raise ValueError(str(exc)) from exc


def earlier_seed(task_id: str, out_dir: Path) -> Path | None:
    """The seed directory of the task ``task_id`` that ``out_dir`` holds already, or None. The upload sends every task
    directory of ``out_dir``, so a refused task must not leave one there."""
    try:
        seed = out_dir / task_name(task_id)
    except ValueError:
        return None
    return seed if seed.is_dir() else None


def convert(
    tasks_dir: Path, out_dir: Path, task_ids: Sequence[str] | None = None, *, harbor: bool = False
) -> dict[str, list[dict[str, object]]]:
    """Write the seed task of each TMax task in ``tasks_dir`` (those ``task_ids`` names, else every directory
    with a ``task.json``, or with ``harbor`` a ``task.toml``) under ``out_dir``, and the conversion's result as
    ``out_dir/conversion.json``. With ``harbor`` the tasks are TMax v1.1 Harbor tasks (:func:`harbor_task_seed`).

    A task that is refused, or whose name another task took, is listed with the reason and not written. A task
    written before with the same content is kept; one with different content is refused. The reason names the directory
    that an earlier conversion wrote for a refused task, which nothing removes.
    """
    marker = "task.toml" if harbor else "task.json"
    if task_ids is None:
        task_ids = sorted(path.name for path in tasks_dir.iterdir() if (path / marker).is_file())
    verifier = VERIFIER.read_text(encoding="utf-8")
    converted: list[dict[str, object]] = []
    refused: list[dict[str, object]] = []
    names: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for task_id in task_ids:
        task_dir = tasks_dir / task_id
        try:
            # A selection file comes with the download: an id names one directory directly under ``tasks_dir``.
            if task_id in ("", "..") or Path(task_id).name != task_id:
                raise ValueError("a task id must name one directory directly under --tasks")
            if not task_dir.is_dir():
                raise ValueError("no task directory has this id")
            if harbor:
                task, definition = harbor_task_seed(task_dir), None
            else:
                task, definition = converted_task(task_dir, verifier)
            if task.name in names:
                raise ValueError(f"its task name {task.name} is taken by the task {names[task.name]}")
            write_harbor_task(task, out_dir)
        except (ValueError, HarborTaskError) as exc:
            reason = str(exc)
            stale = earlier_seed(task_id, out_dir)
            if stale is not None and stale.name not in names:
                reason += f"; {stale} holds its seed of an earlier conversion, so remove it before an upload"
            refused.append({"task_id": task_id, "reason": reason})
            continue
        names[task.name] = task_id
        if definition is None:
            converted.append({"task_id": task_id, "name": task.name, "release": "v1.1"})
            continue
        converted.append(
            {
                "task_id": task_id,
                "name": task.name,
                "image": definition.image,
                "fixtures": len(definition.files),
                "unhandled_sections": list(definition.unhandled_sections),
            }
        )
    result = {"converted": converted, "refused": refused}
    (out_dir / CONVERSION_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """The command: 0 when every task converted, 1 when one was refused."""
    parser = argparse.ArgumentParser(description="Convert extracted TMax tasks into AutoEnvScaling seed tasks.")
    parser.add_argument("--tasks", type=Path, required=True, help="the extracted TMax tasks, one directory each")
    parser.add_argument("--out", type=Path, required=True, help="the seed directory")
    parser.add_argument(
        "--select",
        type=Path,
        help="a JSON list of the task ids to convert, or upstream's list of {task_id, ...}; default: every task",
    )
    parser.add_argument(
        "--harbor",
        action="store_true",
        help="the tasks are TMax v1.1 Harbor tasks (TMaxxx/tmax-13k-v1.1-harbor's tasks.zip)",
    )
    arguments = parser.parse_args(argv)
    task_ids: list[str] | None = None
    if arguments.select is not None:
        selection = json.loads(arguments.select.read_text(encoding="utf-8"))
        if not isinstance(selection, list):
            parser.error("--select must name a JSON list of task ids")
        task_ids = []
        for entry in selection:
            # Upstream's selection file holds objects; their other keys come from each task's task.json here.
            task_id = entry.get("task_id") if isinstance(entry, dict) else entry
            if not isinstance(task_id, str):
                parser.error("--select must name a JSON list of task ids or of objects with a task_id")
            task_ids.append(task_id)
    result = convert(arguments.tasks, arguments.out, task_ids, harbor=arguments.harbor)
    for entry in result["refused"]:
        print(f"refused {entry['task_id']}: {entry['reason']}")
    total = len(result["converted"]) + len(result["refused"])
    print(f"converted {len(result['converted'])} of {total} tasks to {arguments.out}")
    return 1 if result["refused"] else 0


if __name__ == "__main__":
    sys.exit(main())
