"""The admission of a variant: the document that the agent left becomes the files of a Harbor task, or is refused with
the reason. The rules are those of Reef's task generator, which a script cannot import."""

import fnmatch
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tomli_w

FILE_PATTERN = re.compile(r"^\.?[A-Za-z0-9_][A-Za-z0-9._-]{0,99}(/\.?[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){0,3}$")
REQUIRED_FILES = {"environment": "Dockerfile", "tests": "test.sh", "solution": "solve.sh"}
MIN_INSTRUCTION_CHARACTERS = 80
REWARD_PATHS = ("/logs/verifier/reward.txt", "/logs/verifier/reward.json")
DOCKER_INSTRUCTIONS = frozenset(
    {
        *("FROM", "RUN", "CMD", "LABEL", "MAINTAINER", "EXPOSE", "ENV", "ADD", "COPY", "ENTRYPOINT", "VOLUME", "USER"),
        *("WORKDIR", "ARG", "ONBUILD", "STOPSIGNAL", "HEALTHCHECK", "SHELL"),
    }
)
SETUP_INSTRUCTIONS = frozenset({"RUN", "COPY", "ADD", "ENV"})
HEREDOC = re.compile(r"<<[-~]?[ \t]*['\"]?[A-Za-z_][A-Za-z0-9_]*")
SCAFFOLD_LINES = {
    "environment/Dockerfile": "Install or copy over any environment dependencies here",
    "solution/solve.sh": "Use this file to solve the task",
}
#: The task.toml of a variant, but for the limits of ``PARENT_LIMITS``. A variant keeps those of its parent, set or
#: unset: it is harder or simpler by what it asks, not by more time or a larger machine.
TASK_CONFIG: dict[str, dict[str, Any]] = {
    "verifier": {"user": "root"},
    "environment": {"network_mode": "no-network", "build_timeout_sec": 1200},
}
PARENT_LIMITS = {
    "agent": ("timeout_sec",),
    "verifier": ("timeout_sec",),
    "environment": ("cpus", "memory_mb", "storage_mb", "gpus"),
}


class AdmissionError(ValueError):
    """The document is no task that Reef can run. The text says why, for the agent."""


def task_files(document: object) -> dict[str, str]:
    """The files of the task that ``document`` holds, by path, without ``task.toml``. ``document`` is an object with
    ``instruction``, ``environment``, ``tests``, ``solution`` and ``hint``, as ``sandbox/task_check.py`` writes it."""
    if not isinstance(document, dict):
        raise AdmissionError("the task is no object")
    if "error" in document:
        raise AdmissionError(str(document["error"]))
    files = {"instruction.md": checked_text(document.get("instruction"), "instruction").strip() + "\n"}
    for label, required in REQUIRED_FILES.items():
        found = document.get(label)
        if not isinstance(found, dict):
            raise AdmissionError(f"the reply's {label} must be an object of file paths to text")
        for path, text in found.items():
            if not FILE_PATTERN.fullmatch(path) or ".." in path.split("/"):
                raise AdmissionError(f"the reply's {label} names a file the task cannot hold: {path!r}")
            if not isinstance(text, str):
                raise AdmissionError(f"the reply's {label}/{path} must be text")
            files[f"{label}/{path}"] = text.replace("\r\n", "\n")
        if not files.get(f"{label}/{required}", "").strip():
            raise AdmissionError(f"the reply's {label} must hold a non-empty {required}")
    if "solution/hint.txt" in files:
        raise AdmissionError("the reply's solution must not name hint.txt; the hint has its own key")
    defects = task_defects(files)
    if defects:
        raise AdmissionError("the reply is not a substantive task: " + "; ".join(defects))
    if document.get("hint") is not None:
        # Beside the solution, which Harbor never mounts for the agent.
        files["solution/hint.txt"] = " ".join(checked_text(document["hint"], "hint").split()) + "\n"
    return files


def checked_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdmissionError(f"the reply's {label} must be non-empty text")
    return value.replace("\r\n", "\n")


def task_defects(files: Mapping[str, str]) -> list[str]:
    """Why ``files`` are not a substantive task; empty when they are one."""
    defects = []
    if len(files["instruction.md"].strip()) < MIN_INSTRUCTION_CHARACTERS:
        defects.append(f"the instruction has fewer than {MIN_INSTRUCTION_CHARACTERS} characters")
    dockerfile = files["environment/Dockerfile"]
    lines = dockerfile_lines(dockerfile)
    hint = " (a heredoc body: the classic parser reads it as instructions)" if HEREDOC.search(dockerfile) else ""
    keywords = [line.split(None, 1)[0].upper() for line in lines]
    defects.extend(
        f"Dockerfile: {line[:90]}{hint}"
        for line, keyword in zip(lines, keywords, strict=True)
        if keyword not in DOCKER_INSTRUCTIONS
    )
    if "FROM" not in keywords or not SETUP_INSTRUCTIONS.intersection(keywords):
        defects.append("the Dockerfile needs FROM and one of RUN, COPY, ADD or ENV")
    # The agent's container has no network, so the image must carry what Terminus 2 needs to run in it.
    if "tmux" not in dockerfile:
        defects.append("the Dockerfile does not install tmux, which the agent needs inside the container")
    names = [path.removeprefix("environment/") for path in files if path.startswith("environment/")]
    defects.extend(
        f"Dockerfile: COPY {source!r} names no file under environment/ (a source is a path relative to "
        "environment/, and the file must be in the reply's environment)"
        for line in lines
        for source in copy_sources(line)
        if not is_present(source, names)
    )
    if not [line for line in files["solution/solve.sh"].splitlines() if line.strip() and line.lstrip()[0] != "#"]:
        defects.append("solution/solve.sh has no command")
    if not any(path in text for name, text in files.items() if name.startswith("tests/") for path in REWARD_PATHS):
        defects.append("no file under tests/ names /logs/verifier/reward.txt or reward.json")
    defects.extend(
        f"an untouched scaffold line in {name.removeprefix('environment/')}: {line!r}"
        for name, line in SCAFFOLD_LINES.items()
        if line in files[name]
    )
    return defects


def dockerfile_lines(text: str) -> list[str]:
    """The Dockerfile as the classic parser reads it: continuations joined, comments and blank lines dropped."""
    lines: list[str] = []
    is_continued = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        body = line[:-1].rstrip() if line.endswith("\\") else line
        if is_continued and lines:
            lines[-1] = f"{lines[-1]} {body}".rstrip()
        elif body:
            lines.append(body)
        is_continued = line.endswith("\\")
    return lines


def copy_sources(line: str) -> list[str]:
    """The sources that a COPY or ADD instruction reads from the build context; none for another stage or a URL."""
    keyword, _, rest = line.partition(" ")
    if keyword.upper() not in ("COPY", "ADD"):
        return []
    words = rest.split()
    if rest.strip().startswith("["):
        try:
            words = json.loads(rest)
        except json.JSONDecodeError:
            return []
        if not all(isinstance(word, str) for word in words):
            return []
    if any(word.startswith("--from=") for word in words):
        return []
    sources = [word for word in words if not word.startswith("--")][:-1]
    return [source for source in sources if not source.startswith(("http://", "https://"))]


def is_present(source: str, names: list[str]) -> bool:
    """Whether the COPY ``source`` names one of the files ``names`` of ``environment/``, or a directory of them."""
    path = source.removeprefix("./").rstrip("/")
    if path in ("", "."):
        return True
    if any(character in path for character in "*?["):
        return any(fnmatch.fnmatchcase(name, path) for name in names)
    return any(name == path or name.startswith(f"{path}/") for name in names)


def content_of(files: Mapping[str, str]) -> dict[str, str]:
    """The files that make a task what it is: without ``task.toml`` and the hint."""
    return {path: text for path, text in files.items() if path not in ("task.toml", "solution/hint.txt")}


def digest_of(files: Mapping[str, str]) -> str:
    """Sixteen hexadecimal digits of ``files``."""
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]


def files_of(directory: Path) -> dict[str, bytes]:
    """The files of the task ``directory``."""
    found = sorted(path for path in directory.rglob("*") if path.is_file())
    return {path.relative_to(directory).as_posix(): path.read_bytes() for path in found}


def task_toml(parent: Mapping[str, Any], metadata: Mapping[str, Any]) -> str:
    """The ``task.toml`` of a variant with ``metadata``, from the parsed one of its ``parent``."""
    config = {section: dict(values) for section, values in TASK_CONFIG.items()}
    for section, keys in PARENT_LIMITS.items():
        limits = parent.get(section) or {}
        config.setdefault(section, {}).update({key: limits[key] for key in keys if key in limits})
    tables = {name: table for name, table in config.items() if table}
    return tomli_w.dumps({"version": "1.0", "metadata": dict(metadata), **tables})
