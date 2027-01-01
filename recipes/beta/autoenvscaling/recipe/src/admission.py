"""The admission of a variant: the document that the agent left becomes the files of a Harbor task, or is refused with
the reason.

The reading of the Dockerfile, ``dockerfile_lines`` to ``missing_copy_sources``, is also in the ``designer.py`` of
SPADE's recipe: a recipe directory holds all of its code. A test compares the two, so change both.
"""

import fnmatch
import hashlib
import json
import posixpath
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tomli_w

FILE_PATTERN = re.compile(r"^\.?[A-Za-z0-9_][A-Za-z0-9._-]{0,99}(/\.?[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){0,3}$")
REQUIRED_FILES = {"environment": "Dockerfile", "tests": "test.sh", "solution": "solve.sh"}
#: The files that Harbor gives to Docker Compose on the machine that runs the trial, where they can mount any directory of
#: it: for the agent's container, and for a verifier with a container of its own. Compare a path without its case, since
#: a file system can fold it.
COMPOSE_FILES = frozenset({"environment/docker-compose.yaml", "tests/docker-compose.yaml"})
MIN_INSTRUCTION_CHARACTERS = 80
REWARD_PATHS = ("/logs/verifier/reward.txt", "/logs/verifier/reward.json")
DOCKER_INSTRUCTIONS = frozenset(
    {
        *("FROM", "RUN", "CMD", "LABEL", "MAINTAINER", "EXPOSE", "ENV", "ADD", "COPY", "ENTRYPOINT", "VOLUME", "USER"),
        *("WORKDIR", "ARG", "ONBUILD", "STOPSIGNAL", "HEALTHCHECK", "SHELL"),
    }
)
SETUP_INSTRUCTIONS = frozenset({"RUN", "COPY", "ADD", "ENV"})
COPY_FLAGS = re.compile(r"(?:--\S*\s+)*")
#: The most COPY and ADD sources with a wildcard that a Dockerfile may have, and the most characters of one, as of a path
#: on Linux. Each one is compared with every file.
MAX_WILDCARD_SOURCES = 100
MAX_WILDCARD_CHARS = 4096
#: A directive that makes another character than the backslash continue a line, which ``dockerfile_lines`` does not read.
ESCAPE_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*escape[ \t]*=[ \t]*[^\\\s]", re.MULTILINE | re.IGNORECASE)
HEREDOC_PATTERN = re.compile(r"<<[-~]?[ \t]*['\"]?[A-Za-z_][A-Za-z0-9_]*")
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
    "environment": ("cpus", "memory_mb", "storage_mb", "memory", "storage", "gpus"),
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
    if any(path.casefold() in COMPOSE_FILES for path in files):
        raise AdmissionError("the reply must not hold a docker-compose.yaml; a task is one container")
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
    if ESCAPE_DIRECTIVE.search(dockerfile):
        defects.append("the Dockerfile sets another escape character than the backslash")
    defects += [f"Dockerfile: {error}" for error in dockerfile_errors(dockerfile)]
    lines = dockerfile_lines(dockerfile)
    instructions = {line.split(None, 1)[0].upper() for line in lines if line}
    if "FROM" not in instructions or not instructions & SETUP_INSTRUCTIONS:
        defects.append("the Dockerfile needs FROM and one of RUN, COPY, ADD or ENV")
    # The agent's container has no network, so the image must carry what Terminus 2 needs to run in it.
    if not any("tmux" in line for line in lines):
        defects.append("the Dockerfile does not install tmux, which the agent needs inside the container")
    context = [path.removeprefix("environment/") for path in files if path.startswith("environment/")]
    defects += [
        f"Dockerfile: COPY {source!r} names no file under environment/ (a source is a path relative to environment/, "
        "and the file must be in the reply's environment)"
        for source in missing_copy_sources(dockerfile, context)
    ]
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
    lines: list[list[str]] = []
    is_continued = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        continues = stripped.endswith("\\")
        body = stripped[:-1].rstrip() if continues else stripped
        if is_continued and lines:
            lines[-1].append(body)
        else:
            lines.append([body])
        is_continued = continues
    return [" ".join(filter(None, parts)) for parts in lines]


def dockerfile_errors(text: str) -> list[str]:
    """The lines that the classic Docker parser rejects: each begins with no instruction."""
    hint = " (a heredoc body: the classic parser reads it as instructions)" if HEREDOC_PATTERN.search(text) else ""
    return [
        f"{line[:90]}{hint}"
        for line in dockerfile_lines(text)
        if not line or line.split(None, 1)[0].upper() not in DOCKER_INSTRUCTIONS
    ]


def copy_sources(line: str) -> list[str]:
    """The sources that a COPY or ADD instruction reads from the build context, as Docker splits them; empty for a COPY
    from another stage."""
    words = line.split(None, 1)
    # A line that holds a backslash alone leaves an empty instruction.
    if len(words) < 2 or words[0].upper() not in ("COPY", "ADD"):
        return []
    keyword, rest = words
    # The flags, such as --chown, come before both forms of the sources.
    flags = COPY_FLAGS.match(rest).group()
    if keyword.upper() == "COPY" and any(flag.startswith("--from=") for flag in flags.split()):
        return []
    rest = rest.removeprefix(flags)
    # A line that starts with "[" and is no JSON list of texts is a list of words, such as [abc].txt.
    words = [word.replace('"', "").replace("'", "") for word in rest.split()]
    if rest.startswith("["):
        try:
            listed = json.loads(rest)
        except (ValueError, RecursionError):
            pass
        else:
            words = listed if all(isinstance(word, str) for word in listed) else words
    # Only ADD downloads a URL.
    is_url = keyword.upper() == "ADD"
    return [source for source in words[:-1] if not (is_url and source.startswith(("http://", "https://")))]


def missing_copy_sources(dockerfile: str, context: Sequence[str]) -> list[str]:
    """The COPY and ADD sources that name nothing in ``context``, the paths of the files of the build context. A source
    outside the context names nothing. ``AdmissionError`` for more than ``MAX_WILDCARD_SOURCES``."""
    # Docker reads each source from the root of the context, with or without a slash before it.
    known = {"."}
    for name in context:
        parts = name.split("/")
        known.update("/".join(parts[:depth]) for depth in range(1, len(parts) + 1))
    split_names = [name.split("/") for name in known]
    missing = []
    wildcard_count = 0
    for line in dockerfile_lines(dockerfile):
        for source in copy_sources(line):
            path = posixpath.normpath(source).lstrip("/") or "."
            if any(character in path for character in "*?["):
                wildcard_count += 1
                if wildcard_count > MAX_WILDCARD_SOURCES:
                    raise AdmissionError(f"the Dockerfile copies more than {MAX_WILDCARD_SOURCES} wildcards")
                # A wildcard of Docker matches no slash, and negates a set with ^.
                patterns = path.replace("[^", "[!").split("/")
                is_present = len(path) <= MAX_WILDCARD_CHARS and any(
                    len(parts) == len(patterns) and all(map(fnmatch.fnmatchcase, parts, patterns))
                    for parts in split_names
                )
            else:
                is_present = path in known
            if not is_present:
                missing.append(source)
    return missing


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
