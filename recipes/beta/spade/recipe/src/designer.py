"""The Environment Designer: what the model is asked for a Harbor task, and how its reply becomes one.

The files of ``prompts/`` hold the system prompt, the rules of a task and the form of the reply.
"""

import fnmatch
import hashlib
import json
import posixpath
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path

from experience import untrusted_text

PROMPTS = Path(__file__).with_name("prompts")
SYSTEM_PROMPT, RULES_TEXT, OUTPUT_TEXT = (
    (PROMPTS / name).read_text(encoding="utf-8").removesuffix("\n") for name in ("system.md", "rules.md", "output.md")
)
#: The characters of the grounding document that a prompt holds.
GROUNDING_CHARS = 6000
#: The opening fence of a block up to the brace of its object, and the last brace of the object with the closing fence.
#: A reply can have 1,000,000 bytes, so no two repeats in a row may take the same characters: the time of such a search
#: grows with the square of the text.
BLOCK_START = re.compile(r"^[ \t]*```[^\n{]*(?:\n[ \t]*)?\{", re.MULTILINE)
BLOCK_END = re.compile(r"\}[ \t]*(?:\r?\n[ \t]*)?```")
FILE_PATTERN = re.compile(r"^\.?[A-Za-z0-9_][A-Za-z0-9._-]{0,99}(/\.?[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){0,3}$")
MIN_INSTRUCTION_CHARS = 80
REWARD_PATHS = ("/logs/verifier/reward.txt", "/logs/verifier/reward.json")
SETUP_INSTRUCTIONS = {"RUN", "COPY", "ADD", "ENV"}
DOCKER_INSTRUCTIONS = SETUP_INSTRUCTIONS | {
    "FROM",
    "CMD",
    "LABEL",
    "MAINTAINER",
    "EXPOSE",
    "ENTRYPOINT",
    "VOLUME",
    "USER",
    "WORKDIR",
    "ARG",
    "ONBUILD",
    "STOPSIGNAL",
    "HEALTHCHECK",
    "SHELL",
}
COPY_FLAGS = re.compile(r"(?:--\S*\s+)*")
#: The most COPY and ADD sources with a wildcard that a Dockerfile may have, and the most characters of one, as of a path
#: on Linux. Each one is compared with every file.
MAX_WILDCARD_SOURCES = 100
MAX_WILDCARD_CHARS = 4096
#: A directive that makes another character than the backslash continue a line, which ``dockerfile_lines`` does not read.
ESCAPE_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*escape[ \t]*=[ \t]*[^\\\s]", re.MULTILINE | re.IGNORECASE)
HEREDOC_PATTERN = re.compile(r"<<[-~]?[ \t]*['\"]?[A-Za-z_][A-Za-z0-9_]*")
SCAFFOLD_LINES = {
    "Dockerfile": "Install or copy over any environment dependencies here",
    "solution/solve.sh": "Use this file to solve the task",
}
#: The file of a task that holds the Designer's hint. Harbor never gives ``solution/`` to the agent.
HINT_FILE = "solution/hint.txt"
#: ``task.toml`` of each task. The agent's container has no network, and the verifier reads what only root can.
TASK_TOML = """\
version = "1.0"

[metadata]
{metadata}

[agent]
timeout_sec = 900

[verifier]
timeout_sec = 300
user = "root"

[environment]
cpus = 1
memory_mb = 2048
storage_mb = 2048
gpus = 0
network_mode = "no-network"
"""


class ReplyRefusedError(ValueError):
    """The Designer's reply holds no usable task."""


def designer_prompt(
    description: str, *, skill: str | None, difficulty: str, turn_limit: int, experience: str, grounding: str
) -> str:
    """The user turn of one Designer call: the target, the experience section, the grounding, the rules, the output."""
    target = description.strip() if skill is None else f"{skill} ({description.strip()})"
    parts = [
        f"Create ONE Harbor task, a container with files, an instruction and a verifier, that tests: {target}.",
        (
            f"DIFFICULTY: {difficulty}. The agent has at most {turn_limit} turns; a careful agent finishes in fewer, a "
            "careless one fails."
        ),
        experience.strip(),
    ]
    if grounding.strip():
        document = grounding.strip()
        dropped = len(document) - len(document[:GROUNDING_CHARS])
        # Said outside the fence, so it is the prompt speaking and not the document.
        cut = (
            f" The document did not fit: the last {dropped} of its {len(document)} characters were cut, so it ends "
            "mid way."
            if dropped
            else ""
        )
        parts.append(
            "GROUNDING: the environment must make the agent execute a technique or operate a system from this "
            f"document. Never mention the document in the environment's text.{cut}\n"
            + untrusted_text(document[:GROUNDING_CHARS], "reference document")
        )
    return "\n\n".join([*parts, RULES_TEXT.format(turn_limit=turn_limit), OUTPUT_TEXT])


def task_files(reply: str) -> dict[str, str]:
    """The files of the task in ``reply``, by path, without ``task.toml``. ``ReplyRefusedError`` says why the reply
    holds no task: its form, or a check that a task of substance passes."""
    # Without a closing fence after the first block's brace, no later block has one either.
    start = BLOCK_START.search(reply)
    end = None if start is None else BLOCK_END.search(reply, start.end())
    if start is None or end is None:
        raise ReplyRefusedError(
            "the reply holds no ```json block with an object" if reply.strip() else "the reply is empty"
        )
    try:
        # strict=False: a model writes real line breaks inside the file strings as often as escaped ones.
        document = json.loads(reply[start.end() - 1 : end.start() + 1], strict=False)
    except (ValueError, RecursionError) as exc:
        raise ReplyRefusedError(f"the ```json block is not valid JSON: {exc}") from exc
    unknown = sorted(set(document) - {"instruction", "environment", "tests", "solution", "hint"})
    if unknown:
        raise ReplyRefusedError(f"the reply carries keys the task has no place for: {', '.join(unknown)}")
    files = {"instruction.md": checked_text(document.get("instruction"), "instruction").strip() + "\n"}
    hint = None if document.get("hint") is None else checked_text(document["hint"], "hint")
    for label in ("environment", "tests", "solution"):
        files |= {f"{label}/{path}": text for path, text in checked_files(document.get(label), label).items()}
    for label, required in (("environment", "Dockerfile"), ("tests", "test.sh"), ("solution", "solve.sh")):
        if not files.get(f"{label}/{required}", "").strip():
            raise ReplyRefusedError(f"the reply's {label} must hold a non-empty {required}")
    if any(path.casefold() in ("environment/docker-compose.yaml", "tests/docker-compose.yaml") for path in files):
        # Harbor gives it to Docker Compose on the machine that runs the trial, where it can mount any directory of it.
        raise ReplyRefusedError("the reply must not hold a docker-compose.yaml; a task is one container")
    if HINT_FILE in files:
        raise ReplyRefusedError("the reply's solution must not name hint.txt; the hint has its own key")
    if hint is not None:
        files[HINT_FILE] = " ".join(hint.split()) + "\n"
    errors = task_errors(files)
    if errors:
        raise ReplyRefusedError("the reply is not a substantive task: " + "; ".join(errors))
    return files


def checked_text(value: object, label: str) -> str:
    """Non-empty text that encodes as UTF-8, with its line ends folded."""
    if not isinstance(value, str) or not value.strip():
        raise ReplyRefusedError(f"the reply's {label} must be non-empty text")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ReplyRefusedError(f"the reply's {label} is not valid text: {exc}") from exc
    return value.replace("\r\n", "\n")


def checked_files(value: object, label: str) -> dict[str, str]:
    """A mapping of relative file paths to text, at most four levels deep, that no file system folds together."""
    if not isinstance(value, dict):
        raise ReplyRefusedError(f"the reply's {label} must be an object of file paths to text")
    files: dict[str, str] = {}
    # Each path and directory of the files, by the name that a case folding, normalizing file system keeps.
    spelled: dict[str, tuple[str, bool]] = {}
    for path, text in value.items():
        if not FILE_PATTERN.fullmatch(path) or ".." in path.split("/"):
            raise ReplyRefusedError(f"the reply's {label} names a file the task cannot hold: {path!r}")
        if not isinstance(text, str):
            raise ReplyRefusedError(f"the reply's {label}/{path} must be text")
        parts = path.split("/")
        for depth in range(1, len(parts) + 1):
            name, is_file = "/".join(parts[:depth]), depth == len(parts)
            folded = unicodedata.normalize("NFC", name).casefold()
            if spelled.setdefault(folded, (name, is_file)) != (name, is_file):
                raise ReplyRefusedError(f"the reply's {label} names {path!r} twice, under a spelling that folds")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ReplyRefusedError(f"the reply's {label}/{path} is not valid text: {exc}") from exc
        files[path] = text.replace("\r\n", "\n")
    return files


def task_errors(files: Mapping[str, str]) -> list[str]:
    """Why ``files`` are no task of substance; empty when they are one."""
    errors = []
    if len(files["instruction.md"].strip()) < MIN_INSTRUCTION_CHARS:
        errors.append(f"the instruction has fewer than {MIN_INSTRUCTION_CHARS} characters")
    dockerfile, solution = files["environment/Dockerfile"], files["solution/solve.sh"]
    if ESCAPE_DIRECTIVE.search(dockerfile):
        errors.append("the Dockerfile sets another escape character than the backslash")
    errors += [f"Dockerfile: {error}" for error in dockerfile_errors(dockerfile)]
    lines = dockerfile_lines(dockerfile)
    instructions = {line.split(None, 1)[0].upper() for line in lines if line}
    if "FROM" not in instructions or not instructions & SETUP_INSTRUCTIONS:
        errors.append("the Dockerfile needs FROM and one of RUN, COPY, ADD or ENV")
    # The agent's container has no network, so the image must carry what Terminus 2 needs to run in it.
    if not any("tmux" in line for line in lines):
        errors.append("the Dockerfile does not install tmux, which the agent needs inside the container")
    context = [path.removeprefix("environment/") for path in files if path.startswith("environment/")]
    errors += [
        f"Dockerfile: COPY {source!r} names no file under environment/ (a source is a path relative to environment/, "
        "and the file must be in the reply's environment)"
        for source in missing_copy_sources(dockerfile, context)
    ]
    if not [line for line in solution.splitlines() if line.strip() and not line.lstrip().startswith("#")]:
        errors.append("solution/solve.sh has no command")
    tests = "".join(text for path, text in files.items() if path.startswith("tests/"))
    if not any(path in tests for path in REWARD_PATHS):
        errors.append("no file under tests/ names /logs/verifier/reward.txt or reward.json")
    for name, text in (("Dockerfile", dockerfile), ("solution/solve.sh", solution)):
        if SCAFFOLD_LINES[name] in text:
            errors.append(f"an untouched scaffold line in {name}: {SCAFFOLD_LINES[name]!r}")
    return errors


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
    outside the context names nothing. ``ReplyRefusedError`` for more than ``MAX_WILDCARD_SOURCES``."""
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
                    raise ReplyRefusedError(f"the Dockerfile copies more than {MAX_WILDCARD_SOURCES} wildcards")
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


def task_name(generation: int, index: int, skill: str | None) -> str:
    """The name of the task of one proposal."""
    name = f"harbor-{generation:05d}-{index:03d}"
    return name if skill is None else f"{name}-{skill}"


def write_task(
    files: Mapping[str, str], parent: Path, *, generation: int, index: int, skill: str | None, difficulty: str
) -> Path:
    """Write the task of one proposal below ``parent``, and return its directory."""
    directory = parent / task_name(generation, index, skill)
    # The generation, the index, the skill and the difficulty are numbers and checked words: they need no escape.
    metadata = [f"generation = {generation}", "step = 0", f"index = {index}"]
    metadata += [] if skill is None else [f'skill = "{skill}"']
    toml = TASK_TOML.format(metadata="\n".join([*metadata, f'difficulty = "{difficulty}"']))
    for path, text in {"task.toml": toml, **files}.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(text.encode("utf-8"))
    return directory


def content_hash(files: Mapping[str, str]) -> str:
    """Sixteen hex digits over the task's files without the hint: two tasks with one hash are the same."""
    digest = hashlib.sha256()
    for path in sorted(set(files) - {HINT_FILE}):
        digest.update(f"\0{path}\0".encode())
        digest.update(files[path].encode("utf-8"))
    return digest.hexdigest()[:16]
