"""How the AutoEnvScaling recipe reads the Dockerfile that an agent wrote. SPADE's recipe directory holds the same reader,
since a round's script can import neither Reef nor another recipe: these tests keep the two equal."""

from __future__ import annotations

import importlib
import random
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from types import ModuleType
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.recipes.autoenvscaling.rounds import RECIPE
from tests.support.harbor_tasks import DOCUMENT

from recipes.beta.autoenvscaling.recipe.src import admission

SPADE = RECIPE.parents[1] / "spade" / "recipe" / "src"
TMUX = "FROM python:3.12-slim\nRUN apt-get install -y tmux\n"
CONTEXT = ["Dockerfile", "a.conf", "b c.conf", "conf/app/b.conf", "conf/b.txt"]
#: Dockerfiles that a reader can take wrongly. The random ones below are made of the same pieces.
DOCKERFILES = {
    "flags before the words": TMUX + "COPY --chown=1:1 --chmod=755 a.conf /etc/\n",
    "flags before a list": TMUX + 'COPY --chown=1:1 ["a.conf", "b c.conf", "x.conf", "/etc/"]\n',
    "tabs and quotes": TMUX + "copy\t\"a.conf\" 'conf/b.txt'\t/etc/\n",
    "a bracket that is a word": TMUX + "COPY [ab].conf [^xyz].conf [xyz].conf [^ab].conf [c /etc/\n",
    "a list that is no list of texts": TMUX + 'COPY ["a.conf", 1, "/etc/"]\n',
    "a list without an end": TMUX + "COPY " + "[" * 100_000 + "\n",
    "wildcards": TMUX + "COPY *.conf conf/*.txt *.txt */*/b.conf */*/b.txt co?f /etc/\n",
    "every spelling": TMUX
    + "COPY ././a.conf /a.conf conf conf/ conf/. ./conf//app/ conf/./app/b.conf conf/../a.conf . / /x/\n"
    + "ADD ../a.conf conf/../../a.conf .. ../*.conf b.conf conf/a.conf app /y/\n",
    "words that are no sources": TMUX + "COPY\nADD /a\n",
    "a stage and a URL": TMUX
    + "COPY --from=x /a /a\nADD --from=x b /a\nADD https://x.test/a y /a\nCOPY https://x.test/a /a\n",
    "an empty instruction": TMUX + "\\\n\\\nRUN true\n\\",
    "a comment in a continued line": TMUX + "RUN a && \\\n  # why\n\n  b\nCOPY \\\n a.conf \\\n /etc/\n",
    "another escape character": "# escape=`\n" + TMUX + "RUN echo \\\nCOPY x.conf /app/\n",
    "tmux in a comment": "FROM ubuntu:24.04\n# tmux\nRUN true\n",
    "FROM in a continued line": "RUN apt-get install tmux \\\nFROM ubuntu:24.04\n",
    "a heredoc": TMUX + "RUN cat <<EOF > /a\nhello\nEOF\n",
    "too many wildcards": TMUX + "COPY " + "*x " * 101 + "/x\n",
    "a long wildcard": TMUX + "COPY " + "*x" * 3000 + " /x\n",
}
PIECES = (
    *("FROM", "RUN", "COPY", "ADD", "copy", "ENV", "EOF", "#", "# escape=`", "<<EOF", "tmux"),
    *("--chown=1:1", "--from=x", "--", "a.conf", "x.conf", "conf/", "./conf//b.txt", "../a", "/", ".", "https://x/a"),
    *('["a.conf", "/x"]', '["a', "[", "]", "[[", "[^a]", "*", "?", "*.conf", "**/", '"', "'", ",", "1", "{", "$X"),
    *(
        " ",
        " ",
        " ",
        " ",
        "\t",
        "\n",
        "\n",
        "\n",
        "\\\n",
        "\\",
        "\r\n",
        "\x0b",
        "\x1c",
        "\x85",
        chr(0x2028),
        chr(0x3000),
        "é",
    ),
)


@pytest.fixture
def spade(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    with load_spade(monkeypatch) as module:
        yield module


@contextmanager
def load_spade(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """``designer.py`` of SPADE's recipe directory."""
    monkeypatch.syspath_prepend(str(SPADE))
    for name in ("designer", "experience"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("designer")
    for name in ("designer", "experience"):
        sys.modules.pop(name, None)


def reading(module: ModuleType, dockerfile: str) -> dict[str, Any]:
    """What ``module`` reads in ``dockerfile``."""
    try:
        missing: object = module.missing_copy_sources(dockerfile, CONTEXT)
    except ValueError as refusal:
        missing = str(refusal)
    return {
        "lines": module.dockerfile_lines(dockerfile),
        "errors": module.dockerfile_errors(dockerfile),
        "sources": [module.copy_sources(line) for line in module.dockerfile_lines(dockerfile)],
        "missing": missing,
        "escape": bool(module.ESCAPE_DIRECTIVE.search(dockerfile)),
    }


def random_dockerfiles(count: int, seed: int) -> Iterator[str]:
    draw = random.Random(seed)
    for _ in range(count):
        text = "".join(draw.choices(PIECES, k=draw.randrange(1, 40)))
        yield (TMUX if draw.random() < 0.7 else "") + text


def refusal_of(files: Mapping[str, str]) -> str:
    """Why a task with ``files`` in its environment is refused, or an empty text when it is one. Any other error fails
    the test."""
    try:
        admission.task_files({**DOCUMENT, "environment": dict(files)})
    except admission.AdmissionError as refusal:
        return str(refusal)
    return ""


@pytest.mark.property
def test_the_dockerfile_reads_as_in_the_recipe_directory_of_spade(spade: ModuleType) -> None:
    for name, dockerfile in DOCKERFILES.items():
        assert reading(admission, dockerfile) == reading(spade, dockerfile), name
    seen: set[str] = set()
    for dockerfile in random_dockerfiles(5000, seed=1):
        read = reading(admission, dockerfile)
        assert read == reading(spade, dockerfile), repr(dockerfile)
        seen.update(name for name, value in read.items() if value and value != [[]])
    # Each part of the reader found something in some of them.
    assert seen == {"lines", "errors", "sources", "missing", "escape"}


@pytest.mark.property
def test_a_random_dockerfile_is_a_task_or_a_refusal() -> None:
    refusals = [
        refusal_of({"Dockerfile": dockerfile, "a.conf": "x"}) for dockerfile in random_dockerfiles(5000, seed=2)
    ]
    assert 0 < refusals.count("") < len(refusals)


@pytest.mark.property
@pytest.mark.parametrize(
    ("name", "missing"),
    [
        ("flags before the words", []),
        ("flags before a list", ["x.conf"]),
        ("tabs and quotes", []),
        ("a bracket that is a word", ["[xyz].conf", "[^ab].conf", "[c"]),
        ("a list that is no list of texts", ["[a.conf,", "1,"]),
        ("a list without an end", []),
        ("wildcards", ["*.txt", "*/*/b.txt"]),
        ("every spelling", ["../a.conf", "conf/../../a.conf", "..", "../*.conf", "b.conf", "conf/a.conf", "app"]),
        ("words that are no sources", []),
        ("a stage and a URL", ["b", "y", "https://x.test/a"]),
        ("a comment in a continued line", []),
    ],
)
def test_a_copy_is_refused_for_the_sources_that_docker_does_not_find(name: str, missing: list[str], spade) -> None:
    for reader in (admission, spade):
        assert reader.missing_copy_sources(DOCKERFILES[name], CONTEXT) == missing


@pytest.mark.property
@pytest.mark.parametrize(
    ("name", "refusal"),
    [
        ("flags before the words", ""),
        ("tabs and quotes", ""),
        ("an empty instruction", "substantive task: Dockerfile: "),
        ("another escape character", "sets another escape character than the backslash"),
        ("tmux in a comment", "does not install tmux"),
        ("FROM in a continued line", "needs FROM"),
        ("too many wildcards", "copies more than 100 wildcards"),
    ],
)
def test_a_dockerfile_is_a_task_or_is_refused_with_the_reason(name: str, refusal: str) -> None:
    files = {"Dockerfile": DOCKERFILES[name], "a.conf": "x", "conf/b.txt": "x"}
    for context in (files, dict(reversed(files.items())), {**files, "docs/README": "notes"}):
        found = refusal_of(context)
        assert refusal in found and bool(refusal) == bool(found)


@pytest.mark.property
@pytest.mark.parametrize(
    "files",
    [
        {"Dockerfile": TMUX + "COPY " + "--a " * 1_000_000 + "a /b"},
        {"Dockerfile": TMUX + "RUN a \\\n" + "b\\\n" * 1_000_000 + "c"},
        {"Dockerfile": TMUX + "COPY " + "*a*b* " * 100 + "/x\n", **{f"a{number}": "" for number in range(10_000)}},
        {"Dockerfile": TMUX + "RUN a " + "<<" * 2_000_000},
    ],
    ids=("flags", "continued lines", "wildcards and files", "heredocs"),
)
def test_the_reading_of_a_long_dockerfile_takes_little_time(files: dict[str, str]) -> None:
    began = time.process_time()
    refusal_of(files)
    # Each takes less than a second of CPU. A reading in the square of the length takes hours.
    assert time.process_time() - began < 20


@pytest.mark.property
@pytest.mark.parametrize(
    ("section", "path"),
    [
        ("environment", "docker-compose.yaml"),
        ("environment", "Docker-Compose.yaml"),
        ("tests", "docker-compose.yaml"),
        ("tests", "DOCKER-COMPOSE.YAML"),
    ],
)
def test_a_compose_file_is_refused(section: str, path: str) -> None:
    document = {**DOCUMENT, "environment": dict(DOCUMENT["environment"]), "tests": dict(DOCUMENT["tests"])}
    for case in (path, path.lower(), path.upper(), path.swapcase()):
        for content in ("", "services:\n  main:\n    platform: linux/amd64\n"):
            document[section][case] = content
            with pytest.raises(admission.AdmissionError, match=r"must not hold a docker-compose\.yaml"):
                admission.task_files(document)
            del document[section][case]


@pytest.mark.property
def test_a_compose_file_below_a_directory_is_kept() -> None:
    # Only the file Harbor gives to Docker Compose, directly under environment/ or tests/, is refused.
    for prefix in ("conf", "a/b", "nested/environment"):
        assert refusal_of({"Dockerfile": TMUX, f"{prefix}/docker-compose.yaml": "services: {}\n"}) == ""


@pytest.mark.property
def test_the_readers_have_the_same_limits(spade: ModuleType) -> None:
    for name in ("MAX_WILDCARD_SOURCES", "MAX_WILDCARD_CHARS", "COPY_FLAGS", "ESCAPE_DIRECTIVE", "HEREDOC_PATTERN"):
        assert getattr(admission, name) == getattr(spade, name), name
    assert admission.DOCKER_INSTRUCTIONS == spade.DOCKER_INSTRUCTIONS
    assert admission.SETUP_INSTRUCTIONS == spade.SETUP_INSTRUCTIONS


# Fixes: 66f3e2329
@pytest.mark.unit
@given(
    st.sampled_from(("environment", "tests")),
    st.tuples(*(st.sampled_from((c, c.upper())) for c in "docker-compose.yaml")),
    st.integers(1, 3),
)
def test_only_the_root_compose_filename_is_reserved_in_any_case(section, letters, depth):
    name = "".join(letters)
    nested = "conf/" * depth + name
    doc = deepcopy(DOCUMENT)
    doc[section][nested] = "services: {}\n"
    assert admission.task_files(doc)[f"{section}/{nested}"] == doc[section][nested]
    doc[section][name] = doc[section].pop(nested)
    with pytest.raises(admission.AdmissionError, match=r"must not hold a docker-compose\.yaml"):
        admission.task_files(doc)


# Fixes: fa22c513e, e058de680, a9475d78a
@pytest.mark.unit
@given(
    st.lists(st.text("abcxyz", min_size=1, max_size=8), min_size=1, max_size=6, unique=True),
    st.sampled_from((".", "_", "pkg/__", "_lib/.", ".config/_")),
    st.sampled_from(("COPY", "ADD", "copy --chmod=755")),
)
def test_both_readers_check_every_source_including_hidden_and_underscore_files(names, prefix, instruction):
    sources = [prefix + name + ".py" for name in names]
    dockerfile = TMUX + instruction + " " + " ".join(sources) + " /app/\n"
    doc = deepcopy(DOCUMENT)
    context = doc["environment"]
    context["Dockerfile"] = dockerfile
    context.update(dict.fromkeys(sources, "pass\n"))
    files = admission.task_files(doc)
    assert all(files[f"environment/{name}"] == "pass\n" for name in sources)
    with pytest.MonkeyPatch.context() as patch, load_spade(patch) as designer:
        for reader in (admission, designer):
            assert reader.missing_copy_sources(dockerfile, list(context)) == []
        for missing in sources[::2]:
            del context[missing]
        for reader in (admission, designer):
            assert reader.missing_copy_sources(dockerfile, list(context)) == sources[::2]
        with pytest.raises(admission.AdmissionError, match="names no file"):
            admission.task_files(doc)
