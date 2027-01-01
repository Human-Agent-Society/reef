"""How the AutoEnvScaling recipe reads the Dockerfile that an agent wrote. SPADE's recipe directory holds the same reader,
since a round's script can import neither Reef nor another recipe: these tests keep the two equal."""

from __future__ import annotations

import importlib
import random
import sys
import time
from collections.abc import Iterator, Mapping
from copy import deepcopy
from types import ModuleType
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from recipes.beta.autoenvscaling.recipe.src import admission
from tests.recipes.autoenvscaling.rounds import RECIPE
from tests.support.harbor_tasks import DOCUMENT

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


@pytest.fixture(scope="module")
def spade() -> ModuleType:
    """Import the second reader once, without leaving its recipe directory on the search path."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(SPADE))
        for name in ("designer", "experience"):
            patch.delitem(sys.modules, name, raising=False)
        try:
            return importlib.import_module("designer")
        finally:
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
def test_both_readers_agree_on_fixed_random_and_exact_wildcard_boundaries(spade: ModuleType) -> None:
    for name, dockerfile in DOCKERFILES.items():
        assert reading(admission, dockerfile) == reading(spade, dockerfile), name
    seen: set[str] = set()
    for dockerfile in random_dockerfiles(5000, seed=1):
        read = reading(admission, dockerfile)
        assert read == reading(spade, dockerfile), repr(dockerfile)
        seen.update(name for name, value in read.items() if value and value != [[]])
    # Each part of the reader found something in some of them.
    assert seen == {"lines", "errors", "sources", "missing", "escape"}

    for name in ("MAX_WILDCARD_SOURCES", "MAX_WILDCARD_CHARS", "COPY_FLAGS", "ESCAPE_DIRECTIVE", "HEREDOC_PATTERN"):
        assert getattr(admission, name) == getattr(spade, name), name
    assert admission.DOCKER_INSTRUCTIONS == spade.DOCKER_INSTRUCTIONS
    assert admission.SETUP_INSTRUCTIONS == spade.SETUP_INSTRUCTIONS
    limit = admission.MAX_WILDCARD_SOURCES
    for count in (limit - 1, limit, limit + 1):
        dockerfile = TMUX + "COPY " + "a* " * count + "/etc/"
        result = reading(admission, dockerfile)
        assert result == reading(spade, dockerfile)
        assert isinstance(result["missing"], str) is (count > limit)


@pytest.mark.property
def test_random_dockerfile_admission_is_independent_of_workspace_file_order() -> None:
    accepted = 0
    for dockerfile in random_dockerfiles(5000, seed=2):
        files = {"Dockerfile": dockerfile, "a.conf": "x"}
        refusal = refusal_of(files)
        assert refusal_of(dict(reversed(files.items()))) == refusal
        if not refusal:
            accepted += 1
            admitted = admission.task_files({**DOCUMENT, "environment": files})
            assert admitted["environment/a.conf"] == "x"
            assert admitted["environment/Dockerfile"].strip() == dockerfile.replace("\r\n", "\n").strip()
    assert 0 < accepted < 5000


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
def test_large_dockerfiles_stay_within_the_cpu_budget_and_leave_the_next_task_parseable(files: dict[str, str]) -> None:
    began = time.process_time()
    found = refusal_of(files)
    # Each takes less than a second of CPU. A reading in the square of the length takes hours.
    assert time.process_time() - began < 20

    simple = {"Dockerfile": TMUX + "COPY a.conf /etc/", "a.conf": "x"}
    assert refusal_of(simple) == ""
    assert refusal_of(files) == found
    assert refusal_of(simple) == ""


# Fixes: 66f3e2329
@pytest.mark.property
@given(
    st.sampled_from(("environment", "tests")),
    st.tuples(*(st.sampled_from((c, c.upper())) for c in "docker-compose.yaml")),
    st.lists(st.sampled_from(("conf", "a", "b", "environment", "nested")), min_size=1, max_size=3),
    st.text(alphabet="abc: {}\n", max_size=50),
)
@example("tests", tuple("DOCKER-COMPOSE.YAML"), ["nested", "environment"], "")
@example("environment", tuple("docker-compose.yaml"), ["a", "b"], "services: {}\n")
def test_only_the_root_compose_filename_is_reserved_in_any_case(section, letters, folders, content):
    name = "".join(letters)
    nested = "/".join([*folders, name])
    doc = deepcopy(DOCUMENT)
    doc[section][nested] = content
    assert admission.task_files(doc)[f"{section}/{nested}"] == doc[section][nested]
    doc[section][name] = doc[section].pop(nested)
    with pytest.raises(admission.AdmissionError, match=r"must not hold a docker-compose\.yaml"):
        admission.task_files(doc)


# Fixes: fa22c513e, e058de680, a9475d78a
@pytest.mark.property
@given(
    st.lists(st.text("abcxyz", min_size=1, max_size=8), min_size=1, max_size=6, unique=True),
    st.sampled_from((".", "_", "pkg/__", "_lib/.", ".config/_")),
    st.sampled_from(("COPY", "ADD", "copy --chmod=755")),
    st.data(),
)
def test_both_readers_check_every_source_including_hidden_and_underscore_files(
    spade, names, prefix, instruction, data
):
    sources = [prefix + name + ".py" for name in names]
    dockerfile = TMUX + instruction + " " + " ".join(sources) + " /app/\n"
    doc = deepcopy(DOCUMENT)
    context = doc["environment"]
    context["Dockerfile"] = dockerfile
    context.update(dict.fromkeys(sources, "pass\n"))
    files = admission.task_files(doc)
    assert all(files[f"environment/{name}"] == "pass\n" for name in sources)
    for reader in (admission, spade):
        assert reader.missing_copy_sources(dockerfile, list(context)) == []
    omitted = data.draw(st.sets(st.sampled_from(sources), min_size=1))
    for missing in omitted:
        del context[missing]
    for reader in (admission, spade):
        assert reader.missing_copy_sources(dockerfile, list(context)) == [name for name in sources if name in omitted]
    with pytest.raises(admission.AdmissionError, match="names no file"):
        admission.task_files(doc)
    context.update(dict.fromkeys(omitted, "restored"))
    restored = admission.task_files(doc)
    assert all(restored[f"environment/{name}"] == "restored" for name in omitted)
