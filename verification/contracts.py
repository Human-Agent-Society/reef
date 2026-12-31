"""Find review candidates without importing recipes. A guard can be weaker than its documentation."""

import argparse
import ast
import csv
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

CLAIM = re.compile(
    r"\b(?:must|never|always|invariant|exactly|only if|at (?:most|least)|cannot|"
    r"assumes?|requires?|unchanged|monotonic\w*|non-negative|idempotent|unique|in order|"
    r"positive (?:int|number)|finite (?:int|float|number))\b"
)


def candidates(node: ast.AST, owner: str = "") -> Iterator[tuple[int, str, str, str]]:
    if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        if not isinstance(node, ast.Module):
            owner = f"{owner}.{node.name}" if owner else node.name
        description = ast.get_docstring(node)
        if description:
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(description.split())):
                if CLAIM.search(sentence.lower()):
                    yield node.body[0].lineno, owner, "docstring", sentence
    if isinstance(node, ast.If) and isinstance(node.body[0], ast.Raise):
        yield node.lineno, owner, "rejection", f"if {ast.unparse(node.test)}: {ast.unparse(node.body[0])}"
    if isinstance(node, ast.Assert):
        yield node.lineno, owner, "assertion", ast.unparse(node)
    for child in ast.iter_child_nodes(node):
        yield from candidates(child, owner)


def write_inventory(output: Path) -> None:
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "reef/*.py", "recipes/*.py"], encoding="utf-8"
    ).split("\0")
    with output.open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream, delimiter="\t")
        rows.writerow(["path", "line", "owner", "kind", "candidate"])
        for name in filter(None, files):
            root = ast.parse(Path(name).read_bytes(), filename=name)
            for row in candidates(root):
                rows.writerow([name, *row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_inventory(parser.parse_args().output)
