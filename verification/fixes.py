"""Require a distinct new regression property for each declared fix in a Git range."""

import argparse
import ast
import json
import re
import subprocess
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from verification.history import FIX, check_generated, git

FIX_TITLE = re.compile(r"^(?:\[bug\]|(?:bug[ -]?fix|hotfix|fix(?:es|ed)?|bug)\b)", re.IGNORECASE)
FIX_ISSUE = re.compile(r"\bfix(?:es|ed)?\s+(?:[\w.-]+/[\w.-]+)?#\d+\b", re.IGNORECASE)


def declares_fix(title: str, body: str = "") -> bool:
    return bool(FIX_TITLE.match(title.strip()) or FIX_ISSUE.search(title) or FIX_ISSUE.search(body))


def revision(ref: str) -> str:
    return git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").strip()


def event_range(event: dict) -> tuple[str, str, bool]:
    """Use the submitted head, never the synthetic PR merge commit."""
    if "pull_request" in event:
        pr = event["pull_request"]
        bug = any(label["name"].casefold() == "bug" for label in pr["labels"])
        return pr["base"]["sha"], pr["head"]["sha"], bug or declares_fix(pr["title"], pr["body"] or "")
    if "before" in event:
        return event["before"], event["after"], False
    return event["inputs"].get("fix_base") or "HEAD^", "HEAD", False


def has_check(test: ast.FunctionDef) -> bool:
    """Discard obvious placeholders. CI also requires actual generated cases for each variant."""
    pending = list(reversed(test.body))
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return | ast.Raise) and node in test.body:
            return False
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            pending.extend(node.body if node.test.value else node.orelse)
            continue
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Assert):
            expr = node.test
            if (
                isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.Eq | ast.Is)
                and ast.dump(expr.left) == ast.dump(expr.comparators[0])
            ):
                continue
            if any(isinstance(part, ast.Name) for part in ast.walk(expr)):
                return True
        if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call) and ast.unparse(item.context_expr.func) == "pytest.raises"
            for item in node.items
        ):
            return True
    return False


def eligible_test(path: str) -> bool:
    test_path = Path(path)
    return test_path.match("test_*.py") and "data" not in test_path.parts


def read_blobs(blobs: Sequence[str]) -> dict[str, bytes]:
    unique = list(dict.fromkeys(blob for blob in blobs if blob.strip("0")))
    if not unique:
        return {}
    output = subprocess.run(
        ["git", "cat-file", "--batch"],
        input="\n".join(unique).encode("ascii") + b"\n",
        capture_output=True,
        check=True,
    ).stdout
    contents: dict[str, bytes] = {}
    offset = 0
    while offset < len(output):
        end = output.index(b"\n", offset)
        oid, kind, size_text = output[offset:end].decode("ascii").split()
        if kind != "blob":
            raise ValueError(f"Expected blob object for {oid}, got {kind}")
        start = end + 1
        size = int(size_text)
        contents[oid] = output[start : start + size]
        offset = start + size + 1
    return contents


def baseline_entries(base: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for record in git("ls-tree", "-r", "--full-tree", "-z", base, "--", "tests").split("\0"):
        if not record:
            continue
        meta, path = record.split("\t", 1)
        mode, kind, oid = meta.split()
        if kind == "blob" and mode != "120000" and eligible_test(path):
            entries.append((path, oid))
    return entries


def parse_properties(path: str, source: str | bytes) -> dict[str, str]:
    """Keep each comparison independent while sharing the parsing of unchanged Git blobs."""
    return dict(property_entries(path, source))


@lru_cache(maxsize=1024)
def property_entries(path: str, source: str | bytes) -> tuple[tuple[str, str], ...]:
    """Compare executable definitions without function names, comments or docstrings."""
    needle: str | bytes = b"given" if isinstance(source, bytes) else "given"
    if needle not in source:
        return ()
    tests = {}
    for test in ast.parse(source, filename=path).body:
        if not isinstance(test, ast.FunctionDef) or not test.name.startswith("test_"):
            continue
        decorators = [
            d
            for d in test.decorator_list
            if isinstance(d, ast.Call) and ast.unparse(d.func) in ("given", "hypothesis.given")
        ]
        if decorators and has_check(test):
            node = f"{path}::{test.name}"
            if node in tests:
                raise ValueError(f"Duplicate property {node}")
            if ast.get_docstring(test) is not None:
                test.body.pop(0)
            test.name = ""
            test.decorator_list = decorators
            tests[node] = ast.dump(test)
    return tuple(tests.items())


def properties(path: str, blob: str) -> dict[str, str]:
    """Compare executable definitions without function names, comments or docstrings."""
    if not blob.strip("0"):
        return {}
    return parse_properties(path, git("cat-file", "blob", blob))


def added(base: str, head: str) -> dict[str, str]:
    """Read both sides of changes from Git, including all baseline tests so copies cannot count as fixes."""
    before: dict[str, str] = {}
    after: dict[str, str] = {}
    changed_before: list[tuple[str, str]] = []
    changed_after: list[tuple[str, str]] = []
    raw = git("diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, head, "--", "tests/*.py")
    parts = raw.split("\0")[:-1]
    for header, path in zip(parts[::2], parts[1::2], strict=True):
        if not eligible_test(path):
            continue
        old_mode, new_mode, old, new, _ = header.split()
        if old_mode.lstrip(":") != "120000" and old.strip("0"):
            changed_before.append((path, old))
        if new_mode != "120000" and new.strip("0"):
            changed_after.append((path, new))
    base_files = baseline_entries(base)
    blobs = read_blobs([oid for _, oid in (*base_files, *changed_before, *changed_after)])
    before_paths = set()
    for path, oid in changed_before:
        before_paths.add(path)
        before.update(parse_properties(path, blobs[oid]))
    for path, oid in changed_after:
        after.update(parse_properties(path, blobs[oid]))
    existing = set(before.values())
    for path, oid in base_files:
        if path not in before_paths:
            existing.update(parse_properties(path, blobs[oid]).values())
    return {node: body for node, body in after.items() if node not in before and body not in existing}


def required(base: str, head: str, bug: bool = False) -> set[str]:
    base, head = revision(base), revision(head)
    start = git("merge-base", base, head).strip()
    changes = git("log", "--format=%H%x00%P%x00%s%x00%b", "-z", f"{base}..{head}").split("\0")[:-1]
    fixes = {}
    counts = {}
    fields = iter(changes)
    for ref, parents, title, body in zip(fields, fields, fields, fields, strict=True):
        # GitHub squash messages can retain several conventional commit titles as bullets.
        bullets = len(FIX.findall(body))
        if not bullets and not declares_fix(title, body):
            continue
        # A merge title may repeat the PR's description of the individual fixes.
        if " " in parents:
            bug = True
        else:
            fixes[ref] = parents
            counts[ref] = max(1, bullets)
    if not fixes and not bug:
        return set()

    live = added(start, head)
    # One fix can be tested in a separate commit. For multiple fixes each must introduce
    # its own property, still present at the tip. A squash receives the same range check.
    if len(fixes) <= 1:
        groups = {next(iter(fixes), "pull request"): set(live)}
    else:
        groups = {ref: added(parent, ref).keys() & live.keys() for ref, parent in fixes.items()}
    seen = set()
    for label, nodes in groups.items():
        fresh = {live[node] for node in nodes} - seen
        if len(fresh) < counts.get(label, 1):
            raise ValueError(
                f"{label} needs {counts.get(label, 1)} distinct new top-level @given test(s) "
                "with an assertion under tests/. "
                "See verification/README.md."
            )
        seen.update(fresh)
        print(f"Regression properties for {label}: {sorted(nodes)}")
    return set().union(*groups.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--event", type=Path)
    inputs.add_argument("--base")
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    change = event_range(json.loads(args.event.read_text())) if args.event else (args.base, "HEAD", False)
    nodes = required(*change)
    if args.junit and nodes:
        check_generated(nodes, args.junit)
    if args.output:
        with args.output.open("a") as output:
            print(f"fixes={str(bool(nodes)).lower()}", file=output)


if __name__ == "__main__":
    main()
