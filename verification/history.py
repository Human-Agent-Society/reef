"""Index every reachable change. Test-name matches are leads, never proof of coverage."""

import argparse
import ast
import csv
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote, unquote
from xml.etree import ElementTree

FIX = re.compile(r"^[* -]*fix(?:\([^)]*\))?!?:", re.IGNORECASE | re.MULTILINE)
OTHER = re.compile(
    r"\b(?:bugs?|fix(?:es|ed|ing)?|regressions?|wrong|incorrect|prevent|avoid|stale|retries|retry|"
    r"preserve|keep|reject|refuse|restore|recover|overflow\w*|crash\w*|deadlock\w*|race|stop|ensure|"
    r"allow|handle|repair|correct|do not|never)\b",
    re.IGNORECASE,
)
CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?)\s+#(\d+)", re.IGNORECASE)
TEST = re.compile(r"(?:async )?def (test_\w+)\(")
REFERENCE = re.compile(r"^[ \t]*# Fixes:(.*)$", re.MULTILINE)
FIX_LIST = re.compile(r"[0-9a-f]{9}(?:, [0-9a-f]{9})*")


def generated(test: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Recognize direct Hypothesis use, locally invoked properties and Cartesian enumeration."""

    def given(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        return any(
            isinstance(decorator, ast.Call) and ast.unparse(decorator.func) in ("given", "hypothesis.given")
            for decorator in function.decorator_list
        )

    if given(test):
        return True
    local = {
        node.name for node in test.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and given(node)
    }
    for statement in test.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(statement):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in local:
                return True
            if (
                isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and ast.unparse(node.iter.func) in ("itertools.product", "product")
            ):
                return True
    return False


def property_references(file: Path, source: str) -> dict[str, list[str]]:
    """Bind a history link to the next generated test, even on shallow CI checkouts."""
    functions = {}
    for node in ast.parse(source, filename=str(file)).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test_"):
            first = node.decorator_list[0] if node.decorator_list else node
            functions[first.lineno - 1] = node
    links = defaultdict(list)
    for lineno, line in enumerate(source.splitlines(), 1):
        match = REFERENCE.match(line)
        if not match:
            continue
        refs = match[1].strip()
        if not FIX_LIST.fullmatch(refs):
            raise ValueError(f"{file}:{lineno}: expected nine-character hexadecimal commit prefixes separated by ', '")
        test = functions.get(lineno)
        if test is None or not generated(test):
            raise ValueError(f"{file}:{lineno}: a fix link must directly precede a generated test")
        for ref in refs.split(", "):
            links[ref].append(f"{file}::{test.name}")
    return links


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], encoding="utf-8", errors="replace")


def test_changes(ref: str) -> dict[str, set[str]]:
    """Match added definitions and diff hunk headers, including edits to older tests."""
    names: dict[str, set[str]] = defaultdict(set)
    patch = git("log", ref, "--format=REV %H", "--unified=0", "--no-ext-diff", "-p", "--", "tests/*.py")
    for line in patch.splitlines():
        if line.startswith("REV "):
            revision = line[4:]
        elif line.startswith(("+", "@@")) and (match := TEST.search(line)):
            names[revision].add(match[1])
    return names


BASELINE = "830c203ab429d891e127ab0a6b916b786534c2aa"


def linked_properties() -> dict[str, list[str]]:
    """Include in-place extensions to regression tests as well as dedicated property modules."""
    properties = defaultdict(list)
    for root in (Path("tests"), Path("verification/retired")):
        for file in sorted(root.rglob("test_*.py")):
            if "data" in file.parts:
                continue
            source = file.read_text(encoding="utf-8")
            if "# Fixes:" in source:
                for ref, nodes in property_references(file, source).items():
                    properties[ref].extend(nodes)
    for script in sorted(Path("docs/site/scripts").glob("*.test.mjs")):
        lines = script.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if not line.startswith("// Fixes:"):
                continue
            refs = line.removeprefix("// Fixes:").strip()
            if not FIX_LIST.fullmatch(refs) or i + 1 == len(lines) or not lines[i + 1].startswith('test("'):
                raise ValueError(f"{script}:{i + 1}: invalid fix list or missing Node test")
            for ref in refs.split(", "):
                title = lines[i + 1].split('"')[1]
                properties[ref].append(f"{script}::{quote(title)}")
    return properties


def check_history(properties: dict[str, list[str]]) -> None:
    """Require every fix title through the audited base and verify all references against Git."""
    titles = git("log", BASELINE, "--format=%H%x09%s").splitlines()
    required = {line[:9] for line in titles if FIX.match(line.partition("\t")[2])}
    if missing := required.difference(properties):
        raise ValueError(f"Historical fixes without a property: {sorted(missing)}")
    hashes = Counter(line[:9] for line in git("rev-list", "HEAD").splitlines())
    if unknown := sorted(ref for ref in properties if hashes[ref] != 1):
        raise ValueError(f"Unknown or ambiguous property references: {unknown}")
    print(f"Verified {len(required)} fix titles and {len(properties) - len(required)} additional references.")


def check_results(properties: dict[str, list[str]], reports: list[Path], *, require_generated: bool = False) -> None:
    """CI runs Node separately. Every linked Python test must pass, including all collected variations."""
    pending = set()
    for nodes in properties.values():
        for node in nodes:
            file, name = node.split("::", 1)
            if file.endswith(".py"):
                pending.add((file[:-3].replace("/", "."), name))
    covered = pending.copy()
    failed = set()
    for report in reports:
        for case in ElementTree.parse(report).iter("testcase"):
            key = case.get("classname"), case.get("name", "").partition("[")[0]
            if key not in covered:
                continue
            passed = all(case.find(tag) is None for tag in ("skipped", "failure", "error"))
            if not passed or (require_generated and not generated_examples(case)):
                failed.add(key)
            else:
                pending.discard(key)
    if missing := pending | failed:
        requirement = " Each case needs at least two valid generated examples." if require_generated else ""
        raise ValueError(f"Linked tests missing, skipped or failed: {sorted(missing)}.{requirement}")


def generated_examples(case: ElementTree.Element) -> bool:
    """Require a single count from the property_runs plugin for this exact variation."""
    counts = case.findall("properties/property[@name='reef_generated']")
    if len(counts) != 1:
        return False
    value = counts[0].get("value", "")
    return value.isdecimal() and int(value) >= 2


def check_generated(nodes: set[str], report: Path) -> None:
    """Require passing Hypothesis results for every selected Python regression."""
    check_results({"regressions": list(nodes)}, [report], require_generated=True)


def check_required_modules(report: Path, modules: list[Path]) -> None:
    """Require each selected module and all its reported cases, including parametrized examples."""
    required = {str(path.with_suffix("")).replace("/", ".") for path in modules}
    seen = set()
    failed = set()
    for case in ElementTree.parse(report).iter("testcase"):
        name = case.get("classname", "")
        module = next((key for key in required if name == key or name.startswith(key + ".")), None)
        if module is None:
            continue
        seen.add(module)
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            failed.add((name, case.get("name", "")))
    if not required or failed or required - seen:
        raise ValueError(
            f"Required modules missing {sorted(required - seen)}, cases skipped or failed {sorted(failed)}"
        )


def invariant_nodes() -> list[str]:
    """Require the proof and finite-check functions even when they have no historical fix tag."""
    result = []
    for path in sorted(Path("tests").rglob("test_*.py")):
        if path.stem.endswith(("_invariants", "_proofs")) and "data" not in path.parts:
            result.extend(
                f"{path}::{test.name}"
                for test in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(test, ast.FunctionDef | ast.AsyncFunctionDef) and test.name.startswith("test_")
            )
    if not result:
        raise ValueError("No invariant checks found")
    return result


def check_node_results(properties: dict[str, list[str]], report: Path) -> None:
    """Match unique test titles. Older versions of the Node reporter omit filenames."""
    nodes = {node for group in properties.values() for node in group if ".mjs::" in node}
    titles = {unquote(node.split("::", 1)[1]) for node in nodes}
    if len(titles) != len(nodes):
        raise ValueError("Node properties must have distinct titles")
    counts: Counter[str] = Counter()
    for case in ElementTree.parse(report).iter("testcase"):
        title = case.get("name", "")
        if title in titles:
            if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
                raise ValueError(f"Node property did not pass: {title}")
            counts[title] += 1
    if missing := sorted(title for title in titles if counts[title] != 1):
        raise ValueError(f"Missing or repeated Node properties: {missing}")


def live_tests() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Uniquely named tests can follow a move. Renames need manual review."""
    names = defaultdict(list)
    for file in sorted(Path("tests").rglob("*.py")):
        if not (file.name.startswith("test_") or file.name.endswith("_test.py")) or "data" in file.parts:
            continue
        source = file.read_text(encoding="utf-8")
        for node in ast.parse(source).body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                for child in node.body:
                    if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) and child.name.startswith("test_"):
                        names[child.name].append(f"{file}::{node.name}::{child.name}")
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test_"):
                key = f"{file}::{node.name}"
                names[node.name].append(key)
    return names, linked_properties()


def inventory(ref: str, output: Path) -> None:
    changes = test_changes(ref)
    names, properties = live_tests()
    revisions = git("log", ref, "--format=%H%x00%s%x00%B%x1e").split("\x1e")
    with output.open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream, delimiter="\t")
        rows.writerow(["commit", "signal", "subject", "issue_refs", "properties", "replay_candidates", "unresolved"])
        for revision in revisions:
            if not revision.strip():
                continue
            sha, subject, message = revision.strip().split("\x00", 2)
            if FIX.match(subject):
                signal = "fix-title"
            elif FIX.search(message):
                signal = "fix-body"
            else:
                signal = "review" if OTHER.search(subject) else "other"
            matches = []
            unresolved = []
            for name in sorted(changes[sha]):
                if len(names[name]) == 1:
                    matches.append(names[name][0])
                else:
                    unresolved.append(name)
            rows.writerow(
                [
                    sha,
                    signal,
                    subject,
                    " ".join(sorted(set(CLOSES.findall(message)))),
                    " ".join(properties.pop(sha[:9], [])),
                    " ".join(matches),
                    " ".join(unresolved),
                ]
            )
    if properties:
        raise ValueError(f"Unknown fix references at {ref}: {sorted(properties)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--check", action="store_true", help="validate property annotations without Git history")
    parser.add_argument("--full", action="store_true", help="require every fix title from the audited Git history")
    parser.add_argument(
        "--junit", type=Path, action="append", help="require passing Python results from these reports"
    )
    parser.add_argument("--node-junit", type=Path, help="require passing Node results for every linked title")
    parser.add_argument("--required-report", type=Path, help="check all outcomes in the named test modules")
    parser.add_argument(
        "--modules", type=Path, nargs="+", help="required test modules relative to the repository root"
    )
    parser.add_argument("--nodes", action="store_true", help="list linked Python tests, one node per line")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.required_report or args.modules:
        if not args.required_report or not args.modules:
            parser.error("--required-report and --modules must be supplied together")
        check_required_modules(args.required_report, args.modules)
    elif args.check or args.full or args.junit or args.node_junit or args.nodes:
        links = linked_properties()
        if args.full:
            check_history(links)
        if args.junit:
            check_results({**links, "invariants": invariant_nodes()}, args.junit)
        if args.node_junit:
            check_node_results(links, args.node_junit)
        if args.nodes:
            for name in sorted({name for nodes in links.values() for name in nodes if ".py::" in name}):
                print(name)
    elif args.output is None:
        parser.error("an output path is required for the inventory")
    else:
        inventory(args.ref, args.output)
