"""Check the map of the code, ``reef/README.md``, against the packages of ``reef/``, and draw its layer diagram.

The section "Packages" of ``reef/README.md`` has a ``###`` heading for each layer, followed by one sentence about the
layer. Below it, a list gives each package of the layer as ``- **`name/`**: text``, and a nested list gives each
direct subpackage as ``  - `name/`: text``. The check fails when:

- a package or a direct subpackage has no line, or a line names one that does not exist;
- a module imports a package of a higher layer, the ``reef`` facade, the CLI, ``recipes`` or ``tutorials``, at any
  scope;
- dependencies between logical packages form a cycle, including the nested HTTP adapters;
- an ``__init__.py`` under ``reef/`` has no docstring;
- the layer diagram is not the drawing of the section.

Run ``.venv/bin/python .github/scripts/check_codebase_structure.py --write`` to draw the diagram again.
"""

from __future__ import annotations

import argparse
import ast
import base64
import re
import sys
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from html import escape
from itertools import pairwise
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGE = Path("reef/README.md")
DIAGRAMS = {
    "light": Path("docs/assets/codebase-layers-light.svg"),
    "dark": Path("docs/assets/codebase-layers-dark.svg"),
}
COMMAND = ".venv/bin/python .github/scripts/check_codebase_structure.py --write"

# Top to bottom. A package imports from its own layer and from the layers below it.
LAYERS = ("Entry", "Control", "Domain", "Foundation")
# These HTTP adapters have their own ownership despite living beside the domain they expose.
SUBPACKAGE_LAYERS = {"control.api": "Entry", "inference.api": "Entry"}

LAYER_HEADING = re.compile(r"^### (?P<name>\S+)$")
PACKAGE_LINE = re.compile(r"^- \*\*`(?P<name>[a-z][a-z0-9_]*)/`\*\*: (?P<text>\S.*)$")
SUBPACKAGE_LINE = re.compile(r"^  - `(?P<name>[a-z][a-z0-9_]*)/`: (?P<text>\S.*)$")


@dataclass(frozen=True)
class Entry:
    """One line of the tree below a layer: a package or a subpackage, by its directory name, and its text."""

    name: str
    text: str


@dataclass(frozen=True)
class Package:
    """A package directly under ``reef/``: its line, and the lines of its direct subpackages in their tree order."""

    entry: Entry
    subpackages: tuple[Entry, ...]


@dataclass(frozen=True)
class Layer:
    """A layer of the tree: its name, its caption and its packages, in their tree order."""

    name: str
    caption: str
    packages: tuple[Package, ...]


@dataclass(frozen=True)
class Structure:
    """The layers of the tree, from the top layer to the bottom one."""

    layers: tuple[Layer, ...]


class PageFormatError(ValueError):
    """The page has no tree in the form that this check reads."""


def read_structure(text: str) -> Structure:
    """The layers, packages and subpackages of the section "Packages" of the page *text*."""
    lines = text.splitlines()
    try:
        start = lines.index("## Packages") + 1
    except ValueError:
        raise PageFormatError(f"{PAGE} has no section 'Packages'") from None
    end = next((index for index in range(start, len(lines)) if lines[index].startswith("## ")), len(lines))
    layers: list[tuple[str, list[str], list[tuple[Entry, list[Entry]]]]] = []
    for line in lines[start:end]:
        heading, package, subpackage = LAYER_HEADING.match(line), PACKAGE_LINE.match(line), SUBPACKAGE_LINE.match(line)
        if heading:
            layers.append((heading["name"], [], []))
        elif package and layers:
            layers[-1][2].append((Entry(package["name"], package["text"]), []))
        elif subpackage and layers and layers[-1][2]:
            layers[-1][2][-1][1].append(Entry(subpackage["name"], subpackage["text"]))
        elif line.startswith(("- ", "  - ")) and layers:
            raise PageFormatError(
                f"{PAGE}: write a package as '- **`name/`**: text' and a subpackage as '  - `name/`: text': {line!r}"
            )
        elif line and layers and not layers[-1][2]:
            layers[-1][1].append(line)
    if tuple(name for name, _, _ in layers) != LAYERS:
        raise PageFormatError(
            f"{PAGE}: the section 'Packages' must have the headings ### {', ### '.join(LAYERS)}, in this order"
        )
    return Structure(
        tuple(
            Layer(
                name,
                " ".join(caption).removesuffix("."),
                tuple(Package(entry, tuple(subs)) for entry, subs in packages),
            )
            for name, caption, packages in layers
        )
    )


def imported_modules(tree: ast.AST, package: str) -> list[str]:
    """The absolute module of every import in *tree*, at any scope; ``from a import b`` gives ``a.b``."""
    targets = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1])
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            targets.extend(f"{module}.{alias.name}" for alias in node.names)
    return targets


def package_owner(module: str, owners: set[str]) -> str:
    """Return the most specific logical owner of a Reef module or imported member.

    ``owners`` contains names relative to ``reef``. An unknown member of the public
    facade belongs to ``__init__``; nested adapter names match whole path components.
    """
    relative = module.removeprefix("reef.") if module.startswith("reef.") else ""
    matches = [owner for owner in owners if relative == owner or relative.startswith(owner + ".")]
    return max(matches, key=len) if matches else "__init__"


def dependency_cycles(root: Path) -> list[str]:
    """Report cycles between logical owners, retaining every cross-owner import and its source."""
    source = root / "reef"
    owners = {
        path.stem if path.is_file() else path.name
        for path in source.iterdir()
        if path.is_dir() or path.suffix == ".py"
    }
    owners.update(name for name in SUBPACKAGE_LAYERS if (source / name.replace(".", "/")).is_dir())
    graph: dict[str, set[str]] = {}
    sources: dict[tuple[str, str], list[str]] = {}
    for path in sorted(source.rglob("*.py")):
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        owner = package_owner(module, owners)
        graph.setdefault(owner, set())
        package = ".".join(path.parent.relative_to(root).parts)
        for target in imported_modules(ast.parse(path.read_text(encoding="utf-8")), package):
            if target != "reef" and not target.startswith("reef."):
                continue
            dependency = package_owner(target, owners)
            if dependency != owner:
                graph[owner].add(dependency)
                sources.setdefault((owner, dependency), []).append(f"{path.relative_to(root)} -> {target}")
    try:
        tuple(TopologicalSorter({owner: sorted(dependencies) for owner, dependencies in graph.items()}).static_order())
    except CycleError as error:
        cycle = error.args[1]
        details = [source for left, right in pairwise(cycle) for source in sources.get((right, left), [])]
        return [f"Reef package dependency cycle: {cycle}\n" + "\n".join(details)]
    return []


def check(root: Path) -> list[str]:
    """Every disagreement between the page at *root*, its diagrams and the packages under ``root / 'reef'``."""
    text = (root / PAGE).read_text(encoding="utf-8")
    try:
        structure = read_structure(text)
    except PageFormatError as error:
        return [str(error)]
    source = root / "reef"
    packages = {path.parent.name for path in source.glob("*/__init__.py")}
    listed = [package for layer in structure.layers for package in layer.packages]
    names = {package.entry.name for package in listed}
    errors = [f"reef/{name}/ is missing from {PAGE}" for name in sorted(packages - names)]
    errors.extend(f"{PAGE} names reef/{name}/, which is not a package" for name in sorted(names - packages))
    if len(names) != len(listed):
        errors.append(f"{PAGE} names one package twice")
    for package in listed:
        if package.entry.name not in packages:
            continue
        actual = {path.parent.name for path in (source / package.entry.name).glob("*/__init__.py")}
        named = {entry.name for entry in package.subpackages}
        errors.extend(f"{PAGE} is missing reef/{package.entry.name}/{name}/" for name in sorted(actual - named))
        errors.extend(
            f"{PAGE} names reef/{package.entry.name}/{name}/, which is not a subpackage"
            for name in sorted(named - actual)
        )
    layer_of = {
        package.entry.name: index for index, layer in enumerate(structure.layers) for package in layer.packages
    }
    layer_of.update(
        (name, LAYERS.index(layer)) for name, layer in SUBPACKAGE_LAYERS.items() if name.split(".")[0] in layer_of
    )
    owners = set(layer_of)
    for path in sorted(source.rglob("*.py")):
        relative = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if path.name == "__init__.py" and not ast.get_docstring(tree):
            errors.append(f"{relative} has no docstring: give the package's responsibility and contract")
        owner = package_owner(".".join(path.relative_to(root).with_suffix("").parts), owners)
        if owner not in layer_of:
            continue
        for target in imported_modules(tree, ".".join(path.parent.relative_to(root).parts)):
            if target.split(".")[0] in ("recipes", "tutorials"):
                errors.append(f"{relative} imports {target}: reef never imports a method or an example")
                continue
            if target != "reef" and not target.startswith("reef."):
                continue
            imported = package_owner(target, owners)
            if imported == "__init__":
                errors.append(f"{relative} imports {target}: import the owning module, not the reef facade or the CLI")
            elif imported in layer_of and layer_of[imported] < layer_of[owner]:
                errors.append(
                    f"{relative} imports {target}: {owner} ({LAYERS[layer_of[owner]]}) imports from "
                    f"{imported} ({LAYERS[layer_of[imported]]}), a higher layer"
                )
    errors.extend(dependency_cycles(root))
    for theme, diagram in DIAGRAMS.items():
        path = root / diagram
        if not path.exists() or path.read_text(encoding="utf-8") != render(structure, theme):
            errors.append(f"{diagram} is not the drawing of {PAGE}; run: {COMMAND}")
    return errors


THEMES = {
    "light": {
        "page": "#ffffff",
        "ink": "#1f2328",
        "muted": "#59636e",
        "line": "#d1d9e0",
        "box": "#f6f8fa",
        "arrow": "#818b98",
        "layers": ("#0969da", "#1a7f37", "#8250df", "#9a6700"),
    },
    "dark": {
        "page": "#0d1117",
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "line": "#3d444d",
        "box": "#151b23",
        "arrow": "#9198a1",
        "layers": ("#4493f8", "#3fb950", "#ab7df8", "#d29922"),
    },
}
# One family for all text: DM Sans, the text font of the docs site and of every diagram in docs/assets
# (docs/assets/render_architecture.py). The diagram embeds the font file, so that it looks the same everywhere.
FONT = "'DM Sans', ui-sans-serif, system-ui, sans-serif"
FONT_FILE = Path("docs/assets/fonts/DMSans-Variable-latin.woff2")
NAME_SIZE, PART_SIZE, CAPTION_SIZE = 14, 13, 13
# An upper bound of the mean glyph width of these fonts in lowercase names with '_' and '/', in em.
GLYPH_WIDTH = 0.62
MARGIN, BAND_PADDING, BOX_GAP, HEADER, LINE, GAP = 20, 16, 12, 36, 18, 34
BOXES_PER_ROW = 4


def subpackage_label(package: Package, entry: Entry) -> str:
    """Name a direct subpackage and its distinct logical layer, when it has one."""
    layer = SUBPACKAGE_LAYERS.get(f"{package.entry.name}.{entry.name}")
    return f"{entry.name}/ ({layer})" if layer is not None else f"{entry.name}/"


def render(structure: Structure, theme: str) -> str:
    """The SVG of the layer diagram of *structure*: one band for each layer, one box for each package."""
    font = base64.b64encode((REPO_ROOT / FONT_FILE).read_bytes()).decode()
    colors = THEMES[theme]
    packages = [package for layer in structure.layers for package in layer.packages]
    box_width = round(
        max(
            max(
                len(package.entry.name) * NAME_SIZE,
                max((len(subpackage_label(package, entry)) * PART_SIZE for entry in package.subpackages), default=0),
            )
            * GLYPH_WIDTH
            for package in packages
        )
        + 28
    )
    # At most BOXES_PER_ROW boxes side by side, so that the diagram stays legible at the width of a page.
    most = min(BOXES_PER_ROW, max(len(layer.packages) for layer in structure.layers))
    band_width = most * box_width + (most - 1) * BOX_GAP + 2 * BAND_PADDING
    width = band_width + 2 * MARGIN
    parts = []
    top = MARGIN
    for index, layer in enumerate(structure.layers):
        color = colors["layers"][index]
        rows = [
            layer.packages[start : start + BOXES_PER_ROW] for start in range(0, len(layer.packages), BOXES_PER_ROW)
        ]
        heights = [
            32 + (count := max((len(package.subpackages) for package in row), default=0)) * LINE + (6 if count else 0)
            for row in rows
        ]
        band_height = HEADER + sum(heights) + (len(rows) - 1) * BOX_GAP + BAND_PADDING
        parts.append(
            f'<rect x="{MARGIN}" y="{top}" width="{band_width}" height="{band_height}" rx="8" '
            f'fill="none" stroke="{color}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{MARGIN + BAND_PADDING}" y="{top + 24}" font-size="{CAPTION_SIZE}">'
            f'<tspan font-size="15" font-weight="600" fill="{color}">{escape(layer.name)}</tspan>'
            f'<tspan dx="10" fill="{colors["muted"]}">{escape(layer.caption)}</tspan></text>'
        )
        y = top + HEADER
        for row, box_height in zip(rows, heights, strict=True):
            left = MARGIN + (band_width - (len(row) * box_width + (len(row) - 1) * BOX_GAP)) // 2
            for position, package in enumerate(row):
                x = left + position * (box_width + BOX_GAP)
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{box_width}" height="{box_height}" rx="6" '
                    f'fill="{colors["box"]}" stroke="{colors["line"]}"/>'
                )
                parts.append(
                    f'<text x="{x + 14}" y="{y + 22}" font-size="{NAME_SIZE}" font-weight="600" '
                    f'fill="{colors["ink"]}">{escape(package.entry.name)}</text>'
                )
                parts.extend(
                    f'<text x="{x + 14}" y="{y + 44 + number * LINE}" font-size="{PART_SIZE}" '
                    f'fill="{colors["muted"]}">{escape(subpackage_label(package, entry))}</text>'
                    for number, entry in enumerate(package.subpackages)
                )
            y += box_height + BOX_GAP
        top += band_height
        if index < len(structure.layers) - 1:
            middle = MARGIN + band_width // 2
            parts.append(
                f'<path d="M{middle} {top + 6} V{top + GAP - 8} M{middle - 5} {top + GAP - 13} L{middle} {top + GAP - 7} '
                f'L{middle + 5} {top + GAP - 13}" fill="none" stroke="{colors["arrow"]}" stroke-width="1.5"/>'
            )
            parts.append(
                f'<text x="{middle + 12}" y="{top + GAP // 2 + 4}" font-size="12" '
                f'fill="{colors["arrow"]}">imports</text>'
            )
            top += GAP
    height = top + MARGIN
    title = "The packages of reef/ in four layers. A package imports from its own layer and the layers below."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="{FONT}" role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>@font-face{{font-family:'DM Sans';font-weight:100 1000;font-style:normal;"
        f"src:url(data:font/woff2;base64,{font}) format('woff2')}}</style>\n"
        f'<rect width="{width}" height="{height}" rx="10" fill="{colors["page"]}"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true", help="draw the layer diagram again")
    if parser.parse_args().write:
        try:
            structure = read_structure((REPO_ROOT / PAGE).read_text(encoding="utf-8"))
        except PageFormatError as error:
            print(error, file=sys.stderr)
            return 1
        for theme, diagram in DIAGRAMS.items():
            (REPO_ROOT / diagram).write_text(render(structure, theme), encoding="utf-8")
    errors = check(REPO_ROOT)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
