"""Check the map of the code, ``reef/README.md``, against the packages of ``reef/``, and draw its layer diagram.

The section "Packages" of ``reef/README.md`` holds a tree in a ``text`` block: each layer, each package under
``reef/`` in its layer, and each direct subpackage under its package, with one line of text for each. The check fails
when:

- a package or a direct subpackage has no line, or a line names one that does not exist;
- a module imports a package of a higher layer, the ``reef`` facade, the CLI, ``recipes`` or ``tutorials``, at any
  scope;
- an ``__init__.py`` under ``reef/`` has no docstring;
- the tree is not aligned, or the layer diagram is not the drawing of the tree.

Run ``.venv/bin/python .github/scripts/check_codebase_structure.py --write`` to align the tree and draw the diagram
again.
"""

from __future__ import annotations

import argparse
import ast
import base64
import re
import sys
from dataclasses import dataclass
from html import escape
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

TREE_LINE = re.compile(r"^(?P<indent> *)(?P<name>\S+) {2,}(?P<text>\S.*)$")
PACKAGE_NAME = re.compile(r"^(?P<name>[a-z][a-z0-9_]*)/$")
# The indent of a layer, a package and a subpackage in the tree.
LAYER_INDENT, PACKAGE_INDENT, SUBPACKAGE_INDENT = 2, 4, 6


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


def tree_block(text: str) -> tuple[int, int]:
    """The line numbers of the first line inside the ``text`` block of the section "Packages", and of its fence."""
    lines = text.splitlines()
    try:
        section = lines.index("## Packages")
        start = lines.index("```text", section) + 1
        end = lines.index("```", start)
    except ValueError:
        raise PageFormatError(f"{PAGE}: the section 'Packages' must hold the tree in a ```text block") from None
    return start, end


def read_structure(text: str) -> Structure:
    """The tree of the page *text*."""
    start, end = tree_block(text)
    lines = text.splitlines()[start:end]
    if not lines or lines[0] != "reef/":
        raise PageFormatError(f"{PAGE}: the tree must start with the line 'reef/'")
    layers: list[tuple[str, str, list[tuple[Entry, list[Entry]]]]] = []
    for line in lines[1:]:
        match = TREE_LINE.match(line)
        if match is None:
            raise PageFormatError(f"{PAGE}: a line of the tree must be a name, two spaces or more, and text: {line!r}")
        indent, name, line_text = len(match["indent"]), match["name"], match["text"]
        if indent == LAYER_INDENT:
            layers.append((name, line_text, []))
            continue
        directory = PACKAGE_NAME.match(name)
        if directory is None:
            raise PageFormatError(f"{PAGE}: a package of the tree is a directory name with a '/': {line!r}")
        if indent == PACKAGE_INDENT and layers:
            layers[-1][2].append((Entry(directory["name"], line_text), []))
        elif indent == SUBPACKAGE_INDENT and layers and layers[-1][2]:
            layers[-1][2][-1][1].append(Entry(directory["name"], line_text))
        else:
            raise PageFormatError(f"{PAGE}: a layer has 2 spaces of indent, a package 4 and a subpackage 6: {line!r}")
    if tuple(name for name, _, _ in layers) != LAYERS:
        raise PageFormatError(f"{PAGE}: the tree must have the layers {', '.join(LAYERS)}, in this order")
    return Structure(
        tuple(
            Layer(name, caption, tuple(Package(entry, tuple(subpackages)) for entry, subpackages in packages))
            for name, caption, packages in layers
        )
    )


def tree_text(structure: Structure) -> str:
    """The aligned tree of *structure*: the text of every line starts in one column."""
    lines = []
    for layer in structure.layers:
        lines.append((LAYER_INDENT, layer.name, layer.caption))
        for package in layer.packages:
            lines.append((PACKAGE_INDENT, f"{package.entry.name}/", package.entry.text))
            lines.extend((SUBPACKAGE_INDENT, f"{entry.name}/", entry.text) for entry in package.subpackages)
    column = max(indent + len(name) for indent, name, _ in lines) + 3
    return "\n".join(
        ["reef/"] + [f"{' ' * indent}{name}".ljust(column) + line_text for indent, name, line_text in lines]
    )


def aligned_page(text: str) -> str:
    """The page *text* with its tree aligned."""
    start, end = tree_block(text)
    lines = text.splitlines(keepends=True)
    return "".join(lines[:start]) + tree_text(read_structure(text)) + "\n" + "".join(lines[end:])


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
    errors = [f"reef/{name}/ has no line in the tree of {PAGE}" for name in sorted(packages - names)]
    errors.extend(
        f"the tree of {PAGE} names reef/{name}/, which is not a package" for name in sorted(names - packages)
    )
    if len(names) != len(listed):
        errors.append(f"the tree of {PAGE} names one package twice")
    for package in listed:
        if package.entry.name not in packages:
            continue
        actual = {path.parent.name for path in (source / package.entry.name).glob("*/__init__.py")}
        named = {entry.name for entry in package.subpackages}
        errors.extend(
            f"the tree of {PAGE} has no line for reef/{package.entry.name}/{name}/" for name in sorted(actual - named)
        )
        errors.extend(
            f"the tree of {PAGE} names reef/{package.entry.name}/{name}/, which is not a subpackage"
            for name in sorted(named - actual)
        )
    layer_of = {
        package.entry.name: index for index, layer in enumerate(structure.layers) for package in layer.packages
    }
    for path in sorted(source.rglob("*.py")):
        relative = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if path.name == "__init__.py" and not ast.get_docstring(tree):
            errors.append(f"{relative} has no docstring: give the package's responsibility and contract")
        owner = path.relative_to(source).parts[0]
        if owner not in layer_of:
            continue
        for target in imported_modules(tree, ".".join(path.parent.relative_to(root).parts)):
            if target.split(".")[0] in ("recipes", "tutorials"):
                errors.append(f"{relative} imports {target}: reef never imports a method or an example")
                continue
            if target != "reef" and not target.startswith("reef."):
                continue
            imported = target.split(".")[1] if target.startswith("reef.") else ""
            if imported not in packages:
                errors.append(f"{relative} imports {target}: import the owning module, not the reef facade or the CLI")
            elif imported in layer_of and layer_of[imported] < layer_of[owner]:
                errors.append(
                    f"{relative} imports {target}: {owner} ({LAYERS[layer_of[owner]]}) imports from "
                    f"{imported} ({LAYERS[layer_of[imported]]}), a higher layer"
                )
    if aligned_page(text) != text:
        errors.append(f"the tree of {PAGE} is not aligned; run: {COMMAND}")
    for theme, diagram in DIAGRAMS.items():
        path = root / diagram
        if not path.exists() or path.read_text(encoding="utf-8") != render(structure, theme):
            errors.append(f"{diagram} is not the drawing of the tree of {PAGE}; run: {COMMAND}")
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


def render(structure: Structure, theme: str) -> str:
    """The SVG of the layer diagram of *structure*: one band for each layer, one box for each package."""
    font = base64.b64encode((REPO_ROOT / FONT_FILE).read_bytes()).decode()
    colors = THEMES[theme]
    packages = [package for layer in structure.layers for package in layer.packages]
    box_width = round(
        max(
            max(
                len(package.entry.name) * NAME_SIZE,
                max((len(f"{entry.name}/") * PART_SIZE for entry in package.subpackages), default=0),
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
                    f'fill="{colors["muted"]}">{escape(entry.name)}/</text>'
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
    parser.add_argument("--write", action="store_true", help="align the tree and draw the layer diagram again")
    if parser.parse_args().write:
        page = REPO_ROOT / PAGE
        try:
            text = aligned_page(page.read_text(encoding="utf-8"))
        except PageFormatError as error:
            print(error, file=sys.stderr)
            return 1
        page.write_text(text, encoding="utf-8")
        structure = read_structure(text)
        for theme, diagram in DIAGRAMS.items():
            (REPO_ROOT / diagram).write_text(render(structure, theme), encoding="utf-8")
    errors = check(REPO_ROOT)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
