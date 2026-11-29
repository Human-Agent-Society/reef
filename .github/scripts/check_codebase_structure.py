"""Check the codebase structure page against the packages of ``reef/``, and draw its layer diagram.

``docs/contributing/codebase-structure.rst`` is the one map of the code. Its table gives each package under ``reef/``
its layer and its responsibility, and names each direct subpackage of the package as ``name/``. The check fails when:

- a package has no row, or a row names no package;
- a row names a subpackage that does not exist, or leaves out one that does;
- a module imports a package of a higher layer, the ``reef`` facade, the CLI, ``recipes`` or ``tutorials``, at any
  scope;
- an ``__init__.py`` under ``reef/`` has no docstring;
- the layer diagram is not the drawing of the table.

Run ``.venv/bin/python .github/scripts/check_codebase_structure.py --write`` to draw the diagram again.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGE = Path("docs/contributing/codebase-structure.rst")
DIAGRAMS = {
    "light": Path("docs/assets/codebase-layers-light.svg"),
    "dark": Path("docs/assets/codebase-layers-dark.svg"),
}
COMMAND = ".venv/bin/python .github/scripts/check_codebase_structure.py --write"

# Top to bottom. A package imports from its own layer and from the layers below it.
LAYERS = ("Entry", "Control", "Domain", "Foundation")

LAYER_CAPTION = re.compile(r"^- \*\*(?P<layer>[A-Z][a-z]+)\*\*: (?P<caption>.+)$")
PACKAGE_CELL = re.compile(r"^``(?P<name>[a-z][a-z0-9_]*)``$")
SUBPACKAGE_NAME = re.compile(r"``(?P<name>[a-z][a-z0-9_]*)/``")


@dataclass(frozen=True)
class PackageRow:
    """One row of the package table: a package directly under ``reef/``, its layer and its subpackages.

    ``layer`` is one of ``LAYERS``. ``subpackages`` holds the ``name/`` literals of the responsibility cell, in their
    order on the page and without repeats.
    """

    name: str
    layer: str
    subpackages: tuple[str, ...]


@dataclass(frozen=True)
class Structure:
    """What the page states: the caption of each layer, in the order of ``LAYERS``, and the rows of the table."""

    captions: tuple[str, ...]
    rows: tuple[PackageRow, ...]


class PageFormatError(ValueError):
    """The page does not have the layer list or the package table in the form that this check reads."""


def section_lines(text: str, title: str) -> list[str]:
    """The lines of the section *title* of an RST page, without its title, up to the next section."""
    lines = text.splitlines()
    for index, line in enumerate(lines[:-1]):
        if line == title and re.fullmatch(r"-+", lines[index + 1]) and len(lines[index + 1]) == len(title):
            start = index + 2
            break
    else:
        raise PageFormatError(f"{PAGE} has no section {title!r}")
    for end in range(start, len(lines) - 1):
        if lines[end] and re.fullmatch(r"-+", lines[end + 1]) and len(lines[end + 1]) == len(lines[end]):
            return lines[start:end]
    return lines[start:]


def list_table_rows(lines: list[str]) -> list[list[str]]:
    """The cells of the first ``list-table`` in *lines*, each cell's lines joined by one space."""
    try:
        start = lines.index(".. list-table::")
    except ValueError:
        raise PageFormatError(f"{PAGE} has no list-table in the section 'Packages'") from None
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("   * - "):
            rows.append([line.removeprefix("   * - ").strip()])
        elif line.startswith("     - ") and rows:
            rows[-1].append(line.removeprefix("     - ").strip())
        elif line.startswith("       ") and rows:
            rows[-1][-1] = f"{rows[-1][-1]} {line.strip()}"
        elif line and not line.startswith("   "):
            break
    return rows


def read_structure(text: str) -> Structure:
    """The layer captions and the package rows of the page *text*."""
    captions = {}
    for line in section_lines(text, "Layers"):
        match = LAYER_CAPTION.match(line)
        if match:
            captions[match["layer"]] = match["caption"]
    if tuple(captions) != LAYERS:
        raise PageFormatError(
            f"{PAGE}: the section 'Layers' must list {', '.join(LAYERS)} in this order, as '- **Layer**: ...'"
        )
    table = list_table_rows(section_lines(text, "Packages"))
    if not table or table[0] != ["Package", "Layer", "Responsibility"]:
        raise PageFormatError(f"{PAGE}: the package table must have the header Package, Layer, Responsibility")
    rows = []
    for cells in table[1:]:
        match = PACKAGE_CELL.match(cells[0])
        if len(cells) != 3 or match is None:
            raise PageFormatError(f"{PAGE}: a row must be ``package``, its layer and its responsibility: {cells}")
        subpackages = tuple(dict.fromkeys(name["name"] for name in SUBPACKAGE_NAME.finditer(cells[2])))
        rows.append(PackageRow(match["name"], cells[1], subpackages))
    return Structure(tuple(captions.values()), tuple(rows))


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
    try:
        structure = read_structure((root / PAGE).read_text(encoding="utf-8"))
    except PageFormatError as error:
        return [str(error)]
    source = root / "reef"
    packages = {path.parent.name for path in source.glob("*/__init__.py")}
    rows = {row.name: row for row in structure.rows}
    errors = [f"reef/{name}/ has no row in the package table of {PAGE}" for name in sorted(packages - set(rows))]
    errors.extend(
        f"{PAGE} has a row for reef/{name}/, which is not a package" for name in sorted(set(rows) - packages)
    )
    if len(rows) != len(structure.rows):
        errors.append(f"{PAGE} has two rows for one package")
    errors.extend(
        f"{PAGE}: the layer of {row.name} is {row.layer!r}, not one of {', '.join(LAYERS)}"
        for row in structure.rows
        if row.layer not in LAYERS
    )
    layer_order = [LAYERS.index(row.layer) if row.layer in LAYERS else -1 for row in structure.rows]
    if layer_order != sorted(layer_order):
        errors.append(f"{PAGE}: the rows of the package table must go from the top layer to the bottom one")
    for row in structure.rows:
        if row.name not in packages:
            continue
        actual = {path.parent.name for path in (source / row.name).glob("*/__init__.py")}
        errors.extend(
            f"the row of {row.name} in {PAGE} does not name its subpackage ``{name}/``"
            for name in sorted(actual - set(row.subpackages))
        )
        errors.extend(
            f"the row of {row.name} in {PAGE} names ``{name}/``, which is not a subpackage of it"
            for name in sorted(set(row.subpackages) - actual)
        )
    layer_of = {row.name: LAYERS.index(row.layer) for row in structure.rows if row.layer in LAYERS}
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
    for theme, diagram in DIAGRAMS.items():
        path = root / diagram
        if not path.exists() or path.read_text(encoding="utf-8") != render(structure, theme):
            errors.append(f"{diagram} is not the drawing of the package table; run: {COMMAND}")
    return errors


THEMES = {
    "light": {
        "page": "#ffffff",
        "ink": "#1c1917",
        "muted": "#6b645d",
        "line": "#d6d3d1",
        "box": "#f5f5f4",
        "arrow": "#78716c",
        "layers": ("#2f62c4", "#0d6b62", "#8f3168", "#6a4fb0"),
    },
    "dark": {
        "page": "#1c1a17",
        "ink": "#f5f3f0",
        "muted": "#aaa29a",
        "line": "#45403a",
        "box": "#2a2723",
        "arrow": "#9c958e",
        "layers": ("#86a8f0", "#4fc0b2", "#e07fb6", "#b3a1f2"),
    },
}
SANS = "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"
NAME_SIZE, PART_SIZE = 14, 12
# A monospace glyph is 0.6 em wide in the fonts above; the boxes are sized from it.
MONO_WIDTH = 0.6
MARGIN, BAND_PADDING, BOX_GAP, HEADER, LINE, GAP = 20, 16, 12, 34, 17, 34
BOXES_PER_ROW = 4


def render(structure: Structure, theme: str) -> str:
    """The SVG of the layer diagram of *structure*: one band for each layer, one box for each package."""
    colors = THEMES[theme]
    by_layer = [[row for row in structure.rows if row.layer == layer] for layer in LAYERS]
    box_width = round(
        max(
            max(len(row.name) * NAME_SIZE, max((len(f"{name}/") * PART_SIZE for name in row.subpackages), default=0))
            * MONO_WIDTH
            for row in structure.rows
        )
        + 28
    )
    # At most BOXES_PER_ROW boxes side by side, so that the diagram stays legible at the width of a page.
    most = min(BOXES_PER_ROW, max(len(rows) for rows in by_layer))
    band_width = most * box_width + (most - 1) * BOX_GAP + 2 * BAND_PADDING
    width = band_width + 2 * MARGIN
    parts = []
    top = MARGIN
    for index, (layer, caption, rows) in enumerate(zip(LAYERS, structure.captions, by_layer, strict=True)):
        color = colors["layers"][index]
        lines = [rows[start : start + BOXES_PER_ROW] for start in range(0, len(rows), BOXES_PER_ROW)]
        heights = [
            30 + (count := max((len(row.subpackages) for row in line), default=0)) * LINE + (8 if count else 0)
            for line in lines
        ]
        band_height = HEADER + sum(heights) + (len(lines) - 1) * BOX_GAP + BAND_PADDING
        parts.append(
            f'<rect x="{MARGIN}" y="{top}" width="{band_width}" height="{band_height}" rx="10" '
            f'fill="none" stroke="{color}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{MARGIN + BAND_PADDING}" y="{top + 23}" font-family="{SANS}" font-size="13">'
            f'<tspan font-size="15" font-weight="600" fill="{color}">{escape(layer)}</tspan>'
            f'<tspan dx="10" fill="{colors["muted"]}">{escape(caption)}</tspan></text>'
        )
        y = top + HEADER
        for line, box_height in zip(lines, heights, strict=True):
            left = MARGIN + (band_width - (len(line) * box_width + (len(line) - 1) * BOX_GAP)) // 2
            for position, row in enumerate(line):
                x = left + position * (box_width + BOX_GAP)
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{box_width}" height="{box_height}" rx="6" '
                    f'fill="{colors["box"]}" stroke="{colors["line"]}"/>'
                )
                parts.append(
                    f'<text x="{x + 12}" y="{y + 21}" font-family="{MONO}" font-size="{NAME_SIZE}" '
                    f'font-weight="600" fill="{colors["ink"]}">{escape(row.name)}</text>'
                )
                parts.extend(
                    f'<text x="{x + 12}" y="{y + 42 + number * LINE}" font-family="{MONO}" font-size="{PART_SIZE}" '
                    f'fill="{colors["muted"]}">{escape(name)}/</text>'
                    for number, name in enumerate(row.subpackages)
                )
            y += box_height + BOX_GAP
        top += band_height
        if index < len(LAYERS) - 1:
            middle = MARGIN + band_width // 2
            parts.append(
                f'<path d="M{middle} {top + 6} V{top + GAP - 8} M{middle - 5} {top + GAP - 13} L{middle} {top + GAP - 7} '
                f'L{middle + 5} {top + GAP - 13}" fill="none" stroke="{colors["arrow"]}" stroke-width="1.5"/>'
            )
            parts.append(
                f'<text x="{middle + 12}" y="{top + GAP // 2 + 4}" font-family="{SANS}" font-size="12" '
                f'fill="{colors["arrow"]}">imports</text>'
            )
            top += GAP
    height = top + MARGIN
    title = "The packages of reef/ in four layers. A package imports from its own layer and the layers below."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n"
        f'<rect width="{width}" height="{height}" rx="12" fill="{colors["page"]}"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true", help="draw the layer diagram again from the package table")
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
