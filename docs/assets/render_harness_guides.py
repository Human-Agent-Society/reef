#!/usr/bin/env python3
"""Rebuild the figures of the getting-started and harness guides: python3 docs/assets/render_harness_guides.py

Writes, each in a light and a dark file:

- reef-overview-*.svg: Reef around the agent, its harness and its model,
  for the introduction;
- harness-adapter-modes-*.svg: the three ways one adapter.yaml runs an agent,
  for "Connect an agent".

The fonts are those of render_architecture.py.
"""

from __future__ import annotations

import argparse
import base64
from html import escape
from itertools import pairwise
from pathlib import Path

from render_architecture import arrow, cap, font_files, text

ROOT = Path(__file__).resolve().parent

THEMES = {
    "light": {
        "card": "#ffffff",
        "ink": "#1c1917",
        "muted": "#6b645d",
        "line": "#57534e",
        "machine": "#c2620a",
        "reef": "#2f62c4",
        "store": "#8a847d",
        "tint": 0.06,
        "band": 0.11,
    },
    "dark": {
        "card": "#1c1a17",
        "ink": "#f5f3f0",
        "muted": "#aaa29a",
        "line": "#c9c2ba",
        "machine": "#f0a050",
        "reef": "#86a8f0",
        "store": "#9c958e",
        "tint": 0.10,
        "band": 0.16,
    },
}

# The height of a box.
BOX_H = 76
TITLE, BODY, MONO = 18, 14, 13
# A short label on an edge, in the text font.
LABEL_SIZE = 13


def write(x, y, s, size, fill, weight=500, anchor="start", mono=False):
    return text(x, y, escape(s), size, 400 if mono else weight, fill, anchor, mono=mono)


def zone(p, x0, y0, x1, y1, kind, opacity, dashed=False):
    dash = ' stroke-dasharray="5 5"' if dashed else ""
    return (
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="14" fill="{p[kind]}" '
        f'fill-opacity="{opacity}" stroke="{p[kind]}" stroke-opacity="0.45" stroke-width="1"{dash}/>'
    )


def badge(p, x, y, number, kind):
    """A step number in a filled circle centered at (x, y)."""
    return f'<circle cx="{x}" cy="{y}" r="12" fill="{p[kind]}"/>' + write(
        x, y + 5, str(number), 14, p["card"], 600, "middle"
    )


def card(p, x, y, w, kind, title, line, number=None, dashed=False):
    """A box: an optional step number, a title, and one line."""
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    out = [
        (
            f'<rect x="{x}" y="{y}" width="{w}" height="{BOX_H}" rx="9" fill="{p["card"]}" '
            f'stroke="{p[kind]}" stroke-width="1.4"{dash}/>'
        )
    ]
    title_x = x + 18
    if number is not None:
        out.append(badge(p, x + 29, y + 27, number, kind))
        title_x = x + 50
    out.append(write(title_x, y + 33, title, TITLE, p["ink"], 600))
    if line.startswith("`"):
        out.append(write(x + 18, y + 57, line[1:], MONO, p["ink"], mono=True))
    else:
        out.append(write(x + 18, y + 57, line, BODY, p["muted"]))
    return "".join(out)


def path(p, points, color=None, width=1.3):
    """A line through `points`, with an arrowhead at the last point."""
    color = color or p["line"]
    (x0, y0), (x1, y1) = points[-2], points[-1]
    direction = ("down" if y1 > y0 else "up") if x1 == x0 else ("right" if x1 > x0 else "left")
    return (
        f'<path d="M{" L".join(f"{x} {y}" for x, y in points)}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
    ) + arrow(x1, y1, direction, color)


def pair(p, x, y0, y1):
    """A request from y0 to y1 at x, and its answer back beside it."""
    return path(p, [(x, y0), (x, y1)]) + path(p, [(x + 12, y1), (x + 12, y0)], p["muted"])


def svg(p, fonts, width: int, height: int, label: str, title: str, subtitle: str, legend) -> list[str]:
    """The opening of one figure: the root element, the embedded fonts, the title, and the color legend."""
    faces = "".join(
        f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;"
        f"src:url(data:font/woff2;base64,{base64.b64encode(data).decode()}) format('woff2')}}\n"
        for family, weight, data in fonts
    )
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{label}">'
        ),
        f"<style>\n{faces}</style>",
        write(40, 44, title, 24, p["ink"], 600),
        write(40, 68, subtitle, 15, p["muted"]),
    ]
    legend_x = width - 40
    for name, kind in reversed(legend):
        legend_x -= len(name) * 7.2
        out.append(write(legend_x, 44, name, 14, p["muted"]))
        out.append(
            f'<rect x="{legend_x - 22}" y="33" width="14" height="14" rx="3" fill="{p[kind]}" '
            f'fill-opacity="0.18" stroke="{p[kind]}" stroke-width="1.2"/>'
        )
        legend_x -= 46
    return out


# One adapter.yaml, three ways the agent runs: three columns under the adapter.
MODES_W, MODES_H = 1300, 760
MODES_X = (56, 468, 880)
MODES_COL = 364
MODES_TOP = 252
# The tree box is narrower than a column, so the render arrow has room for its label.
TREE_W = 300


def adapter_modes(theme: str, fonts) -> str:
    p = THEMES[theme]
    o = svg(
        p,
        fonts,
        MODES_W,
        MODES_H,
        "One adapter.yaml, three ways an agent runs. Reef renders the harness tree with the adapter. For an "
        "evaluation run, the rendered tree is the agent's whole configuration in a fresh root, and run.task "
        "runs one prompt. For a Harbor task, Reef installs the pinned agent in the task's container, copies the "
        "rendered tree in, tasks run.task with the task's instruction, and the task's verifier scores it. On a "
        "person's machine, the agent's own command installs the rendered tree as its plugin, beside the person's own "
        "configuration, the client runs the agent with run.layer, and sends the changed files back.",
        "One adapter.yaml, three ways an agent runs",
        "Reef renders the same tree for each; the adapter's sections say how the agent starts.",
        [("your machine", "machine"), ("Reef", "reef"), ("files", "store")],
    )
    tree_x, adapter_x = MODES_X[0], MODES_X[1]
    o.append(card(p, tree_x, 104, TREE_W, "store", "Harness tree", "`rules.md · skills/ · config/"))
    o.append(card(p, adapter_x, 104, MODES_X[2] + MODES_COL - adapter_x, "reef", "Adapter", "", dashed=True))
    o.append(write(adapter_x + 104, 104 + 33, "reef/harness/adapters/<agent>/", MONO, p["ink"], mono=True))
    o.append(
        write(
            adapter_x + 18,
            104 + 57,
            "adapter.yaml: install · evolve · dirs · sessions · model · run · config;  render.py",
            MONO,
            p["muted"],
            mono=True,
        )
    )
    o.append(path(p, [(tree_x + TREE_W, 104 + BOX_H // 2), (adapter_x, 104 + BOX_H // 2)]))
    o.append(write(tree_x + TREE_W + 14, 104 + BOX_H // 2 - 8, "render", LABEL_SIZE, p["muted"]))

    modes = [
        (
            "reef",
            "evaluation run, in Reef",
            [
                ("Run root", "the rendered tree, nothing else"),
                ("Run", "`run.task, {task} = an instruction"),
                ("Trajectory", "read with the sessions reader"),
            ],
            "`dirs · model · run.task · sessions",
        ),
        (
            "reef",
            "Harbor task, in its container",
            [
                ("Task container", "Harbor starts it with Docker"),
                ("Install", "the agent, at its pinned version"),
                ("Run", "`run.task, {task} = the instruction"),
                ("Verifier", "the task's tests give the score"),
            ],
            "`install · dirs · model · run.task · sessions",
        ),
        (
            "machine",
            "a person's machine",
            [
                ("Plugin install", "the agent's own command: run.layer register"),
                ("Run", "`binary + run.layer args and env"),
                ("Sync back", "changed files → the tree"),
            ],
            "`install · model · run.layer",
        ),
    ]
    rows = [MODES_TOP + 44 + index * (BOX_H + 18) for index in range(4)]
    zone_bottom = rows[-1] + BOX_H + 56
    for x, (kind, title, boxes, sections) in zip(MODES_X, modes, strict=True):
        o.append(zone(p, x - 16, MODES_TOP, x + MODES_COL + 16, zone_bottom, kind, p["tint"]))
        o.append(cap(x, MODES_TOP + 26, title, p[kind]))
        for row, (box_title, line) in zip(rows, boxes, strict=False):
            o.append(card(p, x, row, MODES_COL, kind, box_title, line))
        o.extend(path(p, [(x + 40, upper + BOX_H), (x + 40, lower)]) for upper, lower in pairwise(rows[: len(boxes)]))
        o.append(write(x, zone_bottom - 18, sections[1:], MONO, p["muted"], mono=True))
        # The adapter drives every mode; the first column sits under the tree, so its line bends.
        if x < adapter_x:
            elbow_y = 104 + BOX_H + 36
            o.append(
                path(
                    p,
                    [
                        (adapter_x + 40, 104 + BOX_H),
                        (adapter_x + 40, elbow_y),
                        (x + MODES_COL // 2, elbow_y),
                        (x + MODES_COL // 2, MODES_TOP),
                    ],
                )
            )
        else:
            o.append(path(p, [(x + MODES_COL // 2, 104 + BOX_H), (x + MODES_COL // 2, MODES_TOP)]))
    o.append(
        write(
            40,
            MODES_H - 20,
            "The middle column needs the install section: Reef installs the agent in each task's container.",
            BODY,
            p["muted"],
        )
    )
    o.append("</svg>")
    return "\n".join(o)


# Reef around the agent: the agent (a harness and its model) inside Reef, over Reef's learning loop.
OVERVIEW_W, OVERVIEW_H = 640, 484
OVERVIEW_CARD = 228
OVERVIEW_AGENT_ROW, OVERVIEW_LOOP_ROW = 172, 360


def reef_overview(theme: str, fonts) -> str:
    p = THEMES[theme]
    o = svg(
        p,
        fonts,
        OVERVIEW_W,
        OVERVIEW_H,
        "Reef encompasses the agent: its harness and its model. The harness sends model calls and feedback to "
        "Reef's learning loop, and gets answers and a new harness back. The loop runs inference on the model, "
        "and loads new weights into it.",
        "Reef and the agent",
        "An agent is a harness and a model. Reef encompasses both, and changes both.",
        [("the harness", "machine"), ("the model", "store"), ("Reef", "reef")],
    )
    o.append(zone(p, 40, 92, 600, OVERVIEW_H - 24, "reef", p["tint"]))
    o.append(write(60, 122, "Reef", 16, p["reef"], 600))
    o.append(zone(p, 60, 136, 580, OVERVIEW_AGENT_ROW + BOX_H + 16, "machine", p["tint"], dashed=True))
    o.append(write(80, 160, "The agent: a harness and its model", 15, p["ink"], 600))
    harness_x, model_x = 80, 80 + OVERVIEW_CARD + 24
    o.append(
        card(p, harness_x, OVERVIEW_AGENT_ROW, OVERVIEW_CARD, "machine", "The harness", "prompts, skills, tools, code")
    )
    o.append(card(p, model_x, OVERVIEW_AGENT_ROW, OVERVIEW_CARD, "store", "The model", "local engine or hosted API"))
    o.append(
        card(
            p,
            harness_x,
            OVERVIEW_LOOP_ROW,
            model_x + OVERVIEW_CARD - harness_x,
            "reef",
            "Reef's learning loop",
            "records each call and report, trains, evaluates, publishes",
        )
    )
    top, bottom = OVERVIEW_AGENT_ROW + BOX_H, OVERVIEW_LOOP_ROW
    middle = (top + bottom) // 2
    harness_arrow = harness_x + 50
    o.append(pair(p, harness_arrow, top, bottom))
    o.append(write(harness_arrow + 36, middle - 4, "calls and feedback", BODY, p["ink"]))
    o.append(write(harness_arrow + 36, middle + 16, "answers and a new harness", BODY, p["muted"]))
    model_arrow = model_x + 28
    o.append(pair(p, model_arrow, bottom, top))
    o.append(write(model_arrow + 36, middle - 14, "inference", BODY, p["ink"]))
    o.append(write(model_arrow + 36, middle + 6, "new weights", BODY, p["ink"]))
    o.append(write(model_arrow + 36, middle + 26, "answers", BODY, p["muted"]))
    o.append("</svg>")
    return "\n".join(o)


FIGURES = {
    "reef-overview": reef_overview,
    "harness-adapter-modes": adapter_modes,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    fonts = font_files()
    for name, figure in FIGURES.items():
        for theme in THEMES:
            target = ROOT / f"{name}-{theme}.svg"
            target.write_text(figure(theme, fonts))
            print(f"wrote {target.relative_to(ROOT.parent.parent)} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
