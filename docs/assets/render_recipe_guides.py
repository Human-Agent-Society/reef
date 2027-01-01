#!/usr/bin/env python3
"""Rebuild the figures of the core guides: python3 docs/assets/render_recipe_guides.py

Writes, each in a light and a dark file:

- reef-loop-*.svg: one model call and its report through the services, for "Use Reef";
- recipe-by-service-*.svg: one round of a recipe directory through the services, for "Codebase structure";
- production-choices-*.svg: where each part of a deployment can run, for "Run Reef in production";
- production-interfaces-*.svg: the plug points of a deployment, each with the setting that selects it, for
  "Production interfaces".

The colors of the services and the fonts are those of render_service_architecture.py.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from pathlib import Path

from render_architecture import arrow, cap, font_files
from render_service_architecture import THEMES, write

ROOT = Path(__file__).resolve().parent

# The loop figures: a column for the agent and for each service, and time goes down.
LANES = [
    ("store", "Your agent"),
    ("inference", "inference"),
    ("control", "control"),
    ("evaluation", "evaluation"),
    ("training", "training"),
]
LANE_LEFT, CARD_HEIGHT = 20, 74
LANES_TOP, FIRST_ROW, ROW_PITCH = 92, 136, 88

# A card: (lane, row, step number or None, title, lines). A line that starts with a backquote is code.
# The loop of "Use Reef": the evaluation service runs the script of the recipe's round at steps 4 and 7.
LOOP_CARDS = [
    (0, 0, None, "Calls the model", ["through Reef"]),
    (0, 1, None, "Reports the run", ["its receipt", "and a score"]),
    (0, 8, None, "Calls again", ["gets the", "new version"]),
    (1, 0, 1, "Answers the call", ["stores the record,", "returns its receipt"]),
    (2, 1, 2, "Stores the report", ["beside the records", "of the run's calls"]),
    (2, 2, 3, "Opens a round", ["when enough reports", "wait"]),
    (3, 3, 4, "Runs the script", ["it picks the runs and", "starts a job"]),
    (4, 4, 5, "Trains the job", ["saves a checkpoint"]),
    (2, 5, 6, "Commits it", ["as a new version"]),
    (3, 6, 7, "Ends the round", ["the script proposes", "the version"]),
    (2, 7, 8, "Activates it", ["as the round", "decided"]),
    (1, 8, 9, "Serves it", ["on the same", "endpoint"]),
]
LOOP_ARROWS = [(0, 3), (1, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 2)]
# One round of a recipe directory. The evaluation service runs its scripts, src and tests, in containers. A script
# calls control's round API; the training backend runs the job with one of its built-in algorithms.
ROUND_CARDS = [
    (1, 0, 1, "Opens the round", ["when its condition", "holds"]),
    (2, 1, 2, "Runs src", ["`src/run.py", "in a container"]),
    (1, 2, 3, "Queues a job", ["`reef.register_set", "`reef.train"]),
    (3, 3, 4, "Trains the job", ["`objective: sft", "a built-in algorithm"]),
    (1, 4, 5, "Commits it", ["as a new version"]),
    (2, 5, 6, "src proposes it", ["`reef.propose"]),
    (2, 6, 7, "Runs tests", ["`tests/run.py", "picks one, or none"]),
    (1, 7, 8, "Decides the round", ["the picked version", "becomes active"]),
    (0, 8, 9, "Serves it", ["to your agent"]),
]
ROUND_ARROWS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]


@dataclass(frozen=True)
class LoopLayout:
    """The columns, the rows and the arrows of one loop figure.

    Values: ``lanes`` are the columns from left to right, each as (palette key, name). ``arrows`` are the arrows
    between the cards, each as (from card index, to card index). ``rows`` > 0 is the count of card rows.
    ``lane_pitch`` > ``card_width`` > 0 are in px. Purpose: ``loop_figure`` draws a figure by it.
    """

    lanes: tuple[tuple[str, str], ...]
    arrows: tuple[tuple[int, int], ...]
    rows: int
    lane_pitch: int
    card_width: int

    @property
    def width(self) -> int:
        return 2 * LANE_LEFT + len(self.lanes) * self.lane_pitch

    @property
    def height(self) -> int:
        return FIRST_ROW + self.rows * ROW_PITCH + 2

    def card_box(self, lane: int, row: int) -> tuple[float, float]:
        """The top left corner of the card at ``row`` of ``lane``."""
        x = LANE_LEFT + lane * self.lane_pitch + (self.lane_pitch - self.card_width) / 2
        return x, FIRST_ROW + row * ROW_PITCH


LOOP_LAYOUT = LoopLayout(tuple(LANES), tuple(LOOP_ARROWS), rows=9, lane_pitch=172, card_width=156)
ROUND_LAYOUT = LoopLayout(tuple(LANES[1:]), tuple(ROUND_ARROWS), rows=9, lane_pitch=190, card_width=160)


def opening(
    palette: dict[str, str], fonts, width: int, height: int, label: str, title: str, subtitle: str
) -> list[str]:
    """The root element, the embedded fonts, the title and the subtitle of one figure."""
    faces = "".join(
        f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;"
        f"src:url(data:font/woff2;base64,{base64.b64encode(data).decode()}) format('woff2')}}\n"
        for family, weight, data in fonts
    )
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{label}">'
        ),
        f"<style>\n{faces}</style>",
        write(24, 38, title, 22, palette["ink"], 600),
        write(24, 62, subtitle, 14.5, palette["muted"]),
    ]


def loop_figure(theme: str, fonts, cards, label: str, title: str, subtitle: str, layout: LoopLayout) -> str:
    """The steps of a loop, each as a card in the column of the service that does it."""
    palette = THEMES[theme]
    lanes, lane_pitch, card_width, card_box = layout.lanes, layout.lane_pitch, layout.card_width, layout.card_box
    out = opening(palette, fonts, layout.width, layout.height, label, title, subtitle)
    for index, (kind, name) in enumerate(lanes):
        x = LANE_LEFT + index * lane_pitch + 3
        dash = ' stroke-dasharray="6 4"' if kind == "store" else ""
        out.append(
            f'<rect x="{x}" y="{LANES_TOP}" width="{lane_pitch - 6}" height="{layout.height - LANES_TOP - 8}" rx="10" '
            f'fill="{palette["tint"]}" fill-opacity="0.55" stroke="{palette[kind]}" stroke-opacity="0.35" '
            f'stroke-width="1"{dash}/>'
        )
        color = palette["ink"] if kind == "store" else palette[kind]
        out.append(write(x + (lane_pitch - 6) / 2, LANES_TOP + 26, name, 16, color, 600, anchor="middle"))

    # The arrows go under the cards. An arrow in one row is straight; another leaves its card on the side that
    # faces the next column, and enters the next card from above.
    for source, target in layout.arrows:
        source_lane, source_row = cards[source][0], cards[source][1]
        target_lane, target_row = cards[target][0], cards[target][1]
        source_x, source_y = card_box(source_lane, source_row)
        target_x, target_y = card_box(target_lane, target_row)
        right = target_lane > source_lane
        middle_y = source_y + CARD_HEIGHT / 2
        start_x = source_x + card_width if right else source_x
        if source_row == target_row:
            end_x = target_x if right else target_x + card_width
            points, head = (
                f"M{start_x} {middle_y} L{end_x} {middle_y}",
                (
                    end_x,
                    middle_y,
                    "right" if right else "left",
                ),
            )
        else:
            end_x = target_x + card_width / 2
            points = f"M{start_x} {middle_y} L{end_x} {middle_y} L{end_x} {target_y}"
            head = (end_x, target_y, "down")
        out.append(
            f'<path d="{points}" fill="none" stroke="{palette["line"]}" stroke-width="1.4" stroke-linejoin="round"/>'
        )
        out.append(arrow(head[0], head[1], head[2], palette["line"]))

    for lane, row, number, name, lines in cards:
        kind = lanes[lane][0]
        x, y = card_box(lane, row)
        dash = ' stroke-dasharray="6 4"' if kind == "store" else ""
        out.append(
            f'<rect x="{x}" y="{y}" width="{card_width}" height="{CARD_HEIGHT}" rx="8" fill="{palette["card"]}" '
            f'stroke="{palette[kind]}" stroke-width="1.5"{dash}/>'
        )
        if number is not None:
            # The step's number sits on the card's corner.
            out.append(f'<circle cx="{x + 2}" cy="{y + 2}" r="11" fill="{palette[kind]}"/>')
            out.append(write(x + 2, y + 6.5, str(number), 12, palette["card"], 700, anchor="middle"))
        out.append(write(x + 14, y + 24, name, 13.5, palette["ink"], 600))
        for index, line in enumerate(lines):
            code = line.startswith("`")
            default = line.startswith("default:")
            out.append(
                write(
                    x + 14,
                    y + 44 + 17 * index,
                    line.lstrip("`"),
                    11.5 if code else 13,
                    palette[kind] if code and kind != "store" else palette["muted"] if default else palette["ink"],
                    mono=code,
                )
            )
    out.append("</svg>")
    return "\n".join(out)


def reef_loop(theme: str, fonts) -> str:
    return loop_figure(
        theme,
        fonts,
        LOOP_CARDS,
        "One model call and its report through the services of Reef, from top to bottom. The agent calls the model "
        "through Reef. Inference answers the call, stores the record and returns its receipt. The agent reports "
        "the run with its receipt and a score. Control stores the report, and opens a round of the recipe when "
        "enough reports wait. Evaluation runs the recipe's script, which picks the runs and starts a job. Training "
        "trains the job and saves a checkpoint. Control commits it as a new version. The script proposes the "
        "version, and the round ends. Control activates the version as the round decided. Inference serves it on "
        "the same endpoint, and the agent's next call gets the new version.",
        "One call, one report, one new version",
        "Each step is the work of one service. The recipe's script runs in the evaluation service.",
        LOOP_LAYOUT,
    )


def recipe_by_service(theme: str, fonts) -> str:
    return loop_figure(
        theme,
        fonts,
        ROUND_CARDS,
        "One round of a recipe directory through the services, from top to bottom. Control opens the round when its "
        "condition holds. Evaluation runs the script src in a container. The script calls register_set and train, "
        "and control queues the job. Training trains the job with a built-in algorithm, such as sft. Control "
        "commits the result as a new version, and src proposes it. Evaluation runs the tests, which pick one "
        "proposed version, or none. Control decides the round: the picked version becomes active, and inference "
        "serves it.",
        "One round of a recipe",
        "The recipe directory gives the scripts of steps 2, 6 and 7. Reef does the rest.",
        ROUND_LAYOUT,
    )


# Where each part of a deployment can run: what calls Reef, Reef's services, and where each part runs; the state below.
CHOICES_WIDTH, CHOICES_HEIGHT = 920, 738
CHOICE_COLUMNS = (24, 330, 646)
CHOICE_WIDTHS = (246, 260, 250)
# The middle column: the services, each with the line that says what it does.
SERVICES = [
    ("inference", "inference", "serves the model, stores each call"),
    ("control", "control", "reports, jobs, versions"),
    ("training", "training", "runs each job"),
    ("evaluation", "evaluation", "runs rounds, scores versions"),
    ("data", "data", "uploads and imports"),
    ("harness", "harness", "gives agents the harness"),
]
# The left column: what calls Reef. (title, lines, the index of the service that it calls)
CALLERS = [
    ("Agents and apps", ["any OpenAI-compatible client", "Anthropic, Responses clients", "reef-client (Python)"], 0),
    ("Coding agents", ["Claude Code · Codex", "OpenCode · pi", "reef-client harness connect"], 5),
]
# The right column: where each part runs. (palette key, title, lines, the index of the service that uses it)
PROVIDERS = [
    ("inference", "Serving", ["SGLang or vLLM on your GPUs", "an upstream provider", "Tinker's sampler"], 0),
    ("training", "Training", ["Slime on your GPUs", "Tinker · Spindle on Modal", "your own backend"], 2),
    ("evaluation", "Task sandboxes", ["Docker on the host", "E2B · Modal"], 3),
]
# The band under the three columns: the state that every service reads and writes. (title, lines)
STATE = [
    ("Records and work queues", ["SQLite on one host", "PostgreSQL on several"]),
    ("Versions", ["a Git LFS repository,", "local or on Hugging Face"]),
    ("Files", ["checkpoints, task files:", "a disk that the hosts share"]),
]


def production_choices(theme: str, fonts) -> str:
    palette = THEMES[theme]
    out = opening(
        palette,
        fonts,
        CHOICES_WIDTH,
        CHOICES_HEIGHT,
        "Where each part of a Reef deployment can run. Agents and apps call inference with any OpenAI-compatible, "
        "Anthropic or Responses client, or with reef-client. The coding agents Claude Code, Codex, OpenCode and pi "
        "connect with reef-client harness connect. Reef's six services run in one process or one process each. "
        "Serving runs on SGLang or vLLM on your GPUs, on an upstream provider, or on Tinker's sampler. Training "
        "runs on Slime on your GPUs, on Tinker, on Spindle on Modal, or on your own backend. Task sandboxes run on "
        "Docker on the host, on E2B or on Modal. Every service reads and writes the state: records and work queues "
        "in SQLite on one host or PostgreSQL on several, versions in a Git LFS repository, local or on Hugging "
        "Face, and checkpoints and task files on a disk that the hosts share.",
        "What you choose for production",
        "The deployment file stays the same. You choose where each part runs.",
    )
    left, middle, right = CHOICE_COLUMNS
    left_width, middle_width, right_width = CHOICE_WIDTHS
    top = 92

    # Middle: Reef and its services.
    row_height, row_gap, rows_top = 60, 10, top + 62
    reef_bottom = rows_top + len(SERVICES) * (row_height + row_gap) + 4
    out.append(
        f'<rect x="{middle}" y="{top}" width="{middle_width}" height="{reef_bottom - top}" rx="12" '
        f'fill="{palette["card"]}" stroke="{palette["store"]}" stroke-width="2"/>'
    )
    out.append(write(middle + 16, top + 28, "Reef", 18, palette["ink"], 600))
    out.append(write(middle + 16, top + 48, "one process, or one for each service", 13, palette["muted"]))
    service_y = []
    for index, (kind, name, line) in enumerate(SERVICES):
        y = rows_top + index * (row_height + row_gap)
        service_y.append(y + row_height / 2)
        out.append(
            f'<rect x="{middle + 12}" y="{y}" width="{middle_width - 24}" height="{row_height}" rx="7" '
            f'fill="{palette["tint"]}" stroke="{palette[kind]}" stroke-width="1.3"/>'
        )
        out.append(write(middle + 26, y + 25, name, 16, palette[kind], 600))
        out.append(write(middle + 26, y + 45, line, 13, palette["ink"]))

    # Left: what calls Reef. Each card sits beside the service that it calls.
    out.append(cap(left, top + 44, "what calls Reef", palette["muted"], size=12))
    for name, lines, service in CALLERS:
        height = 46 + 20 * len(lines)
        y = max(top + 62, service_y[service] - height / 2)
        if y + height > reef_bottom:
            y = reef_bottom - height
        out.append(
            f'<rect x="{left}" y="{y}" width="{left_width}" height="{height}" rx="9" fill="{palette["card"]}" '
            f'stroke="{palette["store"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        out.append(write(left + 16, y + 28, name, 16, palette["ink"], 600))
        for line_index, line in enumerate(lines):
            out.append(write(left + 16, y + 51 + 20 * line_index, line, 13.5, palette["ink"]))
        target = service_y[service]
        out.append(
            f'<path d="M{left + left_width} {target} L{middle + 12} {target}" fill="none" '
            f'stroke="{palette["line"]}" stroke-width="1.4"/>'
        )
        out.append(arrow(middle + 12, target, "right", palette["line"]))

    # Right: where each part runs. Each arrow has its own color and its own vertical run.
    out.append(cap(right, top + 44, "where each part runs", palette["muted"], size=12))
    y = top + 62
    for index, (kind, name, lines, service) in enumerate(PROVIDERS):
        height = 46 + 20 * len(lines)
        out.append(
            f'<rect x="{right}" y="{y}" width="{right_width}" height="{height}" rx="9" fill="{palette["card"]}" '
            f'stroke="{palette[kind]}" stroke-width="1.5"/>'
        )
        out.append(write(right + 16, y + 28, name, 16, palette[kind], 600))
        for line_index, line in enumerate(lines):
            out.append(write(right + 16, y + 51 + 20 * line_index, line, 13.5, palette["ink"]))
        start_y = y + height / 2
        target = service_y[service]
        elbow = right - 14 - 12 * index
        out.append(
            f'<path d="M{middle + middle_width - 12} {target} L{elbow} {target} L{elbow} {start_y} L{right} {start_y}" '
            f'fill="none" stroke="{palette[kind]}" stroke-width="1.5" stroke-linejoin="round"/>'
        )
        out.append(arrow(right, start_y, "right", palette[kind]))
        y += height + 24

    # Below: the state that every service reads and writes.
    band_top = reef_bottom + 40
    band_height = CHOICES_HEIGHT - band_top - 16
    center = middle + middle_width / 2
    out.append(
        f'<path d="M{center} {reef_bottom} L{center} {band_top}" fill="none" stroke="{palette["line"]}" '
        f'stroke-width="1.4"/>'
    )
    out.append(arrow(center, band_top, "down", palette["line"]))
    out.append(arrow(center, reef_bottom, "up", palette["line"]))
    out.append(
        f'<rect x="{left}" y="{band_top}" width="{right + right_width - left}" height="{band_height}" rx="12" '
        f'fill="{palette["card"]}" stroke="{palette["store"]}" stroke-width="2"/>'
    )
    out.append(write(left + 16, band_top + 30, "State", 18, palette["ink"], 600))
    out.append(write(left + 16, band_top + 52, "every service", 13, palette["muted"]))
    out.append(write(left + 16, band_top + 70, "reads and writes it", 13, palette["muted"]))
    chip_left, chip_gap = left + 150, 12
    chip_width = (right + right_width - 14 - chip_left - chip_gap * (len(STATE) - 1)) / len(STATE)
    for index, (name, lines) in enumerate(STATE):
        x = chip_left + index * (chip_width + chip_gap)
        out.append(
            f'<rect x="{x}" y="{band_top + 12}" width="{chip_width}" height="{band_height - 24}" rx="7" '
            f'fill="{palette["tint"]}"/>'
        )
        out.append(write(x + 12, band_top + 36, name, 14.5, palette["ink"], 600))
        for line_index, line in enumerate(lines):
            out.append(write(x + 12, band_top + 57 + 18 * line_index, line, 13, palette["ink"]))
    out.append("</svg>")
    return "\n".join(out)


# The plug points of a deployment: the clients that call Reef, Reef's services, the classes that the services call,
# and the stores below. The deployment file selects each plug point, except the activation rule: a setting of each
# scenario selects it.
INTERFACES_WIDTH, INTERFACES_HEIGHT = 920, 748
# The left column: the clients. (title, lines, the indexes of the services that it calls) A line that starts with a
# backquote is code.
CLIENTS = [
    ("Any client", ["`POST /v1/chat/completions", "`POST /reef/report", "the client contract (HTTP)"], (0, 1)),
    ("A coding agent", ["Claude Code · Codex", "OpenCode · pi", "`reef-client harness connect"], (5,)),
]
# The right column: the plug points. (palette key, title, the setting, the note after the setting or "", the base class
# or the built-in values, the index of the service that calls it)
PLUG_POINTS = [
    ("inference", "Serving runtime", "inference.serving", "", "RuntimeFactory", 0),
    ("control", "Activation rule", "activation", "of each scenario", "always · never · evaluated", 1),
    ("training", "Training backend", "training.backend", "", "TrainingDeployment", 2),
    ("evaluation", "Sandbox", "sandbox", "", "RemoteExecutor", 3),
    ("harness", "Harness adapter", "harness.adapter", "", "AdapterDescriptor", 5),
]
# The advance of one DM Mono character, in pixels, at the size of a card's setting (12 px): 0.6 em.
MONO_ADVANCE_12 = 7.2
# The band under the three columns: the stores. (name, the setting, the base class)
STORES = [
    ("Versions (artifacts)", "storage.artifact-backend", "ArtifactBackend"),
    ("Trajectory segments", "storage.segment-backend", "SegmentStore"),
    ("Task files", "storage.task-file-backend", "TaskFileStore"),
]


def production_interfaces(theme: str, fonts) -> str:
    palette = THEMES[theme]
    out = opening(
        palette,
        fonts,
        INTERFACES_WIDTH,
        INTERFACES_HEIGHT,
        "The plug points of a Reef deployment around its six services. On the left, any client calls inference "
        "with POST /v1/chat/completions and control with POST /reef/report: the client contract. A coding agent "
        "connects to the harness service with reef-client harness connect. On the right, a setting of the deployment "
        "file selects each plug point, except activation, which is a setting of each scenario. "
        "Inference calls the serving runtime: inference.serving, RuntimeFactory. Control calls the activation "
        "rule: activation, with the built-in rules always, never and evaluated. Training calls the "
        "training backend: training.backend, TrainingDeployment. Evaluation and training run tasks in a sandbox: "
        "sandbox, RemoteExecutor. The harness service gives the tree of the harness adapter: "
        "harness.adapter, AdapterDescriptor. Below, every service reads and writes the stores: "
        "storage.artifact-backend, ArtifactBackend; storage.segment-backend, SegmentStore; "
        "storage.task-file-backend, TaskFileStore.",
        "The production interfaces",
        "Each card is one plug point: the setting that selects it, and its base class or its built-in rules.",
    )
    left, middle, right = CHOICE_COLUMNS
    left_width, middle_width, right_width = CHOICE_WIDTHS
    top = 92

    # Middle: Reef and its services.
    row_height, row_gap, rows_top = 60, 10, top + 62
    reef_bottom = rows_top + len(SERVICES) * (row_height + row_gap) + 4
    out.append(
        f'<rect x="{middle}" y="{top}" width="{middle_width}" height="{reef_bottom - top}" rx="12" '
        f'fill="{palette["card"]}" stroke="{palette["store"]}" stroke-width="2"/>'
    )
    out.append(write(middle + 16, top + 28, "Reef", 18, palette["ink"], 600))
    out.append(write(middle + 16, top + 48, "one process, or one for each service", 13, palette["muted"]))
    service_y = []
    for index, (kind, name, line) in enumerate(SERVICES):
        y = rows_top + index * (row_height + row_gap)
        service_y.append(y + row_height / 2)
        out.append(
            f'<rect x="{middle + 12}" y="{y}" width="{middle_width - 24}" height="{row_height}" rx="7" '
            f'fill="{palette["tint"]}" stroke="{palette[kind]}" stroke-width="1.3"/>'
        )
        out.append(write(middle + 26, y + 25, name, 16, palette[kind], 600))
        out.append(write(middle + 26, y + 45, line, 13, palette["ink"]))

    # Left: the clients. A card spans the services that it calls, and one arrow goes to each of them.
    out.append(cap(left, top + 44, "what calls Reef", palette["muted"], size=12))
    for name, lines, services in CLIENTS:
        height = 46 + 20 * len(lines)
        y = max(top + 62, (service_y[services[0]] + service_y[services[-1]]) / 2 - height / 2)
        if y + height > reef_bottom:
            y = reef_bottom - height
        out.append(
            f'<rect x="{left}" y="{y}" width="{left_width}" height="{height}" rx="9" fill="{palette["card"]}" '
            f'stroke="{palette["store"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        out.append(write(left + 16, y + 28, name, 16, palette["ink"], 600))
        for line_index, line in enumerate(lines):
            code = line.startswith("`")
            out.append(
                write(
                    left + 16,
                    y + 51 + 20 * line_index,
                    line.lstrip("`"),
                    12 if code else 13.5,
                    palette["ink"],
                    mono=code,
                )
            )
        for service in services:
            target = service_y[service]
            out.append(
                f'<path d="M{left + left_width} {target} L{middle + 12} {target}" fill="none" '
                f'stroke="{palette["line"]}" stroke-width="1.4"/>'
            )
            out.append(arrow(middle + 12, target, "right", palette["line"]))

    # Right: the plug points. Each card sits beside the service that calls it, in the color of that service.
    out.append(cap(right, top + 44, "what Reef calls", palette["muted"], size=12))
    card_height, card_gap, bottom = 80, 8, top + 62
    for kind, name, setting, note, base, service in PLUG_POINTS:
        y = max(bottom, service_y[service] - card_height / 2)
        bottom = y + card_height + card_gap
        out.append(
            f'<rect x="{right}" y="{y}" width="{right_width}" height="{card_height}" rx="9" fill="{palette["card"]}" '
            f'stroke="{palette[kind]}" stroke-width="1.5"/>'
        )
        out.append(write(right + 16, y + 28, name, 16, palette[kind], 600))
        out.append(write(right + 16, y + 50, setting, 12, palette["ink"], mono=True))
        if note:
            setting_end = right + 16 + MONO_ADVANCE_12 * len(setting)
            out.append(write(setting_end + 6, y + 50, note, 12, palette[kind], 600))
        out.append(write(right + 16, y + 70, base, 12, palette["muted"], mono=True))
        start_y, target, elbow = y + card_height / 2, service_y[service], right - 20
        out.append(
            f'<path d="M{middle + middle_width - 12} {target} L{elbow} {target} L{elbow} {start_y} L{right} {start_y}" '
            f'fill="none" stroke="{palette[kind]}" stroke-width="1.5" stroke-linejoin="round"/>'
        )
        out.append(arrow(right, start_y, "right", palette[kind]))

    # Below: the stores that every service reads and writes, one row for each.
    band_top = reef_bottom + 40
    band_height = INTERFACES_HEIGHT - band_top - 16
    center = middle + middle_width / 2
    out.append(
        f'<path d="M{center} {reef_bottom} L{center} {band_top}" fill="none" stroke="{palette["line"]}" '
        f'stroke-width="1.4"/>'
    )
    out.append(arrow(center, band_top, "down", palette["line"]))
    out.append(arrow(center, reef_bottom, "up", palette["line"]))
    out.append(
        f'<rect x="{left}" y="{band_top}" width="{right + right_width - left}" height="{band_height}" rx="12" '
        f'fill="{palette["card"]}" stroke="{palette["store"]}" stroke-width="2"/>'
    )
    out.append(write(left + 16, band_top + 30, "Storage", 18, palette["ink"], 600))
    out.append(write(left + 16, band_top + 52, "every service", 13, palette["muted"]))
    out.append(write(left + 16, band_top + 70, "reads and writes it", 13, palette["muted"]))
    table_left, table_width = left + 158, right + right_width - 14 - (left + 158)
    out.append(
        f'<rect x="{table_left}" y="{band_top + 12}" width="{table_width}" height="{band_height - 24}" rx="7" '
        f'fill="{palette["tint"]}"/>'
    )
    for index, (name, setting, base) in enumerate(STORES):
        y = band_top + 37 + 24 * index
        out.append(write(table_left + 14, y, name, 13.5, palette["ink"], 600))
        out.append(write(table_left + 210, y, setting, 12, palette["ink"], mono=True))
        out.append(write(table_left + 420, y, base, 12, palette["muted"], mono=True))
    out.append("</svg>")
    return "\n".join(out)


FIGURES = {
    "reef-loop": reef_loop,
    "recipe-by-service": recipe_by_service,
    "production-choices": production_choices,
    "production-interfaces": production_interfaces,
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
