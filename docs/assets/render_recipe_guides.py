#!/usr/bin/env python3
"""Rebuild the figures of the core guides and of the algorithm examples: python3 docs/assets/render_recipe_guides.py

Writes, each in a light and a dark file:

- reef-loop-*.svg: one model call and its report through the services, for "Use Reef";
- recipe-by-service-*.svg: the four parts that a recipe names at those steps, for "Write a recipe";
- example-sdft-*.svg, example-gepa-*.svg, example-reasoning-bank-*.svg: a method's ideas at those steps, for the
  examples of the algorithm sdft and the harness methods gepa and reasoning_bank ("Evolve a model" and the two
  "Evolve a harness" pages);
- production-choices-*.svg: where each part of a deployment can run, for "Run Reef in production";
- production-interfaces-*.svg: the plug points of a deployment, each with its setting and its base class, for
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
    ("samples", "samples"),
    ("training", "training"),
]
LANE_LEFT, LANE_PITCH, CARD_WIDTH, CARD_HEIGHT = 20, 152, 140, 74
LANES_TOP, FIRST_ROW, ROW_PITCH = 92, 136, 88
LOOP_ROWS = 7
# A harness recipe names one more class, the evaluation policy, so its figures have one more column. Six columns
# of this pitch are 916 px wide.
HARNESS_LANES = [*LANES, ("evaluation", "evaluation")]
HARNESS_LANE_PITCH, HARNESS_CARD_WIDTH = 146, 134

# A card: (lane, row, step number or None, title, lines). A line that starts with a backquote is code.
# The loop of "Use Reef", with the evaluation service: step 7 runs only with the activation rule ``evaluated``.
LOOP_CARDS = [
    (0, 0, None, "Calls the model", ["through Reef"]),
    (0, 1, None, "Reports the run", ["its receipt", "and a score"]),
    (0, 8, None, "Calls again", ["gets the", "new version"]),
    (1, 0, 1, "Answers the call", ["stores the record,", "returns its receipt"]),
    (2, 1, 2, "Checks the report", ["with the recipe's", "report type"]),
    (3, 2, 3, "Makes samples", ["from the report", "and its calls"]),
    (2, 3, 4, "Makes a job", ["when enough", "samples wait"]),
    (4, 4, 5, "Trains the job", ["saves a checkpoint"]),
    (2, 5, 6, "Commits it", ["as a new version"]),
    (5, 6, 7, "Scores it on tasks", ["only with the rule", "`evaluated"]),
    (2, 7, 8, "Activates it", ["by the activation", "rule"]),
    (1, 8, 9, "Serves it", ["on the same", "endpoint"]),
]
# The arrow from step 6 to step 8 is the default: the rule ``always`` asks for no evaluation.
REEF_LOOP_ARROWS = [(0, 3), (1, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (8, 10), (10, 11), (11, 2)]
# The parts of a recipe at the steps of the loop: the cards of "Write a recipe". Steps 2, 3 and 8 are classes that
# the recipe names; step 5 is a built-in algorithm of the training backend, which the recipe names by its name. At
# step 7 the evaluation service scores the version, only when the evaluation class reads scores. At step 8 control
# asks the evaluation class whether the version serves.
RECIPE_CARDS = [
    (0, 0, None, "Calls the model", ["through Reef"]),
    (0, 1, None, "Reports the run", ["the fields of the", "report type"]),
    (0, 8, None, "Calls again", ["gets the", "new version"]),
    (1, 0, 1, "Stores the call", ["nothing to write"]),
    (2, 1, 2, "report", ["`Report", "a report's fields"]),
    (3, 2, 3, "samples", ["`make_sample", "a report's sample"]),
    (2, 3, 4, "jobs, of samples", ["`Jobs", "a job's samples"]),
    (4, 4, 5, "algorithm", ["`objective: sft", "a backend built-in"]),
    (2, 5, 6, "Commits it", ["as a new version:", "nothing to write"]),
    (5, 6, 7, "Scores it on tasks", ["if needed:", "nothing to write"]),
    (2, 7, 8, "evaluation", ["`accepts", "whether it serves"]),
    (1, 8, 9, "Serves it", ["nothing to write"]),
]
# The arrow from step 6 to step 8 is the default: AlwaysActivate reads no scores, so nothing runs at step 7.
RECIPE_ARROWS = [(0, 3), (1, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (8, 10), (10, 11), (11, 2)]
# SDFT's ideas at the steps of the loop: the cards of "Example: SDFT".
SDFT_CARDS = [
    (0, 0, None, "Calls the model", ["through Reef"]),
    (0, 1, None, "Reports the call", ["with a", "demonstration"]),
    (0, 6, None, "Calls again", ["gets the", "new version"]),
    (1, 0, 1, "The student", ["answers without", "the demonstration"]),
    (2, 1, 2, "Demonstration", ["`teacher_context", "of the report"]),
    (3, 2, 3, "Teacher's request", ["`distill.py", "adds the block"]),
    (2, 3, 4, "A job", ["the samples", "as they come"]),
    (4, 4, 5, "Self-teacher, KL", ["`sdft/worker.py", "teacher's pass, loss"]),
    (2, 5, 6, "Commits a version", ["nothing to write"]),
    (1, 6, 7, "Serves it", ["nothing to write"]),
]
# The arrows between the cards, as (from card index, to card index).
LOOP_ARROWS = [(0, 3), (1, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 2)]

# GEPA's ideas at the steps of the loop: the cards of "Example: GEPA". One iteration runs in two jobs.
GEPA_CARDS = [
    (0, 0, None, "Runs a task", ["with the", "served tree"]),
    (0, 1, None, "Reports the run", ["with its score"]),
    (0, 7, None, "Pulls the tree", ["then steps 1 to 4:", "the next minibatch"]),
    (1, 0, 1, "Stores the call", ["nothing to write"]),
    (2, 1, 2, "A scored run", ["the default", "report type"]),
    (3, 2, 3, "One trace", ["`ReportSamples", "the run, its score"]),
    (2, 3, 4, "One minibatch", ["`minibatch_size", "runs, one job"]),
    (4, 4, 5, "Reflects, accepts", ["`GEPA.run", "on the minibatch"]),
    (5, 5, 6, "Validation pass", ["`compare", "on the mean"]),
    (2, 6, 7, "Commits the tree", ["when it is kept"]),
    (4, 8, 8, "Archive update", ["`archive_for_job", "the Pareto fronts"]),
]
GEPA_ARROWS = [(0, 3), (1, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 2), (2, 10)]
# The two jobs of one iteration, as (first lane, last lane, first row, last row, lines).
GEPA_BANDS = [(4, 5, 4, 5, ("job N",)), (4, 5, 8, 8, ("job N+1", "starts with the", "update of job N"))]

# ReasoningBank's ideas at the steps of the loop: the cards of "Example: ReasoningBank". No client reports.
REASONING_BANK_CARDS = [
    (0, 0, None, "Runs a task", ["calls the model", "through Reef"]),
    (0, 7, None, "Pulls the tree", ["opens the skills", "that fit its task"]),
    (1, 0, 1, "Stores each call", ["nothing to write"]),
    (3, 1, 2, "A finished run", ["`traces.py", "is one sample"]),
    (2, 2, 3, "One run, one job", ["the default", "job data"]),
    (4, 3, 4, "Labels, extracts", ["`algorithm.py", "judge, extractor"]),
    (4, 4, 5, "Writes the skills", ["`memory.py", "one for each item"]),
    (5, 5, 6, "Keeps the tree", ["the none policy,", "no task runs"]),
    (2, 6, 7, "Commits the tree", ["nothing to write"]),
]
REASONING_BANK_ARROWS = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 1)]


@dataclass(frozen=True)
class LoopLayout:
    """The columns, the rows and the arrows of one loop figure.

    Values: ``lanes`` are the columns from left to right, each as (palette key, name). ``arrows`` are the arrows
    between the cards, each as (from card index, to card index). ``rows`` > 0 is the count of card rows.
    ``lane_pitch`` > ``card_width`` > 0 are in px. ``bands`` are the groups of cells that the figure tints, each as
    (first lane, last lane, first row, last row, lines): ``lines`` name the group, in the first row of its last
    lane, which holds no card.
    Purpose: ``loop_figure`` draws a figure by it. ``LOOP_LAYOUT`` is the layout of a weight recipe.
    """

    lanes: tuple[tuple[str, str], ...]
    arrows: tuple[tuple[int, int], ...]
    rows: int = LOOP_ROWS
    lane_pitch: int = LANE_PITCH
    card_width: int = CARD_WIDTH
    bands: tuple[tuple[int, int, int, int, tuple[str, ...]], ...] = ()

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


LOOP_LAYOUT = LoopLayout(tuple(LANES), tuple(LOOP_ARROWS))
REEF_LOOP_LAYOUT = LoopLayout(
    tuple(HARNESS_LANES),
    tuple(REEF_LOOP_ARROWS),
    rows=9,
    lane_pitch=HARNESS_LANE_PITCH,
    card_width=HARNESS_CARD_WIDTH,
)
RECIPE_LAYOUT = LoopLayout(
    tuple(HARNESS_LANES),
    tuple(RECIPE_ARROWS),
    rows=9,
    lane_pitch=HARNESS_LANE_PITCH,
    card_width=HARNESS_CARD_WIDTH,
)
GEPA_LAYOUT = LoopLayout(
    tuple(HARNESS_LANES),
    tuple(GEPA_ARROWS),
    rows=9,
    lane_pitch=HARNESS_LANE_PITCH,
    card_width=HARNESS_CARD_WIDTH,
    bands=tuple(GEPA_BANDS),
)
REASONING_BANK_LAYOUT = LoopLayout(
    tuple(HARNESS_LANES),
    tuple(REASONING_BANK_ARROWS),
    rows=8,
    lane_pitch=HARNESS_LANE_PITCH,
    card_width=HARNESS_CARD_WIDTH,
)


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
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{label}">',
        f"<style>\n{faces}</style>",
        write(24, 38, title, 22, palette["ink"], 600),
        write(24, 62, subtitle, 14.5, palette["muted"]),
    ]


def loop_figure(
    theme: str, fonts, cards, label: str, title: str, subtitle: str, layout: LoopLayout = LOOP_LAYOUT
) -> str:
    """The steps of one model call and its report, each as a card in the column of the service that does it."""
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

    # A band tints the cells of one group, in the color of its first lane. Its lines are above the arrow that
    # crosses the cell.
    for first_lane, last_lane, first_row, last_row, lines in layout.bands:
        band_left, band_top = card_box(first_lane, first_row)
        band_right, band_bottom = card_box(last_lane, last_row)
        color = palette[lanes[first_lane][0]]
        out.append(
            f'<rect x="{band_left - 3}" y="{band_top - 6}" width="{band_right + card_width - band_left + 6}" '
            f'height="{band_bottom + CARD_HEIGHT - band_top + 12}" rx="10" fill="{color}" fill-opacity="0.13"/>'
        )
        for index, line in enumerate(lines):
            ink = color if index == 0 else palette["ink"]
            out.append(write(band_right + 14, band_top + 22 + 17 * index, line, 13, ink, 600 if index == 0 else 400))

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
            points, head = f"M{start_x} {middle_y} L{end_x} {middle_y}", (
                end_x,
                middle_y,
                "right" if right else "left",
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
        "the run with its receipt and a score. Control checks the report with the recipe's report type. Samples "
        "makes samples from the report and its calls. Control makes a job when enough samples wait. Training "
        "trains the job and saves a checkpoint. Control commits a version. With the activation rule evaluated, "
        "evaluation scores the version on tasks. Control activates the version by the activation rule: at once "
        "with the default rule, or after the evaluation. Inference serves it on the same endpoint, and the "
        "agent's next call gets the new version.",
        "One call, one report, one new version",
        "Each step is the work of one service. Step 7 runs only when the activation rule asks for an evaluation.",
        REEF_LOOP_LAYOUT,
    )


def recipe_by_service(theme: str, fonts) -> str:
    return loop_figure(
        theme,
        fonts,
        RECIPE_CARDS,
        "The four parts that a recipe names, at their steps of the loop, from top to bottom. Inference stores "
        "the call: nothing to write. Control checks each report with the class report, a Report: what a "
        "report holds. The samples service calls make_sample of the class samples: the sample of a report. "
        "Control makes a job from the samples that wait with the jobs class of the samples, Jobs: by default the "
        "samples as they come. The training service trains the job with the algorithm that the recipe names, such "
        "as objective sft: a built-in of the training backend, not a class of the recipe. Control commits a "
        "version: nothing to write. If the evaluation class reads scores, the evaluation service scores the "
        "version on tasks: nothing to write. Control calls accepts of the class evaluation, which decides whether "
        "the version serves. Inference serves it: nothing to write.",
        "The four parts of a recipe",
        "Steps 2, 3 and 8 are classes that the recipe names. Step 5 is a built-in algorithm, named by its name.",
        RECIPE_LAYOUT,
    )


def example_sdft(theme: str, fonts) -> str:
    return loop_figure(
        theme,
        fonts,
        SDFT_CARDS,
        "The ideas of SDFT at the steps of the loop, from top to bottom. Inference: the student answers the call "
        "without the demonstration. Control: the report holds the demonstration as its teacher_context. Samples: "
        "DemonstrationSamples in distill.py makes the teacher's request, the student's request with the "
        "demonstration. Control: a job holds the samples as they come. Training: the sdft algorithm's worker.py "
        "runs the self-teacher's pass and the KL loss. "
        "Control commits a version, and inference serves it: nothing to write.",
        "SDFT on Reef",
        "The method's three ideas are at the steps 2, 3 and 5. Reef does the other steps.",
    )


def example_gepa(theme: str, fonts) -> str:
    return loop_figure(
        theme,
        fonts,
        GEPA_CARDS,
        "The ideas of GEPA at the steps of the loop, from top to bottom. The agent runs a task with the served "
        "tree, and inference stores the call. The agent reports the run with its score. Control: the report is the "
        "default report type, a scored run. Samples: ReportSamples makes one trace of the run and its score. "
        "Control: minibatch_size runs make one job, one minibatch. Training, in job N: GEPA.run reflects on the "
        "minibatch and accepts a child that beats its parent on the minibatch. Evaluation, in the same job N: the "
        "compare policy on the mean runs the validation pass and keeps the child by the mean score. Control commits the tree when it is "
        "kept. The agent pulls the tree, and the steps 1 to 4 make the next minibatch. Training, in job N+1: "
        "archive_for_job updates the archive and its Pareto fronts with the validation scores of job N.",
        "GEPA on Reef",
        "One GEPA iteration runs in two jobs: the steps 5 and 6 in job N, and step 8 as job N+1 starts.",
        GEPA_LAYOUT,
    )


def example_reasoning_bank(theme: str, fonts) -> str:
    return loop_figure(
        theme,
        fonts,
        REASONING_BANK_CARDS,
        "The ideas of ReasoningBank at the steps of the loop, from top to bottom. The agent runs a task and calls "
        "the model through Reef. Inference stores each call. Samples: FinishedRunSamples makes one sample of the call that "
        "ends a run: a finished run is one sample, and no client reports. Control: one run is one job, the default job data. Training: algorithm.py "
        "labels the run with the judge and extracts memory items with the extractor, and memory.py writes one "
        "skill for each item. Evaluation: the none policy keeps the tree, and no task runs. Control commits "
        "the tree. The agent pulls the tree, and opens the skills that fit its task.",
        "ReasoningBank on Reef",
        "No client reports, and no step retrieves: the agent opens the skills that fit its task.",
        REASONING_BANK_LAYOUT,
    )


# Where each part of a deployment can run: what calls Reef, Reef's services, and where each part runs; the state below.
CHOICES_WIDTH, CHOICES_HEIGHT = 920, 808
CHOICE_COLUMNS = (24, 330, 646)
CHOICE_WIDTHS = (246, 260, 250)
# The middle column: the services, each with the line that says what it does.
SERVICES = [
    ("inference", "inference", "serves the model, stores each call"),
    ("control", "control", "reports, jobs, versions"),
    ("samples", "samples", "reports into samples"),
    ("training", "training", "runs each job"),
    ("evaluation", "evaluation", "scores a version on tasks"),
    ("data", "data", "uploads and imports"),
    ("harness", "harness", "gives agents the harness"),
]
# The left column: what calls Reef. (title, lines, the index of the service that it calls)
CALLERS = [
    ("Agents and apps", ["any OpenAI-compatible client", "Anthropic, Responses clients", "reef-client (Python)"], 0),
    ("Coding agents", ["Claude Code · Codex", "OpenCode · pi", "reef-client harness connect"], 6),
]
# The right column: where each part runs. (palette key, title, lines, the index of the service that uses it)
PROVIDERS = [
    ("inference", "Serving", ["SGLang or vLLM on your GPUs", "an upstream provider", "Tinker's sampler"], 0),
    ("training", "Training", ["Slime on your GPUs", "Tinker · Spindle on Modal", "your own backend"], 3),
    ("evaluation", "Task sandboxes", ["Docker on the host", "E2B · Modal"], 4),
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
        "connect with reef-client harness connect. Reef's seven services run in one process or one process each. "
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
# and the stores below. The deployment file selects each plug point, except the activation rule: the recipe file that
# a scenario mounts selects it.
INTERFACES_WIDTH, INTERFACES_HEIGHT = 920, 866
# The left column: the clients. (title, lines, the indexes of the services that it calls) A line that starts with a
# backquote is code.
CLIENTS = [
    ("Any client", ["`POST /v1/chat/completions", "`POST /reef/report", "the client contract (HTTP)"], (0, 1)),
    ("A coding agent", ["Claude Code · Codex", "OpenCode · pi", "`reef-client harness connect"], (6,)),
]
# The right column: the plug points. (palette key, title, the setting, the file of the setting, the base class, the
# index of the service that calls it)
PLUG_POINTS = [
    ("inference", "Serving runtime", "inference.serving", "deployment file", "RuntimeFactory", 0),
    ("control", "Activation rule", "activation", "recipe file", "ActivationRule", 1),
    ("training", "Training backend", "training.backend", "deployment file", "TrainingDeployment", 3),
    ("evaluation", "Sandbox", "sandbox", "deployment file", "RemoteExecutor", 4),
    ("harness", "Harness adapter", "harness.adapter", "deployment file", "AdapterDescriptor", 6),
]
# The advance of one DM Mono character, in pixels, at the size of a card's setting (12 px): 0.6 em.
MONO_ADVANCE_12 = 7.2
# The band under the three columns: the stores. (name, the setting, the base class)
STORES = [
    ("Records, commits, settings", "storage.record-backend", "ScenarioStorage"),
    ("Versions (artifacts)", "storage.artifact-backend", "ConfigurableRepositoryBackendFactory"),
    ("Data items", "storage.data-store", "DataStore"),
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
        "The plug points of a Reef deployment around its seven services. On the left, any client calls inference "
        "with POST /v1/chat/completions and control with POST /reef/report: the client contract. A coding agent "
        "connects to the harness service with reef-client harness connect. On the right, each plug point has a "
        "setting and a base class. The deployment file holds each setting, except activation: the recipe file "
        "that a scenario mounts holds it. Inference calls the serving runtime: inference.serving, RuntimeFactory. "
        "Control calls the activation rule: activation in the recipe file, ActivationRule. Training calls the "
        "training backend: training.backend, TrainingDeployment. Evaluation and training run tasks in a sandbox: "
        "sandbox, RemoteExecutor. The harness service gives the tree of the harness adapter: "
        "harness.adapter, AdapterDescriptor. Below, every service reads and writes the stores: "
        "storage.record-backend, ScenarioStorage; storage.artifact-backend, ConfigurableRepositoryBackendFactory; "
        "storage.data-store, DataStore; storage.segment-backend, SegmentStore; storage.task-file-backend, "
        "TaskFileStore.",
        "The production interfaces",
        "Each card is one plug point: the setting that selects it, and the base class of a class of your own.",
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
    card_height, card_gap, bottom = 86, 14, top + 62
    for kind, name, setting, setting_file, base, service in PLUG_POINTS:
        y = max(bottom, service_y[service] - card_height / 2)
        bottom = y + card_height + card_gap
        out.append(
            f'<rect x="{right}" y="{y}" width="{right_width}" height="{card_height}" rx="9" fill="{palette["card"]}" '
            f'stroke="{palette[kind]}" stroke-width="1.5"/>'
        )
        out.append(write(right + 16, y + 28, name, 16, palette[kind], 600))
        out.append(write(right + 16, y + 50, setting, 12, palette["ink"], mono=True))
        if setting_file == "recipe file":
            setting_end = right + 16 + MONO_ADVANCE_12 * len(setting)
            out.append(write(setting_end + 6, y + 50, "in the recipe file", 12, palette[kind], 600))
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
    "example-sdft": example_sdft,
    "example-gepa": example_gepa,
    "example-reasoning-bank": example_reasoning_bank,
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
