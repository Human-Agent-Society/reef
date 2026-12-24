#!/usr/bin/env python3
"""One round of the basic recipe.

Read the scenario's reports. When at least ``reports`` of them have a score, end the run: its reason gives their number
and their mean score. Else the next round opens once as many reports came as are missing, and reads them all again.
"""

import math
import statistics

from reef_client.recipe import Reef

reef = Reef.from_env()
needed = int(reef.config["reports"])
if needed < 1:
    raise SystemExit("reports is from 1")

scores: list[float] = []
last = 0
for report in reef.records(request_type="report"):
    last = report["sequence"]
    score = report["score"]
    if isinstance(score, int | float) and not isinstance(score, bool) and math.isfinite(score):
        scores.append(float(score))

if len(scores) < needed:
    reef.resume_when(new_records=needed - len(scores), after_sequence=last, request_type="report")
else:
    reef.finish(f"read {len(scores)} reports: the mean score is {statistics.fmean(scores):.3f}")
