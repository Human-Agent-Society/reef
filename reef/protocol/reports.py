"""The rules that every report keeps, whatever recipe reads it.

A recipe can add a JSON Schema for the reports that it takes (``reef.core.recipe_rounds.report_schema``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from reef.protocol.base import ReefError

__all__ = ["ReportValidationError", "validate_report_payload"]


class ReportValidationError(ReefError):
    """A report violates its schema or reference contract.

    The message names the offending field and rule, because it travels to
    the HTTP 400 body at ingress.
    """


def validate_report_payload(payload: Mapping[str, Any]) -> None:
    """Reject removed eligibility controls and malformed optional scores."""
    metadata = payload.get("metadata")
    training = metadata.get("training") if isinstance(metadata, Mapping) else None
    if isinstance(training, Mapping) and "eligible" in training:
        raise ReportValidationError("metadata.training.eligible is not supported; reports cannot opt out of training")
    score = payload.get("score")
    if score is None:
        return
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ReportValidationError("score must be a number")
    if not math.isfinite(score):
        raise ReportValidationError("score must be finite")
