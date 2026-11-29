"""Admission refusals that let Reef repeat an AgentENV sandbox create."""

from __future__ import annotations


def refused_capacity(status: int, message: object, error_code: object = None) -> bool:
    """Whether AgentENV reported that the create stopped before placement."""
    if error_code is not None:
        return status == 503 and error_code == "sandbox_capacity_unavailable"
    return (status == 503 and message == "no nodes available") or (status == 429 and message == "too many requests")
