"""A unit of work off the trainer thread: its receipt, its failure, and the resources that it owns."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SupportsReceipt:
    """The receipt of a job or of its result. The worker reads only this field.

    The caller defines the job and result types. Both types, and
    :class:`Failed`, use this class as their base.
    """

    receipt: str


@dataclass(frozen=True)
class Failed(SupportsReceipt):
    """The worker's result for a job that never finished."""
