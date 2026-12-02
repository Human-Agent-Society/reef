"""Shared value types, contracts, and root errors: the bottom of the dependency graph.

``config`` holds field declarations and value parsing shared by service,
recipe and runtime components; it does not discover or import components.

Nothing here implements storage behavior or I/O. Record storage interfaces
belong to ``reef.storage.scenario.records``; concrete record and artifact adapters build on the
shared identities and wire types defined here.

The admission bar is concrete: a type belongs here only when at least two
packages that do not depend on each other need it, and it carries no I/O.
``job_data`` and ``evaluation`` hold the values and candidate contracts shared
by runtimes and training; ``weight_layout`` holds the values that
``reef.train`` and ``reef.inference`` both read; ``requirements`` validates training-request requirements
and reads their snapshot-chain records.
``training_request`` validates TRAIN bodies at admission and holds the queued
request carried by a job's data. ``reasoning`` splits a sampled reply into its
reasoning and its answer for ``reef.inference.chat`` and ``reef.tinker.sampling``;
``reef.inference`` imports ``reef.tinker``, but the split is here because training
imports ``reef.tinker`` and never ``reef.inference``.
Anything with one consumer stays in that consumer — the ``x-reef-*`` header
parsing and the HTTP report envelope live in ``reef/api/wire.py`` — while the
typed report *body* is ``reports/`` here because four packages parse it.

The boundary is directional: core imports nothing above it. In particular
``reef.core`` never imports ``reef.artifact`` — ``snapshot`` lives here
so storage locators can be shared without pulling in backend implementations, and
``reef/artifact/artifact.py`` re-exports it. Pinned by
``tests/contributing/test_dependency_boundaries.py``.
"""

from reef.core.compat import older_names
from reef.core.errors import ReefError, ScenarioNotFoundError
from reef.core.records_types import AgentRecord, RequestType
from reef.core.reports import Report, ReportValidationError
from reef.core.snapshot import SnapshotRef

__all__ = [
    "AgentRecord",
    "ReefError",
    "Report",
    "ReportValidationError",
    "RequestType",
    "ScenarioNotFoundError",
    "SnapshotRef",
]

#: The older names of the classes that this package exports (``reef.core.compat``).
__getattr__ = older_names(__name__, globals(), {"ReportBase": "Report"})
