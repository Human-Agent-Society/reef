"""Shared values and errors built on the primitives in ``reef.protocol``.

``config`` holds field declarations and value parsing shared by service,
recipe and runtime components. ``ConfiguredFactory.named`` imports the factory
that a ``type`` value names; the factory, not ``config``, builds the component.

Nothing here implements storage behavior or I/O. Record storage interfaces
belong to ``reef.storage.scenario.records``. The record types ``AgentRecord`` and ``RequestType``
are defined in ``reef.protocol.records``. ``records_types`` reads the artifact ID of a stored record
and holds the totals of records that retention removed (``RecordLoss``).

The admission bar is concrete: a type belongs here only when at least two
packages that do not depend on each other need it, and it carries no I/O.
``evaluation`` holds the candidate contracts shared by runtimes and training.
Job data values are defined in ``reef.protocol.training.job_data``. ``reports/`` holds the shared concrete
reports; their base class ``Report`` is defined in ``reef.protocol.reports``.
``weight_layout`` defines saved weights, ``training_jobs`` defines checkpoint progress, and ``serving`` defines model routes, startup phases and the served artifact. ``requirements`` reads requirements across a snapshot chain.
``training_request`` adds resolved sample IDs and client context to a learning request.
``messages`` defines the service message base and field readers.
``recipe_rounds/`` reads a recipe directory, writes the Harbor task of one round and reads its tests' result.
``reasoning`` splits a sampled reply into its
reasoning and its answer for ``reef.inference.chat`` and ``reef.integration.tinker.sampling``;
``reef.inference`` imports ``reef.integration.tinker``, but the split is here because training
imports ``reef.integration.tinker`` and never ``reef.inference``.
``work/`` defines internal work items, queue contracts and service messages; ``work/inference`` defines the models
that a scenario serves.
``http/wire`` defines headers and report payloads. ``recipe_commands`` defines submissions, revisions and receipts
shared by API clients, Control and Data.
Importing core does not construct a service or load the web server.
``trajectory/`` builds, links and renders the ATIF trajectories that the samples
classes, the stores and the training components all read.

The boundary is directional: core imports nothing above it. In particular
``reef.core`` never imports ``reef.artifact`` — ``snapshot`` lives here
so storage locators can be shared without pulling in backend implementations, and
``reef/artifact/artifact.py`` re-exports it. Pinned by
``tests/contributing/test_dependency_boundaries.py``.
"""

from reef.core.errors import ReefError, ScenarioNotFoundError
from reef.core.snapshot import SnapshotRef

__all__ = ["ReefError", "ScenarioNotFoundError", "SnapshotRef"]
