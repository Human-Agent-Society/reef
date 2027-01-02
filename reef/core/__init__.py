"""Shared values and errors built on the primitives in ``reef.protocol``.

``config`` holds field declarations and value parsing shared by the service
settings, the runtimes and the plugins. ``ConfiguredFactory.named`` imports the factory
that a ``type`` value names; the factory, not ``config``, builds the component.

Nothing here implements storage behavior or I/O. Record storage interfaces
belong to ``reef.storage.scenario.records``. The record types ``AgentRecord`` and ``RequestType``
are defined in ``reef.protocol.records``. ``records_types`` reads the artifact ID of a stored record
and holds the totals of records that retention removed (``RecordLoss``).

The admission bar is concrete: a type belongs here only when at least two
packages that do not depend on each other need it, and it carries no I/O.
``evaluation`` holds the candidate contracts shared by runtimes and training.
Job data values are defined in ``reef.protocol.training.job_data``.
``weight_layout`` defines saved weights, ``training_jobs`` defines checkpoint progress, and ``serving`` defines model routes, startup phases and the served artifact. ``requirements`` reads requirements across a snapshot chain.
``training_request`` adds resolved sample IDs and client context to a learning request.
``messages`` defines the service message base and field readers.
``cancellation`` waits for work that a cancelled coroutine must not leave behind.
``closing`` runs the steps that close several resources and keeps the error of each one.
``threads`` starts daemon threads before their owners store them for shutdown.
``recipe_rounds/`` reads a recipe directory, writes the Harbor task of one round and reads its tests' result.
``reasoning`` splits a sampled reply into its
reasoning and its answer for ``reef.inference.chat`` and ``reef.integration.tinker.sampling``;
``reef.inference`` imports ``reef.integration.tinker``, but the split is here because training
imports ``reef.integration.tinker`` and never ``reef.inference``.
``prompt_encoding`` turns a rendered chat prompt into token IDs and encodes only the text that is new since earlier
prompts, for ``reef.inference.chat`` and the rollouts of ``reef.train.slime_backend.engine_chat``.
``control_tokens`` keeps the control tokens of a prompt for its chat template, so the text of a message encodes as text.
``work/`` defines internal work items, queue contracts and service messages; ``work/inference`` defines the models
that a scenario serves.
``http/wire`` defines headers and report payloads.
Importing core does not construct a service or load the web server.
``trajectory/`` builds, links and renders the ATIF trajectories that the actions of
a recipe round, the stores and the training components all read.

The boundary is directional: core imports nothing above it. In particular
``reef.core`` never imports ``reef.artifact`` — ``snapshot`` lives here
so storage locators can be shared without pulling in backend implementations. This boundary is checked by
``tests/contributing/test_dependency_boundaries.py``.
"""
