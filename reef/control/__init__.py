"""The loaded scenarios of a process: their state and commits, and the workers that train them.

``scenario`` holds one scenario: its state, its commit ordering and its recovery. The modules at the package root
hold the dispatcher, the process-wide owner of every scenario:

- ``dispatcher`` holds :class:`Dispatcher`: the public scenario API, scenario
  deletion and idle unload, inline consumption, and the lifecycle of the
  background threads. It delegates scenario table management (creation, resolution,
  per-scenario locking) to :class:`reef.control.scenario.ScenarioRegistry`, then layers
  record acceptance and the training workers on top. Its methods are in five mixins:
  ``dispatcher_lifecycle`` (scenario lifecycle, deletion, idle unload, archive pruning and preload),
  ``dispatcher_commands`` (recipe command execution, procedure commit guards, and invocation run reads),
  ``dispatcher_records`` (record reads, record and request acceptance, sample listing), ``dispatcher_settings``
  (scenario settings, ownership, sync and contracts) and ``dispatcher_manager`` (training manager actions,
  artifact import and sync).
- ``assembly`` builds the service workers of each service role for the dispatcher.
- ``candidates`` answers the evaluation service's reads of a scenario: the candidate artifact and the tasks of a
  rollout. It also keeps the model calls and verifier trajectories of the rollouts.
- ``ingest`` validates records and appends them to one loaded scenario.
- ``operational_metrics`` logs the operational metrics of the loaded scenarios at a fixed interval.
- ``serving`` reads and changes what each scenario serves: the active artifact, the artifacts served beside it
  and their traffic weights.
- ``status`` builds the training status and runs its health checks.
- ``training_errors`` keeps the training errors and failure counts that the status
  and the operational metrics report.
- ``training_requests`` files, cancels and settles the training requests of a scenario in the
  ``training_requests`` queue (``reef.core.work.training_requests``).

``workers`` holds the background workers that the dispatcher runs. ``trainers`` holds the trainers of a scenario:
records into samples, samples into job data, and each job's progress into commits. ``operations`` holds the
operations that a client can ask of Reef, without HTTP; a route of ``api`` calls one.

``recipe`` holds the recipe contract that control runs on each scenario: the base recipe classes, their loading, and
the decision interface between control and a recipe. A scenario mounts a recipe at runtime: a recipe file over
``WeightTrainingRecipe``, or a class of the cookbook that subclasses these classes.

``api`` is the entry layer that serves HTTP requests. The dispatcher, workers,
operations and scenarios remain transport-independent and never import it.

Lock order: cycle locks, then a scenario's registry lock, then the
coordination lock of ``workers.training``, then the training errors lock.

Import each module directly; this package exports nothing.
"""
