"""The loaded scenarios of a process: their state and commits, and the workers that train them.

``scenario`` holds one scenario: its state, its commit ordering and its recovery. The modules at the package root
hold the dispatcher, the process-wide owner of every scenario:

- ``dispatcher`` exposes the scenario operations and owns worker startup and shutdown.
- ``dispatcher_lifecycle`` manages lease loss, deletion, idle unload and preload.
- ``dispatcher_records`` reads records, accepts records and requests, and lists samples.
- ``dispatcher_settings`` manages scenario settings, ownership, item sync and contracts.
- ``dispatcher_manager`` builds training manager views and applies actions.
- ``artifacts`` imports and syncs artifacts and selects the starting artifact for training.
- ``assembly`` builds the service workers of each service role for the dispatcher.
- ``evaluation_reads`` and ``evaluation_reads_calls`` query evaluations, rollouts and stored calls.
  ``evaluation_trajectories`` assembles their trajectories. ``evaluation_progress`` computes rollout state and scores.
- ``data_access`` defines the stores and image policy that data operations share.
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
