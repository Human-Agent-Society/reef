"""The operations that a client can ask of Reef, without HTTP.

An operation reads and changes scenarios through the dispatcher and the stores. A route in ``reef.control.api.routes``
reads the request, calls one operation, and writes the response.

- ``recipe_snapshot`` reads committed procedures and command receipts without loading a trainer.
- ``data`` creates, reads, queries, updates and deletes the data items of one owner. ``collections`` handles its
  collections and a scenario's benchmarks, and ``tasks`` its task archives and a scenario's task listing.
- ``data_transfer`` imports and exports items for the data service worker (``reef.data.worker``).
- ``artifact_evaluations`` handles the evaluations of an artifact that a client asks for.
  ``evaluation_settlement`` plans admission, early stops and final scores.
  ``evaluation_retries`` selects retry and resume work. ``evaluation_results`` applies settlement under the scenario lock.
  ``evaluation_scheduling`` queues retries and waiting work.
- ``recipe_rounds`` starts and stops a scenario's recipe runs and checks a round token's round; ``recipe_actions``
  carries out the actions of a round's scripts: read records, register a trajectory set, train, and set when the
  next round opens or finish the run. ``recipe_tasks`` registers the tasks that a script made as a benchmark, and
  reads the tasks that a script reaches. ``recipe_artifacts`` gives the scripts the files of an artifact, imports
  edited files as a new one, and adds an artifact to the candidates of a round. ``recipe_evaluations`` starts the
  evaluations of a round's scripts, and reads them.
- ``recipe_calls`` makes the calls that a recipe asks control for outside the trainer's lock: an evaluation start
  and a training request.
- ``scored_rollouts`` is Reef's own trajectory processor: it writes the scored rollouts of an evaluation into a
  trajectory set.
- ``artifact_imports`` imports an artifact into a scenario.
- ``scenario_files`` reads a scenario's artifact files.
- ``samples`` and ``sample_processing`` read a scenario's training samples and the work that makes them.
- ``harness`` holds the harness operations: the tree that a client pulls, the sync of a person's files, and the
  steps of a scenario. ``harness_imports`` commits a sync in control, for control's app and for the harness service.

Nothing here imports ``reef.control.api``, ``reef.deploy`` or aiohttp. The dispatcher, the scenario package and the workers do not
import this package.

Import each module directly; this package exports nothing.
"""
