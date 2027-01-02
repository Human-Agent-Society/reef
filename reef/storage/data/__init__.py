"""Training job directories and batch summaries live in ``job_data``.

The data store of a deployment: the data items of every owner, and the files and queues beside them (RFC #1028).

- ``store`` defines the data store interface (``DataStore``).
- ``items`` and ``sets`` hold the values of the store: items, stored sets and holds, with their errors.
  ``item_uses`` holds the reads of the uses of items by scenarios (``ItemUses``).
  ``metadata`` holds the rules of an item's metadata, and ``queries`` the checks of a read's arguments.
  ``item_writes`` checks creates and replacements and computes their stored digests.
  ``trajectory_writes`` holds the optional writes of trajectories and their sets in one transaction, and
  ``task_holds`` the optional hold of a benchmark together with its tasks.
- ``item_kinds`` holds the kinds of data items and the rules of each kind's content.
- ``tasks`` holds the contracts of the published Harbor tasks of a scenario, the task limits and the task file
  store. ``task_collections`` holds benchmarks and collections of task items.
- ``artifact_items`` holds the artifacts of a workspace as items.
- ``segments`` holds segment files, which keep the large content of items outside the database.
- ``job_data`` holds the read-only files of a training job. ``job_batches`` bounds parallel reads of its batches and
  task directories. ``training_job`` binds a queued job to a data reader.
- After a data write, ``sync`` asks Control to sync a scenario.

These modules import ``reef.core``, ``reef.core.work.data``, ``reef.protocol.training``, ``reef.storage.coordination`` and each other.
They import no SQL code.

Import each module directly; this package exports nothing.
"""
