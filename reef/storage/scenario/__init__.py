"""The stored state of one scenario: the storage contracts, and the stores that combine or wrap them.

- ``store`` defines the scenario store (``ScenarioStore``), the scenario storage that opens it
  (``ScenarioStorage``), and the scenario's settings.
- ``records`` defines the record store, its results, its errors and the retention limits. ``record_items``
  implements it over the data store: each record is a record item of the scenario's owner.
- ``records.RecordAccess`` defines how Control can delegate appends and audit reads.
- ``commits`` holds the commit record, the registration metadata and their persisted formats.
  ``commit_history`` defines the commit history and combines one with any record store.
- ``samples`` holds the training samples of a scenario and its training state.
- ``evaluations`` defines the store of the artifact evaluations that clients ask a scenario for.
- ``item_storage`` defines ``ItemScenarioStorage``, the common base of data-store-backed scenario storages that
  owns scenario preparation and commit/record observers.
- ``observer`` defines the ``CommitObserver`` and ``RecordObserver`` contracts notified when scenario storages
  accept commits and records.
- ``data_service`` reads a scenario's task stores and lists its samples through the data service's routes, for
  recipe code in control (``DataServiceReads``).
- ``task_import`` defines ``TaskImport``, which prepares a scenario's owner, record items and imported Harbor
  tasks when a scenario opens.

These modules import ``reef.core``, ``reef.storage.data`` and each other. They import no SQL code.

Import each module directly; this package exports nothing.
"""
