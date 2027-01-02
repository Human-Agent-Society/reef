"""The SQL implementation of the data store (``reef.storage.data``).

- ``tables`` defines the current tables and indexes (``data_tables``) and the matching query expressions.
- ``schema`` defines the ordered upgrades of earlier versions (``DATA_SCHEMA_STEPS``) and exposes ``data_tables``.
- ``database`` holds the database of the store (``SQLDataDatabase``): its tables, its transactions and the hooks of
  each SQL database, and the row reads and segment writes that the operations share.
- ``store`` holds the data store (``SQLDataStore``), which gives each operation of ``DataStore`` to the object of
  its module, and its SQLite and PostgreSQL subclasses (``SQLiteDataStore``, ``PostgresDataStore``).
- The operations, each an object that runs its SQL in the transactions of the database:

  - ``reads``: the reads of items by ID, by query and by group (``ItemReads``).
  - ``writes``: creates, with their group commit, updates and replaces (``ItemWrites``).
  - ``deletes``: deletes, restores and purges of items, and the delete of a scenario (``ItemDeletes``).
  - ``uses``: the uses of items by scenarios, and the locks of a write (``SQLItemUses``).
  - ``sets``: the sets of items, their holds by scenarios, and the task collections (``ItemSets``).
  - ``call_totals``: the call totals of the evaluation rollouts (``CallTotals``, RFC #1770).
  - ``retention``: the prune of record items and their losses (``RecordRetention``).
  - ``compaction``: the move of content into segments, and the delete of unused segments (``SegmentCompaction``).
  - ``job_directories``: the uses of the job data directories (``SQLJobDirectoryUses``).
- ``trajectory_nodes`` holds the trajectory nodes of the record items (``TrajectoryNodes``, RFC #1054).

Import each module directly; this package exports nothing.
"""
