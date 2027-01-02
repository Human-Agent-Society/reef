"""The SQL implementation of the coordination tables (``reef.storage.coordination``).

- ``schema`` defines the tables and their indexes (``coordination_tables``).
- ``database`` holds the database of the tables (``CoordinationDatabase``): its transactions, its two change counters,
  and its SQLite and PostgreSQL subclasses.
- ``work_queue`` holds the work queues (``SQLWorkQueue``). Its log store is in ``work_queue_logs``
  (``SQLWorkLogs``) and its sweeps are in ``work_queue_maintenance`` (``SQLWorkMaintenance``).
  ``work_queue_claims`` gives items to workers (``SQLWorkClaims``). ``work_queue_reads`` has the reads of the queue
  (``SQLWorkReads``), and ``work_queue_rows`` the single rows that these parts share (``SQLWorkRows``).
  ``work_queue_jobs`` keeps the records and the locks of training jobs (``SQLJobRecords``, ``SQLJobLocks``).
- ``served_models`` holds ``served_models`` (``SQLServedModels``).
- ``control_lease`` holds the control lease (``SQLControlLease``).
- ``request_receipts`` commits an idempotent request and its reply in one queue transaction.
- ``store`` opens the tables in a deployment's database (``open_coordination``).

Import each module directly; this package exports nothing.
"""
