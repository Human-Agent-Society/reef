"""The SQL implementations of the stores, for SQLite and PostgreSQL.

Each subpackage implements the contracts of the storage package with the same name:

- ``scenario`` implements one scenario's state (``reef.storage.scenario``): the database of a scenario
  (``database``), its commit, training state, task and evaluation tables, and the scenario storage of each database
  (``sqlite``, ``postgres``).
- ``data`` implements the data store (``reef.storage.data``): ``schema`` defines its tables, ``store`` holds
  ``SQLiteDataStore`` and ``PostgresDataStore``, a module for each group of operations holds its object, and
  ``trajectory_nodes`` holds the trajectory nodes of the record items.
- ``coordination`` implements the coordination tables (``reef.storage.coordination``): ``schema`` defines them,
  ``database`` holds their database, ``work_queue``, ``served_models`` and ``control_lease`` each hold one store, and
  ``store`` opens them.

The modules at this level are shared by the three. ``setup`` holds the connection setup, ``tables`` the table
helpers, and ``schema_upgrades`` the version of a store's tables and the steps that upgrade them.

``scenario`` imports ``data``. No other subpackage imports another. Import each module directly; this package
exports nothing.
"""
