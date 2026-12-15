"""The SQL implementation of one scenario's state (``reef.storage.scenario``).

- ``recipe_journal`` fences a procedure commit with the Control lease and any queue claim.
- ``database`` holds ``SQLScenarioDatabase``: the settings table of a scenario, and the transactions that its stores
  share.
- ``commits``, ``samples``, ``tasks`` and ``evaluations`` define the commit, training state, task and evaluation
  tables in that database, and implement their operations once for both databases.
- ``sqlite`` and ``postgres`` supply the connections, the table creation and the retention of each database, and
  assemble its scenario storage (``SQLiteScenarioStorage``, ``PostgresScenarioStorage``).

Import each module directly; this package exports nothing.
"""
