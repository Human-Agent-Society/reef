"""Tools for the tests of code on Reef: the stored state of a scenario, its samples, and a Slime save root.

A test imports from the modules of this package, and production code does not. The tools start no server, model or
GPU. Each tool is a whole operation for a test, such as "open this scenario". A name of another module is not a
tool: the package lists none.

- ``slime`` — ``complete_rollout`` and ``continues_rollout``: a save root of the Slime backend that holds a saved
  rollout, and the backend's answer to a save root that a process restored. The test of a process that runs one
  Slime job uses them.
- ``scenarios`` — ``scenario_session``: one scenario of a deployment's stores, opened as control opens it. A test
  writes the scenario's owner and evaluations with it before it runs code that reads them (``ScenarioReads``).
- ``samples`` — ``scenario_samples``: the samples of a scenario on a data store, as its trainers read them. A test of
  code that writes a scenario's data items checks the result with it.
"""
