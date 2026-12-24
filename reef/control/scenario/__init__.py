"""Scenario state, commit, and recovery contracts.

A scenario owns one runtime binding, trainer, artifact chain, and store session.
The modules follow these responsibilities:

- ``scenario`` exposes operations on one instance; ``binding`` freezes its
  deployment-selected components with their admission checks, and the runtime.
- ``registry`` owns loaded instances, per-scenario locks, and scenario
  archival coordination. It keeps each scenario's settings through the
  injected storage. It asks its ``admission.ScenarioAdmission`` before it
  creates or loads a scenario; the dispatcher unloads an idle scenario to free a load slot.
  It mounts a scenario's own recipe (``ScenarioSettings.recipe``) and loads the scenario again with it.
- ``access`` holds one loaded scenario under its lock at its newest commit
  (``ScenarioAccess``), for the dispatcher and the parts of control beside it.
  Outside control, it loads a newer instance after a commit or a change of the mounted recipe.
  The background load runs without the scenario lock.
- ``live_objects`` holds the runtime, the training components, the data store
  and the served endpoint that one process builds for the recipe
  (``LiveObjects``), and the functions that need both a recipe and one of
  those objects. A recipe is configuration and holds none of them.
- ``harness_parts`` gives the adapter of a scenario's harness, and names the parts that an artifact changes and that
  wait for a person's review.
- ``registration`` selects a new scenario's starting model or artifact and writes its root snapshot.
- ``factory_recovery`` resolves committed snapshots and restores repository and trainer state.
- ``factory`` opens storage, selects the mounted or deployment recipe, builds the trainer and replays records.
  It returns a complete ``Scenario`` and closes owned resources on failure.
- ``commit_sequence`` orders changes and publishes commit status. ``commit_artifacts`` resolves snapshots and recovers training starts.
  ``training_commits`` settles training jobs. ``artifact_changes`` applies imports, restores,
  syncs and changes to serving or training selections.
- ``snapshots`` queries snapshots, artifact content, and committed training metadata.
  It shares the commit sequence's publication lock. Writers take the operation lock
  before the publication lock; readers never take the operation lock, so long
  training preparation does not block serving. ``history`` pages retained
  records and commits for the dispatcher.
Persisted values and metadata encoding belong to ``reef.storage.scenario.commits``.
Recovery reads a ``CommitRecord`` (none at initial registration). Storage
contracts and implementations never import this package.

The aggregate never reaches back to its recipe; the factory and registry
compose recipes at construction. Application assembly supplies
its storage service; the dispatcher owns its lifecycle and each
scenario owns one opened session. Artifact publication and recovery ordering
remain in this package.
"""
