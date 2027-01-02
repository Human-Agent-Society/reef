State Model: Records, Artifacts, and Operations
===============================================

A scenario's state is what Reef keeps of it across a restart. This page explains what the state holds, in which order
a commit changes it, and what recovery guarantees. It is for authors of storage or artifact backends, and for
debugging recovery.

.. note::

   To run and recover a deployment, start with `Restart and recovery
   <../user-guide/operate.rst#restart-and-recovery>`__ and `Back up a deployment
   <../user-guide/production.rst#back-up-a-deployment>`__.

The parts of the state
----------------------

A scenario's state is its records, its artifacts, the commits that changed them, and its recipe runs.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Part
     - What it is
   * - Record
     - One stored model call or report (`Record <../reference/glossary.rst#record>`__). Training on a record does not
       delete it.
   * - Artifact
     - An immutable component output, with an opaque ``artifact_id``.
   * - Selection
     - A map from components to artifacts: which artifact each component uses.
   * - Operation
     - A change or a training outcome, skipped ones included. Selecting an existing artifact adds an operation, not
       an artifact.
   * - Commit
     - One numbered entry in the scenario's commit history. It holds one operation, such as a training step, an
       activation or an import.
   * - Recipe run
     - One run of a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__: its config, its rounds, the
       results of its keyed actions, and the state that its scripts keep.

Two things are separate from the active selection:

- Publishing to the repository does not change the active selection.
- A snapshot is one state of the repository, with a revision. The revision is not an artifact ID.

Retention removes record bodies. Recovery cannot rebuild an evicted body.

Commit ordering
---------------

The transaction of the scenario store is the commit point. It appends the commit and updates the training counts of
the samples together. A commit with a new artifact runs in this order:

#. Publish the content and bind the artifact IDs.
#. Append the commit. It says whether the artifact becomes active.
#. Install the committed selections and move the repository pointer.
#. Apply the trainer's prepared state.

What you can rely on
--------------------

- Inference loads an artifact only after its commit is stored.
- A failed pointer move does not undo the commit. Later commits wait for the pointer.
- Recovery reconciles the history with the checkpoints, repairs repository pointers, and can adopt a checkpoint
  ahead of the history.
- After a restart, a running recipe run goes on from its stored round. A round whose script failed runs again as a new
  attempt, up to three attempts. An action that its script repeats with the same key finds the first result
  (`Keys <../reference/recipe-script-api.rst#keys>`__).
- Reef does not mark a record as used. A script that must train on each record once keeps its position in `state
  <../reference/recipe-script-api.rst#state>`__.
- Training runs outside the transaction. A retried job reuses its result or reconciles its progress. Unsaved
  optimizer work can run again (`checkpoint cadence <../user-guide/operate.rst#set-the-checkpoint-cadence>`__).
- Prepare-and-commit cycles run one at a time. External effects must still be idempotent or recoverable.
- One control process at a time writes a scenario's commits: the one that loaded the scenario while it held the
  control lease (``take_commits``). The store refuses a commit of any earlier one.

Where the contracts are
-----------------------

The docstrings state each contract:

- ``take_commits``, ``append_commit`` and ``recover`` in `ScenarioStore <../../reef/storage/scenario/store.py>`__.
- Artifact binding and publication in `Repository <../../reef/artifact/repository.py>`__.
- Training commits in `TrainingCommits <../../reef/control/scenario/training_commits.py>`__.
- Activation and restore in `ArtifactChanges <../../reef/control/scenario/artifact_changes.py>`__.
- Retention in the `record store <../../reef/storage/scenario/records.py>`__.
- Recipe runs and their rounds in the `round store <../../reef/control/recipe/rounds/store.py>`__.
