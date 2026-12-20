"""Storage for the snapshot chain: every publication as an immutable snapshot.

The package owns bytes and heads — persisted, staged, materialized on
demand. *When* a head moves is the scenario committer's decision, one
level up. Boundaries this package holds:

- Repository backends are scenario-agnostic. A backend stores one
  repository; the factory owns the scenario-name-to-backend mapping. Nothing
  here knows what a scenario, trainer, or commit history is;
  ``ArtifactSnapshotChain``'s caller decides transaction ordering.
- Snapshots are immutable and heads move only by compare-and-swap
  (``activate`` takes ``expected``; ``publish`` takes
  ``expected_parent``), so concurrent publication conflicts loudly
  (``ArtifactConflictError``) instead of losing a snapshot.
- A ``local:`` snapshot has identity but no durable bytes; activation and
  a new training start refuse it as a source (``SnapshotNotRestorableError``).

Adding a storage backend: implement ``RepositoryBackend`` and an
``ArtifactBackend`` subclass whose ``build_backend`` makes it. A deployment
names the ``ArtifactBackend`` class in ``storage.artifact_backend``;
Git LFS is the built-in one. ``tests/artifact/test_reef_git_lfs.py``
and ``test_reef_artifacts.py`` show the contract a backend must satisfy.

Every scenario owns its root snapshot, a snapshot with no parent.
``RepositoryBackend.register`` stores it and makes it the scenario's head in
one atomic step; a second caller gets the winner's head. Scenarios share no
snapshot. A root that no artifact item starts holds the deployment's
``DefaultStart``: a few small text files that the configuration decides, and
no weight file.

An artifact of a weight component has one of three forms: its own weight files, a
reference to a Hugging Face commit that holds them (``REFERENCE_FILE``, RFC #995), or
a base root, which holds ``BASE_FILE`` alone and stands for the deployment's base
model (``reef.artifact.base_root``). A new scenario of a backend that trains a
base model starts from a base root, which the backend's facts write
(``TrainingBackendFacts.default_start``).

Every backend publishes a snapshot in two steps. ``publish(advance_head=False)``
stores resolvable files and metadata without moving the head. After the scenario
commit history holds the snapshot, ``commit_snapshot(ref, expected_parent=...)``
moves the head to it. The call changes nothing when ``ref`` is the head already,
and it rejects an unrelated head. A failed head move is repaired from the commit
history on restart; the head never overrides committed scenario state.

Every backend also holds stored content (``RepositoryBackend.contents``, a
``StoredContents``): named file trees that are no snapshot. The training service
stores the files of a checkpoint with ``contents.store``, and control commits them
by name with ``publish_stored`` (a backend implements ``publish_parts``), which makes
the snapshot of files that the backend holds already (``StoredFiles``). The process
that commits reads no file. ``contents.discard`` removes content; a snapshot keeps
its files.
"""
