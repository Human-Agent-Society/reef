Choose where a deployment stores its data
=========================================

Choose the stores before the first training job: changing a backend later does not move existing data. Keep the
SQLite defaults on one host; use PostgreSQL and shared stores across hosts. The
`storage settings <../reference/configuration-settings.rst#storage>`__ give every key, path and default.

Before you start
----------------

Stop every Reef process before you change a backend, back up or upgrade.

Use PostgreSQL for several hosts
--------------------------------

.. code:: bash

   uv pip install 'reef-infra[postgres]'

.. code:: yaml

   storage:
     record-backend: postgres
     record-database-url: ${REEF_RECORD_DATABASE_URL}
     record-database-schema: reef_records

The role must create schemas and tables. To check it, start Reef: it creates the schemas
``reef_records``, ``reef_records_coordination`` and ``reef_data``.

Isolate the data store
----------------------

The data store holds the data items (records, trajectories, tasks, artifacts). Deployments with different record
schemas still share ``reef_data``. To isolate one:

.. code:: yaml

   storage:
     data-store:
       module: reef.storage.sql.data:PostgresDataStore
       config:
         database_url: ${REEF_DATA_DATABASE_URL}
         schema: reef_data_acme

Every service must also reach the task files and either the segment files or ``<agent-record-dir>/job-directories``;
across hosts, use shared-store plugins. Once content is in segments, keep ``storage.segment-backend`` set, or Reef
cannot read it. To check it, read an uploaded item through a service on another host.

Store artifacts on Hugging Face
-------------------------------

.. code:: yaml

   storage:
     artifact-backend:
       module: reef.artifact.git_lfs:GitLFSRepositoryBackendFactory
       config:
         repository: https://huggingface.co/org/reef-artifacts
         refs: branches-and-tags
         token_env: HF_TOKEN

The default ``git_lfs`` backend needs Git LFS. ``HF_TOKEN`` must be able to write; an existing repository keeps its
ref layout. Writers that share a local repository need a filesystem where ``flock`` works; Reef cannot detect one
where it does not. To check it, start Reef: startup fails when ``HF_TOKEN`` is empty.

Record retention
----------------

``storage.agent-record-retention-max-bytes`` caps record bodies, not disk use: indexes and delayed cleanup take more,
and SQLite does not shrink its file. Reef skips a pending report whose records were removed and logs a warning; keep
backups for longer retention. To check it, the ``pipeline`` object of ``/reef/status`` counts evicted records.

Back up a deployment
--------------------

With all writers stopped, copy:

- the scenario, data and coordination databases, custom schemas included;
- the artifact repository with its Git LFS objects, or the plugin's storage;
- the task files, segment files and job directories;
- the training checkpoints, the backend ``state-dir`` and the harness ``evolution.state_dir``.

Working copies and caches can be rebuilt. Tinker artifacts also need their remote checkpoints and service.

Upgrade from a Reef that wrote older formats
--------------------------------------------

Back up first. The data store upgrades in one transaction, and older Reef versions then refuse it. A data store or
PostgreSQL record schema newer than this version fails without changes. This version reads only ``reef-commit/9`` and
``reef-scenario/8`` commits and scenario metadata, with no migration: for older formats, use a new deployment directory
or schema and create the scenarios again. Reef leaves the old data. To check it, read ``/reef/status``.

Related
-------

`Operate a deployment <operate.rst>`__ and `Run the services in separate processes <split-services.rst>`__.
See also: `Production interfaces <../developer-guide/production-interfaces.rst#storage>`__, for the base class of a
store of your own.
