Codebase structure
==================

This page says which package of ``reef/`` owns a change. The ``__init__.py`` docstring of each package states its contract and how to extend it.

Layers
------

.. figure:: ../assets/codebase-layers-light.svg
   :alt: The packages of reef/ in four layers, from top to bottom: entry, control, domain and foundation. Each box is a package and lists its subpackages. Imports go down.

A package imports from its own layer and from the layers below. It imports from no layer above, not even inside a function.

- **Entry**: how a command or an HTTP request reaches Reef.
- **Control**: the loaded scenarios, their commits and their workers.
- **Domain**: one package for each capability of learning, serving and agents.
- **Foundation**: the shared mechanisms, which know no domain.

For the processes of a deployment, see the `seven-service diagram <../user-guide/split-services.rst>`__.

Packages
--------

Each row gives a package its layer and its responsibility, and names its subpackages. ``tests/contributing/test_codebase_structure.py`` checks the table, the diagram, the package docstrings and the imports against the code.

.. list-table::
   :header-rows: 1
   :widths: 15 12 73

   * - Package
     - Layer
     - Responsibility
   * - ``deploy``
     - Entry
     - ``reef serve``: the configuration of a deployment, and the start, supervision and stop of its processes.
       ``routing/`` holds the commands of a routed deployment.
   * - ``api``
     - Entry
     - The HTTP process of each service: the assembly of its app, authentication, request handling, streaming and the
       pages. ``routes/`` holds the aiohttp routes.
   * - ``control``
     - Control
     - The loaded scenarios of a process, and the dispatcher that owns them: record intake and the training status.
       ``scenario/`` holds the state, commit order and recovery of one scenario, ``workers/`` the background workers,
       and ``operations/`` the operations that a client asks for, without HTTP.
   * - ``recipe``
     - Domain
     - The recipe contract that a method implements, its configuration and its loading. ``dataset/``,
       ``generated_tasks/`` and ``sft/`` are the built-in recipes.
   * - ``samples``
     - Domain
     - The record-to-sample stage: which records Reef trains on, and their samples. ``service/`` is the samples service.
       ``generator/`` is the generator service, which writes Harbor tasks, checks them and runs their rollouts.
   * - ``train``
     - Domain
     - Training: the training pipeline, the job loop and the training components. ``sample2job/`` is the sample-to-job
       stage. ``slime_backend/`` and ``tinker_backend/`` train weights, and ``harness_backend/`` evolves a harness
       tree. ``types/`` holds the commit and publication values of a job.
   * - ``evaluation``
     - Domain
     - Candidate evaluation: the evaluation rollouts of an artifact, the model endpoint that answers them, and the
       activation rules that decide whether an artifact serves. ``harness/`` evaluates harness candidates and keeps
       their scores.
   * - ``inference``
     - Domain
     - Inference contracts, the serving of published weights on engines, and the integrations. ``sglang/`` and
       ``vllm/`` integrate the two engines, and ``remote/`` serves from engines on another host.
   * - ``routing``
     - Domain
     - The Semantic Router integration: the routing manifest, the routing preview, and the router of a managed
       deployment.
   * - ``harness``
     - Domain
     - A harness as a file tree, rendered for one agent, run, and read back, and the capture proxy between a harness
       and its model. ``tree/`` is the tree and its rendering, ``adapters/`` maps each agent, ``tasks/`` runs one
       harness and reads its trajectory, ``harbor/`` plays Harbor tasks, and ``runners/`` holds ``reef-native``, the
       harness program that Reef ships.
   * - ``core``
     - Foundation
     - Shared value types, wire contracts, configuration parsing and root errors. ``reports/`` holds the typed report
       contracts, and ``tasks/`` the Harbor task values and their split manifests.
   * - ``storage``
     - Foundation
     - The storage contracts and their SQLite and PostgreSQL implementations (``sql/``): the stored state of one
       scenario (``scenario/``), the data store of a deployment (``data/``), and the coordination store of the work
       queues, the served models and the control lease (``coordination/``).
   * - ``artifact``
     - Foundation
     - The snapshot chain of each scenario: immutable snapshots, heads that move by compare-and-swap, the repository
       backends with Git LFS built in, and the components that a recipe declares.
   * - ``execution``
     - Foundation
     - Job scheduling, the ownership of local processes, and their cleanup. ``executor/`` starts the workers of the
       training and inference components and calls them. ``sandbox/`` runs harnesses and Harbor trials in isolation
       and transfers their files.
   * - ``observability``
     - Foundation
     - The experiment-tracking contract and its W&B provider, record tracing with OpenTelemetry, and process-local
       measurements of operations.
   * - ``tinker``
     - Foundation
     - The pieces of the Tinker SDK that the Tinker training component and the Tinker serving runtime share: sessions,
       sampling and the artifact manifest.

Outside the packages:

- ``reef/cli.py`` is the ``reef`` command, and ``reef/__init__.py`` exports the public names. No package imports them.
- ``recipes/`` holds the methods, and ``tutorials/`` the runnable examples. ``reef`` never imports them, and the wheel does not ship them.
- ``tests/`` holds the tests (``tests/AGENTS.md`` maps its suites), ``docs/`` this documentation, and ``docker/`` the images.

Change the structure
--------------------

Change the code and its map in one pull request. When a change adds, removes, renames or moves a package or a subpackage, or changes what a package owns:

1. Update the package's row in the table above, and the docstring of its ``__init__.py``.
2. Draw the diagram again: ``.venv/bin/python .github/scripts/check_codebase_structure.py --write``.
3. Run ``pytest tests/contributing/test_codebase_structure.py``. It fails when a package or a subpackage has no row, when a module imports from a higher layer, and when the diagram is stale.

To move a package to another layer, change its layer in the table, and move the imports that the new layer does not allow.

Extending Reef
--------------

Read the package's ``__init__.py`` for its contract. Put method-specific code in ``recipes/<name>/``.

- `Recipes <../developer-guide/write-a-recipe.rst>`__ and `harness methods <../developer-guide/write-a-harness-method.rst>`__
- `Training backends <../developer-guide/training-backends.rst>`__ and `serving runtimes <../developer-guide/serving-runtimes.rst>`__
- `Harness adapters <../developer-guide/harness-adapters.rst>`__ and `task generators <../developer-guide/task-generators.rst>`__
- `Snapshot components <../developer-guide/components.rst>`__ and `worker executors <../developer-guide/executors.rst>`__
