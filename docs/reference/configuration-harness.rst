Harness evolution keys
======================

A harness evolution deployment has two parts:

- The deployment file's ``harness`` section: the harness that every scenario evolves. It holds the adapter, the
  harness binary, the models of the methods, where the tasks run, the coding agent and the state directory. The
  training service builds the harness training component from it.
- The recipe's ``recipe.config.evolution`` section: how the recipe evolves the harness. It holds the method, the
  seed tree, the limits of the jobs and the evaluation. Control gives these settings to each job of the recipe.

Use `GEPA's example file <../../recipes/gepa/examples/aime/gepa.yaml>`__ as a model. The `settings reference
<configuration-settings.rst#harness>`__ lists the keys and defaults of both sections.

.. code:: yaml

   recipe:
     implementation: recipes.gepa.recipe:GEPARecipe
     config:
       evolution:
         seed: seed
         evaluation:
           tasks: []
           scorer: harness.aime:AIMEAnswerScorer

   harness:
     adapter: pi
     state_dir: work/harness

The recipe section
------------------

Select a seed directory, a method and one evaluation task source: ``tasks``, ``task-manifest`` with ``tasks-root``,
or ``imported-tasks``. A seed change applies only to new scenarios. A recipe class that names its method or its
evaluation sets the defaults of ``evolution.method`` and ``evolution.evaluation.policy``.

The section refuses the keys of the ``harness`` section. For example, ``evolution.adapter`` fails with a message
that names ``harness.adapter``.

The models
----------

``harness.models`` names the models that a method calls besides the served model. For a named model, supply
``url`` without ``/v1`` and a ``model`` ID. Put credentials in ``api_key_env``. Each ``harness.model_metadata``
entry requires both ``context_window`` (positive token count) and ``reasoning`` (boolean). Use underscore keys in
``models.<name>`` and ``model_metadata``.

The coding agent
----------------

Set ``harness.agent`` for a method that runs a coding agent. Without it, a job whose method needs an agent fails
its check. Set ``harness.agent.adapter`` to a text-prompt adapter (default ``pi``). Reef installs its pinned binary
unless you provide one. An agent on the harness's own adapter with no ``binary`` runs on ``harness.binary``. Use
underscore keys in ``agent``.

The run sandbox
---------------

The coding agent uses the local sandbox unless you select another through ``harness.agent.sandbox`` or
``REEF_AGENT_SANDBOX``. The separate ``harness.sandbox`` object configures the runs when ``harness.executor``
differs from ``local``.

Use ``env_from`` to pass specific nonempty host variables. On the local sandbox executor, any ``egress_hosts`` entry
opens the entire network. E2B and Modal allow outbound internet and reject nonempty ``egress_hosts`` or ``limits``.
See `Sandboxes <../developer-guide/production-interfaces.rst#sandbox>`__ for setup.
