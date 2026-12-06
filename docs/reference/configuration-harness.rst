The harness section
===================

The ``harness`` section of the deployment file declares the harness that every scenario of the deployment evolves.
It holds the adapter, the harness binary, the models of the methods, where the tasks run, the coding agent and the
state directory. The training service builds the harness training component from it. A deployment without this
section has no harness component, and a scenario cannot mount a harness recipe.

How a recipe evolves the harness (the method, the seed tree, the limits of the jobs and the evaluation) is recipe
content: see `Harness evolution <configuration-recipe.rst#harness-evolution>`__. The `settings reference
<configuration-settings.rst#harness>`__ lists the keys and defaults of the ``harness`` section.

Use the `deployment file of GEPA's example <../../recipes/gepa/examples/aime/serve.yaml>`__ as a model. This
``harness`` section of a deployment file (``serve.yaml``) runs the Pi adapter:

.. code:: yaml

   harness:
     adapter: pi
     state_dir: work/harness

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
