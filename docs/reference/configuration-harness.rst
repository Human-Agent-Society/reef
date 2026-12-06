The harness section
===================

This page covers the ``harness`` section of the deployment file (``serve.yaml``): the harness that every scenario of
the deployment evolves. How a recipe evolves it (the method, the seed tree, the job and evaluation limits) is in the
recipe file: see `Harness evolution <configuration-recipe.rst#harness-evolution>`__. The `settings reference
<configuration-settings.rst#harness>`__ lists every key and default.

A minimal example
-----------------

This deployment file (``serve.yaml``) declares a harness on the Pi adapter:

.. code:: yaml

   harness:
     adapter: pi
     state_dir: work/harness

The training service builds the harness training component from this section. Without it, the deployment has no
harness component, and a scenario cannot mount a harness recipe. For a complete file, see the
`deployment file of GEPA's example <../../recipes/gepa/examples/aime/serve.yaml>`__.

What the section sets
---------------------

.. list-table::
   :header-rows: 1

   * - You want to set
     - Key
   * - The harness adapter that the trees render for (default ``pi``)
     - ``harness.adapter``
   * - The harness binary (unset installs the adapter's pinned one)
     - ``harness.binary``
   * - The directory of each scenario's history and job records
     - ``harness.state_dir``
   * - The models that the methods call besides the served model
     - ``harness.models``, ``harness.model_metadata`` (`The models <#the-models>`__)
   * - The coding agent of a method
     - ``harness.agent`` (`The coding agent <#the-coding-agent>`__)
   * - Where the runs of a harness recipe run
     - ``harness.executor``, ``harness.sandbox`` (`The run sandbox <#the-run-sandbox>`__)

The models
----------

``harness.models`` names the models that a method calls besides the served model. Use underscore keys in
``models.<name>`` and ``model_metadata``.

- For each named model, set ``url`` without ``/v1`` and a ``model`` ID.
- Put the credential in an environment variable, and name it with ``api_key_env``.
- Each ``harness.model_metadata`` entry needs both ``context_window`` (a positive token count) and ``reasoning`` (a
  boolean). Reef uses it for an adapter that writes model metadata, such as ``codex``.

The coding agent
----------------

Set ``harness.agent`` for a method that runs a coding agent. Without it, a job whose method needs an agent fails its
check. Use underscore keys in ``agent``.

- Set ``harness.agent.adapter`` to a text-prompt adapter (default ``pi``).
- Reef installs the adapter's pinned binary unless you give one.
- An agent on the harness's own adapter with no ``binary`` runs on ``harness.binary``.

The run sandbox
---------------

Two settings choose the sandboxes:

- The coding agent uses the local sandbox, unless ``harness.agent.sandbox`` or ``REEF_AGENT_SANDBOX`` selects another.
- ``harness.executor`` selects where the runs of a harness recipe run (default ``local``). When it is not
  ``local``, the ``harness.sandbox`` object configures the runs.

Limits:

- ``env_from`` passes specific host variables that are not empty.
- On the local sandbox executor, any ``egress_hosts`` entry opens the whole network.
- E2B and Modal allow outbound internet, and refuse a nonempty ``egress_hosts`` or ``limits``.

For sandbox setup, see `Sandboxes <../developer-guide/production-interfaces.rst#sandbox>`__.
