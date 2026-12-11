The harness section
===================

This page covers the ``harness`` section of the deployment file (``serve.yaml``): the harness that every scenario of
the deployment evolves. How a recipe evolves it (the method, the seed tree, the job and evaluation limits) is in the
recipe file: see `Harness evolution <../user-guide/recipes/recipe-file.rst#harness-evolution>`__. The `settings reference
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
   * - Where the runs of a harness recipe and the coding agent run
     - ``sandbox.harness-runs``, ``sandbox.harness-agent`` (`The sandboxes <#the-sandboxes>`__)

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

The sandboxes
-------------

The deployment file's ``sandbox`` section sets where a harness deployment runs programs. Each subsection names a
``provider``, with the provider's options beside it:

.. code:: yaml

   sandbox:
     harness-runs:          # the runs of a harness recipe
       provider: host       # none (default), host, e2b, modal, boxd, or package.module:ClassName
       egress_hosts: [api.e2b.dev]
     harness-agent:         # the coding agent of a method (harness.agent)
       provider: host       # host, none, e2b, modal, boxd, or package.module:ClassName

- ``none`` runs the program on the Reef host without isolation.
- ``host`` is the host's sandbox: bubblewrap on Linux, Seatbelt on macOS.
- Without ``sandbox.harness-agent``, the coding agent runs in the host's sandbox where the host has one. Where the
  host has none, the agent is off: the ``reefine`` method then answers in text, and a job of another method that
  needs the agent fails its check.

Limits:

- ``env_from`` passes the host variables that it names. Each one must be set and not empty.
- On the host sandbox, any ``egress_hosts`` entry opens the whole network.
- E2B, Modal and boxd allow outbound internet, and refuse a nonempty ``egress_hosts`` or ``limits``.
- A boxd machine is always isolated: it has no boxd credentials and joins no private network.
- Secrets scoped to the machine still reach commands outside Reef's jail, so do not scope a secret there that a task may not read.

For sandbox setup, see `Sandboxes <../developer-guide/production-interfaces.rst#sandbox>`__.
