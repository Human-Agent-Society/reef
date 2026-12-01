Write a harness adapter
=======================

A harness adapter connects a coding agent to Reef: which files Reef may evolve, how the agent reaches a model,
how a run starts it headless, and where it writes sessions.
Reef ships ``claude``, ``codex``, ``dsh``, ``hermes``, ``native``, ``opencode``, ``pi`` and ``python``.

See also: `Production interfaces <production-interfaces.rst#harness-adapter>`__, for the built-in adapters and how
a deployment selects one.

What you implement
------------------

Descriptor
~~~~~~~~~~

- **Hook:** an ``adapter.yaml``, with an optional ``renderer`` (``AdapterRenderer``) and ``execution_validator`` (``ExecutionValidator``).
- **Called by:** the training and evaluation services, which render the tree and run the agent, and the harness service,
  which gives the tree to clients (`Services <../reference/services.rst>`__).
- **Selected by:** ``recipe.config.evolution.adapter``. Register the adapter in ``BUILTIN_ADAPTERS``
  (`adapters/__init__.py <../../reef/harness/adapters/__init__.py>`__) or as a ``reef.harness_adapters`` entry point.
- **Contract:** `descriptor.py <../../reef/harness/adapters/descriptor.py>`__. Start from
  `pi's descriptor <../../reef/harness/adapters/pi/adapter.yaml>`__.

Trajectory reader
~~~~~~~~~~~~~~~~~

- **Hook:** ``TrajectoryReader``: ``__call__`` reads the session log, and ``to_atif`` converts it to ATIF.
- **Called by:** a run, after the agent exits.
- **Selected by:** ``sessions.format`` in the descriptor.
- **Contract:** `trajectory.py <../../reef/harness/runs/trajectory.py>`__.

Tree parts
----------

Declare only parts that work in every mode the adapter supports (`parts.py <../../reef/harness/adapters/parts.py>`__):

- **Merged by line:** ``rules`` (``rules.md``), ``skill`` (``skills/{name}/SKILL.md``), ``command`` and ``memory``
  (``commands/{name}.md``, ``memory/{name}.md``).
- **Merged by file:** ``extension`` (``extensions/{name}`` and its suffix), ``native_*`` (``native/``) and ``program`` (``program/{name}.py``).
- **Not synced:** ``config`` (``config/<target>.json``).

A minimal example
-----------------

A config check that keeps the model in Reef's binding (`matchers <../../reef/harness/adapters/matchers.py>`__):

.. code:: yaml

   checks:
     - key: [model, fallbackModel]
       match: IsAbsent()
       reason: Reef's binding selects the model

Rules
-----

- Pin the agent's version and stage its packages before Harbor runs. A run needs no package registry.
- Reserve the keys of the model binding and block other model routes. An error names the key, never the value.
- A renderer keeps no state, and raises ``RenderError`` to refuse a tree.
- Pass ``{token}`` only in environment variables. A client install needs ``run.layer``.
- Declare in ``run`` how the agent reads a Harbor task's skills and MCP servers; a task that needs an undeclared one fails.
- Use ``{context_window}`` and ``{max_output_tokens}`` where the agent sets token limits.
  A run's ``REEF_CONTEXT_WINDOW`` and ``REEF_MAX_OUTPUT_TOKENS`` override them
  (`evaluation environment <../reference/http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__). Without them, pi and OpenCode use the model metadata,
  else 128,000, and 32,000 output tokens; Codex uses the model metadata, else its defaults; the other adapters keep their defaults.

Test it
-------

Test the render, the model route and the session reader as `tests/harness/ <../../tests/harness>`__ does;
``tests/harness/data/harness_goldens/`` holds exact render output. Run a real task in each supported mode
(`tests/smoke/ <../../tests/smoke>`__ has one for each built-in agent).
