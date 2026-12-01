Write a serving runtime
=======================

A serving runtime serves a scenario's snapshots through an engine or a provider, and binds each route to the artifact whose weights answer it.

See also: `Production interfaces <production-interfaces.rst#serving-runtime>`__, for the built-in runtimes and how
a deployment selects one.

What you implement
------------------

Runtime
~~~~~~~

- **Hook:** ``InferenceRuntime``: ``inference_handler``, ``activate_checkpoint`` and ``served_artifact``;
  ``endpoint_model_name`` for snapshots without weights; ``handler_for``, ``open`` and ``adopt`` to keep engines across a takeover.
- **Called by:** the `inference service <../reference/services.rst#inference>`__: the engine owner activates a snapshot
  before it routes traffic there, and every replica answers requests. Control reads ``serving_config``.
- **Selected by:** ``inference.serving: package.module:Factory``, a ``RuntimeFactory``, with ``inference.serving-config``.
- **Contract:** `interfaces.py <../../reef/inference/interfaces.py>`__ and `registry.py <../../reef/inference/registry.py>`__.

Engines with request pinning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Hook:** ``ServingEngines`` with ``request_pinning``, for saved weights loaded into running engines.
- **Called by:** the saved-weight runtime, when it opens and when it changes weights.
- **Selected by:** the runtime.
- **Contract:** `serving.py <../../reef/inference/serving.py>`__.

Rules
-----

- Keep the weight identity that ``served_artifact`` and ``ServingEngines.request_pinning`` state: a request uses only the weights
  of the artifact that its route names, and its response and record name that artifact.
  Headers, health checks and load-ID checks before a request do not prove identity.
- Check the load ID on every engine. Drain admitted requests for at most ``inference.timeout-s`` before a weight change,
  then interrupt the rest and recover. Clear prefix caches before the change.
- Refuse engine options that keep KV outside the engine (``require_no_external_kv_cache`` in
  `remote/config.py <../../reef/inference/remote/config.py>`__).
- After streaming starts, never retry on another artifact. An incomplete stream gets no receipt.
- All generation and weight updates go through the runtime; keep engine addresses private.
- A newer engine owner fences an old one's control calls with HTTP 412.

Test it
-------

A fake engine cannot prove weight identity. Use real engines and two artifacts whose outputs differ, and check the content,
the response's artifact and the record's artifact together. Write an ``InferenceQualification`` factory with a content-based ``OutputOracle``, and run:

.. code:: bash

   python -m tests.smoke.inference_cutover --target my_qualification:target --output /scratch/cutover

The output is a new or empty absolute directory outside the checkout; ``report.json`` lists the passed and uncovered checks.
For a native engine on one GPU, see ``python -m tests.smoke.native_inference --help``. CI does not run these checks.
