"""Shared HTTP infrastructure, Control routes and Inference endpoints.

``reef.deploy`` starts processes and ``reef.server`` builds their dispatchers
and selects the HTTP application. See ``reef.data`` for the Data Service,
its public and internal endpoints and the clients that use them.

- ``app`` builds the combined, Control and Harness applications.
- ``routes`` holds public handlers, including reads shared with Data.
- ``pages`` holds the HTML pages that two of those handlers serve.
- ``inference`` handles model requests and the inference service.

``RequestHandling`` is the transport-free core — it parses ``x-reef-*``
headers, freezes the snapshot before every provider call so
concurrent publication cannot change what gets recorded, and stores each
exchange as a record; ``routes/`` are thin aiohttp adapters over it.
A route parses the ``x-reef-*`` headers and calls an operation of
``reef.control.operations``, which takes values and no headers.

Assembly wraps the scenario storage with ``reef.storage.scenario.task_import``, which
imports a deployment's Harbor tasks into each scenario when the scenario opens.

``ServiceSettings`` (``reef.config.settings``) is frozen, and recipe-specific config fields are not
fields on it: they ride in ``recipe_settings`` and each recipe extracts its
own, so defaults live with the recipe. HTTP modules never import a concrete
training backend; backend definitions load their optional execution adapters.

Adding a route: write a ``register_*`` function in a ``routes/`` module and
wire it into ``register_routes``. The handler raises domain errors and lets
``errors.ERROR_STATUS_TABLE`` translate them; a new error type that needs a
status other than 400 gets a row there, not a local try/except. A failure
that the request did not cause derives from ``reef.core.errors.InternalError``
and answers 500. The docs
contract check derives the route list from the HTTP sources, so the HTTP
API reference must name every route.
"""
