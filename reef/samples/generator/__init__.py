"""The client of a task generator that runs as its own HTTP service.

- ``client``: the steps of a proposal, a check and a rollout as asynchronous calls (``Generator``, ``HttpGenerator``).
- ``inputs``: reads the assets for a ``reef.protocol.samples.generator.TaskGenerationRequest``.
- ``wire``: the Harbor adapter for the JSON forms in ``reef.core.http.generator``.
"""
