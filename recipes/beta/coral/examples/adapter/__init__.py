"""The client side of CORAL test-time training: it connects a CORAL run to Reef.

- ``gateway_launcher``: puts the middleware inside CORAL's gateway.
- ``middleware``: stamps Reef's scenario and tag headers onto the gateway's calls, and captures Reef's receipts.
- ``journal``: the append-only journal of the calls, from which the watcher finds the calls of an attempt.
- ``watcher``: reads CORAL's attempt records on disk, and reports each one once.
- ``reporter``: one graded attempt as a ``POST /reef/report``.

``run_coral.py`` beside this package uses them.
"""
