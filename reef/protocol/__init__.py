"""Learning contracts for recipe and algorithm authors.

Use ``samples`` and ``training`` for algorithm inputs and outputs, and ``evaluation`` for scoring.
``reports`` checks the score and the metadata of a report. ``records`` describes recorded requests.
``headers`` names the ``x-reef-*`` HTTP headers.

Each domain can be imported with just the standard library. Services consume
these same values and own their transport, persistence and scheduling.
"""
