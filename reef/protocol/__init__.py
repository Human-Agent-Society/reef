"""Learning contracts for recipe and algorithm authors.

Use ``recipe`` to declare a program and issue calls, ``samples`` and ``training``
for algorithm inputs and outputs, and ``evaluation`` for scoring.
Use ``reports.Report`` to define feedback. ``records`` describes recorded requests.

Each domain can be imported with just the standard library. Services consume
these same values and own their transport, persistence and scheduling.
"""
