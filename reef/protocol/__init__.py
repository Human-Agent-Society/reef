"""Public contracts for Reef extension authors and API callers.

Use ``recipe`` to declare a program and issue calls, ``samples`` and ``training``
for algorithm inputs and outputs, and ``evaluation`` for scoring.
``records`` and ``headers`` describe requests and reports. ``artifact``,
``weights`` and ``inference`` describe what a runtime serves.

Each domain can be imported with just the standard library. Services consume
these same values and own their transport, persistence and scheduling.
"""
