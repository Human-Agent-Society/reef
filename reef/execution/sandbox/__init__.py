"""Process execution and isolation for harnesses and Harbor trials.

The ``bwrap`` and ``seatbelt`` packages hold the local sandboxes of Linux and macOS. The E2B and
Modal packages hold their executors and trial environments, and the boxd package holds its executor. A deployment
on another E2B-compatible service subclasses the E2B trial environment (``REEF_E2B_TRIAL_ENVIRONMENT``). Shared
session, file-transfer and tunnel support lives in ``remote``. ``handoff`` defines how restartable work moves its
sandboxes when their service asks. ``harbor_cli`` builds the ``harbor run`` command of one trial, and ``round_trial``
runs one round of a recipe (RFC #2370) as a Harbor trial.
"""
