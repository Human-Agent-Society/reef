"""The context of a serving work, for a test of a serving runtime.

The serving worker of Reef runs each call to a runtime (``InferenceRuntime``) inside ``serving_work``, and collects
the startup reports of the runtime through ``reporting_startup``. A runtime reads that context with ``stopping``,
``redeploying`` and ``report_startup``. A test of a runtime calls it inside the same blocks:

- ``serving_work``: a block in which the runtime sees the stop events, whether a person asked to deploy again, and
  the evaluation that the work serves.
- ``reporting_startup`` with a ``StartupReporter``: a block in which the reports of the runtime reach the reporter.
  A test gives a reporter that keeps them in a list.
"""

from reef.inference.startup import StartupReporter, reporting_startup, serving_work

__all__ = ["StartupReporter", "reporting_startup", "serving_work"]
