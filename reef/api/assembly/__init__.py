"""The assembly of a service process from its settings (``reef.config.settings``).

- ``server`` builds the dispatcher, the registry and the app of a process.
- ``services`` builds the process of one service of a deployment (``reef serve --service NAME``).
- ``queue_transport`` configures optional queue HTTP access for split service processes.
- ``serving`` reads how a weight-training deployment serves its snapshots, from its ``inference`` settings.

Import each module directly; this package exports nothing.
"""
