"""Observability: the experiment tracking and the record tracing of a scenario, and process-local measurements.

``base`` holds the provider-neutral experiment contracts, and ``commits`` turns the landed commits of a scenario
into experiment events. ``wandb`` is the W&B provider. ``tracing`` holds the ``observability.tracing`` settings, and
``open_telemetry`` exports record traces through OpenTelemetry. ``factory`` builds the experiment tracker and the
record observer of a deployment from its configuration. ``operations`` keeps small measurements that stay readable
during slow operations.
"""
