Observability settings
======================

This page covers the ``observability`` section of the deployment file (``serve.yaml``): W&B experiment tracking for
training, and OpenTelemetry tracing for records. Each one works without the other. Keys in this section take
underscores only. The `settings reference <configuration-settings.rst#observability>`__ lists every key and default.

.. list-table::
   :header-rows: 1

   * - You want to
     - Turn on
     - Install
   * - See training metrics and the state of each scenario
     - ``observability.wandb``
     - ``reef-infra[wandb]``, and W&B credentials on the Reef server
   * - Trace each record from inference to the commits that used it
     - ``observability.tracing``
     - ``reef-infra[opentelemetry]``, and an OTLP/HTTP endpoint

Experiment tracking
-------------------

This deployment file (``serve.yaml``) turns on W&B:

.. code:: yaml

   observability:
     wandb:
       enabled: true
       project: reef

- Open ``experiment.url`` in the job response to see the training metrics.
- W&B records ``operations/*`` metrics every ten seconds for each loaded scenario.
  ``operations/pipeline/ready_samples`` shows how many samples are ready for training.
- A restart resumes the same run. A change to the project, entity, group prefix or name prefix starts a new run.
- For an offline run, set ``entity``, and run ``wandb sync`` to get the run URL.

Record tracing
--------------

This deployment file (``serve.yaml``) turns on tracing:

.. code:: yaml

   observability:
     tracing:
       enabled: true
       endpoint: ${OTEL_EXPORTER_OTLP_TRACES_ENDPOINT:?}
       authorization: ${REEF_TRACING_AUTHORIZATION:?}

- Traces connect inference, feedback and the commits that used each record.
- Traces include the request messages, replies and feedback. Use a backend that you trust to store that content.
- When an export fails, Reef logs it and continues to accept records.
