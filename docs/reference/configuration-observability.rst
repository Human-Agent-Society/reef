Observability settings
======================

This page covers the ``observability`` section of the deployment file (``serve.yaml``): W&B experiment tracking for
training, and OpenTelemetry tracing for records. Each one works without the other. The `settings reference
<configuration-settings.rst#observability>`__ lists the keys too.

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

Set the W&B credentials in the environment of the Reef server, such as ``WANDB_API_KEY``.

.. list-table::
   :header-rows: 1
   :widths: 25 13 22 40

   * - Key
     - Type
     - Default
     - Meaning
   * - ``enabled``
     - boolean
     - ``false``
     - Turns on tracking.
   * - ``project``
     - string
     - ``reef``
     - The W&B project of the runs.
   * - ``entity``
     - string
     - Unset
     - The W&B user or team of the runs. Reef needs it for the URL of an offline run.
   * - ``group-prefix``
     - string
     - Unset
     - The W&B group is ``<group-prefix>/<scenario>``. Without a prefix, it is the scenario name.
   * - ``name-prefix``
     - string
     - The scenario name
     - A run is named ``<name-prefix>-segment-<N>``.
   * - ``tags``
     - list
     - ``[]``
     - The W&B tags of each run.
   * - ``mode``
     - string
     - ``online`` when ``enabled`` is true
     - ``online``, ``offline`` (local files for ``wandb sync``) or ``disabled``.
   * - ``directory``
     - string
     - Unset
     - The directory of the local run files. Reef creates it.
   * - ``upload-checkpoints``
     - boolean
     - ``false``
     - Uploads the files of each committed checkpoint as a W&B artifact.

- Open ``experiment.url`` in the job response to see the training metrics.
- W&B records ``operations/*`` metrics every ten seconds for each loaded scenario.
  ``operations/pipeline/queued_requests`` shows how many training requests wait.
- A restart resumes the same run. These start a new run: another recipe, training from another artifact, and a change
  to the project, the entity, the group prefix or the name prefix.
- For an offline run, set ``mode: offline`` and ``entity``. Run ``wandb sync`` to upload the files; the run URL opens
  after that.

Record tracing
--------------

This deployment file (``serve.yaml``) turns on tracing:

.. code:: yaml

   observability:
     tracing:
       enabled: true
       endpoint: ${OTEL_EXPORTER_OTLP_TRACES_ENDPOINT:?}
       authorization: ${REEF_TRACING_AUTHORIZATION:?}

Set both variables before you start Reef. ``REEF_TRACING_AUTHORIZATION`` holds the whole header value, such as
``Bearer <token>``.

.. list-table::
   :header-rows: 1
   :widths: 20 13 32 35

   * - Key
     - Type
     - Default
     - Meaning
   * - ``enabled``
     - boolean
     - ``false``
     - Turns on tracing.
   * - ``endpoint``
     - string
     - ``$OTEL_EXPORTER_OTLP_ENDPOINT``
     - The complete OTLP/HTTP URL for traces.
   * - ``authorization``
     - string
     - ``$REEF_TRACING_AUTHORIZATION``
     - The ``Authorization`` header for the tracing backend.
   * - ``headers``
     - object
     - ``$OTEL_EXPORTER_OTLP_HEADERS``
     - Other request headers, as a mapping of strings. It refuses ``Authorization``.
       The default applies when ``authorization`` is unset too.
   * - ``service-name``
     - string
     - ``reef``
     - The ``service.name`` of the spans.

- Traces connect inference, feedback and the commits that used each record.
- The span of a model call has a ``reef.tag.<name>`` attribute for each ``x-reef-tag-<name>`` header of the call.
- Traces include the request messages, replies and feedback. Use a backend that you trust to store that content.
- When an export fails, Reef logs it and continues to accept records.
