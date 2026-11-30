Run the services in separate processes
======================================

``reef serve`` runs all seven services in one process. Split them to scale workers or keep inference up while control
restarts. `Services <../reference/services.rst>`__ gives each service's work, routes and replicas.

.. figure:: ../assets/services-light.svg
   :alt: The seven services exchange work through the shared store. Control queues work and the inference owner starts engines.

Before you start
----------------

Every host needs the same Reef version, configuration and ``REEF_TOKEN``, and shared `stores <storage.rst>`__.

Start the services
------------------

.. code:: bash

   reef serve -c deploy.yaml --service inference --reef.port 8902

Run one process per service, each on its own port and with its own ``storage.artifact-work-dir`` and
``storage.artifact-cache-dir``. Start external engines and backends yourself. The training host needs write access to
checkpoints, the training credentials and dependencies, and the harness ``evolution.state_dir``.
To check it, ``curl -f`` each process's ``/healthz``.

Route the requests
------------------

Send each request to the service that lists its route (`Services <../reference/services.rst#the-services>`__). Only
inference answers model requests:

- Set ``harness.inference-url`` to an inference address that harness clients reach.
- For a composite recipe, set ``reef.served-url`` to an inference address that the other services reach.

``reef-client harness connect`` also lists and creates scenarios, so point it at control. Other harness clients can
call the harness service. Keep engine addresses private. After 30 seconds without control, a data write returns
``synced: false`` and a harness import returns 503; both stay queued, and sending the same files again waits for the
first import.

Restart a service
-----------------

- **Control:** inference and queued work continue; new work and data sync wait. A standby takes over. Send control
  traffic to the instance that answers ``/healthz``. To upgrade, start the new standby before you stop the active one.
- **Inference:** when another replica takes over the engines, it starts them again, local and remote, and requests in
  flight end. Poll `startup status <../reference/http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__ before you send traffic.
  Restart inference after a reset of the coordination store.
- **Training:** jobs wait and consume no samples. Tinker and Spindle imports return 503 after 60 seconds.
- **Evaluation:** with ``evaluation.on-stop: finish``, set ``evaluation.finish-timeout-s`` below the supervisor's kill
  deadline. A forced kill uses up an attempt, and the retry waits for the lease to expire.

To check a restart, read ``GET /reef/status`` on control.

Related
-------

`Storage <storage.rst>`__ and `Operate a deployment <operate.rst>`__.
