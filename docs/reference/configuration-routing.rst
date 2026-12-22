Scenario routing between students and teachers
==============================================

This page covers routing in the deployment file (``serve.yaml``): ``reef.routing-manifest``, which names a routing
manifest, and ``reef.routing-deployment``, which sets how the Semantic Router runs. The `settings reference
<configuration-settings.rst#server>`__ lists every key and default.

A minimal example
-----------------

This deployment file (``serve.yaml``) routes requests by a version 2 `routing manifest
<../../tutorials/semantic-router/manifest.example.yaml>`__:

.. code:: yaml

   reef:
     host: 127.0.0.1
     port: 8900
     tokens: ["${REEF_TOKEN:?}"]
     routing_manifest: /home/you/reef-routing/manifest.yaml
     routing_deployment:
       deployment_id: opd-routing
   inference:
     upstream_url: http://127.0.0.1:8101

- Set ``reef.tokens``. Leave ``training.backend`` unset.
- The manifest names the model of each target. A routed scenario's first request creates it, with the model of its
  default target.
- ``inference.upstream_url`` is the provider of a scenario that the manifest does not route. Such a scenario names
  its model (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__).
- The routed scenarios mount no recipe: they keep their records and train nothing.
- Start each model endpoint before you start Reef.

The `Semantic Router tutorial <../../tutorials/semantic-router/README.md>`__ walks through a full setup.

Write the manifest
------------------

- Give each target a model name, an immutable revision and an HTTP URL. Use ``api_key_env`` for credentials.
- List each scenario's allowed targets and its default target. The first matching keyword or domain rule wins.
- Only enabled targets can be defaults or rule targets.
- Set ``automatic_model`` to a name that differs from every target. A client can request it, or
  `pin a target <http-api-inference.rst#routed-deployments>`__.
- Include ``deployment``, even when it is empty.
- For domain rules, follow the `classifier setup
  <../../tutorials/semantic-router/README.md#route-by-a-pretrained-domain-classifier>`__.

Choose who runs the router
--------------------------

.. list-table::
   :header-rows: 1

   * - ``reef.routing-deployment.lifecycle``
     - Who runs Semantic Router
     - Change the policy by
   * - ``managed`` (default)
     - ``reef serve``
     - ``SIGHUP`` to Reef
   * - ``external``
     - You, one router beside each inference replica
     - Replacing the replicas

Managed routing lifecycle
-------------------------

Use Linux, Docker Compose and the local ``uni`` executor for every process. Bind Reef to loopback. Give each
deployment a unique ``reef.routing-deployment.deployment-id`` per user and host.

.. code:: bash

   python -m reef.deploy.routing.cli validate --config serve.yaml
   reef serve -c serve.yaml

Reef starts Semantic Router. To change targets or rules:

#. Keep the old endpoints available.
#. Send ``SIGHUP`` to Reef. New requests get 503 while the admitted requests drain.

Image, classifier and deployment changes need a restart. For recovery and image requirements, see the
`operator guide <../../tutorials/semantic-router/README.md#change-the-routing-policy>`__.

External router lifecycle
-------------------------

Set ``reef.routing-deployment.lifecycle: external``. Supply a Semantic Router image built from the pinned commit of
this Reef release. Each inference replica needs its own router on loopback.

#. Set ``REEF_SR_MANAGEMENT_TOKEN`` and ``REEF_SR_SELECTION_TOKEN``.
#. Generate the config, and start the router in the replica's network namespace. Run it as the user who generated
   the file.

   .. code:: bash

      python -m reef.deploy.routing.cli render --config serve.yaml --output /app/config/config.yaml

#. Start ``reef serve -c serve.yaml --service inference``. Wait until ``GET /readyz`` returns 200, then send
   requests.

To change the policy, replace the replicas. The ``snapshot_version`` of each record identifies the policy that
served it.
