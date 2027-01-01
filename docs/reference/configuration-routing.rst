Scenario routing between students and teachers
==============================================

With routing, Reef sends each request of a scenario to one of several model endpoints, such as a student and a teacher.
A `Semantic Router <https://github.com/vllm-project/semantic-router>`__ picks the endpoint by the rules of a routing
manifest. Two keys of the deployment file (``serve.yaml``) set it up: ``reef.routing-manifest``, the path of the
manifest, and ``reef.routing-deployment``, which says how the router runs. A deployment with routing trains nothing.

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
- A managed deployment serves only the scenarios in the manifest. A request for another scenario gets HTTP 403
  (``unknown_scenario``) before any provider is called.
- The routed scenarios run no recipe: they keep their records and train nothing.
- Start each model endpoint before you start Reef.

The `settings reference <configuration-settings.rst#server>`__ lists the keys of ``reef.routing-deployment``. The
`Semantic Router tutorial <../../tutorials/semantic-router/README.md>`__ walks through a full setup.

Write the manifest
------------------

The manifest is a YAML or JSON file. This one routes a request that contains ``reef_teacher_required`` to the teacher,
and every other request to the student. Use an immutable revision of each model:

.. code:: yaml

   schema_version: 2
   automatic_model: auto
   deployment: {}
   targets:
     code-student:
       provider_model: code-student
       revision: 0123456789abcdef0123456789abcdef01234567
       url: http://127.0.0.1:8101
       role: student
     code-teacher:
       provider_model: code-teacher
       revision: 89abcdef0123456789abcdef0123456789abcdef
       url: http://127.0.0.1:8102
       role: teacher
   scenarios:
     code-opd:
       default_target: code-student
       targets: [code-student, code-teacher]
       rules:
         - name: teacher_requested
           keywords: [reef_teacher_required]
           target: code-teacher

Reef refuses an unknown key and a null value. The keys of the manifest take underscores:

.. list-table::
   :header-rows: 1
   :widths: 25 13 15 47

   * - Key
     - Type
     - Default
     - Meaning
   * - ``schema_version``
     - integer
     - Required
     - ``2``.
   * - ``automatic_model``
     - string
     - Required
     - The model name with which a client asks Reef to choose. It must differ from every target. A client can also
       `pin a target <http-api-inference.rst#routed-deployments>`__.
   * - ``deployment``
     - object
     - Required
     - The router image (``semantic_router_image``) and the domain classifier (``domain_classifier``). It can be empty:
       ``{}``.
   * - ``targets``
     - object
     - Required
     - The model endpoints by target name. A name must not start with ``reef-entrypoint/``.
   * - ``scenarios``
     - object
     - Required
     - The routed scenarios by name. ``default`` and ``global`` are reserved.

Each entry of ``targets``:

.. list-table::
   :header-rows: 1
   :widths: 25 13 15 47

   * - Key
     - Type
     - Default
     - Meaning
   * - ``provider_model``
     - string
     - Required
     - The model name that the endpoint answers to.
   * - ``revision``
     - string
     - Required
     - The immutable revision of the model.
   * - ``url``
     - string
     - Required
     - The HTTP(S) URL of the endpoint, without credentials, query or fragment.
   * - ``role``
     - string
     - Unset
     - A label of your choice, such as ``student`` or ``teacher``.
   * - ``api_key_env``
     - string
     - Unset
     - The environment variable that holds the key of the endpoint.
   * - ``enabled``
     - boolean
     - ``true``
     - ``false`` keeps the target in the manifest, but no request reaches it. A default or a rule needs an enabled
       target.

Each entry of ``scenarios``:

.. list-table::
   :header-rows: 1
   :widths: 25 13 15 47

   * - Key
     - Type
     - Default
     - Meaning
   * - ``default_target``
     - string
     - Required
     - The target of a request that matches no rule.
   * - ``targets``
     - list
     - Required
     - The targets that the scenario can use.
   * - ``rules``
     - list
     - ``[]``
     - The rules, in order. The first match wins.

Each rule has either ``keywords`` or ``domains``:

.. list-table::
   :header-rows: 1
   :widths: 25 13 15 47

   * - Key
     - Type
     - Default
     - Meaning
   * - ``name``
     - string
     - Required
     - 1 to 64 letters, digits, ``_`` or ``-``, starting with a letter. ``default`` is reserved.
   * - ``target``
     - string
     - Required
     - The target of a matching request.
   * - ``keywords``
     - list
     - Unset
     - Texts to find in the request.
   * - ``match``
     - string
     - ``any``
     - ``any`` needs one of the keywords, and ``all`` needs every one.
   * - ``case_sensitive``
     - boolean
     - ``false``
     - Whether a keyword must match the case.
   * - ``domains``
     - list
     - Unset
     - Domains that the classifier can predict. They need ``deployment.domain_classifier`` (`classifier setup
       <../../tutorials/semantic-router/README.md#route-by-a-pretrained-domain-classifier>`__).

Check a manifest before you start Reef:

.. code:: bash

   python -m reef.deploy.routing.cli validate --config serve.yaml

Output:

.. code:: json

   {"valid": true, "snapshot_version": null, "docker_mutations": 0, "image_resolution_required": true}

``image_resolution_required`` means that the manifest names no router image, so ``reef serve`` builds the pinned one on
its first start. An invalid manifest prints ``routing validate failed:`` with the reason, and exits with status 1.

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

``reef serve -c serve.yaml`` starts Semantic Router and then Reef. To change targets or rules:

#. Keep the old endpoints available.
#. Send ``SIGHUP`` to Reef. New requests get 503 while the admitted requests drain.

Image, classifier and deployment changes need a restart. For recovery and image requirements, see the
`operator guide <../../tutorials/semantic-router/README.md#change-the-routing-policy>`__.

External router lifecycle
-------------------------

Set ``reef.routing-deployment.lifecycle: external``. Build a Semantic Router image from the pinned commit of this Reef
release, and name it in ``deployment.semantic_router_image`` of the manifest. Each inference replica needs its own router
on loopback.

With this lifecycle, scenarios outside the manifest use the ordinary inference routes and
``inference.upstream_url``. Each such scenario names
its model (`The model of a scenario <http-api-scenarios.rst#the-model-of-a-scenario>`__).

#. Set ``REEF_SR_MANAGEMENT_TOKEN`` and ``REEF_SR_SELECTION_TOKEN``.
#. Generate the config, and start the router in the replica's network namespace. Run it as the user who generated
   the file.

   .. code:: bash

      python -m reef.deploy.routing.cli render --config serve.yaml --output /app/config/config.yaml

#. Start ``reef serve -c serve.yaml --service inference``. Wait until ``GET /readyz`` returns 200, then send
   requests.

To change the policy, replace the replicas. The ``snapshot_version`` of each record identifies the policy that
served it.
