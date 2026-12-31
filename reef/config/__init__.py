"""Config: the deployment configuration, which ``reef serve`` reads once and which stays fixed while Reef runs.

The deployment configuration sets the infrastructure: the model, inference, the training backend, storage, the
executors and the harness adapter. A recipe is not deployment configuration: it is a directory that
``reef recipe run`` runs on a scenario.

- ``settings``: the schema. ``ServiceSettings`` is the typed settings of a Reef server, and
  ``service_config_arguments`` derives each public setting from its fields.
- ``loading``: read a YAML file, and interpolate ``${VAR}`` from the environment and ``${dotted.path}`` from the
  file itself.
- ``layout``: translate the file's public sections to the resolved layout, and validate the values that the selected
  components declare.
- ``parsing``: turn a resolved configuration into ``ServiceSettings``.

``reef.deploy`` reads a file with these modules when ``reef serve`` starts, and ``reef.deploy.server`` builds each service
from the resulting ``ServiceSettings``.
"""
