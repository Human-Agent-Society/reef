"""Config: the deployment configuration, which ``reef serve`` reads once and which stays fixed while Reef runs.

The deployment configuration sets the infrastructure: the model, inference, the training backend, storage, the
executors and the harness adapter. A recipe is not deployment configuration: a scenario mounts it at runtime
(RFC #1861), and the deployment file refuses the recipe sections (``layout``). ``parsing.mounted_recipe_settings``
reads a mounted recipe object into ``RecipeSettings``.

- ``settings``: the schema. ``ServiceSettings`` is the typed settings of a Reef server, and
  ``service_config_arguments`` derives each public setting from its fields.
- ``recipe_settings``: ``RecipeSettings`` is the typed settings of a recipe file, with ``recipe_config_arguments``.
- ``loading``: read a YAML file, and interpolate ``${VAR}`` from the environment and ``${dotted.path}`` from the
  file itself.
- ``layout``: translate the file's public sections to the resolved layout, and validate the values that the selected
  components declare.
- ``parsing``: turn a resolved configuration into ``ServiceSettings``, and a resolved recipe into ``RecipeSettings``.

``reef.deploy`` reads a file with these modules when ``reef serve`` starts, and ``reef.deploy.server`` builds each service
from the resulting ``ServiceSettings``.
"""
