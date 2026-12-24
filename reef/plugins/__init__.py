"""The plugin kinds of Reef: what a deployment or a recipe can write to extend Reef.

Each module of this package is one kind of plugin. It lists the base classes to implement, the classes that their
signatures name, the errors of their contracts, and the built-in classes to build on or to select in a setting. Its
docstring says what Reef calls and when. Code outside Reef imports from the module of the kind that it writes.

- ``activation``: whether a version that training made serves.
- ``artifact_backend``: where the versions of a model or a harness are kept.
- ``control_policies``: admission of scenarios, processing of trajectories, export archives.
- ``data_store``: the items of a deployment, and the files and segments beside them.
- ``evaluation``: task templates, the preparation and the run of one rollout, and the read of each trial.
- ``harbor_task``: the directory of a Harbor task, and the lab and the agent of its rollouts.
- ``harness``: the adapter of an agent, the tree of a harness, and the run of one rollout.
- ``inference_runtime``: what answers the model calls of a scenario.
- ``recipe_host``: a recipe, and the process that holds it.
- ``samples``: how records become samples, and samples become jobs.
- ``sandbox``: the cloud provider of the harness runs, and the sandboxes of a rollout with their handoff when a worker
  stops.
- ``task_generator``: what makes new tasks for a scenario.
- ``training_backend``: what turns a job of samples into a new artifact.
- ``training_manager``: what a scenario in ``auto`` mode trains, and when.
- ``work_queue``: the queues between the services, their messages and their workers.

``docs/reference/plugins.rst`` is the catalog of these kinds, made from the modules.
"""
