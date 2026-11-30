Write a training backend
========================

A training backend runs training jobs with a framework or a hosted service, and saves their checkpoints.
Reef ships ``slime`` and ``tinker``. To change only the loss, write an `objective <write-a-recipe.rst#part-3-the-objective>`__
or a `loss family <loss-families.rst>`__.

What you implement
------------------

Deployment
~~~~~~~~~~

- **Hook:** ``TrainingDeployment``: ``prepare`` and ``component_config``. ``InProcessTrainingDeployment`` needs only ``component_type``.
- **Called by:** ``reef serve``, before it starts any process.
- **Selected by:** ``training.backend``: a bundled name, a ``reef.training_backends`` entry point, or ``package.module:ClassName``.
- **Contract:** `deployment.py <../../reef/train/deployment.py>`__.

Component factory and facts
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Hook:** ``TrainingComponentFactory``: ``config_type``, ``__call__`` and ``facts``.
- **Called by:** the `training service <../reference/services.rst#training>`__ builds the component;
  the other services read only the facts.
- **Selected by:** the ``type`` that ``component_config`` returns.
- **Contract:** ``TrainingComponentFactory`` and ``TrainingBackendFacts`` in `component.py <../../reef/train/component.py>`__.

Training component
~~~~~~~~~~~~~~~~~~

- **Hook:** ``TrainingComponent``: ``import_start``, ``submit``, ``status`` and ``cancel``.
  ``LocalJobComponent`` runs jobs in threads and needs only ``check_job`` and ``run``.
- **Called by:** the training service: ``check_job`` before a job enters the queue, then ``submit`` and ``status``.
- **Selected by:** the factory.
- **Contract:** `component.py <../../reef/train/component.py>`__ and `local_jobs.py <../../reef/train/local_jobs.py>`__.

Training manager (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Hook:** ``TrainingManager.actions(view)``: ``Train``, ``TrainFrom`` or ``Cancel``.
- **Called by:** control, at an interval, for each trainer in ``auto`` mode, in place of the ``job_samples`` rule.
- **Selected by:** ``training.manager``.
- **Contract:** `manager.py <../../reef/train/manager.py>`__.

A minimal example
-----------------

.. code:: python

   from reef.train.deployment import InProcessTrainingDeployment


   class Deployment(InProcessTrainingDeployment):
       component_type = "my_backend.runtime:factory"

``factory`` is a ``TrainingComponentFactory`` instance. Select ``my_backend.launch:Deployment`` in ``training.backend``.

Rules
-----

- Prepare without downloads or device allocation. Import the framework only when the factory builds the component.
- ``facts`` makes no component, no network call and no framework import, and matches the live component.
- A backend whose task jobs train delayed samples (``JobData.delayed``) states their ``DelayedSampleLimit`` in
  ``delayed_sample_limit`` of both the facts and the component, the same for each task job. Every service refuses
  ``recipe.samples.designer-delay`` when the facts give None or raise ``ValueError``.
- A refused job consumes no sample. A submitted job uses up its samples, also when it fails.
- Keep objective state in the checkpoints, so that a job that starts from one continues it.
- Read job data with ``job.read_data()`` in process, or send ``job.data_uri`` to a remote service. Do not change job or task directories.
- A manager decides quickly (managers share one thread) and cannot change what serves. Reef checks each action when it runs.

Test it
-------

`tests/train/ <../../tests/train>`__ and `tests/tinker_backend/ <../../tests/tinker_backend>`__ run the built-in components without a GPU.
`Operate a deployment <../user-guide/operate.rst>`__ covers the checkpoint and train-from rules of Slime.
