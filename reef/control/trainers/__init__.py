"""The trainers of a scenario: records into samples, samples into job data, and each job's progress into commits.

- ``trainer`` holds ``Trainer``: one trainer of a scenario component. It pages the scenario's records into its
  pipeline, reserves the data of the next job, submits the job through ``reef.train.jobs.JobLoop``, and prepares
  each commit. ``ComponentTrainer`` binds a trainer to the component that it evolves.
- ``pipeline`` holds ``TrainingPipeline``: the recipe's samples class and jobs class
  (``reef.recipe.stages.PipelineSettings``) over the scenario's sample store. It stores the samples that the
  stages make, chooses the samples of each job and hands out its data.
- ``builder`` builds the trainers of one scenario from the recipe's values and the live objects of their holders.

The scenario (``reef.control.scenario``) owns its trainers and runs them one step at a time.
"""
