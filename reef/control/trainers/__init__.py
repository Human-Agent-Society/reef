"""The trainers of a scenario: records into samples, samples into job data, and each job's progress into commits.

- ``trainer`` holds ``Trainer``: one trainer of a scenario component. It pages the scenario's records into its
  pipeline, reserves the data of the next job, submits the job through ``reef.train.jobs.JobLoop``, and prepares
  each commit. ``ComponentTrainer`` binds a trainer to the component that it evolves.
- ``pipeline`` holds ``TrainingPipeline``: it runs the trainer's recipe, the classic recipe of the recipe's samples
  class and jobs class (``reef.recipe.classic.ClassicRecipe``), through the decision interface
  (``reef.recipe.interface``). It gives the recipe the records, the time, the job ends and the served artifacts,
  answers its reads (``PipelineQueries``), carries out its decisions on the scenario's sample store, and writes the
  data of each job that the recipe plans.
- ``builder`` builds the trainers of one scenario from the recipe's values and the live objects of their holders.

The scenario (``reef.control.scenario``) owns its trainers and runs them one step at a time.
"""
