"""The trainers of a scenario: records into samples, samples into job data, and each job's progress into commits.

- ``procedure`` commits each procedure transition and restores an outstanding call after a restart.
- ``trainer`` holds ``Trainer``: one trainer of a scenario component. It pages the scenario's records into its
  pipeline, reserves the data of the next job, submits the job through ``job_loop.JobLoop``, and prepares each
  commit. ``ComponentTrainer`` binds a trainer to the component that it evolves.
- ``pipeline`` holds ``TrainingPipeline``: it runs the trainer's recipe, the classic recipe of the recipe's samples
  class and jobs class (``reef.control.recipe.classic.ClassicRecipe``), through the decision interface
  (``reef.control.recipe.interface``). It gives the recipe the records, the time, the job ends and the served artifacts,
  answers its reads (``PipelineQueries``), carries out its decisions on the scenario's sample store, and writes the
  data of each job that the recipe plans.
- ``sample_selection`` tracks the listing cursor, untrained samples and local consumption for one trainer.
- ``pipeline_job_data`` prepares and reserves each planned batch until release or acknowledgement.
- ``pipeline_requests`` tracks queued requests, selection results, failures and consumption until commit.
- ``job_loop`` holds ``JobLoop``: it submits each job of one trainer to its training component, and turns each
  saved checkpoint and each job end into a commit. ``JobLoopState`` is the state of its jobs.
- ``recipe_calls`` holds ``RecipeCalls``: the calls that control makes for a trainer's recipe outside the trainer's
  lock, such as an evaluation start (``StartEvaluation``), which the pipeline keeps for the object that makes them,
  and their ends.
- ``training_slot`` holds ``TrainingSlot``: the scenarios that train in one process. A job loop binds its scenario
  when a job reaches the training component; unless the component and the runtime share their scenarios, the first
  scenario that binds holds the training.
- ``builder`` builds the trainers of one scenario from the recipe's values and the live objects of their holders.

The scenario (``reef.control.scenario``) owns its trainers and runs them one step at a time.
"""
