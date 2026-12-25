"""The trainers of a scenario: training requests into jobs, and each job's progress into commits.

- ``trainer`` holds ``Trainer``: one trainer of a scenario component. It takes the training requests of the component
  one at a time, reserves the data of the next job, submits the job through ``job_loop.JobLoop`` (``trainer_jobs``),
  and prepares each commit. ``ComponentTrainer`` binds a trainer to the component that it evolves.
- ``trainer_requests`` holds ``TrainerRequests``: the queued requests of one trainer, their failures, and those whose
  commit is not durable yet.
- ``request_job_data`` holds ``RequestJobData``: it says which queued request a trainer runs, writes the samples that
  the request names to the job data directory in batches, and reserves them until a commit takes them or the trainer
  gives them back.
- ``trainer_types`` holds the phases of a pending commit, and reads the jobs of a commit history (``committed_jobs``).
- ``job_loop`` holds ``JobLoop``: it submits each job of one trainer to its training component, and turns each
  saved checkpoint and each job end into a commit. ``JobLoopState`` is the state of its jobs.
- ``training_slot`` holds ``TrainingSlot``: the scenarios that train in one process. A job loop binds its scenario
  when a job reaches the training component; unless the component and the runtime share their scenarios, the first
  scenario that binds holds the training.
- ``builder`` builds the trainers of one scenario from their specs and the live objects of the process.

The scenario (``reef.control.scenario``) owns its trainers and runs them one step at a time.
"""
