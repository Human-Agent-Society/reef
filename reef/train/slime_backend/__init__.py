"""Slime as a training component: jobs run in a driver process, on Slime's own placement.

``component`` starts a driver for a job, or keeps the driver and workers of the last job for a job that directly
continues it (``can_keep_workers``). ``driver`` runs each job through ``runner``. Both processes use
``jobs`` for validation, checkpoint continuation and file names. ``launch`` defines the deployment.
``settings`` holds what the component is built from, and ``arguments`` builds Slime's arguments from it for each
job. ``parameters`` says what a job asks for, and ``objectives/`` says how Slime trains it. ``preparation`` runs
the job's algorithm on its data and makes Slime's training payload, cut into steps by ``schedule``. ``dataset`` and
``rollouts`` hold the dataset jobs and the task jobs, which Slime rolls out on its own engines. ``checkpoints`` is
the start that a job continues and saves, and ``facts`` is what the backend states from its settings without
Slime. ``reef_adapters/`` connects the component to Slime's workers.

This package exports nothing: import each module directly.
"""
