"""Slime as a training component: each job runs in a driver process of its own, on Slime's own placement.

``component`` is the training component, ``driver`` runs one job, and ``launch`` is the deployment definition.
``parameters`` says what a job asks for, and ``objectives/`` says how Slime trains it. ``dataset`` and
``harbor_rollouts`` hold the dataset jobs and the task jobs, which Slime rolls out on its own engines.
``reef_adapters/`` connects the component to Slime's workers.

This package exports nothing: import each module directly.
"""
