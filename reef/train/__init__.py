"""Training domain: the loop, and the pluggable backends that execute it.

One package, mirroring how a well-scoped training subsystem is usually
organized. Control's trainer (``reef.control.trainers.trainer``) writes
the samples of a training request as job data and submits it to a training
component through ``reef.control.trainers.job_loop.JobLoop``; a harness evolution step is a
job of the harness training component (``reef.train.harness_backend.component``).
The GPU stack is reached by full path so importing ``reef.train`` itself stays light.

Each training component owns, in its own package, its job parameters, its
algorithm base class and built-in algorithms, and how the component cuts the
data into optimizer steps (``schedule``). The Slime and Tinker packages share
these modules. ``reef.train.objectives`` holds the base class ``WeightAlgorithm``,
what its ``prepare_job`` returns (``TrainingSignal``), and the resolution of a
job's algorithm by name or reference (``resolve_algorithm``). ``reef.train.step_scheduling`` holds a job's
``StepScheduling`` and the parts of a schedule that do not depend on the
backend: the rollouts of the data, their packing by tokens, and the shuffle
seed. ``reef.train.entropic_advantages`` holds TTT-Discover's advantages, which
the built-in ``tttd`` algorithm of each backend computes.
``reef.train.learning_rate`` holds the learning-rate curve of a job and its
progress. ``reef.train.task_rollouts`` runs a component's own Harbor rollouts
of a task job's tasks. ``reef.train.local_jobs`` holds ``LocalJobComponent``,
the base of the components that run their jobs in this process.
A harness step runs its candidate evaluation (``reef.evaluation``)
inside its job, between prepare and settle.

The package does not import recipes, service assembly or ``reef.inference``.
``reef.train.component`` defines ``TrainingComponent`` and
builds a component from its config. ``slime_backend.component``,
``tinker_backend.component`` and ``spindle_backend.component`` are training
components over ``reef.train.local_jobs.LocalJobComponent``; Reef's service
layer assembles them. Spindle's full-parameter training runs Tinker's job loop
on a Spindle deployment. Each component
saves checkpoints, and an inference runtime serves the published ones:
Tinker's sampler (``reef.inference.tinker``) reads the checkpoint manifest of
a snapshot, and ``reef.inference.serving`` loads a snapshot's weight files.
Tinker SDK imports stay inside its client adapter. A backend's built-in
algorithms, such as ``tttd``, live in its ``objectives`` package; the loss of
an algorithm class that a job names by reference remains in the package of the class.

Tests and deployment configuration stay at repository level, never inside an
integration subtree: ``tests/slime_backend/`` for runtime internals,
``tests/plugin_contracts/`` for package boundaries, ``tests/api/``
for service-facing contracts, with runnable examples owned by their method
packages.
"""
