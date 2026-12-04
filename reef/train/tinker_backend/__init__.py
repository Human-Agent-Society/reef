"""Optional Tinker integration: remote LoRA training, with sampling on Tinker or on Reef's serving engines.

Deployment/config discovery does not import the SDK. ``launch`` is the deployment definition, and ``settings`` holds
its settings. ``component`` is the training component that runs each job in process
(``reef.train.local_jobs.LocalJobComponent``). ``parameters`` parses the job's parameters, and ``objectives/`` holds
the algorithm classes and resolves a job's algorithm by name. ``signals`` is what the method computes. ``schedule``
is the step schedule that ``preparation`` cuts the job's data into optimizer steps with. ``checkpoints`` is the
manifest of the checkpoint that a job starts from and saves, and ``rollouts`` runs a task job's rollouts. ``client``
is the training SDK boundary. ``facts`` is what each backend states from its settings without a client
(``reef.train.component.TrainingBackendFacts``). Spindle's full-parameter training
(``reef.train.spindle_backend``) runs the same job loop and shares these modules.

The SDK pieces that training and serving share, the checkpoint manifest, the SDK session and sampling, are
``reef.integration.tinker``. Sampling on Tinker itself is ``reef.inference.tinker``; serving on engines is
``reef.inference.serving``. Each side reads the checkpoint a snapshot carries.
"""
