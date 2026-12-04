"""Optional Spindle integration: full-parameter training on a Spindle deployment, with Tinker's job loop.

Spindle is a Tinker-compatible server. Its full-parameter engine trains all the parameters of a Hugging Face
revision. Deployment/config discovery does not import the SDK. ``launch`` is the deployment definition
(``spindle_full``), and ``settings`` holds its settings. ``component`` is the training component, a
``reef.train.tinker_backend.component.TinkerJobComponent``. ``facts`` is what the backend states from its settings
without a client (``reef.train.component.TrainingBackendFacts``). ``export`` copies each saved checkpoint's weights
to a Hugging Face repo, on Modal.

The job parameters, objectives, step schedule, rollouts and SDK client are Tinker's (``reef.train.tinker_backend``).
"""
