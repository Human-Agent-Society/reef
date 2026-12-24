"""Serving engines on this machine: SGLang and vLLM, on a shared engine control, worker and process launch.

Each engine is a subpackage (``sglang``, ``vllm``) with the same module for each role: ``chat``, ``config``,
``engine``, ``launch``, ``process``, ``service`` and ``worker``. The settings class in ``config`` describes the
engine as data (``EngineDescription``) and gives its environment. The modules of this package are what the two
engines share:

* ``control``: the shared control of the engine groups that Reef launches on Ray: one class for each role (the
  inference backend, the inference service, the control actor and the default serving executor). Each class reads
  the engine description of the settings.
* ``worker``: the worker that owns the engines of one inference service (``EngineWorker``): weight loads, pauses,
  recovery and shutdown.
* ``process``: process, port and Ray actor helpers.
* ``recovery``: inference failure recovery: ``InferenceControl`` pauses and recovers an engine group
  (``InferenceEngineGroup``) around weight loads.

The package imports no engine framework; each engine imports its own inside its subpackage. ``reef.inference.remote``
runs these engines on another machine.
"""
