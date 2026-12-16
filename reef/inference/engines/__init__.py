"""Serving engines on this machine: SGLang and vLLM, on a shared engine control, worker and process launch.

Each engine is a subpackage (``sglang``, ``vllm``) with the same module for each role: ``backend``, ``chat``,
``config``, ``control``, ``engine``, ``launch``, ``process``, ``service`` and ``worker``. The modules of this package
are what the two engines share:

* ``control``: the shared control of the engine groups that Reef launches on Ray: one base class for each role
  (the inference backend, the inference service, the control actor and its default serving executor).
* ``worker``: the worker that owns the engines of one inference service (``EngineWorker``): weight loads, pauses,
  recovery and shutdown.
* ``process``: process, port and Ray actor helpers.
* ``recovery``: inference failure recovery: ``InferenceControl`` pauses and recovers an engine group
  (``InferenceEngineGroup``) around weight loads.
* ``cpu_model_cache``: the adapter with which each engine's Reef plugin (``sglang.plugin``, ``vllm.plugin``) loads
  safetensors files from the CPU model cache, and the cache switch that Reef gives the engines that it starts.

The package imports no engine framework; each engine imports its own inside its subpackage. ``reef.inference.remote``
runs these engines on another machine.
"""
