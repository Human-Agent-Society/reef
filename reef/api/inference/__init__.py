"""The HTTP process of the inference service.

- ``service`` answers model requests from the served artifacts and reports artifact startup (``InferenceReplica``,
  ``build_inference_app``).
- ``routed`` answers routed chat completions in the inference service, beside a Semantic Router that another system
  runs.

Import each module directly; this package exports nothing.
"""
