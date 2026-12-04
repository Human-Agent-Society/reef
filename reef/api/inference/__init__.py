"""The HTTP process of the inference service.

- ``service`` answers model requests from the served artifacts and reports artifact startup (``InferenceReplica``,
  ``build_inference_app``).
- ``routed`` answers routed chat completions in the inference service, beside a Semantic Router that another system
  runs.
- ``routed_chat`` is the chat completions route of a deployment that selects external models with Semantic Router;
  ``routed`` and control's app both serve it.

Import each module directly; this package exports nothing.
"""
