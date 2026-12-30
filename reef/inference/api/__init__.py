"""The REST routes and streaming responses of the inference service.

The Reef route templates live in ``reef.core.http.public``.

- ``app`` registers the routes of the inference HTTP app (``add_inference_routes``) and builds the replica of a
  deployment (``deployment_replica``).
- ``service`` answers model requests from the served artifacts (``InferenceReplica``).
- ``row_selection`` gives the row of ``served_models`` that answers a request (``RowSelection``).
- ``stream_relay`` relays the stream of an engine to the client of a replica (``StreamRelay``).
- ``call_records`` appends the record of a call that a replica answered (``CallRecords``).
- ``startup_status`` reports the startup of a scenario's artifact (``StartupStatus``), with the scenarios that exist
  (``KnownScenarios``, ``RegisteredScenarios``).
- ``routed`` answers routed chat completions in the inference service, beside a Semantic Router that another system
  runs.
- ``routed_chat`` is the chat completions route of a deployment that selects external models with Semantic Router;
  ``routed`` and control's app both serve it.
- ``routed_inference`` runs selected provider calls and records their attempts through its records interface.
- ``streaming`` handles provider stream records and Reef receipts.

Import each module directly; this package exports nothing.
"""
