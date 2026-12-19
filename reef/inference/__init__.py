"""Inference: its contracts, the serving of saved weights, and the concrete backends.

``contracts`` defines engine, backend and runtime contracts for inference integrations.
``reef.plugins.inference_runtime`` lists the names that code outside Reef imports to build a serving runtime.
``api`` is the HTTP entry layer. It serves model requests, selects external
targets for routed requests and streams responses. Importing the model
contracts and engines does not load those handlers.

The modules at the package root hold the contracts and their coordination:
``contracts`` the request, runtime and backend contracts; ``deployment`` the
inference component; ``registry`` the serving runtime kinds; ``serving`` and
``residency`` the serving of saved weights on engines; ``engine_groups`` the
serving of each scenario's full weights in engine groups of their own. They import no concrete
integration. ``engine_clients`` picks the handler of each ``served_models`` row
for a separate inference service. ``local_engine`` runs the one engine of a
deployment that trains no weights, started with the model of its first scenario.

``engines`` runs serving engines on this machine: ``engines.sglang`` and
``engines.vllm``, each with the same module for each role, on the shared
``engines.control``, ``engines.worker``, ``engines.process`` and
``engines.recovery``. ``remote`` controls engines on another machine.

Each integration owns native engine launch, request adaptation, loading saved
weight files and its worker lifecycle. The serving runtimes of
``reef.inference.serving`` decide which published snapshot the engines load, and
integrations report their results through those contracts.

Import this package without loading optional inference or training frameworks.
Concrete integrations stay in their own subpackages and never import a training
backend. Service assembly selects implementations and supplies runtime resources.

The provider wire format that the proxy, the model clients and the recorders
share (model-call routes, headers, Server-Sent Events, stream folding and token
usage) is ``reef_client.provider_protocol``, so Reef and the capture proxy of
reef-client apply one copy of each rule.
"""
