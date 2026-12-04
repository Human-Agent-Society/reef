"""Inference: its contracts, the serving of saved weights, and the concrete backends.

The modules at the package root hold the contracts and their coordination:
``interfaces`` the request, runtime and backend contracts; ``deployment`` the
inference component; ``registry`` the serving runtime kinds; ``serving``,
``residency`` and ``recovery`` the serving of saved weights on engines;
``engine_worker`` the worker that each engine integration subclasses to own its
engines. They import no concrete integration. ``engine_clients`` picks the handler of each
``served_models`` row for a separate inference service.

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
