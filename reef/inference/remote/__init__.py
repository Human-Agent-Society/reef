"""Inference engines on another host, controlled and served over HTTP.

``python -m reef.inference.remote`` runs on the GPU host. It starts the engine
groups that the control plane asks for, each on its own GPUs, then serves their
control operations and their inference requests over HTTP, each group under its
own URL. On the control plane, an ``inference.remote`` section runs the engines
that ``inference.backend`` names in the component's default engine group,
through :class:`~reef.inference.remote.service.RemoteInferenceService`.
The control plane uploads each published snapshot's weight files to the
component. No tensor transport crosses the network boundary.

The control routes and request formats live in ``reef.protocol.http.remote``.
This package imports no engine library at module scope; the component loads the
selected engine integration only when the control plane starts it.
"""
