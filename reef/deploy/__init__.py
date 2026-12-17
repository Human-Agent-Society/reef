"""``reef serve`` — start managed inference, connect a provider, or run a configured stack.

A configuration file and CLI-only input describe components, not processes.
Reef assembles the processes it starts: the Reef server, which runs the services, the
inference and training processes, and the generator of a ``generator`` section. A recipe
reaches a server that Reef does not start through its endpoint. All processes share the
executor lifecycle, readiness and cleanup machinery. The Reef server's app is assembled in
:mod:`reef.deploy.server.startup`.

Module responsibilities (the configuration itself, its settings, loading and layout, lives in ``reef.config``):
    cli: CLI help, dotted override syntax and precedence.
    inference / training: Component-specific process and runtime assembly.
    generator: The generator process a ``generator`` section adds before the Reef server.
    execution: Process checks and executor selection.
    diagnostics: Resolved settings and their sources for the startup log.
    process / guard: Worker process lifecycle and remote-owner cleanup.
    server: Builds the selected service or the combined application from resolved settings.
    orchestrator: Launch coordination and supervision. ``service_process`` is the Reef server's entrypoint.

Shared type conversion lives in ``reef.core.config``; native argument encoding
lives in ``reef.execution.executor.arguments``. Import those owners directly.
"""

from collections.abc import Mapping

from aiohttp import web

from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.config.loading import PROJECT_ROOT, DeployConfigError, load_config
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.deploy.cli import build_parser
from reef.deploy.orchestrator import DeployStartupError, load_service_settings, main, run_service
from reef.execution.workers import ServiceSet
from reef.inference.interfaces import InferenceHandler
from reef.routing.lifecycle import LifecycleSettings


def build_app(
    settings: ServiceSettings,
    *,
    service: str | None = None,
    environ: Mapping[str, str] | None = None,
    inference_handler: InferenceHandler | None = None,
    lifecycle: LifecycleSettings | None = None,
    components: frozenset[str] | None = None,
) -> web.Application:
    """Build the combined Reef app or the app for one named service.

    Pass the same service name as in ``reef serve --service``. Only a combined app
    accepts a component selection, a borrowed inference handler or managed routing.
    Add routes and middleware before startup. The app closes the resources it
    opens when its runner cleans up, including after a failed startup.
    """
    if service is not None:
        if components is not None or inference_handler is not None or lifecycle is not None:
            raise ValueError("components, inference_handler and lifecycle require the combined app")
        from reef.deploy.server.services import build_service_app

        return build_service_app(service, settings, environ=environ)

    from reef.deploy.server.startup import build_app as build_combined_app

    return build_combined_app(
        settings,
        environ=environ,
        inference_handler=inference_handler,
        lifecycle=lifecycle,
        components=ServiceSet.every().names if components is None else components,
    )


def build_dispatcher(settings, **kwargs):
    from reef.deploy.server.startup import build_dispatcher as _build_dispatcher

    return _build_dispatcher(settings, **kwargs)


__all__ = [
    "PROJECT_ROOT",
    "DeployConfigError",
    "DeployStartupError",
    "GitLFSRepositoryBackend",
    "ServiceSettings",
    "build_app",
    "build_dispatcher",
    "build_parser",
    "load_config",
    "load_service_settings",
    "main",
    "run_service",
    "service_config_from_mapping",
]
