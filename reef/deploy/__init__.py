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

from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.config.loading import PROJECT_ROOT, DeployConfigError, load_config
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.deploy.cli import build_parser
from reef.deploy.orchestrator import DeployStartupError, load_service_settings, main, run_service


def build_app(settings, **kwargs):
    from reef.deploy.server.startup import build_app as _build_app

    return _build_app(settings, **kwargs)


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
