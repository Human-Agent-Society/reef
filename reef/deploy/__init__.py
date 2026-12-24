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
    scenario_cli / recipe_cli: ``reef scenario mount`` and ``reef recipe run|status|stop``, which act on a running
        Reef over HTTP.
    token_cli: ``reef token create``, which signs a client token locally and calls no Reef.

Shared type conversion lives in ``reef.core.config``; native argument encoding
lives in ``reef.execution.executor.arguments``. Import those owners directly.

Importing this package loads no other module, so ``reef token create``, ``reef recipe`` and ``reef scenario`` start
without the service stack.
"""
