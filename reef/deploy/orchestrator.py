"""Process orchestrator behind ``reef serve``.

Starts the processes of a deployment concurrently while honoring readiness dependencies,
mirrors child output, watches for unexpected exits, and tears the stack down
in reverse order on signal. Assembly of the Reef HTTP application itself
lives in :mod:`reef.deploy.server.startup`; CLI syntax lives in :mod:`reef.deploy.cli`.
"""

from __future__ import annotations

import ipaddress
import os
import resource
import signal
import socket
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import yaml

from reef.config.layout import (
    component_config_arguments,
    normalize_component_config,
    normalize_component_layout,
    reject_former_settings,
    reject_null_settings,
    translate_layout,
    translate_references,
)
from reef.config.loading import interpolate_environment, load_config, recipe_source_root
from reef.config.parsing import check_component_sections, normalize_service_config, service_config_from_mapping
from reef.config.settings import ServiceSettings, service_config_arguments
from reef.core.config import config_value, interpolate_config
from reef.core.errors import DeployConfigError, InternalError, RuntimeConfigError
from reef.deploy.cli import (
    PROVIDERS,
    InvalidOverrideError,
    _apply_overrides,
    _parse_overrides,
    build_serve_parser,
    native_override,
    object_override_path,
    override_argument,
)
from reef.deploy.diagnostics import startup_report
from reef.deploy.execution import process_executor_selection, validate_processes
from reef.deploy.inference import assemble_provider_processes, command_line_config, resolve_model_paths
from reef.deploy.process import log_status
from reef.deploy.stack import _Stack
from reef.deploy.training import apply_configured_model, assemble_training_processes, local_model_required
from reef.execution.listener import bind_listener, inherited_listener
from reef.routing.managed.deployment_controller import RoutingDeploymentController
from reef.routing.managed.deployment_controller_policy import RoutingDeploymentError
from reef.routing.managed.docker_compose import DockerComposeRuntime


#: The open files that a server process may have. vLLM and SGLang set the same limit when they start.
OPEN_FILE_LIMIT = 65535


def hangup_stops_stack(routing_controller: RoutingDeploymentController | None) -> bool:
    """Whether a hangup stops the stack: on POSIX, without managed routing, unless SIGHUP is already ignored.

    A local process runs in a session of its own, so a closed terminal or SSH session hangs up only this process.
    The default action would end this process and leave the others running. An ignored SIGHUP (``nohup``) stays
    ignored. A routed deployment uses SIGHUP to reload its policy instead. Read it before this process installs a
    handler of its own.
    """
    return os.name == "posix" and routing_controller is None and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN


class DeployStartupError(InternalError):
    """A deployment failed to start; includes its reason and local log location."""


def raise_open_file_limit() -> None:
    """Raise this process's soft limit on open files to ``OPEN_FILE_LIMIT``, or to its hard limit when that is lower.

    Many systems give a process a soft limit of 256 or 1024 and a much higher hard limit. Each loaded scenario
    keeps its database files open, and each request in progress keeps a connection, so a server reaches the soft
    limit first. A soft limit that is already as high stays. A process that stays below ``OPEN_FILE_LIMIT`` logs
    its limit, and the server starts all the same.
    """
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit == resource.RLIM_INFINITY or soft_limit >= OPEN_FILE_LIMIT:
        return
    raised_limit = OPEN_FILE_LIMIT if hard_limit == resource.RLIM_INFINITY else min(OPEN_FILE_LIMIT, hard_limit)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (raised_limit, hard_limit))
    except (OSError, ValueError) as exc:
        log_status(f"the limit of {soft_limit} open files stays: {exc}")
        return
    if raised_limit < OPEN_FILE_LIMIT:
        log_status(f"this process may open {raised_limit} files, which is its hard limit")


def _write_resolved_config(config: dict[str, Any]) -> Path:
    """Write the resolved config to a temp file so child processes pick it up via ``REEF_CONFIG``."""
    fd, tmp = tempfile.mkstemp(suffix=".yaml", prefix="reef-override-")
    with os.fdopen(fd, "w") as handle:
        yaml.safe_dump(config, handle, default_flow_style=False, sort_keys=False)
    return Path(tmp)


def _component_selection(
    config: dict[str, Any], overrides: dict[str, str], config_path: Path
) -> tuple[dict[str, Any], Path | None]:
    """Resolve only selection inputs before loading component definitions."""
    selected = _apply_overrides(config, overrides)
    reef = selected.get("reef", {})
    if not isinstance(reef, Mapping):
        raise DeployConfigError("reef must be an object")
    runtime = selected.setdefault("reef", {}).get("runtime")
    if isinstance(runtime, dict) and isinstance(runtime.get("type"), str):
        runtime["type"] = interpolate_config(
            selected, interpolate_environment({"type": runtime["type"]}, config_path)["type"]
        )
    source_root = recipe_source_root(config_path)
    if source_root is not None and str(source_root) not in sys.path:
        sys.path.append(str(source_root))
    return selected, source_root


@dataclass(frozen=True)
class ResolvedConfig:
    """A configuration as every reader of a configuration file resolves it, before ``reef serve`` adds processes.

    Values: ``config`` is the configuration in the resolved layout, with the overrides, the references and the
    environment applied and the settings normalized; ``service_config_from_mapping`` accepts it. ``source_root`` is
    the directory that the recipe cookbook resolves from (``recipe_source_root``), or None. ``weight_training`` is
    True exactly when the deployment names a training backend (``training.backend``).

    Purpose: ``resolve_config`` makes it. ``assemble_processes`` adds the processes of ``reef serve`` to ``config``
    (training processes when ``weight_training``), and ``load_service_settings`` reads only the settings.
    """

    config: dict[str, Any]
    source_root: Path | None
    weight_training: bool


def resolve_config(config: Mapping[str, Any], overrides: dict[str, str] | None, source: str | Path) -> ResolvedConfig:
    """Resolve a public layout, its selected schemas, ``overrides`` and the environment of the file ``source``.

    It adds no process, starts nothing and downloads no model. Raise ``DeployConfigError`` for an invalid
    configuration, a value that ``ServiceSettings`` refuses, or an unknown override.
    """
    resolved_config_path = Path(source).resolve()
    config = translate_layout(config)
    overrides = overrides or {}
    reject_former_settings({}, overrides)
    selected, source_root = _component_selection(config, overrides, resolved_config_path)
    if source_root is not None:
        log_status(f"recipe package resolves from {source_root}")
    try:
        arguments = component_config_arguments(selected)
        config = normalize_component_layout(config, arguments)
        options = (*service_config_arguments(), *arguments)
        for key in overrides:
            if (
                override_argument(key, options) is None
                and native_override(key) is None
                and object_override_path(key, options) is None
            ):
                raise DeployConfigError(f"unknown configuration flag --{key}")
        config = _apply_overrides(config, overrides, arguments=arguments)
        config = translate_references(config, arguments)
        config = interpolate_environment(config, resolved_config_path)
        # A deployment trains weights exactly when it names a training backend; ${VAR} is applied by now.
        training = bool(config_value(config, "reef", "training_backend"))
        reject_null_settings(config, arguments)
        host = config.get("reef", {}).get("host")
        if isinstance(host, str) and not host.strip():
            raise DeployConfigError("--reef.host must be non-empty")
        normalized_config = normalize_component_config(normalize_service_config(config), arguments)
        if training:
            apply_configured_model(normalized_config)
        # Check the values together here, so that every caller names the file for a value that the server refuses.
        service_config_from_mapping(normalized_config)
    except DeployConfigError:
        raise
    except ValueError as exc:
        raise DeployConfigError(f"config {resolved_config_path}: {exc}") from exc
    return ResolvedConfig(normalized_config, source_root, training)


def resolve_deployment_config(
    config: Mapping[str, Any], overrides: dict[str, str] | None, source: str | Path
) -> tuple[dict[str, Any], Path | None]:
    """Resolve the configuration (``resolve_config``) and add the processes that ``reef serve`` starts.

    It starts no process and downloads no model. Raise ``DeployConfigError`` as ``resolve_config`` does, or when
    the processes cannot be assembled.

    It serves nothing, so for ``reef.port`` 0 it checks that ``reef.host`` is an IP address and names a loopback
    port that was free when it checked, as an example: ``reef serve`` binds its own (``load_deployment``).
    """
    resolved = resolve_config(config, overrides, source)
    settings = service_config_from_mapping(resolved.config)
    if settings.port == 0:
        try:
            ipaddress.ip_address(settings.host.strip() or "0.0.0.0")
        except ValueError as exc:
            raise DeployConfigError(f"reef.port 0 needs reef.host to be an IP address, not {settings.host!r}") from exc
        with bind_listener("127.0.0.1", 0) as example:
            resolved.config["reef"]["port"] = example.getsockname()[1]
    assemble_processes(resolved, source)
    return resolved.config, resolved.source_root


def bind_reef_port(resolved: ResolvedConfig) -> socket.socket | None:
    """For ``reef.port`` 0, bind the Reef server's listener and write its port to ``resolved.config``; return the
    listener, which the caller owns. Return None for any other port, which the server binds itself.

    Raise ``ValueError`` when ``reef.host`` is not an address, and ``OSError`` when the bind fails.
    """
    settings = service_config_from_mapping(resolved.config)
    if settings.port != 0:
        return None
    listener = bind_listener(settings.host, 0)
    resolved.config["reef"]["port"] = listener.getsockname()[1]
    return listener


def assemble_processes(resolved: ResolvedConfig, source: str | Path) -> None:
    """Add the processes that ``reef serve`` starts to ``resolved.config``; raise ``DeployConfigError`` when they
    cannot be assembled from it."""
    try:
        if resolved.weight_training:
            assemble_training_processes(resolved.config)
        else:
            assemble_provider_processes(resolved.config)
    except DeployConfigError:
        raise
    except ValueError as exc:
        raise DeployConfigError(f"config {Path(source).resolve()}: {exc}") from exc


def load_service_settings(
    config_path: str | os.PathLike[str], *, overrides: Mapping[str, str] | None = None
) -> ServiceSettings:
    """The ``ServiceSettings`` of the configuration file at ``config_path``, read as ``reef serve -c`` reads it.

    ``reef serve`` and this function resolve the file in the same steps (``resolve_config``): its layout, the
    selected components, ``overrides`` (the ``--key value`` flags of ``reef serve``, by key), the environment and
    the normalization. ``reef serve`` then adds the processes that it starts and downloads the model that its host
    loads. This function does neither, so a process that embeds Reef's services reads the file and starts nothing.
    Raise ``DeployConfigError`` when ``config_path`` is empty or the configuration is invalid.
    """
    if not os.fspath(config_path).strip():
        raise DeployConfigError("the config path must be non-empty")
    path = Path(config_path).expanduser().resolve()
    resolved = resolve_config(load_config(path, interpolate_env=False), dict(overrides or {}), path)
    return service_config_from_mapping(resolved.config)


def _config_source(config_path: Path | None) -> str:
    """Name the selected file or the command line for the startup log."""
    if config_path is None:
        return "config: command line"
    return f"config: {config_path}"


@dataclass(frozen=True)
class LoadedDeployment:
    """A deployment's configuration as ``reef serve`` reads it, and checks it.

    Values: ``path`` is the resolved config file, or ``<cwd>/<command line>`` for a configuration from the command
    line (``from_file`` false). ``given`` is the configuration as written; ``resolved`` is it in the resolved layout
    with ``overrides`` (``resolve_deployment_config``), and ``source_root`` the directory its relative paths
    name, or None. ``processes`` are the processes that ``reef serve`` starts (``validate_processes``). ``source`` names the configuration
    for the startup log. ``listener`` is the Reef server's listening socket when ``reef.port`` was 0: it is bound
    to the port that ``resolved`` names. It is None when the configuration names a port, which the server binds
    itself.

    Purpose: ``load_deployment`` makes it for both ``reef serve`` and ``reef serve --service``, so that one
    service reads and checks the configuration as the whole deployment does.
    """

    path: Path
    from_file: bool
    given: Mapping[str, Any]
    resolved: dict[str, Any]
    source_root: Path | None
    processes: list[dict[str, Any]]
    source: str
    listener: socket.socket | None


def load_deployment(config_path: str | None, overrides: dict[str, str] | None) -> LoadedDeployment:
    """Read the configuration at ``config_path``, or from the command line, apply ``overrides`` and check the
    processes; raise as ``resolve_deployment_config`` and ``validate_processes``.

    When ``reef.port`` is 0, bind the Reef server's listener first and resolve the configuration with the bound
    port, so that every address the deployment publishes names a port that is already held. Raise ``OSError``
    when the listener cannot be bound.
    """
    path = Path(config_path).expanduser().resolve() if config_path else Path.cwd() / "<command line>"
    given = load_config(path, interpolate_env=False) if config_path else command_line_config(os.environ)
    source = _config_source(path if config_path else None)
    resolved = resolve_config(given, overrides, path)
    if not config_path and overrides and "reef.tokens" in overrides:
        # Keep the no-file environment credential during rotation, including an empty CLI list.
        tokens = given.get("reef", {}).get("tokens", ())
        supplied = resolved.config["reef"]["tokens"]
        resolved.config["reef"]["tokens"] = tuple(dict.fromkeys((*tokens, *supplied)))
    try:
        listener = bind_reef_port(resolved)
    except ValueError as exc:
        raise DeployConfigError(f"reef.port 0: {exc}") from exc
    try:
        assemble_processes(resolved, path)
        processes = validate_processes(resolved.config, path)
    except BaseException:
        if listener is not None:
            listener.close()
        raise
    return LoadedDeployment(
        path, config_path is not None, given, resolved.config, resolved.source_root, processes, source, listener
    )


def run_one_service(config_path: str | None, overrides: dict[str, str] | None, service: str) -> int:
    """Run the one service ``service`` of the deployment in this process, until a signal stops it.

    The process starts no other process: the inference engines, the other services and the shared store run on
    their own. It reads and checks the configuration as ``reef serve`` does (``load_deployment``).
    """
    raise_open_file_limit()
    loaded = load_deployment(config_path, overrides)
    log_status(loaded.source)
    if local_model_required(loaded.resolved):
        resolve_model_paths(loaded.resolved)
    settings = service_config_from_mapping(loaded.resolved)
    from aiohttp import web

    from reef.deploy.server.services import build_service_app
    from reef.execution.sandbox.task_environment import service_trial_sandboxes

    log_status(f"service: {service}")
    trials = (
        service_trial_sandboxes(settings.task_sandbox_provider, Path(settings.artifact_work_dir))
        if service == "evaluation"
        else nullcontext()
    )
    with trials:
        try:
            app = build_service_app(service, settings)
        except RuntimeConfigError:
            raise
        except ValueError as exc:
            raise DeployConfigError(str(exc)) from exc
        if loaded.listener is not None:
            web.run_app(app, sock=loaded.listener, handler_cancellation=True)
        else:
            web.run_app(app, host=settings.host, port=settings.port, handler_cancellation=True)
    return 0


def _run_orchestrator(
    config_path: str | None, overrides: dict[str, str] | None = None, *, print_config: bool = False
) -> int:
    loaded = load_deployment(config_path, overrides)
    try:
        check_component_sections(service_config_from_mapping(loaded.resolved))
    except ValueError as exc:
        if loaded.listener is not None:
            loaded.listener.close()
        raise DeployConfigError(f"config {loaded.path}: {exc}") from exc
    report = startup_report(
        loaded.given,
        loaded.resolved,
        overrides or {},
        environ=os.environ,
        from_file=loaded.from_file,
        include_defaults=print_config,
    )
    if print_config:
        # Settings are final here; a model path is shown as written, since
        # downloads and hardware checks happen only at a real start.
        print("\n".join([loaded.source, *report]))
        if loaded.listener is not None:
            loaded.listener.close()
        return 0
    log_status(loaded.source)
    for line in report:
        log_status(line)
    config, processes, source_root = loaded.resolved, loaded.processes, loaded.source_root
    if local_model_required(config):
        resolve_model_paths(config)
    temp_config_path: Path | None = None
    routing_controller: RoutingDeploymentController | None = None
    # Routing is always owned by this process: it runs the router container and the Reef server together.
    if config_value(config, "reef", "routing_manifest"):
        settings = service_config_from_mapping(config)
        if settings.routing_deployment.lifecycle != "managed":
            raise DeployConfigError("external routing runs only with reef serve --service inference")
        if any(process_executor_selection(config, process).settings.backend != "uni" for process in processes):
            raise DeployConfigError("managed routing requires uni execution for every process")
        if len(processes) != 1 or processes[0]["name"] != "reef":
            raise DeployConfigError(
                "managed routing requires a Reef server that trains nothing and external providers"
            )
        routing_controller = RoutingDeploymentController(
            settings.routing_deployment, settings.routed_service(), DockerComposeRuntime()
        )
    preparation_sigterm = signal.getsignal(signal.SIGTERM)
    preparation_sigint = signal.getsignal(signal.SIGINT)
    # SIGHUP exists only on POSIX. An ordinary deployment sets its own SIGHUP handler around the stack below.
    preparation_sighup = signal.getsignal(signal.SIGHUP) if routing_controller is not None else signal.SIG_DFL

    def stop_routing_preparation(signum: int, frame: FrameType | None) -> None:
        if routing_controller is not None:
            routing_controller.request_stop(force=routing_controller.stop_requested)

    def request_policy_reload(signum: int, frame: FrameType | None) -> None:
        # Intent only. The controller applies a reload once the deployment is ready, and never after a stop.
        # Owning SIGHUP from preparation to the last cleanup keeps its default action from killing the owner.
        if routing_controller is not None:
            routing_controller.request_reload()

    if routing_controller is not None:
        signal.signal(signal.SIGTERM, stop_routing_preparation)
        signal.signal(signal.SIGINT, stop_routing_preparation)
        signal.signal(signal.SIGHUP, request_policy_reload)
    try:
        if routing_controller is not None:
            routing_controller.prepare()
            if routing_controller.stop_requested:
                raise DeployStartupError("routing deployment interrupted during preparation")
            config["reef"]["routing_manifest"] = str(routing_controller.directory / "manifest.yaml")
            processes[0].setdefault("env", {})["REEF_ROUTING_CONTROL_FILE"] = str(
                routing_controller.directory / "control.json"
            )
        # Processes read the resolved layout, never the public file; a routed Reef server reads the rendered manifest.
        temp_config_path = _write_resolved_config(config)
        resolved_config_path = temp_config_path
        run_dir = Path(config_value(config, "run_dir", default="/tmp/reef-stack") or "/tmp/reef-stack")
        run_dir.mkdir(parents=True, exist_ok=True)
        ready_timeout_default = int(config_value(config, "ready_timeout", default="3600") or "3600")

        # Only the arguments a deployment needs: the Reef server serves on the listener bound for reef.port 0.
        stack_options: dict[str, Any] = {}
        if routing_controller is not None:
            stack_options["routing_controller"] = routing_controller
        if loaded.listener is not None:
            stack_options["listeners"] = {"reef": loaded.listener}
        stack = _Stack(
            config,
            processes,
            run_dir,
            ready_timeout_default,
            resolved_config_path,
            source_root=source_root,
            **stack_options,
        )

        def interrupt_startup(signum: int, frame: FrameType | None) -> None:
            # Record intent only; raising here would abort shutdown() or replace a startup error.
            if stack.stop_requested or stack._stopping.is_set() or stack._closed:
                stack.force_stop_requested = True
            else:
                stack.stop_requested = True
            if routing_controller is not None:
                routing_controller.request_stop(force=stack.force_stop_requested)

        hangup_received = False

        def stop_on_hangup(signum: int, frame: FrameType | None) -> None:
            nonlocal hangup_received
            # A closed terminal hangs up more than once (its shell, then the kernel), and every later write to it
            # fails. The first hangup is one stop request with the full grace period; later ones are ignored.
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            if hangup_received:
                return
            hangup_received = True
            with open(os.devnull, "w") as devnull:
                for descriptor in terminal_descriptors:
                    os.dup2(devnull.fileno(), descriptor)
            stack.stop_requested = True
            if routing_controller is not None:
                routing_controller.request_stop(force=False)

        # block() installs the steady-state handler only after every process is
        # ready. Until then, interruption must unwind start() and stop its peers
        # without raising out of cleanup.
        previous_sigterm = signal.signal(signal.SIGTERM, interrupt_startup)
        previous_sigint = signal.signal(signal.SIGINT, interrupt_startup)
        hangup_stops = hangup_stops_stack(routing_controller)
        terminal_descriptors = [descriptor for descriptor in (1, 2) if os.isatty(descriptor)]
        previous_sighup = signal.signal(signal.SIGHUP, stop_on_hangup) if hangup_stops else signal.SIG_DFL
        try:
            try:
                stack.start()
            except InterruptedError as exc:
                if routing_controller is None and stack.stop_requested:
                    stack._stopping.set()
                else:
                    raise DeployStartupError(
                        f"deployment startup failed: {exc}\n  logs: {run_dir.resolve()}/*.log"
                    ) from exc
            except Exception as exc:
                raise DeployStartupError(
                    f"deployment startup failed: {exc}\n  logs: {run_dir.resolve()}/*.log"
                ) from exc
            else:
                stack.block()
        except KeyboardInterrupt:
            # Startup signals unwind the launch tasks before final cleanup.
            stack._stopping.set()
        finally:
            try:
                stack.shutdown()
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)
                signal.signal(signal.SIGINT, previous_sigint)
                if hangup_stops:
                    signal.signal(signal.SIGHUP, previous_sighup)
        return stack.exit_code
    finally:
        try:
            if routing_controller is not None and not routing_controller.closed:
                routing_controller.shutdown()
        finally:
            if routing_controller is not None:
                # The Reef server has stopped by now; its control socket directory can go.
                try:
                    routing_controller.release_control_directory()
                except (OSError, RoutingDeploymentError) as exc:
                    log_status(f"routing control directory cleanup incomplete: {exc}")
                finally:
                    # Only after the last routing cleanup do these signals act on the process as before.
                    signal.signal(signal.SIGTERM, preparation_sigterm)
                    signal.signal(signal.SIGINT, preparation_sigint)
                    signal.signal(signal.SIGHUP, preparation_sighup)
            if temp_config_path is not None:
                temp_config_path.unlink(missing_ok=True)
            if loaded.listener is not None:
                loaded.listener.close()


def provider_overrides(
    provider: str, environ: Mapping[str, str], overrides: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The overrides that ``--provider`` stands for: the provider's URL and key (``PROVIDERS``). A key of None comes
    from ``REEF_UPSTREAM_API_KEY`` or ``--inference.upstream-api-key``, and is required."""
    url, key = PROVIDERS[provider]
    if key is None:
        key = environ.get("REEF_UPSTREAM_API_KEY", "").strip()
        for name, value in (overrides or {}).items():
            declared = override_argument(name, service_config_arguments())
            if declared is not None and declared.name == "upstream_api_key":
                key = value.strip()
        if not key:
            raise DeployConfigError(
                f"--provider {provider}: set REEF_UPSTREAM_API_KEY to the {provider} key or pass "
                "--inference.upstream-api-key"
            )
    return {"inference.upstream-url": url, "inference.upstream-api-key": key}


def _resolve_config(config: str | None) -> str | None:
    """Select a config file, or return None for configuration-free provider startup."""
    if config is not None and not config.strip():
        raise DeployConfigError("--config must name a non-empty file path")
    return config


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        bootstrap = build_serve_parser(service_arguments=False)
        selection, extras = bootstrap.parse_known_args([arg for arg in argv if arg not in ("--help", "-h")])
        help_config = None
        if selection.config:
            path = Path(selection.config or "reef.yaml")
            config = translate_layout(load_config(path, interpolate_env=False)) if selection.config else {}
            help_config, _ = _component_selection(config, _parse_overrides(extras), path.resolve())
        build_serve_parser(config=help_config).parse_args(argv)
    # Discover the file without applying defaults or converting
    # public values before YAML and environment references are available.
    parser = build_serve_parser(service_arguments=False)
    args, extras = parser.parse_known_args(argv)
    try:
        overrides = _parse_overrides(extras)
        if args.model is not None:
            raise DeployConfigError(
                "reef serve --model was removed: each scenario names its model. Start Reef with "
                "--provider or -c <file>, and create each scenario with its model (reef recipe run --model, or "
                "the model of POST /reef/scenarios)"
            )
        if args.provider:
            # An explicit --key beats what the provider fills in.
            provider_defaults = provider_overrides(args.provider, os.environ, overrides)
            for key, value in overrides.items():
                provider_defaults.pop(key, None)
                provider_defaults[key] = value
            overrides = provider_defaults
        config_path = _resolve_config(args.config)
        if args.service is not None and not args.print_config:
            exit_code = run_one_service(config_path, overrides, args.service)
        else:
            exit_code = _run_orchestrator(config_path, overrides, print_config=args.print_config)
    except InvalidOverrideError as exc:
        parser.error(str(exc))
    sys.exit(exit_code)


def run_service(config_path: str | Path | None = None) -> int:
    """Run the Reef server process from the orchestrator's config (``REEF_CONFIG``)."""
    selected_config = config_path or os.environ.get("REEF_CONFIG")
    if selected_config is None:
        raise SystemExit("[reef] ERROR: the Reef server process requires REEF_CONFIG")
    raise_open_file_limit()
    settings = service_config_from_mapping(load_config(selected_config))
    from reef.deploy.server.startup import build_app
    from reef.execution.sandbox.task_environment import service_trial_sandboxes
    from reef.routing.lifecycle import LifecycleSettings

    control_file = os.environ.get("REEF_ROUTING_CONTROL_FILE")
    lifecycle = LifecycleSettings.load(Path(control_file)) if control_file else None
    if settings.routing_manifest is not None and lifecycle is None:
        raise ValueError("a managed Reef server requires its orchestrator control file")
    # Inherited when reef serve bound the port for reef.port 0; reef.port in REEF_CONFIG names the bound port.
    listener = inherited_listener(os.environ)
    with service_trial_sandboxes(settings.task_sandbox_provider, Path(settings.artifact_work_dir)):
        app = build_app(settings, lifecycle=lifecycle)
        from aiohttp import web

        if lifecycle is None:
            if listener is not None:
                web.run_app(app, sock=listener, handler_cancellation=True)
            else:
                web.run_app(app, host=settings.host, port=settings.port, handler_cancellation=True)
            return 0
        import asyncio

        from reef.control.api.app import CONTROL_APPLICATION
        from reef.routing.lifecycle_app import serve_managed

        # Private control on its Unix socket first, then the public listener; requests cancel on disconnect.
        asyncio.run(
            serve_managed(
                app,
                app[CONTROL_APPLICATION],
                host=settings.host,
                port=settings.port,
                listener=listener,
                control_socket=Path(lifecycle.control_socket),
                shutdown_timeout_seconds=settings.routing_deployment.finalization_timeout_seconds,
            )
        )
    return 0
