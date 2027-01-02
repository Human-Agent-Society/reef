"""YAML parsing, schema validation, and entry-point discovery for ``AdapterDescriptor``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import Plugin, PluginReference
from reef.harness.adapters.descriptor import (
    _INSTALL_COMMAND_PATH_PATTERN,
    _INSTALL_COMMAND_PATTERN,
    _INSTALL_EXTRA_PATTERN,
    _INSTALL_PACKAGE_PATTERN,
    _INSTALL_PACKAGE_SPEC_PATTERN,
    _INSTALL_REPOSITORY_PATTERN,
    _INSTALL_VERSION_PATTERN,
    ADAPTER_KEYS,
    ENTRY_POINT_GROUP,
    INSTALL_KINDS,
    INSTALL_OVERRIDE_PATTERN,
    WHOLE_FILE_KEY,
    AdapterDescriptor,
    AdapterLayer,
    AdapterRenderer,
    ConfigCheck,
    ConfigTarget,
    DescriptorError,
    ExecutionValidator,
    InstallSpec,
    TaskMcpServers,
)
from reef.harness.adapters.matchers import KeyDefault, parse_matcher, select
from reef.harness.adapters.parts import TreeLayoutError, is_normal_relative, layout_from_evolve
from reef.harness.deps import dependency_names

#: The changes to a relayed model stream that ``run.stream_rewrites`` can name (``reef.inference.api.streaming``).
STREAM_REWRITES = frozenset({"openrouter_web_search"})


def require_str(data: Mapping[str, Any], key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise DescriptorError(f"{where} requires a non-empty string {key!r}")
    return value


def str_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise DescriptorError(f"{where} must be a list of non-empty strings")
    return tuple(value)


def relative_paths(value: Any, where: str) -> tuple[str, ...]:
    paths = str_list(value, where)
    for path in paths:
        pure = PurePosixPath(path)
        if pure.is_absolute() or ".." in pure.parts or not pure.parts or pure.parts[0] == "workspace":
            raise DescriptorError(f"{where} entries must stay below the run root and outside workspace")
    return paths


def require_bool(data: Mapping[str, Any], key: str, where: str) -> bool:
    """The boolean ``data[key]``, False when ``data`` has no ``key``; DescriptorError for any other value."""
    value = data.get(key, False)
    if not isinstance(value, bool):
        raise DescriptorError(f"{where} {key!r} must be a boolean")
    return value


def load_descriptor(path: Path) -> AdapterDescriptor:
    """Load and validate one ``adapter.yaml``, importing the classes it names.

    Input: the path of the YAML file. Output: the descriptor. DescriptorError names the first problem: the file does
    not load or is not a YAML object, a key is unknown, or a field is malformed. The fields are checked in a fixed
    order, so the same file always gives the same error.
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DescriptorError(f"cannot load adapter descriptor {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise DescriptorError(f"adapter descriptor {path} must be a YAML object")
    name = require_str(data, "name", "descriptor")
    where = f"descriptor {name!r}"
    unknown = sorted(str(key) for key in data if key not in ADAPTER_KEYS)
    if unknown:
        raise DescriptorError(f"{where} has unknown keys: {', '.join(unknown)}")
    config_targets = parse_config_targets(data.get("config"), where)
    try:
        layout = layout_from_evolve(
            data.get("evolve"), {target: config.path for target, config in config_targets.items()}, name
        )
    except TreeLayoutError as exc:
        raise DescriptorError(f"{where}: {exc}") from exc
    sessions = data.get("sessions")
    if not isinstance(sessions, Mapping):
        raise DescriptorError(f"{where} requires 'sessions': the session log's path and format")
    dirs = data.get("dirs", {})
    if not isinstance(dirs, Mapping) or not all(
        variable is None or (isinstance(variable, str) and variable.isidentifier()) for variable in dirs.values()
    ):
        raise DescriptorError(f"{where} 'dirs' must map directories to the variable that moves each, or null")
    state = relative_paths([str(directory) for directory in dirs], f"{where} 'dirs'")
    run = data.get("run")
    if not isinstance(run, Mapping) or not set(run) <= {"task", "layer", "stream_rewrites"}:
        raise DescriptorError(
            f"{where} requires 'run': its task command, and optionally its layer and stream_rewrites"
        )
    task_run = run.get("task")
    task_keys = {"argv", "resume_argv", "container_argv", "env", "container_env", "stdin", "skills", "mcp"}
    if not isinstance(task_run, Mapping) or not set(task_run) <= task_keys:
        raise DescriptorError(
            f"{where} run 'task' must be an object of argv, resume_argv, container_argv, env, container_env, stdin, "
            "skills and mcp"
        )
    task_skills_path = None
    if task_run.get("skills") is not None:
        (task_skills_path,) = relative_paths([task_run["skills"]], f"{where} run task 'skills'")
    env = parse_task_env(task_run.get("env", {}), dirs, where)
    container_env = task_run.get("container_env", {})
    if not isinstance(container_env, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in container_env.items()
    ):
        raise DescriptorError(f"{where} run task 'container_env' must map strings to strings")
    host_env = parse_host_env(data.get("host_env", {}), env, where)
    self_isolating = require_bool(data, "self_isolating", where)
    takes_task_directory = require_bool(data, "takes_task_directory", where)
    is_root_bind_mounted = require_bool(data, "is_root_bind_mounted", where)
    renderer = AdapterRenderer
    if data.get("renderer") is not None:
        renderer = AdapterRenderer.referenced_class(
            parse_plugin_reference(data["renderer"], AdapterRenderer, f"{where} 'renderer'")
        )
    execution_validator = None
    if data.get("execution_validator") is not None:
        setting = f"{where} 'execution_validator'"
        validator_class = ExecutionValidator.referenced_class(
            parse_plugin_reference(data["execution_validator"], ExecutionValidator, setting)
        )
        execution_validator = validator_class()
    model_binding = parse_model_binding(data.get("model"), config_targets, where)
    layer = parse_layer(run.get("layer"), where)
    stream_rewrites = parse_stream_rewrites(run.get("stream_rewrites"), where)
    try:
        deps = dependency_names(data.get("deps", []))
    except ValueError as exc:
        raise DescriptorError(f"{where} {exc}") from exc
    return AdapterDescriptor(
        deps=deps,
        name=name,
        binary=require_str(data, "binary", where),
        argv=str_list(task_run.get("argv"), f"{where} run task 'argv'"),
        env=env,
        config_targets=config_targets,
        layout=layout,
        trajectory_format=require_str(sessions, "format", f"{where} sessions"),
        trajectory_path=require_str(sessions, "path", f"{where} sessions"),
        cleanup_whitelist=tuple(f"{directory}/**" for directory in state),
        writable_paths=state,
        renderer=renderer,
        install=parse_install(data.get("install"), where),
        self_isolating=self_isolating,
        takes_task_directory=takes_task_directory,
        resume_argv=str_list(task_run.get("resume_argv", []), f"{where} run task 'resume_argv'"),
        container_argv=str_list(task_run.get("container_argv", []), f"{where} run task 'container_argv'"),
        task_on_stdin=require_bool(task_run, "stdin", f"{where} run task"),
        task_skills_path=task_skills_path,
        task_mcp=parse_task_mcp(task_run.get("mcp"), config_targets, where),
        container_env=dict(container_env),
        host_env=host_env,
        is_root_bind_mounted=is_root_bind_mounted,
        model_binding=model_binding,
        execution_validator=execution_validator,
        layer=layer,
        stream_rewrites=stream_rewrites,
    )


def parse_task_env(flags: Any, dirs: Mapping[Any, str | None], where: str) -> dict[str, str]:
    """The environment of the task command: ``{root}/<directory>`` for each variable of ``dirs``, then ``flags``.

    Input: ``flags``, the ``run.task.env`` value, and ``dirs``, the checked ``dirs`` value (directory to variable or
    None). DescriptorError when ``flags`` does not map strings to strings, or sets a variable that ``dirs`` sets.
    """
    if not isinstance(flags, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in flags.items()
    ):
        raise DescriptorError(f"{where} run task 'env' must map strings to strings")
    env = {str(variable): f"{{root}}/{directory}" for directory, variable in dirs.items() if variable}
    moved = sorted(set(env) & set(flags))
    if moved:
        raise DescriptorError(f"{where} run task 'env' sets variables that 'dirs' sets: {', '.join(moved)}")
    env.update(flags)
    return env


def parse_host_env(raw: Any, env: Mapping[str, str], where: str) -> dict[str, str]:
    """``host_env``: the service environment variables that a local run keeps, each with its default string.

    Input: ``raw``, the ``host_env`` value, and ``env``, the task command's environment (``parse_task_env``).
    DescriptorError when ``raw`` does not map variable names to strings, or names a variable that ``env`` sets.
    """
    if not isinstance(raw, Mapping) or not all(
        isinstance(key, str) and key.isidentifier() and isinstance(value, str) for key, value in raw.items()
    ):
        raise DescriptorError(f"{where} 'host_env' must map variable names to default strings")
    overlap = sorted(set(raw) & set(env))
    if overlap:
        raise DescriptorError(f"{where} 'host_env' names variables the run 'env' already sets: {', '.join(overlap)}")
    return dict(raw)


def parse_task_mcp(raw: Any, config_targets: Mapping[str, ConfigTarget], where: str) -> TaskMcpServers | None:
    """``run.task.mcp``, or ``None`` without one; DescriptorError names the first malformed field."""
    if raw is None:
        return None
    label = f"{where} run task 'mcp'"
    if not isinstance(raw, Mapping):
        raise DescriptorError(f"{label} must be an object of target, key and an entry for each transport")
    target = require_str(raw, "target", label)
    if target not in config_targets:
        raise DescriptorError(f"{label} names unknown config target {target!r}")
    entries = {str(name): value for name, value in raw.items() if name not in ("target", "key")}
    try:
        return TaskMcpServers(target=target, key=require_str(raw, "key", label), entries=entries)
    except DescriptorError as exc:
        raise DescriptorError(f"{where}: {exc}") from exc


def parse_layer(raw: Any, where: str) -> AdapterLayer | None:
    """``run.layer``, or ``None`` without one; DescriptorError names the first malformed field."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or not set(raw) <= {"args", "converted_args", "env", "register", "unregister"}:
        raise DescriptorError(
            f"{where} run 'layer' must be an object of args, converted_args, env, register and unregister"
        )
    groups: dict[str, tuple[tuple[str, ...], ...]] = {}
    for name in ("args", "converted_args", "register", "unregister"):
        value = raw.get(name, [])
        if not isinstance(value, list) or not all(isinstance(group, list) for group in value):
            raise DescriptorError(f"{where} run layer {name!r} must be a list of argument groups")
        groups[name] = tuple(tuple(group) for group in value)
    env = raw.get("env", {})
    if not isinstance(env, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise DescriptorError(f"{where} run layer 'env' must map strings to strings")
    try:
        return AdapterLayer(
            args=groups["args"],
            converted_args=groups["converted_args"],
            env=dict(env),
            register=groups["register"],
            unregister=groups["unregister"],
        )
    except DescriptorError as exc:
        raise DescriptorError(f"{where}: {exc}") from exc


def parse_stream_rewrites(raw: object, where: str) -> tuple[str, ...]:
    """``run.stream_rewrites`` without repeats, or none without one; DescriptorError for a name that Reef does not
    know."""
    if raw is None:
        return ()
    names = str_list(raw, f"{where} run 'stream_rewrites'")
    unknown = [name for name in names if name not in STREAM_REWRITES]
    if unknown:
        raise DescriptorError(f"{where} run 'stream_rewrites' has unknown rewrites: {', '.join(unknown)}")
    return tuple(dict.fromkeys(names))


def parse_config_targets(raw: Any, where: str) -> dict[str, ConfigTarget]:
    if not isinstance(raw, Mapping) or "primary" not in raw:
        raise DescriptorError(f"{where} requires config with a 'primary' target")
    targets: dict[str, ConfigTarget] = {}
    for target_name, target in raw.items():
        if not isinstance(target, Mapping):
            raise DescriptorError(f"{where} config target {target_name!r} must be an object")
        defaults = target.get("defaults", {})
        if not isinstance(defaults, Mapping):
            raise DescriptorError(f"{where} config target {target_name!r} defaults must be an object")
        targets[str(target_name)] = ConfigTarget(
            path=require_str(target, "path", f"{where} config target {target_name!r}"),
            defaults=dict(defaults),
            checks=parse_checks(target.get("checks", []), defaults, f"{where} config target {target_name!r} checks"),
        )
    return targets


def parse_checks(raw: Any, defaults: Mapping[str, Any], where: str) -> tuple[ConfigCheck, ...]:
    """A target's ``checks``: each with ``key`` (one key or a list), ``match`` and an optional ``reason``.

    A check with a list of keys is one check per key, in order. A check without a key is refused, so a forgotten key
    never checks the whole file; ``.`` names the whole file.
    """
    if not isinstance(raw, list):
        raise DescriptorError(f"{where} must be a list")
    checks: list[ConfigCheck] = []
    for index, entry in enumerate(raw):
        place = f"{where}[{index}]"
        if not isinstance(entry, Mapping) or set(entry) - {"key", "match", "reason"}:
            raise DescriptorError(f"{place} must be an object with key and match, and optionally reason")
        source = entry.get("match")
        reason = entry.get("reason", "")
        if not isinstance(source, str) or not source.strip() or not isinstance(reason, str):
            raise DescriptorError(f"{place} requires a match expression, and its reason must be a string")
        if "key" not in entry:
            raise DescriptorError(
                f"{place} requires a key: dot separated key names, or {WHOLE_FILE_KEY!r} for the whole file"
            )
        keys = entry["key"]
        for key in str_list(keys, f"{place} key") if isinstance(keys, list) else [keys]:
            if not isinstance(key, str) or (key != WHOLE_FILE_KEY and "" in key.split(".")):
                raise DescriptorError(
                    f"{place} key must be dot separated key names, or {WHOLE_FILE_KEY!r} for the whole file"
                )
            segments = () if key == WHOLE_FILE_KEY else tuple(key.split("."))
            default = None if {"*", "**"} & set(segments) else KeyDefault(select(dict(defaults), segments)[0][1])
            try:
                matcher = parse_matcher(source, default)
            except ValueError as error:
                raise DescriptorError(f"{place} match: {error}") from error
            checks.append(ConfigCheck(key=key, matcher=matcher, source=" ".join(source.split()), reason=reason))
    return tuple(checks)


def parse_model_binding(
    raw: Any,
    config_targets: Mapping[str, ConfigTarget],
    where: str,
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """``model_binding`` is a mapping of API dialect to config templates;
    a bare list is the ``openai`` set."""
    if raw is None:
        return {}
    if isinstance(raw, list):
        raw = {"openai": raw}
    if not isinstance(raw, Mapping) or not raw:
        raise DescriptorError(f"{where} 'model' must map an api (openai, responses, anthropic) to config templates")
    parsed: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for api, templates in raw.items():
        label = f"{where} model.{api}"
        if not isinstance(templates, list) or not templates:
            raise DescriptorError(f"{label} must be a non-empty list of config templates")
        parsed_templates: list[Mapping[str, Any]] = []
        for index, template in enumerate(templates):
            if not isinstance(template, Mapping):
                raise DescriptorError(f"{label}[{index}] must be an object")
            target = str(template.get("target", "primary"))
            if target not in config_targets:
                raise DescriptorError(f"{label}[{index}] names unknown config target {target!r}")
            data = template.get("data")
            if not isinstance(data, Mapping):
                raise DescriptorError(f"{label}[{index}] requires a 'data' object")
            parsed_templates.append({"target": target, "data": dict(data)})
        parsed[str(api)] = tuple(parsed_templates)
    return parsed


def require_pin(pin: str, where: str) -> None:
    """DescriptorError unless ``pin`` has a digit, which a floating name such as ``latest`` or ``main`` does not."""
    if not any(character in "0123456789" for character in pin):
        raise DescriptorError(f"{where} {pin!r} must be a pin that has a digit, not a floating name such as 'latest'")


def parse_install(raw: Any, where: str) -> InstallSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise DescriptorError(f"{where} 'install' must be an object")
    kind = require_str(raw, "kind", f"{where} install")
    if kind not in INSTALL_KINDS:
        known = ", ".join(INSTALL_KINDS)
        raise DescriptorError(f"{where} install kind {kind!r} is not supported; known kinds: {known}")
    package = require_str(raw, "package", f"{where} install")
    if not _INSTALL_PACKAGE_PATTERN.fullmatch(package):
        raise DescriptorError(f"{where} install 'package' {package!r} must match {_INSTALL_PACKAGE_PATTERN.pattern}")
    version = require_str(raw, "version", f"{where} install")
    if not _INSTALL_VERSION_PATTERN.fullmatch(version):
        raise DescriptorError(f"{where} install 'version' {version!r} must match {_INSTALL_VERSION_PATTERN.pattern}")
    require_pin(version, f"{where} install 'version'")
    binary_path = require_str(raw, "binary_path", f"{where} install")
    if binary_path == "." or not is_normal_relative(binary_path):
        raise DescriptorError(
            f"{where} install 'binary_path' {binary_path!r} must be a normal relative path below the install prefix"
        )
    repository = ref = ""
    if kind == "git":
        repository = require_str(raw, "repository", f"{where} install")
        if not _INSTALL_REPOSITORY_PATTERN.fullmatch(repository):
            raise DescriptorError(
                f"{where} install 'repository' {repository!r} must match {_INSTALL_REPOSITORY_PATTERN.pattern}"
            )
        ref = require_str(raw, "ref", f"{where} install")
        if not _INSTALL_VERSION_PATTERN.fullmatch(ref):
            raise DescriptorError(f"{where} install 'ref' {ref!r} must match {_INSTALL_VERSION_PATTERN.pattern}")
        require_pin(ref, f"{where} install 'ref'")
    extras = raw.get("extras", [])
    if extras and kind != "git":
        raise DescriptorError(f"{where} install 'extras' is only for the git kind")
    if not isinstance(extras, list) or not all(
        isinstance(extra, str) and _INSTALL_EXTRA_PATTERN.fullmatch(extra) for extra in extras
    ):
        raise DescriptorError(f"{where} install 'extras' must be a list of names of optional dependency groups")
    overrides = raw.get("overrides", [])
    if overrides and kind != "git":
        raise DescriptorError(f"{where} install 'overrides' is only for the git kind")
    if not isinstance(overrides, list) or not all(
        isinstance(spec, str) and INSTALL_OVERRIDE_PATTERN.fullmatch(spec) for spec in overrides
    ):
        raise DescriptorError(f"{where} install 'overrides' must be a list of versioned package requirements")
    packages = raw.get("packages", [])
    commands = raw.get("commands", {})
    if (packages or commands) and kind != "npm":
        raise DescriptorError(f"{where} install 'packages' and 'commands' are only for the npm kind")
    if not isinstance(packages, list) or not all(
        isinstance(spec, str) and _INSTALL_PACKAGE_SPEC_PATTERN.fullmatch(spec) for spec in packages
    ):
        raise DescriptorError(f"{where} install 'packages' must be a list of npm packages as name@version")
    for spec in packages:
        require_pin(spec.rpartition("@")[2], f"{where} install 'packages' version of {spec!r}:")
    if not isinstance(commands, Mapping) or not all(
        isinstance(name, str)
        and isinstance(path, str)
        and _INSTALL_COMMAND_PATTERN.fullmatch(name)
        and _INSTALL_COMMAND_PATH_PATTERN.fullmatch(path.replace("{cpu}", "x64"))
        and ".." not in path.split("/")
        for name, path in commands.items()
    ):
        raise DescriptorError(
            f"{where} install 'commands' must map command names to relative paths under the npm prefix"
        )
    return InstallSpec(
        kind=kind,
        package=package,
        version=version,
        binary_path=binary_path,
        repository=repository,
        ref=ref,
        packages=tuple(packages),
        commands=dict(commands),
        extras=tuple(extras),
        overrides=tuple(overrides),
    )


def parse_plugin_reference(value: Any, base: type[Plugin], where: str) -> PluginReference:
    """The plugin reference that ``value``, a ``package.module:ClassName`` string, makes; DescriptorError unless
    its class inherits ``base``."""
    if not isinstance(value, str):
        raise DescriptorError(f"{where} must be 'package.module:ClassName'")
    try:
        return base.reference(value, setting=where)
    except PluginConfigError as exc:
        raise DescriptorError(str(exc)) from exc


def external_descriptors() -> dict[str, AdapterDescriptor]:
    """Adapters other distributions register on the entry point group."""
    from importlib.metadata import entry_points

    descriptors: dict[str, AdapterDescriptor] = {}
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        loaded = entry_point.load()
        descriptor = loaded() if not isinstance(loaded, AdapterDescriptor) else loaded
        if not isinstance(descriptor, AdapterDescriptor):
            raise DescriptorError(f"entry point {entry_point.name!r} did not produce an AdapterDescriptor")
        descriptors[descriptor.name] = descriptor
    return descriptors
