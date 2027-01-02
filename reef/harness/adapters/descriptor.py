"""Declarative adapter descriptors: how one harness renders, runs, and cleans.

An ``AdapterDescriptor`` is loaded from an adapter's ``adapter.yaml``, which
declares four things and, optionally, the checks of the agent's config files:

- ``evolve``: what Reef may evolve. Each kind of file
  (``reef.harness.adapters.parts.KINDS``) maps to the path where the agent
  reads it; the kind gives the tree path, the format and the merge. With the
  ``config`` kind it makes ``layout``. A tree file that no part takes is
  refused by validation and at render, never dropped.
- ``dirs``: the agent's directories under the root, each with the variable
  that moves it there, or none. They make the relocation ``env``, the
  ``writable_paths`` that a hosted sandbox opens (rendered files inside stay
  read-only), and the ``cleanup_whitelist``: what the agent writes there is
  its state, and any other file it leaves behind is residue. ``sessions``
  names the session log's path and reader (``trajectory_format``).
- ``model``: per API dialect, the config templates that point the agent at a
  model endpoint (``model_binding``).
- ``run``: ``task``, the headless invocation (``{task}`` substituted
  per run), the variables beside the relocation ones, and optionally
  ``container_argv``, the invocation in a task's container in place of
  ``argv``, ``container_env``, the variables that a run there adds,
  ``stdin``, true when the agent reads the task from stdin once its
  ``{task}`` arguments are left out (``task_on_stdin``), ``skills``, the directory under the root where the agent reads the skills
  that a Harbor task gives it, and ``mcp``, how the agent reads the MCP
  servers that a Harbor task gives it (``TaskMcpServers``); ``layer``,
  how a person's machine runs the agent (``AdapterLayer``); and
  ``stream_rewrites``, the changes that Reef makes to the model streams it
  relays to this agent (``STREAM_REWRITES`` lists the names).
- ``config`` (optional checks): named JSON config files with their enforced
  defaults (a ``primary`` target is required) and their checks (a key of the
  merged config and the matcher every value there must match; see
  :mod:`reef.harness.adapters.matchers`). A default may name a path under the
  root as ``{root}/...``; the program that writes the rendered files puts the
  root there (``AdapterDescriptor.place_root``).
- ``install`` (optional): the vendor's install channel for the binary at a
  pinned version, which Reef installs on the host that runs the runs,
  and a client installs on a person's machine that lacks the agent; Reef
  never hosts or proxies binary bytes.
- ``deps`` (optional) lists the commands Reef puts on the agent's PATH in Harbor trials.
- ``self_isolating`` (optional): the adapter runs tasks inside its own
  container, so nesting in Reef's jail is refused unless its
  ``execution_validator`` accepts the configuration (such as a remote task
  environment).
- ``host_env`` (optional): service environment variables a local run
  keeps, for a host tool the relocated ``HOME`` would otherwise hide.
- ``is_root_bind_mounted`` (optional): the binary bind-mounts paths below the
  run root into a container, so on macOS a local run makes its root
  under the home directory, which Docker's VM shares with the host.

A descriptor may name a ``renderer``, an :class:`AdapterRenderer` subclass
that adds the adapter's own render steps (the seam that enforces what the
declaration cannot state, such as opencode's agent and command shapes; what a
config must keep or must not set is declared under ``config.<target>.checks``
and checked by the shared render), and an ``execution_validator``, an
:class:`ExecutionValidator` subclass. Each is a ``package.module:ClassName``
reference, the form a deployment names a method in. External adapters register through the
``reef.harness_adapters`` entry point group, each entry resolving to an
``AdapterDescriptor`` or a zero-argument callable returning one.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reef.core.plugins import Plugin
from reef.execution.sandbox.process import ProgramExecutor
from reef.harness.adapters.matchers import Matcher
from reef.harness.adapters.parts import TreeLayout
from reef.protocol.base import ReefError


class ExecutionValidator(Plugin, ABC):
    """Adapter-specific constraints checked by the shared run lifecycle.

    A descriptor names the class in ``execution_validator``; the loader builds it with no arguments.
    """

    @abstractmethod
    def __call__(self, files: Mapping[str, str], executor: ProgramExecutor) -> None: ...


class RenderError(ReefError):
    """The tree cannot be rendered for this adapter. The shared render and an adapter's render steps raise it."""


class AdapterRenderer(Plugin):
    """An adapter's own render steps, each given only the files of its concern.

    The shared render runs them in a fixed order: ``process_config`` for each config file, ``process_skill`` and
    ``process_command`` for each file of a part whose format is ``skill`` or ``command``, ``check_model_route``,
    then ``finalize_render`` after the render has written each config file as text in the format its suffix names.
    For a layer, ``reef.harness.sync.layer_install`` then runs ``layer_files``. Before any of them, the render refuses a tree that sets a key Reef's model binding writes without the binding's credential,
    and a tree whose config fails a check its target declares. A rule on config values belongs in those checks; a step is for
    changing files and for what a check cannot state, such as a model in a skill's frontmatter or a value that
    must name an agent the config defines.

    Although ``finalize_render`` is an omnipower API that gives the users the maximum freedom for customization,
    it is a last resort since that method has a large impact surface and make it hard to maintain. So instead users
    should try using ``process_config``, ``process_skill`` and ``process_command`` whenever possible.

    Each default leaves its input unchanged, so an adapter overrides only the steps it needs. A step refuses a tree
    by raising ``RenderError``.

    The render uses the class itself and never makes an instance, and every step is a static method, which
    ``__init_subclass__`` checks: a step's output depends only on its arguments, so no step can pass state to a
    later one or to another render. Keep module level state out of the steps too; the check cannot see it.
    """

    #: The steps a subclass may override, each as a static method.
    STEPS = (
        "process_config",
        "process_skill",
        "process_command",
        "check_model_route",
        "finalize_render",
        "layer_files",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for step in AdapterRenderer.STEPS:
            if step in vars(cls) and not isinstance(vars(cls)[step], staticmethod):
                raise TypeError(f"{cls.__name__}.{step} must be a static method, so render steps keep no state")

    @staticmethod
    def process_config(path: str, config: dict[str, Any]) -> dict[str, Any]:
        """Check and adjust one merged config file, the tree's config entries over the descriptor's defaults.

        ``path`` is the file's root-relative path, such as ``codex/config.toml``; the returned config is written
        there in the format its suffix names.

        A config is the file's content as a JSON object: its values are only ``dict``, ``list``, ``str``, ``int``,
        ``float``, ``bool`` or ``None``, nested to any depth. It is typed ``Any`` because a precise recursive JSON type
        would make every nested read (``config.get("env", {}).get(name)``) need an ``isinstance`` check first; a step
        checks the type of a value before it relies on it instead.
        """
        return config

    @staticmethod
    def process_skill(path: str, text: str) -> str:
        """Check and adjust one rendered file of a ``skill`` format part."""
        return text

    @staticmethod
    def process_command(path: str, text: str) -> str:
        """Check and adjust one rendered file of a ``command`` format part."""
        return text

    @staticmethod
    def check_model_route(
        configs: Mapping[str, Mapping[str, Any]], skills: Mapping[str, str], commands: Mapping[str, str]
    ) -> None:
        """Refuse a model route the harness reads beyond the keys Reef's model binding writes, such as a fallback
        model or a second provider.

        ``configs`` maps each config file's path to its content after ``process_config``. ``skills`` and
        ``commands`` map the path of each file of a ``skill`` and of a ``command`` format part to its text after
        ``process_skill`` and ``process_command``, for a harness that reads a model from their frontmatter. The render has already
        refused a tree that sets one of the binding's own keys without the binding's credential.

        A config is the file's content as a JSON object: its values are only ``dict``, ``list``, ``str``, ``int``,
        ``float``, ``bool`` or ``None``, nested to any depth. It is typed ``Any`` because a precise recursive JSON type
        would make every nested read (``config.get("env", {}).get(name)``) need an ``isinstance`` check first; a step
        checks the type of a value before it relies on it instead.
        """

    @staticmethod
    def finalize_render(files: dict[str, str]) -> dict[str, str]:
        """Work that spans several files, and any config file the format of its suffix does not fit.

        ``files`` holds every rendered file as text, each config file already written in the format its suffix
        names; a change to a config file reads that text again. The returned mapping is the rendered tree.
        """
        return files

    @staticmethod
    def layer_files(files: dict[str, str]) -> dict[str, str]:
        """The files of a layer over a person's own configuration (``AdapterLayer``): ``files``, the tree rendered
        for the layer, with what the layer's ``register`` commands name and the tree lacks, such as the marketplace
        a plugin installs from, and without the files the install keeps no use for."""
        return files


ENTRY_POINT_GROUP = "reef.harness_adapters"
#: The file a bundled adapter is declared in, in its directory.
ADAPTER_FILE = "adapter.yaml"
#: The top-level keys of an ``adapter.yaml``.
ADAPTER_KEYS = frozenset(
    {
        "name",
        "binary",
        "install",
        "deps",
        "renderer",
        "execution_validator",
        "evolve",
        "dirs",
        "sessions",
        "model",
        "run",
        "config",
        "host_env",
        "self_isolating",
        "takes_task_directory",
        "is_root_bind_mounted",
    }
)


class DescriptorError(ReefError):
    """The adapter descriptor is missing, malformed, or self-inconsistent."""


#: The ``key`` of a check on the whole config file.
WHOLE_FILE_KEY = "."


@dataclass(frozen=True)
class ConfigCheck:
    """One condition on a merged config file: every value at ``key`` matches ``matcher``.

    ``key`` is dot separated key names, or ``.`` for the whole file; ``source`` is the match expression as the
    descriptor writes it, and ``reason`` says why the check exists. A refusal names both.
    """

    key: str
    matcher: Matcher
    source: str
    reason: str = ""

    @property
    def segments(self) -> tuple[str, ...]:
        return () if self.key == WHOLE_FILE_KEY else tuple(self.key.split("."))


@dataclass(frozen=True)
class ConfigTarget:
    """One JSON config file: its render path, the defaults merged first, and the checks the merged file must pass."""

    path: str
    defaults: Mapping[str, Any] = field(default_factory=dict)
    #: The shared render runs them on the merged config, the binding included, before any adapter step runs, so no
    #: adapter can skip them.
    checks: tuple[ConfigCheck, ...] = ()


#: Vendor install kinds Reef can install for runs: an npm
#: package at a version, a git checkout at a ref installed editable into
#: a venv (the channel of a Python agent that publishes no wheel), or uv at a
#: version, which runs a Python program as the harness.
INSTALL_KINDS = ("npm", "git", "uv")

#: Install fields land inside generated shell text, so their charsets are
#: pinned to what package registries actually use: names may add ``@`` and
#: ``/`` for scopes, versions and refs stay to dotted identifiers, and a
#: repository is an https URL.
_INSTALL_PACKAGE_PATTERN = re.compile(r"^[@A-Za-z0-9._/-]+$")
_INSTALL_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_INSTALL_REPOSITORY_PATTERN = re.compile(r"^https://[A-Za-z0-9._/-]+$")
#: An optional dependency group of a git install's Python package.
_INSTALL_EXTRA_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
#: A PEP 440 version override for a git install (``uv pip install --override``), such as ``pillow>=12.2.0,<13``.
INSTALL_OVERRIDE_PATTERN = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?(?:===|==|!=|<=|>=|~=|<|>)[A-Za-z0-9._*+-]+(?:,(?:===|==|!=|<=|>=|~=|<|>)[A-Za-z0-9._*+-]+)*$"
)
#: One more npm package of an npm install, as ``name@version``.
_INSTALL_PACKAGE_SPEC_PATTERN = re.compile(r"^@?[A-Za-z0-9._/-]+@[A-Za-z0-9._-]+$")
#: An npm install's command name, and the path of its file under the npm prefix once ``{cpu}`` is filled in.
_INSTALL_COMMAND_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_INSTALL_COMMAND_PATH_PATTERN = re.compile(r"^[@A-Za-z0-9._-]+(?:/[@A-Za-z0-9._-]+)*$")


@dataclass(frozen=True)
class InstallSpec:
    """How a consumer gets the harness binary: the vendor's channel and pin.

    Reef never hosts or proxies binaries; this section only names the
    vendor's own install path (``kind``), the package it installs, the
    pinned ``version`` (what ``--version`` must report), and where the
    installed binary lands relative to the install prefix (``binary_path``).
    The ``git`` kind adds the ``repository`` to clone and the ``ref`` to
    check out, and can add ``extras``, the optional dependency groups of the
    Python package to install with it, and ``overrides``, PEP 440 dependency
    overrides passed to ``uv pip install --override`` when building a container
    bundle (for example to allow a wheel-bearing version on older ``manylinux``
    platforms). The ``npm`` kind can add ``packages``, more npm packages as
    ``name@version`` that the agent's npm bundle for a task container holds,
    such as pi's MCP SDK. ``commands`` maps a command name to
    a file under the bundle's npm prefix, where ``{cpu}`` is the container's
    CPU as npm names it: the bundle links the command into its ``bin``, which
    comes first on the agent's PATH (``reef.harness.harbor.agent_bundle``).
    A package with ``bin`` entries of its own needs no ``commands``.

    The loader refuses a ``binary_path`` that is not a normal relative path
    below the prefix, and a ``version``, a ``ref`` or a version in
    ``packages`` without a digit, such as ``latest`` or ``main``. It does not
    detect a tag or a branch with a digit in its name that moves.
    ``overrides`` may be ranges: they constrain dependencies, not the agent.
    """

    kind: str
    package: str
    version: str
    binary_path: str
    repository: str = ""
    ref: str = ""
    packages: tuple[str, ...] = ()
    commands: Mapping[str, str] = field(default_factory=dict)
    extras: tuple[str, ...] = ()
    overrides: tuple[str, ...] = ()


def with_extras(requirement: str, extras: Sequence[str]) -> str:
    """``requirement``, a path or a URL of a Python package, with ``extras`` as pip and uv read them."""
    return f"{requirement}[{','.join(extras)}]" if extras else requirement


@dataclass(frozen=True)
class AdapterLayer:
    """How a person's machine runs the agent with a snapshot over the person's own configuration.

    The client writes the snapshot's layer files (``reef.harness.sync.layer_install``) under a directory of its
    own, the install, and runs the binary with ``args`` added (plus ``converted_args`` when Reef converts the
    binding's API dialect) and ``env`` set. The agent still loads the person's own configuration, which the
    client never writes. An agent that loads a part from no path a flag can name loads it once the agent's own
    commands in ``register`` record the install, as ``codex plugin add`` does.

    Values: ``args`` are non-empty groups of arguments, such as a flag and its value; ``converted_args`` are
    additional non-empty groups of arguments appended after ``args`` only when the model binding has
    ``converted=True`` (for example turning off a provider-run tool that a converted dialect cannot run);
    ``env`` maps variables to values. ``register`` are the agent's commands, each its arguments, that the client
    runs after it installs a snapshot's files; each must succeed when it runs again. ``unregister`` are the
    commands that undo them, which ``disconnect`` runs. Templates hold ``{root}`` (the install), ``{model}``,
    ``{base_url}`` and ``{context_window}`` (the binding's), and ``{token}`` (only in ``env``: a command line is
    visible to other processes).
    Purpose: ``load_descriptor`` parses ``run.layer``; ``reef.harness.sync.layer_install`` fills it in.
    """

    args: tuple[tuple[str, ...], ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    register: tuple[tuple[str, ...], ...] = ()
    unregister: tuple[tuple[str, ...], ...] = ()
    converted_args: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        for name, groups in (
            ("args", self.args),
            ("converted_args", self.converted_args),
            ("register", self.register),
            ("unregister", self.unregister),
        ):
            if any(not group or not all(isinstance(arg, str) for arg in group) for group in groups):
                raise DescriptorError(f"layer {name} must be non-empty groups of strings")
            if any("{token}" in arg for group in groups for arg in group):
                raise DescriptorError(
                    f"layer {name} must not hold {{token}}: a command line is visible to other processes"
                )


#: The transports of an MCP server that a Harbor task can name.
MCP_TRANSPORTS = ("stdio", "sse", "streamable-http")


@dataclass(frozen=True)
class TaskMcpServers:
    """How an agent reads the MCP servers that a Harbor task gives it (``environment.mcp_servers``).

    Values: ``target`` names a config target of the adapter. ``key`` is the key of that config file that maps the
    name of each server to its entry. ``entries`` maps a transport of ``MCP_TRANSPORTS`` to the entry of a server
    of that transport, and holds at least one. A value of an entry that is exactly ``{command}``, ``{args}``,
    ``{argv}`` or ``{url}`` stands for the server's command, the list of its arguments, the list of its command
    and its arguments, or its URL; every other value is literal. The agent cannot use a server whose transport has
    no entry.
    Purpose: ``load_descriptor`` parses ``run.task.mcp``; ``reef.harness.harbor.agent.task_mcp_overlays`` makes the
    config data of a task's servers from it.
    """

    target: str
    key: str
    entries: Mapping[str, Mapping[str, Any]]

    def __post_init__(self) -> None:
        if not self.target or not self.key:
            raise DescriptorError("run task 'mcp' requires a target and a key")
        if not self.entries or not set(self.entries) <= set(MCP_TRANSPORTS):
            raise DescriptorError(f"run task 'mcp' requires an entry for one or more of {', '.join(MCP_TRANSPORTS)}")
        if not all(isinstance(entry, Mapping) for entry in self.entries.values()):
            raise DescriptorError("each transport of run task 'mcp' must map to an object")

    def entry(self, transport: str, *, command: str, args: Sequence[str], url: str) -> dict[str, Any]:
        """The entry of a server of ``transport`` with these values. ``KeyError`` for a transport with no entry."""
        values: dict[str, Any] = {
            "{command}": command,
            "{args}": list(args),
            "{argv}": [command, *args],
            "{url}": url,
        }
        return {
            name: values.get(value, value) if isinstance(value, str) else value
            for name, value in self.entries[transport].items()
        }


@dataclass(frozen=True)
class AdapterDescriptor:
    """Everything the shared render and run engines know about one harness."""

    name: str
    binary: str
    argv: tuple[str, ...]
    env: Mapping[str, str]
    config_targets: Mapping[str, ConfigTarget]
    layout: TreeLayout
    trajectory_format: str
    trajectory_path: str
    cleanup_whitelist: tuple[str, ...] = ()
    writable_paths: tuple[str, ...] = ()
    #: The adapter's own render steps; the base class changes nothing.
    renderer: type[AdapterRenderer] = AdapterRenderer
    install: InstallSpec | None = None
    #: True when the adapter isolates runs itself; nesting is refused
    #: unless validate_execution checks a compatible configuration.
    self_isolating: bool = False
    #: True when the ``{task}`` argv slot takes a task directory (a Harbor task) rather than an instruction, the text the
    #: model reads, so an evaluation hands the adapter task directories instead of instructions.
    takes_task_directory: bool = False
    #: True when the agent reads the task from stdin once the argv tokens that are ``{task}`` are left out. A Harbor
    #: run then hands the instruction through stdin: Linux refuses a command argument over 128 KiB, and an
    #: instruction can be longer.
    task_on_stdin: bool = False
    #: The arguments of a headless run that continues the agent's last session in the same run root, with the same
    #: slots as ``argv``; empty when the agent cannot continue a session.
    resume_argv: tuple[str, ...] = ()
    #: The arguments of a headless run in a Harbor task's container, with the same slots as ``argv``; empty when the
    #: run there takes ``argv``. For an agent that sets its own sandbox by an argument (see ``container_env``).
    container_argv: tuple[str, ...] = ()
    #: The directory under the run root where the agent reads the skills that a Harbor task gives it
    #: (``environment.skills_dir``), each as ``<name>/SKILL.md``; ``None`` when the agent reads no such directory.
    task_skills_path: str | None = None
    #: How the agent reads the MCP servers that a Harbor task gives it; ``None`` when the agent reads none.
    task_mcp: TaskMcpServers | None = None
    #: Config templates (``target`` and ``data``) that point this harness at a model endpoint,
    #: keyed by API dialect (``openai``, ``responses``, ``anthropic``): ``{base_url}``,
    #: ``{api_key}``, ``{model}``, ``{context_window}``, ``{max_output_tokens}`` and ``{model_metadata}``
    #: substitute into string keys and values, and a string that is one placeholder becomes its value
    #: (``ModelBinding.config_overlays``). Reef appends
    #: the matching set when it runs evaluation runs, so the served tree
    #: never carries a provider binding.
    model_binding: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=dict)
    #: Variables that only a run in a Harbor task's container gets, over ``env``. The container is the boundary there,
    #: so an agent whose own sandbox cannot start in a container turns it off here and keeps it on the Reef host.
    container_env: Mapping[str, str] = field(default_factory=dict)
    #: Service environment variables a run under the local executor keeps: the service's own value, else
    #: the default, where ``{home}`` is the service's home directory; an empty default leaves the variable
    #: unset. For a host tool the relocated ``HOME`` would otherwise hide, such as a docker CLI.
    host_env: Mapping[str, str] = field(default_factory=dict)
    #: True when the binary bind-mounts paths below the run root into a container. On macOS Docker runs in a VM
    #: that shares the home directory, and colima does not share ``$TMPDIR``, so a run under the local executor
    #: then makes its root under ``~/.reef/runs``; on other platforms the root stays in the temp directory.
    is_root_bind_mounted: bool = False
    #: Checks the executor against the rendered tree before launch, in place of the blanket self_isolating
    #: refusal; ``None`` keeps that refusal.
    execution_validator: ExecutionValidator | None = None
    #: How a person's machine runs the agent with a snapshot over its own configuration; ``None`` when the adapter
    #: does not run on a person's machine.
    layer: AdapterLayer | None = None
    #: The names of the changes that Reef makes to the model streams it relays to this agent (``STREAM_REWRITES``).
    stream_rewrites: tuple[str, ...] = ()
    #: Commands the agent needs on its PATH in a Harbor trial, regardless of how the agent installs.
    deps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # The instruction goes on stdin or in the arguments, never in both.
        if self.task_on_stdin and self.takes_task_directory:
            raise DescriptorError(f"adapter {self.name!r} run task 'stdin' needs an instruction, not a task directory")
        commands = {"argv": self.argv, "resume_argv": self.resume_argv, "container_argv": self.container_argv}
        for name, arguments in commands.items():
            if self.task_on_stdin and any("{task}" in token and token != "{task}" for token in arguments):
                raise DescriptorError(
                    f"adapter {self.name!r} run task 'stdin' needs an instruction in {name} tokens that are "
                    "'{task}' alone"
                )

    def tree_facts(self) -> dict[str, Any]:
        """What code that edits a tree of the adapter needs to know, as JSON: ``adapter``, the adapter's name;
        ``parts``, each part of the tree by its name (``Part.to_json``); and ``config_targets``, the names that the
        config part's ``{name}`` takes, sorted."""
        return {
            "adapter": self.name,
            "parts": {name: part.to_json() for name, part in self.layout.parts.items()},
            "config_targets": sorted(self.config_targets),
        }

    def place_root(self, files: Mapping[str, str], root: str) -> dict[str, str]:
        """``files`` with ``{root}`` in each config file replaced by ``root``, the directory that holds the render
        roots: the run root, or a client's install. The root is escaped as a JSON string's content."""
        config_paths = {target.path for target in self.config_targets.values()}
        placed = json.dumps(root)[1:-1]
        return {path: text.replace("{root}", placed) if path in config_paths else text for path, text in files.items()}
