"""opencode adapter render steps: agent and command shapes, frontmatter, and Reef's plugin.

A snapshot is an opencode plugin in ``plugin/``. ``finalize_render`` adds
Reef's own plugin there (``index.ts`` and its ``package.json``), whose config
hook merges the snapshot's ``config.json`` over opencode's, adds
``AGENTS.md`` to the instructions, the commands of ``commands.json`` (each
command file, as opencode reads one) and the ``skill/`` directory, and which
merges the hooks and tools of the modules in ``extensions/``.

``finalize_render`` checks what the declaration cannot state against the
merged run configuration (``opencode.json`` with ``plugin/config.json``
merged over it): an agent must keep its own name and carry the fields
opencode's schema types, a command names an agent the run has, and a tree
with no ``default_agent`` must keep an agent that can start one.

It also keeps the model Reef's. The descriptor sets ``enabled_providers`` to
``["reef"]``, so opencode offers no provider but the binding's, its own zen
provider included. The model binding Reef appends at render is the only
writer of ``provider`` and ``model``: it renders after the tree, wins every
key it writes, and always writes a non-empty ``apiKey``, which a tree cannot
hold because admission refuses an inline credential. So the two keys pass
only in the binding's shape with that key, which a tree rendered alone, as
admission renders it, never has.

opencode reads the frontmatter of a command or a skill with gray-matter,
which strips a byte order mark, takes the text after the opening ``---`` as
the name of another engine (JSON, JavaScript), reads to the end of the file
when no line closes the block, and fails on YAML js-yaml cannot read, which
opencode then reads again with its top level values that hold a colon
rewritten as block scalars. The check reads the plain form, a ``---`` line, a
YAML mapping with no tags and a closing ``---`` line, with js-yaml's types
for plain values (``1e5`` is a number and ``yes`` a string), and reads a
block js-yaml cannot read again with the same rewrite, so it sees the keys
opencode sees. It refuses every other form, a block it cannot read that holds
a tab included (js-yaml reads a tab after a colon as a space), so no command
reaches opencode with an agent, a model or a name the check did not see. A command file's
frontmatter ``name`` must be the file's own, since opencode files the command
under that name, in place of the command of that name. A command's ``agent``
and ``default_agent`` must name an agent the run has, an agent must keep its
own name, and a tree with no ``default_agent`` must keep an agent that is
neither a subagent nor hidden, since opencode otherwise fails the command, or
every run, with an opaque server error. A command field, or an agent's
``disable``, ``hidden`` or ``mode``, of a type opencode's schema does not
allow makes opencode refuse its whole configuration.

opencode lists a skill only when its SKILL.md carries ``name`` and
``description`` frontmatter, so a SKILL.md with no frontmatter block gets
both, the name from its directory and the description from its first
non empty line, written as double quoted strings both readers read alike.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, Hashable, Mapping
from typing import Any, ClassVar

import yaml

from reef.core.values import deep_merge
from reef.harness.adapters.common.frontmatter import skill_frontmatter
from reef.harness.adapters.descriptor import AdapterRenderer, RenderError

#: opencode's own opencode.json, which holds the model binding, and the snapshot's config, which Reef's plugin merges.
AGENT_CONFIG = "opencode/opencode.json"
TREE_CONFIG = "plugin/config.json"
COMMAND_DIR = "plugin/command/"
SKILL_DIR = "plugin/skill/"
#: Reef's plugin: the snapshot's parts through the config hook, and the merged hooks and tools of its extensions.
PLUGIN_ENTRY = """\
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const json = (name: string) => (existsSync(join(here, name)) ? JSON.parse(readFileSync(join(here, name), "utf8")) : {});

function merge(base: any, overlay: any): any {
  const objects = [base, overlay].every((value) => value && typeof value === "object" && !Array.isArray(value));
  if (!objects) return overlay;
  const merged = { ...base };
  for (const [key, value] of Object.entries(overlay)) merged[key] = key in base ? merge(base[key], value) : value;
  return merged;
}

export const ReefHarness = async (input: any) => {
  const directory = join(here, "extensions");
  const files = existsSync(directory) ? readdirSync(directory).filter((name) => name.endsWith(".ts")).sort() : [];
  const hooks: any[] = [];
  for (const name of files) {
    const module = await import(pathToFileURL(join(directory, name)).href);
    for (const plugin of Object.values(module)) if (typeof plugin === "function") hooks.push(await plugin(input));
  }
  const merged: any = { tool: Object.assign({}, ...hooks.map((hook) => hook.tool ?? {})) };
  for (const key of new Set(hooks.flatMap((hook) => Object.keys(hook)))) {
    if (key === "tool" || key === "config") continue;
    const values = hooks.map((hook) => hook[key]).filter((value) => value !== undefined);
    merged[key] = values.every((value) => typeof value === "function")
      ? async (...args: any[]) => { for (const value of values) await value(...args); }
      : values[0];
  }
  merged.config = async (config: any) => {
    Object.assign(config, merge(config, json("config.json")));
    if (existsSync(join(here, "AGENTS.md"))) config.instructions = [...(config.instructions ?? []), join(here, "AGENTS.md")];
    config.command = { ...(config.command ?? {}), ...json("commands.json") };
    config.skills = { ...(config.skills ?? {}), paths: [...(config.skills?.paths ?? []), join(here, "skill")] };
    for (const hook of hooks) if (typeof hook.config === "function") await hook.config(config);
  };
  return merged;
};
"""
PLUGIN_PACKAGE = {"name": "reef-harness", "type": "module", "main": "index.ts"}
# OpenCode waits for npm before it loads Reef's plugin. The audit adds a registry request and uses more memory.
CONFIG_NPMRC = "fetch-retries=0\nfetch-timeout=5000\naudit=false\n"

#: What the model binding writes: one ``reef`` provider holding these keys, its options, and model entries that each
#: hold only the model's ``limit``, with these keys.
BINDING_PROVIDER = "reef"
BINDING_PROVIDER_KEYS = frozenset({"models", "npm", "options"})
BINDING_OPTION_KEYS = frozenset({"apiKey", "baseURL"})
BINDING_LIMIT_KEYS = frozenset({"context", "output"})
#: The agents opencode builds in, with their modes. Its title, summary and compaction agents are hidden: they hold
#: the prompts of opencode's own calls, and a command may name one, but none starts a run.
BUILTIN_AGENT_MODES = {
    "build": "primary",
    "plan": "primary",
    "general": "subagent",
    "explore": "subagent",
    "compaction": "primary",
    "summary": "primary",
    "title": "primary",
}
BUILTIN_HIDDEN_AGENTS = frozenset({"compaction", "summary", "title"})
#: The command fields opencode reads beside its model and the type each must have; any other type fails its whole
#: configuration.
COMMAND_FIELD_TYPES: dict[str, type] = {"agent": str, "description": str, "subtask": bool, "variant": str}
#: How js-yaml 3, the YAML reader gray-matter gives opencode, types a plain value: each tag with its pattern and the
#: characters the value can start with, tried in this order. PyYAML follows YAML 1.1 instead, where yes and no are
#: booleans, 1e5 and 1.5e3 are strings (its floats need a dot and a signed exponent), and 01.5 and 1_ are numbers.
JS_YAML_RESOLVERS = (
    ("tag:yaml.org,2002:null", r"^(?:~|null|Null|NULL|)$", ("~", "n", "N", "")),
    ("tag:yaml.org,2002:bool", r"^(?:true|True|TRUE|false|False|FALSE)$", tuple("tTfF")),
    (
        "tag:yaml.org,2002:int",
        (
            r"^[-+]?(?:0|0b[01_]*[01]|0x[0-9a-fA-F_]*[0-9a-fA-F]|0[0-7_]*[0-7]"
            r"|[1-9](?:[0-9_]*[0-9])?|[1-9][0-9_]*(?::[0-5]?[0-9])+)$"
        ),
        tuple("-+0123456789"),
    ),
    (
        "tag:yaml.org,2002:float",
        (
            r"^(?:[-+]?(?:0|[1-9][0-9_]*)(?:\.[0-9_]*)?(?:[eE][-+]?[0-9]+)?|\.[0-9_]+(?:[eE][-+]?[0-9]+)?"
            r"|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))(?<!_)$"
        ),
        tuple("-+0123456789."),
    ),
    (
        "tag:yaml.org,2002:timestamp",
        (
            r"^(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}(?:[Tt]|[ \t]+)[0-9]{1,2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9]{1,2}(?::[0-9]{2})?))?)$"
        ),
        tuple("0123456789"),
    ),
    ("tag:yaml.org,2002:merge", r"^(?:<<)$", ("<",)),
)
FRONTMATTER_FORM = "write the frontmatter as a --- line, a YAML mapping with no tags, and a closing --- line"
#: The agent fields opencode's schema types that decide which agent starts a run: any other value fails its whole
#: configuration.
AGENT_FLAG_FIELDS = ("disable", "hidden")
AGENT_MODES = ("subagent", "primary", "all")
#: JavaScript's whitespace, which opencode's rewrite of frontmatter trims and matches as ``\s``; Python's differs at
#: a few code points (U+FEFF, U+001C to U+001F, U+0085).
JS_WHITESPACE = (
    "\t\n\x0b\x0c\r \xa0\u1680" + "".join(map(chr, range(0x2000, 0x200B))) + "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
JS_SPACE = f"[{re.escape(JS_WHITESPACE)}]"
#: The frontmatter block opencode's rewrite reads, and a top level line it rewrites: a key, a colon and a value,
#: where JavaScript's ``.`` stops at any line end.
REWRITE_BLOCK = re.compile(r"---\r?\n(.*?)\r?\n---", re.DOTALL)
REWRITE_LINE = re.compile(rf"([a-zA-Z_][a-zA-Z0-9_]*){JS_SPACE}*:{JS_SPACE}*([^\n\r\u2028\u2029]*)")


class RefusedValueError(yaml.MarkedYAMLError):
    """A value js-yaml reads that the check refuses to read another way, so opencode never rewrites the file for it."""


class FrontmatterLoader(yaml.SafeLoader):
    """``yaml.safe_load`` as js-yaml reads frontmatter: its types for plain values, and no value it reads otherwise.

    PyYAML reads a repeated key as its last value, where js-yaml fails and opencode reads the file another way. A
    tagged value and a date that does not exist (2001-13-45) are refused too: js-yaml checks a tag against its value
    where PyYAML's constructors can fail on it, and moves such a date forward to a real one where PyYAML fails.
    """

    yaml_implicit_resolvers: ClassVar[dict[str, list[tuple[str, re.Pattern[str]]]]] = {}

    def compose_node(self, parent: yaml.Node | None, index: object) -> yaml.Node | None:
        event = self.peek_event()
        if isinstance(event, (yaml.ScalarEvent, yaml.CollectionStartEvent)) and event.tag is not None:
            raise RefusedValueError(problem=f"a value has the tag {event.tag!r}", problem_mark=event.start_mark)
        return super().compose_node(parent, index)

    def construct_yaml_timestamp(self, node: yaml.ScalarNode) -> object:
        try:
            return super().construct_yaml_timestamp(node)
        except ValueError as error:
            raise RefusedValueError(
                problem=f"the date {node.value!r} does not exist", problem_mark=node.start_mark
            ) from error

    def construct_yaml_float(self, node: yaml.ScalarNode) -> float:
        # js-yaml reads a float with only underscores after its dot (._e5) as parseFloat(".e5"), which is NaN, where
        # PyYAML's float() fails.
        if self.construct_scalar(node).replace("_", "").lower().startswith(".e"):
            return math.nan
        return super().construct_yaml_float(node)

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, object]:
        seen: set[str] = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if key.value in seen:
                    raise yaml.MarkedYAMLError(
                        problem=f"the key {key.value!r} appears twice", problem_mark=key.start_mark
                    )
                seen.add(key.value)
        return super().construct_mapping(node, deep=deep)


for tag, pattern, first in JS_YAML_RESOLVERS:
    FrontmatterLoader.add_implicit_resolver(tag, re.compile(pattern), first)
FrontmatterLoader.add_constructor("tag:yaml.org,2002:timestamp", FrontmatterLoader.construct_yaml_timestamp)
FrontmatterLoader.add_constructor("tag:yaml.org,2002:float", FrontmatterLoader.construct_yaml_float)


def check_binding_shape(config: Mapping[str, object]) -> None:
    """``provider`` and ``model`` appear together in the binding's shape, or not at all."""
    provider = config.get("provider")
    model = config.get("model")
    if provider is None and model is None:
        return
    if provider is None or model is None:
        key = "model" if provider is None else "provider"
        raise RenderError(f"opencode harness tree must not set {key}: Reef's model binding writes provider and model")
    refusal = (
        f"opencode harness tree must not set provider: Reef's model binding writes the only one, {BINDING_PROVIDER!r}"
    )
    if not isinstance(provider, dict) or set(provider) != {BINDING_PROVIDER}:
        raise RenderError(refusal)
    reef = provider[BINDING_PROVIDER]
    if not isinstance(reef, dict) or set(reef) != BINDING_PROVIDER_KEYS:
        raise RenderError(refusal)
    options, models = reef["options"], reef["models"]
    if not isinstance(options, dict) or set(options) != BINDING_OPTION_KEYS or not isinstance(models, dict):
        raise RenderError(refusal)
    for entry in models.values():
        limit = entry.get("limit") if isinstance(entry, dict) and set(entry) == {"limit"} else None
        if not isinstance(limit, dict) or set(limit) != BINDING_LIMIT_KEYS:
            raise RenderError(refusal)
        if any(isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0 for tokens in limit.values()):
            raise RenderError(refusal)
    if not isinstance(model, str) or model.removeprefix(f"{BINDING_PROVIDER}/") not in models:
        raise RenderError("opencode harness tree must not set model: Reef's model binding chooses it")


def check_agent_name(where: str, agent: object, agents: Collection[str]) -> str:
    """Return ``agent`` after verifying it is a string naming an agent the run has."""
    if not isinstance(agent, str):
        raise RenderError(f"opencode {where} must name an agent as a string, got {agent!r}")
    if agent not in agents:
        known = ", ".join(sorted(agents))
        raise RenderError(f"opencode {where} names agent {agent!r}, which the tree does not define (agents: {known})")
    return agent


def check_command(where: str, command: Mapping[object, object], agents: Collection[str]) -> None:
    """A command's fields have the types opencode reads, and its agent is one the run has."""
    for field, expected in COMMAND_FIELD_TYPES.items():
        if field in command and not isinstance(command[field], expected):
            raise RenderError(
                f"opencode {where} field {field!r} must be a {expected.__name__}, got {command[field]!r}"
            )
    if "agent" in command:
        check_agent_name(where, command["agent"], agents)


def rewritten_frontmatter(text: str) -> str:
    """``text`` as opencode rewrites it after js-yaml fails on its frontmatter: each top level line whose value holds
    a colon and is not quoted, empty or a block indicator becomes a block scalar holding that value."""
    match = REWRITE_BLOCK.match(text)
    if match is None:
        return text
    lines: list[str] = []
    for line in re.split(r"\r?\n", match.group(1)):
        stripped = line.strip(JS_WHITESPACE)
        pair = REWRITE_LINE.fullmatch(line)
        value = pair.group(2).strip(JS_WHITESPACE) if pair else ""
        if (
            pair is None
            or stripped.startswith("#")
            or re.match(JS_SPACE, line)
            or value in ("", ">", "|")
            or value.startswith(("'", '"'))
            or ":" not in value
        ):
            lines.append(line)
        else:
            lines.extend((f"{pair.group(1)}: |-", f"  {value}"))
    return text.replace(match.group(1), "\n".join(lines), 1)


def frontmatter_block(where: str, text: str) -> str:
    """The YAML of a frontmatter block as gray-matter cuts it: from the line after ``---`` to the next line that
    starts with ``---``."""
    block = text[3:]
    first_line_end = block.find("\n")
    closing = block.find("\n---")
    if first_line_end == -1 or closing == -1:
        raise RenderError(f"opencode {where} frontmatter has no closing --- line; {FRONTMATTER_FORM}")
    engine = block[:first_line_end].strip(JS_WHITESPACE)
    if engine:
        raise RenderError(f"opencode {where} frontmatter names the engine {engine!r} after ---; {FRONTMATTER_FORM}")
    return block[first_line_end + 1 : closing]


def read_frontmatter(where: str, text: str) -> Mapping[object, object]:
    """The keys of a markdown file's frontmatter as opencode reads them, empty when it has none.

    gray-matter finds frontmatter only when the text starts with ``---`` and a fourth character other than ``-``,
    and closes it at the first later line starting with ``---``. When js-yaml cannot read the block, opencode reads
    the file again with its values that hold a colon rewritten, and so does this reader. Every other form where it
    and this reader could see different keys is refused rather than guessed at, a rewrite that changes nothing
    included: opencode then reads the file with no keys at all.
    """
    if text.startswith("\ufeff"):
        raise RenderError(f"opencode {where} starts with a byte order mark; {FRONTMATTER_FORM}")
    if not text.startswith("---") or text.startswith("----"):
        return {}
    block = frontmatter_block(where, text)
    rewritten = frontmatter_block(where, rewritten_frontmatter(text))
    retried = False
    try:
        try:
            data = yaml.load(block, Loader=FrontmatterLoader)
        except yaml.MarkedYAMLError as error:
            # js-yaml fails where PyYAML does, except on a value the check itself refuses and on a tab, which js-yaml
            # reads as a space and PyYAML does not, so a block with a tab is not known to be one opencode rewrites.
            if isinstance(error, RefusedValueError) or "\t" in block or rewritten == block:
                raise
            retried = True
            data = yaml.load(rewritten, Loader=FrontmatterLoader)
    except Exception as error:
        # PyYAML's constructors can raise more than YAMLError, and deep nesting a RecursionError; a file the check
        # cannot read is a refusal, never a crash of admission.
        if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
            detail = str(error.problem or error.context)
            if not retried:
                # A marked error counts lines from the block, which starts on the file's second line.
                detail += f" at line {error.problem_mark.line + 2}"
        else:
            detail = " ".join(str(error).split()) or type(error).__name__
        rewrite = " even with its values that hold ': ' rewritten as opencode rewrites them" if retried else ""
        raise RenderError(
            f"opencode {where} frontmatter cannot be read{rewrite}: {detail}; {FRONTMATTER_FORM}, "
            "quoting a value that holds ': '"
        ) from error
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise RenderError(f"opencode {where} frontmatter is a {type(data).__name__}; {FRONTMATTER_FORM}")
    return data


def command_entry(where: str, text: str) -> dict[str, object]:
    """A command file as opencode reads one into its config: its frontmatter fields and the text after them as
    the template."""
    frontmatter = read_frontmatter(where, text)
    body = text
    if frontmatter or (text.startswith("---") and not text.startswith("----")):
        closing = text.find("\n---", 3)
        line_end = text.find("\n", closing + 4)
        body = "" if line_end == -1 else text[line_end + 1 :]
    fields = {field: frontmatter[field] for field in COMMAND_FIELD_TYPES if field in frontmatter}
    return {**fields, "template": body.strip()}


def configured_agents(config: Mapping[str, object]) -> tuple[dict[str, str], set[str]]:
    """Each agent opencode builds from ``config`` with its mode, and the names of the hidden agents.

    Raises RenderError for an agent entry that opencode would refuse to load.
    """
    # ``mode`` is opencode's deprecated name for ``agent``: opencode merges its entries over the agent entries of
    # the same name as primary agents, after its schema has checked both.
    merged: dict[str, dict[str, object]] = {}
    for section in ("agent", "mode"):
        entries = config.get(section, {})
        if not isinstance(entries, dict):
            raise RenderError(f"opencode {section} must be an object of agents, got {entries!r}")
        for name, agent in entries.items():
            if not isinstance(agent, dict):
                raise RenderError(f"opencode {section} {name!r} must be an object, got {agent!r}")
            # opencode files an agent under its key but runs it by this name, so a run that uses it finds no agent.
            if "name" in agent and agent["name"] != name:
                raise RenderError(
                    f"opencode {section} {name!r} must not set name {agent['name']!r}: opencode then finds no agent "
                    "by that name and fails a run that uses it"
                )
            for field in AGENT_FLAG_FIELDS:
                if field in agent and not isinstance(agent[field], bool):
                    raise RenderError(
                        f"opencode {section} {name!r} field {field!r} must be a bool, got {agent[field]!r}"
                    )
            if "mode" in agent and agent["mode"] not in AGENT_MODES:
                raise RenderError(
                    f"opencode {section} {name!r} field 'mode' must be one of {', '.join(AGENT_MODES)}, "
                    f"got {agent['mode']!r}"
                )
            merged[name] = {**merged.get(name, {}), **agent, **({"mode": "primary"} if section == "mode" else {})}
    # opencode drops a disabled agent, and an agent it does not build in takes either role unless its mode says which.
    agents = dict(BUILTIN_AGENT_MODES)
    hidden = set(BUILTIN_HIDDEN_AGENTS)
    for name, agent in merged.items():
        if agent.get("disable") is True:
            agents.pop(name, None)
            continue
        agents[name] = str(agent.get("mode", agents.get(name, "all")))
        if agent.get("hidden") is True:
            hidden.add(name)
        elif agent.get("hidden") is False:
            hidden.discard(name)
    return agents, hidden


def validate_merged_agents(config: Mapping[str, object]) -> dict[str, str]:
    """Return the runnable agent modes of the merged runtime ``config`` after validating ``default_agent``,
    runnable-agent availability, and inline ``command`` entries. Raises ``RenderError`` if opencode would fail
    at startup or when running an inline command."""
    agents, hidden = configured_agents(config)
    if "default_agent" in config:
        default_agent = check_agent_name("default_agent", config["default_agent"], agents)
        if agents[default_agent] == "subagent" or default_agent in hidden:
            raise RenderError(
                f"opencode default_agent names agent {default_agent!r}, a subagent or a hidden agent, which "
                "cannot start a run"
            )
    elif all(mode == "subagent" or name in hidden for name, mode in agents.items()):
        # With no default_agent opencode starts a run with the first agent that is neither, and fails with none.
        raise RenderError(
            "opencode harness tree leaves no agent that can start a run: every agent it keeps is a subagent or "
            "hidden"
        )
    commands = config.get("command")
    for name, command in commands.items() if isinstance(commands, dict) else ():
        if isinstance(command, dict):
            check_command(f"command {name!r} in config.json", command, agents)
    return agents


class OpencodeAdapterRenderer(AdapterRenderer):
    @staticmethod
    def process_skill(path: str, text: str) -> str:
        skill_name = path[len(SKILL_DIR) : -len("/SKILL.md")]
        # The file is read as it came first, so a form the check refuses stays refused.
        frontmatter = read_frontmatter(f"skill {skill_name!r}", text)
        has_block = text.startswith("---") and not text.startswith("----")
        listed = [frontmatter.get("name"), frontmatter.get("description")]
        if has_block and not all(isinstance(value, str) and value.strip() for value in listed):
            # opencode lists a skill only with both, so one without them would never reach the model.
            raise RenderError(f"opencode skill {skill_name!r} must set name and description in its frontmatter")
        if has_block:
            return text
        header = skill_frontmatter(path, text)
        return (
            "---\n"
            + "".join(f"{key}: {json.dumps(value, ensure_ascii=False)}\n" for key, value in header.items())
            + "---\n"
            + text
        )

    @staticmethod
    def check_model_route(
        configs: Mapping[str, Mapping[str, Any]], skills: Mapping[str, str], commands: Mapping[str, str]
    ) -> None:
        check_binding_shape(configs[AGENT_CONFIG])
        for path, text in commands.items():
            where = f"command {path[len(COMMAND_DIR) : -len('.md')]!r}"
            if "model" in read_frontmatter(where, text):
                raise RenderError(f"opencode {where} must not choose a model: Reef's model binding chooses it")

    @staticmethod
    def finalize_render(files: dict[str, str]) -> dict[str, str]:
        # Validate agents and commands against the merged runtime config (opencode.json + plugin/config.json).
        merged_config = deep_merge(json.loads(files[AGENT_CONFIG]), json.loads(files[TREE_CONFIG]))
        agents = validate_merged_agents(merged_config)
        commands: dict[str, dict[str, object]] = {}
        for path, text in files.items():
            if path.startswith(COMMAND_DIR) and path.endswith(".md"):
                command_name = path[len(COMMAND_DIR) : -len(".md")]
                where = f"command {command_name!r}"
                frontmatter = read_frontmatter(where, text)
                # opencode files a command file under the name in its frontmatter, so another name would put this
                # file in the place of the command of that name.
                if "name" in frontmatter and frontmatter["name"] != command_name:
                    raise RenderError(
                        f"opencode {where} frontmatter must not set name {frontmatter['name']!r}: opencode files the "
                        "command under that name, in place of any command already named so"
                    )
                check_command(where, frontmatter, agents)
                commands[command_name] = command_entry(where, text)
        return {
            **files,
            "opencode/.npmrc": CONFIG_NPMRC,
            "opencode/models.json": "{}\n",
            "opencode/package.json": '{"private": true}\n',
            "xdg-config/opencode/.npmrc": CONFIG_NPMRC,
            "xdg-config/opencode/package.json": '{"private": true}\n',
            "plugin/index.ts": PLUGIN_ENTRY,
            "plugin/package.json": json.dumps(PLUGIN_PACKAGE, indent=2) + "\n",
            "plugin/commands.json": json.dumps(commands, indent=2, sort_keys=True) + "\n",
        }
