"""dsh adapter render steps: the patch layers, the credential file, and skill frontmatter.

dsh composes its plugin tree from bundle layers plus one user patch layer
per profile, ``profiles/<profile>/cordis.patch.yml``: a YAML list of entries
addressed by plugin id. Config nodes write each layer as a JSON object keyed
by id, so two nodes touching one plugin deep merge, and ``finalize_render``
emits the list for the headless profile a task runs and the web profile
``dsh web`` boots: one entry per id (a string starting with ``!!js ``
becomes a js expression, the form dsh's own bundles use), then one
``insert`` entry per rendered code extension so the loader boots it from its
path relative to the profile, the web profile loading the headless
profile's module. The MCP servers of a task (``TASK_MCP_KEY``) are inserted the
same way, one ``dsh-mcp-client`` plugin per server. The ``env`` config target becomes ``.env``, the lowest
trust layer of dsh's launch environment, which is how the model binding's
key reaches its ``apiKeyEnv`` route. dsh ignores a SKILL.md without YAML
frontmatter, so a skill node whose text has none gets ``name`` and
``description`` synthesized, and a command renders under the second
skill root as a user invocable skill (``/name``), the only command surface
dsh has. A command is always ``disable-model-invocation: true``, with no
``user-invocable`` key and none of the camelCase keys dsh refuses
(``userInvocable``, ``disableModelInvocation``, ``modelInvocable``).
Frontmatter the command text carries is read the way dsh reads it: between
two ``---`` lines, either one allowed a trailing carriage return, as YAML
1.2, where ``Yes`` and ``1:30`` are strings and so is a value tagged ``!``
or ``!!str``. It keeps its other keys; a ``name`` or ``description`` dsh
would not accept (absent, empty, not a string, or a name that is not a
skill name) is written the way a missing one is, and an empty or null block
counts as a mapping with no keys; frontmatter that does not parse, nests
too deeply to read, holds any other tag, or is any other value than a
mapping is refused at render. Every header is written so that YAML 1.2
reads each value back with its type: a string that YAML 1.1 or 1.2 would
read as a number, a boolean or a null is quoted."""

from __future__ import annotations

import hashlib
import re
from typing import Any, ClassVar

import yaml

from reef.harness.adapters.common.frontmatter import skill_frontmatter
from reef.harness.adapters.descriptor import AdapterRenderer, RenderError

#: Each profile's patch layer and the directory its inserts name an extension under, relative to the profile.
PROFILE_PATCHES = {
    "dsh/profiles/headless/cordis.patch.yml": "./extensions/",
    "dsh/profiles/web/cordis.patch.yml": "../headless/extensions/",
}
EXTENSIONS_DIR = "dsh/profiles/headless/extensions/"
#: The key of the headless patch object that holds the MCP servers of a task, by name (run.task.mcp).
TASK_MCP_KEY = "task-mcp-servers"
MCP_PACKAGE = "@deepseek-ai/dsh-mcp-client"
#: The server names dsh accepts. It puts the name in each tool's name: mcp__<server>__<tool>.
MCP_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]{1,32}")
JS_TAG_PREFIX = "!!js "
#: dsh lists a skill only under a name of lowercase letters and digits, in words joined by single hyphens.
SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
#: The invocation keys a command's own frontmatter loses: a command is user invocable by leaving the first out, and
#: dsh ignores a skill that holds any of the camelCase ones.
COMMAND_DROPPED_KEYS = ("user-invocable", "userInvocable", "disableModelInvocation", "modelInvocable")
#: How the YAML 1.2 core schema of dsh's reader types a plain value: each tag, its pattern and the characters the
#: value can start with. PyYAML follows YAML 1.1 instead, where Yes, on and 1:30 are not strings and 09, 0o17 and
#: 1e3 are.
YAML_1_2_RESOLVERS = (
    ("tag:yaml.org,2002:null", r"^(?:~|[Nn]ull|NULL|)$", ["~", "n", "N", ""]),
    ("tag:yaml.org,2002:bool", r"^(?:[Tt]rue|TRUE|[Ff]alse|FALSE)$", list("tTfF")),
    ("tag:yaml.org,2002:int", r"^(?:0o[0-7]+|[-+]?[0-9]+|0x[0-9a-fA-F]+)$", list("-+0123456789")),
    (
        "tag:yaml.org,2002:float",
        (
            r"^(?:[-+]?\.(?:inf|Inf|INF)|\.nan|\.NaN|\.NAN"
            r"|[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)[eE][-+]?[0-9]+|[-+]?(?:\.[0-9]+|[0-9]+\.[0-9]*))$"
        ),
        list("-+.0123456789"),
    ),
)


class JsExpression(str):
    """A js expression scalar, dumped with the ``!!js`` tag."""


class PatchDumper(yaml.SafeDumper):
    pass


class FrontmatterLoader(yaml.SafeLoader):
    """``yaml.safe_load`` as dsh reads frontmatter: YAML 1.2 types for plain values; no tag but ``!`` and ``!!str``.

    A scalar tagged ``!`` is a string, as it is to dsh. Any other tag is refused because dsh types it where PyYAML
    may type it another way or fail.
    """

    yaml_implicit_resolvers: ClassVar[dict[str, list[tuple[str, re.Pattern[str]]]]] = {}

    def compose_node(self, parent: yaml.Node | None, index: object) -> yaml.Node | None:
        event = self.peek_event()
        event_tag = event.tag if isinstance(event, (yaml.ScalarEvent, yaml.CollectionStartEvent)) else None
        if event_tag not in (None, "!", "tag:yaml.org,2002:str"):
            raise yaml.MarkedYAMLError(problem=f"a value has the tag {event_tag!r}", problem_mark=event.start_mark)
        if event_tag == "!" and isinstance(event, yaml.ScalarEvent):
            # PyYAML resolves this scalar as a plain one, so ! true would be a boolean and ! "true\n" would fail.
            event.tag = "tag:yaml.org,2002:str"
        return super().compose_node(parent, index)

    def construct_yaml_int(self, node: yaml.ScalarNode) -> int:
        # YAML 1.2 reads 0777 in base ten, where PyYAML reads it in base eight and fails on 09.
        value = self.construct_scalar(node)
        if value.startswith(("0o", "0x")):
            return int(value[2:], 8 if value[1] == "o" else 16)
        return int(value)


PatchDumper.add_representer(
    JsExpression, lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:js", str(value))
)
FrontmatterLoader.add_constructor("tag:yaml.org,2002:int", FrontmatterLoader.construct_yaml_int)
for resolver_tag, resolver_pattern, first_characters in YAML_1_2_RESOLVERS:
    FrontmatterLoader.add_implicit_resolver(resolver_tag, re.compile(resolver_pattern), first_characters)
    # The dumper keeps YAML 1.1's patterns and adds these, so it quotes a string either version reads as another type.
    PatchDumper.add_implicit_resolver(resolver_tag, re.compile(resolver_pattern), first_characters)


def js_tagged(value: Any) -> Any:
    if isinstance(value, str):
        return JsExpression(value[len(JS_TAG_PREFIX) :]) if value.startswith(JS_TAG_PREFIX) else value
    if isinstance(value, dict):
        return {key: js_tagged(item) for key, item in value.items()}
    if isinstance(value, list):
        return [js_tagged(item) for item in value]
    return value


def mcp_server_name(name: str) -> str:
    """``name`` as dsh accepts it: a name it refuses is shortened and gets a digest that keeps two names apart."""
    if MCP_SERVER_NAME.fullmatch(name):
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{re.sub(r'[^A-Za-z0-9_-]', '_', name)[:23]}-{digest}"


def skill_name(name: str) -> str:
    """``name`` as dsh lists a skill: a name it refuses is written in its alphabet and gets a digest that keeps two
    names apart."""
    if SKILL_NAME.fullmatch(name):
        return name
    # A YAML escape can hold half of a surrogate pair, which UTF-8 alone refuses.
    digest = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{words or 'skill'}-{digest}"


def refused_skill_name(text: str) -> bool:
    """Whether the frontmatter that opens ``text`` holds a name of a skill that dsh would not list."""
    lines = text.split("\n")
    close = next((index for index in range(1, len(lines)) if lines[index].removesuffix("\r") == "---"), 0)
    try:
        header = yaml.load("\n".join(lines[1:close]), Loader=FrontmatterLoader)
    except (yaml.YAMLError, RecursionError, ValueError):
        return False
    name = header.get("name") if isinstance(header, dict) else None
    return isinstance(name, str) and not SKILL_NAME.fullmatch(name)


def patch_layer(entries: dict[str, Any], extensions: list[str], directory: str) -> str:
    # A task's servers are literal values: a command that starts with !!js is no js expression.
    servers = entries.pop(TASK_MCP_KEY, {})
    rows: list[dict[str, Any]] = [{"id": plugin, **js_tagged(entry)} for plugin, entry in sorted(entries.items())]
    inserted: list[dict[str, Any]] = [
        {"id": f"extension-{name}", "name": f"{directory}{name}.mjs"} for name in extensions
    ]
    for name, server in sorted(servers.items()):
        server_name = mcp_server_name(name)
        config = {"serverName": server_name, **server}
        inserted.append({"id": f"task-mcp-{server_name}", "name": MCP_PACKAGE, "config": config})
    if inserted:
        rows.append({"insert": inserted})
    return yaml.dump(rows, Dumper=PatchDumper, sort_keys=True, default_flow_style=False, allow_unicode=True)


def with_dsh_frontmatter(path: str, text: str, user_only: bool) -> str:
    # dsh reads frontmatter from a first line that is ---, less one trailing carriage return, to the next such line.
    lines = text.split("\n")
    opened = len(lines) > 1 and lines[0].removesuffix("\r") == "---"
    if opened and not user_only and not refused_skill_name(text):
        return text
    header: dict[str, Any]
    if opened:
        # A command's own frontmatter is written again with the command's invocation.
        close = next((index for index in range(1, len(lines)) if lines[index].removesuffix("\r") == "---"), 0)
        if not close:
            raise RenderError(f"dsh command {path} opens its frontmatter with --- but never closes it")
        try:
            frontmatter = yaml.load("\n".join(lines[1:close]), Loader=FrontmatterLoader)
        except yaml.YAMLError as exc:
            raise RenderError(f"dsh command {path} has frontmatter that is not valid YAML: {exc}") from exc
        except RecursionError as exc:
            raise RenderError(f"dsh command {path} has frontmatter nested too deeply to read") from exc
        except ValueError as exc:
            # An integer past Python's digit limit fails its conversion with ValueError: the model writes this
            # text, so that is a refusal of the proposal, never a crash of the step.
            raise RenderError(f"dsh command {path} has frontmatter Reef cannot read: {exc}") from exc
        if frontmatter is not None and not isinstance(frontmatter, dict):
            raise RenderError(f"dsh command {path} has frontmatter that is not a YAML mapping")
        header, body = frontmatter or {}, "\n".join(lines[close + 1 :])
    else:
        header, body = {}, text
    synthesized = skill_frontmatter(path, body)
    synthesized["name"] = skill_name(synthesized["name"])
    header = {**synthesized, **header}
    # dsh ignores a skill whose name is not a skill name or whose description is empty or not a string, so either is
    # written the way a missing one is.
    if not user_only and isinstance(header["name"], str):
        header["name"] = skill_name(header["name"])
    if not isinstance(header["name"], str) or not SKILL_NAME.fullmatch(header["name"]):
        header["name"] = synthesized["name"]
    if not isinstance(header["description"], str) or not header["description"]:
        header["description"] = synthesized["description"]
    if user_only:
        # Only the person types a command: never the model, and never hidden from the / menu.
        header["disable-model-invocation"] = True
        for key in COMMAND_DROPPED_KEYS:
            header.pop(key, None)
    try:
        dumped = yaml.dump(header, Dumper=PatchDumper, sort_keys=False, default_flow_style=False, allow_unicode=True)
    except (RecursionError, ValueError, yaml.YAMLError) as exc:
        # A header that loaded can still nest too deeply to write again (a duplicate key keeps its first place but
        # takes its last, deeper value).
        raise RenderError(f"dsh command {path} has frontmatter Reef cannot write again: {exc}") from exc
    return "---\n" + dumped + "---\n" + body


class DshAdapterRenderer(AdapterRenderer):
    @staticmethod
    def process_skill(path: str, text: str) -> str:
        return with_dsh_frontmatter(path, text, False)

    @staticmethod
    def process_command(path: str, text: str) -> str:
        # A command is a skill in the second root that only the person invokes.
        return with_dsh_frontmatter(path, text, True)

    @staticmethod
    def finalize_render(files: dict[str, str]) -> dict[str, str]:
        # A patch layer is a list of plugin entries, not plain YAML, and inserts the rendered extensions.
        extensions = sorted(
            path[len(EXTENSIONS_DIR) : -len(".mjs")]
            for path in files
            if path.startswith(EXTENSIONS_DIR) and path.endswith(".mjs") and "/" not in path[len(EXTENSIONS_DIR) :]
        )
        for patch_path, directory in PROFILE_PATCHES.items():
            files[patch_path] = patch_layer(yaml.safe_load(files[patch_path]), extensions, directory)
        return files
