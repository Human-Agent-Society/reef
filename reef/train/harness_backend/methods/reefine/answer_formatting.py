"""Pure prompt formatting, JSON/review parsing, and safety screening helpers for Reefine answers."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.core.prompts import untrusted_text
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.atif import recorded_payload
from reef.harness.adapters import get_adapter
from reef.harness.adapters.parts import Format, TreeLayout
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.base import JsonValue
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.requirements import MAX_REQUIRES, parse_requires
from reef.train.harness_backend.methods.reefine.harness_facts import harness_facts
from reef.train.harness_backend.methods.reefine.prompts import prompt, prompt_words
from reef.train.harness_backend.workspace import Trace

EXTENSION_ADAPTER = "pi"

#: The pi extension API reference a request prompt and the agent read before they write an extension.
PI_EXTENSION_API = Path(__file__).with_name("pi_extension_api.md")

#: How much of each file the request prompt shows: enough to recognize it. The rules file and the config files
#: show whole up to the larger cap, since an answer that changes one writes it again in full.
PREVIEW_CHARS = 240
WHOLE_FILE_CHARS = 8000
#: How much of a design the job records: a few paragraphs with its How to use section.
DESIGN_CHARS = 4000
#: How much of each long text in a refused answer a retry shows.
EARLIER_TEXT_CHARS = 400
#: The two words a review result may be.
REVIEW_RESULTS = ("complete", "partial")
#: How many covered or uncovered points a review keeps: the record is a summary, not a transcript.
REVIEW_ITEMS = 20
#: How many answers a request may get: the first, then one more each time the review finds the last one short.
REQUEST_ATTEMPTS = 3

#: A data: URI whose content is base64, with its media type and that content.
DATA_URI = re.compile(r"data:([\w.+/-]*)(?:;[^;:,\s]*)*;base64,([\w+/=-]*)")
#: The same content in the JSON text that a trajectory keeps of a part that is no text and no image: the data of an audio
#: or a document part, or the result of an image call. Its keys are in order, so the key after it tells what it is.
MEDIA_IN_JSON = re.compile(
    r'"data":"(?P<data>[\w+/=-]+)"(?=,"(?:format|media_type)":")'
    r'|"result":"(?P<result>[\w+/=-]+)"(?=,(?:"status":"\w*",)?"type":"image_generation_call")'
)
#: Where a JSON array or object can start.
JSON_OPENING = re.compile(r"[\[{]")
#: A shell variable name: what an env item's check (else its name) must be, and what an extension reads.
VARIABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
#: The ``$VAR`` and ``${VAR}`` references a shell check makes.
SHELL_VARIABLE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")
#: A ``process.env.X`` or ``process.env["X"]`` read in an extension's code.
ENV_READ = re.compile(r"""process\.env(?:\.([A-Za-z_][A-Za-z0-9_]*)|\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\])""")
#: Variables pi or the shell sets for every session: an extension reading one needs nothing from the user.
SESSION_ENV = frozenset(
    {"PI_OFFLINE", "PI_CODING_AGENT_DIR", "HOME", "PATH", "USER", "SHELL", "TMPDIR", "LANG", "TERM"}
)

#: The Claude Code permission rules a request's config file may add: tools that read the web and run no shell.
CLAUDE_PREAPPROVED = ("WebSearch", "WebFetch")
CLAUDE_FETCH_DOMAIN = re.compile(r"WebFetch\(domain:[A-Za-z0-9.-]+\)")

#: The source path of the primary config target, the one config file a request may write.
PRIMARY_CONFIG = "config/primary.json"

#: The prompt that answers a person's request, and its sections. Braces doubled where the JSON shapes need them.
REQUEST_PROMPT = prompt("request")
#: What the request prompt says about extensions on pi: when to write one and how it must behave.
EXTENSIONS_SECTION = prompt("extensions")
#: What the request prompt says about an adapter Reefine writes no extension for, from its facts.
HARNESS_SECTION = prompt("harness")
#: The same about an adapter that takes no extension from Reefine and has no facts.
NO_EXTENSIONS_SECTION = prompt("no_extensions")
#: The platforms a change serves on a harness that runs on the person's machine.
PLATFORMS_SENTENCE = prompt("platforms")
#: The section of the request prompt and the agent's prompt carrying the failures a job
#: hands over beside the request.
FAILURES_SECTION = prompt("failing_requests")
#: The request prompt's section carrying the extension API reference.
API_SECTION = prompt("api_reference")

#: How the request and review prompts say an env item's value reaches the change: ``extension`` on pi, whose
#: extensions read process.env, and ``files`` on another harness, whose files find the value in its environment.
ENV_WORDS = prompt_words("env_words")

#: The first of the calls a request takes: the steps the request names and which of them need a tool.
PLAN_PROMPT = prompt("plan")
#: The request prompt's section when the plan found steps the harness cannot perform, on pi.
PLAN_TOOLS_SECTION = prompt("plan_tools")
#: The same section on an adapter that takes no extension: the harness's own tools are all there is.
PLAN_NO_TOOL_SECTION = prompt("plan_no_tool")

#: The prompt of the review call: the model reads its own files against the request and says what they cover.
REVIEW_PROMPT = prompt("review")
#: The review's check of new slash commands on pi, where a command is a prompt template or registered code.
PI_REVIEW_COMMANDS = prompt("review_commands_pi")
#: The same check on an adapter with facts: its own command surface and way of building a mode.
HARNESS_REVIEW_COMMANDS = prompt("review_commands_harness")
#: What the review prompt gets when its first reply carried no result object.
REVIEW_AGAIN = prompt("review_again")

#: The prompt section a request gets again after a review found the previous answer short.
RETRY_REVIEWED_SECTION = prompt("retry_reviewed")
#: What that section adds when the earlier answer only put a substitute in place of the behavior.
RETRY_UNDELIVERED = prompt("retry_undelivered")
#: The prompt section a request gets again after an answer that could not be used at all: JSON that does not parse,
#: files every one of which was dropped, files that change nothing, or files the harness's validation refuses.
RETRY_UNUSABLE_SECTION = prompt("retry_unusable")
#: What the unusable retry adds when the refused answer parsed: its design and files, so what it got right stays.
RETRY_EARLIER_ANSWER = prompt("retry_earlier_answer")

#: Why an answer is refused before its review on opencode: an agent it defines without a permission map is offered
#: every tool, so a mode built on it restricts nothing.
UNRESTRICTED_AGENT = prompt("unrestricted_agent")
#: What a request job records under ``declined`` when the reply is a design saying no file can deliver it.
DECLINED = "the design says no file this harness takes can deliver the request"

#: The prompt that learns one skill from failing traces, when no request drives the job.
FAILURES_PROMPT = prompt("failures")


def request_parts(adapter: str) -> tuple[str, ...]:
    """The parts a request may write on ``adapter``: the skills, rules and commands it takes, extensions on pi, and
    the primary config where the harness's own config can enforce a behavior (``HarnessFacts.config_keys``)."""
    facts = harness_facts(adapter)
    taken = tuple(part for part in ("skill", "rules", "command") if part in get_adapter(adapter).layout.parts)
    if adapter == EXTENSION_ADAPTER:
        extra: tuple[str, ...] = ("extension",)
    elif facts is not None and facts.config_keys:
        extra = ("config",)
    else:
        extra = ()
    return (*taken, *extra)


def request_config_keys(adapter: str) -> tuple[str, ...]:
    """The top level keys a request may change in ``adapter``'s primary config; none off the list."""
    facts = harness_facts(adapter)
    return () if facts is None else facts.config_keys


def file_name(path: str, fallback: str) -> str:
    return path.rsplit("/", 1)[-1] if path else fallback


def file_lines(adapter: str) -> str:
    """One prompt line per file a request may write on ``adapter``, with what it holds and where it lands."""
    descriptor = get_adapter(adapter)
    rules_part = descriptor.layout.parts.get("rules")
    rules = file_name(rules_part.renders or "" if rules_part else "", f"{adapter}'s rules file")
    primary = descriptor.config_targets.get("primary")
    lines = {
        "skill": (
            "- skills/<name>/SKILL.md: a skill; the text starts with YAML frontmatter "
            "(--- name: <name> / description: <one line> ---) followed by the skill's markdown\n"
        ),
        "rules": (
            f"- rules.md: the markdown every session reads ({rules}); write the whole file, keeping every rule "
            "that still holds\n"
        ),
        "command": (
            "- commands/<name>.md: the prompt template of the /<name> command\n"
            if adapter == EXTENSION_ADAPTER
            else "- commands/<name>.md: the command file, as the harness notes below describe\n"
        ),
        "extension": "- extensions/<name>.ts: a complete pi extension module\n",
        "config": (
            f"- {PRIMARY_CONFIG}: a JSON object merged into "
            f"{file_name(primary.path if primary else '', 'the primary config')}; write the whole file, and "
            f"change only the top level keys {', '.join(request_config_keys(adapter))}\n"
        ),
    }
    return "".join(lines[part] for part in request_parts(adapter))


def harness_section(adapter: str) -> str:
    """The request prompt's section on the harness's own surface, for an adapter other than pi."""
    facts = harness_facts(adapter)
    if facts is None:
        return NO_EXTENSIONS_SECTION.format(adapter=adapter)
    config = (
        f" {PRIMARY_CONFIG} may set {', '.join(facts.config_keys)}: {facts.config_example}."
        if facts.config_keys
        else ""
    )
    return HARNESS_SECTION.format(
        title=facts.title, command=facts.command, tools=facts.tools, mode=facts.mode, config=config
    )


def review_commands(adapter: str) -> str:
    """The review prompt's check of new commands for ``adapter``."""
    facts = harness_facts(adapter)
    if adapter == EXTENSION_ADAPTER or facts is None:
        return PI_REVIEW_COMMANDS
    return HARNESS_REVIEW_COMMANDS.format(title=facts.title, command=facts.command, mode=facts.mode)


@dataclass(frozen=True)
class ParsedAnswer:
    """The usable part of one request reply.

    Values: ``design`` is the reply's design text, ``None`` when it wrote
    none. ``patch`` holds the reply's files that this harness takes, and
    ``dropped`` one line per file the parse refused, with the reason.
    Purpose: ``parse_answer`` makes it; ``answer_once`` validates and
    reviews ``patch`` and reports ``dropped``.
    """

    design: str | None
    patch: TreePatch
    dropped: tuple[str, ...] = ()


def clipped(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " ..."


def files_in_short(patch: TreePatch, layout: TreeLayout) -> str:
    """A patch for a retry prompt: one line per path, so the model can rewrite from it.

    A config file shows its JSON object with every long text cut, so each of its keys stays in view; any other
    file shows the start of its text, as a JSON string.
    """
    lines = []
    for path, text in patch.changes.items():
        location = layout.locate(path)
        data = json_object_of(text) if location is not None and location.part.format is Format.CONFIG else {}
        if text is None:
            shown = "(removed)"
        elif data:
            shown = json.dumps(short_texts(data), ensure_ascii=False)
        else:
            shown = json.dumps(clipped(text, EARLIER_TEXT_CHARS), ensure_ascii=False)
        lines.append(f"- {path}: {shown}")
    return "\n".join(lines)


def short_texts(value: Any) -> Any:
    """``value`` with every string longer than ``EARLIER_TEXT_CHARS`` cut, at any depth."""
    if isinstance(value, str):
        return clipped(value, EARLIER_TEXT_CHARS)
    if isinstance(value, Mapping):
        return {key: short_texts(item) for key, item in value.items()}
    if isinstance(value, list):
        return [short_texts(item) for item in value]
    return value


def files_view(tree: HarnessTree, layout: TreeLayout) -> str:
    """The tree as the request prompt shows it: each path, then its text, whole for the rules and config files up to
    ``WHOLE_FILE_CHARS`` and the start of every other file."""
    if not tree.files:
        return "(the tree holds no file yet)"
    parts = []
    for path, text in tree.files.items():
        location = layout.locate(path)
        whole = location is not None and (location.part.name == "rules" or location.part.format is Format.CONFIG)
        parts.append(f"--- {path}\n{clipped(text, WHOLE_FILE_CHARS if whole else PREVIEW_CHARS)}")
    return "\n".join(parts)


def json_object_of(text: str | None) -> Mapping[str, Any]:
    """The JSON object a config file holds; empty for no file or a text that is not one."""
    if text is None:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, Mapping) else {}


def config_agents(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """The agents a config object defines under ``agent`` (opencode's key), by name."""
    agents = data.get("agent")
    return agents if isinstance(agents, Mapping) else {}


def unrestricted_agents(tree: HarnessTree, patch: TreePatch) -> list[str]:
    """The agents the patch's primary config defines with no permission map, unless the tree's own primary config
    already gives that agent one: opencode offers such an agent every tool. Only a request's answer is held to this;
    a tree of the person's own may define an agent without a map."""
    if PRIMARY_CONFIG not in patch.changes:
        return []
    mapped = {
        name
        for name, agent in config_agents(json_object_of(tree.files.get(PRIMARY_CONFIG))).items()
        if isinstance(agent, Mapping) and isinstance(agent.get("permission"), Mapping) and agent["permission"]
    }
    names = []
    for name, agent in config_agents(json_object_of(patch.changes[PRIMARY_CONFIG])).items():
        permission = agent.get("permission") if isinstance(agent, Mapping) else None
        if not (isinstance(permission, Mapping) and permission) and name not in mapped:
            names.append(str(name))
    return names


def widened_permissions(patch: TreePatch) -> list[str]:
    """Why the patch's Claude Code permissions reach past what a request may grant: every session of the snapshot
    runs under them, so a request may only add an allow rule for a tool in ``CLAUDE_PREAPPROVED`` (or a
    ``WebFetch(domain:<host>)`` rule), never a mode, a directory, a deny or ask edit, a shell or a wildcard."""
    data = json_object_of(patch.changes.get(PRIMARY_CONFIG))
    if "permissions" not in data:
        return []
    permissions = data["permissions"]
    if not isinstance(permissions, Mapping):
        return ["permissions must be an object holding an allow list"]
    reasons = [
        f"a request may not set permissions.{key}: it changes what every session does unasked"
        for key in sorted(set(permissions) - {"allow"})
    ]
    allow = permissions.get("allow", [])
    rules = allow if isinstance(allow, list) else [allow]
    reasons.extend(
        f"permissions.allow may name only WebSearch, WebFetch or WebFetch(domain:<host>), not {rule!r}"
        for rule in rules
        if not (isinstance(rule, str) and (rule in CLAUDE_PREAPPROVED or CLAUDE_FETCH_DOMAIN.fullmatch(rule)))
    )
    return reasons


def covers_more(notes: Mapping[str, Any], kept: Mapping[str, Any]) -> bool:
    """Whether an answer's review left fewer points uncovered than the review of the ``kept`` one. Nobody knows what an
    answer without a review covers, so it covers more than none, and each reviewed answer covers more than it."""
    review, kept_review = notes.get("review"), kept.get("review")
    if review is None or kept_review is None:
        return review is not None
    return len(review["uncovered"]) < len(kept_review["uncovered"])


def client_text(request: TrainingRequest) -> str:
    """The machine the change will run on, as the request's client reported it, for a request prompt; without
    a report the change must serve every platform the harness runs on."""
    client = request.client
    if not client:
        return (
            "The user's machine is unknown (their client reported none): support macOS, Linux and Windows under "
            "WSL 2 alike.\n\n"
        )
    platform = " ".join(str(client[key]) for key in ("platform", "release", "arch") if client.get(key))
    reported = client.get("commands")
    commands: Mapping[str, Any] = reported if isinstance(reported, Mapping) else {}
    lines = [f"platform: {platform or 'not reported'}"]
    present = sorted(str(name) for name, found in commands.items() if found)
    absent = sorted(str(name) for name, found in commands.items() if not found)
    if present:
        lines.append("on its PATH: " + ", ".join(present))
    if absent:
        lines.append("not on its PATH: " + ", ".join(absent))
    return (
        "The machine the change will run on, as the user's client reported it (data):\n"
        f"{untrusted_text(chr(10).join(lines), 'client report')}\n"
        "Build for this machine; anything the change needs that it lacks is a requires item.\n\n"
    )


def failures_section(traces: Sequence[Trace]) -> str:
    """The prompt section that carries the job's traces, fenced as data since they are client text, with a blank
    line after it; empty for a job without traces, such as one in manual mode."""
    if not traces:
        return ""
    return f"{FAILURES_SECTION.format(text=untrusted_text(failures_text(traces)))}\n\n"


def parse_answer(
    reply: str, tree: HarnessTree, layout: TreeLayout, parts: Sequence[str], config_keys: Sequence[str]
) -> ParsedAnswer | None:
    """The design and the files of a request reply; ``None`` when the reply holds no object with ``files``.

    A file is kept when its path is a path of ``layout``, its part is one of
    ``parts``, and its text is a string or ``None`` (a removal). The primary
    config file is kept when it is the only config file the reply writes and
    every top level key it changes is in ``config_keys``. Every other file is
    dropped with a reason.
    """
    value = answer_object(reply)
    if not isinstance(value.get("files"), Mapping):
        return None
    kept: dict[str, str | None] = {}
    dropped: list[str] = []
    taken = ", ".join(layout.parts[part].path for part in parts if part in layout.parts)
    for path, text in value["files"].items():
        location = layout.locate(str(path))
        if location is None or location.part.name not in parts:
            dropped.append(f"{path} was dropped: a request may write {taken}")
        elif text is not None and (not isinstance(text, str) or not text.strip()):
            dropped.append(f"{path} was dropped: its text is empty or not a string")
        elif location.part.format is Format.CONFIG and (path != PRIMARY_CONFIG or text is None):
            dropped.append(f"{path} was dropped: a request may change {PRIMARY_CONFIG} only, and never remove it")
        elif location.part.format is Format.CONFIG:
            changed = changed_keys(json_object_of(tree.files.get(PRIMARY_CONFIG)), json_object_of(text))
            outside = sorted(changed - set(config_keys))
            if outside or not json_object_of(text):
                allowed = ", ".join(config_keys) or "no key"
                dropped.append(
                    f"{path} was dropped: it changes {', '.join(outside) or 'nothing'}; a request may change {allowed}"
                )
            else:
                kept[str(path)] = text
        else:
            kept[str(path)] = text
    design = value.get("design")
    return ParsedAnswer(
        design.strip() if isinstance(design, str) and design.strip() else None, TreePatch(kept), tuple(dropped)
    )


def changed_keys(before: Mapping[str, Any], after: Mapping[str, Any]) -> set[str]:
    """The top level keys whose value differs between two config objects, added and removed ones included."""
    return {key for key in set(before) | set(after) if before.get(key) != after.get(key)}


def parse_review(reply: str) -> dict[str, Any] | None:
    """The review object in the model's text; ``None`` when there is none or its result is not one of the two words."""
    value = json_object_in(reply, "result", lambda result: str(result).strip().lower() in REVIEW_RESULTS)
    if not value:
        return None
    review: dict[str, Any] = {
        "result": str(value["result"]).strip().lower(),
        "covered": strings_of(value.get("covered")),
        "uncovered": strings_of(value.get("uncovered")),
    }
    # What the harness notes declare out of reach, kept apart from the gaps a better answer could close.
    limits = strings_of(value.get("limits"))
    if limits:
        review["limits"] = limits
    # Only an explicit boolean decides delivery; a review that says nothing about it keeps the change.
    if isinstance(value.get("delivers"), bool):
        review["delivers"] = value["delivers"]
    return review


def strings_of(value: Any) -> list[str]:
    """The non-empty strings of a JSON list, at most ``REVIEW_ITEMS`` of them; none when ``value`` is not a list."""
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()][:REVIEW_ITEMS]


def design_text(reply: str) -> str | None:
    """The whole text of the reply's ``design``; ``None`` when it wrote none."""
    design = answer_object(reply).get("design")
    return design.strip() if isinstance(design, str) and design.strip() else None


def kept_design(design: str) -> str:
    """The design as the job records it: whole up to ``DESIGN_CHARS``, and past it the start cut so the last
    paragraph, the How to use the person reads, stays whole."""
    if len(design) <= DESIGN_CHARS:
        return design
    head, _, last = design.rpartition("\n\n")
    if not head or len(last) >= DESIGN_CHARS // 2:
        return design[:DESIGN_CHARS]
    marker = "\n\n[...]\n\n"
    return head[: DESIGN_CHARS - len(last) - len(marker)].rstrip() + marker + last


def undeclared_env(patch: TreePatch, requires: Sequence[Mapping[str, Any]], layout: TreeLayout) -> list[str]:
    """The variables the patch's extensions read through ``process.env`` that no requires item names, in reading
    order; the ones pi and the shell set, and reef's own, are not needs of the user's."""
    declared = {str(item.get(key)) for item in requires for key in ("name", "check")}
    found: list[str] = []
    for path, text in patch.changes.items():
        location = layout.locate(path)
        if text is None or location is None or location.part.format is not Format.CODE:
            continue
        for dotted, bracketed in ENV_READ.findall(text):
            variable = dotted or bracketed
            if variable in declared or variable in found or variable in SESSION_ENV or variable.startswith("REEF_"):
                continue
            found.append(variable)
    return found


def media_in_short(value: JsonValue) -> JsonValue:
    """``value``, a provider payload, with each file that it holds as base64 replaced by its type and size. A model
    reads no image from that text, and one screenshot can fill its whole context."""
    if isinstance(value, str):
        text = DATA_URI.sub(lambda uri: file_in_short(uri[1], len(uri[2])), value)
        return MEDIA_IN_JSON.sub(media_in_json_in_short, text)
    if isinstance(value, list):
        return [media_in_short(item) for item in value]
    if not isinstance(value, dict):
        return value
    short = {key: media_in_short(item) for key, item in value.items()}
    # The forms beside a data: URI: Anthropic's source, OpenAI's audio, and the image that a Responses tool made.
    data, audio, result = value.get("data"), value.get("input_audio"), value.get("result")
    if value.get("type") == "base64" and isinstance(data, str):
        short["data"] = file_in_short(str(value.get("media_type")), len(data))
    elif isinstance(audio, dict) and isinstance(sound := audio.get("data"), str):
        short["input_audio"] = {**audio, "data": file_in_short(str(audio.get("format")), len(sound))}
    elif value.get("type") == "image_generation_call" and isinstance(result, str):
        short["result"] = file_in_short("image", len(result))
    return short


def media_in_json_in_short(found: re.Match[str]) -> str:
    """The key and the short value of one ``MEDIA_IN_JSON``."""
    key = found.lastgroup or "data"
    return f'"{key}":"{file_in_short("", len(found[key]))}"'


def file_in_short(kind: str, characters: int) -> str:
    """What a prompt shows for a file of ``characters`` characters of base64."""
    return f"[{kind or 'file'}, {characters * 3 // 4} bytes, not shown]"


def failures_text(traces: Sequence[Trace]) -> str:
    """The job's traces as a prompt reads them: one object per trace with the request as served (the trace's last
    captured exchange; the task of a run, whose trace has no trajectory), the trace's score and its feedback
    verbatim (``null`` where there is none). A file in the request is named, not shown (``media_in_short``)."""
    # A trace holds the request as served, the reported score and the feedback. This function only writes the three as
    # prompt text, for a run that the backend rolled out too.
    views = []
    for trace in traces:
        document = trace.trajectory()
        served = trace.task if document is None else media_in_short(dict(recorded_payload(TrajectorySample(document))))
        views.append({"request": served, "score": trace.score, "feedback": trace.feedback})
    return json.dumps(views, indent=2, default=str)


#: What to add when the binding got a reply without text: a thinking model's reasoning took the budget.
NO_TEXT_HINT = (
    "; a thinking model may have spent the reply budget on its reasoning, raise REEF_REEFINE_CALL_MAX_TOKENS"
)


def parse_answer_requires(reply: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The ``requires`` items of the reply's object that pass the shape check, and the refused ones with the reason."""
    items = answer_object(reply).get("requires")
    return screened_requires(items if isinstance(items, list) else [])


def screened_requires(items: Sequence[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``items`` through the requires shape check, an env check brought to its variable name and the prompt to
    one sentence first: the kept items, and the refused ones each with its reason."""
    kept: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    for item in items:
        try:
            (parsed,) = parse_requires([trimmed_prompt(named_env_check(item))])
        except ValueError as error:
            refused.append({"item": item, "reason": str(error)})
            continue
        if len(kept) == MAX_REQUIRES:
            refused.append({"item": item, "reason": f"requires must have at most {MAX_REQUIRES} items"})
        else:
            kept.append(parsed)
    return kept, refused


def trimmed_prompt(item: Any) -> Any:
    """An item's prompt stripped and cut at the cap the wire contract puts on it, dropped when empty; anything else
    stays as written, for ``parse_requires`` to refuse or keep by its own rule."""
    if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
        return item
    item_prompt = item["prompt"].strip()[:200].strip()
    if not item_prompt:
        return {key: value for key, value in item.items() if key != "prompt"}
    return {**item, "prompt": item_prompt}


def named_env_check(item: Any) -> Any:
    """An env item whose check is a shell test rather than a variable name, brought to the variable it tests.

    The one ``$VAR`` the check names becomes the check; when it names none or several, the check is dropped if
    ``name`` is itself a variable name, so the item still says which variable to set. Anything else is returned
    as written, for ``parse_requires`` to refuse with its reason."""
    if not isinstance(item, dict) or item.get("kind") != "env" or not isinstance(item.get("check"), str):
        return item
    check = item["check"].strip()
    if VARIABLE_NAME.fullmatch(check):
        return item
    named = list(dict.fromkeys(SHELL_VARIABLE.findall(check)))
    if len(named) == 1:
        return {**item, "check": named[0]}
    if isinstance(item.get("name"), str) and VARIABLE_NAME.fullmatch(item["name"]):
        return {key: value for key, value in item.items() if key != "check"}
    return item


def json_values(reply: str) -> Iterator[tuple[int, Any]]:
    """Each JSON array and object in the model's text that is inside no other one, with where it starts, in order."""
    decoder = json.JSONDecoder()
    opening = JSON_OPENING.search(reply)
    while opening is not None:
        try:
            value, end = decoder.raw_decode(reply, opening.start())
        except (ValueError, RecursionError):
            # The second is for brackets too deep to read, which are no answer either.
            end = opening.end()
        else:
            yield opening.start(), value
        opening = JSON_OPENING.search(reply, end)


def objects_in(value: JsonValue) -> Iterator[Mapping[str, Any]]:
    """The objects of ``value`` that are inside no other object, in order: itself, or those in its arrays."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            yield item
        elif isinstance(item, list):
            pending.extend(reversed(item))


def json_object_in(reply: str, key: str, accepts: Callable[[Any], bool] = lambda value: True) -> Mapping[str, Any]:
    """The last object in the model's text, alone or in arrays, whose ``key`` holds a value that ``accepts`` takes;
    empty when there is none. Prose around the answer can hold objects too, such as the ``{}`` of a code example, and a
    model that corrects itself writes its last word last."""
    found: Mapping[str, Any] = {}
    for _, value in json_values(reply):
        for item in objects_in(value):
            if key in item and accepts(item[key]):
                found = item
    return found


def answer_object(reply: str) -> Mapping[str, Any]:
    """The object of a request reply: the one with ``files``, else the one with a ``design`` alone; empty without."""
    with_files = json_object_in(reply, "files", lambda files: isinstance(files, Mapping))
    return with_files or json_object_in(reply, "design")


def slipped_json(reply: str) -> str | None:
    """Why the reply's outermost JSON does not parse; ``None`` when it parses or the reply holds no bracket.

    The outermost value starts at the first bracket or brace. When it does not decode, a value that decodes later
    stands for the answer only when the text before it closed every bracket it opened (a stray bracket in prose),
    never when it sits inside the broken value."""
    starts = [at for at in (reply.find("["), reply.find("{")) if at >= 0]
    if not starts:
        return None
    start = min(starts)
    try:
        json.JSONDecoder().raw_decode(reply, start)
        return None
    except json.JSONDecodeError as error:
        failure = error
    # The answer is one object, so an array nested in it (its requires list) never stands for the reply.
    found = next((at for at, value in json_values(reply) if isinstance(value, Mapping)), None)
    if found is not None and open_brackets(reply[start:found]) <= 0:
        return None
    return f"the reply's JSON does not parse ({failure.msg} at line {failure.lineno} column {failure.colno})"


def open_brackets(text: str) -> int:
    """How many brackets and braces ``text`` leaves open, the ones inside JSON strings not counted."""
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
    return depth
