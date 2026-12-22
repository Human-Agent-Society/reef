"""Claude Code as the Designer: each run is a process in an E2B sandbox of its own, which outlives the round.

A run has a name, which its sandbox carries as a label. Every call finds the sandbox by it, so an attempt after a stop
goes on with the run that the one before started. The sandbox gets the key of Claude Code, and neither the round's token
nor the key of E2B.
"""

import json
import re
import shlex
import signal
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The variable of Claude Code's OAuth token, here and in the sandbox, and how each such token starts.
TOKEN_VARIABLE = "CLAUDE_CODE_OAUTH_TOKEN"
TOKEN_PREFIX = "sk-ant-oat"
#: The pinned Claude Code, and the E2B template that holds it with bubblewrap. The first run builds a missing one.
PACKAGE = "@anthropic-ai/claude-code@2.1.257"
TEMPLATE = "reef-claude-2-1-257-runs-v1"
ROOT = "/home/user/reef"
TOOLS = "Read,Glob,Grep,Write,Edit,Bash"
#: The agent must not read the token from the environment of Claude Code itself. Its Bash runs in a process namespace of
#: its own (CLAUDE_CODE_SUBPROCESS_ENV_SCRUB), and this rule holds for its tools that read files.
DENIED = "Read(//proc/**)"
#: The whole file system is read-only for Claude Code, except its workspace, its checks and its own state.
WRITABLE = ("workspace", "checks", "claude", "home")
JAIL = "bwrap --unshare-user --unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session --ro-bind / /"
#: The seconds that E2B gives a sandbox, at most. Each look gives them again.
SANDBOX_SECONDS = 3600
#: The seconds that one call to a sandbox may take in all, and the build of the template.
CALL_SECONDS = 60.0
BUILD_SECONDS = 900.0
#: The seconds in which a run must say that Claude Code started.
START_SECONDS = 20
#: The seconds after which a run ends, whatever its agent does.
TOTAL_SECONDS = 10_800
#: The most bytes of a file that a round reads from the sandbox: more than task_check.py writes, and little enough for the
#: memory of a round when the agent writes the file itself.
FILE_BYTES = 16_000_000
ERROR_CHARACTERS = 500
OUTPUT_STYLE = (
    "---\nname: Reef\ndescription: The rules of the Reef harness release\n"
    "force-for-plugin: true\nkeep-coding-instructions: true\n---\n\n"
)
#: The start of Claude Code's error text when the model provider refused the content of a run.
REFUSAL_TEXT = re.compile(r"API Error: [^\n]*'s safeguards flagged this message")


class OutageError(Exception):
    """The run could not go on: no sandbox, or Claude Code ended with an error that is not about the task."""


class NoAnswerError(Exception):
    """The sandbox service did not answer now. The run goes on."""


class RunRefusedError(Exception):
    """The run itself is at fault: the model provider refused its content, or it left a file that no round reads."""


class OutOfTimeError(Exception):
    """A call took its whole time. It is no ``OSError``, which a library may catch to try again."""


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    """Raises ``OutOfTimeError`` in its block once that took ``seconds``. Only the main thread can use it."""

    def _out_of_time(*_: Any) -> None:
        raise OutOfTimeError(f"no end in {seconds:g} seconds")

    signal.signal(signal.SIGALRM, _out_of_time)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@dataclass(frozen=True)
class Look:
    """What a round finds in the sandbox of a run.

    Values: ``end`` is the object of ``end.json`` once the run ended, else None. ``request`` is the task of the next
    check as JSON text when the agent asked for one, else None. Purpose: ``Designer.look`` makes it for ``Variants``.
    """

    end: dict[str, Any] | None
    request: str | None


class Designer:
    """Claude Code on ``model`` in E2B sandboxes, signed in with the OAuth ``token``.

    Values: ``api_key`` is the key of E2B. ``max_turns`` and ``agent_seconds`` are positive, the limits of one run; the
    time that the agent waits for a check does not count.
    """

    def __init__(self, *, token: str, api_key: str, model: str, max_turns: int, agent_seconds: int) -> None:
        if not token.startswith(TOKEN_PREFIX) or not api_key:
            raise SystemExit(
                f"a variant needs {TOKEN_VARIABLE}, a token of `claude setup-token` that starts with {TOKEN_PREFIX}, "
                "and E2B_API_KEY: name both in src.secrets"
            )
        self.token = token
        self.api_key = api_key
        self.model = model
        self.max_turns = max_turns
        self.agent_seconds = agent_seconds

    def redacted(self, text: str) -> str:
        """``text`` without the keys, and with a mark for each character that no output can hold, as from the name of a
        file. Cut a text only after this, so that no part of a key stays."""
        text = text.replace(self.token, "[redacted]").replace(self.api_key, "[redacted]")
        return text.encode("utf-8", "replace").decode()

    @contextmanager
    def call(self, error: type[Exception], seconds: float = CALL_SECONDS) -> Iterator[None]:
        """Raises ``error`` when its block, calls to E2B, fails or takes more than ``seconds``."""
        try:
            with deadline(seconds):
                yield
        except (OutageError, NoAnswerError, RunRefusedError):
            raise
        except Exception as exc:
            # The SDK's errors have no common class.
            raise error(self.redacted(f"E2B: {type(exc).__name__}: {exc}")[:ERROR_CHARACTERS]) from None

    def sandbox(self, name: str) -> Any:
        """The sandbox of the run ``name``, with its whole life again, or None when there is none."""
        import e2b

        query = e2b.SandboxQuery(metadata={"reef_run": name}, state=[e2b.SandboxState.RUNNING])
        found = e2b.Sandbox.list(query=query, api_key=self.api_key).next_items()
        if not found:
            return None
        return e2b.Sandbox.connect(found[0].sandbox_id, timeout=SANDBOX_SECONDS, api_key=self.api_key)

    def start(self, name: str, files: Mapping[str, str | bytes], prompt: str, rules: str) -> None:
        """Start the run ``name``, unless it started already. ``files`` are the files of its inputs and its workspace.
        ``OutageError`` when it did not start: ``run_claude.py`` says when it did, or that it failed. A second start of
        one run, as after a stop in between, starts no second Claude Code."""
        import e2b

        with self.call(OutageError, BUILD_SECONDS):
            if not e2b.Template.alias_exists(TEMPLATE, api_key=self.api_key):
                print(f"building the E2B template {TEMPLATE}")
                template = e2b.Template().from_node_image("22").apt_install("bubblewrap").npm_install(PACKAGE, g=True)
                e2b.Template.build(template, name=TEMPLATE, cpu_count=2, memory_mb=2048, api_key=self.api_key)
        with self.call(OutageError):
            sandbox = self.sandbox(name) or e2b.Sandbox.create(
                template=TEMPLATE,
                timeout=SANDBOX_SECONDS,
                metadata={"reef_run": name},
                idempotency_key=name,
                api_key=self.api_key,
            )
            if sandbox.files.exists(f"{ROOT}/started"):
                return
            entries = {**files, **self.own_files(prompt, rules)}
            sandbox.files.write_files([{"path": f"{ROOT}/{path}", "data": data} for path, data in entries.items()])
            folders = " ".join(f"{ROOT}/{path}" for path in (*WRITABLE, "answers"))
            has_started = f"[ -e {ROOT}/started ] || [ -e {ROOT}/end.json ]"
            sandbox.commands.run(
                f"mkdir -p {folders} && "
                f"(setsid nohup python3 {ROOT}/tools/run_claude.py >/dev/null 2>&1 </dev/null &) ; "
                f"for _ in $(seq {START_SECONDS * 5}); do {{ {has_started}; }} && exit 0; sleep 0.2; done; exit 1",
                envs={TOKEN_VARIABLE: self.token},
            )

    def own_files(self, prompt: str, rules: str) -> dict[str, str]:
        """The files of a run that its task does not decide: the rules as a plugin, the settings, the two scripts of
        ``sandbox/`` and the command."""
        here = Path(__file__).parent / "sandbox"
        binds = [part for path in WRITABLE for part in ("--bind", f"{ROOT}/{path}", f"{ROOT}/{path}")]
        jail = [*shlex.split(JAIL), "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", *binds]
        claude = ["claude", "-p", prompt, "--output-format", "json", "--model", self.model]
        limits = ["--max-turns", str(self.max_turns), "--tools", TOOLS, "--allowedTools", TOOLS]
        denied = ["--disallowedTools", DENIED]
        plugin = ["--disable-slash-commands", "--strict-mcp-config", "--plugin-dir", f"{ROOT}/plugin"]
        run = {
            "argv": [*jail, "--chdir", f"{ROOT}/workspace", "--", *claude, *limits, *denied, *plugin],
            "token_variable": TOKEN_VARIABLE,
            "env": {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": f"{ROOT}/home",
                "CLAUDE_CONFIG_DIR": f"{ROOT}/claude",
                "DISABLE_AUTOUPDATER": "1",
                "DISABLE_UPDATES": "1",
                "DISABLE_TELEMETRY": "1",
                "DISABLE_ERROR_REPORTING": "1",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                # Claude Code removes its token from its Bash, hook and MCP subprocesses, and hides itself from Bash.
                "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1",
                "BASH_DEFAULT_TIMEOUT_MS": "600000",
                "BASH_MAX_TIMEOUT_MS": "600000",
                "REEF_DESIGNER_CHECK": f"{ROOT}/tools/task_check.py",
                "REEF_DESIGNER_CHECKS": f"{ROOT}/checks",
                "REEF_DESIGNER_ANSWERS": f"{ROOT}/answers",
                "REEF_DESIGNER_CLOCK": f"{ROOT}/seconds-left.json",
            },
            "agent_seconds": self.agent_seconds,
            "total_seconds": TOTAL_SECONDS,
        }
        return {
            "run.json": json.dumps(run),
            "claude/settings.json": json.dumps(
                {"disableDeepLinkRegistration": "disable", "includeCoAuthoredBy": False}
            ),
            "plugin/.claude-plugin/plugin.json": '{"name": "reef"}\n',
            "plugin/output-styles/reef.md": OUTPUT_STYLE + rules,
            **{f"tools/{path.name}": path.read_text(encoding="utf-8") for path in sorted(here.glob("*.py"))},
        }

    def look(self, name: str, check: int) -> Look:
        """What the run ``name`` left: its end, or the request of its check number ``check``. ``OutageError`` when the
        sandbox is gone, ``RunRefusedError`` when the request is no file that a round reads, and ``NoAnswerError`` when
        E2B does not answer."""
        with self.call(NoAnswerError):
            sandbox = self.sandbox(name)
            if sandbox is None:
                raise OutageError("the sandbox of the run is gone")
            end = self.read(sandbox, "end.json")
            if end is not None:
                return Look(json.loads(end), None)
            return Look(None, self.read(sandbox, f"checks/{check}.request.json"))

    def read(self, sandbox: Any, path: str) -> str | None:
        """The text of the file ``path`` of the run, or None when there is none. The agent can put any file there."""
        import e2b

        if not sandbox.files.exists(f"{ROOT}/{path}"):
            return None
        info = sandbox.files.get_info(f"{ROOT}/{path}")
        if info.type != e2b.FileType.FILE or info.size > FILE_BYTES:
            raise RunRefusedError(f"the run left a {path} that is no file, or larger than {FILE_BYTES} bytes")
        return bytes(sandbox.files.read(f"{ROOT}/{path}", format="bytes")).decode(errors="replace")

    def answer(self, name: str, check: int, result: Mapping[str, Any]) -> None:
        """Give the agent of the run ``name`` the result of its check number ``check``."""
        with self.call(NoAnswerError):
            sandbox = self.sandbox(name)
            if sandbox is None:
                raise OutageError("the sandbox of the run is gone")
            # The agent reads the file once it has its name, with all its text.
            path = f"{ROOT}/answers/{check}.json"
            sandbox.files.write(f"{path}.part", self.redacted(json.dumps(result)))
            sandbox.files.rename(f"{path}.part", path)

    def stop(self, name: str) -> None:
        """End the sandbox of the run ``name``. One that E2B does not end now ends at the end of its life."""
        try:
            with self.call(NoAnswerError):
                sandbox = self.sandbox(name)
                if sandbox is not None:
                    sandbox.kill()
        except NoAnswerError as exc:
            print(f"the sandbox of {name} did not stop: {exc}")

    def check_end(self, end: Mapping[str, Any]) -> None:
        """Whether the task that a run left stands: ``RunRefusedError`` when the model provider refused the content of
        the run, and ``OutageError`` for another error of Claude Code, such as a spent plan or a lost sign-in. The task
        of a run whose time or turns were up stands."""
        if "error" in end:
            raise OutageError(self.redacted(f"the run failed: {end['error']}")[:ERROR_CHARACTERS])
        if end["is_timeout"]:
            return
        result = claude_result(str(end["stdout"]))
        if result is None:
            tail = self.redacted(str(end["stderr"]).strip() or str(end["stdout"]).strip())[-ERROR_CHARACTERS:]
            raise OutageError(f"Claude Code exited {end['exit_code']} without a result: {tail}")
        subtype, errors = str(result.get("subtype")), result.get("errors")
        text = str(result.get("result") or ("; ".join(map(str, errors)) if isinstance(errors, list) else ""))
        if subtype == "error_max_turns":
            return
        if (
            subtype != "success"
            or result.get("is_error") is not False
            or result.get("api_error_status") is not None
            or text.startswith("API Error")
            or "Please run /login" in text
        ):
            cut = self.redacted(f"({subtype}): {text}")[:ERROR_CHARACTERS]
            if result.get("stop_reason") == "refusal" or REFUSAL_TEXT.match(text):
                raise RunRefusedError(f"the model provider refused Claude Code's run {cut}")
            raise OutageError(f"Claude Code's run ended with an error {cut}")


def claude_result(stdout: str) -> dict[str, Any] | None:
    """The result object that ``claude -p --output-format json`` printed last, or None: the whole output as one object,
    else its lines from the last."""
    for text in (stdout, *reversed(stdout.strip().splitlines())):
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("type") == "result":
            return value
    return None
