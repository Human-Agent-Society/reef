"""Git subprocess execution and validated ref updates for push commands."""

from __future__ import annotations

import os
import re
import signal
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from reef.artifact.artifact import ArtifactPublicationError, ArtifactSourceError

#: How many object IDs or refs one Git command names, so that they stay far below the limit of a command line.
COMMAND_BATCH_SIZE = 1000

#: Git configuration entries applied by default so global or system line-ending settings cannot alter bytes.
DEFAULT_GIT_CONFIG: Mapping[str, str] = {
    "core.autocrlf": "false",
    "core.eol": "lf",
    "core.safecrlf": "false",
}

#: The full ID of a Git commit, in a repository with SHA-1 or SHA-256 object names.
COMMIT_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
#: A part of a ref name that ``git check-ref-format`` refuses: a control character, a space, one of ``~^:?*[\``,
#: ``..``, ``@{``, an empty component, a component that starts with a dot or ends with ``.lock``, or a dot at the end.
INVALID_REF_PART = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{|//|/\.|\.lock(?:/|$)|[/.]$")


@dataclass(frozen=True)
class RefUpdate:
    """One change of a remote ref.

    Values: ``name`` is a full ref name that ``git check-ref-format`` accepts. ``commit`` is the full ID of the commit
    that the ref gets, or None to delete the ref. ``expected`` is a condition on the ref when the change is made: a
    full commit ID for a ref at that commit, "" for a ref that does not exist, or None for no condition. The
    constructor checks these and raises ``ValueError``.
    Purpose: ``GitWorkspace.push`` makes the updates of one operation in one push.
    """

    name: str
    commit: str | None
    expected: str | None = None

    def __post_init__(self) -> None:
        if not self.name.startswith("refs/") or INVALID_REF_PART.search(self.name):
            raise ValueError(f"a ref update needs a full ref name, not {self.name!r}")
        if self.commit is not None and not COMMIT_SHA.fullmatch(self.commit):
            raise ValueError(f"a ref update needs a full commit ID, not {self.commit!r}")
        if self.expected and not COMMIT_SHA.fullmatch(self.expected):
            raise ValueError(f"a ref update expects a full commit ID, not {self.expected!r}")

    @property
    def refspec(self) -> str:
        """The refspec of the update for ``git push``. Without a condition, any commit is replaced."""
        if self.commit is None:
            return f":{self.name}"
        return f"{'+' if self.expected is None else ''}{self.commit}:{self.name}"


class GitClient:
    """Execute git commands and translate process failures to artifact errors.

    ``config`` maps Git config keys to values that every command reads, through Git's environment
    (``GIT_CONFIG_COUNT``), so a secret value, such as an authorization header, appears in no command line,
    config file or error message. ``config`` gives Git configuration only; it cannot set another variable
    of a command's environment. ``DEFAULT_GIT_CONFIG`` is applied first so global or system line-ending
    settings do not rewrite file bytes; caller ``config`` entries override those defaults, and existing
    ``GIT_CONFIG_*`` entries in the process environment are preserved rather than overwritten.

    Each command runs with ``GIT_TERMINAL_PROMPT`` set to ``"0"`` by default, so git does not ask a terminal
    for a credential: a service has no person to answer, and the command would wait without end. A missing
    credential fails the command instead. The value of the process environment replaces the default, and
    the environment of one call (``run``'s ``environment``) replaces both; a caller can restore prompting
    only by naming ``GIT_TERMINAL_PROMPT`` in one of those two places.

    A command in ``clone_dir`` uses the repository there or none: Git does not go on to a repository above it
    (``GIT_CEILING_DIRECTORIES``), such as the checkout that holds Reef's state.

    ``run`` returns the stripped standard output of a command that ends well, and ``records`` the records of one that
    ends each with a NUL. A command that ends with another status, or that the system cannot start, raises
    ``ArtifactSourceError`` when the caller reads a source (``source_error``) and ``ArtifactPublicationError``
    otherwise. The message names the command and the standard error of the command, or the system error when there is
    no standard error. With ``timeout_s``, a command that takes longer is killed, with the transport processes that Git
    started, and raises the same error.

    A command reads and writes bytes. Text pipes would translate line ends: on Windows each line of the standard input
    would end with a carriage return, which Git takes as part of a path, and everywhere a CRLF of the output is lost.
    """

    def __init__(self, clone_dir: Path, config: Mapping[str, str] | None = None) -> None:
        self.clone_dir = Path(clone_dir)
        self.config_pairs = tuple({**DEFAULT_GIT_CONFIG, **(config or {})}.items())

    def merged_config_environment(self, base_environment: Mapping[str, str]) -> dict[str, str]:
        """Append ``self.config_pairs`` after any existing ``GIT_CONFIG_*`` entries in ``base_environment``."""
        if not self.config_pairs:
            return {}
        existing_count = 0
        raw_count = base_environment.get("GIT_CONFIG_COUNT")
        if raw_count is not None:
            with suppress(ValueError):
                existing_count = max(0, int(raw_count))
        merged = {"GIT_CONFIG_COUNT": str(existing_count + len(self.config_pairs))}
        for offset, (key, value) in enumerate(self.config_pairs):
            index = existing_count + offset
            merged[f"GIT_CONFIG_KEY_{index}"] = key
            merged[f"GIT_CONFIG_VALUE_{index}"] = value
        return merged

    def git(self, *args: str) -> str:
        return self.run(("git", *args), cwd=self.clone_dir)

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        source_error: bool = False,
        input_text: str | None = None,
        environment: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> str:
        return self.raw_output(
            command,
            cwd=cwd,
            source_error=source_error,
            input_text=input_text,
            environment=environment,
            timeout_s=timeout_s,
        ).strip()

    def records(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        input_text: str | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> tuple[str, ...]:
        """The records that ``command``, a Git command with ``-z``, ends with a NUL each. A record can hold a path, so
        its whitespace stays."""
        output = self.raw_output(command, cwd=cwd, input_text=input_text, environment=environment)
        return tuple(output.split("\0")[:-1])

    def raw_output(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        source_error: bool = False,
        input_text: str | None = None,
        environment: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> str:
        """The standard output of ``command``, whitespace included; ``run`` strips it."""
        ceilings = [str(self.clone_dir.parent), *filter(None, [os.environ.get("GIT_CEILING_DIRECTORIES")])]
        git_environment = {
            "GIT_TERMINAL_PROMPT": "0",
            **os.environ,
            "GIT_CEILING_DIRECTORIES": os.pathsep.join(ceilings),
            **self.merged_config_environment(os.environ),
            **(environment or {}),
        }
        error = ArtifactSourceError if source_error else ArtifactPublicationError
        try:
            if timeout_s is not None:
                return self.run_within(command, timeout_s, cwd=cwd, environment=git_environment, input_text=input_text)
            return subprocess.run(
                list(command),
                cwd=cwd,
                check=True,
                capture_output=True,
                input=None if input_text is None else input_text.encode("utf-8", "surrogateescape"),
                env=git_environment,
            ).stdout.decode("utf-8", "surrogateescape")
        except subprocess.CalledProcessError as exc:
            # The caller reads the text of the standard error from the cause.
            if isinstance(exc.stderr, bytes):
                exc.stderr = exc.stderr.decode("utf-8", "replace")
            raise error(f"command failed: {' '.join(command)}: {(exc.stderr or str(exc)).strip()}") from exc
        except subprocess.TimeoutExpired as exc:
            raise error(f"command failed: {' '.join(command)}: no answer in {timeout_s:g} seconds") from exc
        except OSError as exc:
            raise error(f"command failed: {' '.join(command)}: {exc}") from exc

    @staticmethod
    def run_within(
        command: Sequence[str],
        timeout_s: float,
        *,
        cwd: Path | None,
        environment: Mapping[str, str],
        input_text: str | None,
    ) -> str:
        """The standard output of ``command``, which reads ``input_text``. Raise ``TimeoutExpired`` after
        ``timeout_s`` seconds, and ``CalledProcessError`` for another status than 0. The command gets a process group of
        its own, so a timeout also ends the process that Git started for the remote."""
        with subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL if input_text is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as process:
            try:
                output, errors = process.communicate(
                    None if input_text is None else input_text.encode("utf-8", "surrogateescape"), timeout=timeout_s
                )
            except BaseException:
                if os.name == "nt":
                    # Windows has no process groups to signal; taskkill ends the process with its children.
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(process.pid)], check=False, capture_output=True
                    )
                else:
                    # macOS answers PermissionError for a group whose leader ended just now.
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGKILL)
                raise
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, list(command), output, errors)
        return output.decode("utf-8", "surrogateescape")
