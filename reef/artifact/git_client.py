"""Small object boundary around git subprocess execution."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from reef.artifact.artifact import ArtifactPublicationError, ArtifactSourceError


class GitClient:
    """Execute git commands and translate process failures to artifact errors.

    ``config`` maps Git config keys to values that every command reads, through Git's environment
    (``GIT_CONFIG_COUNT``), so a secret value, such as an authorization header, appears in no command line,
    config file or error message. ``config`` gives Git configuration only; it cannot set another variable
    of a command's environment.

    Each command runs with ``GIT_TERMINAL_PROMPT`` set to ``"0"`` by default, so git does not ask a terminal
    for a credential: a service has no person to answer, and the command would wait without end. A missing
    credential fails the command instead. The value of the process environment replaces the default, and
    the environment of one call (``run``'s ``environment``) replaces both; a caller can restore prompting
    only by naming ``GIT_TERMINAL_PROMPT`` in one of those two places.

    A command in ``clone_dir`` uses the repository there or none: Git does not go on to a repository above it
    (``GIT_CEILING_DIRECTORIES``), such as the checkout that holds Reef's state.

    ``run`` returns the stripped standard output of a command that ends well. A command that ends with
    another status, or that the system cannot start, raises ``ArtifactSourceError`` when the caller reads
    a source (``source_error``) and ``ArtifactPublicationError`` otherwise. The message names the command
    and the standard error of the command, or the system error when there is no standard error.
    """

    def __init__(self, clone_dir: Path, config: Mapping[str, str] | None = None) -> None:
        self.clone_dir = Path(clone_dir)
        pairs = tuple((config or {}).items())
        self.config_environment = {"GIT_CONFIG_COUNT": str(len(pairs))} if pairs else {}
        for index, (key, value) in enumerate(pairs):
            self.config_environment[f"GIT_CONFIG_KEY_{index}"] = key
            self.config_environment[f"GIT_CONFIG_VALUE_{index}"] = value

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
    ) -> str:
        ceilings = [str(self.clone_dir.parent), *filter(None, [os.environ.get("GIT_CEILING_DIRECTORIES")])]
        git_environment = {
            "GIT_TERMINAL_PROMPT": "0",
            **os.environ,
            "GIT_CEILING_DIRECTORIES": os.pathsep.join(ceilings),
            **self.config_environment,
            **(environment or {}),
        }
        error = ArtifactSourceError if source_error else ArtifactPublicationError
        # Feed standard input as raw bytes. With text=True, Python translates "\n" in the
        # input to os.linesep (CRLF on Windows), so git sees a trailing "\r" on every path it
        # reads from stdin -- for example the "<mode> <sha>\t<path>" lines of "update-index
        # --index-info". Git rejects those entries ("Ignoring path ...") and drops them
        # silently, which publishes a commit carrying the parent's stale tree. Bytes pass
        # through untouched on every platform.
        data = input_text.encode("utf-8") if input_text is not None else None
        try:
            return subprocess.run(
                list(command),
                cwd=cwd,
                check=True,
                capture_output=True,
                input=data,
                env=git_environment,
            ).stdout.decode("utf-8", "replace").strip()
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.decode("utf-8", "replace") if exc.stderr else str(exc)
            raise error(f"command failed: {' '.join(command)}: {stderr.strip()}") from exc
        except OSError as exc:
            raise error(f"command failed: {' '.join(command)}: {exc}") from exc
