"""Client commands for an already running native harness."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from reef.harness.runners.native.serve_types import EventSink, ServeError, socket_path
from reef.harness.runners.native.text import clean_utf8


class Stdout(EventSink):
    """Print each turn event immediately unless only the final text was requested."""

    def __init__(self, quiet: bool) -> None:
        self.quiet = quiet

    def send(self, line: str) -> None:
        if not self.quiet:
            print(line, flush=True)


def client_command(
    args: Namespace,
    request: Callable[[Path, Mapping[str, Any], EventSink | None], dict[str, Any]],
) -> int:
    """Send a turn or control request and convert its response to the CLI output and exit code."""
    payload: dict[str, Any]
    sink = None
    if args.command == "turn":
        payload = {
            "turn": {
                "prompt": args.prompt,
                "session": args.session,
                "workdir": str(Path(args.workdir or ".").resolve()),
            }
        }
        sink = Stdout(args.quiet)
        expected = "turn/result"
    else:
        payload = {"control": args.command}
        if args.command == "mount":
            payload["artifact_id"] = args.artifact_id
        expected = "control/result"

    try:
        reply = request(socket_path(args.tree, args.socket), payload, sink)
    except ServeError as exc:
        print(f"reef-native {args.command}: {exc}", file=sys.stderr)
        return 2
    if reply.get("type") != expected:
        print(f"reef-native {args.command}: {(reply.get('data') or {}).get('message', reply)}", file=sys.stderr)
        return 2

    data = reply["data"]
    if args.command == "turn":
        text = data.get("text", "") if args.quiet else json.dumps(reply, ensure_ascii=False)
        print(clean_utf8(text), flush=True)
        return int(data.get("exit", 1))
    print(json.dumps(data, indent=2, sort_keys=True), flush=True)
    if args.command == "status":
        return 0
    # A live mount can still have failed to persist for the next restart.
    return 0 if data.get("mounted") and not data.get("error") else 1
