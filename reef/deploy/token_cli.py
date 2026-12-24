"""``reef token create``: make a client token of one scenario (RFC #2797).

The command signs the scenario and the expiry time with a service token (``client_token_for``). It calls no Reef
server, and nothing stores the token: each service that accepts the service token can check it. The token opens the
routes of a client of its scenario (``client_token`` in ``reef.core.http.public.ROUTES``) until it expires, or until
the deployment removes the service token.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime

from reef.core.errors import DeployConfigError
from reef.core.http.auth import CLIENT_TOKEN_PREFIX, ROUND_TOKEN_PREFIX, ClientCredential, client_token_for

#: The seconds of each unit of ``--expires-in``.
DURATION_UNITS = {"m": 60, "h": 3600, "d": 24 * 3600}
#: A whole number from 1 with its unit. Six digits keep the expiry a date that ``datetime`` can write.
DURATION = re.compile(r"([1-9][0-9]{0,5})([mhd])")


def duration_seconds(text: str) -> int:
    """The seconds of a duration such as ``30d``, ``12h`` or ``45m``. ``ArgumentTypeError`` for another text."""
    match = DURATION.fullmatch(text)
    if match is None:
        raise argparse.ArgumentTypeError(
            f"{text!r} is no duration: give a whole number from 1 to 999999 and m, h or d, such as 30d"
        )
    return int(match[1]) * DURATION_UNITS[match[2]]


def create_token(service_token: str | None, scenario: str, expires_in_seconds: int) -> tuple[str, int]:
    """The client token of ``scenario`` and the Unix time at which it expires, ``expires_in_seconds`` from now.
    ``DeployConfigError`` without a service token, or for a name that no scenario header can carry."""
    if not service_token:
        raise DeployConfigError("reef token create needs the service token: set REEF_TOKEN or --token")
    if service_token.startswith((CLIENT_TOKEN_PREFIX, ROUND_TOKEN_PREFIX)):
        raise DeployConfigError("REEF_TOKEN or --token holds a client or round token; a service token must sign")
    expires_at = int(time.time()) + expires_in_seconds
    try:
        credential = ClientCredential(scenario, expires_at)
    except ValueError as exc:
        raise DeployConfigError(str(exc)) from exc
    return client_token_for(service_token, credential), expires_at


def main(argv: Sequence[str]) -> None:
    """Run ``reef token create SCENARIO --expires-in DURATION``: print the token to standard output and its expiry to
    standard error. Raise ``DeployConfigError`` without a service token."""
    parser = argparse.ArgumentParser(prog="reef token", description="Make tokens for the clients of a Reef.")
    commands = parser.add_subparsers(dest="command", required=True)
    creating = commands.add_parser("create", help="Make a client token of one scenario, without calling Reef.")
    creating.add_argument("scenario", help="The scenario's name.")
    creating.add_argument(
        "--expires-in",
        type=duration_seconds,
        required=True,
        metavar="DURATION",
        help="How long the token is valid: a whole number and m, h or d, such as 30d.",
    )
    creating.add_argument(
        "--token",
        default=os.environ.get("REEF_TOKEN"),
        help="The service token that signs the client token (default: $REEF_TOKEN).",
    )
    arguments = parser.parse_args(list(argv))
    token, expires_at = create_token(arguments.token, arguments.scenario, arguments.expires_in)
    print(token)
    expiry = datetime.fromtimestamp(expires_at, UTC).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[reef] The token opens the client routes of {arguments.scenario!r} until {expiry}.", file=sys.stderr)


__all__ = ["create_token", "duration_seconds", "main"]
