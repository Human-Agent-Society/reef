"""``reef migrate``: convert the stored calls of an earlier Reef to the format of this one, once.

The command opens the data store that the configuration names, as ``reef serve`` does, and starts no service. Every Reef
service of the deployment is stopped while it runs.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from contextlib import closing

from reef.config.parsing import service_config_from_mapping
from reef.core.errors import DeployConfigError
from reef.deploy.cli import InvalidOverrideError, _parse_overrides
from reef.deploy.orchestrator import _resolve_config, load_deployment, with_provider
from reef.deploy.server.startup import build_data_store, build_task_files
from reef.protocol.base import ReefError


def main(argv: Sequence[str]) -> None:
    """Run ``reef migrate [-c CONFIG] [--SETTING VALUE ...]``. ``DeployConfigError`` when the data cannot be migrated."""
    parser = argparse.ArgumentParser(
        prog="reef migrate",
        description="Convert the stored calls of an earlier Reef to the format of this one. Stop every Reef service and "
        "back up the database and the segments first. A run that stopped goes on when you start it again. Give the same "
        "configuration and overrides as to reef serve.",
        allow_abbrev=False,
    )
    parser.add_argument("-c", "--config", help="The configuration file of the deployment, when it has one.")
    parser.add_argument("--provider", help="The provider, for a deployment that reef serve --provider starts.")
    arguments, extras = parser.parse_known_args(list(argv))
    try:
        overrides = _parse_overrides(extras)
        if arguments.provider:
            overrides = with_provider(arguments.provider, overrides)
    except InvalidOverrideError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="[reef] %(message)s")
    loaded = load_deployment(_resolve_config(arguments.config), overrides)
    if loaded.listener is not None:
        loaded.listener.close()
    settings = service_config_from_mapping(loaded.resolved)
    with closing(build_task_files(settings)) as task_files:
        try:
            build_data_store(settings, task_files, migrate=True).close()
        except ReefError as exc:
            raise DeployConfigError(str(exc)) from exc
    print("[reef] The stored calls are in the format of this Reef. Start the services.")


__all__ = ["main"]
