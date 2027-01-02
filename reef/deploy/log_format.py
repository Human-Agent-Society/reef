"""What a process of ``reef serve`` writes to its log."""

from __future__ import annotations

import logging

#: The packages whose INFO lines go to the log: those of this repository.
OWN_PACKAGES = ("reef", "recipes")


def configure_logging() -> None:
    """Log Reef's lines from INFO up, and those of each other library from WARNING up, with their time and source.

    Only an entry point calls it: a process that embeds Reef keeps its own logging. Other libraries stay at WARNING
    because aiohttp and httpx write the URL of each request at INFO, and a signed URL opens an archive.
    """
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for package in OWN_PACKAGES:
        logging.getLogger(package).setLevel(logging.INFO)


__all__ = ["configure_logging"]
