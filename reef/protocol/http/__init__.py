"""HTTP methods and paths shared by Reef services and their clients.

``resources`` defines Data collections and their operations. ``data`` encodes responses.
``headers`` reads request headers and reports. ``records`` reads complete receipts.
The catalog checks
them against the work queues. Services authenticate requests and enforce access.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    """One HTTP method and absolute path template for registration and documentation.

    The method uses uppercase letters. The path starts with a slash and excludes
    queries and fragments. A path parameter occupies a brace-delimited segment.
    """

    method: str
    path: str

    def __post_init__(self) -> None:
        if not re.fullmatch("[A-Z]+", self.method):
            raise ValueError("expected an uppercase HTTP method")
        if not self.path.startswith("/") or any(c in self.path for c in "?#"):
            raise ValueError("expected an absolute HTTP path without a query or fragment")
        for part in self.path.split("/"):
            if ("{" in part or "}" in part) and not re.fullmatch(r"\{\w+\}", part):
                raise ValueError(f"invalid path parameter in {self.path}")


def check_routes(routes: Iterable[Route]) -> None:
    """Reject repeated methods on the same path, including renamed parameters."""
    seen: set[tuple[str, str]] = set()
    for route in routes:
        key = route.method, re.sub(r"\{\w+\}", "{}", route.path)
        if key in seen:
            raise ValueError(f"duplicate route {route.method} {route.path}")
        seen.add(key)
