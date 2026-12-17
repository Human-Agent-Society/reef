"""HTTP methods and paths shared by Reef services and their clients.

``resources`` defines Data collections and their operations. ``data`` encodes responses.
``headers`` reads request headers and reports. ``records`` reads complete receipts.
``scenarios`` reads scenario updates and artifact selections.
``generator`` declares the generator routes and codecs.
``remote`` describes remote engine control. ``public`` lists public methods and path templates. Services authenticate requests and enforce access.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass


PARAMETER = re.compile(r"\{(\w+)(?::((?:[^{}]|\{[^{}]*\})+))?\}")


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
        literal = PARAMETER.sub("{}", self.path)
        if any(("{" in part or "}" in part) and part != "{}" for part in literal.split("/")) or "{}" in self.path:
            raise ValueError(f"invalid path parameter in {self.path}")

    def paths(self) -> tuple[str, ...]:
        """Expand literal alternatives and remove server matchers for the HTTP reference."""
        paths = [self.path]
        for match in PARAMETER.finditer(self.path):
            name, pattern = match.groups()
            if pattern and re.fullmatch(r"[\w/-]+(?:\|[\w/-]+)*", pattern):
                choices = pattern.split("|")
            else:
                choices = ["{" + name + "}"]
            paths = [path.replace(match[0], choice) for path in paths for choice in choices]
        return tuple(paths)


def check_routes(routes: Iterable[Route]) -> None:
    """Reject repeated methods on the same path, including renamed parameters."""
    seen: set[tuple[str, str]] = set()
    for route in routes:
        for path in route.paths():
            key = route.method, re.sub(r"\{\w+\}", "{}", path)
            if key in seen:
                raise ValueError(f"duplicate route {route.method} {route.path}")
            seen.add(key)
