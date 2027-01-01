"""Method and path declarations checked when service routes are defined, and the access of Reef's public routes."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, get_args

from reef.core.http.wire import SCENARIO_HEADER, decode_header_value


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

    def canonical(self) -> str:
        """The path with each parameter as ``{name}``: the canonical path of the route in an aiohttp router."""
        return PARAMETER.sub(lambda match: "{" + match[1] + "}", self.path)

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

    def path_pattern(self) -> str:
        """The regular expression of the raw paths that the path template matches, without anchors.

        A literal part matches itself. A parameter ``{name}`` matches one segment, as the aiohttp router does, and a
        parameter ``{name:pattern}`` matches ``pattern``. The expression works on a raw path, so an escaped ``/`` in
        a parameter stays inside its segment."""
        parts = []
        position = 0
        for match in PARAMETER.finditer(self.path):
            pattern = match[2]
            parts += [re.escape(self.path[position : match.start()]), f"(?:{pattern})" if pattern else "[^{}/]+"]
            position = match.end()
        parts.append(re.escape(self.path[position:]))
        return "".join(parts)

    def parameter_names(self) -> tuple[str, ...]:
        """The names of the path parameters, in the order of the path."""
        return tuple(match[1] for match in PARAMETER.finditer(self.path))


def routes_pattern(routes: Iterable[Route]) -> re.Pattern[str]:
    """The anchored regular expression of the raw paths that one of ``routes`` matches (``Route.path_pattern``).

    The expression ignores the methods. Without routes it matches only the empty string, which no request path is."""
    return re.compile("^(?:" + "|".join(route.path_pattern() for route in routes) + ")$")


#: Who may call a public route, from the least to the most power. ``public`` needs no credential: a probe calls it.
#: ``use`` sends the traffic of a scenario: a model call, a record, a report or a training request. ``read`` reads
#: state and changes nothing. ``manage`` changes what the deployment or a scenario holds or runs.
RouteAccess = Literal["public", "use", "read", "manage"]

#: A credential, other than a service token, that opens a public route. ``evaluation_token`` is the deployment's
#: evaluation token (``reef.core.http.auth.evaluation_token_for``). ``round_token`` is a round token of a script of the
#: route's scenario, and ``src_round_token`` is one of its ``src`` script alone (``round_token_for``). ``page_key`` is
#: the page key of the request's scenario in the query (``page_key_for_digest``). ``signed_download`` is a download
#: signature in the query (``signed_download_url``). ``client_token`` is the token of a client of the request's scenario
#: (``client_token_for``).
ScopedCredential = Literal[
    "evaluation_token", "round_token", "src_round_token", "page_key", "signed_download", "client_token"
]

#: The prefix of the routes of a namespace: their ``{owner}`` parameter names the owner of the data.
NAMESPACE_PREFIX = "/reef/namespaces/{owner}"


@dataclass(frozen=True)
class RouteTarget:
    """What one request to a public route acts on: a scenario, the namespace of an owner, both, or the deployment.

    Values: ``scenario`` is a non-empty scenario name or None. ``owner`` is a non-empty owner name or None. Both None
    means the deployment as a whole. Purpose: ``PublicRoute.target`` makes it from a request, and the authentication
    of a request reads it to decide whether a credential opens the target.
    """

    scenario: str | None
    owner: str | None

    def __post_init__(self) -> None:
        for name, value in (("scenario", self.scenario), ("owner", self.owner)):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"the {name} of a route target is a non-empty string or None")


@dataclass(frozen=True)
class PublicRoute(Route):
    """A route of Reef's public HTTP API: a ``Route`` with who may call it and what it acts on.

    Values: a ``Route``, and also:

    - ``access`` is a ``RouteAccess``.
    - ``credentials`` is a set of ``ScopedCredential``: the credentials, other than a service token, that open the
      route. A ``public`` route needs none, so it lists none. ``page_key`` and ``signed_download`` open a ``GET``
      route alone, and ``evaluation_token`` and ``src_round_token`` a ``POST`` route alone. ``evaluation_token``,
      ``round_token`` and ``src_round_token`` open a route whose path has a ``{scenario}`` parameter: the
      credential is good for that scenario alone. ``page_key`` opens a route that reads its scenario from the
      header. ``client_token`` opens a route that names its scenario in the path or in the header: the token is good
      for that scenario alone.
    - ``scenario_header`` is True when the route reads its scenario from the ``x-reef-scenario`` header. Such a route
      has no ``{scenario}`` parameter and is not a namespace route, and it is not ``public``.

    The route's target (``target``) is derived from these values. Purpose: ``reef.core.http.public.ROUTES`` lists
    one for each operation; services register their handlers from it, and the authentication middleware reads the
    credentials that open each route from it.
    """

    access: RouteAccess
    credentials: frozenset[ScopedCredential] = field(default_factory=frozenset)
    scenario_header: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.access not in get_args(RouteAccess):
            raise ValueError(f"the access of a route is one of {list(get_args(RouteAccess))}")
        if not isinstance(self.credentials, frozenset) or not self.credentials <= set(get_args(ScopedCredential)):
            raise ValueError(f"the credentials of a route are a frozenset of {list(get_args(ScopedCredential))}")
        if self.access == "public" and (self.credentials or self.scenario_header):
            raise ValueError(f"the public route {self.path} needs no credential and reads no scenario")
        names = self.parameter_names()
        checks = (
            ({"page_key", "signed_download"}, self.method == "GET", "a GET route"),
            ({"evaluation_token", "src_round_token"}, self.method == "POST", "a POST route"),
            ({"evaluation_token", "round_token", "src_round_token"}, "scenario" in names, "a {scenario} route"),
            ({"page_key"}, self.scenario_header, "a route that reads the scenario header"),
            ({"client_token"}, "scenario" in names or self.scenario_header, "a route that names its scenario"),
        )
        for credentials, holds, route_kind in checks:
            if self.credentials & credentials and not holds:
                raise ValueError(f"{sorted(self.credentials & credentials)} open only {route_kind}: {self.path}")
        if self.scenario_header and ("scenario" in names or self.path.startswith(NAMESPACE_PREFIX)):
            raise ValueError(f"the route {self.path} names its target in the path, not in the scenario header")

    def target(
        self, path_parameters: Mapping[str, str], headers: Mapping[str, str], query: Mapping[str, str]
    ) -> RouteTarget:
        """What a request to this route acts on.

        Input: the path parameters that the router matched, by name; the request's headers, with names in any case;
        and its query. Output:

        - ``scenario`` is the ``{scenario}`` parameter. For a ``scenario_header`` route, it is the stripped
          ``x-reef-scenario`` header; of header names that differ only in case, the last one counts, as in
          ``reef.core.http.wire.scenario_header``. A route that a page key opens reads the stripped ``scenario``
          query parameter when the header is absent. An empty value gives None.
        - ``owner`` is the ``{owner}`` parameter of a namespace route (``/reef/namespaces/{owner}``), else None.
          The ``{owner}`` of another route, such as the state of a round, names no namespace.

        A route without these values targets the deployment: both are None. The target does not include a scenario
        that the request body names, such as the destination of ``data.post_collection_scenarios``. ``KeyError``
        when ``path_parameters`` lacks a parameter that the target reads.
        """
        names = self.parameter_names()
        owner = path_parameters["owner"] if self.path.startswith(NAMESPACE_PREFIX) else None
        if "scenario" in names:
            scenario: str | None = path_parameters["scenario"]
        elif self.scenario_header:
            normalized = {decode_header_value(name).lower(): value for name, value in headers.items()}
            if SCENARIO_HEADER in normalized:
                scenario = decode_header_value(normalized[SCENARIO_HEADER]).strip()
            elif "page_key" in self.credentials:
                scenario = query.get("scenario", "").strip()
            else:
                scenario = None
        else:
            scenario = None
        return RouteTarget(scenario or None, owner or None)


def check_routes(routes: Iterable[Route]) -> None:
    """Reject repeated methods on the same path, including renamed parameters."""
    seen: set[tuple[str, str]] = set()
    for route in routes:
        for path in route.paths():
            key = route.method, re.sub(r"\{\w+\}", "{}", path)
            if key in seen:
                raise ValueError(f"duplicate route {route.method} {route.path}")
            seen.add(key)
