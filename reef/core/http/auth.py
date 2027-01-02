"""Shared HTTP authentication, and the scoped credentials of clients, pages, downloads, evaluations and rounds."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, get_args
from urllib.parse import urlencode

from aiohttp import web
from aiohttp.typedefs import Handler

from reef.core.errors import RequestStatusError
from reef.core.http.errors import model_route, translate_error, translate_model_error
from reef.core.http.public import ROUTES
from reef.core.http.routes import PublicRoute, RouteTarget, ScopedCredential, routes_pattern
from reef.core.http.wire import CLIENT_RECORDS_CUT_HEADER, ROLLOUT_HEADER, SCENARIO_HEADER, decode_header_value
from reef.protocol.base import canonical_json

#: The most seconds that a signed download URL stays valid.
MAX_DOWNLOAD_URL_SECONDS = 24 * 3600


def normalize_tokens(tokens: str | Iterable[str] | None) -> frozenset[str]:
    """Coerce a configured token value into the set of accepted Bearer tokens.

    Accepts one token, an iterable of tokens, or ``None``. Empty strings are
    dropped, so an unset ``${REEF_TOKEN}`` never becomes a valid credential. An
    empty result disables authentication.
    """

    if tokens is None:
        return frozenset()
    if isinstance(tokens, str):
        tokens = (tokens,)
    normalized = set()
    for token in tokens:
        if not isinstance(token, str):
            raise TypeError(f"reef tokens must be strings, got {type(token).__name__}")
        if token:
            normalized.add(token)
    return frozenset(normalized)


def token_digest(token: str) -> bytes:
    """The SHA-256 digest of a UTF-8 token, used for constant-time credential comparisons."""
    return hashlib.sha256(token.encode("utf-8")).digest()


def credential_digest(credential: str) -> bytes | None:
    """The digest of an incoming request credential, or ``None`` when it is not valid UTF-8."""
    try:
        return token_digest(credential)
    except UnicodeEncodeError:
        return None


#: What a page key's HMAC covers before the scenario name, so the key is good for nothing but a page link.
PAGE_KEY_CONTEXT = b"reef-page\n"

#: Where the middleware keeps the digest of the service token a request presented, for ``page_query``.
TOKEN_DIGEST = web.RequestKey("reef_token_digest", bytes)

#: Where the middleware keeps the digest of the first sorted configured service token, for ``page_query`` and
#: ``signed_download_url`` when a custom ``RequestAuthorizer`` gives a request an admin ``Caller``.
SIGNING_DIGEST = web.RequestKey("reef_signing_digest", bytes)

#: Where the middleware keeps whether authentication is enabled (service tokens or a custom ``RequestAuthorizer``).
AUTH_ENABLED = web.RequestKey("reef_auth_enabled", bool)

#: Where ``service_application`` records whether authentication is enabled so middleware running before
#: ``authenticate`` (such as browser and Host header checks) can tell without inspecting request state.
APP_AUTH_ENABLED = web.AppKey("reef_app_auth_enabled", bool)

#: Set by the middleware before calling an explicit authorizer when deployment service tokens are configured,
#: so ``BearerTokenAuthorizer`` and its subclasses do not treat their own bearer tokens as scoped signing roots.
DEPLOYMENT_SCOPED_ROOT = web.RequestKey("reef_deployment_scoped_root", bool)


@dataclass(frozen=True)
class Caller:
    """The identity and privilege level that request authorization assigns to one HTTP request.

    Values: ``principal`` is a string with at least one non-whitespace character identifying who sent the request
    (for example ``"service"``, ``"evaluation"``, ``"page"``, ``"download"``, ``"anonymous"``, or
    ``"round:<scenario>:<run_id>"``). ``admin`` is a bool that is True when the caller holds deployment-wide admin
    authority, equivalent to presenting a service token.

    Purpose: ``RequestAuthorizer.authorize`` returns one for each accepted request. The authentication middleware
    stores it under ``CALLER`` and mirrors ``admin`` under ``SERVICE_CREDENTIAL``. Handlers read it with
    ``authorized_caller`` or ``holds_service_token``.
    """

    principal: str
    admin: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.principal, str) or not self.principal.strip():
            raise ValueError("caller principal must be a non-empty string")
        if not isinstance(self.admin, bool):
            raise ValueError("caller admin must be a bool")


#: Where the middleware keeps the ``Caller`` returned for an authorized request (``authorized_caller``).
CALLER = web.RequestKey("reef_caller", Caller)

#: Where the middleware keeps whether a request holds the service's credential: it presented a service token, or
#: the service has no tokens. ``holds_service_token`` reads it.
SERVICE_CREDENTIAL = web.RequestKey("reef_service_credential", bool)

#: Where the middleware keeps whether a request was authorized by a signed download URL query signature.
#: ``holds_download_signature`` reads it.
SIGNED_DOWNLOAD_REQUEST = web.RequestKey("reef_signed_download", bool)


def authorized_caller(request: web.Request) -> Caller | None:
    """The ``Caller`` stored on ``request`` by the authentication middleware, or None when none was stored."""
    return request.get(CALLER)


def holds_service_token(request: web.Request) -> bool:
    """Whether ``request`` holds an admin credential (a service token, an admin ``Caller``, or a service without
    tokens).

    A service token is the admin credential of a deployment. Each other credential (an evaluation token, a page key,
    a download signature, a round token, or a non-admin ``Caller``) opens only its own routes, and a route that
    changes what the control process runs, such as the start of a recipe run, refuses a request without admin access.
    """
    caller = request.get(CALLER)
    if caller is not None:
        return caller.admin
    return request.get(SERVICE_CREDENTIAL, False)


def holds_download_signature(request: web.Request) -> bool:
    """Whether ``request`` was authorized by a valid signed download URL query signature."""
    return bool(request.get(SIGNED_DOWNLOAD_REQUEST, False))


def page_key_for_digest(digest: bytes, scenario: str) -> str:
    """The page key of ``scenario`` for the token whose sha256 is ``digest``, as hex.

    A request's page and a step's page are links a person opens in a browser,
    which sends no Authorization header, so the link carries a credential in
    its query; the token there would reach the model of the session that
    prints the link and the provider behind it. The page key is an HMAC of the
    scenario keyed by the token's digest (the service keeps only digests): it
    opens those two pages of that one scenario, and the token cannot be read
    back from it. Only the service derives it, inside the page paths its
    responses carry (``page_query``); clients never see it apart from a link."""
    return hmac.new(digest, PAGE_KEY_CONTEXT + scenario.encode("utf-8"), hashlib.sha256).hexdigest()


def page_query(request: web.Request, scenario: str) -> str:
    """The query a harness page link carries for ``scenario``: the scenario and, when ``request`` presented a service
    token, or a custom authorizer gave it an admin ``Caller`` with service tokens configured (``SIGNING_DIGEST``),
    that scenario's page key, so a browser opens the page without the headers."""
    digest = request.get(TOKEN_DIGEST)
    if digest is None:
        digest = request.get(SIGNING_DIGEST)
    key = {} if digest is None else {"key": page_key_for_digest(digest, scenario)}
    return urlencode({"scenario": scenario, **key})


#: What a download signature's HMAC covers before the path, so a signature is good for nothing but one download.
DOWNLOAD_SIGNATURE_CONTEXT = b"reef-download\n"

#: The canonical paths of the routes of an app that a signed URL opens (``add_signed_download``).
SIGNED_DOWNLOADS = web.AppKey("signed_downloads", set[str])

# These handlers authenticate deployment-scoped queue credentials themselves.
# Match the registered route, never a request path or a header supplied by a caller.
QUEUE_ROUTES = web.AppKey("queue_routes", set[web.AbstractRoute])

#: Declared public routes registered on an app via ``add_public_route``, keyed by aiohttp resource and HTTP method.
#: A GET route registered with ``head=True`` is also stored under ``"HEAD"``.
REGISTERED_ROUTES = web.AppKey("registered_public_routes", dict[web.AbstractResource, dict[str, PublicRoute]])


def add_signed_download(app: web.Application, path: str, handler: Handler, *, head: bool = True) -> web.AbstractRoute:
    """Add the GET route ``path`` to ``app`` as a download that a signed URL opens (``signed_download_url``), as
    well as a request with a token, and return its route. The route also answers HEAD unless ``head`` is False."""
    route = app.router.add_get(path, handler, allow_head=head)
    if SIGNED_DOWNLOADS not in app:
        app[SIGNED_DOWNLOADS] = set()
    app[SIGNED_DOWNLOADS].add(route.resource.canonical if route.resource is not None else path)
    return route


def is_signed_download(request: web.Request) -> bool:
    """Whether ``request`` matched a route that ``add_signed_download`` added."""
    resource = request.match_info.route.resource
    return resource is not None and resource.canonical in request.app.get(SIGNED_DOWNLOADS, set())


#: The query parameters of a download that its signature covers: what the download reads, and the ``digest`` that it
#: must have.
DOWNLOAD_PARAMETERS = ("path", "component", "digest")


def download_signature(digest: bytes, raw_path: str, parameters: Mapping[str, str], expires_at: int) -> str:
    """The signature of a download of ``raw_path`` with the query ``parameters`` (``DOWNLOAD_PARAMETERS``) until
    ``expires_at``, keyed by the digest of an accepted token, as hex. It opens that one download until then, and the
    token cannot be read back from it."""
    query = urlencode(sorted((name, parameters[name]) for name in DOWNLOAD_PARAMETERS if parameters.get(name)))
    message = f"{raw_path}\n{query}\n{expires_at}".encode()
    return hmac.new(digest, DOWNLOAD_SIGNATURE_CONTEXT + message, hashlib.sha256).hexdigest()


def signed_download_url(request: web.Request, expires_in_seconds: int) -> tuple[str, int]:
    """The signed URL of the download that ``request`` asks for, and when it expires, for a request that
    presented a service token or was authorized with service tokens configured. A service without authentication
    needs no signature, so its URL carries none.

    The URL is the request's raw path with its ``DOWNLOAD_PARAMETERS``, ``expires`` and ``signature``. Raise
    ``ValueError`` for an ``expires_in_seconds`` outside 1 to ``MAX_DOWNLOAD_URL_SECONDS``. Raise
    ``RequestStatusError`` with status 403 and code ``forbidden`` when authentication is enabled and the caller is not
    an admin, such as a signed download credential that tries to issue another download URL. Raise ``NotImplementedError`` when authentication is enabled without configured service
    tokens, so Reef cannot sign the URL.
    """
    if not 1 <= expires_in_seconds <= MAX_DOWNLOAD_URL_SECONDS:
        raise ValueError(f"expires_in must be 1 to {MAX_DOWNLOAD_URL_SECONDS} seconds")
    expires_at = int(time.time()) + expires_in_seconds
    raw_path = request.rel_url.raw_path
    parameters = {name: request.query[name] for name in DOWNLOAD_PARAMETERS if request.query.get(name)}
    query = dict(parameters)
    digest = request.get(TOKEN_DIGEST)
    if digest is None:
        digest = request.get(SIGNING_DIGEST)
    if digest is None and request.get(AUTH_ENABLED, False):
        caller = request.get(CALLER)
        if caller is not None and not caller.admin:
            raise RequestStatusError("only an admin caller can issue download URLs", code="forbidden", status=403)
        raise NotImplementedError("signed download URLs require service tokens when custom authorization is enabled")
    if digest is not None:
        query.update(expires=str(expires_at), signature=download_signature(digest, raw_path, parameters, expires_at))
    return (f"{raw_path}?{urlencode(query)}" if query else raw_path), expires_at


#: What an evaluation token's HMAC covers, so the token is good for the evaluation routes alone.
EVALUATION_TOKEN_CONTEXT = b"reef-evaluation\n"


def evaluation_token_for(tokens: str | Iterable[str] | None) -> str | None:
    """The deployment's evaluation token: an HMAC of a fixed context keyed by the digest of the first of the sorted
    service ``tokens``, as hex; None without tokens.

    Every process of a deployment reads the same tokens, so each one derives the same evaluation token: a recipe's
    evaluation calls work on whichever service answers them, and the service token cannot be read back from it.
    """
    accepted = sorted(normalize_tokens(tokens))
    if not accepted:
        return None
    return hmac.new(token_digest(accepted[0]), EVALUATION_TOKEN_CONTEXT, hashlib.sha256).hexdigest()


def signed_claims(prefix: str, context: bytes, claims: bytes, service_token: str) -> str:
    """The token ``<prefix><claims>.<signature>``: the base64url ``claims``, and an HMAC of ``context`` and them keyed
    by the digest of ``service_token``, as hex. ``read_signed_claims`` reads it back."""
    signature = hmac.new(token_digest(service_token), context + claims, hashlib.sha256).hexdigest()
    return f"{prefix}{base64.urlsafe_b64encode(claims).decode().rstrip('=')}.{signature}"


def read_signed_claims(prefix: str, context: bytes, credential: str, accepted: tuple[bytes, ...]) -> bytes | None:
    """The claims of a ``signed_claims`` token, or None when ``credential`` is no such token of ``prefix`` and
    ``context`` for one of the ``accepted`` digests. It raises nothing."""
    if not credential.startswith(prefix):
        return None
    encoded, separator, signature = credential.removeprefix(prefix).partition(".")
    if not separator:
        return None
    try:
        claims = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    except (binascii.Error, ValueError):
        return None
    try:
        presented_signature = signature.encode("utf-8")
    except UnicodeEncodeError:
        return None
    expected_signatures = (
        hmac.new(digest, context + claims, hashlib.sha256).hexdigest().encode("utf-8") for digest in accepted
    )
    return claims if constant_time_match(presented_signature, expected_signatures) else None


#: What a round token's HMAC covers before its claims, so the token is good only for what ``round_token_opens`` allows.
ROUND_TOKEN_CONTEXT = b"reef-recipe-round\n"
#: How each round token starts. Reef makes no other credential that starts so.
ROUND_TOKEN_PREFIX = "reef-round."
RoundPhase = Literal["src", "tests"]


@dataclass(frozen=True)
class RoundCredential:
    """What a round token claims: the script of one attempt of one round of a recipe run of a scenario (RFC #2370).

    Values: ``scenario`` is a non-empty scenario name. ``run_id`` is the non-empty ID of the recipe run, without
    ``/``: a token of one run opens nothing of another. ``round`` is an integer from 0 and ``attempt`` an integer
    from 1. ``phase`` is ``src`` or ``tests``: the script that holds the token. ``expires_at`` is a positive Unix
    time in whole seconds, after which the token opens nothing. Purpose: control makes one for each script of a
    round (``round_token_for``); the authentication middleware reads it back from a valid token, and the round
    routes and the model routes of ``src`` read it (``round_credential``) to decide what the script may do.
    """

    scenario: str
    run_id: str
    round: int
    attempt: int
    phase: RoundPhase
    expires_at: int

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("a round credential names a scenario")
        if not isinstance(self.run_id, str) or not self.run_id or "/" in self.run_id:
            raise ValueError("a round credential names a recipe run, without '/'")
        for name, value, minimum in (
            ("round", self.round, 0),
            ("attempt", self.attempt, 1),
            ("expires_at", self.expires_at, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"the {name} of a round credential is an integer from {minimum}")
        if self.phase not in get_args(RoundPhase):
            raise ValueError(f"the phase of a round credential is one of {list(get_args(RoundPhase))}")

    def claims(self) -> bytes:
        """The canonical JSON of the six values, in order: what the token carries and its HMAC covers."""
        values = [self.scenario, self.run_id, self.round, self.attempt, self.phase, self.expires_at]
        return canonical_json(values).encode()


def round_token_for(tokens: str | Iterable[str] | None, credential: RoundCredential) -> str | None:
    """The round token of ``credential``, or None without service ``tokens``.

    The token is ``reef-round.<claims>.<signature>``: the base64url claims (``RoundCredential.claims``) and an HMAC
    of them keyed by the digest of the first of the sorted service tokens, as hex. Every process of a deployment
    reads the same tokens, so each one can check the token without storing it, and the service token cannot be read
    back from it.
    """
    accepted = sorted(normalize_tokens(tokens))
    if not accepted:
        return None
    return signed_claims(ROUND_TOKEN_PREFIX, ROUND_TOKEN_CONTEXT, credential.claims(), accepted[0])


#: Where the middleware keeps the credential of a request that presented a valid round token (``round_credential``).
ROUND_CREDENTIAL = web.RequestKey("reef_round_credential", RoundCredential)


def round_credential(request: web.Request) -> RoundCredential | None:
    """The credential of the round token that ``request`` presented, or None when it presented no round token."""
    return request.get(ROUND_CREDENTIAL)


def routes_opened_by(credential: ScopedCredential) -> re.Pattern[str]:
    """The anchored regular expression of the raw paths of the public routes (``reef.core.http.public.ROUTES``) that
    ``credential`` opens (``PublicRoute.credentials``). Each route's method is checked apart from it."""
    return routes_pattern(route for route in ROUTES.values() if credential in route.credentials)


#: What a client token's HMAC covers before its claims, so the token is good only for what ``client_refusal`` allows.
CLIENT_TOKEN_CONTEXT = b"reef-client\n"
CLIENT_TOKEN_PREFIX = "reef-client."


@dataclass(frozen=True)
class ClientCredential:
    """What a client token claims: a client of one scenario, until a time (RFC #2797).

    Values: ``scenario`` is a non-empty scenario name without spaces around it. ``expires_at`` is a positive Unix time
    in whole seconds, after which the token opens nothing. Purpose: ``reef token create`` makes one
    (``client_token_for``); the authentication middleware reads it back from a valid token, and a route that would
    create a missing scenario reads it (``client_credential``) to refuse that.
    """

    scenario: str
    expires_at: int

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, str) or not self.scenario or self.scenario != self.scenario.strip():
            raise ValueError("a client credential names a scenario, without spaces around the name")
        if isinstance(self.expires_at, bool) or not isinstance(self.expires_at, int) or self.expires_at < 1:
            raise ValueError("the expires_at of a client credential is an integer from 1")

    def claims(self) -> bytes:
        """The canonical JSON of the two values, in order: what the token carries and its HMAC covers."""
        return canonical_json([self.scenario, self.expires_at]).encode()


def client_token_for(service_token: str, credential: ClientCredential) -> str:
    """The client token of ``credential``, signed with ``service_token``: ``reef-client.<claims>.<signature>``.

    Every service that accepts ``service_token`` can check the token without storing it, and the service token cannot
    be read back from it. The token ends when it expires, or when the services no longer accept ``service_token``.
    Raise ``ValueError`` for an empty ``service_token``.
    """
    if not service_token:
        raise ValueError("a client token needs a service token that signs it")
    return signed_claims(CLIENT_TOKEN_PREFIX, CLIENT_TOKEN_CONTEXT, credential.claims(), service_token)


#: Where the middleware keeps the credential of a request that a client token opened (``client_credential``).
CLIENT_CREDENTIAL = web.RequestKey("reef_client_credential", ClientCredential)


def client_credential(request: web.Request) -> ClientCredential | None:
    """The credential of the client token that ``request`` presented, or None when it presented no client token."""
    return request.get(CLIENT_CREDENTIAL)


#: The method and the canonical path of each public route that a client token opens.
CLIENT_ROUTES = frozenset(
    (route.method, route.canonical()) for route in ROUTES.values() if "client_token" in route.credentials
)

#: The harness pages a person opens by a link: the only routes that read a credential from the query string.
PAGE_ROUTES = routes_opened_by("page_key")

#: The routes a recipe's own evaluation calls reach, matched on the raw path so an escaped scenario name stays one
#: segment: the only routes an evaluation token opens.
EVALUATION_ROUTES = routes_opened_by("evaluation_token")

#: The routes of the scripts of a recipe's rounds, matched on the raw path: a round token opens them for the scenario
#: that the router reads from the path.
ROUND_ROUTES = routes_opened_by("round_token")

#: The unrecorded calls to the model that a scenario serves, and those to a model that ``inference.models`` names,
#: matched on the raw path: the only other routes that a round token opens, for ``src`` alone. The evaluation routes
#: that name an artifact or a component stay closed.
ROUND_MODEL_ROUTES = routes_opened_by("src_round_token")

#: The routes that need no credential: probes, such as the bundled configs' ready checks and orchestrators, call them.
PUBLIC_PATHS = frozenset(route.path for route in ROUTES.values() if route.access == "public")


def constant_time_match(presented: bytes, expected_values: Iterable[bytes]) -> bool:
    """Whether ``presented`` equals one of ``expected_values``.

    Input: the presented bytes and the expected values, one for each accepted digest. Output: True when one value
    equals ``presented``. The function compares every value in constant time and never stops early, so the response
    time leaks nothing about which value matched or how much of it. It raises nothing.
    """
    matched = False
    for expected in expected_values:
        matched |= secrets.compare_digest(presented, expected)
    return matched


def presented_credential(request: web.Request) -> str | None:
    """The credential that ``request`` presents in its headers, or None.

    Input: a request. Output: the credential of the ``Authorization`` header when the header is present. The header
    must have the scheme ``Bearer`` (in any case) and a non-empty credential, else the output is None. A request with
    no ``Authorization`` header gives its non-empty ``x-api-key`` instead, the header that the Anthropic dialect's
    clients send, or None. It raises nothing.
    """
    authorization = request.headers.get("Authorization")
    if isinstance(authorization, str):
        # The auth-scheme is case-insensitive per RFC 9110 §11.1; only the
        # credential itself stays case-sensitive.
        scheme, separator, credential = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not credential:
            return None
        return credential
    api_key = request.headers.get("x-api-key")
    if isinstance(api_key, str) and api_key:
        # A client speaking the Anthropic dialect (an evaluation rollout, a
        # method's model call bound to this service) presents its key in this header.
        return api_key
    return None


def page_key_opens(request: web.Request, accepted: tuple[bytes, ...]) -> bool:
    """Whether ``request`` is a page GET that a valid page key in its query opens.

    Input: a request and the digests of the accepted service tokens. Output: True only for a GET of a
    ``PAGE_ROUTES`` path with no ``Authorization`` header whose ``?key=`` is the page key (``page_key_for_digest``)
    of the query's non-empty ``scenario`` for one accepted digest. An ``x-reef-scenario`` header that names another
    scenario gives False. It raises nothing.
    """
    if (
        "Authorization" in request.headers
        or request.method != "GET"
        or not PAGE_ROUTES.match(request.rel_url.raw_path)
    ):
        return False
    key = request.query.get("key") or ""
    scenario = request.query.get("scenario", "").strip()
    if not key or not scenario:
        return False
    # The page renders the header's scenario when present; refuse if any x-reef-scenario header names another
    # scenario, so repeated headers cannot bypass the page key's scenario check.
    if any(
        decode_header_value(value).strip() != scenario
        for key, value in request.headers.items()
        if key.lower() == "x-reef-scenario"
    ):
        return False
    expected_keys = (page_key_for_digest(digest, scenario).encode("utf-8") for digest in accepted)
    return constant_time_match(key.encode("utf-8"), expected_keys)


def download_signature_opens(request: web.Request, accepted: tuple[bytes, ...]) -> bool:
    """Whether ``request`` is a download GET that a valid, unexpired signature in its query opens.

    Input: a request and the digests of the accepted service tokens. Output: True only for a GET of a route that
    ``add_signed_download`` added, with no ``Authorization`` header, an integer ``expires`` that is not in the past,
    and a ``signature`` that is the ``download_signature`` of the raw path, the query and ``expires`` for one
    accepted digest. A missing or non-integer ``expires`` gives False. It raises nothing.
    """
    if "Authorization" in request.headers or request.method != "GET" or not is_signed_download(request):
        return False
    signature = request.query.get("signature") or ""
    try:
        expires_at = int(request.query.get("expires", ""))
    except ValueError:
        return False
    if not signature or expires_at < time.time():
        return False
    raw_path = request.rel_url.raw_path
    expected_signatures = (
        download_signature(digest, raw_path, request.query, expires_at).encode("utf-8") for digest in accepted
    )
    return constant_time_match(signature.encode("utf-8"), expected_signatures)


def round_token_opens(request: web.Request, credential: str, accepted: tuple[bytes, ...]) -> bool:
    """Whether ``credential`` is a valid, unexpired round token that opens the route of ``request``.

    Input: a request, the credential it presented, and the digests of the accepted service tokens. Output: True only
    when all of these hold:

    - The raw path is a ``ROUND_ROUTES`` path, or the request is a POST of a ``ROUND_MODEL_ROUTES`` path with a token
      of ``src``.
    - ``credential`` is a ``round_token_for`` token whose signature matches one accepted digest.
    - The token has not expired.
    - Its scenario is the scenario that the router read from the path.

    On True, the function stores the token's claims in the request under ``ROUND_CREDENTIAL``. The token does not say
    whether its round is open: the handler checks that with the claims. A token that is not valid base64url gives
    False. The function raises nothing for a token that Reef did not sign.
    """
    raw_path = request.rel_url.raw_path
    calls_model = request.method == "POST" and ROUND_MODEL_ROUTES.match(raw_path) is not None
    if not calls_model and ROUND_ROUTES.match(raw_path) is None:
        return False
    claims = read_signed_claims(ROUND_TOKEN_PREFIX, ROUND_TOKEN_CONTEXT, credential, accepted)
    if claims is None:
        return False
    # The signature holds, so Reef made the claims: they parse.
    round_token = RoundCredential(*json.loads(claims))
    # The router's scenario, not a decoding of the raw path: the two differ for an invalid escape such as %FF.
    if round_token.expires_at < time.time() or round_token.scenario != request.match_info.get("scenario"):
        return False
    if calls_model and round_token.phase != "src":
        return False
    request[ROUND_CREDENTIAL] = round_token
    return True


class RequestAuthorizer(ABC):
    """Authorizes incoming HTTP requests for the authentication middleware.

    Values: subclasses carry whatever credential material or verifier state they need. Purpose:
    ``create_authentication_middleware`` calls ``authorize`` for each non-public, non-queue request that does not
    present a Reef scoped credential, and stores the returned ``Caller`` under ``CALLER``. Deployments supply a
    custom subclass to enforce per-user or external authorization in place of the default ``BearerTokenAuthorizer``.

    When service ``tokens`` are configured alongside a custom authorizer, Reef still verifies its own HMAC-signed
    scoped credentials (``reef-round.*`` round tokens, ``reef-client.*`` client tokens, evaluation tokens, page keys,
    and signed downloads) before delegating external caller requests to ``authorize``, and signs page links and
    download URLs with those tokens for an admin ``Caller`` alone. Any ``reef-round.*`` or ``reef-client.*``
    credential that fails verification is rejected with 401 (or 403 for a valid client token outside its scope)
    without calling ``authorize``.
    """

    @abstractmethod
    async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
        """Authorize ``request`` for ``route`` acting on ``target`` and return its ``Caller``.

        Raise ``RequestStatusError`` (401, 403, or 503) to refuse the request.
        ``route`` is None for routes added by an embedding application outside ``reef.core.http.public.ROUTES``,
        in which case ``target`` is ``RouteTarget(None, None)``.
        """


def client_refusal(request: web.Request, credential: ClientCredential) -> str | None:
    """Why the valid client token of ``credential`` does not open ``request``, or None when it does.

    The token opens a request when all of these hold:

    - Its route is one of ``CLIENT_ROUTES``.
    - It names the token's scenario: in the path that the router matched, or, without one there, in exactly one
      ``x-reef-scenario`` header. A header beside the path names the same scenario.
    - It asks for no call without a record (``x-reef-rollout``, ``x-reef-client-records-cut``).
    """
    resource = request.match_info.route.resource
    path = "" if resource is None else resource.canonical
    method = "GET" if request.method == "HEAD" else request.method
    if (method, path) not in CLIENT_ROUTES:
        return f"a client token does not open {request.method} {request.path}"
    named = [decode_header_value(name).strip() for name in request.headers.getall(SCENARIO_HEADER, ())]
    if len(named) > 1:
        return f"a client token takes one {SCENARIO_HEADER} header"
    if "scenario" in request.match_info:
        named.append(request.match_info["scenario"])
    if not named:
        return f"a client token needs the {SCENARIO_HEADER} header on this route"
    if any(name != credential.scenario for name in named):
        return f"the client token is for the scenario {credential.scenario!r} only"
    for header in (ROLLOUT_HEADER, CLIENT_RECORDS_CUT_HEADER):
        if any(value.strip().lower() in ("1", "true") for value in request.headers.getall(header, ())):
            return f"a client token does not take the header {header}: Reef records each of its calls"
    return None


def client_token_caller(request: web.Request, credential: str, accepted: tuple[bytes, ...]) -> Caller | None:
    """The ``Caller`` of a valid client token that opens ``request``, or None when ``credential`` is no client token
    that one of the ``accepted`` digests signed.

    For a client token that opens the request, the function stores its claims under ``CLIENT_CREDENTIAL`` and returns
    a non-admin ``Caller`` named ``client:<scenario>``. It raises ``RequestStatusError`` with status 401 and code
    ``unauthenticated`` for an expired client token, and with status 403 and code ``forbidden`` and the reason of
    ``client_refusal`` for a valid one that does not open the request.
    """
    claims = read_signed_claims(CLIENT_TOKEN_PREFIX, CLIENT_TOKEN_CONTEXT, credential, accepted)
    if claims is None:
        return None
    # The signature holds, so a holder of the service token made the claims: they parse.
    client = ClientCredential(*json.loads(claims))
    if client.expires_at < time.time():
        raise RequestStatusError("the client token expired", code="unauthenticated", status=401)
    reason = client_refusal(request, client)
    if reason is not None:
        raise RequestStatusError(reason, code="forbidden", status=403)
    request[CLIENT_CREDENTIAL] = client
    return Caller(principal=f"client:{client.scenario}", admin=False)


def scoped_credential_caller(
    request: web.Request, accepted: tuple[bytes, ...], evaluation_accepted: tuple[bytes, ...]
) -> Caller | None:
    """Return the ``Caller`` for a Reef HMAC-signed scoped credential on ``request``, else None.

    Input: a request, the SHA-256 digests of the configured service tokens, and the SHA-256 digests of the
    configured evaluation tokens. Output: a non-admin ``Caller`` for a valid round token (setting
    ``ROUND_CREDENTIAL``), page key, download signature, evaluation token on a POST of an ``EVALUATION_ROUTES``
    path, or client token that opens the request (``client_token_caller``, setting ``CLIENT_CREDENTIAL``); else
    None. A header credential whose digest is in ``accepted`` is a service token, never a scoped credential, whatever
    its prefix, also when ``evaluation_accepted`` holds it. When another presented header credential starts with ``ROUND_TOKEN_PREFIX`` and does not open the
    route with ``accepted``, raises ``RequestStatusError`` with status 401 and code ``unauthenticated`` so a custom authorizer
    can never bypass round token checks. When the presented header credential starts with ``CLIENT_TOKEN_PREFIX``,
    raises 401 when invalid or expired and 403 with code ``forbidden`` when ``client_refusal`` rejects the request,
    so a custom authorizer can never bypass or widen a client token either.
    """
    presented = presented_credential(request)
    presented_digest = credential_digest(presented) if presented is not None and accepted else None
    # A configured service token is no scoped credential, whatever its prefix: the authorizer judges it.
    signed = None if presented_digest is not None and constant_time_match(presented_digest, accepted) else presented
    if (
        signed is not None
        and accepted
        and evaluation_accepted
        and request.method == "POST"
        and EVALUATION_ROUTES.match(request.rel_url.raw_path) is not None
        and (signed_digest := credential_digest(signed)) is not None
        and constant_time_match(signed_digest, evaluation_accepted)
    ):
        return Caller(principal="evaluation", admin=False)
    if signed is not None and signed.startswith(ROUND_TOKEN_PREFIX):
        if accepted and round_token_opens(request, signed, accepted):
            round_cred = request[ROUND_CREDENTIAL]
            return Caller(principal=f"round:{round_cred.scenario}:{round_cred.run_id}", admin=False)
        raise RequestStatusError("invalid service token", code="unauthenticated", status=401)
    if signed is not None and signed.startswith(CLIENT_TOKEN_PREFIX):
        client_caller = client_token_caller(request, signed, accepted) if accepted else None
        if client_caller is None:
            raise RequestStatusError("invalid service token", code="unauthenticated", status=401)
        return client_caller
    if not accepted:
        return None
    if page_key_opens(request, accepted):
        return Caller(principal="page", admin=False)
    if download_signature_opens(request, accepted):
        request[SIGNED_DOWNLOAD_REQUEST] = True
        return Caller(principal="download", admin=False)
    return None


def request_authorized(
    request: web.Request, accepted: tuple[bytes, ...], evaluation_accepted: tuple[bytes, ...]
) -> Caller | None:
    """Return the ``Caller`` for ``request`` when a credential opens its route, else None.

    Input: a request, the digests of the accepted service tokens and the digests of the evaluation tokens. Output:
    a ``Caller`` when a page key or a download signature in the query opens the request, or when the header
    credential (``presented_credential``) is a service token, an evaluation token on a POST of an
    ``EVALUATION_ROUTES`` path, a round token that ``round_token_opens`` accepts, or a client token that
    ``client_refusal`` accepts; else None. For a service token, the function stores the token's digest in the request
    under ``TOKEN_DIGEST``. For a round token, it stores the claims under ``ROUND_CREDENTIAL``. For a client token,
    it stores the claims under ``CLIENT_CREDENTIAL``. For a download signature, it sets ``SIGNED_DOWNLOAD_REQUEST``.
    Raises ``RequestStatusError`` with status 401 when a ``ROUND_TOKEN_PREFIX`` credential fails verification or a
    ``CLIENT_TOKEN_PREFIX`` credential is invalid or expired, and status 403 when a valid client token is refused by
    ``client_refusal``.
    """
    credential = presented_credential(request)
    if credential is not None and accepted:
        presented = credential_digest(credential)
        if presented is not None and constant_time_match(presented, accepted):
            if page_key_opens(request, accepted):
                return Caller(principal="page", admin=False)
            if download_signature_opens(request, accepted):
                request[SIGNED_DOWNLOAD_REQUEST] = True
                return Caller(principal="download", admin=False)
            # A service token, not an evaluation one: the routes that hand out page links derive their key from it.
            request[TOKEN_DIGEST] = presented
            return Caller(principal="service", admin=True)
    return scoped_credential_caller(request, accepted, evaluation_accepted)


class BearerTokenAuthorizer(RequestAuthorizer):
    """Authorize requests against service tokens, evaluation tokens, round tokens, client tokens, page keys, and
    signed downloads.

    Values: ``accepted`` is a tuple of SHA-256 digests of the accepted service tokens, in the order of the sorted
    tokens. ``evaluation_accepted`` is a tuple of SHA-256 digests of the accepted evaluation tokens. No plaintext
    token is stored. When ``accepted`` is empty, every request is authorized as
    ``Caller(principal="service", admin=True)`` and ``evaluation_accepted`` has no effect, except under
    ``DEPLOYMENT_SCOPED_ROOT``: there the deployment has service tokens, and no raw bearer token opens a request.

    Never pass restricted end-user credentials to ``BearerTokenAuthorizer(tokens)``: its ``tokens`` are
    service-token signing roots. Authenticate user credentials in a custom ``RequestAuthorizer`` subclass instead.
    When deployment ``tokens`` are configured alongside ``BearerTokenAuthorizer`` or a subclass, those deployment
    tokens are the sole signing root for Reef's scoped credentials (``reef-round.*``, ``reef-client.*``, evaluation
    tokens, page keys, and signed downloads). Subclass bearer tokens outside ``tokens`` are never signing roots.

    Purpose: the default ``RequestAuthorizer`` used by ``create_authentication_middleware`` when a caller supplies no
    custom authorizer.
    """

    def __init__(
        self,
        tokens: str | Iterable[str] | None = None,
        *,
        evaluation_tokens: str | Iterable[str] | None = None,
    ) -> None:
        # Compare digests in constant time so the response time leaks nothing
        # about how much of a token matched, and keep no plaintext tokens around.
        # Sorted by token, so the first digest is the one the middleware signs links with.
        self.accepted = tuple(token_digest(token) for token in sorted(normalize_tokens(tokens)))
        self.evaluation_accepted = tuple(token_digest(token) for token in normalize_tokens(evaluation_tokens))

    async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
        """Authorize ``request`` using the configured token digests and return the matching ``Caller``.

        Raises ``RequestStatusError`` with status 401 and code ``unauthenticated`` when no credential opens the
        request or a round or client token is invalid or expired, and status 403 with code ``forbidden`` when a valid
        client token is refused by ``client_refusal``. ``route`` and ``target`` are accepted to satisfy
        ``RequestAuthorizer``; this authorizer checks each scoped credential directly against the request unless
        deployment service tokens are already the sole signing root (``DEPLOYMENT_SCOPED_ROOT``).
        """
        if request.get(DEPLOYMENT_SCOPED_ROOT, False):
            # Deployment tokens are the sole signing root; match only raw bearer tokens here. The deployment has
            # tokens, so an authorizer with none admits no request here instead of turning authentication off.
            credential = presented_credential(request)
            if credential is not None:
                presented = credential_digest(credential)
                if presented is not None and constant_time_match(presented, self.accepted):
                    request[TOKEN_DIGEST] = presented
                    return Caller(principal="service", admin=True)
            raise RequestStatusError("invalid service token", code="unauthenticated", status=401)
        if not self.accepted:
            return Caller(principal="service", admin=True)
        caller = request_authorized(request, self.accepted, self.evaluation_accepted)
        if caller is None:
            raise RequestStatusError("invalid service token", code="unauthenticated", status=401)
        return caller


def create_authentication_middleware(
    tokens: str | Iterable[str] | None = None,
    *,
    evaluation_tokens: str | Iterable[str] | None = None,
    authorizer: RequestAuthorizer | None = None,
):
    """Authenticate requests with ``authorizer``, or with ``BearerTokenAuthorizer`` when ``authorizer`` is None.

    The token is the service boundary: whoever presents an accepted token is
    trusted. Several tokens may be accepted at once so a caller (typically a
    gateway) can rotate its credential without downtime. Error translation lives
    in :mod:`reef.core.http.errors`. With no ``tokens`` and no ``authorizer``,
    authentication is off and ``evaluation_tokens`` change nothing.

    When deployment ``tokens`` are configured alongside any custom
    ``authorizer`` (including ``BearerTokenAuthorizer`` or a subclass), those
    deployment tokens are the sole signing root for Reef's scoped credentials
    (``reef-round.*``, ``reef-client.*``, evaluation tokens, page keys, and
    signed downloads). Subclass bearer tokens outside ``tokens`` are never
    signing roots. Never pass restricted end-user credentials to
    ``BearerTokenAuthorizer(tokens)`` because its ``tokens`` are service-token
    signing roots; authenticate user credentials in a custom
    ``RequestAuthorizer`` subclass instead.

    Raw ``Authorization: Bearer <token>`` requests for a configured token still
    fail ``authorizer.authorize`` if ``authorizer`` excludes that token; only
    Reef HMAC-signed scoped credentials pass ``scoped_credential_caller``. Reef
    signs page links and download URLs for an admin ``Caller`` alone, with the
    first digest of ``tokens`` (when ``TOKEN_DIGEST`` is unset or outside
    ``tokens``). For a non-admin ``Caller``, it removes ``TOKEN_DIGEST``, so
    the caller signs nothing.

    The middleware judges a request in this order. The first check that opens
    the request lets it through; a request that no check opens gets 401
    ``invalid service token``, or 403 when it presented a valid client token
    outside its scope:

    1. A queue route (``QUEUE_ROUTES``) skips this middleware: its handler
       authenticates the deployment's queue credentials itself.
    2. A route in ``PUBLIC_PATHS`` or declared with ``access="public"`` opens
       without calling ``authorizer.authorize``, so probes stay reachable. It
       receives ``Caller(principal="anonymous", admin=True)`` only when the
       default bearer authorizer runs with no tokens; otherwise ``admin=False``.
    3. For every other request, the middleware records ``AUTH_ENABLED`` on the
       request. When an explicit ``authorizer`` is supplied together with
       deployment ``tokens``, or when ``authorizer`` is not a
       ``BearerTokenAuthorizer``, the middleware calls
       ``scoped_credential_caller`` first using the deployment tokens and
       ``evaluation_tokens``. A valid scoped credential returns its non-admin
       ``Caller`` without calling ``authorizer.authorize`` and without setting
       ``SIGNING_DIGEST``. An invalid or expired ``reef-round.*`` token raises
       401 ``unauthenticated`` without calling ``authorizer.authorize``. An
       invalid or expired ``reef-client.*`` token raises 401, and a valid
       client token refused by ``client_refusal`` raises 403 ``forbidden``.
       When deployment ``tokens`` are configured, the middleware also sets
       ``DEPLOYMENT_SCOPED_ROOT`` so ``BearerTokenAuthorizer`` and its
       subclasses never treat their own tokens as scoped signing roots.
    4. Otherwise, it calls ``await authorizer.authorize(request, route, target)``.
       ``route`` is looked up from ``REGISTERED_ROUTES`` by resource and HTTP
       method (None for custom routes), and ``target`` comes from
       ``route.target`` (``RouteTarget(None, None)`` when ``route`` is None).
       When ``check_scoped_in_middleware`` runs, if ``caller`` is not admin or
       ``TOKEN_DIGEST`` is not in the deployment digests, the middleware
       removes ``TOKEN_DIGEST``. If deployment tokens are configured and
       ``caller.admin`` is True, it records the first deployment digest under
       ``SIGNING_DIGEST``. On the default path, it removes ``TOKEN_DIGEST`` for
       any non-admin ``Caller``. A raised ``RequestStatusError`` is translated
       with ``translate_model_error`` on model routes and ``translate_error``
       elsewhere.
    5. The returned ``Caller`` is stored under ``CALLER``, and ``caller.admin``
       is mirrored under ``SERVICE_CREDENTIAL`` (``holds_service_token``).

    With the default ``BearerTokenAuthorizer``, a header credential matching a
    service token is checked after ``Authorization``-header-precedence rules for
    page keys and download signatures (setting ``TOKEN_DIGEST``), followed by
    ``scoped_credential_caller`` (``reef-round.*`` round token via
    ``round_token_opens``, page key via ``page_key_opens``, download signature
    via ``download_signature_opens``, evaluation token on ``EVALUATION_ROUTES``
    POST, and client token via ``client_token_caller``). A client token opens,
    until it expires, the routes of a client of its own scenario: recorded
    model calls, reports and reads. A failed check raises 401
    ``unauthenticated``, or 403 ``forbidden`` for a valid client token on a
    route that it does not open.
    """

    sorted_tokens = tuple(sorted(normalize_tokens(tokens)))
    eval_tokens = tuple(sorted(normalize_tokens(evaluation_tokens)))
    accepted = tuple(token_digest(token) for token in sorted_tokens)
    evaluation_accepted = tuple(token_digest(token) for token in eval_tokens)
    auth_enabled = authorizer is not None or bool(accepted)
    if authorizer is None:
        active: RequestAuthorizer = BearerTokenAuthorizer(sorted_tokens, evaluation_tokens=eval_tokens)
        unauthenticated_default = not accepted
        check_scoped_in_middleware = False
        signing_digest: bytes | None = None
    else:
        active = authorizer
        unauthenticated_default = False
        # Deployment service tokens (`accepted`) are the sole signing root for scoped credentials when configured.
        # Subclass bearer tokens outside `accepted` are never promoted into scoped signing roots.
        check_scoped_in_middleware = bool(accepted) or not isinstance(active, BearerTokenAuthorizer)
        signing_digest = accepted[0] if accepted else None

    @web.middleware
    async def authenticate(request: web.Request, handler):
        if request.match_info.route in request.app.get(QUEUE_ROUTES, ()):
            return await handler(request)
        registered = request.config_dict.get(REGISTERED_ROUTES)
        resource = request.match_info.route.resource
        route: PublicRoute | None = None
        if registered is not None and resource is not None:
            methods = registered.get(resource)
            if methods is not None:
                route = methods.get(request.method)
        # The public routes stay reachable without credentials: probes cannot authenticate.
        if request.path in PUBLIC_PATHS or (route is not None and route.access == "public"):
            request[CALLER] = Caller(principal="anonymous", admin=unauthenticated_default)
            request[SERVICE_CREDENTIAL] = unauthenticated_default
            return await handler(request)
        request[AUTH_ENABLED] = auth_enabled
        target = (
            route.target(request.match_info, request.headers, request.query)
            if route is not None
            else RouteTarget(None, None)
        )
        try:
            if check_scoped_in_middleware:
                scoped = scoped_credential_caller(request, accepted, evaluation_accepted)
                if scoped is not None:
                    caller = scoped
                else:
                    if signing_digest is not None:
                        request[DEPLOYMENT_SCOPED_ROOT] = True
                    caller = await active.authorize(request, route, target)
                    if not caller.admin or request.get(TOKEN_DIGEST) not in accepted:
                        request.pop(TOKEN_DIGEST, None)
                    # A page key opens a whole scenario's pages and does not expire, and a signed URL skips the
                    # authorizer: sign them for an admin caller alone, as only a service token could before.
                    if signing_digest is not None and caller.admin:
                        request[SIGNING_DIGEST] = signing_digest
            else:
                caller = await active.authorize(request, route, target)
                if not caller.admin:
                    request.pop(TOKEN_DIGEST, None)
        except RequestStatusError as exc:
            # This middleware runs outside error translation, so it answers in the same form.
            answer = translate_model_error(exc) if model_route(request) else translate_error(exc)
            if answer is None:
                raise
            return answer
        request[CALLER] = caller
        request[SERVICE_CREDENTIAL] = caller.admin
        return await handler(request)

    return authenticate


__all__ = [
    "APP_AUTH_ENABLED",
    "CALLER",
    "EVALUATION_ROUTES",
    "MAX_DOWNLOAD_URL_SECONDS",
    "PAGE_KEY_CONTEXT",
    "PAGE_ROUTES",
    "REGISTERED_ROUTES",
    "ROUND_MODEL_ROUTES",
    "ROUND_ROUTES",
    "ROUND_TOKEN_PREFIX",
    "SERVICE_CREDENTIAL",
    "SIGNED_DOWNLOADS",
    "BearerTokenAuthorizer",
    "Caller",
    "ClientCredential",
    "RequestAuthorizer",
    "RoundCredential",
    "add_signed_download",
    "authorized_caller",
    "client_credential",
    "client_token_caller",
    "client_token_for",
    "create_authentication_middleware",
    "download_signature",
    "evaluation_token_for",
    "holds_download_signature",
    "holds_service_token",
    "is_signed_download",
    "normalize_tokens",
    "page_key_for_digest",
    "page_query",
    "round_credential",
    "round_token_for",
    "signed_download_url",
]
