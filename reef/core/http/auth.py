"""Shared HTTP authentication and scoped credentials for pages, downloads and evaluations."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, get_args
from urllib.parse import urlencode

from aiohttp import web
from aiohttp.typedefs import Handler

from reef.core.http.errors import translate_http_error
from reef.core.http.public import ROUTES
from reef.core.http.routes import ScopedCredential, routes_pattern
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


#: What a page key's HMAC covers before the scenario name, so the key is good for nothing but a page link.
PAGE_KEY_CONTEXT = b"reef-page\n"

#: Where the middleware keeps the digest of the service token a request presented, for ``page_query``.
TOKEN_DIGEST = web.RequestKey("reef_token_digest", bytes)

#: Where the middleware keeps whether a request holds the service's credential: it presented a service token, or
#: the service has no tokens. ``holds_service_token`` reads it.
SERVICE_CREDENTIAL = web.RequestKey("reef_service_credential", bool)


def holds_service_token(request: web.Request) -> bool:
    """Whether ``request`` presented a service token, or reached a service without tokens.

    A service token is the admin credential of a deployment. Each other credential (an evaluation token, a page key,
    a download signature) opens only its own routes, and a route that changes what the control process runs, such as
    the mount of a recipe, refuses a request without the service token."""
    return request.get(SERVICE_CREDENTIAL, False)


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
    token, that scenario's page key, so a browser opens the page without the headers."""
    digest = request.get(TOKEN_DIGEST)
    key = {} if digest is None else {"key": page_key_for_digest(digest, scenario)}
    return urlencode({"scenario": scenario, **key})


#: What a download signature's HMAC covers before the path, so a signature is good for nothing but one download.
DOWNLOAD_SIGNATURE_CONTEXT = b"reef-download\n"

#: The canonical paths of the routes of an app that a signed URL opens (``add_signed_download``).
SIGNED_DOWNLOADS = web.AppKey("signed_downloads", set[str])

# These handlers authenticate deployment-scoped queue credentials themselves.
# Match the registered route, never a request path or a header supplied by a caller.
QUEUE_ROUTES = web.AppKey("queue_routes", set[web.AbstractRoute])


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


#: The query parameters of a download that its signature covers: what the download reads.
DOWNLOAD_PARAMETERS = ("path", "component")


def download_signature(digest: bytes, raw_path: str, parameters: Mapping[str, str], expires_at: int) -> str:
    """The signature of a download of ``raw_path`` with the query ``parameters`` (``DOWNLOAD_PARAMETERS``) until
    ``expires_at``, keyed by the digest of an accepted token, as hex. It opens that one download until then, and the
    token cannot be read back from it."""
    query = urlencode(sorted((name, parameters[name]) for name in DOWNLOAD_PARAMETERS if parameters.get(name)))
    message = f"{raw_path}\n{query}\n{expires_at}".encode()
    return hmac.new(digest, DOWNLOAD_SIGNATURE_CONTEXT + message, hashlib.sha256).hexdigest()


def signed_download_url(request: web.Request, expires_in_seconds: int) -> tuple[str, int]:
    """The signed URL of the download that ``request`` asks for, and when it expires, for a request that
    presented a service token. A service without tokens needs no signature, so its URL carries none.

    The URL is the request's raw path with its ``DOWNLOAD_PARAMETERS``, ``expires`` and ``signature``. Raise
    ``ValueError`` for an ``expires_in_seconds`` outside 1 to ``MAX_DOWNLOAD_URL_SECONDS``.
    """
    if not 1 <= expires_in_seconds <= MAX_DOWNLOAD_URL_SECONDS:
        raise ValueError(f"expires_in must be 1 to {MAX_DOWNLOAD_URL_SECONDS} seconds")
    expires_at = int(time.time()) + expires_in_seconds
    raw_path = request.rel_url.raw_path
    parameters = {name: request.query[name] for name in DOWNLOAD_PARAMETERS if request.query.get(name)}
    query = dict(parameters)
    digest = request.get(TOKEN_DIGEST)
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


#: What a round token's HMAC covers before its claims, so the token is good only for what ``round_token_opens`` allows.
ROUND_TOKEN_CONTEXT = b"reef-recipe-round\n"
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
    claims = credential.claims()
    signature = hmac.new(token_digest(accepted[0]), ROUND_TOKEN_CONTEXT + claims, hashlib.sha256).hexdigest()
    return f"{ROUND_TOKEN_PREFIX}{base64.urlsafe_b64encode(claims).decode().rstrip('=')}.{signature}"


#: Where the middleware keeps the credential of a request that presented a valid round token (``round_credential``).
ROUND_CREDENTIAL = web.RequestKey("reef_round_credential", RoundCredential)


def round_credential(request: web.Request) -> RoundCredential | None:
    """The credential of the round token that ``request`` presented, or None when it presented no round token."""
    return request.get(ROUND_CREDENTIAL)


def routes_opened_by(credential: ScopedCredential) -> re.Pattern[str]:
    """The anchored regular expression of the raw paths of the public routes (``reef.core.http.public.ROUTES``) that
    ``credential`` opens (``PublicRoute.credentials``). Each route's method is checked apart from it."""
    return routes_pattern(route for route in ROUTES.values() if credential in route.credentials)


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
    if any(value.strip() != scenario for key, value in request.headers.items() if key.lower() == "x-reef-scenario"):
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
    if not credential.startswith(ROUND_TOKEN_PREFIX):
        return False
    encoded, separator, signature = credential.removeprefix(ROUND_TOKEN_PREFIX).partition(".")
    if not separator:
        return False
    try:
        claims = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    except (binascii.Error, ValueError):
        return False
    expected_signatures = (
        hmac.new(digest, ROUND_TOKEN_CONTEXT + claims, hashlib.sha256).hexdigest().encode("utf-8")
        for digest in accepted
    )
    if not constant_time_match(signature.encode("utf-8"), expected_signatures):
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


def request_authorized(
    request: web.Request, accepted: tuple[bytes, ...], evaluation_accepted: tuple[bytes, ...]
) -> bool:
    """Whether a credential of ``request`` opens its route, with the checks in the order of
    ``create_authentication_middleware``.

    Input: a request, the digests of the accepted service tokens and the digests of the evaluation tokens. Output:
    True when a page key or a download signature in the query opens the request, or when the header credential
    (``presented_credential``) is a service token, an evaluation token on a POST of an ``EVALUATION_ROUTES`` path, or
    a round token that ``round_token_opens`` accepts. For a service token, the function stores the token's digest in
    the request under ``TOKEN_DIGEST``. It raises nothing.
    """
    if page_key_opens(request, accepted) or download_signature_opens(request, accepted):
        return True
    credential = presented_credential(request)
    if credential is None:
        return False
    presented = token_digest(credential)
    service_token = constant_time_match(presented, accepted)
    if service_token:
        # A service token, not an evaluation one: the routes that hand out page links derive their key from it.
        request[TOKEN_DIGEST] = presented
    evaluation_token = (
        request.method == "POST"
        and EVALUATION_ROUTES.match(request.rel_url.raw_path) is not None
        and constant_time_match(presented, evaluation_accepted)
    )
    return service_token or evaluation_token or round_token_opens(request, credential, accepted)


def create_authentication_middleware(
    tokens: str | Iterable[str] | None, *, evaluation_tokens: str | Iterable[str] | None = None
):
    """Bearer-token authentication against the accepted token set.

    The token is the service boundary: whoever presents an accepted token is
    trusted. Several tokens may be accepted at once so a caller (typically a
    gateway) can rotate its credential without downtime. Per-user
    authorization is the gateway's job, not Reef's. Error translation lives in
    :mod:`reef.core.http.errors`. With no ``tokens``, authentication is off and
    ``evaluation_tokens`` change nothing.

    The middleware judges a request in this order. The first check that opens
    the request lets it through; a request that no check opens gets 401
    ``invalid service token``.

    1. A queue route (``QUEUE_ROUTES``) skips this middleware: its handler
       authenticates the deployment's queue credentials itself.
    2. Without tokens, and on the paths of the ``public`` routes
       (``PUBLIC_PATHS``: ``/healthz`` and ``/readyz``), every request opens.
    3. A page key (``page_key_opens``). The two harness pages
       (``PAGE_ROUTES``) accept a credential in the query on a GET that carries
       no Authorization header: they are links a person opens in a browser,
       which cannot send the header. ``?key=`` is the page key of the query's
       ``scenario`` (``page_key_for_digest``) for an accepted token: it opens
       those two pages of that scenario alone, a request whose
       ``x-reef-scenario`` header names another scenario is refused, and the
       token cannot be read back from it, so a link a client prints where a
       session's model reads it can carry the key. The token itself is never
       read from a query.
    4. A download signature (``download_signature_opens``). A download
       (``add_signed_download``) opens on a GET with no Authorization header
       that carries ``expires`` in the future and the ``signature`` of its raw
       path, its ``DOWNLOAD_PARAMETERS`` and ``expires`` for an accepted token
       (``download_signature``): a signed URL that a browser or another service
       fetches without the token (``signed_download_url``).
    5. The header credential (``presented_credential``): the Authorization
       Bearer credential or, on a request with no Authorization header,
       ``x-api-key``, the header the Anthropic dialect's clients send. Every
       other route, and any request that carries the Authorization header, is
       judged by this credential alone. It opens the request when it is:

       - a service token, on any route;
       - an evaluation token, on a POST of an evaluation route
         (``EVALUATION_ROUTES``) only. The service hands one to the recipe for
         its evaluation rollouts and method, which run candidate code: that code
         can sample the served artifact, and nothing else of the service;
       - a round token (``round_token_for``, ``round_token_opens``), until it
         expires, on the round routes (``ROUND_ROUTES``) of its own scenario,
         on any method, and, for a token of ``src``, on a POST of an unrecorded
         call to the model that its own scenario serves, or to a model that
         ``inference.models`` names, under the path of its own scenario
         (``ROUND_MODEL_ROUTES``). Each of these routes reads its claims
         (``round_credential``) and checks that its round is open.

    After the checks, the middleware stores under ``SERVICE_CREDENTIAL`` whether
    the request holds the service's credential (``holds_service_token``).
    """

    # Compare digests in constant time so the response time leaks nothing
    # about how much of a token matched, and keep no plaintext tokens around.
    accepted = tuple(token_digest(token) for token in normalize_tokens(tokens))
    evaluation_accepted = tuple(token_digest(token) for token in normalize_tokens(evaluation_tokens))

    @web.middleware
    async def authenticate(request: web.Request, handler):
        if request.match_info.route in request.app.get(QUEUE_ROUTES, ()):
            return await handler(request)
        # The public routes stay reachable without credentials: probes cannot authenticate.
        if (
            accepted
            and request.path not in PUBLIC_PATHS
            and not request_authorized(request, accepted, evaluation_accepted)
        ):
            # This middleware runs outside error translation, so it answers in the same form.
            refusal = web.HTTPUnauthorized(text="invalid service token")
            answer = translate_http_error(request, refusal)
            if answer is None:
                raise refusal
            return answer
        # Without tokens, authentication is off, and every client holds the service's credential.
        request[SERVICE_CREDENTIAL] = not accepted or TOKEN_DIGEST in request
        return await handler(request)

    return authenticate


__all__ = [
    "EVALUATION_ROUTES",
    "MAX_DOWNLOAD_URL_SECONDS",
    "PAGE_KEY_CONTEXT",
    "PAGE_ROUTES",
    "ROUND_MODEL_ROUTES",
    "ROUND_ROUTES",
    "SERVICE_CREDENTIAL",
    "SIGNED_DOWNLOADS",
    "RoundCredential",
    "add_signed_download",
    "create_authentication_middleware",
    "download_signature",
    "evaluation_token_for",
    "holds_service_token",
    "is_signed_download",
    "normalize_tokens",
    "page_key_for_digest",
    "page_query",
    "round_credential",
    "round_token_for",
    "signed_download_url",
]
