"""Pure validation of explicitly trusted browser origins and service URLs for configuration and HTTP adapters."""

import re
from collections.abc import Iterable, Set
from ipaddress import ip_address
from urllib.parse import urlsplit


def loopback_host(host: str) -> bool:
    """Whether only this machine reaches ``host``: ``localhost`` or a literal loopback address."""
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def plain_http_hosts(values: Iterable[str], name: str) -> tuple[str, ...]:
    """``values``, the exact hosts of ``name`` to which a deployment sends a token over plain HTTP, without repeats.

    Each is a lower-case DNS name or an IPv4 address, without a scheme, port, path or wildcard. Raise ``ValueError``
    for any other value.
    """
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a list of hosts")
    hosts = tuple(values)
    label = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
    for host in hosts:
        if not isinstance(host, str) or len(host) > 253 or not re.fullmatch(rf"{label}(\.{label})*", host):
            raise ValueError(f"{name} must contain exact lower-case hosts without a scheme, port, path or wildcard")
    return tuple(dict.fromkeys(hosts))


def service_url(url: str, name: str, *, http_hosts: Set[str] = frozenset()) -> str:
    """``url`` without a trailing slash, when it is an HTTP(S) origin and literal base path that may carry a token.

    ``name`` names the URL in the error. The URL has a host, no credentials, query, fragment, escapes, spaces,
    control characters, empty or dot path segments, and no empty or zero port. It uses HTTPS unless its host is
    loopback (``loopback_host``) or one of ``http_hosts``, so a bearer token crosses the network in plain text only to
    a host that the deployment names. Raise ``ValueError`` for any other value.
    """
    if not isinstance(url, str) or not url:
        raise ValueError(f"{name} must be a non-empty URL")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or any(character in url for character in ("?", "#", "\\", "%"))
        or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url)
        or parsed.netloc.endswith(":")
        or parsed.port == 0
        or "//" in parsed.path
        or any(segment in (".", "..") for segment in parsed.path.split("/"))
    ):
        raise ValueError(f"{name} must be an unambiguous HTTP(S) origin and literal base path")
    if parsed.scheme == "http" and not loopback_host(parsed.hostname) and parsed.hostname not in http_hosts:
        raise ValueError(f"{name} requires HTTPS outside loopback")
    return url.rstrip("/")


def console_origins(values: Iterable[str]) -> tuple[str, ...]:
    """Validate exact HTTP(S) origins; wildcards and URL paths are not origins."""
    if isinstance(values, str):
        raise ValueError("reef.console-origins must be a list of origins")
    origins: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("reef.console-origins must contain only origins")
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or "*" in value
            or any(character.isspace() for character in value)
            or value != f"{parsed.scheme}://{parsed.netloc}"
        ):
            raise ValueError("reef.console-origins must contain exact HTTP(S) origins without paths or wildcards")
        # Force validation of an explicitly supplied port.
        _ = parsed.port
        origins.append(value)
    return tuple(dict.fromkeys(origins))


__all__ = ["console_origins", "loopback_host", "plain_http_hosts", "service_url"]
