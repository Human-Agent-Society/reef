"""Pure validation of explicitly trusted browser origins and service URLs for configuration and HTTP adapters."""

from collections.abc import Iterable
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


def service_url(url: str, name: str) -> str:
    """``url`` without a trailing slash, when it is an HTTP(S) origin and literal base path that may carry a token.

    ``name`` names the URL in the error. The URL has a host, no credentials, query, fragment, escapes, spaces,
    control characters, empty or dot path segments, and no empty or zero port. It uses HTTPS unless its host is
    loopback (``loopback_host``), so a bearer token never crosses the network in plain text. Raise ``ValueError``
    for any other value.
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
    if parsed.scheme == "http" and not loopback_host(parsed.hostname):
        raise ValueError(f"{name} requires HTTPS outside loopback")
    return url.rstrip("/")


def console_origins(values: Iterable[str]) -> tuple[str, ...]:
    """Validate exact HTTP(S) origins; wildcards and URL paths are not origins."""
    if isinstance(values, str):
        raise ValueError("reef.console_origins must be a list of origins")
    origins: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("reef.console_origins must contain only origins")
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
            raise ValueError("reef.console_origins must contain exact HTTP(S) origins without paths or wildcards")
        # Force validation of an explicitly supplied port.
        _ = parsed.port
        origins.append(value)
    return tuple(dict.fromkeys(origins))


__all__ = ["console_origins", "loopback_host", "service_url"]
