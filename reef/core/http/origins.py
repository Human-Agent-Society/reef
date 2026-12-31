"""Pure validation of explicitly trusted browser origins and service URLs for configuration and HTTP adapters."""

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from ipaddress import ip_address
from urllib.parse import urlsplit

import idna

#: Characters never valid inside an HTTP Host header value.
DISALLOWED_HOST_CHARS = frozenset("/\\?#@%*\t\r\n ")


def valid_port(port_text: str) -> bool:
    """Whether ``port_text`` is a base-10 TCP port between 1 and 65535."""
    if not port_text or not port_text.isascii() or not port_text.isdigit():
        return False
    stripped = port_text.lstrip("0")
    return bool(stripped) and len(stripped) <= 5 and 1 <= int(stripped) <= 65535


def normalize_dns_hostname(host: str) -> str | None:
    """Return the lowercased IDNA2008 (non-transitional UTS 46) ASCII form of a DNS hostname without a single trailing
    dot, else ``None``.

    Rejects names longer than 254 characters before IDNA encoding to avoid quadratic encoding work. ASCII names keep
    their lowercased form (preserving underscores). Non-ASCII names use non-transitional UTS 46 encoding so ``ß``
    encodes to ``xn--`` rather than ``ss``. Also rejects empty names, labels longer than 63 characters, leading or
    repeated dots, multiple trailing dots, encoded names longer than 253 ASCII characters, trailing-dot or
    IDNA-mapped IP literals, and labels that fail IDNA encoding or map to disallowed Host header characters.
    """
    if len(host) > 254:
        return None
    if host.isascii():
        encoded = host.lower()
    else:
        try:
            encoded = idna.encode(host, uts46=True, transitional=False).decode("ascii").lower()
        except (idna.IDNAError, UnicodeError):
            return None
    # UTS 46 maps fullwidth punctuation and ideographic dots (e.g. U+3002 -> "."), so check the ASCII form too.
    if any(
        character in DISALLOWED_HOST_CHARS or character in ":[]" or ord(character) < 32 or ord(character) == 127
        for character in encoded
    ):
        return None
    normalized = encoded.removesuffix(".")
    if (
        not normalized
        or len(normalized) > 253
        or normalized.startswith(".")
        or normalized.endswith(".")
        or ".." in normalized
        or any(len(label) > 63 for label in normalized.split("."))
    ):
        return None
    try:
        ip_address(normalized)
    except ValueError:
        return normalized
    # Reject trailing-dot or IDNA-mapped IP literals such as "127.0.0.1." or "127。0。0。1".
    return None


def parse_host_header(value: str) -> str | None:
    """Return the normalized hostname or canonical IP literal from an HTTP ``Host`` value, else ``None``.

    Accepts ``hostname[:port]``, ``ipv4[:port]``, and ``[ipv6][:port]`` per RFC 9110 §7.2. DNS hostnames are
    normalized to lowercased IDNA ASCII with at most one trailing dot removed. Rejects whitespace, control
    characters, URI delimiters, wildcards, empty or out-of-range ports, unbracketed IPv6 literals, bracketed IPv4
    literals, trailing-dot or IDNA-mapped IP literals, invalid IDNA labels, names longer than 253 ASCII characters,
    empty labels, and leading or repeated dots.
    """
    if not isinstance(value, str) or not value:
        return None
    if any(character in DISALLOWED_HOST_CHARS or ord(character) < 32 or ord(character) == 127 for character in value):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return None
        inner = value[1:end]
        rest = value[end + 1 :]
        if rest and (not rest.startswith(":") or not valid_port(rest[1:])):
            return None
        try:
            literal = ip_address(inner)
        except ValueError:
            return None
        return str(literal) if literal.version == 6 else None
    if "[" in value or "]" in value:
        return None
    host, separator, port_text = value.partition(":")
    if separator and (":" in port_text or not valid_port(port_text)):
        return None
    if not host:
        return None
    try:
        literal = ip_address(host.lower())
    except ValueError:
        pass
    else:
        return str(literal) if literal.version == 4 else None
    return normalize_dns_hostname(host)


def allowed_hosts(values: Iterable[str]) -> tuple[str, ...]:
    """Validate ``reef.allowed-hosts`` entries as bare DNS hostnames or IP literals without ports or wildcards."""
    if isinstance(values, str):
        raise ValueError("reef.allowed-hosts must be a list of hostnames")
    hosts: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("reef.allowed-hosts must contain only hostnames")
        if not value or any(character in value for character in ("*", "://", "/")):
            raise ValueError("reef.allowed-hosts must contain hostnames without ports or wildcards")
        parsed: str | None = None
        if ":" in value and not value.startswith("[") and "%" not in value:
            try:
                literal = ip_address(value)
            except ValueError:
                parsed = None
            else:
                parsed = str(literal) if literal.version == 6 else None
        elif (value.startswith("[") and value.endswith("]")) or ":" not in value:
            parsed = parse_host_header(value)
        if parsed is None:
            raise ValueError("reef.allowed-hosts must contain hostnames without ports or wildcards")
        hosts.append(parsed)
    return tuple(dict.fromkeys(hosts))


def allowed_request_hostnames(
    origins: Iterable[str],
    extra_hosts: Iterable[str] = (),
    bind_host: str | None = None,
) -> frozenset[str]:
    """Return the normalized DNS hostnames (beyond loopback and IP literals) trusted in HTTP ``Host`` headers."""
    names: set[str] = set()
    for origin in console_origins(origins):
        hostname = urlsplit(origin).hostname
        if hostname is None:
            continue
        try:
            names.add(str(ip_address(hostname)))
        except ValueError:
            normalized = normalize_dns_hostname(hostname)
            if normalized is not None:
                names.add(normalized)
    names.update(allowed_hosts(extra_hosts))
    if bind_host is not None:
        bound = bind_host.strip()
        if bound and bound != "*" and "%" not in bound:
            try:
                literal = ip_address(bound)
            except ValueError:
                parsed = parse_host_header(bound) if ":" not in bound else None
                if parsed is not None:
                    names.add(parsed)
            else:
                if not literal.is_unspecified:
                    names.add(str(literal))
    return frozenset(names)


def host_header_allowed(value: str, allowed: AbstractSet[str]) -> bool:
    """Whether an HTTP ``Host`` header ``value`` names localhost, ``*.localhost``, an IP literal, or an entry in
    ``allowed``. Malformed host or port values return ``False``."""
    host = parse_host_header(value)
    if host is None:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip_address(host)
    except ValueError:
        return host in allowed
    return True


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
    loopback (``loopback_host``), so no bearer token crosses the network in plain text. Raise ``ValueError`` for any other value.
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


__all__ = [
    "allowed_hosts",
    "allowed_request_hostnames",
    "console_origins",
    "host_header_allowed",
    "loopback_host",
    "parse_host_header",
    "service_url",
]
