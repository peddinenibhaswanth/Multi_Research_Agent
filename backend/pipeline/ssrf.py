"""
SSRF (Server-Side Request Forgery) protection for outbound fetching.

The pipeline fetches URLs that originate from search results — partially
influenced by external input. Without validation, a crafted URL could make
the server reach internal network resources (cloud metadata endpoints,
localhost services, LAN hosts). This module is the single chokepoint every
fetched URL and every redirect hop must pass through.

Protections:
- Scheme allowlist: http/https only (no file:, ftp:, gopher:, etc.)
- DNS resolution + IP validation: every resolved address must be globally
  routable (rejects private, loopback, link-local, multicast, reserved —
  including 169.254.169.254-style cloud metadata endpoints)
- Redirect chain re-validation: redirects are followed manually, each hop
  re-validated (a public URL redirecting to an internal one is blocked)
- Content-type gate: text/html only
- Streaming size cap: body read is aborted beyond a byte limit

Honest limitation, documented: validation resolves DNS, then the HTTP client
resolves again when connecting (DNS rebinding gap). Fully closing it requires
connecting to the validated IP with a Host header + SNI juggling, which breaks
TLS verification ergonomics for marginal gain at this threat level. The
redirect-chain validation and strict is_global checks are the practical
industry-standard mitigation and are what this module guarantees.
"""
import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlparse

logger = logging.getLogger("research-agent")

ALLOWED_SCHEMES = {"http", "https"}
MAX_REDIRECTS = 5


class SSRFError(ValueError):
    """Raised when a URL fails outbound-fetch safety validation."""


def _validate_ip(ip_str: str, host: str) -> None:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        raise SSRFError(f"unparseable address '{ip_str}' for host {host}")
    if not ip.is_global:
        raise SSRFError(
            f"host {host} resolves to non-public address {ip_str} — blocked"
        )


def validate_url_syntax(url: str) -> str:
    """Synchronous validation: scheme, structure, no embedded credentials."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise SSRFError(f"scheme '{parsed.scheme or '(none)'}' not allowed in {url}")
    if not parsed.hostname:
        raise SSRFError(f"no hostname in {url}")
    if parsed.username or parsed.password:
        raise SSRFError(f"embedded credentials not allowed in {url}")
    return parsed.hostname


async def validate_url(url: str) -> str:
    """
    Full async validation: syntax + DNS resolution + public-IP check.
    Returns the validated hostname. Raises SSRFError on any failure.
    """
    host = validate_url_syntax(url)

    # Reject literal IP hosts directly through the same check
    try:
        ipaddress.ip_address(host.strip("[]"))
        _validate_ip(host.strip("[]"), host)
        return host
    except ValueError as ve:
        if isinstance(ve, SSRFError):
            raise
        # Not a literal IP — proceed to DNS resolution

    try:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(
            host, None, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
        )
    except (socket.gaierror, UnicodeError) as exc:
        raise SSRFError(f"DNS resolution failed for {host}: {exc}")
    except Exception as exc:  # getaddrinfo can raise assorted OS errors
        raise SSRFError(f"DNS resolution error for {host}: {exc}")

    if not infos:
        raise SSRFError(f"DNS resolution returned no addresses for {host}")

    # Strict policy: EVERY resolved address must be publicly routable.
    # A host mixing a public and an internal address is treated as hostile.
    for info in set(info[4][0] for info in infos):
        _validate_ip(info, host)

    return host


async def safe_fetch(
    client,
    url: str,
    *,
    max_bytes: int,
    headers: dict,
) -> tuple[str, bytes, str]:
    """
    Fetches a URL with manual redirect following, validating every hop.

    Returns (final_url, body_bytes, content_type).
    Raises SSRFError for validation failures, or the underlying httpx
    exception for network failures — callers decide how to treat each.
    """
    current_url = url
    for _hop in range(MAX_REDIRECTS + 1):
        await validate_url(current_url)

        async with client.stream(
            "GET", current_url, headers=headers, follow_redirects=False
        ) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise SSRFError(f"redirect without Location header at {current_url}")
                current_url = urljoin(current_url, location)
                continue

            if response.status_code >= 400:
                # Bot walls and error pages are HTML too — without this they pass
                # the content-type gate and waste extraction on junk. Fail fast.
                raise SSRFError(f"HTTP {response.status_code} at {current_url}")

            content_type = response.headers.get("content-type", "").lower()
            if content_type and "text/html" not in content_type and "application/xhtml" not in content_type:
                raise SSRFError(
                    f"content-type '{content_type.split(';')[0]}' is not HTML at {current_url}"
                )

            declared = response.headers.get("content-length")
            if declared and int(declared) > max_bytes:
                raise SSRFError(f"declared size {declared} exceeds cap at {current_url}")

            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise SSRFError(f"body exceeded {max_bytes}-byte cap at {current_url}")

            return str(response.url), bytes(body), content_type

    raise SSRFError(f"redirect chain exceeded {MAX_REDIRECTS} hops starting at {url}")
