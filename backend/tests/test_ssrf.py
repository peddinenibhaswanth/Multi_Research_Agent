"""
SSRF validation tests — network-free: DNS resolution and the HTTP layer are mocked.

Coverage: scheme allowlist, credential rejection, private/loopback/link-local
rejection (literal IPs and DNS-resolution outcomes), public acceptance,
redirect-chain re-validation (the public-to-private redirect attack), size cap,
content-type gate.
"""
import asyncio
import socket
import sys, os
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.ssrf import SSRFError, validate_url, validate_url_syntax


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def fake_dns(addrinfos):
    """Returns a getaddrinfo replacement yielding the given address tuples."""
    async def _fake(*a, **k):
        return addrinfos
    return _fake


def patch_dns(addrinfos):
    """Patches the event-loop getaddrinfo used inside validate_url."""
    def _installer():
        loop = asyncio.get_running_loop()
        return patch.object(type(loop), "getaddrinfo", fake_dns(addrinfos))
    # simpler: patch the loop instance method through the asyncio module path
    return patch("asyncio.base_events.BaseEventLoop.getaddrinfo", fake_dns(addrinfos))


def public_dns():
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]


# ---------- syntax layer ----------

def test_rejects_non_http_schemes():
    for url in ("file:///etc/passwd", "ftp://x.com/f", "gopher://x", "javascript:alert(1)"):
        with pytest.raises(SSRFError):
            validate_url_syntax(url)


def test_rejects_embedded_credentials():
    with pytest.raises(SSRFError):
        validate_url_syntax("http://user:pass@example.com/")


def test_accepts_normal_https():
    assert validate_url_syntax("https://example.com/page") == "example.com"


# ---------- literal IP hosts (no DNS needed) ----------

def test_rejects_literal_non_public_ips():
    for url in (
        "http://192.168.1.1/", "http://10.0.0.5/", "http://172.16.0.1/",
        "http://127.0.0.1/", "http://169.254.169.254/latest/meta-data",  # cloud metadata
        "http://0.0.0.0/", "http://[::1]/",
    ):
        with pytest.raises(SSRFError):
            run(validate_url(url))


# ---------- DNS-resolution outcomes ----------

def test_rejects_when_dns_yields_private_ip():
    private = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.0.1", 0))]
    with patch_dns(private):
        with pytest.raises(SSRFError, match="non-public"):
            run(validate_url("http://evil-internal.example.com/"))


def test_rejects_mixed_public_private_dns():
    mixed = public_dns() + [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]
    with patch_dns(mixed):
        # strict policy: ANY non-public address fails the whole host
        with pytest.raises(SSRFError):
            run(validate_url("http://mixed.example.com/"))


def test_accepts_public_dns():
    with patch_dns(public_dns()):
        assert run(validate_url("http://example.com/")) == "example.com"


def test_dns_failure_raises():
    async def failing(*a, **k):
        raise socket.gaierror("name or service not known")
    with patch("asyncio.base_events.BaseEventLoop.getaddrinfo", failing):
        with pytest.raises(SSRFError, match="DNS resolution failed"):
            run(validate_url("http://nonexistent.invalid/"))


# ---------- safe_fetch: redirect chain, size cap, content-type ----------

class FakeResponse:
    def __init__(self, status=200, headers=None, body=b"<html></html>", url="http://x/"):
        self.status_code = status
        self.headers = headers or {}
        self._body = body
        self.url = url

    @property
    def is_redirect(self):
        return self.status_code in (301, 302, 303, 307, 308)

    async def aiter_bytes(self, chunk_size=65536):
        yield self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def make_client(script):
    """script: list of FakeResponse returned in order per stream() call."""
    class _Client:
        def __init__(self):
            self.calls = []

        def stream(self, method, url, headers=None, follow_redirects=False):
            self.calls.append(url)
            return script[len(self.calls) - 1]
    return _Client()


def dns_passthrough():
    """All test hosts resolve 'public'; literal-IP validation still applies."""
    return patch_dns(public_dns())


def test_safe_fetch_follows_redirect_and_returns_body():
    from pipeline.ssrf import safe_fetch
    client = make_client([
        FakeResponse(status=302, headers={"location": "/final"}, url="http://example.com/a"),
        FakeResponse(status=200, headers={"content-type": "text/html"}, body=b"<html>ok</html>", url="http://example.com/final"),
    ])
    with dns_passthrough():
        final_url, body, ctype = run(safe_fetch(client, "http://example.com/a", max_bytes=1024, headers={}))
    assert body == b"<html>ok</html>"
    assert "text/html" in ctype


def test_safe_fetch_blocks_redirect_to_private_ip():
    """The classic bypass: public URL redirects to cloud metadata endpoint.
    Hop 1 validates (public DNS); hop 2 is a literal private IP — must die."""
    from pipeline.ssrf import safe_fetch
    client = make_client([
        FakeResponse(status=302, headers={"location": "http://169.254.169.254/latest/meta-data"}, url="http://example.com/a"),
        FakeResponse(status=200, headers={"content-type": "text/html"}, url="http://169.254.169.254/"),
    ])
    with dns_passthrough():
        with pytest.raises(SSRFError, match="non-public"):
            run(safe_fetch(client, "http://example.com/a", max_bytes=1024, headers={}))
    # the second request must never have been attempted... validation precedes the fetch
    assert len(client.calls) == 1


def test_safe_fetch_enforces_size_cap():
    from pipeline.ssrf import safe_fetch
    client = make_client([
        FakeResponse(status=200, headers={"content-type": "text/html"}, body=b"x" * 5000, url="http://example.com/big"),
    ])
    with dns_passthrough():
        with pytest.raises(SSRFError, match="cap"):
            run(safe_fetch(client, "http://example.com/big", max_bytes=1024, headers={}))


def test_safe_fetch_rejects_non_html():
    from pipeline.ssrf import safe_fetch
    client = make_client([
        FakeResponse(status=200, headers={"content-type": "application/pdf"}, url="http://example.com/doc.pdf"),
    ])
    with dns_passthrough():
        with pytest.raises(SSRFError, match="not HTML"):
            run(safe_fetch(client, "http://example.com/doc.pdf", max_bytes=1024, headers={}))


def test_safe_fetch_redirect_loop_dies():
    from pipeline.ssrf import safe_fetch
    client = make_client(
        [FakeResponse(status=302, headers={"location": "/loop"}, url="http://example.com/loop")] * 10
    )  # always redirects — must hit the hop cap
    with dns_passthrough():
        with pytest.raises(SSRFError, match="redirect chain exceeded"):
            run(safe_fetch(client, "http://example.com/loop", max_bytes=1024, headers={}))
