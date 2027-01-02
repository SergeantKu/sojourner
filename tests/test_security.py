"""Offline tests for the Sojourner web security hardening layer.

Covers SSRF guards (safe_url / is_public_host), Host-header validation, and
rate limiting — the protections added for a public ``sojourner-ai.com``
deployment against hackers and AI-driven probing.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.web import security  # noqa: E402
from sojourner.web import server  # noqa: E402


class IsPublicHostTests(unittest.TestCase):
    def test_loopback_and_private_literal_ips_are_blocked(self):
        for bad in ("127.0.0.1", "10.0.0.1", "192.168.1.1", "172.16.0.1",
                    "172.31.255.255", "169.254.169.254", "0.0.0.0",
                    "100.64.0.1", "::1", "fe80::1", "fc00::1"):
            self.assertFalse(security.is_public_host(bad), bad)

    def test_public_literal_ips_allowed(self):
        for good in ("8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700:4700::1111"):
            self.assertTrue(security.is_public_host(good), good)

    def test_metadata_hostnames_blocked(self):
        for host in ("169.254.169.254", "metadata.google.internal",
                     "instance-data", "100.100.100.200"):
            self.assertFalse(security.is_public_host(host), host)

    def test_regular_hostnames_allowed(self):
        # Hostnames are not resolved here (no DNS I/O in the guard); they are
        # allowed as long as they are not a literal internal IP, a metadata name,
        # or a known loopback alias.
        for host in ("example.com", "api.example.com", "sojourner-ai.com",
                     "www.bing.com", "zh.wikipedia.org"):
            self.assertTrue(security.is_public_host(host), host)

    def test_loopback_hostnames_blocked(self):
        # localhost and its aliases are not literal IPs, so ipaddress cannot see
        # them — but urlopen resolves them to the loopback machine. They must be
        # rejected to close the SSRF-by-hostname pivot.
        for host in ("localhost", "localhost.localdomain", "ip6-localhost",
                     "ip6-loopback"):
            self.assertFalse(security.is_public_host(host), host)


class SafeUrlTests(unittest.TestCase):
    def test_non_http_schemes_rejected(self):
        for url in ("file:///etc/passwd", "gopher://127.0.0.1/", "javascript:alert(1)",
                    "data:text/html,x", "ftp://example.com", ""):
            self.assertFalse(security.safe_url(url), url)

    def test_internal_literal_ips_rejected_for_remote(self):
        for url in ("http://127.0.0.1/", "http://10.0.0.1/x", "http://192.168.1.1/",
                    "http://169.254.169.254/latest/meta-data/", "http://[::1]/",
                    "http://100.100.100.200/"):
            self.assertFalse(security.safe_url(url), url)

    def test_metadata_hostname_rejected_even_with_allow_private(self):
        self.assertFalse(security.safe_url("http://metadata.google.internal/x",
                                           allow_private=True))
        self.assertFalse(security.safe_url("http://169.254.169.254/",
                                           allow_private=True))

    def test_ipv4_mapped_metadata_rejected_even_with_allow_private(self):
        # An IPv4-mapped IPv6 spelling of the metadata address
        # (::ffff:169.254.169.254) parses as an IPv6 object, so a naive
        # "ip in IPv4-network" check would silently let it through as an SSRF
        # pivot. The guard must normalise it back to IPv4 and still refuse it.
        self.assertFalse(security.safe_url("http://[::ffff:169.254.169.254]/",
                                           allow_private=True))
        self.assertFalse(security.safe_url("http://[::ffff:169.254.169.254]/"))
        # the loopback / unspecified mapped forms are likewise refused
        self.assertFalse(security.safe_url("http://[::ffff:0.0.0.0]/",
                                           allow_private=True))
        # a mapped *public* address is fine for a local backend
        self.assertTrue(security.safe_url("http://[::ffff:8.8.8.8]/",
                                          allow_private=True))

    def test_private_allowed_when_allow_private(self):
        # Local backend (127.0.0.1 / LAN) is legitimate for the user's own model.
        self.assertTrue(security.safe_url("http://127.0.0.1:8765/v1", allow_private=True))
        self.assertTrue(security.safe_url("http://192.168.1.5:8080", allow_private=True))
        # but still refused for remote fetches without the flag
        self.assertFalse(security.safe_url("http://127.0.0.1:8765/v1"))

    def test_public_urls_allowed(self):
        self.assertTrue(security.safe_url("https://example.com/a"))
        self.assertTrue(security.safe_url("https://www.bing.com/search?q=x"))
        self.assertTrue(security.safe_url("https://8.8.8.8/"))

    def test_loopback_hostname_rejected_for_remote(self):
        # localhost resolves to 127.0.0.1 via the OS resolver but is not a
        # literal IP, so the strict (non-allow_private) path must block it.
        self.assertFalse(security.safe_url("http://localhost/"))
        self.assertFalse(security.safe_url("http://localhost.localdomain/x"))

    def test_loopback_hostname_allowed_for_local_backend(self):
        # The operator pointing the UI at their own machine uses localhost; the
        # allow_private (local) path must keep accepting it.
        self.assertTrue(security.safe_url("http://localhost:8765/v1", allow_private=True))


class RateLimiterTests(unittest.TestCase):
    def test_bucket_refills_and_limits(self):
        rl = security.RateLimiter(rate=100.0, capacity=3)
        self.assertTrue(rl.allow("a"))
        self.assertTrue(rl.allow("a"))
        self.assertTrue(rl.allow("a"))
        self.assertFalse(rl.allow("a"))  # exhausted
        # a different key has its own bucket
        self.assertTrue(rl.allow("b"))

    def test_refill_over_time(self):
        # Drive the clock deterministically instead of sleeping, so the test is
        # not flaky on slow/overloaded CI runners (real time.sleep resolution
        # differs across Windows/Linux and under load).
        from unittest import mock
        rl = security.RateLimiter(rate=1000.0, capacity=1)
        rl.allow("k")
        rl.allow("k")
        with mock.patch.object(security.time, "monotonic", return_value=1000.0):
            # tokens = 0 + (1000.0 - last) * 1000; force a large positive delta.
            rl._buckets["k"] = (0.0, 999.0)  # last refill was 1s "ago"
            self.assertTrue(rl.allow("k"))

    def test_client_ip_trusts_forwarded_only_from_loopback(self):
        class H:
            client_address = ("8.8.8.8", 1234)
            headers = {"X-Forwarded-For": "6.6.6.6"}
        # remote peer: forwarded header must NOT be trusted
        self.assertEqual(security.client_ip(H()), "8.8.8.8")

        class H2:
            client_address = ("127.0.0.1", 1234)
            headers = {"X-Forwarded-For": "6.6.6.6, 5.5.5.5"}
        # local proxy: first forwarded hop is used
        self.assertEqual(security.client_ip(H2()), "6.6.6.6")

    def test_client_ip_non_ip_peer_returned_verbatim(self):
        # A peer address that is not a valid IP (e.g. a unix-socket-style name
        # or a garbled string) must be returned as-is rather than crashing.
        class H:
            client_address = ("not-an-ip", 0)
            headers = {}
        self.assertEqual(security.client_ip(H()), "not-an-ip")

    def test_client_ip_empty_peer_defaults_to_unspecified(self):
        class H:
            client_address = ("", 0)
            headers = {}
        self.assertEqual(security.client_ip(H()), "0.0.0.0")

    def test_prune_drops_stale_buckets_beyond_limit(self):
        # Once more than 4096 keys accumulate, stale buckets (old last-refill
        # timestamp) are evicted to bound memory. Drive the clock to make every
        # existing key look stale, then confirm the dict shrinks.
        from unittest import mock
        rl = security.RateLimiter(rate=1.0, capacity=1)
        rl._buckets = {str(i): (0.0, 0.0) for i in range(4097)}
        with mock.patch.object(security.time, "monotonic", return_value=1e9):
            rl.allow("new")
        # All 4097 stale keys are evicted; only the new one remains.
        self.assertLessEqual(len(rl._buckets), 2)
        self.assertIn("new", rl._buckets)


class EmptyHostTests(unittest.TestCase):
    def test_is_public_host_empty(self):
        self.assertFalse(security.is_public_host(""))
        self.assertFalse(security.is_public_host("   "))
        self.assertFalse(security.is_public_host(None))

    def test_safe_url_empty_host(self):
        # A URL whose parsed hostname is empty (e.g. scheme-only) is rejected.
        self.assertFalse(security.safe_url("http://"))
        self.assertFalse(security.safe_url("https:///path"))
        self.assertFalse(security.safe_url(""))


class HostValidationTests(unittest.TestCase):
    def test_resolve_backend_blocks_metadata_custom_api(self):
        with self.assertRaises(ValueError):
            server.resolve_backend({"backend": "custom",
                                    "api_base": "http://169.254.169.254/v1"})
        with self.assertRaises(ValueError):
            server.resolve_backend({"backend": "custom",
                                    "api_base": "file:///etc/passwd"})

    def test_resolve_backend_allows_local_and_public(self):
        # local backend may point at the operator's own loopback model
        kind = server.resolve_backend({"backend": "local",
                                       "local_url": "http://127.0.0.1:8765/v1"})[0]
        self.assertEqual(kind, "local")
        # custom backend allows private (self-hosted) and public endpoints
        self.assertEqual(server.resolve_backend({"backend": "custom",
                                                 "api_base": "http://192.168.1.5:8080/v1"})[0],
                         "custom")
        self.assertEqual(server.resolve_backend({"backend": "custom",
                                                 "api_base": "https://api.example.com/v1"})[0],
                         "custom")

    def test_resolve_backend_public_rejects_private_custom_api(self):
        # On a public bind the custom api_base is client-supplied, so a literal
        # private/internal address must be refused (SSRF pivot), while a public
        # host stays allowed.
        for base in ("http://127.0.0.1:6379/v1", "http://10.0.0.1/v1",
                     "http://192.168.1.1/v1", "http://169.254.169.254/v1",
                     "http://[::1]/v1"):
            with self.assertRaises(ValueError, msg=base):
                server.resolve_backend({"backend": "custom", "api_base": base},
                                       public_host=True)
        self.assertEqual(
            server.resolve_backend({"backend": "custom",
                                    "api_base": "https://api.deepseek.com/v1"},
                                   public_host=True)[0],
            "custom")


class HttpHardeningTests(unittest.TestCase):
    """End-to-end checks that the hardened handler actually rejects bad input."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = __import__("tempfile").TemporaryDirectory()
        cls.httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(Path(cls.tmp.name) / "c.json"))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def test_security_headers_tightened(self):
        import urllib.request
        with urllib.request.urlopen(self.base + "/", timeout=10) as resp:
            self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
            self.assertEqual(resp.headers.get("X-XSS-Protection"), "0")
            self.assertIn("frame-ancestors 'none'",
                          resp.headers.get("Content-Security-Policy", ""))
            self.assertIn("object-src 'none'",
                          resp.headers.get("Content-Security-Policy", ""))
            self.assertIn("Permissions-Policy", resp.headers)

    def test_rate_limit_returns_429(self):
        import http.client
        from unittest import mock
        # Stub the real search so the loop is fast and deterministic (no network).
        fake = {"query": "test", "provider": None, "results": [], "error": None}
        with mock.patch.object(server.web_search, "search", return_value=fake):
            # exhaust the search bucket (capacity 6, refill 1/s)
            conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
            statuses = []
            try:
                for _ in range(30):
                    conn.request("GET", "/api/search?q=test")
                    resp = conn.getresponse()
                    statuses.append(resp.status)
                    resp.read()
            finally:
                conn.close()
        self.assertIn(200, statuses)   # first few succeed
        self.assertIn(429, statuses)   # then rate-limited
        # at most a handful succeed before the limiter kicks in
        self.assertLessEqual(statuses.count(200), 8)

    def test_invalid_host_header_rejected(self):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            # A Host header pointing at a foreign domain is refused when a domain
            # allow-list is active (default SOJOURNER_DOMAIN=sojourner-ai.com).
            conn.request("GET", "/", headers={"Host": "evil.example.com"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 400)
        finally:
            conn.close()


class AccessTokenTests(unittest.TestCase):
    """Access-token gate: opt-in auth for public deployments (SOJOURNER_ACCESS_TOKEN)."""

    def _handler(self):
        from unittest import mock
        h = mock.Mock()
        h.headers = {}
        h.public_host = True
        return h

    def test_no_token_configured_means_no_auth(self):
        from unittest import mock
        with mock.patch.object(server, "ACCESS_TOKEN", ""):
            h = self._handler()
            h._auth_required = server.WebHandler._auth_required.__get__(h)
            self.assertFalse(h._auth_required())

    def test_token_required_on_public_host_when_configured(self):
        from unittest import mock
        with mock.patch.object(server, "ACCESS_TOKEN", "s3cret"):
            h = self._handler()
            h._auth_required = server.WebHandler._auth_required.__get__(h)
            self.assertTrue(h._auth_required())

    def test_token_not_required_on_private_bind(self):
        from unittest import mock
        with mock.patch.object(server, "ACCESS_TOKEN", "s3cret"):
            h = self._handler()
            h.public_host = False
            h._auth_required = server.WebHandler._auth_required.__get__(h)
            self.assertFalse(h._auth_required())

    def test_extract_token_from_header_and_cookie(self):
        h = self._handler()
        h._extract_token = server.WebHandler._extract_token.__get__(h)
        h.headers = {"X-Sojourner-Token": "abc"}
        self.assertEqual(h._extract_token(), "abc")
        h.headers = {"Cookie": "foo=bar; sojourner_token=xyz; baz=1"}
        self.assertEqual(h._extract_token(), "xyz")
        h.headers = {}
        self.assertEqual(h._extract_token(), "")

    def test_token_ok_compares_exactly(self):
        from unittest import mock
        with mock.patch.object(server, "ACCESS_TOKEN", "s3cret"):
            h = self._handler()
            h._auth_required = server.WebHandler._auth_required.__get__(h)
            h._extract_token = server.WebHandler._extract_token.__get__(h)
            h._token_ok = server.WebHandler._token_ok.__get__(h)
            h.headers = {"X-Sojourner-Token": "s3cret"}
            self.assertTrue(h._token_ok())
            h.headers = {"X-Sojourner-Token": "wrong"}
            self.assertFalse(h._token_ok())
            h.headers = {}
            self.assertFalse(h._token_ok())


class AccessTokenHttpTests(unittest.TestCase):
    """End-to-end: a public server with a token gates the app but not health/static."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from unittest import mock
        cls.patch = mock.patch.object(server, "ACCESS_TOKEN", "topsecret")
        cls.patch.start()
        cls.tmp = tempfile.TemporaryDirectory()
        # public_host=True forces the auth path; bind loopback so the test is local.
        cls.httpd = server.build_server(host="0.0.0.0", port=0,
                                        store=server.ConversationStore(Path(cls.tmp.name) / "c.json"))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()
        cls.patch.stop()

    def _get(self, path, headers=None):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            conn.request("GET", path, headers=headers or {})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", "replace")
            return resp.status, dict(resp.getheaders()), body
        finally:
            conn.close()

    def test_health_check_is_public(self):
        status, _, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertIn("ok", body)

    def test_static_assets_are_public(self):
        status, _, _ = self._get("/favicon.svg")
        self.assertIn(status, (200, 404))  # served (or missing) but never gated

    def test_robots_and_sitemap_are_public(self):
        status, _, body = self._get("/robots.txt")
        self.assertEqual(status, 200)
        self.assertIn("Sitemap", body)
        status, _, body = self._get("/sitemap.xml")
        self.assertEqual(status, 200)
        self.assertIn("<urlset", body)

    def test_root_serves_gate_without_token(self):
        status, headers, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("访问验证", body)

    def test_api_requires_token(self):
        status, _, _ = self._get("/api/config")
        self.assertEqual(status, 401)

    def test_api_with_token_passes(self):
        status, _, body = self._get("/api/config", headers={"X-Sojourner-Token": "topsecret"})
        self.assertEqual(status, 200)
        self.assertIn("Sojourner", body)

    def test_root_with_correct_token_passes_gate(self):
        status, _, body = self._get("/", headers={"Cookie": "sojourner_token=topsecret"})
        self.assertEqual(status, 200)
        self.assertNotIn("访问验证", body)

    def test_root_with_wrong_token_gated(self):
        status, _, body = self._get("/", headers={"Cookie": "sojourner_token=nope"})
        self.assertEqual(status, 200)
        self.assertIn("访问验证", body)


if __name__ == "__main__":
    unittest.main()
