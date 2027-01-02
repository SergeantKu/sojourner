"""Hardening helpers for the Sojourner web platform.

Standard-library only, no third-party deps.  These guards protect a public
``sojourner-ai.com`` deployment from the most common host/network attacks:

* :func:`safe_host`   — reject loopback / link-local / private / metadata /
  reserved addresses so a malicious ``api_base`` or search URL cannot be used
  as an SSRF pivot into the machine or the local cloud network.
* :class:`RateLimiter` — token-bucket rate limiting keyed by client IP, so
  chat / search / evolution / upload endpoints cannot be abused to exhaust
  CPU, memory or the upstream model.
"""

from __future__ import annotations

import ipaddress
import threading
import time
import urllib.parse

# Hosts that must never be contacted as a server-side fetch target.  This is
# the SSRF denylist: loopback, link-local, private/ULA ranges, the IPv4/IPv6
# unspecified address, and the well-known cloud metadata endpoints.
_BLOCKED_NETS = [
    ipaddress.ip_network("0.0.0.0/8"),        # "this" network (0.0.0.0, 0.x.x.x)
    ipaddress.ip_network("10.0.0.0/8"),       # RFC1918 private
    ipaddress.ip_network("100.64.0.0/10"),    # CGNAT / carrier-grade NAT
    ipaddress.ip_network("127.0.0.0/8"),      # loopback
    ipaddress.ip_network("169.254.0.0/16"),   # link-local (AWS metadata, zeroconf)
    ipaddress.ip_network("172.16.0.0/12"),    # RFC1918 private
    ipaddress.ip_network("192.0.0.0/24"),     # IETF protocol assignments
    ipaddress.ip_network("192.0.2.0/24"),     # TEST-NET-1
    ipaddress.ip_network("192.168.0.0/16"),   # RFC1918 private
    ipaddress.ip_network("198.18.0.0/15"),    # benchmarking
    ipaddress.ip_network("198.51.100.0/24"),  # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),   # TEST-NET-3
    ipaddress.ip_network("224.0.0.0/4"),      # multicast
    ipaddress.ip_network("240.0.0.0/4"),      # reserved / future use
    ipaddress.ip_network("255.255.255.255/32"),  # broadcast
    ipaddress.ip_network("::/128"),           # unspecified
    ipaddress.ip_network("::1/128"),          # loopback
    ipaddress.ip_network("::ffff:0:0/96"),    # IPv4-mapped
    ipaddress.ip_network("64:ff9b::/96"),     # IPv4/IPv6 translation (NAT64)
    ipaddress.ip_network("100::/64"),         # discard-only
    ipaddress.ip_network("2001:db8::/32"),    # documentation
    ipaddress.ip_network("fc00::/7"),         # unique local (ULA)
    ipaddress.ip_network("fe80::/10"),        # link-local
    ipaddress.ip_network("ff00::/8"),         # multicast
]

# A URL that resolves to any of these exact hosts is rejected outright, even if
# it would otherwise pass the net-range check (defence in depth for metadata).
_METADATA_HOSTS = frozenset((
    "169.254.169.254",     # AWS / GCP / Azure / DigitalOcean metadata
    "metadata.google.internal",
    "metadata.google.internal.",
    "instance-data",       # AWS EC2 instance metadata DNS
    "100.100.100.200",     # Alibaba Cloud metadata
))

# Hostnames that are not literal IPs but still resolve to the loopback/private
# machine.  ``ipaddress`` cannot see through these, but ``urlopen`` resolves them
# with the OS resolver, so a literal loopback check alone lets them through as
# an SSRF pivot.  Blocking the well-known names closes the common case; see the
# note in :func:`is_public_host` on DNS-rebinding wildcards (which are NOT
# resolved here and remain an honest, documented gap).
_LOCAL_HOSTNAMES = frozenset((
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
))

# Domains that are always safe to fetch server-side (search providers).
_ALLOWED_HOSTS = frozenset((
    "www.bing.com",
    "html.duckduckgo.com",
    "duckduckgo.com",
    "zh.wikipedia.org",
    "en.wikipedia.org",
))


def is_public_host(host: str) -> bool:
    """Return True when ``host`` (name or literal IP) is safe for remote fetches.

    A safe host is one that is *not* a literal loopback / link-local / private /
    reserved / cloud-metadata address.  Hostnames are allowed through here
    (their resolution is checked by the caller where it matters), except the
    well-known metadata hostnames, because SSRF pivots almost always use a
    literal internal IP or a metadata name rather than a benign domain.
    """
    host = (host or "").strip().strip("[]").rstrip(".").lower()
    if not host:
        return False
    if host in _METADATA_HOSTS or host in _LOCAL_HOSTNAMES:
        return False

    # Literal IP: check against the blocked ranges directly.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Hostname: not a literal internal address, so allow it here.
        #
        # Honest gap: DNS-rebinding wildcards like ``*.nip.io`` / ``*.sslip.io``
        # / ``localtest.me`` resolve to arbitrary internal IPs at lookup time and
        # are NOT caught here, because this function deliberately does not do a
        # DNS resolution (that would add network I/O, a DNS-hijack surface, and
        # TOCTOU races). A public deployment that accepts an attacker-supplied
        # ``api_base`` should additionally resolve-and-check the target IP at
        # request time, or restrict the custom backend entirely.
        return True

    return not any(ip in net for net in _BLOCKED_NETS)


def safe_url(url: str, *, allow_private: bool = False) -> bool:
    """Return True only if ``url`` is http(s) with a non-blocked host.

    ``allow_private`` is intended for an explicitly local backend (e.g. the
    user pointing the web UI at ``http://127.0.0.1:8765/v1`` on their own
    machine); it still refuses metadata hosts.  Remote fetches (search, custom
    public API bases) must pass the full public-host check.
    """
    parsed = urllib.parse.urlparse(url or "")
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip("[]").rstrip(".").lower()
    if not host:
        return False
    if host in _METADATA_HOSTS:
        return False
    if allow_private:
        # Local/user-configured: permit loopback/private and any hostname
        # (which may be an internal name or a not-yet-resolving domain), but
        # still refuse metadata hosts (already checked) and obviously-bad IPs.
        # ``localhost`` is legitimate here — the operator is configuring their
        # own machine as the backend.
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return True  # hostname: trusted, the operator configured it
        # An IPv4-mapped IPv6 address (e.g. ``::ffff:169.254.169.254``) parses
        # as an IPv6 object, so a naive ``ip in IPv4-network`` check is always
        # False and the metadata/net guard below would be silently bypassed.
        # Normalise it back to its IPv4 form first so the blocked ranges apply
        # exactly as they do to the dotted-quad spelling.
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return not (ip in ipaddress.ip_network("169.254.0.0/16")
                    or ip in ipaddress.ip_network("0.0.0.0/8")
                    or ip in ipaddress.ip_network("255.255.255.255/32"))
    # Strict remote path: reject the loopback aliases that ipaddress cannot see.
    if host in _LOCAL_HOSTNAMES:
        return False
    if host in _ALLOWED_HOSTS:
        return True
    return is_public_host(host)


class RateLimiter:
    """Thread-safe token-bucket limiter keyed by a string (client IP).

    Each key holds a bucket that refills at ``rate`` tokens/second up to
    ``capacity``.  ``allow(key)`` consumes one token and returns a bool;
    failed attempts are cheap and do not consume tokens.
    """

    def __init__(self, rate: float, capacity: int):
        self.rate = float(rate)
        self.capacity = int(capacity)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        # Drop stale buckets so long-running servers don't accumulate IPs.
        if len(self._buckets) > 4096:
            cutoff = now - (self.capacity / self.rate) * 4
            for key in [k for k, (ts, _) in self._buckets.items() if ts < cutoff]:
                del self._buckets[key]

    def allow(self, key: str, cost: int = 1) -> bool:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(float(self.capacity), tokens + (now - last) * self.rate)
            self._buckets[key] = (tokens, now)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                return True
            return False


def client_ip(handler) -> str:
    """Best-effort client address, honouring a single trusted proxy hop.

    Only trusts ``X-Forwarded-For`` when the peer is loopback (a local reverse
    proxy such as Caddy / cloudflared); otherwise the direct peer address is
    used, so a remote attacker cannot spoof the header to evade rate limits.
    """
    peer = getattr(handler, "client_address", ("", 0))[0] or "0.0.0.0"
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return peer
    if peer_ip.is_loopback:
        fwd = (handler.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        if fwd:
            return fwd
    return peer
