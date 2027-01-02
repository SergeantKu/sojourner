"""Key-free web search for the Sojourner web platform (standard library only).

"全网搜索" never calls a paid AI platform or needs an API key: it queries
public search endpoints directly with urllib, parses the results locally and
injects them into the chat context as numbered, citable sources.

Provider chain (first successful one wins):
  1. Bing RSS  — https://www.bing.com/search?q=...&format=rss
  2. DuckDuckGo HTML — https://html.duckduckgo.com/html/?q=...
  3. Wikipedia opensearch — reliable, always reachable fallback

Responses are transparently gzip/deflate-decoded and transient network errors
are retried (bounded), so the chain is resilient on flaky or rate-limited links.

All network I/O goes through an injectable ``fetcher`` so the module is fully
testable offline. The search is best-effort: failures are reported, never fatal.
"""
from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

from .security import is_public_host, safe_url

USER_AGENT = ("Mozilla/5.0 (compatible; SojournerAI/0.1; "
              "+https://sojourner-ai.com)")
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
TIMEOUT = 8
MAX_RETRIES = 2
MAX_RESULTS = 5
MAX_QUERY = 300
MAX_SNIPPET = 400
MAX_COMBINED_RESULTS = 8
MAX_ROUNDS = 3

_TAG_RE = re.compile(r"<[^>]+>")
_ITEM_RE = re.compile(r"<item>(.*?)</item>", re.S | re.I)
_FIELD_RE = lambda name: re.compile(rf"<{name}[^>]*>(.*?)</{name}>", re.S | re.I)  # noqa: E731
_DDG_RESULT_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S | re.I)
_DDG_SNIPPET_RE = re.compile(
    r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', re.S | re.I)


def _unwrap_ddg(href: str) -> str:
    """Resolve DuckDuckGo's /l/?uddg=... redirect wrapper to the real URL."""
    href = html.unescape(href)
    if "uddg=" in href:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        href = qs.get("uddg", [""])[0]
    return href


def _clean(text: str) -> str:
    return html.unescape(_TAG_RE.sub("", text or "")).strip()


MAX_DECODED_BYTES = 2 * 1024 * 1024  # cap decompressed size (zip-bomb guard)


def _decode_body(resp) -> str:
    """Read up to 512KB and transparently decompress gzip/deflate bodies.

    The decompressed size is capped at ``MAX_DECODED_BYTES`` so a hostile or
    corrupted gzip body (a decompression bomb) cannot balloon a few KB of
    compressed input into hundreds of MB in memory. Oversized bodies are
    truncated rather than crashing the search.
    """
    raw = resp.read(512 * 1024)
    headers = resp.headers
    encoding = (headers.get("Content-Encoding") or "").lower()
    if encoding in ("gzip", "deflate"):
        # Stream-decompress with a hard cap so the output cannot exceed the
        # limit even if the compressed stream claims a huge size.
        if encoding == "gzip":
            wbits = 16 + zlib.MAX_WBITS  # gzip header
        else:
            # deflate may be zlib-wrapped or raw; try zlib first, then raw.
            wbits = zlib.MAX_WBITS
        chunks = []
        size = 0
        d = zlib.decompressobj(wbits)
        for chunk in _chunked(raw):
            try:
                out = d.decompress(chunk, MAX_DECODED_BYTES - size)
            except zlib.error:
                # zlib-wrapped assumption failed: retry as raw deflate.
                if encoding == "deflate" and wbits == zlib.MAX_WBITS and not chunks:
                    d = zlib.decompressobj(-zlib.MAX_WBITS)
                    try:
                        out = d.decompress(chunk, MAX_DECODED_BYTES - size)
                    except zlib.error:
                        break
                else:
                    break
            if not out:
                continue
            size += len(out)
            chunks.append(out)
            if size >= MAX_DECODED_BYTES:
                break
        raw = b"".join(chunks)
    charset = None
    get_charset = getattr(headers, "get_content_charset", None)
    if callable(get_charset):
        charset = get_charset()
    return raw.decode(charset or "utf-8", "replace")


def _chunked(data: bytes, size: int = 64 * 1024):
    """Yield ``data`` in fixed-size chunks for bounded streamed decompression."""
    for i in range(0, len(data), size):
        yield data[i:i + size]


def _fetch(url: str, timeout: float = TIMEOUT) -> str:
    """Fetch with a browser-ish UA and bounded retries for flaky networks.

    A single 8s timeout used to report "search unavailable" on transient drops;
    retrying once or twice makes the key-free chain much more reliable.
    """
    headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/rss+xml,application/json;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    # SSRF guard: refuse non-http(s) schemes and metadata hosts before any
    # network I/O.  Search provider URLs are fixed (Bing/DDG/Wikipedia) but this
    # keeps a future caller from accidentally fetching an internal endpoint.
    if not safe_url(url, allow_private=True):
        raise ValueError(f"refusing to fetch non-public URL: {url[:120]}")
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _decode_body(resp)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(0.3 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _url(url: str) -> str:
    """Only public http(s) URLs are allowed into the chat context.

    This doubles as an SSRF guard: a hostile result or query must not smuggle
    in a ``file://``, ``gopher://``, or an internal/metadata URL that the client
    or a downstream fetch would later touch.  Only public hosts pass.
    """
    if safe_url(url):
        return url
    return ""


def _bing(query: str, limit: int, fetcher) -> list[dict]:
    url = "https://www.bing.com/search?" + urllib.parse.urlencode(
        {"q": query, "format": "rss", "count": limit})
    data = fetcher(url)
    results: list[dict] = []
    for item in _ITEM_RE.findall(data):
        title = _clean((_FIELD_RE("title").search(item) or [None, ""])[1])
        link = _clean((_FIELD_RE("link").search(item) or [None, ""])[1])
        snippet = _clean((_FIELD_RE("description").search(item) or [None, ""])[1])
        if title and _url(link):
            results.append({"title": title[:200], "url": link,
                            "snippet": snippet[:MAX_SNIPPET], "source": "Bing"})
        if len(results) >= limit:
            break
    return results


def _duckduckgo(query: str, limit: int, fetcher) -> list[dict]:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    data = fetcher(url)
    links = _DDG_RESULT_RE.findall(data)
    snippets = _DDG_SNIPPET_RE.findall(data)
    results: list[dict] = []
    for i, (href, title_html) in enumerate(links):
        href = _unwrap_ddg(href)
        if not _url(href):
            continue
        results.append({
            "title": _clean(title_html)[:200], "url": href,
            "snippet": _clean(snippets[i])[:MAX_SNIPPET] if i < len(snippets) else "",
            "source": "DuckDuckGo",
        })
        if len(results) >= limit:
            break
    return results


def _wikipedia(query: str, limit: int, fetcher) -> list[dict]:
    url = "https://zh.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "opensearch", "search": query, "limit": limit,
        "format": "json", "utf8": 1})
    payload = json.loads(fetcher(url))
    if not isinstance(payload, list) or len(payload) < 3:
        return []
    titles, descriptions, links = payload[1], payload[2], payload[3]
    return [{"title": str(t)[:200], "url": u,
             "snippet": str(d)[:MAX_SNIPPET], "source": "Wikipedia"}
            for t, d, u in zip(titles, descriptions, links) if _url(u)][:limit]


PROVIDERS = (("bing", _bing), ("duckduckgo", _duckduckgo), ("wikipedia", _wikipedia))


def search(query: str, limit: int = MAX_RESULTS, fetcher=None) -> dict:
    """Run a best-effort web search. Never raises on network failures."""
    query = str(query or "").strip()[:MAX_QUERY]
    limit = max(1, min(int(limit or MAX_RESULTS), MAX_RESULTS))
    if not query:
        return {"query": "", "results": [], "provider": None, "error": "empty query"}
    fetcher = fetcher or _fetch
    errors: list[str] = []
    for name, provider in PROVIDERS:
        try:
            results = provider(query, limit, fetcher)
            if results:
                return {"query": query, "results": results, "provider": name, "error": None}
            errors.append(f"{name}: 无结果")
        except (urllib.error.URLError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"{name}: {str(exc)[:120]}")
    return {"query": query, "results": [], "provider": None,
            "error": "全网搜索暂时不可用（" + "; ".join(errors[:3]) + "）"}


_QUESTION_WORDS = (
    "请问", "麻烦", "帮我", "能不能", "可不可以", "是否", "如何", "为什么",
    "是什么", "怎么回事", "怎么", "怎样", "哪些", "哪个", "多少", "请",
    "吗", "呢", "吧", "啊", "呀",
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _core_phrase(question: str) -> str:
    """Strip question particles to get a search-friendly keyword phrase."""
    core = str(question or "")
    for word in _QUESTION_WORDS:
        core = core.replace(word, " ")
    core = re.sub(r"[^\w\u4e00-\u9fff]+", " ", core)
    return " ".join(core.split()).strip()[:MAX_QUERY]


def derive_queries(question: str, max_queries: int = MAX_ROUNDS) -> list[str]:
    """Expand one question into a few complementary, deterministic searches.

    Pure local text heuristics: no LLM, no API key, reproducible. This is what
    turns "deep thinking + web search" into one pipeline (reason over several
    retrieval rounds) instead of two independent switches.
    """
    q = str(question or "").strip()[:MAX_QUERY]
    if not q:
        return []
    core = _core_phrase(q) or q
    if _CJK_RE.search(q):
        variants = (q, core + " 最新", core + " 是什么 介绍")
    else:
        variants = (q, core + " overview", core + " latest")
    max_queries = max(1, min(int(max_queries or MAX_ROUNDS), MAX_ROUNDS))
    out: list[str] = []
    for candidate in variants:
        candidate = candidate.strip()[:MAX_QUERY]
        if candidate and candidate not in out:
            out.append(candidate)
        if len(out) >= max_queries:
            break
    return out


def search_many(queries: list[str], limit: int = MAX_RESULTS, fetcher=None,
                cap: int = MAX_COMBINED_RESULTS) -> dict:
    """Run several complementary searches and merge deduplicated sources.

    Returns the same shape as :func:`search` plus ``queries`` / ``rounds`` so
    the UI can show how many retrieval rounds the thinking process performed.
    Never raises on network failures.
    """
    clean = []
    for q in queries or []:
        q = str(q or "").strip()[:MAX_QUERY]
        if q and q not in clean:
            clean.append(q)
    clean = clean[:MAX_ROUNDS]
    if not clean:
        return {"query": "", "queries": [], "rounds": 0, "results": [],
                "provider": None, "error": "empty query"}
    seen: set[str] = set()
    merged: list[dict] = []
    providers: list[str] = []
    errors: list[str] = []
    rounds = 0
    cap = max(1, min(int(cap or MAX_COMBINED_RESULTS), MAX_COMBINED_RESULTS))
    for q in clean:
        rounds += 1
        one = search(q, limit=limit, fetcher=fetcher)
        if one.get("provider") and one["provider"] not in providers:
            providers.append(one["provider"])
        if one.get("error"):
            errors.append(f"{q[:24]}: {one['error']}")
        for item in one.get("results") or []:
            key = (item.get("url") or "").strip() or (item.get("title") or "").strip()
            if key and key not in seen:
                seen.add(key)
                merged.append(item)
        if len(merged) >= cap:
            break
    return {
        "query": clean[0], "queries": clean, "rounds": rounds,
        "results": merged[:cap], "provider": ", ".join(providers) or None,
        "error": ("; ".join(errors)[:300] or None) if not merged else None,
    }


def format_context(result: dict, compact: bool = False) -> str:
    """Render search results as a citable context block for the model.

    ``compact`` is used for the combined deep-think mode: 1.5B checkpoints tend
    to echo long, URL-heavy blocks verbatim, so multi-round results are reduced
    to one short line per source. URLs stay in the UI source panel instead.
    """
    items = result.get("results") or []
    if not items:
        return ""
    rounds = result.get("rounds")
    scope = f"（经 {rounds} 轮检索，来源：{result.get('provider')}）" if rounds else f"（来源：{result.get('provider')}）"
    head = f"以下是关于「{result.get('query', '')}」的全网搜索结果{scope}。"
    if compact:
        lines = [head, "请直接回答用户的问题并用 [1] 等编号标注引用；资料不足请如实说明，不要复述资料原文。", ""]
        for i, item in enumerate(items, 1):
            snippet = (item.get("snippet") or "（无摘要）")[:120]
            lines.append(f"[{i}] {item['title']}：{snippet}")
        return "\n".join(lines)
    lines = [head, "回答时请结合这些资料，用 [1]、[2] 等编号标注引用来源；若资料不足请如实说明。", ""]
    for i, item in enumerate(items, 1):
        lines.append(f"[{i}] {item['title']}\n    网址: {item['url']}\n    摘要: {item.get('snippet') or '（无摘要）'}")
    return "\n".join(lines)
