"""Key-free web search for the Sojourner web platform (standard library only).

"全网搜索" never calls a paid AI platform or needs an API key: it queries
public search endpoints directly with urllib, parses the results locally and
injects them into the chat context as numbered, citable sources.

Provider chain (first successful one wins):
  1. Bing RSS  — https://www.bing.com/search?q=...&format=rss
  2. DuckDuckGo HTML — https://html.duckduckgo.com/html/?q=...
  3. Wikipedia opensearch — reliable, always reachable fallback

All network I/O goes through an injectable ``fetcher`` so the module is fully
testable offline. The search is best-effort: failures are reported, never fatal.
"""
from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = ("Mozilla/5.0 (compatible; SojournerAI/0.1; "
              "+https://sojourner-ai.com)")
TIMEOUT = 8
MAX_RESULTS = 5
MAX_QUERY = 300
MAX_SNIPPET = 400

_TAG_RE = re.compile(r"<[^>]+>")
_ITEM_RE = re.compile(r"<item>(.*?)</item>", re.S | re.I)
_FIELD_RE = lambda name: re.compile(rf"<{name}[^>]*>(.*?)</{name}>", re.S | re.I)  # noqa: E731
_DDG_RESULT_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S | re.I)
_DDG_SNIPPET_RE = re.compile(
    r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', re.S | re.I)


def _clean(text: str) -> str:
    return html.unescape(_TAG_RE.sub("", text or "")).strip()


def _fetch(url: str, timeout: float = TIMEOUT) -> str:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/rss+xml,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(512 * 1024)
        charset = resp.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, "replace")


def _url(url: str) -> str:
    """Only http(s) URLs are allowed into the chat context."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme in ("http", "https") and parsed.netloc:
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
        href = html.unescape(href)
        # DDG wraps the real destination in /l/?uddg=...
        if "uddg=" in href:
            href = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [""])[0]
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


def format_context(result: dict) -> str:
    """Render search results as a citable context block for the model."""
    items = result.get("results") or []
    if not items:
        return ""
    lines = [f"以下是关于「{result.get('query', '')}」的全网搜索结果（来源：{result.get('provider')}）。",
             "回答时请结合这些资料，用 [1]、[2] 等编号标注引用来源；若资料不足请如实说明。", ""]
    for i, item in enumerate(items, 1):
        lines.append(f"[{i}] {item['title']}\n    网址: {item['url']}\n    摘要: {item.get('snippet') or '（无摘要）'}")
    return "\n".join(lines)
