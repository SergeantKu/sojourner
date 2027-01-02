"""Offline tests for the key-free web search module."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sojourner.web import web_search  # noqa: E402


BING_RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Sojourner &amp; AI</title><link>https://example.com/a</link>
<description>Local &lt;AI&gt; platform</description></item>
<item><title>Second</title><link>https://example.org/b</link><description>More</description></item>
</channel></rss>"""

DDG_HTML = """<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fx">Title One</a>
<a class="result__snippet">Snippet one</a>
<a class="result__a" href="javascript:alert(1)">Bad link</a>"""

WIKI_JSON = json.dumps(["q", ["Title A"], ["Desc A"], ["https://zh.wikipedia.org/wiki/A"]])


def fetcher_for(mapping):
    def fetch(url, timeout=8):
        for key, value in mapping.items():
            if key in url:
                if isinstance(value, Exception):
                    raise value
                return value
        raise OSError("unexpected url " + url)
    return fetch


class SearchTests(unittest.TestCase):
    def test_bing_rss_parsed_and_unescaped(self):
        result = web_search.search("sojourner", fetcher=fetcher_for({"bing.com": BING_RSS}))
        self.assertEqual(result["provider"], "bing")
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["results"][0]["title"], "Sojourner & AI")
        self.assertEqual(result["results"][0]["snippet"], "Local <AI> platform")
        self.assertEqual(result["results"][0]["url"], "https://example.com/a")

    def test_falls_back_to_duckduckgo_when_bing_fails(self):
        result = web_search.search("q", fetcher=fetcher_for({
            "bing.com": OSError("offline"), "html.duckduckgo.com": DDG_HTML}))
        self.assertEqual(result["provider"], "duckduckgo")
        self.assertEqual(result["results"][0]["url"], "https://example.com/x")
        self.assertEqual(result["results"][0]["snippet"], "Snippet one")

    def test_falls_back_to_wikipedia(self):
        result = web_search.search("q", fetcher=fetcher_for({
            "bing.com": OSError("offline"),
            "html.duckduckgo.com": OSError("offline"),
            "wikipedia.org": WIKI_JSON}))
        self.assertEqual(result["provider"], "wikipedia")
        self.assertEqual(result["results"][0]["title"], "Title A")

    def test_decode_body_handles_gzip(self):
        import gzip
        body = b"hello sojourner"
        raw = gzip.compress(body)

        class Resp:
            headers = {"Content-Encoding": "gzip"}
            def read(self, n): return raw
            def get_content_charset(self): return None
        self.assertEqual(web_search._decode_body(Resp()), "hello sojourner")

    def test_decode_body_handles_deflate(self):
        import zlib
        body = "压缩测试".encode("utf-8")
        raw = zlib.compress(body)

        class Resp:
            headers = {"Content-Encoding": "deflate"}
            def read(self, n): return raw
            def get_content_charset(self): return "utf-8"
        self.assertEqual(web_search._decode_body(Resp()), "压缩测试")

    def test_decode_body_plain_text(self):
        class Resp:
            headers = {}
            def read(self, n): return "plain".encode()
            def get_content_charset(self): return None
        self.assertEqual(web_search._decode_body(Resp()), "plain")

    def test_decode_body_caps_decompression_bomb(self):
        # A tiny gzip body that inflates to 10MB must be truncated to the cap,
        # not returned whole (guards against decompression bombs).
        import gzip
        bomb = gzip.compress(b"A" * (10 * 1024 * 1024))

        class Resp:
            headers = {"Content-Encoding": "gzip"}
            def read(self, n): return bomb
            def get_content_charset(self): return None
        out = web_search._decode_body(Resp())
        self.assertLessEqual(len(out), web_search.MAX_DECODED_BYTES)

    def test_fetch_retries_then_raises(self):
        from unittest import mock
        calls = {"n": 0}
        def flaky(url, timeout):
            calls["n"] += 1
            raise OSError("boom")
        with mock.patch.object(web_search.urllib.request, "urlopen", side_effect=flaky), \
             mock.patch.object(web_search.time, "sleep", return_value=None):
            with self.assertRaises(OSError):
                web_search._fetch("https://x")
        self.assertEqual(calls["n"], web_search.MAX_RETRIES)

    def test_fetch_succeeds_after_retry(self):
        from unittest import mock
        calls = {"n": 0}

        class FakeResp:
            headers = {}
            def read(self, n): return b"ok"
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def flaky_then_ok(url, timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("transient")
            return FakeResp()

        with mock.patch.object(web_search.urllib.request, "urlopen", side_effect=flaky_then_ok), \
             mock.patch.object(web_search.time, "sleep", return_value=None):
            self.assertEqual(web_search._fetch("https://x"), "ok")
        self.assertEqual(calls["n"], 2)

    def test_all_providers_fail_reports_error(self):
        result = web_search.search("q", fetcher=fetcher_for({"": OSError("offline")}))
        self.assertIsNone(result["provider"])
        self.assertEqual(result["results"], [])
        self.assertIn("全网搜索暂时不可用", result["error"])

    def test_empty_query_and_limit_clamped(self):
        self.assertIn("empty query", web_search.search("")["error"])
        result = web_search.search("q", limit=99, fetcher=fetcher_for({"bing.com": BING_RSS}))
        self.assertLessEqual(len(result["results"]), web_search.MAX_RESULTS)

    def test_non_http_urls_rejected(self):
        self.assertEqual(web_search._url("javascript:alert(1)"), "")
        self.assertEqual(web_search._url("https://example.com/a"), "https://example.com/a")

    def test_format_context_has_citations(self):
        result = {"query": "sojourner", "provider": "bing",
                  "results": [{"title": "A", "url": "https://a.example", "snippet": "s"}]}
        ctx = web_search.format_context(result)
        self.assertIn("[1] A", ctx)
        self.assertIn("https://a.example", ctx)
        self.assertIn("[1]", ctx)
        self.assertEqual(web_search.format_context({"results": []}), "")


class CombinedSearchTests(unittest.TestCase):
    """Deep-think + web-search: query planning and multi-round merging."""
    def test_derive_queries_chinese(self):
        q = "2026 年最流行的本地 AI 模型有哪些？"
        queries = web_search.derive_queries(q)
        self.assertGreaterEqual(len(queries), 2)
        self.assertEqual(queries[0], q)
        self.assertEqual(len(queries), len(set(queries)))
        self.assertTrue(all(0 < len(x) <= web_search.MAX_QUERY for x in queries))
        self.assertIn("最新", " ".join(queries))

    def test_derive_queries_english_and_caps(self):
        queries = web_search.derive_queries("what is sojourner")
        self.assertEqual(len(queries), 3)
        self.assertTrue(any(x.endswith("overview") for x in queries))
        self.assertTrue(any(x.endswith("latest") for x in queries))
        self.assertEqual(web_search.derive_queries(""), [])
        self.assertEqual(len(web_search.derive_queries("本地 AI", max_queries=1)), 1)
        self.assertLessEqual(len(web_search.derive_queries("本地 AI", max_queries=99)),
                            web_search.MAX_ROUNDS)

    def test_search_many_merges_and_deduplicates(self):
        from unittest import mock
        def fake(q, limit=5, fetcher=None):
            return {"query": q, "provider": "bing", "error": None,
                    "results": [{"title": "Shared", "url": "https://a.example", "snippet": ""},
                                {"title": q, "url": "https://b.example/" + q[:4], "snippet": ""}]}
        with mock.patch.object(web_search, "search", fake):
            out = web_search.search_many(["q1", "q2", "q3"])
        self.assertEqual(out["rounds"], 3)
        self.assertEqual(out["queries"], ["q1", "q2", "q3"])
        urls = [r["url"] for r in out["results"]]
        self.assertEqual(len(urls), len(set(urls)))
        self.assertEqual(urls.count("https://a.example"), 1)
        self.assertLessEqual(len(out["results"]), web_search.MAX_COMBINED_RESULTS)
        self.assertIn("bing", out["provider"])

    def test_search_many_empty_and_failures(self):
        from unittest import mock
        self.assertEqual(web_search.search_many([])["rounds"], 0)
        self.assertIn("empty query", web_search.search_many([])["error"])
        with mock.patch.object(web_search, "search", return_value={
                "query": "q", "provider": None, "results": [], "error": "全网搜索暂时不可用"}):
            out = web_search.search_many(["q"])
        self.assertEqual(out["results"], [])
        self.assertIsNotNone(out["error"])

    def test_format_context_reports_rounds(self):
        result = {"query": "q", "provider": "bing", "rounds": 3,
                  "results": [{"title": "A", "url": "https://a.example", "snippet": "s"}]}
        self.assertIn("经 3 轮检索", web_search.format_context(result))


class DecodeAndFetchEdgeTests(unittest.TestCase):
    def test_decode_deflate_raw_fallback(self):
        # A raw-deflate body (no zlib header) is misread by the zlib-wrapped
        # decompressor, which then falls back to raw deflate and succeeds.
        import zlib
        body = b"raw deflate ok"
        co = zlib.compressobj(wbits=-zlib.MAX_WBITS)  # raw deflate
        raw = co.compress(body) + co.flush()

        class Resp:
            headers = {"Content-Encoding": "deflate"}
            def read(self, n): return raw
            def get_content_charset(self): return None
        self.assertEqual(web_search._decode_body(Resp()), "raw deflate ok")

    def test_decode_corrupt_deflate_yields_empty(self):
        # A body claiming deflate that is neither zlib-wrapped nor raw deflate
        # decompresses to nothing (best-effort, no crash).
        class Resp:
            headers = {"Content-Encoding": "deflate"}
            def read(self, n): return b"\xff\xff\xff\xff\xff\xff\xff\xff"
            def get_content_charset(self): return None
        self.assertEqual(web_search._decode_body(Resp()), "")

    def test_decode_corrupt_gzip_yields_empty(self):
        # A body claiming gzip that is not valid gzip decompresses to nothing.
        class Resp:
            headers = {"Content-Encoding": "gzip"}
            def read(self, n): return b"\xff\xff\xff\xff\xff\xff\xff\xff"
            def get_content_charset(self): return None
        self.assertEqual(web_search._decode_body(Resp()), "")

    def test_decode_uses_header_charset(self):
        # When the response headers expose a get_content_charset() (like a real
        # http.client.HTTPMessage), its charset is honoured over utf-8.
        import gzip
        body = "café".encode("latin-1")
        raw = gzip.compress(body)

        class Headers:
            def get(self, key, default=None): return "gzip"
            def get_content_charset(self): return "latin-1"

        class Resp:
            headers = Headers()
            def read(self, n): return raw
        self.assertEqual(web_search._decode_body(Resp()), "café")

    def test_decode_gzip_empty_stream(self):
        # An empty decompressed stream yields an empty string (no crash on the
        # `not out: continue` branch).
        import gzip
        raw = gzip.compress(b"")

        class Resp:
            headers = {"Content-Encoding": "gzip"}
            def read(self, n): return raw
            def get_content_charset(self): return None
        self.assertEqual(web_search._decode_body(Resp()), "")

    def test_fetch_rejects_non_public_url(self):
        # _fetch's SSRF guard refuses a private/metadata URL before any I/O.
        with self.assertRaises(ValueError):
            web_search._fetch("http://169.254.169.254/latest/meta-data/")
        with self.assertRaises(ValueError):
            web_search._fetch("file:///etc/passwd")

    def test_bing_stops_at_limit(self):
        # More items than the limit: results are truncated to the limit.
        rss = "".join(
            f"<item><title>T{i}</title><link>https://example.com/{i}</link>"
            f"<description>d{i}</description></item>" for i in range(10))
        data = web_search._bing("q", 3, fetcher=lambda u: rss)
        self.assertEqual(len(data), 3)

    def test_wikipedia_rejects_malformed_payload(self):
        self.assertEqual(web_search._wikipedia("q", 5, fetcher=lambda u: json.dumps("not a list")), [])
        self.assertEqual(web_search._wikipedia("q", 5, fetcher=lambda u: json.dumps([1, 2])), [])

    def test_duckduckgo_stops_at_limit(self):
        # More links than the limit: results truncated to the limit.
        links = "".join(
            f'<a class="result__a" href="https://example.com/{i}">T{i}</a>'
            for i in range(10))
        data = web_search._duckduckgo("q", 3, fetcher=lambda u: links)
        self.assertEqual(len(data), 3)

    def test_format_context_compact_omits_urls(self):
        # compact mode (deep-think multi-round) drops URLs to one line per source.
        result = {"query": "q", "provider": "bing", "rounds": 2,
                  "results": [{"title": "A", "url": "https://a.example", "snippet": "s"}]}
        ctx = web_search.format_context(result, compact=True)
        self.assertIn("[1] A", ctx)
        self.assertNotIn("https://a.example", ctx)
        self.assertIn("请直接回答", ctx)

    def test_search_reports_provider_no_results(self):
        # A provider that returns empty results records "无结果" and the chain
        # continues to the next provider (or reports all-unavailable).
        result = web_search.search("q", fetcher=fetcher_for({"bing.com": "<rss></rss>"}))
        self.assertIn("无结果", result["error"])

    def test_search_many_caps_results(self):
        from unittest import mock
        def fake(q, limit=5, fetcher=None):
            return {"query": q, "provider": "bing", "error": None,
                    "results": [{"title": q + str(i), "url": f"https://e.example/{q}/{i}",
                                 "snippet": ""} for i in range(5)]}
        with mock.patch.object(web_search, "search", fake):
            out = web_search.search_many(["q1", "q2", "q3"], cap=3)
        self.assertLessEqual(len(out["results"]), 3)


if __name__ == "__main__":
    unittest.main()
