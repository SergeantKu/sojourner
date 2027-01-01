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


if __name__ == "__main__":
    unittest.main()
