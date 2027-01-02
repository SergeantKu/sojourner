"""Offline tests for custom-domain go-live helpers."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_domain  # noqa: E402


class SummarizeTests(unittest.TestCase):
    def test_unconfigured_domain_reports_dns_and_hosting_todos(self):
        ok, todo = check_domain.summarize("sojourner-ai.com", [], [], ["ns.dnspod.net."],
                                          None, "", {})
        self.assertTrue(any("NS" in line for line in ok))
        self.assertTrue(any("A / CNAME" in line for line in todo))
        self.assertTrue(any("尚不可访问" in line for line in todo))

    def test_ready_domain_has_no_todos(self):
        body = '<html data-theme="light"><div class="sidebar">nav</div></html>'
        headers = {"Content-Security-Policy": "default-src 'self'"}
        ok, todo = check_domain.summarize("sojourner-ai.com", ["1.2.3.4"], [],
                                          ["ns.cloudflare.com."], 200, body, headers,
                                          expect_a="1.2.3.4")
        self.assertEqual(todo, [])
        self.assertTrue(any("200" in line for line in ok))
        self.assertTrue(any("白色主题" in line for line in ok))
        self.assertTrue(any("侧边栏" in line for line in ok))

    def test_cname_route_and_wrong_ip(self):
        ok, todo = check_domain.summarize("sojourner-ai.com", [],
                                          ["abc.cfargotunnel.com"], ["ns.dnspod.net."],
                                          200, "", {}, expect_a="1.2.3.4")
        self.assertTrue(any("CNAME" in line for line in ok))
        self.assertTrue(any("1.2.3.4" in line for line in todo))

    def test_ns_still_dnspod_prompts_cloudflare_switch(self):
        ok, todo = check_domain.summarize("sojourner-ai.com", [], [],
                                          ["condor.dnspod.net."], None, "", {})
        self.assertTrue(any("NS 仍指向 DNSPod" in line for line in todo))
        ok, todo = check_domain.summarize("sojourner-ai.com", [], [],
                                          ["alice.ns.cloudflare.com."], None, "", {})
        self.assertTrue(any("NS 已指向 Cloudflare" in line for line in ok))

    def test_all_security_headers_are_recognised(self):
        # Every security-header branch in summarize() (status 200) must fire.
        headers = {
            "Content-Security-Policy": "default-src 'self'",
            "X-Frame-Options": "DENY",
            "Strict-Transport-Security": "max-age=31536000",
            "X-Content-Type-Options": "nosniff",
        }
        ok, todo = check_domain.summarize("sojourner-ai.com", ["1.2.3.4"], [],
                                          ["ns.cloudflare.com."], 200, "", headers)
        self.assertTrue(any("点击劫持" in line for line in ok))
        self.assertTrue(any("HSTS" in line for line in ok))
        self.assertTrue(any("MIME 嗅探" in line for line in ok))
        self.assertTrue(any("安全响应头" in line for line in ok))

    def test_no_ns_records_prompts_registration(self):
        ok, todo = check_domain.summarize("sojourner-ai.com", [], [], [], None, "", {})
        self.assertTrue(any("未查到 NS 记录" in line for line in todo))


class LocalReadinessTests(unittest.TestCase):
    def test_unready_machine_reports_exact_commands(self):
        ok, todo = check_domain.local_lines({"platform": False, "cloudflared": False})
        self.assertEqual(ok, [])
        self.assertTrue(any("launch --port 8765" in line for line in todo))
        self.assertTrue(any("cloudflared" in line for line in todo))

    def test_ready_machine_has_no_todos(self):
        ok, todo = check_domain.local_lines({"platform": True, "cloudflared": True,
                                             "cloudflared_path": "C:\\cloudflared\\cloudflared.exe"})
        self.assertEqual(todo, [])
        self.assertTrue(any("8766" in line for line in ok))
        self.assertTrue(any("cloudflared" in line for line in ok))

    def test_local_readiness_is_read_only(self):
        from unittest import mock
        with mock.patch.object(check_domain, "http_check", return_value=(200, "", {})), \
             mock.patch.object(check_domain, "cloudflared_bin", return_value=None):
            info = check_domain.local_readiness()
        self.assertTrue(info["platform"])
        self.assertFalse(info["cloudflared"])


class NetworkHelperTests(unittest.TestCase):
    def test_dns_query_tencent_returns_records(self):
        from unittest import mock
        # Tencent DNS returns "1.2.3.4;5.6.7.8" -> split into a list.
        resp = mock.Mock()
        resp.__enter__ = mock.Mock(return_value=resp)
        resp.__exit__ = mock.Mock(return_value=False)
        resp.read = mock.Mock(return_value=b"1.2.3.4;5.6.7.8")
        with mock.patch.object(check_domain.urllib.request, "urlopen", return_value=resp):
            self.assertEqual(check_domain.dns_query("x", "A"), ["1.2.3.4", "5.6.7.8"])

    def test_dns_query_tencent_no_record_falls_back_to_doh(self):
        from unittest import mock
        # Tencent returns "0" (no record); DoH fallback returns an Answer list.
        doh = mock.Mock()
        doh.__enter__ = mock.Mock(return_value=doh)
        doh.__exit__ = mock.Mock(return_value=False)
        doh.read = mock.Mock(return_value=b'{"Answer": [{"type": 1, "data": "9.9.9.9"}]}')
        with mock.patch.object(check_domain.urllib.request, "urlopen",
                               side_effect=[mock.Mock(read=mock.Mock(return_value=b"0")), doh]):
            self.assertEqual(check_domain.dns_query("x", "A"), ["9.9.9.9"])

    def test_dns_query_tencent_exception_falls_back_to_doh(self):
        from unittest import mock
        doh = mock.Mock()
        doh.__enter__ = mock.Mock(return_value=doh)
        doh.__exit__ = mock.Mock(return_value=False)
        doh.read = mock.Mock(return_value=b'{"Answer": []}')
        with mock.patch.object(check_domain.urllib.request, "urlopen",
                               side_effect=[Exception("boom"), doh]):
            self.assertEqual(check_domain.dns_query("x", "A"), [])

    def test_dns_query_both_fail_returns_empty(self):
        from unittest import mock
        with mock.patch.object(check_domain.urllib.request, "urlopen",
                               side_effect=Exception("down")):
            self.assertEqual(check_domain.dns_query("x", "A"), [])

    def test_http_check_success_and_http_error(self):
        from unittest import mock
        # 200 path returns (status, body, headers).
        ok_resp = mock.Mock()
        ok_resp.status = 200
        ok_resp.read = mock.Mock(return_value=b"hello")
        ok_resp.headers = {"X-Test": "1"}
        ok_resp.__enter__ = mock.Mock(return_value=ok_resp)
        ok_resp.__exit__ = mock.Mock(return_value=False)
        with mock.patch.object(check_domain.urllib.request, "urlopen", return_value=ok_resp):
            self.assertEqual(check_domain.http_check("http://x/")[0], 200)

        # HTTPError -> (code, "", headers).
        import urllib.error
        err = urllib.error.HTTPError("http://x/", 404, "not found", {}, None)
        with mock.patch.object(check_domain.urllib.request, "urlopen", side_effect=err):
            self.assertEqual(check_domain.http_check("http://x/")[0], 404)

    def test_http_check_generic_exception_returns_none(self):
        from unittest import mock
        with mock.patch.object(check_domain.urllib.request, "urlopen",
                               side_effect=ConnectionError("refused")):
            status, msg, headers = check_domain.http_check("http://x/")
            self.assertIsNone(status)
            self.assertIn("refused", msg)

    def test_whois_success_and_failure(self):
        from unittest import mock
        fake_sock = mock.Mock()
        fake_sock.__enter__ = mock.Mock(return_value=fake_sock)
        fake_sock.__exit__ = mock.Mock(return_value=False)
        fake_sock.recv = mock.Mock(side_effect=[b"Domain Name: X\r\n", b""])
        with mock.patch.object(check_domain.socket, "create_connection", return_value=fake_sock):
            self.assertIn("Domain Name", check_domain.whois("sojourner-ai.com"))
        with mock.patch.object(check_domain.socket, "create_connection",
                               side_effect=ConnectionError("no whois")):
            self.assertIn("WHOIS 查询失败", check_domain.whois("sojourner-ai.com"))

    def test_cloudflared_paths_and_bin(self):
        from unittest import mock
        # which() finds nothing; home path does not exist -> empty -> bin None.
        with mock.patch.object(check_domain.shutil, "which", return_value=None), \
             mock.patch.object(check_domain.Path, "home",
                               return_value=Path("/nonexistent-home")):
            self.assertEqual(check_domain._cloudflared_paths(), [])
            self.assertIsNone(check_domain.cloudflared_bin())
        # which() finds a binary; os.path.exists admits it (and rejects the home
        # fallbacks) so it is first and returned by cloudflared_bin().
        def fake_exists(p):
            return p == "/usr/bin/cloudflared"
        with mock.patch.object(check_domain.shutil, "which", return_value="/usr/bin/cloudflared"), \
             mock.patch.object(check_domain.os.path, "exists", side_effect=fake_exists):
            paths = check_domain._cloudflared_paths()
            self.assertEqual(paths, ["/usr/bin/cloudflared"])
            self.assertEqual(check_domain.cloudflared_bin(), "/usr/bin/cloudflared")


class MainTests(unittest.TestCase):
    def test_main_ready_reports_no_todos(self):
        from unittest import mock
        with mock.patch.object(check_domain, "dns_query", return_value=["1.2.3.4"]), \
             mock.patch.object(check_domain, "http_check",
                               return_value=(200, "", {"Content-Security-Policy": "x"})), \
             mock.patch.object(check_domain, "local_readiness",
                               return_value={"platform": True, "cloudflared": True,
                                             "cloudflared_path": "p"}), \
             mock.patch("builtins.print") as mprint:
            self.assertEqual(check_domain.main(["--domain", "sojourner-ai.com"]), 0)
        joined = " ".join(str(a) for c in mprint.call_args_list for a in c[0])
        self.assertIn("全部就绪", joined)

    def test_main_unready_reports_todos(self):
        from unittest import mock
        with mock.patch.object(check_domain, "dns_query", return_value=[]), \
             mock.patch.object(check_domain, "http_check", return_value=(None, "", {})), \
             mock.patch.object(check_domain, "local_readiness",
                               return_value={"platform": False, "cloudflared": False}), \
             mock.patch("builtins.print") as mprint:
            self.assertEqual(check_domain.main(["--domain", "sojourner-ai.com"]), 0)
        joined = " ".join(str(a) for c in mprint.call_args_list for a in c[0])
        self.assertIn("上线自检", joined)
        self.assertIn("下一步", joined)

    def test_main_whois_branch(self):
        from unittest import mock
        whois_text = "Domain Name: sojourner-ai.com\nCreation Date: 2026\n\nNoise\n"
        with mock.patch.object(check_domain, "dns_query", return_value=[]), \
             mock.patch.object(check_domain, "http_check", return_value=(None, "", {})), \
             mock.patch.object(check_domain, "local_readiness",
                               return_value={"platform": False, "cloudflared": False}), \
             mock.patch.object(check_domain, "whois", return_value=whois_text), \
             mock.patch("builtins.print") as mprint:
            self.assertEqual(check_domain.main(["--domain", "sojourner-ai.com", "--whois"]), 0)
        joined = " ".join(str(a) for c in mprint.call_args_list for a in c[0])
        self.assertIn("WHOIS", joined)
        self.assertIn("Creation Date", joined)
        self.assertNotIn("Noise", joined)  # unmatched lines are dropped


class DeployAssetsTests(unittest.TestCase):
    def test_deploy_configs_ship_with_source(self):
        cloud = (ROOT / "deploy/cloudflared-config.yml").read_text(encoding="utf-8")
        caddy = (ROOT / "deploy/Caddyfile").read_text(encoding="utf-8")
        self.assertIn("sojourner-ai.com", cloud)
        self.assertIn("http://127.0.0.1:8766", cloud)
        self.assertIn("reverse_proxy 127.0.0.1:8766", caddy)
        self.assertIn("X-Forwarded-Host", caddy)

    def test_domain_guide_updated(self):
        guide = (ROOT / "docs/CUSTOM_DOMAIN.md").read_text(encoding="utf-8")
        self.assertIn("DNSPod", guide)
        self.assertIn("cloudflared tunnel login", guide)
        self.assertIn("scripts/check_domain.py", guide)
        self.assertIn("ICP 备案", guide)
        self.assertNotIn("路线 B：域名不是你注册的", guide)


if __name__ == "__main__":
    unittest.main()
