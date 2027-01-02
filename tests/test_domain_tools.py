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
