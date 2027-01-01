"""Guardrails for the dependency-free web client's regression fixes."""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "sojourner/web/static/app.js"


def _function_body(source: str, name: str) -> str:
    start = source.find(f"function {name}(")
    if start < 0:
        return ""
    brace = source.find("{", start)
    depth = 0
    for i in range(brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[brace:i + 1]
    return ""


class WebFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = APP_JS.read_text(encoding="utf-8")

    def test_js_syntax_if_node_available(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        proc = subprocess.run([node, "--check", str(APP_JS)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_empty_search_result_does_not_reference_undefined_q(self):
        body = _function_body(self.source, "renderConvList")
        self.assertIn("state.search.trim()", body)
        self.assertNotIn("${q ?", body)

    def test_evolution_stop_button_bound_while_running(self):
        body = _function_body(self.source, "renderEvolutionBody")
        binding = body.find("$('evoStopBtn').onclick")
        early_return = body.find("if (running) streamEvolutionJob")
        self.assertGreater(binding, 0)
        self.assertGreater(early_return, 0)
        self.assertLess(binding, early_return)

    def test_evolution_stream_is_deduplicated(self):
        body = _function_body(self.source, "streamEvolutionJob")
        self.assertIn("state.evoStreamId === jid", body)
        self.assertIn("state.evoStreamId = null", body)

    def test_evolution_options_are_clamped_and_persisted(self):
        body = _function_body(self.source, "collectEvoOpts")
        self.assertIn("localStorage.setItem('soj_evo_opts'", body)
        self.assertIn("Math.max(low, Math.min(high", body)

    def test_downloads_panel_is_wired(self):
        html = (ROOT / "sojourner/web/static/index.html").read_text(encoding="utf-8")
        self.assertIn('data-panel="downloads"', html)
        self.assertIn('panel === \'downloads\'', self.source)
        self.assertIn("api('/api/downloads')", self.source)

    def test_data_lab_is_wired_and_self_contained(self):
        html = (ROOT / "sojourner/web/static/index.html").read_text(encoding="utf-8")
        lab = (ROOT / "sojourner/web/static/data_lab.js").read_text(encoding="utf-8")
        self.assertIn('data-panel="data"', html)
        self.assertIn('src="/static/data_lab.js"', html)
        self.assertIn('id="dataLab"', html)
        self.assertIn("panel === 'data'", self.source)
        self.assertIn("/api/data/upload", lab)
        self.assertIn("/api/data/run", lab)
        self.assertNotIn("http://", lab)
        self.assertNotIn("https://", lab)

    def test_endless_evolution_is_wired(self):
        self.assertIn("evoEndlessBtn", self.source)
        self.assertIn("startEvolution('endless')", self.source)
        self.assertIn("evoStallLimit", self.source)
        self.assertIn("stall_limit", self.source)
        self.assertIn("停滞停止", self.source)

    def test_data_lab_js_syntax_if_node_available(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        proc = subprocess.run([node, "--check", str(ROOT / "sojourner/web/static/data_lab.js")],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


    def test_search_and_think_modes_are_wired(self):
        html = (ROOT / "sojourner/web/static/index.html").read_text(encoding="utf-8")
        self.assertIn('id="deepThinkBtn"', html)
        self.assertIn('id="webSearchBtn"', html)
        self.assertIn("web_search: !!state.settings.web_search", self.source)
        self.assertIn("deep_think: !!state.settings.deep_think", self.source)
        self.assertIn("chunk.sojourner_search", self.source)
        self.assertIn("delta.reasoning_content", self.source)
        self.assertIn("thinkHtml(", self.source)
        self.assertIn("sourcesHtml(", self.source)
        css = (ROOT / "sojourner/web/static/styles.css").read_text(encoding="utf-8")
        self.assertIn(".mode-btn.on", css)
        self.assertIn(".think-box", css)

if __name__ == "__main__":
    unittest.main()
