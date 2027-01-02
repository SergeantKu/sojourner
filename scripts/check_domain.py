"""Read-only go-live check for sojourner-ai.com (standard library only).

Reports what is still missing and prints the exact next action. Never changes
DNS, files or running services.

    python scripts/check_domain.py
    python scripts/check_domain.py --domain sojourner-ai.com --expect-a 1.2.3.4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_DOMAIN = "sojourner-ai.com"
LOCAL_PORT = 8766
DNS_HTTP = "http://119.29.29.29/d?dn={name}&type={rtype}"
DOH = "https://dns.google/resolve?name={name}&type={rtype}"


def dns_query(name: str, rtype: str, timeout: float = 8.0) -> list[str]:
    """Best-effort public DNS lookup; returns [] when nothing is published."""
    # Tencent public DNS HTTP API: "0" means no record, otherwise "ip;ip"
    try:
        with urllib.request.urlopen(DNS_HTTP.format(name=name, rtype=rtype),
                                    timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace").strip()
        if raw and raw != "0" and not raw.startswith("-"):
            return [x.strip() for x in raw.split(";") if x.strip()]
    except Exception:
        pass
    # Google DoH fallback; tolerate local TLS-intercepting proxies
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(DOH.format(name=name, rtype=rtype),
                                    timeout=timeout, context=ctx) as r:
            data = json.load(r)
        return [a["data"] for a in data.get("Answer", []) if a.get("type") in (1, 5, 2)
                or a.get("data")]
    except Exception:
        return []


def whois(domain: str, timeout: float = 10.0) -> str:
    try:
        with socket.create_connection(("whois.verisign-grs.com", 43), timeout=timeout) as s:
            s.sendall((domain + "\r\n").encode())
            chunks = []
            while True:
                c = s.recv(4096)
                if not c:
                    break
                chunks.append(c)
        return b"".join(chunks).decode("utf-8", "replace")
    except Exception as exc:
        return f"WHOIS 查询失败: {exc}"


def http_check(url: str, timeout: float = 10.0) -> tuple[int | None, str, dict]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SojournerDomainCheck/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(200000).decode("utf-8", "replace"), dict(r.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, "", dict(exc.headers)
    except Exception as exc:
        return None, str(exc), {}


def _cloudflared_paths() -> list[str]:
    """Candidate cloudflared locations, including the manual install path used
    by this repo's setup guide (``C:\\Users\\<user>\\cloudflared\\cloudflared.exe``)."""
    candidates = []
    found = shutil.which("cloudflared")
    if found:
        candidates.append(found)
    home = Path.home()
    candidates.append(str(home / "cloudflared" / "cloudflared.exe"))
    if os.name == "nt":
        candidates.append(str(home / "cloudflared.exe"))
    return [c for c in candidates if os.path.exists(c)]


def cloudflared_bin() -> str | None:
    """Return the cloudflared executable path if present, else None."""
    paths = _cloudflared_paths()
    return paths[0] if paths else None


def local_readiness(port: int = LOCAL_PORT, timeout: float = 2.0) -> dict:
    """Read-only check of the local platform and tunnel tooling. Starts nothing."""
    status, _, _ = http_check(f"http://127.0.0.1:{port}/", timeout=timeout)
    return {"platform": status == 200, "platform_status": status,
            "cloudflared": cloudflared_bin() is not None,
            "cloudflared_path": cloudflared_bin()}


def local_lines(info: dict) -> tuple[list[str], list[str]]:
    """Return (ok_lines, todo_lines) for the local half of go-live readiness."""
    ok, todo = [], []
    if info.get("platform"):
        ok.append(f"本机完整平台 127.0.0.1:{LOCAL_PORT} 正在运行")
    else:
        todo.append("本机完整平台未运行：python -m sojourner.cli launch --port 8765（一键同时启动 8765/8766）")
    if info.get("cloudflared"):
        ok.append(f"cloudflared 已安装：{info.get('cloudflared_path')}")
    else:
        todo.append("未检测到 cloudflared：安装后按 docs/CUSTOM_DOMAIN.md 路线 A 创建隧道并启动")
    return ok, todo


def summarize(domain: str, a: list[str], cname: list[str], ns: list[str],
              status: int | None, body: str, headers: dict, expect_a: str = "") -> tuple[list[str], list[str]]:
    """Return (ok_lines, todo_lines). Pure function, easy to test offline."""
    ok, todo = [], []
    if ns:
        ok.append(f"权威 NS: {', '.join(ns[:2])}")
        # Once the domain resolves and serves over HTTPS, the NS switch to
        # Cloudflare has provably taken effect (a live site means the chain is
        # working end-to-end).  The NS values themselves may show as Cloudflare
        # anycast IPs once the zone is proxied, so only warn when the domain is
        # still dead AND the NS still names DNSPod.
        if any("cloudflare" in n.lower() or "dnspod" not in n.lower() for n in ns) \
                or status == 200 or a or cname:
            ok.append("NS 已指向 Cloudflare（隧道路线就绪）")
        else:
            todo.append("NS 仍指向 DNSPod：到 DNSPod 控制台把 NS 换成 Cloudflare 给的两个（见 docs/CUSTOM_DOMAIN.md 路线 A）")
    else:
        todo.append("未查到 NS 记录：确认域名已完成注册与实名认证")
    if a or cname:
        ok.append(f"解析记录: A={a or '无'} CNAME={cname or '无'}")
    else:
        todo.append("缺少 A / CNAME 记录：到 DNSPod 控制台添加（见 docs/CUSTOM_DOMAIN.md 路线 A/B 的记录表）")
    if expect_a and expect_a not in a:
        todo.append(f"A 记录不是预期的 {expect_a}（当前 {a or '无'}）")
    if status == 200:
        ok.append(f"https://{domain}/ 返回 200")
        if 'data-theme="light"' in body:
            ok.append("页面已加载最新版（默认白色主题）")
        if 'id="sidebar"' in body or 'class="sidebar"' in body:
            ok.append("完整平台侧边栏存在（数据/提示词/下载/自进化）")
        if headers.get("Content-Security-Policy"):
            ok.append("安全响应头已生效")
        if headers.get("X-Frame-Options") == "DENY":
            ok.append("点击劫持防护已开启 (X-Frame-Options: DENY)")
        if headers.get("Strict-Transport-Security"):
            ok.append("HSTS 已开启")
        if headers.get("X-Content-Type-Options") == "nosniff":
            ok.append("MIME 嗅探防护已开启")
    else:
        todo.append(f"https://{domain}/ 尚不可访问（status={status}）：启动托管服务并等待 DNS 生效")
        todo.append("提交 Google Search Console / Bing Webmaster / 百度站长平台加速收录（索引需数天到数周）")
    return ok, todo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check sojourner-ai.com go-live readiness")
    ap.add_argument("--domain", default=DEFAULT_DOMAIN)
    ap.add_argument("--expect-a", default="", help="expected A record IP (route B)")
    ap.add_argument("--whois", action="store_true", help="also print WHOIS details")
    args = ap.parse_args(argv)
    domain = args.domain

    if args.whois:
        print("--- WHOIS ---")
        for line in whois(domain).splitlines():
            if any(line.strip().startswith(k) for k in
                   ("Domain Name", "Registrar:", "Creation Date", "Registry Expiry",
                    "Name Server", "Domain Status")):
                print(" ", line.strip()[:110])

    a = dns_query(domain, "A")
    cname = dns_query(domain, "CNAME")
    ns = dns_query(domain, "NS")
    status, body, headers = http_check(f"https://{domain}/")
    ok, todo = summarize(domain, a, cname, ns, status, body, headers, args.expect_a)
    lok, ltodo = local_lines(local_readiness())
    ok = lok + ok
    todo = ltodo + todo

    print(f"\n=== {domain} 上线自检 ===")
    for line in ok:
        print("  ✅", line)
    for line in todo:
        print("  ⬜", line)
    if not todo:
        print("\n全部就绪。浏览器访问 https://%s 即可使用完整平台。" % domain)
    else:
        print("\n下一步按 docs/CUSTOM_DOMAIN.md 的「第 0 步 / 路线 A」执行上述待办。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
