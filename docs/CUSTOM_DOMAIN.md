# 自定义域名上线指南（以 sojourner-ai.com 为例）

## 现状核查（2027-01-01 实测）

| 项目 | 结果 |
| --- | --- |
| 域名注册状态 | **已注册**：2026-09-29 经腾讯 DNSPod 注册，有效期至 2031-09-29 |
| DNS 解析记录 | **无任何记录**（无 A / AAAA / CNAME），所以浏览器和搜索引擎都"找不到这个网址" |
| 结论 | 域名存在但没有指向任何服务器。**需要先确认注册人，再配置解析与托管** |

先用 WHOIS 确认注册人是否是你本人（注册商为 DNSPod/腾讯云，管理入口在腾讯云控制台）：

```bash
python - <<'EOF'
import socket
with socket.create_connection(('whois.verisign-grs.com', 43), timeout=10) as s:
    s.sendall(b'sojourner-ai.com\r\n')
    print(s.recv(65536).decode('utf-8', 'replace'))
EOF
```

---

## 路线 A：域名是你（或你的腾讯云账号）注册的

登录 [腾讯云 DNSPod 控制台](https://console.dnspod.cn) → 「我的域名」→ sojourner-ai.com → 「添加记录」，按所选托管路线添加解析。

### A1. 家用电脑托管（免费，推荐先用这条）

用 Cloudflare Tunnel 把公网域名指向家里没有公网 IP 的电脑，自动 HTTPS，无需备案（解析走 Cloudflare）：

```bash
# 1. 准备：注册 cloudflare.com（免费）并把域名的 NS 改到 Cloudflare，
#    或在 DNSPod 直接添加 CNAME 记录：@ -> <tunnel-id>.cfargotunnel.com
# 2. 家用电脑上：
cloudwall tunnel login                      # 浏览器授权
cloudflared tunnel create sojourner
cloudflared tunnel route dns sojourner sojourner-ai.com
# 3. ~/.cloudflared/config.yml：
#    tunnel: sojourner
#    credentials-file: <上一步生成的 .json 路径>
#    ingress:
#      - hostname: sojourner-ai.com
#        service: http://localhost:8766
#      - service: http_status:404
# 4. 启动 Sojourner 与隧道（开机自启可用 cloudflared service install）：
python -m sojourner.web.server              # 本机 8766
cloudflared tunnel run sojourner
```

此后 https://sojourner-ai.com 即是你电脑上完整的 Sojourner AI（含本地模型与自进化——本机回环启动，面板默认可用）。

### A2. 云服务器托管

1. 买一台轻量云服务器（2 核 2G 起步即可跑网页端；跑本地模型建议 8G+ 显存的 GPU 机型或继续用你自己的显卡电脑 + A1 隧道）。
2. DNSPod 添加 A 记录：`@` → 服务器公网 IP。
3. 服务器上部署并配 HTTPS（Caddy 自动签发证书）：

```bash
# 上传源码（或用网页端「下载中心」的源码 zip）后：
python -m pip install -e .
nohup python -m sojourner.web.server --port 8766 >/dev/null 2>&1 &
# /etc/caddy/Caddyfile：
#   sojourner-ai.com {
#       reverse_proxy 127.0.0.1:8766
#   }
sudo systemctl enable --now caddy
```

### 国内合规提醒

- 域名注册商在腾讯云（境内）且解析指向境内服务器时，**必须完成 ICP 备案**才能开放 80/443（否则接入商会阻断）。备案在腾讯云控制台免费办理，约 1–2 周。
- 走路线 A1（Cloudflare 隧道，解析在境外）则不需要备案，但境内访问速度可能一般。

---

## 路线 B：域名不是你注册的

WHOIS 显示注册人不是你时，该域名已被他人持有至 2031 年，无法注册获得。可选：

1. **联系持有人购买/转让**（WHOIS 里有注册商滥用邮箱，可尝试询问）。
2. **换一个确实可注册的域名**：先查后买，例如 `sojourner-ai.com`、`sojourner.chat`、`getsojourner.com`。查询同样可用上面的 WHOIS 脚本，返回 `No match for` 即可注册。

---

## 部署时的注意事项

- Sojourner 网页服务自动监听 `PORT` 环境变量；反向代理后正常工作，无需改代码。
- 公网部署的既有安全默认：自进化训练执行与数据代码运行默认禁用；本机回环（`127.0.0.1` 启动）或私网地址绑定默认可用。
- 若托管在你自己的电脑上，按「路线 A1」本机回环启动即可保留完整自进化面板。
