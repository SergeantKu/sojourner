# sojourner-ai.com 正式域名上线指南

> 状态（2027-01-01 WHOIS / 公共 DNS 实测）：域名**已注册并归属本人**，注册商
> **DNSPod, Inc.**，创建于 2027-01-01，到期 2028-01-01，状态 `ok`（无冻结/争议）。
> 权威 NS：`ALBERTA.DNSPOD.NET` / `CONDOR.DNSPOD.NET`。
> **目前 A / CNAME 记录为空**——这就是浏览器打不开、搜索引擎搜不到的唯一原因。

代码侧已全部对齐 `sojourner-ai.com`（`SOJOURNER_DOMAIN` 默认值、网页标题、
canonical、PWA manifest、下载接口 `domain` 字段、README、测试）。**剩下只需两步：
① 在 DNSPod 加解析记录；② 启动一个公网可达的托管服务。**

---

## 第 0 步：随时自检

```bash
python scripts/check_domain.py                 # 检查本机就绪 / DNS / HTTPS / 页面 / 安全头
python scripts/check_domain.py --domain sojourner-ai.com --expect-a <IP>
```

脚本不会修改任何东西，只报告「缺什么、下一步做什么」；其中「本机就绪」段会只读探测
`127.0.0.1:8766` 完整平台是否在跑、以及 `cloudflared` 是否已安装，并给出可直接复制的启动命令。

---

## 路线 A：Cloudflare Tunnel（零月租、免备案，推荐先跑通）

公网流量由 Cloudflare 转发到你本机，**不需要公网 IP、不需要开放路由器端口、不需要 ICP 备案**，
HTTPS 证书自动签发。本机 `launch` 双服务（8765 模型 API + 8766 完整平台）保持不变。

### 1. 把域名接入 Cloudflare（一次性）

1. 注册 [Cloudflare](https://dash.cloudflare.com/sign-up) 免费账号 → 「添加站点」→ 输入 `sojourner-ai.com` → 选 Free 计划。
2. Cloudflare 会给出两个 Nameserver（形如 `xxx.ns.cloudflare.com`）。
3. 到 [DNSPod 控制台](https://console.dnspod.cn) → 我的域名 → `sojourner-ai.com` →
   「DNS 服务器 / 修改 DNS」把 `ALBERTA.DNSPOD.NET`、`CONDOR.DNSPOD.NET` 换成 Cloudflare 给的两个 NS。
   生效通常需要几分钟到几小时，用第 0 步脚本检查 NS。

> 不想换 NS？可跳过本步直接用**第 3 步的 CNAME 记录**方式（在 DNSPod 保留 NS，
> 只加一条 CNAME；Cloudflare 侧仍需要账户里的隧道，DNS 记录需手工添加）。

### 2. 本机安装并登录 cloudflared

```bash
# Windows: winget install --id Cloudflare.cloudflared
# macOS:   brew install cloudflare/cloudflare/cloudflared
# Linux:   见 https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
cloudflared tunnel login                 # 浏览器授权，选择 sojourner-ai.com
cloudflared tunnel create sojourner
cloudflared tunnel route dns sojourner sojourner-ai.com
```

`route dns` 会自动在 Cloudflare 上创建指向 `<tunnel-id>.cfargotunnel.com` 的 CNAME。
若保留 DNSPod 的 NS，则在 DNSPod 手工添加：

| 主机记录 | 记录类型 | 记录值 | TTL |
| --- | --- | --- | --- |
| `@` | CNAME | `<tunnel-id>.cfargotunnel.com` | 600 |
| `www` | CNAME | `<tunnel-id>.cfargotunnel.com` | 600 |

### 3. 配置与启动

复制 `deploy/cloudflared-config.yml` 到 `~/.cloudflared/config.yml`，填入 `tunnel` 与
`credentials-file` 路径（由 `tunnel create` 生成）：

```bash
python -m sojourner.cli launch --port 8765      # 本机：8765 模型 + 8766 完整平台
cloudflared tunnel run sojourner                # 另开一个终端
# 开机自启：cloudflared service install && cloudflared service start
```

完成后 **https://sojourner-ai.com** 就是你这台电脑上的完整 Sojourner AI：
聊天走本地 1.5B 模型、自进化面板、数据工作台、下载中心全部可用（本机回环绑定，
按既有安全默认，自进化执行默认开启）。

> 注意：反代必须保留原始 Host。cloudflared / Caddy 默认会保留；若自行改写 Host，
> 服务端也支持 `X-Forwarded-Host`（仅当它看到回环 Host 时信任，防伪造，见
> `server.py: _same_origin`）。

---

## 路线 B：云服务器 + Caddy（独立公网服务）

| 主机记录 | 记录类型 | 记录值 | TTL |
| --- | --- | --- | --- |
| `@` | A | `<服务器公网 IP>` | 600 |
| `www` | A | `<服务器公网 IP>` | 600 |

⚠️ 域名注册商在腾讯云（境内）、解析指向**境内服务器**时，必须先完成 **ICP 备案**
（腾讯云控制台免费办理，约 1–2 周），否则 80/443 会被接入商阻断。选中国香港/海外
服务器或路线 A 可免备案。

```bash
# 服务器上（推荐用网页端「下载中心」的源码 zip，或离线同步包）
python -m pip install -e .
cp deploy/Caddyfile /etc/caddy/Caddyfile
sudo systemctl enable --now caddy
# 本机服务（Caddy 会自动申请并续期 Let's Encrypt 证书）：
SOJOURNER_EVOLUTION=0 python -m sojourner.web.server   # 公网部署：训练执行默认禁用
```

`deploy/Caddyfile` 已配置 `reverse_proxy 127.0.0.1:8766` 并保留 Host。若还要对外提供
模型 API，用 Settings 中「自定义 API」指向你自己的 OpenAI 兼容端点，或另加一条
`/v1/*` 反代到 8765（注意加 API Key 鉴权）。

---

## 上线后清单

- [ ] `python scripts/check_domain.py` 全绿（NS / A 或 CNAME / HTTPS / 首页 200 / `data-theme="light"`）
- [ ] 浏览器打开 `https://sojourner-ai.com`，确认侧边栏有 ▦ 数据 / ✦ 提示词 / ⬇ 下载 / ⟳ 自进化
- [ ] 手机、平板同域名访问可用（PWA 可安装到桌面）
- [ ] 提交搜索引擎收录（Google Search Console / Bing Webmaster / 百度站长平台，验证域名所有权）
- [ ] 若走路线 B：确认 ICP 备案通过、证书自动续期
- [ ] 域名到期前开启自动续费（当前到期 2028-01-01）

搜索引擎**不会立刻出现**：DNS 生效 + 抓取 + 索引通常需要数天到数周；提交站长平台可加速。
这与代码无关，是全网索引的自然流程。
