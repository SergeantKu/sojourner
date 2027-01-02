<p align="center">
  <img src="assets/sojourner-logo.svg" alt="Sojourner AI" width="128" height="128">
</p>

<h1 align="center">Sojourner AI</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/dependencies-stdlib%20core-green.svg" alt="stdlib core">
  <img src="https://img.shields.io/badge/author-Shaojun%20Gu-purple.svg" alt="Author: Shaojun Gu">
</p>

A from-scratch local coding agent (stdlib-only Python) plus a compliant LoRA/QLoRA SFT pipeline for
DeepSeek open-weight models. Small enough to train on a 6GB GTX 1060, clean enough to share.

一个从零实现的本地编程 Agent 框架，以及一套**合规**的 DeepSeek 开源模型 SFT / 蒸馏数据流水线。
项目包含可运行的 Agent、工具调用协议渲染器、手写 SFT 数据和训练脚本；在 GTX 1060 6GB 上
完成了真实训练，并跑通了「Sojourner 模型驱动 Sojourner Agent」的端到端闭环。

| 项目状态 | |
| --- | --- |
| 在线站点 | **https://sojourner-ai.com**（Cloudflare Tunnel，已上线） |
| 离线单测 | 313 项，全部通过（无需 API / GPU） |
| 作者 | Shaojun Gu |
| 许可证 | MIT（代码、SFT 数据、适配器权重） |
| 实测训练 | 1.5B 底座 + LoRA，GTX 1060 6GB，84 步 / 16.8 分钟 |
| 模型卡 | [MODEL_CARD.md](MODEL_CARD.md) |

## 特性

- **纯标准库 Agent 核心**：工具注册表、分层权限门、步数预算、上下文压缩、JSONL 轨迹记录、实时步骤输出。
- **多种后端**：任意 OpenAI 兼容端点（DeepSeek API、vLLM、Ollama……）或本地 fp16 Hugging Face 模型（默认贪心，可选 best-of-N 采样挑选有效工具调用）。
- **本地 OpenAI 兼容服务 + 完整平台一键启动**：`sojourner serve` 在本机起 `/v1/chat/completions`；`sojourner launch` 同时启动模型后端（8765）**和完整网页平台（8766：数据工作台/自进化/下载部署/设置）**，浏览器直接打开完整平台。不联网、零平台 token、无限次调用。
- **环境验证式自进化**：`sojourner evolve` 自动「合成任务 → 回放验证 → 累积 SFT → 训练 → 评测 → 达标才晋升」，全程只用本机，失败自动回滚；`--endless` 无限模式带课程定向、停滞保护与优雅停止。
- **真实的 SFT 流水线**：运行轨迹 → `{"messages": [...]}` 数据集 → LoRA/QLoRA 训练 → 合并权重。
- **DeepSeek 原生工具协议**：`native_format.py` 统一训练渲染与本地推理解析，绕开原版聊天模板的缺陷。
- **免费开源下载与跨设备本地部署**：网页端「⬇ 下载 / 部署」提供完整源码包、Windows/macOS/Linux/Android(Termux)/iOS 一键启动脚本、MIT 底座下载器与本地模型权重流式打包；手机/平板同一 Wi-Fi 访问或 PWA 安装即可无限使用。
- **本地数据工作台**：上传 CSV / TSV / Excel(.xlsx) / JSON / JSONL / Python 代码或直接粘贴内容，做清洗流水线、描述统计、分组聚合、相关性、质量洞察与 SVG 图表，并可运行受限 Python 分析脚本；纯标准库解析 Excel，不依赖 openpyxl 或任何外部服务。
- **面向公网的网络安全加固**：SSRF 防护（拒绝内网/元数据地址与 `file://`/`gopher://` 等非 http 协议）、Host 头校验（防 DNS 重绑定与 Host 注入）、基于 IP 的令牌桶限流（聊天/搜索/上传/自进化/代码执行分桶）、同源校验、收紧的 CSP 与 `X-Frame-Options: DENY`、JSON 常量注入防护、路径穿越拦截与数据沙箱内存上限——详见 `sojourner/web/security.py`。
- **公网访问令牌**：可选 `SOJOURNER_ACCESS_TOKEN` 环境变量，设置后公网部署要求所有请求携带令牌（`Cookie: sojourner_token` 或 `X-Sojourner-Token` 头），未授权者只见访问验证门页、拿不到任何数据与算力；本机/回环部署不受影响。
- **小而透明**：没有魔法依赖，README 里的每个命令都在本仓库实测过。

## 边界声明（请先读）

本项目**不包含、也不得使用**任何泄露、闭源或未授权的代码与模型输出（例如 2026 年 3 月外流的
Claude Code 源码）：

- 泄露的客户端源码不含任何模型的权重、logits 或训练语料，**无法用于蒸馏模型**；
- 它受版权保护，将其纳入训练集属于复制使用，并可能让模型复现源码片段；
- 因此本仓库的架构思路全部来自公开技术讨论，代码为独立实现（clean-room），训练语料只有自产的手写对话与自有任务。

## 安装

```bash
git clone <your-fork-or-repo-url>
cd sojourner

# Agent 核心：零依赖，仅需 Python >= 3.10
python -m pip install -e .

# 可选：训练与本地推理依赖（需要 CUDA 更佳）
python -m pip install -e ".[train]"
```

安装后可直接使用 `sojourner` 命令（或等价的 `python -m sojourner.cli`）。

## 快速开始

```bash
# 1) 离线自测：不需要 API、不需要 GPU
python -m unittest discover -s tests -v

# 2) 接入 DeepSeek API 或任意 OpenAI 兼容端点
export SOJOURNER_API_KEY=sk-...            # 或 DEEPSEEK_API_KEY
export SOJOURNER_MODEL=deepseek-chat       # 默认
export SOJOURNER_BASE_URL=https://api.deepseek.com/v1
sojourner run "create hello.py that prints hi and run it" --mode ask --workspace ./playground

# 3) 只用本地显卡跑训练好的 Sojourner 模型（见下文“训练”）
sojourner run "Create hello.py that prints 'hello from Sojourner' and run it." \
  --local-model checkpoints/sojourner-lora-merged --mode auto --workspace ./playground
```

模式说明（参考 DeepSeek 的**操作权限三档**）：`full` 完全操作——AI 直接编辑文件、运行命令、驱动桌面应用与网页；`ask` 需授权——写文件、非常规 shell、GUI/浏览器操作逐条询问；`readonly` 不允许——只读与安全查询。`auto` 是 `full` 的旧别名，仍可识别。
运行时终端会逐步打印每一步的工具调用与返回，`--quiet` 可关闭。

> 权限层是策略层而非安全沙箱，真正的隔离需要容器或虚拟机。`full` 模式会放行 denylist 之外的任意 shell 命令，请只在自己信任的工作区使用。真实 GUI/浏览器控制（操作桌面应用与网页）还需安装并授权对应的浏览器/电脑控制插件，否则相关工具会如实返回「能力未启用」。

## 目录结构

```
sojourner/
├── sojourner/            # Agent 核心（纯标准库；local_hf 按需导入 torch）
│   ├── llm.py            #   OpenAI 兼容接口客户端（DeepSeek API / vLLM / Ollama 等）
│   ├── permissions.py    #   分层权限门：sandbox → denylist → allowlist → tier（full/ask/readonly 三档 + GUI 分级）
│   ├── tools.py          #   工具注册表与内置工具
│   ├── agent.py          #   Agent 循环、步数预算、上下文压缩
│   ├── trace.py          #   轨迹记录与 SFT 导出
│   ├── native_format.py  #   DeepSeek 原生工具调用格式的渲染与解析
│   ├── local_hf.py       #   本地 HF 推理后端（fp16 单卡 / cpu，接 --local-model）
│   ├── checks.py         #   环境侧校验（文件存在 / 命令退出码 + 关键字），评测与自进化共用
│   ├── evolution.py      #   环境验证式自进化引擎（合成、验证、去重、训练、评测、晋升门）
│   ├── grpo.py           #   GRPO 组相对策略优化的核心数学（组内 advantage + clipped 目标 + KL 正则，离线可测）
│   ├── task_pool.py      #   持久化、去重的任务池（SFT / 自博弈 / RL 三方共用）
│   ├── serve.py          #   本地 OpenAI 兼容 HTTP 服务（stdlib，零平台 token）
│   ├── ui.py             #   自包含本地聊天页（无 CDN、无外部请求）
│   ├── cli.py            #   命令行入口：run / export / serve / launch / web / evolve
│   └── web/              #   网页版后端与静态资源（stdlib，sojourner-ai.com）
│       ├── server.py     #   单端口 HTTP 服务：静态资源 / 会话 / SSE / 流式下载 / 数据 API
│       ├── downloads.py  #   免费开源包与跨平台脚本生成、模型权重流式 ZIP
│       ├── evolution_jobs.py # 网页自进化任务执行器（复用 CLI 与晋升门）
│       ├── data_lab.py   #   纯标准库数据引擎：CSV/XLSX/JSON 解析、清洗、统计、受限 Python
│       └── static/       #   index.html / styles.css / app.js / data_lab.js / logo.svg / manifest
├── data/
│   ├── seed_tasks.jsonl  #   8 个自拟沙箱任务，用于采集轨迹和评测
│   ├── make_seed_sft.py  #   生成手写 SFT 数据（自产，无外部语料）
│   ├── sft.jsonl         #   48 条 Sojourner 工具调用对话
│   ├── selfplay_tasks.jsonl  # 6 个带自动校验的小题，用于自博弈数据采集（可被 --synthesize 生成的 9 类任务取代）
│   └── auto_sft.jsonl    #   自进化累积的、经环境校验通过的轨迹
├── train/
│   ├── train_lora.py     # LoRA / QLoRA SFT 训练脚本（支持 --merge / --val-ratio / --assistant-only / 早停）
│   ├── train_grpo.py     # GRPO 强化学习训练环（任务池取题 → 组 rollout → checks 奖励 → 策略梯度）
│   ├── eval_agent.py     # 种子任务端到端评测（产物/命令检查，支持 --local-model）
│   └── self_play.py      # 本地模型做题 + 自动校验筛选（只保留通过轨迹；支持 --synthesize 复用 9 类任务生成器）
├── assets/
│   ├── sojourner-logo.svg  # 品牌标识矢量源（渐变圆角 + S 轨迹与星芒）
│   └── sojourner-logo.png  # 512x512 透明 PNG
├── desktop/
│   ├── make_icon.py      # 纯标准库生成 ICO / PNG / SVG（SDF 抗锯齿）
│   ├── sojourner.ico     # 桌面快捷方式图标（6 种尺寸）
│   └── make_shortcut.py  # 纯标准库生成 Windows .lnk（MS-SHLLINK，无需 COM）
├── scripts/
│   └── publish_github.py # 一键创建公开 GitHub 仓库并推送（需自己的 token）
├── evolution/           # 自进化状态、逐轮历史与产物（git 忽略）
├── tests/                # 313 项离线单测（脚本化假模型，无需 API / GPU）
├── MODEL_CARD.md         # Sojourner-1.5B 模型卡
├── CONTRIBUTING.md       # 贡献指南
├── pyproject.toml        # 可安装包定义（core 零依赖，train 为可选依赖组）
└── LICENSE               # MIT
```

## 架构要点（对照公开设计思路的独立实现）

| 设计思路 | 本项目位置 |
| --- | --- |
| 每一层独立判断，任一层拒绝即中止 | `permissions.py`：`sandbox`（路径越界）→ `denylist`（破坏性命令硬拦）→ `allowlist`（只读命令放行）→ `tier`（full 完全操作 / ask 需授权 / readonly 不允许，含 GUI 与浏览器操作分级） |
| 能力以工具注册表暴露 | `tools.py`：`read_file`、`write_file`、`edit_file`、`list_dir`、`run_shell`、`finish` |
| 循环 + 步数上限 + 显式收尾 | `agent.py`：每一步记录 assistant 回复与工具结果，必须调用 `finish` 才算成功 |
| 上下文变长后压缩旧工具输出 | `agent.py::_compact` |
| 把运行过程沉淀为训练数据 | `trace.py`：每次运行写 JSONL 轨迹，成功运行可导出 `{"messages": [...]}` |

## 网页版 Sojourner AI（sojourner-ai.com）

一个完整的 AI 平台式网页前端，纯标准库后端 + 零依赖前端，单端口即可部署：

```bash
sojourner web --port 8766            # 或 python -m sojourner.web.server
# 部署环境：PORT=8766 HOST=0.0.0.0 python -m sojourner.web.server
```

浏览器打开 `http://127.0.0.1:8766/`；品牌域名为 **sojourner-ai.com**（`<link rel="canonical">`、标题、manifest、图标均已配置）。

**功能**：多会话管理（新建/全文搜索/置顶/重命名/删除/批量导出/清空）、Markdown 与代码块一键复制、SSE 流式输出与停止生成、重新生成/编辑消息、工具调用折叠展示、提示词库与 `/` 斜杠指令、文本/代码文件附加上下文、Markdown/JSON 导入导出、深浅主题、快捷键（⌘K 搜索 / Alt+N 新对话 / Esc 停止）、PWA manifest、移动端适配。

**全网搜索 + 深度思考（类 DeepSeek）**：输入框下方两个开关可叠加使用。
「⌕ 联网搜索」由服务端纯标准库直连免密钥公开搜索源（Bing RSS → DuckDuckGo HTML → Wikipedia 兜底链），
把结果作为带 `[1]` 编号的可引用资料注入上下文，前端展示来源列表；不调用任何付费 AI 平台、不消耗平台 token。
「◎ 深度思考」对本地 R1 蒸馏模型暴露原生 `<think>` 思维链（以 OpenAI 兼容 `reasoning_content` 增量透传），
前端以可折叠「已深度思考」面板实时展示；演示后端则给出明确标注的确定性分析步骤，绝不伪造思维链。
**两个开关同时打开即为真正的叠加模式**：服务端先用纯本地启发式把问题拆成至多 3 个互补检索词（无 LLM、无密钥、可复现），
分轮检索后按 URL 去重合并（最多 8 条），把「检索计划 / 已获得 N 条资料」作为明确标注的流程记录写入思考流，
再让同一个本地模型基于这批带 `[1]…[n]` 编号的资料做真实分析 pass 并给出带引用的回答；
来源面板显示检索轮次、查询词与每条来源，编号与注入上下文严格一致；叠加模式使用精简的单行资料块（避免 1.5B 小模型复述长上下文），
若模型忘记标注角标，平台会附上**明确标注为「平台自动附上、非模型生成」**的引用清单，绝不伪造思维链或来源。只用其中一个开关时仍是原来的单次检索 / 纯思考行为。
端点：`GET|POST /api/search`、`POST /api/chat`（`web_search` / `deep_think` 参数）。

**隐私与安全**：前端零外部请求（无 CDN、无统计脚本），HTTP 响应带 CSP / `nosniff` / `no-referrer` / `X-Frame-Options`；同源策略拒绝跨源读取或篡改本地会话与自进化任务（不发送 CORS 通配符，校验 `Origin` / `Sec-Fetch-Site`），兼容 curl 等非浏览器客户端；后端校验 Content-Length、拒绝非标准 JSON 常量、校验会话 ID、消息结构与生成参数，静态资源使用 `is_relative_to` 防止路径穿越；`/api/health` 实时报告本地模型在线状态，状态灯只反映实际生效后端。

**自进化面板**（侧栏「⟳ 自进化」）：把 `sojourner evolve` 引擎直接接入网页——查看轮次/通过率/已验证轨迹/晋升决策与历史，执行「干跑校验」「测量基线」「运行一轮」与「∞ 无限进化」（连续循环、按历史通过率定向生成、停滞自动停止、优雅 STOP），并通过 SSE 实时查看日志、随时停止；可配置每轮合成数、评测样本数、评测/训练步数上限、停滞轮数与训练设备，参数保存在浏览器并受服务端边界钳制。任务复用同一 CLI 与晋升门，全程本地、不调用外部模型或平台 token。此外面板支持「⬆ 导入 SFT」：上传 `.jsonl`/`.json` 对话轨迹文件（≤500 条/次），服务端逐条校验结构（合法 role、至少一条 assistant 消息）、用与合成引擎相同的哈希去重后并入 `data/auto_sft.jsonl`——人工验证的数据与合成数据走同一条训练闭环。端点：`GET /api/evolution`、`POST /api/evolution`、`POST /api/evolution/sft-import`、`GET /api/evolution/jobs/<id>`、`POST /api/evolution/jobs/<id>/cancel`、`GET /api/evolution/stream?job=<id>`。

安全默认：回环地址（`127.0.0.1`）与私网地址（绑定局域网 IP 供手机/平板访问）默认允许执行；面向任意网络的绑定（`0.0.0.0`/`::` 或不可解析主机名）默认禁用训练执行，需显式设置 `SOJOURNER_EVOLUTION=1` 才开启——**平台启动脚本（Windows/macOS/Linux/Termux/iOS）已内置 `SOJOURNER_EVOLUTION=1` 与 `SOJOURNER_DATA_CODE=1`，用脚本部署即默认开启自进化与数据工作台**。完整轮次需要本机 GPU 与 3.4GB 合并权重（GTX 1060 实测约 8 分钟），无 GPU 环境建议使用干跑校验。

### 全渠道自进化

自进化引擎（`sojourner/evolution.py` + 网页面板）随源码全渠道分发，任何设备获取任一发布物都自带完整模块：

| 渠道 | 自进化能力 |
| --- | --- |
| **网站（本机网页版）** | 完整面板：干跑 / 基线 / 单轮 / ∞ 无限进化、课程权重与统计、SSE 日志、优雅停止 |
| **GitHub / 离线同步包** | 源码完整包含 `evolution.py`、网页面板与全部测试；`python -m sojourner.cli evolve --endless` 开箱即用 |
| **电脑（Windows/macOS/Linux）** | 启动脚本默认开启自进化；GPU 训练 + 网页端控制 |
| **手机 / 平板（Android/Termux、iOS、移动浏览器）** | 两种方式：① 本机浏览器打开 `127.0.0.1:8766` 用面板控制干跑/统计（Termux 可跑 CPU 训练）；② 与电脑同一 Wi-Fi 时，直接访问 `http://<电脑IP>:8766` 远程启动/停止/查看进化与实时日志——训练在电脑执行，手机只是控制台 |
| **数据联动** | 「▦ 数据工作台」清洗出的数据集可导出后进入 SFT 池，配合自进化形成「数据 → 训练 → 晋升」闭环 |

### 在线公网部署（一键构建精简站点）

完整检出包含数 GB 模型权重与训练产物，不能直接上传托管沙箱。`scripts/build_site.py` 一键构建只含网页平台的精简目录（约 1.3MB，纯标准库零依赖）：

```bash
python scripts/build_site.py --out ../sojourner-site   # 含 SFT 池与进化状态
python scripts/build_site.py --no-data                 # 无状态构建
# 部署：language=python, startCmd="python -m sojourner.web.server"（自动监听 $PORT 并绑定 0.0.0.0）
```

公网部署的安全默认：自进化训练执行与数据工作台代码运行保持禁用（沙箱无 GPU 且面向任意访客），浏览、演示对话、下载与数据上传可用；训练请在自己的电脑上跑。

## 本地数据工作台（清洗 · 处理 · 分析）

侧栏「▦ 数据工作台」或顶栏 `▦` 打开；也可从首页「上传数据并分析」直接进入。所有文件与结果仅保存在本机 `sojourner/web/data/datasets/`，零外部请求、零平台 token。

- **导入**：拖拽或选择文件（单文件 ≤ 10MB，最多 20000 行 × 100 列），支持 CSV / TSV / TXT / JSON / JSONL / **Excel `.xlsx`/`.xlsm`（纯标准库 zipfile+XML 解析，多工作表可切换）** / Python 与常见代码文件；也可直接粘贴 CSV/JSON/代码。自动识别 UTF-8 / UTF-8 BOM / GB18030 / Latin-1 编码。
- **清洗与处理**：一键标准清洗（去首尾空白 → 删全空行 → 去重 → 数值列中位数填充），或自由组合 14 种算子（缺失删除/填充、按列去重、条件筛选、排序、类型转换、Min-Max / Z-Score 归一化、IQR 异常值缩尾、列选择/删除/重命名、抽样）。每次操作生成新的派生数据集，原始上传文件不被覆盖，可导出 CSV（带 BOM，Excel 友好）或 JSON。
- **分析与可视化**：类型推断、缺失率、重复行、唯一值、分位数/均值/标准差/异常值、Pearson 相关性、按列分组聚合、分布直方图与类别频次图（无外部图表库，纯 SVG）、数据质量提示与中文自动洞察；可一键把分析摘要发送到对话输入框。
- **Python 代码运行**：上传 `.py` 或编辑模板，预置 `df`（自动推断数值列）、`rows`、`columns`、`pd`/`np`/`math`/`statistics`/`re`/`csv`/`json`；把结果赋给 `result` 即可显示为表格并下载 CSV。`df`/`pd`/`np` 在**安装了 pandas / numpy 时**提供完整 DataFrame 支持（`pip install pandas numpy`），未安装时降级为纯标准库（`df` 缺失、仅 `rows`/`columns` 可用）。安全边界为 AST 白名单 + 受限内置函数 + `-I` 隔离子进程 + 超时（默认 10 秒）+ 私有临时目录 + **内存上限**（默认 512MB：POSIX 用 `RLIMIT_AS`，Windows 用 Win32 Job Object 的 `JOB_OBJECT_LIMIT_PROCESS_MEMORY`，失控分配会以 `MemoryError`（Windows）或进程被内存上限终止（POSIX 信号）失败而非耗尽主机内存）；**这是本地可信环境的便利沙箱，并非多租户级安全隔离**。公开部署默认禁用代码执行，需 `SOJOURNER_DATA_CODE=1` 开启（设为 `0` 可在任意环境关闭）。

主要端点：`GET /api/data/capabilities`、`POST /api/data/upload`（原始二进制 + `X-Filename`）、`POST /api/data/paste`、`GET/DELETE /api/data/datasets`、`GET /api/data/datasets/<id>`、`POST /api/data/datasets/<id>/sheet`、`POST /api/data/datasets/<id>/transform`、`GET|POST /api/data/datasets/<id>/analyze`、`GET /api/data/datasets/<id>/export?format=csv|json`、`POST /api/data/run`。

## 免费下载与跨设备本地部署（电脑 / 平板 / 手机）

网页端侧栏「⬇ 下载 / 部署」或首页「免费下载 / 本地部署」入口提供完整下载清单（也可直接用 API）：

- `GET /api/downloads`：下载清单、SHA256、文件大小与局域网地址。
- `GET /downloads/sojourner-0.1.0-source.zip`：完整 MIT 开源包（约 300KB，含源码、训练脚本、网页版、图标、示例数据与全部启动脚本；不含大权重与私人会话记录）。
- `GET /downloads/start-windows.bat` / `start-macos.sh` / `start-linux.sh` / `start-termux.sh` / `start-ios.sh`：各平台一键启动脚本（默认 `HOST=0.0.0.0`、`PORT=8766`，方便手机/平板连接）。
- `GET /downloads/fetch-model.py`：纯标准库下载器，从 Hugging Face 拉取 MIT 底座 `DeepSeek-R1-Distill-Qwen-1.5B`（约 3.4GB，支持断点续传）。
- `GET /downloads/sojourner-git-sync.zip`：仅当运行目录是真实 Git 检出时列出。含完整提交历史 `sojourner-main.bundle`、相对 `origin/main` 的未推送补丁 `sojourner-updates.patch`、`commits.txt` 与 `SYNC.md`；无 GitHub 凭据也能 `git clone` / `git fetch` 或 `git am` 同步最新版本。不含任何凭据、会话或权重。
- `GET /downloads/sojourner-1.5b-merged.zip` / `deepseek-r1-distill-qwen-1.5b-base.zip`：仅当本机存在对应权重时列出，按需流式打包（ZIP_STORED，常量内存，无临时 3.4GB 副本）；解压后用 `python -m sojourner.cli serve --local-model <目录>` 启动本地推理。所有下载支持 `HEAD` 与文件 `Range` 断点续传，仅允许白名单文件名。

**手机 / 平板使用方式**：
1. 电脑运行对应平台启动脚本，终端会打印局域网地址（如 `http://192.168.1.20:8766/`）；
2. 手机和平板连同一 Wi-Fi 打开该地址，浏览器「添加到主屏幕 / 安装应用」即可像 App 一样全屏使用（PWA manifest 已配置）；
3. Android 也可在 Termux 解压源码包并运行 `sh start-termux.sh` 本地起服务；iOS 可在 iSH 运行，或用 Safari 连接电脑端。
4. 在「设置」选择「本地模型」并指向电脑的 `http://<电脑IP>:8765/v1`，即可完全不消耗任何 AI 平台 token、无限次使用；无本地模型时也可使用演示模式或自定义 OpenAI 兼容接口。

**硬件边界（诚实说明）**：1.5B fp16 权重约 3.4GB，手机直接跑完整 PyTorch 推理需要约 4GB 以上内存且不强烈推荐；手机/平板最稳妥的免费无限方案是连接电脑端的本地模型。局域网开放（`HOST=0.0.0.0`）时同网络设备可访问会话数据，请仅在可信 Wi-Fi 下使用；公开部署默认禁用自进化执行。

**后端模式**（设置里可随时切换）：
- `auto`：优先连接本机 `sojourner launch --port 8765` 的真实本地模型；不可用时退到**明确标注的演示模式**，绝不偷偷调用付费 API；
- `local`：直连本地 Sojourner OpenAI 兼容服务，零 token、无限免费；
- `custom`：任意 OpenAI 兼容接口（API Key 仅存浏览器 localStorage，不写入服务器）；
- `demo`：无需模型，用于预览完整交互。

**正式域名上线**：`sojourner-ai.com` 已注册（DNSPod，NS `ALBERTA/CONDOR.DNSPOD.NET`），
代码侧品牌域名已全量对齐。完整上线步骤见 **`docs/CUSTOM_DOMAIN.md`**：两条托管路线
（A：Cloudflare Tunnel 零月租免备案指向本机完整平台；B：云服务器 + `deploy/Caddyfile`），
含 DNSPod 精确记录表、`deploy/cloudflared-config.yml`、ICP 备案提醒与上线清单；
`python scripts/check_domain.py` 随时只读自检「缺什么、下一步做什么」。反代场景服务端支持
`X-Forwarded-Host`（仅在看到回环 Host 时信任，防伪造），同源/CSP 安全约束不降级。

## 本地模型服务（零 token、无限使用）

训练好的权重（MIT）可以完全离线地在本机起一个 OpenAI 兼容服务，不调用任何外部 API、没有平台 token 与次数限制：

```bash
sojourner serve --local-model checkpoints/sojourner-lora-merged --port 8765
# 无 GPU 的机器可用 --device cpu（fp32，较慢但能跑）
```

另开终端或用任意 OpenAI 客户端（`openai` Python 包、Cline、Continue 等）指向 `http://127.0.0.1:8765/v1`：

```bash
curl http://127.0.0.1:8765/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "sojourner-1.5b", "messages": [{"role": "user", "content": "hi"}]}'
```

本机实测（v5 模型）：`GET /v1/models` 返回 200；`POST /v1/chat/completions` 返回标准 OpenAI 响应，
模型直接给出 `finish_reason: "tool_calls"` 与 `write_file` 参数：

```json
{"choices":[{"index":0,"message":{"role":"assistant","content":null,
  "tool_calls":[{"id":"call_1","type":"function",
    "function":{"name":"write_file","arguments":"{\"path\": \"hello.py\", \"content\": \"print('hi from local Sojourner');\\n\"}"}}]},
  "finish_reason":"tool_calls"}]}
```

- 端点：`GET /`（本地聊天页）、`GET /ui`、`GET /v1/models`、`GET /health`、`POST /v1/chat/completions`
  （仅 `stream=false`；`tools` 透传，工具调用以 OpenAI `tool_calls` 格式返回）。
- 可选 `--api-key` 要求 `Authorization: Bearer <key>`；默认只监听 `127.0.0.1`。
- 本地推理带互斥锁串行化 `generate()`：PyTorch 在单张小显卡上并发推理会争抢显存导致 OOM/崩溃，锁保证并发 `chat` 请求排队执行、稳定不崩。
- 全部推理在本机完成：不联网、不消耗任何 AI 平台 token、可无限次调用；费用只有自己的电和硬件。
- 局限：当前 1.5B 权重仍处于「协议可跑、任务能力很弱」阶段（种子评测 0/4），适合本地协议演示或换更强底座后的接入层；不要期待它替代云端大模型。

### 一键启动与桌面快捷方式

```bash
# 加载本地模型 + 起服务 + 自动打开聊天页（等价 serve --open）
sojourner launch --port 8765
```

`sojourner/ui.py` 是一整页自包含 HTML：无 CDN、无外部字体、无统计脚本，唯一请求就是本机的
`/health` 与 `/v1/chat/completions`。模型返回的工具调用会以 JSON 形式展示在气泡里。

Windows 桌面快捷方式可完全离线生成（不需要 PowerShell COM 或第三方库）：

```bash
python desktop/make_icon.py       # 生成 desktop/sojourner.ico（纯标准库写 PNG + ICO）
python desktop/make_shortcut.py   # 在桌面写 "Sojourner AI.lnk"，指向 sojourner launch
python desktop/make_shortcut.py --check   # 回读校验 target / 参数 / 工作目录 / 图标
```

`.lnk` 按 MS-SHLLINK 规范写入 LinkTargetIDList（My Computer → 盘符 → 路径分段）、LinkInfo 回退路径、
工作目录、启动参数与图标位置；图标是渐变圆角底 + 块状 S。双击快捷方式会开一个控制台窗口跑本地服务并自动打开
`http://127.0.0.1:8765/`；关掉控制台即停止服务。

## 采集轨迹 → 导出 SFT 数据

```bash
# 逐个跑 seed 任务（自动模式，无交互），每次运行的轨迹写到 traces/
python - <<'PY'
import json, pathlib
from sojourner.agent import Agent
from sojourner.llm import OpenAICompatLLM
from sojourner.permissions import Policy

llm = OpenAICompatLLM()
root = pathlib.Path("traces").resolve()
for line in pathlib.Path("data/seed_tasks.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    ws = pathlib.Path("runs") / item["id"]
    result = Agent(llm, ws, policy=Policy(ws, "auto"), trace_dir=root).run(item["task"])
    print(item["id"], result.success, result.steps)
PY

# 只导出成功运行；产出每行一条 {"messages": [...]}
sojourner export traces -o data/sft.jsonl
```

想提高数据质量，建议人工或规则过滤掉失败、绕路、靠运气通过的轨迹，并保留更多样化的任务。

## 自博弈验证数据（自动判分筛选）

```bash
python train/self_play.py --local-model checkpoints/sojourner-lora-merged \
    --attempts 2 --samples 2 --out data/auto_sft.jsonl
# 或：不读固定任务文件，改用进化引擎的 9 类任务生成器按种子合成任务（自带 easy/medium/hard 难度）
python train/self_play.py --local-model checkpoints/sojourner-lora-merged \
    --synthesize --count 8 --seed 123 --difficulty-weights '{"easy":1,"medium":1,"hard":2}'
```

- `data/selfplay_tasks.jsonl` 里有 6 个带自动校验的小题（文件存在 + 命令退出码/关键字），每个任务做 2 次 rollout（best-of-2 采样）。
  加上 `--synthesize` 后，自我对弈任务池从这 6 个写死的小题升级为**可参数化无限生成、自带难度分级**的 9 类任务族
  （复用 `sojourner.evolution.generate_specs`，与自进化闭环共用同一套确定性生成器），
  让自博弈覆盖更广的任务分布，而非反复回放同一批固定题目。
- 只有「循环以 finish 结束」且全部 checks 通过的轨迹才会写入 `data/auto_sft.jsonl`，建议人工复核后再并入 SFT 数据集。
- 本机 v5 实测：**0/12 通过**（模型出现 `python3` 不写文件就运行、`write_file` 参数 JSON 损坏、失败后仍 `finish` 谎报成功等），因此未生成自动数据、也未用未验证数据重训。
- Windows 下 `run_shell` 会把 `python3` 规范为 `python`（`sojourner/tools.py::_normalize_command`），避免命令因别名不存在而失败。

## 自进化闭环（环境验证、失败回滚）

`sojourner evolve` 实现的是**可审计、可复现的环境验证式自改进**，不依赖外部教师模型或平台输出：

| 步骤 | 做什么 | 由谁判定 |
| --- | --- | --- |
| 1 合成 | 按 `--seed` 确定性生成参数化任务（CLI 脚本 / unittest 模块 / 数据文件 + 脚本 / 排序过滤 / 字符串格式化 / 修复坏代码 / JSON↔CSV 转换 / 多文件模块导入 / 递归算法九类，分 easy·medium·hard 三档难度） | 无模型参与 |
| 2 验证 | 把「标准答案」的工具调用序列通过真实工具执行器回放，再跑文件存在 + 命令退出码/关键字检查 | 可执行环境 |

回放时，每个工具调用前的 assistant 回合会注入一句**确定性的「先想再动手」推理**（如"我先看一下目录里有什么""我写这个文件""我跑这条命令来验证"），随工具调用一起进入可训练段——这样 SFT 数据教模型**规划再行动**，而不是无脑吐 `tool_call`。推理文本只从动作本身推导、不含随机，保证合成可复现、去重稳定，且与 `local_hf.py` 的 `<think>` 解析、`native_format.py` 的 assistant-only 掩码天然对齐（推理与工具调用同属可训练段）。
| 3 累积 | 只有验证通过的轨迹按 transcript 哈希去重后追加到 `data/auto_sft.jsonl` | 环境 |
| 4 训练 | 合并 `data/sft.jsonl` + 自动数据 → LoRA SFT → 合并候选权重 | 本机 GPU |
| 5 评测 | 用**同一套 checks** 跑 held-out 种子任务，产出 `passed / completed / total` | 环境 |
| 6 晋升 | 通过率（次之比完成率、再比 eval_loss）严格变好才更新 `evolution/state.json` 的 `best_model` 指针；否则回滚 | 门控 |

```bash
# CPU-only 验证数据引擎：秒级，不训练、不评测，可反复跑
sojourner evolve --dry-run --cycles 2 --per-cycle 12

# 完整闭环（需要 CUDA 权重；--max-steps/--eval-limit 可缩小规模）
python -m sojourner.cli evolve --cycles 1 --per-cycle 12 \
  --base models/DeepSeek-R1-Distill-Qwen-1.5B \
  --max-steps 20 --eval-limit 2 --eval-max-steps 4 --max-len 1024 --grad-accum 2

# 先用同一套 held-out 子集测出当前最好模型的基线分，再开始迭代（推荐第一件事就做）
sojourner evolve --cycles 0 --eval-baseline --eval-limit 2 --eval-max-steps 4

# 额外把当前最好模型的真实 rollout 也纳入数据（慢，默认关闭；默认用 9 类任务生成器合成新题，
# 加 --self-play-fixed 则改回读 data/selfplay_tasks.jsonl 那 6 个固定小题）
sojourner evolve --cycles 1 --self-play --self-play-attempts 1

# 无限进化：连续循环，直到停滞或手动停止
python -m sojourner.cli evolve --endless --stall-limit 3 \
  --eval-baseline --per-cycle 12 --max-steps 12 --eval-limit 2 --eval-max-steps 4
# 停止：mkdir 无需，写入 evolution/STOP 文件即可优雅暂停（当前轮跑完后停下），
# 网页端「■ 停止」按钮会自动完成这一步；再次启动会清除残留 STOP 继续。
```

**无限进化模式**（`--endless` / 网页端「∞ 无限进化」按钮）：

- 连续循环「合成 → 验证 → 训练 → 评测 → 晋升」，每轮自动读取最近历史里各任务族的合成通过率，
  生成「课程权重」（通过率高的任务族多产数据，失败多的降权但保留探索），让进化有方向而非盲目随机。
- **难度课程**：任务分 easy·medium·hard 三档，每轮按当前 best 模型的完成率动态调整难度配额
  （完成率低时 easy 主导以巩固工具调用协议，完成率升高后逐步偏向 hard 的跨模块/递归任务），
  让进化像课程一样从简到难爬坡，而不是永远均匀采样同质模板。
- 三重安全阀：**停滞保护**（连续 `--stall-limit` 轮无晋升自动停止，默认 3）、**STOP 文件优雅停止**
  （当前轮跑完才停，状态始终一致）、**晋升门**（每轮仍只有严格改善才替换 best 模型，失败自动回滚）。
- 网页端面板提供「∞ 无限进化」按钮、停滞轮数参数、**进化统计面板**（完整轮次、晋升次数、各任务族合成通过率与下一轮课程权重）与实时日志，公开部署仍默认禁用执行（`SOJOURNER_EVOLUTION=1` 才开启）。

产物：`evolution/state.json`（当前 best 指针与分数）、`evolution/history.jsonl`（逐轮决策、可追溯）、
`evolution/cycle_NNN/`（合成任务及验证报告、本轮 `sft.jsonl`、训练/评测日志与候选权重）。

设计要点与边界：

- **不造数据幻觉**：训练样本必须先在隔离工作区里真实执行并全部通过 checks，写文件、跑命令、退出码都是真的。
  验证逻辑抽到 `sojourner/checks.py`，评测、自博弈、自进化三方共用，避免「自评自夸」。
- **不自我拔高**：晋升门只认 held-out 任务结果；没有改善就保留原模型，逐轮结果写入 history 供人工复核。
  没有基线测量时，通过率为 0 的候选绝不晋升（`--eval-baseline` 可先测当前最好模型）。
- **不是通用自我意识**：这是「环境给奖励 → 数据闭环 → 权重迭代」的工程自改进，能力上限仍由 1.5B 底座、数据量与算力决定。
  本机实测：`--dry-run` 12/12 合成任务通过验证、新增 12 条 SFT、合并后 60 条；一次完整闭环（`--max-steps 12 --eval-limit 2`）
  耗时 8 分 32 秒，训练 12 步 / train_loss 1.466 / best_eval_loss 0.9529，评测 0/2、完成 2/2。
  基线实测（v5 权重，同样 2 个 held-out 任务）：0/2 通过、1/2 完成，写入 `state.json` 作为后续比较基准；
  第一次闭环曾因「无基线 + 完成率」误晋升，已修正门控并回滚指针，`history.jsonl` 里保留了更正记录。

## 强化学习环（GRPO，组相对策略优化）

自进化闭环之外，Sojourner 提供一条 GRPO 路径（DeepSeekMath 的组相对策略优化）：
用 `sojourner/checks.py` 的环境校验结果作为奖励，同任务采样一组 rollout、组内相对归一化作 advantage，
再用 PPO 式 clipped 目标 + 参考模型 KL 正则做策略梯度——**不需要 critic（价值网络）**，这是它能在单张 6GB 卡上可行的关键。

核心数学在 `sojourner/grpo.py`，**纯浮点、离线可单测、不 import torch**（标量路径），张量版 `grpo_loss_torch` 仅在真实训练步里惰性 import：

```python
from sojourner.grpo import grpo_advantage, grpo_loss
# 同任务一组 rollout 的环境奖励 -> 组内相对 advantage（减均值除标准差）
advantage = grpo_advantage([0.0, 1.0, 2.0, 3.0])   # [-1.34, -0.45, 0.45, 1.34]
# PPO clipped 目标 + KL 正则（ref 为参考模型逐 token log-prob）
loss = grpo_loss(logprobs, old_logprobs, advantage, ref_logprobs=ref_logprobs)
```

设计边界（诚实声明）：

- 这是**降级、可跑的 GRPO 数学核心**，不是依赖 `trl` 的 `GRPOTrainer` 全流程；标准 GRPO 每组 8 个 rollout + 两份模型（策略 + 参考）在 6GB GTX1060 上物理跑不动，本模块把「组内相对归一化 + clipped 目标 + KL 正则」这层精髓做成可单测、可复用的纯函数，供后续在更大显存上接完整训练步。
- 奖励完全来自环境（`checks.py`），无外部教师模型，无自评自夸；组内相对意味着「比同组其它 rollout 更好」才拿到正 advantage，而非绝对分数。
- 奖励信号仍是「产物校验通过 / 命令退出码」这类窄域客观信号，与自进化闭环一致，不会凭空产生新能力。

### 训练环脚本 `train/train_grpo.py`

把 GRPO 数学接到真实策略上，走「取任务 → 采样组 rollout → 环境奖励 → 组内归一 → 策略梯度」的完整链路：

```bash
# 冒烟测试（不加载模型，只打印计划）
python train/train_grpo.py --base checkpoints/sojourner-lora-merged --dry-run

# 真实训练（需要 GPU；任务池为空会自动合成）
python train/train_grpo.py \
    --base checkpoints/sojourner-lora-merged \
    --pool data/task_pool.jsonl --group-size 4 --batch-tasks 4 --steps 10 \
    --out checkpoints/sojourner-grpo
```

重要语义（两阶段 ratio）：

- GRPO 的 advantage 是**组内** z-score，单个任务组的 advantage 均值为 0，因此脚本会把 `--batch-tasks` 个任务组**合并**后一起更新，才能得到非退化的梯度。
- 完整的 GRPO 需要「采样时冻结 `log π_old`、更新时带梯度重算 `log π_new` 得 `ratio = exp(Δ)`」。默认（小显存）走**诚实降级**：`ratio = 1`，梯度只来自符号化的 advantage（方向正确、但缺少重要性加权）。加 `--full-ratio` 才会用 `LocalHFLLM.score_sequence(..., grad=True)` 重新评分，`grpo_update` 用 `torch.stack` 把这些带梯度的 `log π_new` 接进计算图（**不 detach**），形成真正的 importance ratio——梯度会正确回传到策略参数，这一步需要更多显存（输入梯度）。
- 参考模型 `--ref` 可选；不传则 KL 项关闭。

### 接入进化闭环（SFT 冷启动 → RL）

GRPO 精调作为可选的第二阶段接入 `sojourner evolve`：每轮先 SFT 训练出一个候选，再用 GRPO 对其
做几步强化精调，然后重新评测、择优晋升（RL 没提升就保留 SFT 候选）：

```bash
sojourner evolve --cycles 1 --grpo --grpo-steps 4 \
    --eval-pool data/task_pool.jsonl
```

默认 `--grpo` 关闭（GRPO 训练环需真实 GPU 且尚未在 6GB 卡上实测验证），开启后走
「SFT 冷启动 → GRPO 强化」的两阶段范式（与 DeepSeek-R1 一致）。

## 持久化任务池（SFT / 自博弈 / RL 三方共用）

`sojourner/task_pool.py` 把瞬时生成的参数化任务沉淀成**去重、可增长、可审计**的任务池，
避免每次运行随机重抽导致任务分布漂移，也让 SFT、自博弈、RL 三条路径吃到同一批稳定任务：

```python
from sojourner.task_pool import grow, stats
# 合成 8 个任务追加进池（按任务文本去重，池只增不减）
grow("data/task_pool.jsonl", seed=42, count=8, difficulty_weights={"easy": 1, "medium": 1, "hard": 2})
stats("data/task_pool.jsonl")   # 难度分布 + 各任务族计数
```

`train/self_play.py` 加 `--grow-pool data/task_pool.jsonl` 即可在合成自博弈任务的同时把任务沉淀进池
（去重累积），任务池记录形如 `{"id","task","checks","builder","difficulty"}`，与
`train/self_play.py`、`train/eval_agent.py` 直接兼容。

评测也复用同一任务池（`train/eval_agent.py --pool data/task_pool.jsonl`），评测报告会额外输出
`by_difficulty` / `by_builder` 分档通过率，让「难度课程」的效果可量化观测；进化闭环里用
`--eval-pool data/task_pool.jsonl` 即可让每轮的晋升评测也打在稳定任务池上，与自博弈、SFT 三方对齐。

## 训练 Sojourner（LoRA / QLoRA）

底座必须选择许可证允许微调与蒸馏的开源权重，例如 `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`（MIT）。
DeepSeek 官方明确允许蒸馏与商用；分发衍生模型时保留许可与版权声明、注明修改，并遵守其使用限制。

```bash
# 推荐配置：assistant-only 损失 + 15% 验证集 + 早停 + 合并权重（本仓库 v5 权重即由此命令产出）
# 1.5B 全量 fp16 LoRA 可在 6GB 显存跑（实测见下）；7B+ 建议用 --qlora 且 16GB 以上显存
python train/train_lora.py \
    --base deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --data data/sft.jsonl \
    --output checkpoints/sojourner-lora \
    --epochs 4 --lr 1.5e-4 --lora-r 16 --lora-alpha 32 \
    --max-len 1024 --batch-size 1 --grad-accum 2 \
    --val-ratio 0.15 --assistant-only --early-stop-patience 2 --merge
```

产物：`checkpoints/sojourner-lora`（末轮适配器 + `best/` 最优适配器，合计约 163MB）与
`checkpoints/sojourner-lora-merged`（由 best 适配器合并出的 fp16 权重，约 3.4GB，即 Sojourner 模型）。
也可以先单独训练、再自行用 PEFT 合并（见 `MODEL_CARD.md`）。

- `--assistant-only`：只在 assistant 输出（文本 + 工具调用）上计算损失，提示词与工具结果 token 的 label 置 `-100`。
  依赖 `native_format.render_segments` 的分段渲染，仅支持 DeepSeek 原生格式的 tokenizer；可训练 token 占比 14%–48%（中位 42%）。
- `--val-ratio 0.15`：按 `--seed` 确定性切出验证集，每轮结束打印 `eval_loss`。
- 最优 checkpoint 选择：启用验证集时，`TrainerCallback` 会在每轮评估后把 `eval_loss` 最低的适配器保存到
  `<output>/best`（根目录始终保留末轮适配器）；`--merge` 优先合并 `best` 适配器；训练摘要写入
  `<output>/training_summary.json`（步数、train_loss、best_eval_loss、best_epoch、耗时等）。
- `--early-stop-patience N`：连续 N 轮 `eval_loss` 未改善时提前停止（默认 0 = 关闭）。

> 训练要点：DeepSeek-R1 自带的 chat template 只在助手消息 `content=None` 时才渲染 `tool_calls`，
> 且多轮工具输出会被插到同一轮的多条调用之间。因此 `train_lora.py` 改用
> `native_format.render_transcript` 显式渲染 `<｜tool▁calls▁begin｜>…<｜tool▁calls▁end｜>` 与
> `<｜tool▁outputs▁begin｜>…<｜tool▁outputs▁end｜>`，本地推理 `local_hf.py` 用同一套格式解析。

用 vLLM / llama.cpp 起 OpenAI 兼容服务时，需要配套与 `native_format.py` 一致的对话模板与工具解析器；
在当前仓库里，只有 `--local-model` 本地后端经过端到端验证。

## 本机实测结果（GTX 1060 6GB）

验证环境：Windows + Driver 582.78；PyTorch `2.7.1+cu126`；transformers `4.53.2`、peft `0.16.0`、
datasets `3.6.0`、accelerate `1.9.0`；底座 `DeepSeek-R1-Distill-Qwen-1.5B`（MIT，bf16 权重 3.55GB）。

实测命令（即上面「训练 Sojourner」的推荐命令）：

```bash
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 python -u train/train_lora.py \
  --base models/DeepSeek-R1-Distill-Qwen-1.5B --data data/sft.jsonl \
  --output checkpoints/sojourner-lora --epochs 4 --lr 1.5e-4 \
  --lora-r 16 --lora-alpha 32 --max-len 1024 --batch-size 1 --grad-accum 2 \
  --val-ratio 0.15 --assistant-only --early-stop-patience 2 --merge
```

- 数据：48 条样本按 seed 42 切成 41 训练 / 7 验证（渲染长度 235–1022 token）；可训练参数 18,464,768 / 1,795,552,768（1.03%）
- **84 步、1010.2 秒（约 16.8 分钟）**；train_loss 0.5041
- eval_loss 逐轮：1.195 → **1.074（第 2 轮最佳）** → 1.077 → 1.080；第 4 轮触发 `--early-stop-patience 2` 早停
  （验证集在 v5 换成了 7 条新样本，数值与 v4 不可直接比较）
- `--merge` 合并的是第 2 轮最优适配器（`checkpoints/sojourner-lora/best`），根目录保留末轮适配器；摘要见 `training_summary.json`
- `per_device_eval_batch_size=1`：默认 eval batch 8 × 1022 token 在 6GB 卡上会 OOM，已固定为 1
- 显存峰值约 6.0GB（贴近 6GB 上限，WDDM 有少量溢出）
- 本地 Agent 端到端（`--local-model`，`mode=auto`，单次约 30 秒）：
  - `Create hello.py that prints 'hello from Sojourner' and run it.` → 3 步成功：`write_file → run_shell`（返回 `hello from Sojourner`）`→ finish`
- 种子任务评测（`python train/eval_agent.py --local-model checkpoints/sojourner-lora-merged --limit 4 --max-steps 8`，默认 `max_new_tokens=512`）：
  **产物校验通过 0/4，循环完成 4/4**。评测要求「循环以 finish 结束」且「文件存在 + 命令退出码/关键字」全部通过才算通过：
  - `mathops` 0/3：第 1 步生成退化，解析为空回复，两个文件均未写出
  - `word_count` 1/3：只写出空的 `sample.txt`，没有 `count_words.py`
  - `todo_cli` 0/3：共 7 步，写了 `todo.json` 但未写出 `todo.py`
  - `csv_summary` 2/3：`data.csv` 与 `csv_summary.py` 都已写出，但脚本 `print(next(iter(rows))` 缺右括号，`SyntaxError` 导致命令检查失败
  与 v4（`mathops` 2/3、`csv_summary` 1/3）相比，v5 的进展分散在不同任务上，整体仍为 0/4；1.5B 模型写出长脚本仍不可靠。
- best-of-N 采样实验（`--samples 3 --temperature 0.7 --limit 3 --max-steps 8`）：
  **passed 0/3，completed 3/3**。`mathops` 不再第 1 步空回复，而是走满 7 步并写出 `test_mathops.py`（缺 `mathops.py`，导入失败）；
  `word_count` 1/3、`todo_cli` 0/3。采样选择能救回重复退化的起始，但没有把任何任务推过产物校验。

## 已知局限

- 48 条样本只能让模型记住工具调用协议与一批模板化任务，**泛化很弱，不是通用编程模型**；
  要得到真正可用的 Sojourner，需要按上文采集几百条真实轨迹、扩大 held-out 验证集并配合 `--assistant-only` 训练。
- 验证集只有 7 条，eval_loss 在第 2 轮后回升；已按 `eval_loss` 自动保留并合并最优适配器并用早停，但验证集小、最优轮次选择不稳定。
- 模型在较长任务上仍会生成重复退化内容、空回复或代码语法错误（少括号、测试类未继承 `TestCase` 等），导致评测失败；
  评测 0/4、自博弈 0/12 说明 1.5B 底座 + 48 条 SFT 数据还不足以支撑独立开发任务。
- 与云端大模型相比，本项目定位是「本地、零 token、开源可复现的样板与数据/训练/服务全链路」，不承诺在通用能力上超越商业大模型。
- 自进化闭环只覆盖「可自动判分的小任务 → 工具调用协议」这一窄域；合成任务族目前有 9 类参数化模板（分 easy·medium·hard 三档难度），
  不会自动发明新工具或新推理能力，也不改变底座架构。要真正提升通用能力仍需要更强底座与大量真实轨迹。
- `--assistant-only` 仅支持 DeepSeek 原生格式的 tokenizer；训练脚本要求在 transformers < 5 上运行。
- 本地推理为 fp16、单卡加载，6GB 显存下 `1.5B` 可用；默认贪心解码，`--samples N --temperature T` 可做 best-of-N 采样选择（首个可解析出工具调用的候选胜出）。
  更大的底座请用 `--qlora` 并准备更大显存。

## 发布模型到 Hugging Face（可选）

```bash
pip install -U huggingface_hub
huggingface-cli login
huggingface-cli upload <your-org>/sojourner-1.5b checkpoints/sojourner-lora-merged . --repo-type model
huggingface-cli upload <your-org>/sojourner-1.5b checkpoints/sojourner-lora ./adapter --repo-type model
```

请同时上传本仓库的 `LICENSE`、`MODEL_CARD.md`，并在模型卡中保留 DeepSeek 的版权与许可声明、注明修改。

## 发布到 GitHub（维护者）

本仓库已带一键发布脚本，只需一个具备 `repo` 权限的 GitHub Personal Access Token：

```bash
export GITHUB_TOKEN=ghp_...
python scripts/publish_github.py            # 创建公开仓库 sojourner，设置 topics，推送 main
python scripts/publish_github.py --dry-run  # 仅预览
```

脚本会自动把真实的仓库 URL 写入 `pyproject.toml`，token 只通过临时环境变量传给 git，不会写入 `.git/config` 或任何仓库文件。

日常推送只需 `git push origin main`（凭据由 Git Credential Manager 或系统钥匙串提供）。**没有凭据时的离线同步**：在网页端「⬇ 下载 / 部署」下载 `sojourner-git-sync.zip`，按包内 `SYNC.md` 执行：

```bash
git clone sojourner-main.bundle sojourner-sync   # 得到含最新提交的完整历史
cd sojourner-sync && git push origin main        # 由仓库所有者用自己的凭据执行
# 或：git am sojourner-updates.patch           # 把未推送提交应用到已有克隆
```

该包由 `sojourner/web/downloads.py` 按 HEAD 自动刷新，随源码更新重建，不需要网络或 token。

## 参与贡献

欢迎 issue 与 PR，尤其是：更多真实轨迹数据、assistant 段 label 掩码、新工具与权限规则、英文文档。
请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。底线：只接受 clean-room 代码与自有/明确授权的数据。

## 许可证与致谢

- 本仓库代码、SFT 数据与适配器权重：MIT，见 [LICENSE](LICENSE)，作者 / 版权人：Shaojun Gu。
- 底座模型：[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
  （DeepSeek-R1 以 MIT 许可发布；其底层 Qwen2.5 架构为 Apache-2.0）。再分发衍生模型时请保留相应声明。
- 训练依赖 [🤗 Transformers](https://github.com/huggingface/transformers)、[PEFT](https://github.com/huggingface/peft)、
  [Datasets](https://github.com/huggingface/datasets)、[Accelerate](https://github.com/huggingface/accelerate)。
- 本项目与 Anthropic、DeepSeek 均无关联，也未获其背书。
