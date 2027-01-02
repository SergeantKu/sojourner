"""Sojourner AI web server — standalone, stdlib-only, single-port.

Designed to run both inside the Sojourner repository (``python -m sojourner.web.server``
or ``sojourner web``) and as a standalone deployable directory (``python server.py``).

Environment:
    PORT                    listening port (default 8766)
    HOST                    bind address (default 0.0.0.0 when PORT is set, else 127.0.0.1)
    SOJOURNER_DOMAIN        brand domain (default sojourner-ai.com)
    SOJOURNER_BACKEND       auto | demo | local | custom (default auto)
    SOJOURNER_LOCAL_URL     local Sojourner OpenAI-compatible endpoint
    SOJOURNER_API_BASE      default OpenAI-compatible endpoint for custom backend
    SOJOURNER_API_KEY       default API key for custom backend
    SOJOURNER_MODEL         default model id
    SOJOURNER_EVOLUTION     enable self-evolution jobs on public hosts (1 | 0; default off there)
    SOJOURNER_ACCESS_TOKEN  optional access token; when set on a public host, all
                            requests must present it (Cookie ``sojourner_token`` or
                            ``X-Sojourner-Token`` header). Unset => no auth.

Endpoints:
    GET  /                       web app
    GET  /static/<file>          static assets
    GET  /api/config             site config and prompt library
    GET  /api/health             health check
    GET  /api/conversations      list saved conversations (?q= full-text search)
    POST /api/conversations      upsert a conversation
    DELETE /api/conversations    clear all conversations
    DELETE /api/conversations/<id>
    POST /api/chat               chat completion (JSON or SSE stream, web_search/deep_think)
    GET|POST /api/search         key-free web search (Bing RSS / DuckDuckGo / Wikipedia)
    GET  /api/evolution          self-evolution state, history and capabilities
    POST /api/evolution          start a self-evolution job (dry-run | baseline | full)
    GET  /api/evolution/jobs/<id>
    POST /api/evolution/jobs/<id>/cancel
    GET  /api/evolution/stream?job=<id>   SSE live log stream
    GET  /api/downloads          free open-source download catalog & LAN info
    GET  /downloads/<name>       streamed download (source zip, scripts, model weights)
    GET  /api/data/capabilities  data lab limits, formats and dataset list
    POST /api/data/upload        raw binary upload (X-Filename header)
    POST /api/data/paste         paste CSV/JSON/Python code as a dataset
    GET  /api/data/datasets      list datasets
    GET  /api/data/datasets/<id> preview (?limit=&offset=)
    DELETE /api/data/datasets/<id> | /api/data/datasets
    POST /api/data/datasets/<id>/sheet      select an XLSX worksheet
    POST /api/data/datasets/<id>/transform  cleaning & transformation ops
    GET|POST /api/data/datasets/<id>/analyze  statistics, charts, groupby
    GET  /api/data/datasets/<id>/export?format=csv|json
    POST /api/data/run           restricted Python analysis on a dataset
"""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import data_lab, downloads, web_search
from .evolution_jobs import EvolutionManager
from .security import RateLimiter, client_ip, safe_url

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
DATA_DIR = HERE / "data"
MAX_BODY = 4 * 1024 * 1024

DOMAIN = os.environ.get("SOJOURNER_DOMAIN", "sojourner-ai.com")
DEFAULT_LOCAL_URL = os.environ.get("SOJOURNER_LOCAL_URL", "http://127.0.0.1:8765/v1")
DEFAULT_API_BASE = os.environ.get("SOJOURNER_API_BASE", "")
DEFAULT_API_KEY = os.environ.get("SOJOURNER_API_KEY", "")
DEFAULT_MODEL = os.environ.get("SOJOURNER_MODEL", "sojourner-1.5b")
DEFAULT_BACKEND = os.environ.get("SOJOURNER_BACKEND", "auto")
ACCESS_TOKEN = os.environ.get("SOJOURNER_ACCESS_TOKEN", "").strip()
ACCESS_TOKEN_COOKIE = "sojourner_token"

# Plain-chat prompt: keeps small chat models answering in prose instead of
# jumping straight into agent tool calls (which would render as empty text).
CHAT_SYSTEM_PROMPT = (
    "You are Sojourner, a helpful local AI assistant. "
    "Reply directly and concisely in the user's language."
)

# Mirrors the training-time system prompt in sojourner/agent.py so local
# checkpoints stay in distribution when called from the web UI.
TRAINING_SYSTEM_PROMPT = (
    "You are Sojourner, a local coding agent that works inside one workspace directory.\n\n"
    "How to work:\n"
    "- Inspect before you change: list_dir / read_file first, then edit.\n"
    "- Prefer small, verifiable steps. After writing or editing files, run tests or commands to check them.\n"
    "- A command that fails is not the end: read the error, fix the cause and try again before finishing.\n"
    "- For unittest files: subclass unittest.TestCase, use assert methods, then run python -m unittest <module>.\n"
    "- A task that asks for both a script and input/data files needs both written before you run anything.\n"
    "- Paths are relative to the workspace root. Writes outside the workspace are blocked.\n"
    "- Never claim a result without a tool result backing it.\n"
    "- When the task is done and verified, call the finish tool with a short summary of what you changed and verified.\n"
    "  If you are blocked (denied permission, failing tests you cannot fix), call finish explaining why.\n"
)

PROMPT_LIBRARY = [
    {"id": "code", "title": "写代码", "icon": "code", "prompt": "请用 Python 写一个可运行的脚本：{task}，并附上简短说明。"},
    {"id": "review", "title": "代码审查", "icon": "shield", "prompt": "请审查下面这段代码，指出 bug、边界条件和改进建议：\n\n```\n{code}\n```"},
    {"id": "explain", "title": "通俗解释", "icon": "book", "prompt": "请用通俗语言解释「{topic}」，并举一个具体例子。"},
    {"id": "test", "title": "生成测试", "icon": "flask", "prompt": "请为下面的函数编写 unittest 单元测试，覆盖正常与边界情况：\n\n```python\n{code}\n```"},
    {"id": "summarize", "title": "总结提炼", "icon": "list", "prompt": "请把以下内容总结为 3 条要点和 1 句结论：\n\n{text}"},
    {"id": "plan", "title": "任务拆解", "icon": "compass", "prompt": "请把「{task}」拆成可执行的小步骤，并说明每步的验收标准。"},
]

STARTERS = [
    {"title": "写一个本地 Agent 的目录结构", "prompt": "帮我规划一个纯 Python 标准库的本地 AI Agent 目录结构，并说明每个模块的职责。"},
    {"title": "解释 LoRA 微调", "prompt": "用通俗语言解释 LoRA 微调的原理，以及为什么 6GB 显存也能训练 1.5B 模型。"},
    {"title": "生成 unittest 示例", "prompt": "写一个 Python 函数计算斐波那契数列，并给出对应的 unittest 单元测试。"},
    {"title": "设计 API 接口", "prompt": "为一个多会话 AI 聊天应用设计 REST API，列出端点、请求体和响应格式。"},
]


# ---------------------------------------------------------------------------
# Conversation persistence
# ---------------------------------------------------------------------------

# Shared message-shape validation lives in sojourner.protocol so the OpenAI
# API server (serve.py) and this web server reject malformed messages alike.
# VALID_ROLES / MAX_MESSAGES / MAX_MESSAGE_CHARS are re-exported so both the
# local serve.py and the web server share the exact same protocol constants
# (verified by test_protocol), rather than drifting into private copies.
from ..protocol import VALID_ROLES, MAX_MESSAGES, MAX_MESSAGE_CHARS, validate_messages  # noqa: E402, F401
# Cap on total history we forward to a backend (safety margin under the 1.5B
# context). Older messages are trimmed front-to-back, newest always kept.
MAX_HISTORY_CHARS = 48 * 1024


def trim_history(messages: list[dict], budget: int = MAX_HISTORY_CHARS) -> list[dict]:
    """Drop the oldest messages when the total content exceeds ``budget`` chars.

    The newest messages (and a leading system prompt) are always kept, so the
    model never loses the instruction or the most recent turn. Returns a new
    list; the input is not mutated.
    """
    if not messages:
        return []
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= budget:
        return list(messages)

    kept: list[dict] = []
    tail_budget = budget // 4  # reserve room for the newest turn
    # Always keep the first message if it is a system prompt.
    head = messages[0] if messages and messages[0].get("role") == "system" else None
    if head is not None:
        kept.append(head)

    remaining = budget - sum(len(str(m.get("content") or "")) for m in kept)
    for m in reversed(messages[1:]):
        cost = len(str(m.get("content") or ""))
        if remaining - cost < tail_budget and kept and not (len(kept) == 1 and head is not None):
            break
        if remaining - cost < 0:
            break
        kept.insert(1 if head is not None else 0, m)
        remaining -= cost
    return kept


_TITLE_SENTENCE_SPLIT = re.compile(r"[。！？；!?;\n]+")
_TITLE_MD_CODE = re.compile(r"```.*?```", re.S)
_TITLE_MD_MARK = re.compile(r"[`*_#>|~-]+")


def auto_title(text: str, limit: int = 24) -> str:
    """Derive a meaningful, deterministic conversation title from a message.

    Titles come from the first user message, which is often a code block, a long
    paragraph, or a pasted snippet. This strips markdown/code syntax, collapses
    whitespace, splits on the first sentence terminator, and trims to ``limit``
    characters so the sidebar shows a readable summary instead of raw clutter.
    Falls back to "新对话" for empty or markdown-only input.
    """
    if not text:
        return "新对话"
    cleaned = _TITLE_MD_CODE.sub(" ", str(text))
    cleaned = _TITLE_MD_MARK.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "新对话"
    first = _TITLE_SENTENCE_SPLIT.split(cleaned, 1)[0].strip()
    if not first:
        first = cleaned
    first = re.sub(r"\s+", " ", first).strip(" ,，。.!！?？;；:：")
    return first[:limit].strip() or "新对话"


class ConversationStore:
    """Thread-safe JSON-file store; no external database required."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else DATA_DIR / "conversations.json"
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("conversations"), dict):
                return data["conversations"]
        except (OSError, ValueError):
            pass
        return {}

    def _flush(self, conversations: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"conversations": conversations}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(self.path)

    def list(self, query: str = "") -> list[dict]:
        q = query.strip().lower()
        with self._lock:
            items = []
            for cid, conv in self._load().items():
                messages = conv.get("messages", [])
                if not isinstance(messages, list):
                    messages = []
                if q:
                    haystack = " ".join([
                        str(conv.get("title") or ""),
                        *(str(m.get("content") or "") for m in messages if isinstance(m, dict)),
                    ]).lower()
                    if q not in haystack:
                        continue
                items.append({
                    "id": cid,
                    "title": conv.get("title") or "新对话",
                    "created_at": conv.get("created_at", ""),
                    "updated_at": conv.get("updated_at", ""),
                    "pinned": bool(conv.get("pinned", False)),
                    "model": conv.get("model", DEFAULT_MODEL),
                    "message_count": len(messages),
                })
            return sorted(items, key=lambda c: (c["pinned"], c["updated_at"]), reverse=True)

    def get(self, cid: str) -> dict | None:
        with self._lock:
            return self._load().get(cid)

    def save(self, conv: dict) -> dict:
        cid = str(conv.get("id") or uuid.uuid4().hex[:16])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid):
            raise ValueError("invalid conversation id")
        if "messages" in conv:
            messages = validate_messages(conv["messages"])
        else:
            messages = None
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._lock:
            items = self._load()
            existing = items.get(cid, {})
            raw_title = str(conv.get("title") or existing.get("title") or "").strip()
            # Auto-derive a clean title from the first user message when the
            # client sent none / the placeholder, or the title is just noise.
            if not raw_title or raw_title == "新对话":
                first_user = next((m.get("content") for m in (messages or [])
                                   if m.get("role") == "user"), None)
                raw_title = auto_title(first_user) if first_user else "新对话"
            record = {
                "id": cid,
                "title": raw_title[:120],
                "created_at": existing.get("created_at") or conv.get("created_at") or now,
                "updated_at": now,
                "pinned": bool(conv.get("pinned", existing.get("pinned", False))),
                "model": str(conv.get("model", existing.get("model", DEFAULT_MODEL)))[:80],
                "messages": messages if messages is not None else existing.get("messages", []),
            }
            items[cid] = record
            self._flush(items)
            return {k: v for k, v in record.items() if k != "messages"}

    def delete(self, cid: str) -> bool:
        with self._lock:
            items = self._load()
            if cid not in items:
                return False
            del items[cid]
            self._flush(items)
            return True

    def clear(self) -> int:
        with self._lock:
            count = len(self._load())
            self._flush({})
            return count


# ---------------------------------------------------------------------------
# Chat backends
# ---------------------------------------------------------------------------

def demo_reply(messages: list[dict]) -> str:
    """Deterministic, clearly labelled demo response when no model is configured."""
    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_text = str(m.get("content") or "")
            break
    low = user_text.lower()
    notice = ("> **演示模式**：当前未连接本地模型或 API，以下为由 Sojourner 网页端生成的示例回复。"
              "在「设置」中接入本机 `http://127.0.0.1:8765/v1` 或任意 OpenAI 兼容接口即可切换为真实推理。\n\n")

    if re.fullmatch(r"(hi|hello|hey|你好|嗨|在吗|hello sojourner)[!！。.\s]*", low):
        return notice + (
            "### 你好，我是 Sojourner\n\n"
            "这是网页端的**演示回复**。我可以展示 Markdown、代码块、流式输出与多会话管理；"
            "接入真实模型后才会进行实际推理。\n\n"
            "- 想本地零 token 使用？运行 `sojourner launch --port 8765`，再在「设置」中选择「本地模型」；\n"
            "- 想接入其他 OpenAI 兼容服务？在「设置」中填写 API 地址与密钥（仅保存在浏览器）。\n\n"
            "试试问我「写一个斐波那契函数」或「解释 LoRA 微调」。\n"
        )
    if any(k in low for k in ("审查", "review", "bug", "边界条件")):
        return notice + (
            "### 代码审查清单（演示）\n\n"
            "| 检查项 | 常见风险 | 建议 |\n| --- | --- | --- |\n"
            "| 输入边界 | 空值、负数、超长输入 | 入口处显式校验并抛出明确异常 |\n"
            "| 异常处理 | 吞掉异常或只打印 | 区分可恢复错误与需向上传播的错误 |\n"
            "| 资源释放 | 文件/连接未关闭 | 使用 `with` 或 `try/finally` |\n"
            "| 并发安全 | 共享可变状态 | 加锁或改为不可变数据 |\n\n"
            "接入真实模型后，Sojourner 会针对你贴出的具体代码逐行指出问题。\n"
        )
    if any(k in low for k in ("测试", "unittest", "pytest")):
        return notice + (
            "### unittest 示例（演示）\n\n"
            "```python\n"
            "import unittest\n\n\n"
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n\n\n"
            "class AddTests(unittest.TestCase):\n"
            "    def test_positive(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n\n"
            "    def test_negative(self):\n"
            "        self.assertEqual(add(-2, 3), 1)\n\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
            "```\n\n"
            "要点：测试类必须继承 `unittest.TestCase`，用 `assertEqual` 等方法断言，并覆盖边界情况。\n"
        )
    if any(k in low for k in ("总结", "要点", "提炼")):
        return notice + (
            "### 总结示例（演示）\n\n"
            "1. **本地优先**：模型与会话数据留在自己的设备上，不消耗第三方平台 token。\n"
            "2. **开源可复现**：Agent 框架、SFT 数据、训练与评测链路全部公开。\n"
            "3. **可验证迭代**：自进化闭环以真实工具执行结果作为晋升门，不凭空自评。\n\n"
            "**结论**：Sojourner 的定位是透明、可控、零边际成本的本地 Agent 样板。\n"
        )
    if any(k in low for k in ("拆解", "计划", "步骤", "规划")):
        return notice + (
            "### 任务拆解示例（演示）\n\n"
            "| 步骤 | 动作 | 验收标准 |\n| --- | --- | --- |\n"
            "| 1 | 明确输入与输出边界 | 写出至少 2 条边界用例 |\n"
            "| 2 | 实现最小可运行版本 | 命令退出码为 0 |\n"
            "| 3 | 编写自动化测试 | 全部用例通过 |\n"
            "| 4 | 记录结果并复核 | 有可复现的日志与产物 |\n\n"
            "接入真实模型后，会按你的具体任务生成对应步骤。\n"
        )
    if any(k in low for k in ("fib", "斐波那契", "代码", "脚本", "python", "函数")):
        return notice + (
            "### 示例：斐波那契数列\n\n"
            "下面是一个纯标准库、带边界检查的实现：\n\n"
            "```python\n"
            "def fibonacci(n: int) -> list[int]:\n"
            "    \"\"\"返回前 n 个斐波那契数。\"\"\"\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be >= 0')\n"
            "    out, a, b = [], 0, 1\n"
            "    for _ in range(n):\n"
            "        out.append(a)\n"
            "        a, b = b, a + b\n"
            "    return out\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(fibonacci(10))\n"
            "```\n\n"
            "**要点**：复杂度 O(n)，用滚动变量避免递归重复计算；`n < 0` 显式报错。\n"
        )
    if any(k in low for k in ("lora", "微调", "6gb", "显存", "训练")):
        return notice + (
            "### LoRA 为什么省显存？\n\n"
            "LoRA 冻结底座权重 `W`，只训练两个低秩矩阵 `A (d×r)` 与 `B (r×k)`（`r << d`），"
            "前向计算为 `Wx + (alpha/r) · BAx`。\n\n"
            "| 项目 | 全量微调 | LoRA |\n| --- | --- | --- |\n"
            "| 需训练参数 | 1.5B | 约 1–2% |\n| 优化器状态 | 很大 | 很小 |\n"
            "| 6GB GTX 1060 | 不可行 | 可跑（配梯度检查点 / QLoRA） |\n\n"
            "训练完成后可把 `(alpha/r)·BA` 合并回 `W`，推理零额外开销。\n"
        )
    if any(k in low for k in ("api", "接口", "目录", "架构", "设计")):
        return notice + (
            "### 多会话 AI 应用 API 设计\n\n"
            "| 方法 | 路径 | 说明 |\n| --- | --- | --- |\n"
            "| `GET` | `/api/conversations` | 会话列表 |\n"
            "| `POST` | `/api/conversations` | 新建或更新会话 |\n"
            "| `DELETE` | `/api/conversations/{id}` | 删除会话 |\n"
            "| `POST` | `/api/chat` | 对话补全，支持 `stream=true`（SSE） |\n"
            "| `GET` | `/api/health` | 健康检查 |\n\n"
            "建议把模型与采样参数放在 `settings` 对象里随请求传递，前端用 `localStorage` 保存用户偏好。\n"
        )
    snippet = user_text.strip().replace("\n", " ")[:140] or "（空消息）"
    return notice + (
        "### 已收到你的问题\n\n"
        f"> {snippet}\n\n"
        "这是一个**可交互的演示回复**，用于展示 Markdown、代码块、流式输出和会话管理。"
        "接入真实模型后，Sojourner 会基于你的配置给出实际推理结果：\n\n"
        "1. 打开右上角「设置」→ 选择「本地 Sojourner 模型」或「自定义 OpenAI 兼容接口」；\n"
        "2. 本地运行 `sojourner launch --port 8765` 即可零 token、无限次使用；\n"
        "3. 也可以填入任意兼容 `/v1/chat/completions` 的服务地址与密钥。\n\n"
        "```bash\nsojourner launch --port 8765\n```\n"
    )


def _normalize_base(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[:-len("/chat/completions")]
    return url


def _upstream_call(base_url: str, api_key: str, payload: dict, timeout: float = 120.0):
    url = _normalize_base(base_url) + "/chat/completions"
    # Defence in depth against SSRF: re-check the resolved target right before
    # the request.  Private hosts are allowed because the upstream is the user's
    # own configured backend (a local model or self-hosted gateway), but the
    # metadata endpoints and non-http(s) schemes are still refused.
    if not safe_url(url, allow_private=True):
        raise ValueError(f"refusing to call invalid upstream: {url[:120]}")
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def _local_available(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(_normalize_base(url) + "/models", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def sanitize_settings(settings: dict) -> dict:
    """Clamp numeric generation settings so bad client input never crashes the stream."""
    def num(key: str, default: float, low: float, high: float) -> float:
        try:
            value = float(settings.get(key, default))
        except (TypeError, ValueError):
            return default
        if value != value:  # NaN
            return default
        return max(low, min(high, value))

    result = {
        "temperature": num("temperature", 0.7, 0.0, 2.0),
        "max_tokens": int(num("max_tokens", 1024, 64, 8192)),
    }
    if settings.get("top_p") is not None:
        result["top_p"] = num("top_p", 0.95, 0.0, 1.0)
    if settings.get("system_prompt"):
        result["system_prompt"] = str(settings["system_prompt"])[:8000]
    if settings.get("tools"):
        result["tools"] = settings["tools"]
    return result


def resolve_backend(payload: dict, public_host: bool = False) -> tuple[str, str, str, str]:
    """Return (backend, base_url, api_key, model).

    ``public_host`` is set when the server is bound for public access. On a
    public deployment the custom API base comes straight from the client's
    request body, so a literal private/internal address must be refused —
    otherwise any visitor could use the endpoint as an SSRF pivot to probe the
    host's LAN or cloud metadata. A personal loopback/LAN deployment (where
    the client *is* the operator) keeps the private-address allowance.
    """
    requested = str(payload.get("backend") or DEFAULT_BACKEND).lower()
    local_url = str(payload.get("local_url") or DEFAULT_LOCAL_URL)
    api_base = str(payload.get("api_base") or DEFAULT_API_BASE)
    api_key = str(payload.get("api_key") or DEFAULT_API_KEY)
    model = str(payload.get("model") or DEFAULT_MODEL)

    if requested == "custom":
        if not api_base.startswith(("http://", "https://")):
            raise ValueError("自定义模式需要填写有效的 http(s) API 地址")
        # The custom API base is the user's own configuration (stored locally),
        # so a loopback/private endpoint is legitimate (e.g. a local model or a
        # self-hosted gateway).  We still reject non-http(s) schemes, metadata
        # hosts and malformed hosts to block the SSRF-by-configuration case.
        # On a public bind, though, the address is attacker-controlled input, so
        # private/literal-internal targets are refused outright.
        if not safe_url(api_base, allow_private=not public_host):
            raise ValueError("自定义 API 地址无效或指向了不允许访问的地址")
        return "custom", api_base, api_key, model
    if requested == "local":
        # Local backend is deliberately loopback-only on the operator's machine.
        if not safe_url(local_url, allow_private=True):
            raise ValueError("本地模型地址无效")
        return "local", local_url, "", model
    if requested == "demo":
        return "demo", "", "", model
    # auto: prefer local Sojourner service, otherwise demo (never silently call paid APIs)
    if _local_available(local_url):
        return "local", local_url, "", model
    return "demo", "", "", model


def _reasoning_chunks(text: str):
    """Emit reasoning text as OpenAI-compatible reasoning_content deltas."""
    for i in range(0, len(text), 16):
        yield {"choices": [{"delta": {"reasoning_content": text[i:i + 16]}}]}


def _citation_footer(result: dict | None, text: str) -> str:
    """Attach a clearly labelled source list if the small model forgot to cite.

    The 1.5B checkpoint often ignores citation instructions. This footer is
    generated by the platform from the actual retrieval results — explicitly
    marked as such, never presented as the model's own words or a made-up chain.
    """
    if not result or not result.get("results"):
        return ""
    if re.search(r"\[\d+\]", text):
        return ""
    lines = ["\n\n（以下引用由平台根据联网检索结果自动附上，非模型生成）"]
    for i, item in enumerate(result["results"], 1):
        lines.append(f"[{i}] {item['title']} — {item['url']}")
    return "\n".join(lines)


def _search_reasoning(result: dict | None) -> str:
    """Transparent record of the local retrieval rounds (never a fabricated CoT)."""
    if not result:
        return ""
    queries = result.get("queries") or ([result["query"]] if result.get("query") else [])
    lines = ["（本地检索流程记录 · 非模型思维链）"]
    for i, q in enumerate(queries[:web_search.MAX_ROUNDS], 1):
        lines.append(f"{i}. 计划检索：{q}")
    if result.get("results"):
        lines.append(f"已获得 {len(result['results'])} 条可引用资料，核对来源后组织答案。")
    else:
        lines.append("未获得可用资料，将基于本地知识回答并如实说明。")
    return "\n".join(lines) + "\n"


def _demo_reasoning(messages: list[dict], search_result: dict | None = None) -> str:
    """Visible, deterministic analysis steps for the offline demo backend."""
    last = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            last = str(msg.get("content") or "")
            break
    topic = last.split("\n")[0][:60] or "你的问题"
    text = ("（本地演示推理 · 无外部模型）\n"
            f"1. 拆解问题：{topic}\n"
            "2. 检索本地知识：这是一个完全离线的演示后端，不联网、不消耗任何平台 token。")
    if search_result:
        text += "\n" + _search_reasoning(search_result).rstrip()
    return text + "\n3. 组织答案：给出可直接使用的说明，并提示如何切换到本地真实模型。"


def iter_chat_chunks(payload: dict, resolved=None):
    """Yield SSE delta dicts (or a final error dict) for a chat request."""
    backend, base_url, api_key, model = resolved or resolve_backend(payload)
    try:
        messages = validate_messages(payload.get("messages") or [])
    except ValueError as exc:
        yield {"error": {"message": str(exc), "code": 400}}
        return
    # Keep the context within the local model's window; newest turns survive.
    messages = trim_history(messages)
    settings = sanitize_settings(payload.get("settings") or {})
    stream = bool(payload.get("stream", True))
    deep_think = bool(payload.get("deep_think"))
    use_web_search = bool(payload.get("web_search"))

    # 操作权限三档（参考 DeepSeek）：full / ask / readonly。仅本地后端真正执行
    # Agent 工具时生效；这里先归一化并在流首部回显，供前端展示当前权限档位。
    permission = str(payload.get("permission") or "ask").strip().lower()
    if permission not in ("full", "ask", "readonly"):
        permission = "ask"
    yield {"choices": [{"delta": {}}],
           "sojourner_permission": {"tier": permission}}

    # 全网搜索: fetch citable, key-free sources and inject them into the prompt.
    # With deep thinking on, this becomes a real DeepSeek-style combined mode:
    # plan several complementary queries -> multiple retrieval rounds -> merge
    # and deduplicate sources -> let the local model reason over that material.
    search_result = None
    if use_web_search:
        query = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                query = str(msg.get("content") or "")[:web_search.MAX_QUERY]
                break
        if deep_think:
            search_result = web_search.search_many(web_search.derive_queries(query))
        else:
            search_result = web_search.search(query)
        info = {k: v for k, v in (
            (k, search_result.get(k)) for k in
            ("query", "provider", "results", "error", "queries", "rounds")
        ) if v is not None}
        yield {"choices": [{"delta": {}}], "sojourner_search": info}
        combined = bool(deep_think and use_web_search)
        context = web_search.format_context(search_result, compact=combined)
        if context:
            tail = ("\n\n请直接回答问题并标注引用编号。" if combined else
                    "\n\n请结合上述资料回答，用 [1]、[2] 标注引用来源。")
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    messages[i] = {**messages[i],
                                   "content": (str(messages[i].get("content") or "") + "\n\n"
                                               + context + tail)}
                    break

    if backend == "demo":
        if deep_think:
            # Transparent, deterministic analysis steps for the offline demo:
            # no paid API, no fake chain-of-thought from a real reasoning model.
            for chunk in _reasoning_chunks(_demo_reasoning(messages, search_result)):
                chunk["sojourner_backend"] = backend
                yield chunk
        text = demo_reply(messages)
        for i in range(0, len(text), 12):
            yield {"choices": [{"delta": {"content": text[i:i + 12]}}]}
            time.sleep(0.012)
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "sojourner_backend": "demo"}
        return

    # Real backends: show the retrieval plan first, then the model's own local
    # analysis pass (reasoning_content), then the cited answer.
    if deep_think and use_web_search:
        for chunk in _reasoning_chunks(_search_reasoning(search_result)):
            chunk["sojourner_backend"] = backend
            yield chunk

    upstream = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "temperature": settings["temperature"],
        "max_tokens": settings["max_tokens"],
    }
    if settings.get("system_prompt"):
        upstream["messages"] = [{"role": "system", "content": settings["system_prompt"]}, *messages]
    elif backend == "local":
        # The agent prompt makes small checkpoints emit tool calls even for
        # plain questions, which renders as empty chat bubbles; only use it
        # when the user actually enabled tools.
        system = TRAINING_SYSTEM_PROMPT if settings.get("tools") else CHAT_SYSTEM_PROMPT
        upstream["messages"] = [{"role": "system", "content": system}, *messages]
        # The local engine generates the whole reply before responding, so
        # streaming gains nothing — and JSON keeps tool calls renderable.
        upstream["stream"] = False
    if settings.get("top_p") is not None:
        upstream["top_p"] = settings["top_p"]
    if settings.get("tools"):
        upstream["tools"] = settings["tools"]
    # The R1-distill checkpoint emits a native <think> chain; expose it as
    # reasoning_content only when the user asked for deep thinking.
    if backend == "local":
        upstream["deep_think"] = deep_think

    try:
        with _upstream_call(base_url, api_key, upstream) as resp:
            raw = resp.read().decode("utf-8", "replace")
            content_type = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        yield {"error": {"message": f"上游服务返回 HTTP {exc.code}: {detail[:300]}"}}
        return
    except Exception as exc:
        yield {"error": {"message": f"无法连接后端（{backend}）：{exc}"}}
        return

    if "text/event-stream" in content_type or raw.lstrip().startswith("data:"):
        collected = ""
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            collected += ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
            chunk["sojourner_backend"] = backend
            yield chunk
        footer = _citation_footer(search_result, collected) if deep_think and use_web_search else ""
        for i in range(0, len(footer), 12):
            yield {"choices": [{"delta": {"content": footer[i:i + 12]}}], "sojourner_backend": backend}
        return

    try:
        obj = json.loads(raw)
        message = obj["choices"][0]["message"]
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        tool_calls = message.get("tool_calls")
    except Exception:
        yield {"error": {"message": "上游返回了非 OpenAI 格式响应"}}
        return
    for chunk in _reasoning_chunks(reasoning):
        chunk["sojourner_backend"] = backend
        yield chunk
    if not text and tool_calls:
        names = ", ".join(((tc.get("function") or {}).get("name") or "?") for tc in tool_calls)
        text = (f"（模型发起了工具调用：{names}。普通聊天建议直接提问；"
                f"如需执行 Agent 任务，请在「设置」中启用工具。）")
    elif deep_think and use_web_search:
        text += _citation_footer(search_result, text)
    for i in range(0, len(text), 12):
        yield {"choices": [{"delta": {"content": text[i:i + 12]}}], "sojourner_backend": backend}
    if tool_calls:
        yield {"choices": [{"delta": {}, "tool_calls": tool_calls}], "sojourner_backend": backend}
    yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "sojourner_backend": backend}


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class WebHandler(BaseHTTPRequestHandler):
    server_version = "SojournerWeb/0.1"
    store: ConversationStore = ConversationStore()
    evolution: EvolutionManager = EvolutionManager()
    downloads_root: Path = downloads.ROOT
    downloads_cache: Path | None = None
    public_host: bool = False
    data_store: data_lab.DatasetStore = data_lab.DatasetStore()

    # Rate limiting (token buckets, keyed by client IP).  Chat and search hit
    # CPU/upstream model; uploads and evolution consume memory and spawn jobs.
    # These defaults are generous for a personal deployment but stop a public
    # host from being hammered into exhaustion.
    _rate_limits: dict[str, RateLimiter] | None = None

    @classmethod
    def _limiters(cls) -> dict[str, RateLimiter]:
        if cls._rate_limits is None:
            cls._rate_limits = {
                "chat": RateLimiter(rate=2.0, capacity=10),      # 2 req/s burst 10
                "search": RateLimiter(rate=1.0, capacity=6),
                "upload": RateLimiter(rate=0.5, capacity=4),
                "evolution": RateLimiter(rate=0.2, capacity=2),
                "run": RateLimiter(rate=0.5, capacity=3),
            }
        return cls._rate_limits

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} - {fmt % args}", flush=True)

    def _security_headers(self) -> dict:
        return {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
            "X-XSS-Protection": "0",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
            "Content-Security-Policy":
                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                "connect-src 'self'; object-src 'none'; base-uri 'none'; "
                "form-action 'self'; frame-ancestors 'none'",
        }

    def _host_ok(self) -> bool:
        """Reject requests whose Host header is not an allowed value.

        This defeats DNS-rebinding and Host-header poisoning: an attacker who
        points a hostile domain at the server's IP gets a 400 instead of the
        app.  Loopback and any host matching ``SOJOURNER_DOMAIN`` (or the
        ``SOJOURNER_ALLOWED_HOSTS`` list) are accepted.  When no domain is
        configured the check is permissive so local/LAN deployments keep
        working; forged ``X-Forwarded-Host`` is handled separately by
        ``_same_origin``.
        """
        host = (self.headers.get("Host") or "").split(":")[0].strip().strip("[]").lower()
        if not host:
            return True  # HTTP/1.0 without Host: let the normal path handle it
        if host in ("127.0.0.1", "localhost", "::1"):
            return True
        allowed = {d.strip().lower() for d in
                   (DOMAIN, os.environ.get("SOJOURNER_ALLOWED_HOSTS", ""))
                   if d and d.strip()}
        if not allowed:
            return True  # no explicit domain configured -> permissive
        return host in allowed

    def _auth_required(self) -> bool:
        """True when this request must present an access token.

        Auth only activates when (a) an access token is configured AND (b) the
        server is bound for public access. A personal loopback/LAN deployment
        (no token, or private bind) is left untouched so it stays zero-config.
        """
        return bool(ACCESS_TOKEN) and self.public_host

    def _extract_token(self) -> str:
        """Read the token from the ``X-Sojourner-Token`` header or the cookie."""
        header = (self.headers.get("X-Sojourner-Token") or "").strip()
        if header:
            return header
        cookie = self.headers.get("Cookie") or ""
        for part in cookie.split(";"):
            key, _, value = part.strip().partition("=")
            if key == ACCESS_TOKEN_COOKIE:
                return value.strip()
        return ""

    def _token_ok(self) -> bool:
        if not self._auth_required():
            return True
        return self._extract_token() == ACCESS_TOKEN

    def _gate(self) -> None:
        """Serve the access-token gate page (HTML form that sets the cookie)."""
        html = (
            "<!doctype html><html lang=\"zh\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>Sojourner AI · 访问验证</title>"
            "<style>"
            "body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;"
            "background:#f8fafc;display:flex;align-items:center;justify-content:center;"
            "min-height:100vh;margin:0}"
            ".card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;"
            "padding:36px;width:340px;box-shadow:0 10px 30px rgba(0,0,0,.06)}"
            "h1{font-size:20px;margin:0 0 6px;color:#0f172a}"
            "p{color:#64748b;font-size:14px;margin:0 0 20px;line-height:1.6}"
            "input{width:100%;box-sizing:border-box;padding:11px 14px;font-size:15px;"
            "border:1px solid #cbd5e1;border-radius:8px;margin-bottom:14px}"
            "input:focus{outline:none;border-color:#2563eb;box-shadow:0 0 0 3px rgba(37,99,235,.15)}"
            "button{width:100%;padding:11px;font-size:15px;font-weight:600;color:#fff;"
            "background:#2563eb;border:none;border-radius:8px;cursor:pointer}"
            "button:hover{background:#1d4ed8}"
            ".err{color:#dc2626;font-size:13px;margin-top:12px;display:none}"
            "</style></head><body><div class=\"card\">"
            "<h1>访问验证</h1>"
            "<p>这是 Sojourner AI 的私有实例。请输入访问令牌以继续使用。</p>"
            "<form id=\"f\"><input id=\"t\" type=\"password\" autocomplete=\"off\" "
            "placeholder=\"访问令牌\" autofocus>"
            "<button type=\"submit\">进入</button>"
            "<div class=\"err\" id=\"e\">令牌错误，请重试</div></form>"
            "<script>document.getElementById('f').onsubmit=function(ev){"
            "ev.preventDefault();var v=document.getElementById('t').value;"
            "if(!v)return;"
            "document.cookie='__COOKIE__='+encodeURIComponent(v)+';path=/;max-age=31536000';"
            "location.reload();}</script>"
            "</div></body></html>"
        ).replace("__COOKIE__", ACCESS_TOKEN_COOKIE)
        self._send_bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def _rate_limited(self, bucket: str) -> bool:
        """Return True (and emit a 429) when the client has exceeded the limit."""
        limiter = self._limiters().get(bucket)
        if limiter is None:
            return False
        key = client_ip(self)
        if not limiter.allow(key):
            self.send_response(429)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", "0")
            self.send_header("Retry-After", "3")
            self.send_header("Vary", "Origin")
            for k, v in self._security_headers().items():
                self.send_header(k, v)
            self.end_headers()
            return True
        return False

    def _same_origin(self) -> bool:
        """Reject browser cross-origin access to local conversations and job control.

        Non-browser clients (curl, tests, server-side scripts) send neither Origin nor
        Sec-Fetch-Site and remain compatible. No CORS wildcard is emitted anywhere.
        """
        site = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if site and site not in ("same-origin", "none"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            parsed = urllib.parse.urlparse(origin)
            host = self.headers.get("Host", "")
            # A reverse proxy (Caddy / Cloudflare Tunnel / nginx) may rewrite
            # Host to the loopback upstream; browsers still send the public
            # origin. Trust X-Forwarded-Host only in that loopback case so a
            # direct attacker cannot forge it.
            forwarded = self.headers.get("X-Forwarded-Host", "").split(",")[0].strip()
            if forwarded and host.split(":")[0].lower() in ("127.0.0.1", "localhost", "::1"):
                host = forwarded
            if not host or parsed.scheme not in ("http", "https"):
                return False
            if parsed.netloc.lower() != host.lower():
                return False
        return True

    def _send_bytes(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Vary", "Origin")
        for k, v in self._security_headers().items():
            self.send_header(k, v)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send_bytes(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8")

    def _err(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message}})

    def _drain_body(self) -> None:
        """Read the request body before erroring out.

        Replying while the client is still sending its body makes the OS reset
        the connection (Windows reports 10053) before the client can read the
        error response; draining first keeps short-lived error replies reliable.
        """
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        remaining = max(0, min(length, MAX_BODY))
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def _body(self, max_bytes: int = MAX_BODY) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0:
            raise ValueError("invalid Content-Length")
        if length > max_bytes:
            raise ValueError("request body too large")
        def reject_constant(token: str):
            raise ValueError(f"invalid JSON constant: {token}")

        data = json.loads(self.rfile.read(length).decode("utf-8") or "{}",
                          parse_constant=reject_constant)
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def _path(self) -> str:
        return urllib.parse.urlparse(self.path).path.rstrip("/")

    def do_OPTIONS(self) -> None:
        if not self._host_ok():
            self._err(400, "invalid Host header")
            return
        if not self._same_origin():
            self._err(403, "cross-origin request forbidden")
            return
        self.send_response(204)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, DELETE, OPTIONS")
        self.end_headers()

    def do_HEAD(self) -> None:
        """Answer HEAD with the same status/headers as GET but no body (link checkers, probes)."""
        self._head_only = True
        try:
            self.do_GET()
        finally:
            self._head_only = False

    def do_GET(self) -> None:
        if not self._host_ok():
            self._err(400, "invalid Host header")
            return
        if not self._same_origin():
            self._err(403, "cross-origin request forbidden")
            return
        path = self._path()
        # Health probes and static assets stay public so uptime checks and
        # crawlers keep working even behind an access token; the app itself
        # (the "/" page and every /api/* route) is gated below.
        public = path == "/api/health" or path.startswith("/static/") \
            or path in ("/favicon.ico", "/favicon.svg", "/logo.svg", "/manifest.webmanifest",
                        "/robots.txt", "/sitemap.xml")
        if not public and not self._token_ok():
            if path.startswith("/api/"):
                self._err(401, "访问需要有效的访问令牌（access token）")
            else:
                self._gate()
            return
        if path in ("", "/index.html"):
            self._static("index.html")
        elif path == "/api/health":
            self._json(200, {"status": "ok", "domain": DOMAIN, "backend": DEFAULT_BACKEND,
                             "local_available": _local_available(DEFAULT_LOCAL_URL, timeout=0.6),
                             "local_url": DEFAULT_LOCAL_URL})
        elif path == "/api/search":
            if self._rate_limited("search"):
                return
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q", [""])[0]
            self._json(200, web_search.search(query))
        elif path == "/api/config":
            self._json(200, {
                "name": "Sojourner AI",
                "domain": DOMAIN,
                "version": "0.1.0",
                "default_backend": DEFAULT_BACKEND,
                "default_model": DEFAULT_MODEL,
                "local_url": DEFAULT_LOCAL_URL,
                "api_base": DEFAULT_API_BASE,
                "prompts": PROMPT_LIBRARY,
                "starters": STARTERS,
                "features": ["streaming", "conversations", "markdown", "tools", "attachments",
                             "export", "themes", "shortcuts", "local-first", "data-lab",
                             "cleaning", "analytics", "python-sandbox", "web-search",
                             "deep-thinking"],
            })
        elif path == "/api/conversations":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q", [""])[0]
            self._json(200, {"conversations": self.store.list(q)})
        elif path.startswith("/api/conversations/"):
            cid = path.rsplit("/", 1)[-1]
            conv = self.store.get(cid)
            if conv is None:
                self._err(404, "conversation not found")
            else:
                self._json(200, {"conversation": conv})
        elif path == "/api/downloads":
            self._json(200, downloads.catalog(self.downloads_root, self.downloads_cache))
        elif path.startswith("/downloads/"):
            self._download(path[len("/downloads/"):])
        elif path == "/api/evolution":
            self._json(200, self.evolution.status())
        elif path.startswith("/api/evolution/jobs/"):
            rest = path[len("/api/evolution/jobs/"):]
            jid = rest.split("/")[0]
            job = self.evolution.get_job(jid)
            if job is None:
                self._err(404, "job not found")
            else:
                self._json(200, {"job": job})
        elif path == "/api/evolution/stream":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            jid = (q.get("job") or [""])[0]
            if not self.evolution.get_job(jid):
                self._err(404, "job not found")
            else:
                self._evolution_stream(jid)
        elif path == "/api/data/capabilities":
            self._json(200, {"capabilities": data_lab.capabilities(self.public_host),
                             "datasets": self.data_store.list()})
        elif path == "/api/data/datasets":
            self._json(200, {"datasets": self.data_store.list()})
        elif path.startswith("/api/data/datasets/"):
            self._data_dataset_get(path[len("/api/data/datasets/"):])
        elif path.startswith("/static/"):
            self._static(path[len("/static/"):])
        elif path in ("/favicon.ico", "/favicon.svg", "/logo.svg"):
            self._static("logo.svg")
        elif path == "/manifest.webmanifest":
            self._static("manifest.webmanifest")
        elif path in ("/robots.txt", "/sitemap.xml"):
            self._static(path[1:])
        else:
            self._err(404, f"unknown path: {path}")

    def _static(self, rel: str) -> None:
        rel = rel.lstrip("/")
        if ".." in rel or rel.startswith("."):
            self._err(403, "forbidden")
            return
        target = (STATIC_DIR / rel).resolve()
        if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
            self._err(404, "file not found")
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send_bytes(200, target.read_bytes(), ctype)

    def _begin_download(self, status: int, size: int, ctype: str, name: str,
                        accept_ranges: bool = False, content_range: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Vary", "Origin")
        if accept_ranges:
            self.send_header("Accept-Ranges", "bytes")
        if content_range:
            self.send_header("Content-Range", content_range)
        for k, v in self._security_headers().items():
            self.send_header(k, v)
        self.end_headers()

    def _parse_range(self, size: int) -> tuple[int, int] | str | None:
        rng = self.headers.get("Range")
        if not rng:
            return None
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        if not m:
            return "invalid"
        start_s, end_s = m.groups()
        if not start_s and not end_s:
            return "invalid"
        if start_s:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
        else:
            suffix = int(end_s)
            if suffix <= 0:
                return "invalid"
            start, end = max(0, size - suffix), size - 1
        if start >= size or start > end:
            return "invalid"
        return start, min(end, size - 1)

    def _stream_file(self, path: Path, start: int = 0, length: int | None = None) -> None:
        if getattr(self, "_head_only", False):
            return
        with path.open("rb") as fh:
            if start:
                fh.seek(start)
            remaining = length
            while True:
                want = min(65536, remaining) if remaining is not None else 65536
                chunk = fh.read(want)
                if not chunk:
                    break
                self.wfile.write(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
                    if remaining <= 0:
                        break

    def _download(self, raw_name: str) -> None:
        name = urllib.parse.unquote(raw_name)
        try:
            ctype, target = downloads.resolve_download(name, self.downloads_root, self.downloads_cache)
        except (KeyError, FileNotFoundError):
            self._err(404, "download not found")
            return
        try:
            if isinstance(target, tuple):
                directory, prefix = target
                size = downloads.model_zip_size(directory, prefix)
                self._begin_download(200, size, ctype, name)
                if not getattr(self, "_head_only", False):
                    for chunk in downloads.iter_model_zip(directory, prefix):
                        self.wfile.write(chunk)
                return

            path = target
            size = path.stat().st_size
            rng = self._parse_range(size)
            if rng == "invalid":
                self._begin_download(416, 0, ctype, name, accept_ranges=True,
                                     content_range=f"bytes */{size}")
                return
            if rng is None:
                self._begin_download(200, size, ctype, name, accept_ranges=True)
                self._stream_file(path)
            else:
                start, end = rng
                self._begin_download(206, end - start + 1, ctype, name, accept_ranges=True,
                                     content_range=f"bytes {start}-{end}/{size}")
                self._stream_file(path, start, end - start + 1)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # -----------------------------------------------------------------------
    # Data Lab (local upload / clean / analyze / restricted Python)
    # -----------------------------------------------------------------------

    def _data_upload(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._err(400, "invalid Content-Length")
            return
        if length <= 0 or length > data_lab.MAX_FILE_BYTES:
            # Drain exactly Content-Length bytes so the client receives a clean HTTP 400
            remaining = min(length, data_lab.MAX_FILE_BYTES + 2 * 1024 * 1024)
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
            self._err(400, f"文件大小需在 1B ~ {data_lab.MAX_FILE_BYTES // (1024 * 1024)}MB 之间")
            return
        raw = self.rfile.read(length)
        name = urllib.parse.unquote(self.headers.get("X-Filename") or "upload")
        try:
            parsed = data_lab.parse_upload(name, raw)
            meta = self.data_store.add(parsed)
            self._json(200, {"dataset": meta, "preview": self.data_store.preview(meta["id"])})
        except data_lab.DataError as exc:
            self._err(400, str(exc))

    def _data_dataset_get(self, rest: str) -> None:
        parts = rest.split("/")
        did = parts[0]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", did):
            self._err(400, "invalid dataset id")
            return
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if len(parts) == 2 and parts[1] == "export":
            rec = self.data_store.get(did)
            if rec is None or rec.get("kind") != "table":
                self._err(404, "table dataset not found")
                return
            fmt = (q.get("format") or ["csv"])[0].lower()
            if fmt == "json":
                body = json.dumps(rec.get("rows", []), ensure_ascii=False, indent=2).encode("utf-8")
                ctype, fname = "application/json; charset=utf-8", f"sojourner-{did}.json"
            else:
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=rec.get("columns", []), extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rec.get("rows", []))
                body = ("\ufeff" + buf.getvalue()).encode("utf-8")
                ctype, fname = "text/csv; charset=utf-8", f"sojourner-{did}.csv"
            self._begin_download(200, len(body), ctype, fname)
            if not getattr(self, "_head_only", False):
                self.wfile.write(body)
            return
        if len(parts) == 2 and parts[1] == "analyze":
            rec = self.data_store.get(did)
            if rec is None:
                self._err(404, "dataset not found")
            elif rec.get("kind") != "table":
                self._err(400, "请选择表格数据集进行分析")
            else:
                try:
                    analysis = data_lab.analyze(
                        rec.get("columns", []), rec.get("rows", []),
                        group_by=(q.get("group_by") or [""])[0],
                        agg=(q.get("agg") or ["count"])[0],
                        value_col=(q.get("value_col") or [""])[0],
                        hist_col=(q.get("hist_col") or [""])[0],
                        bins=int((q.get("bins") or ["8"])[0] or 8),
                    )
                    self._json(200, {"analysis": analysis})
                except (ValueError, data_lab.DataError) as exc:
                    self._err(400, str(exc))
            return
        if len(parts) != 1:
            self._err(404, "unknown path")
            return
        preview = self.data_store.preview(did, int((q.get("limit") or [200])[0]),
                                          int((q.get("offset") or [0])[0]))
        if preview is None:
            self._err(404, "dataset not found")
        else:
            self._json(200, {"dataset": preview})

    def _data_dataset_post(self, rest: str, payload: dict) -> None:
        parts = rest.split("/")
        if len(parts) != 2 or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", parts[0]):
            self._err(404, "unknown data path")
            return
        did, action = parts
        rec = self.data_store.get(did)
        if rec is None:
            self._err(404, "dataset not found")
            return
        try:
            if action == "sheet":
                meta = self.data_store.select_sheet(did, str(payload.get("sheet") or ""))
                if meta is None:
                    self._err(404, "sheet not found")
                    return
                self._json(200, {"dataset": meta, "preview": self.data_store.preview(meta["id"])})
            elif action == "transform":
                if rec.get("kind") != "table":
                    raise data_lab.DataError("代码文件不能直接做表格清洗")
                ops = payload.get("ops")
                if payload.get("preset") == "standard_clean" and not ops:
                    ops = data_lab.standard_clean_ops(rec.get("columns", []), rec.get("rows", []))
                if not isinstance(ops, list) or not ops:
                    raise data_lab.DataError("请提供至少一条清洗算子")
                cols, rows, log = data_lab.apply_ops(rec.get("columns", []), rec.get("rows", []), ops)
                meta = self.data_store.add({
                    "name": f"{Path(rec['name']).stem} · 清洗{len(self.data_store.list())}.csv",
                    "kind": "table", "suffix": ".csv", "size": rec.get("size", 0),
                    "columns": cols, "rows": rows,
                }, derived_from=did, transform_log=log)
                self._json(200, {"dataset": meta, "preview": self.data_store.preview(meta["id"]), "log": log})
            elif action == "analyze":
                if rec.get("kind") != "table":
                    raise data_lab.DataError("请选择表格数据集进行分析")
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query) if not payload else {}

                def arg(k, d=""):
                    return str((payload.get(k) or (q.get(k) or [d])[0]) or d)
                analysis = data_lab.analyze(
                    rec.get("columns", []), rec.get("rows", []),
                    group_by=arg("group_by"), agg=arg("agg", "count"),
                    value_col=arg("value_col"), hist_col=arg("hist_col"),
                    bins=int(arg("bins", "8") or 8),
                )
                self._json(200, {"analysis": analysis})
            else:
                self._err(404, "unknown data action")
        except (data_lab.DataError, ValueError) as exc:
            self._err(400, str(exc))

    def do_POST(self) -> None:
        if not self._host_ok():
            self._err(400, "invalid Host header")
            return
        if not self._same_origin():
            self._err(403, "cross-origin request forbidden")
            return
        if not self._token_ok():
            self._drain_body()
            self._err(401, "访问需要有效的访问令牌（access token）")
            return
        path = self._path()
        if path == "/api/data/upload":
            if self._rate_limited("upload"):
                return
            self._data_upload()
            return
        try:
            payload = self._body()
        except Exception as exc:
            self._err(400, str(exc))
            return
        if path == "/api/search":
            if self._rate_limited("search"):
                return
            self._json(200, web_search.search(str(payload.get("q") or ""),
                                              limit=int(payload.get("limit") or 5)))
        elif path == "/api/conversations":
            try:
                self._json(200, {"conversation": self.store.save(payload)})
            except ValueError as exc:
                self._err(400, str(exc))
        elif path == "/api/evolution":
            if self._rate_limited("evolution"):
                return
            try:
                job = self.evolution.start(payload)
                self._json(202, {"job": job})
            except ValueError as exc:
                self._err(400, str(exc))
            except PermissionError as exc:
                self._err(403, str(exc))
            except RuntimeError as exc:
                self._err(409, str(exc))
        elif path == "/api/evolution/sft-import":
            if self._rate_limited("evolution"):
                return
            try:
                self._json(200, self.evolution.import_sft(payload.get("records")))
            except ValueError as exc:
                self._err(400, str(exc))
            except PermissionError as exc:
                self._err(403, str(exc))
        elif re.fullmatch(r"/api/evolution/jobs/[A-Za-z0-9_-]+/cancel", path):
            jid = path.split("/")[4]
            try:
                self._json(200, {"job": self.evolution.cancel(jid)})
            except KeyError:
                self._err(404, "job not found")
        elif path == "/api/chat":
            if self._rate_limited("chat"):
                return
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                self._err(400, "messages must be a non-empty list")
                return
            self._chat(payload)
        elif path == "/api/data/paste":
            try:
                name = str(payload.get("name") or "粘贴内容.txt")
                content = payload.get("content")
                if not isinstance(content, str):
                    raise data_lab.DataError("content 必须是字符串")
                parsed = data_lab.parse_upload(name, content.encode("utf-8"))
                meta = self.data_store.add(parsed)
                self._json(200, {"dataset": meta, "preview": self.data_store.preview(meta["id"])})
            except data_lab.DataError as exc:
                self._err(400, str(exc))
        elif path == "/api/data/run":
            if self._rate_limited("run"):
                return
            try:
                did = str(payload.get("dataset_id") or "")
                rec = self.data_store.get(did) if did else None
                columns = rec.get("columns", []) if rec else []
                rows = rec.get("rows", []) if rec else []
                result = data_lab.run_python(
                    payload.get("code") or "", columns, rows,
                    timeout=int(payload.get("timeout") or data_lab.CODE_TIMEOUT),
                    enabled=data_lab.code_enabled(self.public_host),
                )
                self._json(200, {"run": result})
            except (data_lab.DataError, ValueError) as exc:
                self._err(400, str(exc))
            except PermissionError as exc:
                self._err(403, str(exc))
        elif path.startswith("/api/data/datasets/"):
            self._data_dataset_post(path[len("/api/data/datasets/"):], payload)
        else:
            self._err(404, f"unknown path: {path}")

    def do_DELETE(self) -> None:
        if not self._host_ok():
            self._err(400, "invalid Host header")
            return
        if not self._same_origin():
            self._err(403, "cross-origin request forbidden")
            return
        if not self._token_ok():
            self._drain_body()
            self._err(401, "访问需要有效的访问令牌（access token）")
            return
        path = self._path()
        if path == "/api/conversations":
            self._json(200, {"cleared": self.store.clear()})
        elif path.startswith("/api/conversations/"):
            cid = path.rsplit("/", 1)[-1]
            if self.store.delete(cid):
                self._json(200, {"deleted": cid})
            else:
                self._err(404, "conversation not found")
        elif path == "/api/data/datasets":
            self._json(200, {"cleared": self.data_store.clear()})
        elif path.startswith("/api/data/datasets/"):
            did = path.rsplit("/", 1)[-1]
            if self.data_store.delete(did):
                self._json(200, {"deleted": did})
            else:
                self._err(404, "dataset not found")
        else:
            self._err(404, f"unknown path: {path}")

    def _evolution_stream(self, jid: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        for k, v in self._security_headers().items():
            self.send_header(k, v)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Vary", "Origin")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        seen = 0
        last_state = None
        try:
            for _ in range(1800):  # up to 12 minutes
                job = self.evolution.get_job(jid)
                if job is None:
                    break
                lines = job["lines"]
                for line in lines[seen:]:
                    self.wfile.write(("data: " + json.dumps({"line": line}, ensure_ascii=False) + "\n\n").encode("utf-8"))
                seen = len(lines)
                snapshot = {"status": job["status"], "exit_code": job["exit_code"],
                            "finished": job["finished"], "result": job["result"]}
                if snapshot != last_state:
                    self.wfile.write(("data: " + json.dumps({"job": snapshot}, ensure_ascii=False) + "\n\n").encode("utf-8"))
                    last_state = snapshot
                self.wfile.flush()
                if job["status"] in ("done", "failed", "cancelled"):
                    break
                time.sleep(0.4)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _chat(self, payload: dict) -> None:
        try:
            resolved = resolve_backend(payload, public_host=self.public_host)
        except ValueError as exc:
            self._err(400, str(exc))
            return
        backend = resolved[0]
        if not payload.get("stream"):
            text = ""
            tool_calls = None
            for chunk in iter_chat_chunks(payload, resolved):
                if chunk.get("error"):
                    self._json(int(chunk["error"].get("code", 502)), chunk["error"])
                    return
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text += delta.get("content") or ""
                    # iter_chat_chunks emits tool_calls as a sibling of delta on
                    # choices[0] (to keep the OpenAI delta shape unambiguous); the
                    # standard delta.tool_calls position is also honoured.
                    emitted = choices[0].get("tool_calls") or delta.get("tool_calls")
                    if emitted:
                        tool_calls = emitted
            message = {"role": "assistant", "content": text}
            if tool_calls:
                message["tool_calls"] = tool_calls
            self._json(200, {"choices": [{"message": message, "finish_reason": "stop"}],
                             "sojourner_backend": backend})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        for k, v in self._security_headers().items():
            self.send_header(k, v)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Vary", "Origin")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Sojourner-Backend", backend)
        self.end_headers()
        try:
            for chunk in iter_chat_chunks(payload, resolved):
                line = "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                err = "data: " + json.dumps({"error": {"message": f"流式响应异常：{exc}"}},
                                            ensure_ascii=False) + "\n\ndata: [DONE]\n\n"
                self.wfile.write(err.encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass


def _is_public_bind(host: str) -> bool:
    """Whether binding ``host`` exposes the server beyond a personal deployment.

    Loopback and RFC1918/private addresses (e.g. binding the LAN IP so phones and
    tablets on the same Wi-Fi can reach Sojourner) are personal deployments: the
    self-evolution panel and data-lab code execution stay enabled by default.
    An unspecified address (``0.0.0.0``/``::``) or a non-resolvable hostname could
    face any network, so the conservative public default applies there; launch
    scripts override it explicitly with ``SOJOURNER_EVOLUTION=1``.
    """
    host = str(host or "").strip().strip("[]").lower()
    if host in ("", "localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True  # unknown hostname: keep the safe public default
    if ip.is_unspecified:
        return True
    return not (ip.is_loopback or ip.is_private)


def build_server(host: str | None = None, port: int | None = None,
                 store: ConversationStore | None = None,
                 evolution: EvolutionManager | None = None,
                 downloads_root: Path | None = None,
                 downloads_cache: Path | None = None,
                 data_store: data_lab.DatasetStore | None = None) -> ThreadingHTTPServer:
    port = int(port if port is not None else os.environ.get("PORT", 8766))
    host = host or os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    public_host = _is_public_bind(host)
    evo = evolution or (EvolutionManager(public_host=True) if public_host else WebHandler.evolution)
    handler = type("BoundWebHandler", (WebHandler,),
                   {"store": store or WebHandler.store, "evolution": evo,
                    "downloads_root": downloads_root or WebHandler.downloads_root,
                    "downloads_cache": downloads_cache or WebHandler.downloads_cache,
                    "public_host": public_host,
                    "data_store": data_store or WebHandler.data_store})
    return ThreadingHTTPServer((host, port), handler)


def main() -> int:
    httpd = build_server()
    host, port = httpd.server_address[:2]
    print(f"Sojourner AI web: http://{host}:{port}/  (domain={DOMAIN}, backend={DEFAULT_BACKEND})",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
