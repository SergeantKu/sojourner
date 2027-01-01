"""Sojourner AI web server — standalone, stdlib-only, single-port.

Designed to run both inside the Sojourner repository (``python -m sojourner.web.server``
or ``sojourner web``) and as a standalone deployable directory (``python server.py``).

Environment:
    PORT                    listening port (default 8766)
    HOST                    bind address (default 0.0.0.0 when PORT is set, else 127.0.0.1)
    SOJOURNER_DOMAIN        brand domain (default sojournerai.com)
    SOJOURNER_BACKEND       auto | demo | local | custom (default auto)
    SOJOURNER_LOCAL_URL     local Sojourner OpenAI-compatible endpoint
    SOJOURNER_API_BASE      default OpenAI-compatible endpoint for custom backend
    SOJOURNER_API_KEY       default API key for custom backend
    SOJOURNER_MODEL         default model id

Endpoints:
    GET  /                       web app
    GET  /static/<file>          static assets
    GET  /api/config             site config and prompt library
    GET  /api/health             health check
    GET  /api/conversations      list saved conversations
    POST /api/conversations      upsert a conversation
    DELETE /api/conversations/<id>
    POST /api/chat               chat completion (JSON or SSE stream)
"""

from __future__ import annotations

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

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
DATA_DIR = HERE / "data"
MAX_BODY = 4 * 1024 * 1024

DOMAIN = os.environ.get("SOJOURNER_DOMAIN", "sojournerai.com")
DEFAULT_LOCAL_URL = os.environ.get("SOJOURNER_LOCAL_URL", "http://127.0.0.1:8765/v1")
DEFAULT_API_BASE = os.environ.get("SOJOURNER_API_BASE", "")
DEFAULT_API_KEY = os.environ.get("SOJOURNER_API_KEY", "")
DEFAULT_MODEL = os.environ.get("SOJOURNER_MODEL", "sojourner-1.5b")
DEFAULT_BACKEND = os.environ.get("SOJOURNER_BACKEND", "auto")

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

    def list(self) -> list[dict]:
        with self._lock:
            items = []
            for cid, conv in self._load().items():
                items.append({
                    "id": cid,
                    "title": conv.get("title") or "新对话",
                    "created_at": conv.get("created_at", ""),
                    "updated_at": conv.get("updated_at", ""),
                    "pinned": bool(conv.get("pinned", False)),
                    "model": conv.get("model", DEFAULT_MODEL),
                    "message_count": len(conv.get("messages", [])),
                })
            return sorted(items, key=lambda c: (c["pinned"], c["updated_at"]), reverse=True)

    def get(self, cid: str) -> dict | None:
        with self._lock:
            return self._load().get(cid)

    def save(self, conv: dict) -> dict:
        cid = str(conv.get("id") or uuid.uuid4().hex[:16])
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._lock:
            items = self._load()
            existing = items.get(cid, {})
            record = {
                "id": cid,
                "title": conv.get("title") or existing.get("title") or "新对话",
                "created_at": existing.get("created_at") or conv.get("created_at") or now,
                "updated_at": now,
                "pinned": bool(conv.get("pinned", existing.get("pinned", False))),
                "model": conv.get("model", existing.get("model", DEFAULT_MODEL)),
                "messages": conv["messages"] if "messages" in conv else existing.get("messages", []),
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
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def _local_available(url: str) -> bool:
    try:
        with urllib.request.urlopen(_normalize_base(url) + "/models", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def resolve_backend(payload: dict) -> tuple[str, str, str, str]:
    """Return (backend, base_url, api_key, model)."""
    requested = str(payload.get("backend") or DEFAULT_BACKEND).lower()
    local_url = str(payload.get("local_url") or DEFAULT_LOCAL_URL)
    api_base = str(payload.get("api_base") or DEFAULT_API_BASE)
    api_key = str(payload.get("api_key") or DEFAULT_API_KEY)
    model = str(payload.get("model") or DEFAULT_MODEL)

    if requested == "custom":
        if not api_base.startswith(("http://", "https://")):
            raise ValueError("自定义模式需要填写有效的 http(s) API 地址")
        return "custom", api_base, api_key, model
    if requested == "local":
        return "local", local_url, "", model
    if requested == "demo":
        return "demo", "", "", model
    # auto: prefer local Sojourner service, otherwise demo (never silently call paid APIs)
    if _local_available(local_url):
        return "local", local_url, "", model
    return "demo", "", "", model


def iter_chat_chunks(payload: dict):
    """Yield SSE delta dicts (or a final error dict) for a chat request."""
    backend, base_url, api_key, model = resolve_backend(payload)
    messages = payload.get("messages") or []
    settings = payload.get("settings") or {}
    stream = bool(payload.get("stream", True))

    if backend == "demo":
        text = demo_reply(messages)
        for i in range(0, len(text), 12):
            yield {"choices": [{"delta": {"content": text[i:i + 12]}}]}
            time.sleep(0.012)
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "sojourner_backend": "demo"}
        return

    upstream = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "temperature": float(settings.get("temperature", 0.7)),
        "max_tokens": int(settings.get("max_tokens", 1024)),
    }
    if settings.get("system_prompt"):
        upstream["messages"] = [{"role": "system", "content": settings["system_prompt"]}, *messages]
    elif backend == "local":
        upstream["messages"] = [{"role": "system", "content": TRAINING_SYSTEM_PROMPT}, *messages]
    if settings.get("top_p") is not None:
        upstream["top_p"] = float(settings["top_p"])
    if settings.get("tools"):
        upstream["tools"] = settings["tools"]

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
            chunk["sojourner_backend"] = backend
            yield chunk
        return

    try:
        obj = json.loads(raw)
        text = obj["choices"][0]["message"].get("content") or ""
        tool_calls = obj["choices"][0]["message"].get("tool_calls")
    except Exception:
        yield {"error": {"message": "上游返回了非 OpenAI 格式响应"}}
        return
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

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} - {fmt % args}", flush=True)

    def _send_bytes(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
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

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("request body too large")
        data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def _path(self) -> str:
        return urllib.parse.urlparse(self.path).path.rstrip("/")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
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
        path = self._path()
        if path in ("", "/index.html"):
            self._static("index.html")
        elif path == "/api/health":
            self._json(200, {"status": "ok", "domain": DOMAIN, "backend": DEFAULT_BACKEND})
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
                             "export", "themes", "shortcuts", "local-first"],
            })
        elif path == "/api/conversations":
            self._json(200, {"conversations": self.store.list()})
        elif path.startswith("/api/conversations/"):
            cid = path.rsplit("/", 1)[-1]
            conv = self.store.get(cid)
            if conv is None:
                self._err(404, "conversation not found")
            else:
                self._json(200, {"conversation": conv})
        elif path.startswith("/static/"):
            self._static(path[len("/static/"):])
        elif path in ("/favicon.ico", "/favicon.svg", "/logo.svg"):
            self._static("logo.svg")
        elif path == "/manifest.webmanifest":
            self._static("manifest.webmanifest")
        else:
            self._err(404, f"unknown path: {path}")

    def _static(self, rel: str) -> None:
        rel = rel.lstrip("/")
        if ".." in rel or rel.startswith("."):
            self._err(403, "forbidden")
            return
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._err(404, "file not found")
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send_bytes(200, target.read_bytes(), ctype)

    def do_POST(self) -> None:
        path = self._path()
        try:
            payload = self._body()
        except Exception as exc:
            self._err(400, str(exc))
            return
        if path == "/api/conversations":
            self._json(200, {"conversation": self.store.save(payload)})
        elif path == "/api/chat":
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                self._err(400, "messages must be a non-empty list")
                return
            self._chat(payload)
        else:
            self._err(404, f"unknown path: {path}")

    def do_DELETE(self) -> None:
        path = self._path()
        if path.startswith("/api/conversations/"):
            cid = path.rsplit("/", 1)[-1]
            if self.store.delete(cid):
                self._json(200, {"deleted": cid})
            else:
                self._err(404, "conversation not found")
        else:
            self._err(404, f"unknown path: {path}")

    def _chat(self, payload: dict) -> None:
        try:
            backend, _, _, _ = resolve_backend(payload)
        except ValueError as exc:
            self._err(400, str(exc))
            return
        if not payload.get("stream"):
            text = ""
            tool_calls = None
            for chunk in iter_chat_chunks(payload):
                if chunk.get("error"):
                    self._json(502, chunk["error"])
                    return
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text += delta.get("content") or ""
                    if delta.get("tool_calls"):
                        tool_calls = delta["tool_calls"]
            message = {"role": "assistant", "content": text}
            if tool_calls:
                message["tool_calls"] = tool_calls
            self._json(200, {"choices": [{"message": message, "finish_reason": "stop"}],
                             "sojourner_backend": backend})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Sojourner-Backend", backend)
        self.end_headers()
        try:
            for chunk in iter_chat_chunks(payload):
                line = "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def build_server(host: str | None = None, port: int | None = None,
                 store: ConversationStore | None = None) -> ThreadingHTTPServer:
    port = int(port if port is not None else os.environ.get("PORT", 8766))
    host = host or os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    handler = type("BoundWebHandler", (WebHandler,), {"store": store or WebHandler.store})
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
