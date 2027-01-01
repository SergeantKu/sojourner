"""Dependency-free local chat page served by ``sojourner serve`` / ``launch``.

No CDN, no fonts, no analytics, no external requests: everything the page
needs is in this string, and the only network call it makes is to the local
/v1/chat/completions endpoint on 127.0.0.1.
"""

from __future__ import annotations

# Same vector mark as assets/sojourner-logo.svg, inlined so the page stays
# self-contained (no CDN, no external image request).
LOGO_SVG = (
    '<svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden="true">'
    '<defs>'
    '<linearGradient id="s-tile" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#3066ff"/><stop offset="0.48" stop-color="#744aff"/>'
    '<stop offset="1" stop-color="#c44ae8"/></linearGradient>'
    '<linearGradient id="s-mark" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#f7faff"/></linearGradient>'
    '</defs>'
    '<rect x="3" y="3" width="94" height="94" rx="24" fill="url(#s-tile)"/>'
    '<path d="M 70 24 C 52 11, 25 15, 27 34 C 29 46, 73 48, 71 64 '
    'C 69 84, 38 88, 27 76" fill="none" stroke="url(#s-mark)" '
    'stroke-width="11.2" stroke-linecap="round"/>'
    '<path d="M 79 12.2 Q 80.4 19.6 87.8 21 Q 80.4 22.4 79 29.8 '
    'Q 77.6 22.4 70.2 21 Q 77.6 19.6 79 12.2 Z" fill="url(#s-mark)"/>'
    '</svg>'
)

CHAT_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sojourner AI · 本地</title>
<style>
  :root { color-scheme: light; --bg:#ffffff; --panel:#f6f7fb; --line:#e2e6ee;
          --fg:#1a2230; --muted:#5f6b7f; --accent:#3066ff; --user:#eaf1ff; --bot:#f6f8fc;
          --danger:#d64545; --ok:#1d9e5f; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; }
  header { display:flex; align-items:center; gap:12px; padding:12px 20px;
           border-bottom:1px solid var(--line); background:var(--panel); }
  .logo { width:34px; height:34px; border-radius:10px; display:grid; place-items:center; flex:0 0 auto; }
  .logo svg, .avatar svg { display:block; }
  h1 { font-size:16px; margin:0; font-weight:650; letter-spacing:.3px; }
  .sub { color:var(--muted); font-size:12px; }
  .banner { background:#eef4ff; border:1px solid #cdddfc; color:#1a4bbd; font-size:12.5px;
            padding:8px 14px; margin:10px auto 0; max-width:860px; border-radius:10px;
            text-align:center; }
  .banner a { color:#1a4bbd; font-weight:650; }
  .spacer { flex:1; }
  .badge { font-size:12px; color:var(--muted); border:1px solid var(--line);
           border-radius:999px; padding:3px 10px; white-space:nowrap; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%;
         background:var(--muted); margin-right:6px; }
  .dot.on { background:var(--ok); } .dot.off { background:var(--danger); }
  button { font:inherit; cursor:pointer; border-radius:8px; border:1px solid var(--line);
           background:var(--panel); color:var(--fg); padding:7px 12px; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); color:#ffffff; border-color:var(--accent); font-weight:600; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  #chat { max-width:860px; margin:0 auto; padding:24px 20px 150px; }
  .msg { display:flex; gap:12px; margin-bottom:18px; }
  .avatar { flex:0 0 30px; height:30px; border-radius:8px; display:grid; place-items:center;
            font-size:12px; font-weight:700; background:var(--line); color:var(--fg); }
  .msg.user .avatar { background:var(--accent); color:#ffffff; }
  .bubble { background:var(--bot); border:1px solid var(--line); border-radius:12px;
            padding:11px 14px; white-space:pre-wrap; word-break:break-word; flex:1; }
  .msg.user .bubble { background:var(--user); }
  .tools { margin-top:8px; border-top:1px dashed var(--line); padding-top:8px;
           font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; color:var(--muted); }
  .tools b { color:var(--accent); }
  .empty { color:var(--muted); text-align:center; margin-top:70px; }
  .chips { display:flex; flex-wrap:wrap; gap:8px; justify-content:center; margin-top:18px; }
  .chip { font-size:13px; color:var(--muted); padding:6px 12px; }
  footer { position:fixed; bottom:0; left:0; right:0; border-top:1px solid var(--line);
           background:var(--panel); padding:12px 20px 16px; }
  .composer { max-width:860px; margin:0 auto; display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; resize:none; min-height:48px; max-height:160px; padding:12px;
             border-radius:10px; border:1px solid var(--line); background:var(--bg);
             color:var(--fg); font:inherit; outline:none; }
  textarea:focus { border-color:var(--accent); }
  .hint { max-width:860px; margin:6px auto 0; font-size:11px; color:var(--muted); }
</style>
</head>
<body>
<header>
  <div class="logo">__LOGO_SVG__</div>
  <div><h1>Sojourner AI</h1><div class="sub">开源本地模型 · 不消耗平台 token · 无限免费</div></div>
  <div class="spacer"></div>
  <div class="badge"><span class="dot" id="dot"></span><span id="status">检查中…</span></div>
  <button onclick="clearChat()">清空</button>
</header>
<div class="banner">这是模型后端的轻量对话页（端口 8765，仅聊天）。完整平台 —— <a href="http://127.0.0.1:8766/">▦ 数据工作台 · 自进化 · 下载部署 · 设置</a> —— 请打开 127.0.0.1:8766</div>
<div id="chat"><div class="empty" id="empty">
  本地模型已就绪，开始对话吧。<div class="chips">
  <button class="chip" onclick="ask(this)">写一个打印斐波那契数列的 Python 脚本</button>
  <button class="chip" onclick="ask(this)">解释一下什么是 LoRA 微调</button>
  <button class="chip" onclick="ask(this)">帮我规划一个本地 Agent 的目录结构</button>
  </div></div></div>
<footer>
  <div class="composer">
    <textarea id="input" placeholder="给 Sojourner 发消息… (Enter 发送, Shift+Enter 换行)"></textarea>
    <button class="primary" id="send" onclick="send()">发送</button>
  </div>
  <div class="hint">全部在本机运行：模型权重、推理、界面均不访问外部 AI 平台。工具调用会以 JSON 形式展示。</div>
</footer>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
let history = [];

async function health() {
  try {
    const r = await fetch('/health');
    const j = await r.json();
    document.getElementById('dot').className = 'dot on';
    document.getElementById('status').textContent = j.model || '本地服务已就绪';
  } catch (e) {
    document.getElementById('dot').className = 'dot off';
    document.getElementById('status').textContent = '服务未响应';
  }
}
function esc(s) { return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function add(role, text, calls) {
  document.getElementById('empty')?.remove();
  const row = document.createElement('div');
  row.className = 'msg ' + role;
  const av = document.createElement('div'); av.className = 'avatar';
  if (role === 'user') { av.textContent = '你'; }
  else { av.classList.add('logo'); av.style.width = '30px'; av.style.height = '30px';
         av.innerHTML = '__LOGO_SVG__'; }
  const b = document.createElement('div'); b.className = 'bubble';
  b.innerHTML = esc(text || (calls && calls.length ? '' : '(空回复)'));
  if (calls && calls.length) {
    const box = document.createElement('div'); box.className = 'tools';
    box.innerHTML = calls.map(c => '<div><b>' + esc(c.function?.name || 'tool') +
      '</b> ' + esc(c.function?.arguments || '{}') + '</div>').join('');
    b.appendChild(box);
  }
  row.appendChild(av); row.appendChild(b); chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
}
function clearChat() { history = []; chat.innerHTML = '<div class="empty">对话已清空，开始新的一轮吧。</div>'; }
function ask(el) { input.value = el.textContent; send(); }
async function send() {
  const text = input.value.trim();
  if (!text || sendBtn.disabled) return;
  input.value = ''; sendBtn.disabled = true; sendBtn.textContent = '思考中…';
  add('user', text, null); history.push({role:'user', content:text});
  try {
    const r = await fetch('/v1/chat/completions', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({model:'sojourner-1.5b', messages:history, stream:false})
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error?.message || ('HTTP ' + r.status));
    const msg = j.choices[0].message;
    add('assistant', msg.content, msg.tool_calls);
    history.push({role:'assistant', content: msg.content || ''});
    if (history.length > 20) history = history.slice(-20);
  } catch (e) { add('assistant', '出错了：' + e.message, null); }
  finally { sendBtn.disabled = false; sendBtn.textContent = '发送'; input.focus(); }
}
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
health(); input.focus();
</script>
</body>
</html>
""".replace("__LOGO_SVG__", LOGO_SVG)
