/* Sojourner AI · sojourner-ai.com — dependency-free web client */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));

  const DEFAULTS = {
    backend: 'auto',
    model: 'sojourner-1.5b',
    local_url: 'http://127.0.0.1:8765/v1',
    api_base: '',
    api_key: '',
    system_prompt: '',
    temperature: 0.7,
    max_tokens: 1024,
    top_p: 0.95,
    web_search: false,
    deep_think: false,
    permission: 'ask',
  };

  const state = {
    config: null,
    convs: [],
    currentId: null,
    messages: [],
    settings: { ...DEFAULTS },
    theme: localStorage.getItem('soj_theme') || 'light',
    streaming: false,
    abort: null,
    search: '',
    pendingFiles: [],
    slashIndex: 0,
    observedBackend: null,
    localAvailable: false,
    evo: null,
    evoStream: null,
    evoStreamId: null,
    evoOpts: { ...loadEvoOpts() },
    downloads: null,
  };

  function loadEvoOpts() {
    const fallback = { per_cycle: 6, eval_limit: 2, eval_max_steps: 4, max_steps: 12,
                       stall_limit: 3, device: 'auto' };
    try {
      return { ...fallback, ...JSON.parse(localStorage.getItem('soj_evo_opts') || '{}') };
    } catch { return { ...fallback }; }
  }

  // -------------------------------------------------------------------------
  // Markdown (safe: HTML escaped before formatting)
  // -------------------------------------------------------------------------
  function inlineMd(s) {
    let t = esc(s);
    t = t.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    t = t.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener">$1</a>');
    return t;
  }

  function renderMd(text) {
    const parts = String(text || '').split(/```(\w*)\n?([\s\S]*?)```/g);
    let out = '';
    for (let i = 0; i < parts.length; i += 3) {
      out += renderBlocks(parts[i]);
      if (i + 2 < parts.length) {
        const lang = (parts[i + 1] || 'text').slice(0, 20);
        const code = esc(parts[i + 2].replace(/\n$/, ''));
        out += `<div class="code-head"><span>${esc(lang)}</span>`
          + `<button class="copy-code" type="button">复制</button></div>`
          + `<pre><code>${code}</code></pre>`;
      }
    }
    return out || '<span class="typing"></span>';
  }

  function renderBlocks(text) {
    const lines = text.split('\n');
    let html = '', i = 0;
    const flushList = (ordered) => {
      const tag = ordered ? 'ol' : 'ul';
      let items = '';
      while (i < lines.length && (ordered ? /^\s*\d+\.\s/.test(lines[i]) : /^\s*[-*+]\s/.test(lines[i]))) {
        items += `<li>${inlineMd(lines[i].replace(ordered ? /^\s*\d+\.\s/ : /^\s*[-*+]\s/, ''))}</li>`;
        i++;
      }
      return `<${tag}>${items}</${tag}>`;
    };
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (/^\s*---+\s*$/.test(line)) { html += '<hr>'; i++; continue; }
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) { const n = h[1].length; html += `<h${n}>${inlineMd(h[2])}</h${n}>`; i++; continue; }
      if (/^\s*>\s?/.test(line)) {
        const buf = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          buf.push(lines[i].replace(/^\s*>\s?/, '')); i++;
        }
        html += `<blockquote>${renderBlocks(buf.join('\n'))}</blockquote>`; continue;
      }
      if (/^\s*[-*+]\s/.test(line)) { html += flushList(false); continue; }
      if (/^\s*\d+\.\s/.test(line)) { html += flushList(true); continue; }
      // Simple markdown table
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1])) {
        const cells = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const head = cells(line); i += 2;
        let rows = '';
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
          rows += '<tr>' + cells(lines[i]).map((c) => `<td>${inlineMd(c)}</td>`).join('') + '</tr>'; i++;
        }
        html += '<table><thead><tr>' + head.map((c) => `<th>${inlineMd(c)}</th>`).join('') +
          '</tr></thead><tbody>' + rows + '</tbody></table>';
        continue;
      }
      const buf = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|>\s?|\s*[-*+]\s|\s*\d+\.\s|\s*---+\s*$)/.test(lines[i])) {
        buf.push(lines[i]); i++;
      }
      html += `<p>${inlineMd(buf.join(' '))}</p>`;
    }
    return html;
  }

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  function toast(msg, isErr = false) {
    const el = document.createElement('div');
    el.className = 'toast' + (isErr ? ' err' : '');
    el.textContent = msg;
    $('toastWrap').appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }

  function saveSettings() {
    localStorage.setItem('soj_settings', JSON.stringify(state.settings));
    state.observedBackend = null;
    updateBackendBadge();
  }

  function updateBackendBadge(observed = null) {
    if (observed !== null) state.observedBackend = observed;
    const labels = { auto: '自动 · 本地优先', local: '本地模型', custom: '自定义 API', demo: '演示模式' };
    const effective = state.observedBackend || state.settings.backend;
    $('backendLabel').textContent = effective === 'demo'
      ? '演示模式 · 未连接模型'
      : (labels[state.settings.backend] || state.settings.backend);
    const dot = $('backendBadge').querySelector('.dot');
    dot.className = 'dot ' + (effective === 'demo' ? 'demo' : 'on');
    $('backendBadge').title = effective === 'demo'
      ? '当前无可用本地模型，回复为明确标注的演示内容'
      : `推理后端：${effective}`;
    $('modelMeta').textContent = state.settings.model || 'sojourner-1.5b';
  }

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return; } catch { /* fallback */ }
    }
    const ta = document.createElement('textarea');
    ta.value = String(text ?? '');
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch { ok = false; }
    ta.remove();
    if (!ok) throw new Error('复制失败，请手动选中后复制');
  }

  function currentTitle() {
    return state.convs.find((c) => c.id === state.currentId)?.title || '新对话';
  }

  function groupDate(iso) {
    if (!iso) return '更早';
    const d = new Date(iso), now = new Date();
    const day = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
    const diff = (day(now) - day(d)) / 86400000;
    if (diff <= 0) return '今天';
    if (diff === 1) return '昨天';
    if (diff < 7) return '近 7 天';
    return '更早';
  }

  async function api(url, opts = {}) {
    const resp = await fetch(url, opts);
    const text = await resp.text();
    let data;
    try { data = JSON.parse(text); } catch { throw new Error(text.slice(0, 200) || `HTTP ${resp.status}`); }
    if (!resp.ok) throw new Error(data.error?.message || `HTTP ${resp.status}`);
    return data;
  }

  // -------------------------------------------------------------------------
  // Conversations
  // -------------------------------------------------------------------------
  function renderConvList() {
    const list = state.convs;
    const el = $('convList');
    if (!list.length) {
      el.innerHTML = `<div class="empty-list">${state.search.trim() ? '没有匹配的对话' : '还没有对话，点「新对话」开始'}</div>`;
      return;
    }
    const groups = new Map();
    for (const c of list) {
      const g = c.pinned ? '置顶' : groupDate(c.updated_at);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(c);
    }
    el.innerHTML = ['置顶', '今天', '昨天', '近 7 天', '更早'].map((g) => {
      const items = groups.get(g);
      if (!items?.length) return '';
      return `<div class="conv-group">${g}</div>` + items.map((c) => `
        <div class="conv-item ${c.id === state.currentId ? 'active' : ''}" data-id="${esc(c.id)}">
          <span class="conv-title">${c.pinned ? '<span class="pinned">★</span> ' : ''}${esc(c.title)}</span>
          <span class="conv-actions">
            <button class="mini" data-act="pin" title="置顶">★</button>
            <button class="mini" data-act="rename" title="重命名">✎</button>
            <button class="mini" data-act="delete" title="删除">✕</button>
          </span>
        </div>`).join('');
    }).join('');
  }

  async function refreshHealth() {
    try {
      const h = await api('/api/health');
      state.localAvailable = !!h.local_available;
      const el = $('localStatus');
      if (el) el.textContent = state.localAvailable
        ? '● 本地模型在线，可直接使用（零 token）'
        : '○ 未检测到本地模型，auto 模式将显示演示回复';
    } catch { /* health is advisory only */ }
  }

  let searchTimer = null;
  async function refreshConvs() {
    try {
      const q = state.search.trim();
      const url = '/api/conversations' + (q ? '?q=' + encodeURIComponent(q) : '');
      const data = await api(url);
      state.convs = data.conversations || [];
      renderConvList();
    } catch (e) { toast('读取会话失败：' + e.message, true); }
  }

  function deriveTitle(text) {
    if (!text) return '新对话';
    let s = String(text).replace(/```[\s\S]*?```/g, ' ');
    s = s.replace(/[`*_#>|~-]+/g, ' ').replace(/\s+/g, ' ').trim();
    if (!s) return '新对话';
    s = s.split(/[。！？；!?;\n]+/)[0].trim();
    return (s || '新对话').slice(0, 24);
  }

  async function saveConversation() {
    if (!state.currentId || !state.messages.length) return;
    const firstUser = state.messages.find((m) => m.role === 'user')?.content || '';
    const title = deriveTitle(firstUser);
    const existing = state.convs.find((c) => c.id === state.currentId);
    try {
      await api('/api/conversations', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: state.currentId, title: existing?.title && existing.title !== '新对话' ? existing.title : title,
          pinned: existing?.pinned || false, model: state.settings.model, messages: state.messages,
        }),
      });
      await refreshConvs();
    } catch (e) { /* local state still intact */ }
  }

  async function newChat() {
    if (state.streaming) stopStream();
    state.currentId = null;
    state.messages = [];
    $('messages').innerHTML = '';
    $('welcome').classList.remove('hidden');
    $('chatTitle').textContent = '新对话';
    renderConvList();
    $('input').focus();
  }

  async function openConversation(id) {
    if (state.streaming) stopStream();
    try {
      const data = await api('/api/conversations/' + encodeURIComponent(id));
      const conv = data.conversation;
      state.currentId = conv.id;
      state.messages = conv.messages || [];
      $('welcome').classList.add('hidden');
      $('messages').innerHTML = '';
      for (const m of state.messages) renderMessage(m);
      $('chatTitle').textContent = conv.title || '新对话';
      renderConvList();
      scrollBottom();
      if (window.innerWidth <= 800) $('app').classList.add('sidebar-off');
    } catch (e) { toast('打开对话失败：' + e.message, true); }
  }

  // -------------------------------------------------------------------------
  // Message rendering
  // -------------------------------------------------------------------------
  function messageHeader(role, meta) {
    const avatar = role === 'assistant'
      ? '<img src="/static/logo.svg" alt="S">'
      : '你';
    return `<div class="avatar">${avatar}</div>`;
  }

  function toolHtml(toolCalls) {
    if (!toolCalls?.length) return '';
    return `<details class="tool-box"><summary>⚙ ${toolCalls.length} 次工具调用</summary><pre>${
      esc(toolCalls.map((c) => c.function?.name + ' ' + (c.function?.arguments || '')).join('\n'))}</pre></details>`;
  }

  function thinkHtml(m) {
    if (!m.reasoning) return '';
    return `<details class="think-box" open><summary>◎ 已深度思考 · ${esc(m.reasoning.slice(0, 40))}…</summary><div class="think-body">${esc(m.reasoning)}</div></details>`;
  }

  function sourcesHtml(m) {
    const s = m.sources;
    if (!s?.results?.length) return '';
    const items = s.results.map((r, i) => `<li><a href="${esc(r.url)}" target="_blank" rel="noopener">[${i + 1}] ${esc(r.title)}</a><span>${esc((r.snippet || '').slice(0, 110))}</span></li>`).join('');
    const rounds = s.rounds ? ` · ${s.rounds} 轮检索` : '';
    const queries = (s.queries || []).length
      ? `<div class="search-queries">${s.queries.map(q => `<span>⌕ ${esc(q)}</span>`).join('')}</div>` : '';
    return `<details class="sources-box" open><summary>⌕ 联网搜索 · ${s.results.length} 条来源${rounds}${s.provider ? '（' + esc(s.provider) + '）' : ''}</summary>${queries}<ol>${items}</ol></details>`;
  }

  function renderMessage(m) {
    const row = document.createElement('div');
    row.className = 'msg ' + m.role;
    row.dataset.role = m.role;
    const actions = m.role === 'user'
      ? '<button data-act="edit">编辑</button><button data-act="copy">复制</button>'
      : '<button data-act="copy">复制</button><button data-act="regen">重新生成</button>';
    row.innerHTML = `${messageHeader(m.role)}<div class="msg-col">
      <div class="bubble">${thinkHtml(m)}${sourcesHtml(m)}<div class="md">${renderMd(m.content || '')}</div>${toolHtml(m.tool_calls)}</div>
      <div class="msg-meta"><span>${esc(m.time || '')}</span>${m.took ? `<span>${m.took}s</span>` : ''}
        <span class="msg-actions">${actions}</span></div>
    </div>`;
    $('messages').appendChild(row);
    return row;
  }

  function scrollBottom() {
    const chat = $('chat');
    chat.scrollTop = chat.scrollHeight;
  }

  // -------------------------------------------------------------------------
  // Streaming chat
  // -------------------------------------------------------------------------
  function stopStream() {
    if (state.abort) state.abort.abort();
    state.streaming = false;
    state.abort = null;
    $('sendBtn').textContent = '▲';
    $('sendBtn').disabled = false;
  }

  async function send(textOverride, opts = {}) {
    if (state.streaming) return;
    const addUser = opts.userMessage !== false;
    let text = (textOverride ?? $('input').value).trim();
    const files = state.pendingFiles.splice(0);
    if (!text && !files.length) return;
    $('input').value = '';
    $('input').style.height = 'auto';
    $('attachments').innerHTML = '';
    $('slashMenu').classList.add('hidden');
    $('welcome').classList.add('hidden');

    if (files.length) {
      const ctx = files.map((f) => `<details class="ctx-box"><summary>📎 ${esc(f.name)}</summary><pre>${esc(f.content)}</pre></details>`).join('\n');
      text = (text ? text + '\n\n' : '') + ctx;
    }
    if (addUser) {
      const userMsg = { role: 'user', content: text, time: nowTime() };
      state.messages.push(userMsg);
      renderMessage(userMsg);
    }

    if (!state.currentId) {
      state.currentId = Math.random().toString(36).slice(2, 12);
      $('chatTitle').textContent = text.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 24) || '新对话';
    }
    const assistantMsg = { role: 'assistant', content: '', time: nowTime() };
    state.messages.push(assistantMsg);
    const row = renderMessage(assistantMsg);
    const mdEl = row.querySelector('.md');
    const metaEl = row.querySelector('.msg-meta');
    mdEl.classList.add('typing');
    scrollBottom();

    state.streaming = true;
    state.abort = new AbortController();
    $('sendBtn').textContent = '■';
    $('sendBtn').disabled = false;

    const apiMessages = state.messages.slice(0, -1)
      .filter((m) => !m.stopped && !m.failed && (m.content || m.tool_calls))
      .map((m) => ({ role: m.role, content: m.content }));
    const payload = {
      messages: apiMessages,
      model: state.settings.model,
      backend: state.settings.backend,
      local_url: state.settings.local_url,
      api_base: state.settings.api_base,
      api_key: state.settings.api_key,
      settings: {
        system_prompt: state.settings.system_prompt,
        temperature: Number(state.settings.temperature),
        max_tokens: Number(state.settings.max_tokens),
        top_p: Number(state.settings.top_p),
      },
      stream: true,
      web_search: !!state.settings.web_search,
      deep_think: !!state.settings.deep_think,
      permission: state.settings.permission || 'ask',
    };
    const t0 = performance.now();
    let lastRender = 0;
    try {
      const resp = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload), signal: state.abort.signal,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error?.message || `HTTP ${resp.status}`);
      }
      const backend = resp.headers.get('X-Sojourner-Backend');
      if (backend) updateBackendBadge(backend);
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') continue;
          let chunk;
          try { chunk = JSON.parse(data); } catch { continue; }
          if (chunk.error) throw new Error(chunk.error.message);
          if (chunk.sojourner_permission) {
            assistantMsg.permission = chunk.sojourner_permission.tier;
          }
          if (chunk.sojourner_search) {
            const s = chunk.sojourner_search;
            assistantMsg.sources = s;
            row.querySelector('.bubble .sources-box')?.remove();
            row.querySelector('.bubble').insertAdjacentHTML('afterbegin', sourcesHtml(assistantMsg));
            if (s.error) toast('联网搜索：' + s.error, true);
            scrollBottom();
          }
          const delta = chunk.choices?.[0]?.delta || {};
          if (delta.content) assistantMsg.content += delta.content;
          if (delta.reasoning_content) {
            assistantMsg.reasoning = (assistantMsg.reasoning || '') + delta.reasoning_content;
          }
          if (delta.tool_calls) {
            assistantMsg.tool_calls = [...(assistantMsg.tool_calls || []), ...delta.tool_calls];
          }
          const now = performance.now();
          if (now - lastRender > 55) {
            mdEl.innerHTML = renderMd(assistantMsg.content);
            const bubble = row.querySelector('.bubble');
            bubble.querySelector('.tool-box')?.remove();
            bubble.querySelector('.think-box')?.remove();
            if (assistantMsg.reasoning) bubble.insertAdjacentHTML('afterbegin', thinkHtml(assistantMsg));
            if (assistantMsg.tool_calls) bubble.insertAdjacentHTML('beforeend', toolHtml(assistantMsg.tool_calls));
            lastRender = now;
            scrollBottom();
          }
        }
      }
      mdEl.innerHTML = renderMd(assistantMsg.content || '（空回复）');
      mdEl.classList.remove('typing');
      const bubble = row.querySelector('.bubble');
      bubble.querySelector('.think-box')?.remove();
      bubble.querySelector('.sources-box')?.remove();
      bubble.insertAdjacentHTML('afterbegin', sourcesHtml(assistantMsg) + thinkHtml(assistantMsg));
      const calls = toolHtml(assistantMsg.tool_calls);
      if (calls) bubble.insertAdjacentHTML('beforeend', calls);
      const took = ((performance.now() - t0) / 1000).toFixed(1);
      assistantMsg.took = took;
      metaEl.insertAdjacentHTML('afterbegin', `<span>${took}s</span>`);
    } catch (e) {
      mdEl.classList.remove('typing');
      if (e.name === 'AbortError') {
        assistantMsg.stopped = true;
        assistantMsg.content = assistantMsg.content || '（已停止生成）';
        mdEl.innerHTML = renderMd(assistantMsg.content);
      } else {
        assistantMsg.failed = true;
        assistantMsg.content = `⚠ 请求失败：${e.message}`;
        mdEl.innerHTML = renderMd(assistantMsg.content);
        toast(e.message, true);
      }
    } finally {
      state.streaming = false;
      state.abort = null;
      $('sendBtn').textContent = '▲';
      $('sendBtn').disabled = false;
      scrollBottom();
      await saveConversation();
    }
  }

  function nowTime() {
    const d = new Date();
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
  }

  // -------------------------------------------------------------------------
  // Self-evolution panel
  // -------------------------------------------------------------------------
  function evoJobLine(job) {
    if (!job) return '尚未运行自进化任务。';
    return (job.lines || []).slice(-60).join('\n');
  }

  function evoHistoryHtml(history) {
    if (!history?.length) return '<div class="evo-note">暂无历史记录。</div>';
    return history.slice(0, 12).map((h) => {
      const kind = h.type === 'baseline' ? '基线'
        : h.type === 'correction' ? '更正'
        : (h.mode === 'verify-only' ? '干跑' : '完整轮次');
      const promoted = h.decision?.promoted;
      const tag = promoted === true ? '<span class="evo-tag ok">已晋升</span>'
        : promoted === false ? '<span class="evo-tag no">未晋升</span>' : '';
      const evalPart = h.evaluation
        ? `评测 ${h.evaluation.passed}/${h.evaluation.total} 通过，完成 ${h.evaluation.completed}/${h.evaluation.total}`
        : (h.metrics ? `基线 ${h.metrics.passed}/${h.metrics.total} 通过` : '');
      const syn = h.synthesis ? `合成 ${h.synthesis.verified}/${h.synthesis.generated} 通过，新增 ${h.synthesis.new_examples} 条 SFT` : '';
      const detail = [syn, evalPart, h.decision?.reason || h.reason || ''].filter(Boolean).join(' · ');
      return `<div class="evo-entry"><div class="row"><strong>${esc(h.cycle ? `第 ${h.cycle} 轮` : kind)}</strong>
        <span class="evo-tag">${esc(kind)}</span>${tag}
        <span class="spacer"></span><span class="evo-note">${esc((h.finished || '').slice(5, 16))}</span></div>
        <div class="detail">${esc(detail)}</div></div>`;
    }).join('');
  }

  function evoStatsHtml(stats) {
    if (!stats) return '';
    const rows = Object.entries(stats.per_builder || {}).map(([name, d]) => {
      const w = stats.curriculum_weights?.[name];
      const wTag = w != null ? `<span class="evo-tag ok">权重 ${esc(w)}</span>` : '';
      return `<div class="evo-entry"><div class="row"><strong>${esc(name)}</strong>
        <span class="spacer"></span><span class="evo-note">合成通过率 ${esc(d.pass_rate)}（${esc(d.verified)}/${esc(d.generated)}）</span>${wTag}</div>
        <div class="detail">无限进化会按通过率自动调整该类任务的合成配比。</div></div>`;
    }).join('');
    if (!rows) return '';
    return `<div class="section-title">进化统计 · 课程导向</div>
      <div class="evo-grid">
        <div class="evo-card"><div class="k">完整轮次</div><div class="v">${esc(stats.full_cycles ?? 0)}</div></div>
        <div class="evo-card"><div class="k">晋升次数</div><div class="v">${esc(stats.promotions ?? 0)}</div></div>
      </div>${rows}`;
  }

  function renderEvolutionBody() {
    const e = state.evo;
    if (!e) return '<div class="evo-note">正在加载自进化状态…</div>';
    const s = e.state || {};
    const best = s.best || {};
    const running = !!e.running;
    const activeJob = (e.jobs || []).find((j) => j.id === e.running)
      || (e.jobs || []).find((j) => (j.lines || []).length);
    const cap = e.capabilities || {};
    const ready = cap.merged_model && cap.trainer;
    const o = state.evoOpts;
    const dis = running || !e.enabled ? 'disabled' : '';
    return `
      <div class="evo-note">${esc(e.note || '')}</div>
      <div class="section-title">当前状态</div>
      <div class="evo-grid">
        <div class="evo-card"><div class="k">已完成轮次</div><div class="v">${esc(s.cycles ?? 0)}</div></div>
        <div class="evo-card"><div class="k">最佳通过率</div><div class="v">${best.passed ?? 0}/${best.total ?? 0}</div></div>
        <div class="evo-card"><div class="k">已验证轨迹</div><div class="v">${esc(e.counts?.auto_sft ?? 0)}</div></div>
        <div class="evo-card"><div class="k">SFT 总量</div><div class="v">${esc(e.counts?.total_sft ?? 0)}</div></div>
      </div>
      ${evoStatsHtml(e.stats)}
      <div class="section-title">执行控制</div>
      <div class="evo-note">${e.enabled
        ? (ready ? '● 本地模型与训练器就绪，可运行完整闭环。手机/平板可在同一 Wi-Fi 打开本页远程控制进化。' : '○ 未检测到本地合并权重，仅建议运行「干跑校验」。')
        : '⚠ 面向公网的部署默认禁用训练执行；用平台启动脚本部署（已含 SOJOURNER_EVOLUTION=1）或手动设置该变量即可开启。'}</div>
      <div class="evo-actions">
        <button class="btn" id="evoDryBtn" ${dis}>⟳ 干跑校验</button>
        <button class="btn" id="evoBaseBtn" ${dis}>◎ 测量基线</button>
        <button class="btn primary" id="evoFullBtn" ${dis}>✦ 运行一轮</button>
        <button class="btn primary" id="evoEndlessBtn" ${dis}>∞ 无限进化</button>
        <label class="btn" id="evoImportBtn" ${e.enabled ? '' : 'disabled'}>⬆ 导入 SFT<input type="file" id="evoImportFile" accept=".jsonl,.json" class="hidden"></label>
        <button class="btn danger ${running ? '' : 'hidden'}" id="evoStopBtn">■ 停止</button>
      </div>
      <div class="section-title">运行参数</div>
      <div class="evo-grid">
        <div class="field"><label>每轮合成数</label><input id="evoPerCycle" type="number" min="1" max="24" step="1" value="${esc(o.per_cycle)}" ${dis}></div>
        <div class="field"><label>评测样本数</label><input id="evoEvalLimit" type="number" min="1" max="8" step="1" value="${esc(o.eval_limit)}" ${dis}></div>
        <div class="field"><label>评测步数上限</label><input id="evoEvalSteps" type="number" min="1" max="32" step="1" value="${esc(o.eval_max_steps)}" ${dis}></div>
        <div class="field"><label>训练步数上限</label><input id="evoMaxSteps" type="number" min="1" max="100" step="1" value="${esc(o.max_steps)}" ${dis}></div>
        <div class="field"><label>停滞停止（轮）</label><input id="evoStallLimit" type="number" min="1" max="10" step="1" value="${esc(o.stall_limit)}" ${dis}></div>
      </div>
      <div class="field"><label>训练设备</label>
        <select id="evoDevice" ${dis}>
          <option value="auto" ${o.device === 'auto' ? 'selected' : ''}>自动（有 CUDA 用显卡）</option>
          <option value="cpu" ${o.device === 'cpu' ? 'selected' : ''}>CPU（显存不足时可选）</option>
        </select>
        <div class="hint">完整轮次会在本机执行 LoRA 训练与评测（6GB 显卡约 8 分钟），只有严格改善才晋升；全程不消耗外部平台 token。</div>
        <div class="hint">∞ 无限进化会连续循环：每轮根据历史合成通过率自动调整任务类型配比，连续 ${esc(o.stall_limit)} 轮无晋升自动停止；「■ 停止」会在当前轮结束后优雅暂停，随时可再启动继续。</div>
      </div>
      <div class="section-title">实时日志</div>
      <pre class="evo-log" id="evoLog">${esc(evoJobLine(activeJob))}</pre>
      <div class="section-title">历史与晋升决策</div>
      ${evoHistoryHtml(e.history || [])}
    `;
    // Bind controls before the early return: the stop button must work while running.
    $('evoDryBtn').onclick = () => startEvolution('dry-run');
    $('evoBaseBtn').onclick = () => startEvolution('baseline');
    $('evoFullBtn').onclick = () => startEvolution('full');
    $('evoEndlessBtn').onclick = () => startEvolution('endless');
    $('evoImportFile').onchange = (ev) => importEvolutionSft(ev.target.files[0]);
    $('evoStopBtn').onclick = cancelEvolution;
    if (running) streamEvolutionJob(e.running);
  }

  async function refreshEvolution() {
    try {
      state.evo = await api('/api/evolution');
      if (!$('drawer').classList.contains('hidden') && $('drawerTitle').textContent === '自进化') {
        $('drawerBody').innerHTML = renderEvolutionBody();
      }
    } catch (err) { toast('读取自进化状态失败：' + err.message, true); }
  }

  function streamEvolutionJob(jid) {
    if (!jid || (state.evoStreamId === jid && state.evoStream)) return;
    if (state.evoStream) state.evoStream.abort();
    const ctrl = new AbortController();
    state.evoStream = ctrl;
    state.evoStreamId = jid;
    (async () => {
      let finished = false;
      try {
        const resp = await fetch('/api/evolution/stream?job=' + encodeURIComponent(jid),
          { signal: ctrl.signal });
        if (!resp.ok || !resp.body) return;
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const line of lines) {
            if (!line.startsWith('data:')) continue;
            const data = line.slice(5).trim();
            if (data === '[DONE]') continue;
            let chunk;
            try { chunk = JSON.parse(data); } catch { continue; }
            const log = $('evoLog');
            if (chunk.line && log) {
              log.textContent = (log.textContent + '\n' + chunk.line).split('\n').slice(-120).join('\n');
              log.scrollTop = log.scrollHeight;
            }
            if (chunk.job && chunk.job.status !== 'running' && chunk.job.status !== 'queued' && !finished) {
              finished = true;
              toast('自进化任务' + (chunk.job.status === 'done' ? '完成' : '结束') +
                (chunk.job.result?.decision?.promoted ? ' · 模型已晋升' : ' · 模型未晋升'));
              await refreshEvolution();
            }
          }
        }
      } catch { /* stream closed or drawer changed */ }
      finally {
        if (state.evoStream === ctrl) {
          state.evoStream = null;
          state.evoStreamId = null;
        }
      }
    })();
  }

  function collectEvoOpts() {
    const clamp = (id, low, high, fallback) => {
      const el = $(id);
      if (!el) return fallback;
      const n = Number(el.value);
      return Number.isFinite(n) ? Math.max(low, Math.min(high, Math.round(n))) : fallback;
    };
    const opts = {
      per_cycle: clamp('evoPerCycle', 1, 24, 6),
      eval_limit: clamp('evoEvalLimit', 1, 8, 2),
      eval_max_steps: clamp('evoEvalSteps', 1, 32, 4),
      max_steps: clamp('evoMaxSteps', 1, 100, 12),
      stall_limit: clamp('evoStallLimit', 1, 10, 3),
      device: $('evoDevice')?.value === 'cpu' ? 'cpu' : 'auto',
    };
    state.evoOpts = opts;
    localStorage.setItem('soj_evo_opts', JSON.stringify(opts));
    return opts;
  }

  async function startEvolution(mode) {
    try {
      const data = await api('/api/evolution', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, ...collectEvoOpts() }),
      });
      const label = { 'dry-run': '干跑校验', baseline: '测量基线', full: '单轮进化',
                      endless: '无限进化' }[mode] || mode;
      toast('已启动：' + label);
      await refreshEvolution();
    } catch (err) { toast('启动失败：' + err.message, true); }
  }

  async function cancelEvolution() {
    const id = state.evo?.running;
    if (!id) return;
    try {
      await api('/api/evolution/jobs/' + encodeURIComponent(id) + '/cancel', { method: 'POST' });
      toast('已请求停止');
      await refreshEvolution();
    } catch (err) { toast('停止失败：' + err.message, true); }
  }

  async function importEvolutionSft(file) {
    if (!file) return;
    try {
      const text = await file.text();
      let records;
      try {
        const parsed = JSON.parse(text);
        records = Array.isArray(parsed) ? parsed : [parsed];
      } catch {
        // JSONL: one transcript object per line
        records = text.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l));
      }
      const result = await api('/api/evolution/sft-import', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ records }),
      });
      toast(`导入完成：接受 ${result.accepted} 条，新增 ${result.imported} 条，`
        + `重复 ${result.duplicates} 条，无效 ${result.invalid} 条`);
      await refreshEvolution();
    } catch (err) { toast('导入失败：' + err.message, true); }
  }

  // -------------------------------------------------------------------------
  // Downloads & cross-device deployment
  // -------------------------------------------------------------------------
  function fmtSize(n) {
    if (!Number.isFinite(n) || n < 0) return '—';
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
    if (n < 1073741824) return (n / 1048576).toFixed(1) + ' MB';
    return (n / 1073741824).toFixed(2) + ' GB';
  }

  function downloadCard(a) {
    const kind = a.kind === 'source' ? '开源包' : a.kind === 'model' ? '模型权重' : '启动脚本';
    const hash = a.sha256 && a.sha256.length === 64 ? ` · SHA256 ${esc(a.sha256.slice(0, 12))}…` : '';
    return `<div class="dl-item">
      <div class="dl-head"><strong>${esc(a.title)}</strong><span class="evo-tag">${esc(kind)}</span></div>
      <div class="dl-desc">${esc(a.note)}</div>
      <div class="dl-meta"><span>${esc(a.platform)}</span><span>${fmtSize(a.size)}${hash}</span></div>
      <a class="btn primary dl-btn" href="${esc(a.url)}" download="${esc(a.name)}">⬇ 下载 ${esc(a.name)}</a>
    </div>`;
  }

  function renderDownloadsBody() {
    const d = state.downloads;
    if (!d) return '<div class="evo-note">正在加载下载清单…</div>';
    const groups = [
      ['完整开源包（解压即用）', d.items.filter((i) => i.kind === 'source')],
      ['各平台一键启动脚本', d.items.filter((i) => i.kind === 'script')],
      ['本地模型权重（按需流式打包，可选）', d.items.filter((i) => i.kind === 'model')],
    ];
    const lan = d.lan_url
      ? `<div class="dl-lan">同一 Wi-Fi 下，手机 / 平板打开
          <a href="${esc(d.lan_url)}" target="_blank" rel="noopener">${esc(d.lan_url)}</a>
          <button class="btn" id="copyLanBtn" type="button">复制地址</button></div>`
      : `<div class="evo-note">未自动检测到私有局域网 IP：在电脑终端运行 <code>ipconfig</code>（Windows）
          或 <code>hostname -I</code>（macOS/Linux）查看；手机与电脑连同一 Wi-Fi 后访问
          <code>http://&lt;电脑IP&gt;:8766/</code>。</div>`;
    return `
      <div class="dl-banner"><strong>${esc(d.price)}</strong>
        <div>MIT 开源 · 作者 Shaojun Gu · <a href="https://github.com/SergeantKu/sojourner" target="_blank" rel="noopener">GitHub 源码 ↗</a></div>
        <div>品牌域名：<code>${esc(d.domain)}</code> · 版本 v${esc(d.version)}</div>
      </div>
      <div class="section-title">电脑 / 平板 / 手机都能用</div>
      ${lan}
      <div class="dl-steps">
        <div><strong>1. 电脑本地部署</strong>：下载开源包，运行对应平台的启动脚本（Windows 双击 <code>start-windows.bat</code>，macOS/Linux 执行 <code>sh start-macos.sh</code> / <code>sh start-linux.sh</code>），打开 <code>http://localhost:8766/</code>。</div>
        <div><strong>2. 平板与手机</strong>：连同一 Wi-Fi 访问上方局域网地址；用浏览器「添加到主屏幕 / 安装应用」即可全屏使用（PWA）。无需在手机上安装 PyTorch。</div>
        <div><strong>3. Android 本地运行（可选）</strong>：在 Termux 中解压并运行 <code>sh start-termux.sh</code>；iOS 可在 iSH 运行或用 Safari 连接电脑端。</div>
        <div><strong>4. 获取本地模型</strong>：运行 <code>python fetch-model.py</code> 下载 MIT 底座（约 3.4GB），或下载下方已合并的 Sojourner 权重；在「设置」选「本地模型」即可零 token 无限使用。</div>
      </div>
      ${(d.notes || []).map((n) => `<div class="evo-note">· ${esc(n)}</div>`).join('')}
      <div class="section-title">下载清单</div>
      ${groups.filter(([, items]) => items.length).map(([title, items]) =>
        `<div class="dl-group-title">${esc(title)}</div>` + items.map(downloadCard).join('')).join('')}
      <div class="evo-note">所有下载均 served 自本机（同源、无第三方 CDN），不含任何 API 密钥或私人会话记录。</div>
    `;
    if (d.lan_url && $('copyLanBtn')) {
      $('copyLanBtn').onclick = async () => {
        try { await copyText(d.lan_url); toast('局域网地址已复制'); }
        catch (err) { toast(err.message, true); }
      };
    }
  }

  async function refreshDownloads() {
    try {
      state.downloads = await api('/api/downloads');
      if (!$('drawer').classList.contains('hidden') && $('drawerTitle').textContent === '下载 / 部署') {
        $('drawerBody').innerHTML = renderDownloadsBody();
      }
    } catch (err) { toast('读取下载清单失败：' + err.message, true); }
  }

  // -------------------------------------------------------------------------
  // Drawers: settings / prompts / downloads / evolution / about
  // -------------------------------------------------------------------------
  function openDrawer(panel) {
    $('drawer').classList.remove('hidden');
    $('scrim').classList.remove('hidden');
    const s = state.settings;
    const body = $('drawerBody');
    if (panel === 'data') {
      closeDrawer();
      if (window.SojournerDataLab) window.SojournerDataLab.open();
      return;
    }
    if (panel === 'settings') {
      $('drawerTitle').textContent = '设置';
      body.innerHTML = `
        <div class="section-title">推理后端</div>
        <div class="field"><label>模式</label>
          <select id="setBackend">
            <option value="auto">自动（本地优先，否则演示）</option>
            <option value="local">本地 Sojourner 模型</option>
            <option value="custom">自定义 OpenAI 兼容 API</option>
            <option value="demo">演示模式（无需模型）</option>
          </select>
          <div class="hint">本机运行 <code>sojourner launch --port 8765</code> 即可零 token 无限使用。</div>
          <div class="hint" id="localStatus">${state.localAvailable ? '● 本地模型在线，可直接使用' : '○ 未检测到本地模型，auto 模式将显示演示回复'}</div>
        </div>
        <div class="field"><label>模型名称</label><input id="setModel" value="${esc(s.model)}"></div>
        <div class="field"><label>本地服务地址</label><input id="setLocal" value="${esc(s.local_url)}"></div>
        <div class="field"><label>自定义 API 地址（含 /v1）</label><input id="setApiBase" placeholder="https://api.example.com/v1" value="${esc(s.api_base)}"></div>
        <div class="field"><label>API Key（仅保存在本浏览器，不写入服务器）</label>
          <input id="setApiKey" type="password" placeholder="sk-..." value="${esc(s.api_key)}"></div>
        <div class="section-title">操作权限</div>
        <div class="field"><label>AI 操作权限（参考 DeepSeek）</label>
          <select id="setPermission">
            <option value="full">完全操作 — AI 可直接操作桌面应用、网页与文件</option>
            <option value="ask">需授权 — 每步写/命令/GUI 操作前先征求同意</option>
            <option value="readonly">不允许 — 仅读取，禁止任何修改与操作</option>
          </select>
          <div class="hint">「完全操作」会直接驱动桌面应用与网页；真实 GUI 控制需安装并授权浏览器/电脑控制插件，否则相关操作会如实提示未启用。</div>
        </div>
        <div class="section-title">生成参数</div>
        <div class="field"><label>系统提示词（留空则使用默认）</label><textarea id="setSystem">${esc(s.system_prompt)}</textarea></div>
        <div class="field-row">
          <div class="field"><label>Temperature</label><input id="setTemp" type="number" min="0" max="2" step="0.1" value="${s.temperature}"></div>
          <div class="field"><label>Max tokens</label><input id="setMax" type="number" min="64" max="8192" step="64" value="${s.max_tokens}"></div>
        </div>
        <button class="btn primary" id="saveSettings">保存设置</button>
        <div class="section-title">数据管理</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button class="btn" id="exportMdBtn">导出 Markdown</button>
          <button class="btn" id="exportJsonBtn">导出 JSON</button>
          <button class="btn" id="importJsonBtn">导入 JSON</button>
          <button class="btn" id="exportAllBtn">导出全部对话</button>
          <button class="btn danger" id="clearAllBtn">清空全部对话</button>
          <input type="file" id="importFile" hidden accept=".json">
        </div>`;
      $('setBackend').value = s.backend;
      $('setPermission').value = s.permission || 'ask';
      $('saveSettings').onclick = () => {
        Object.assign(state.settings, {
          backend: $('setBackend').value, model: $('setModel').value.trim() || DEFAULTS.model,
          local_url: $('setLocal').value.trim(), api_base: $('setApiBase').value.trim(),
          api_key: $('setApiKey').value.trim(), system_prompt: $('setSystem').value,
          temperature: Number($('setTemp').value), max_tokens: Number($('setMax').value),
          permission: $('setPermission').value || 'ask',
        });
        saveSettings(); closeDrawer(); toast('设置已保存');
      };
      $('exportMdBtn').onclick = exportChat;
      $('exportJsonBtn').onclick = () => {
        if (!state.messages.length) { toast('当前对话为空'); return; }
        download(`${currentTitle()}.json`, JSON.stringify({
          id: state.currentId, title: currentTitle(), messages: state.messages,
        }, null, 2), 'application/json');
        toast('已导出 JSON');
      };
      $('importJsonBtn').onclick = () => $('importFile').click();
      $('importFile').onchange = async (e) => {
        try {
          const obj = JSON.parse(await e.target.files[0].text());
          const items = obj.conversations ? Object.values(obj.conversations) : [obj];
          let n = 0;
          for (const c of items) {
            if (!Array.isArray(c.messages)) continue;
            await api('/api/conversations', { method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ ...c, id: c.id || Math.random().toString(36).slice(2, 12) }) });
            n++;
          }
          await refreshConvs(); toast(`已导入 ${n} 条对话`);
        } catch (err) { toast('导入失败：' + err.message, true); }
        e.target.value = '';
      };
      $('exportAllBtn').onclick = async () => {
        try {
          const data = await api('/api/conversations');
          const items = (data.conversations || []).map((c) => api('/api/conversations/' + encodeURIComponent(c.id))
            .then((r) => r.conversation));
          const all = await Promise.all(items);
          download(`sojourner-conversations-${new Date().toISOString().slice(0, 10)}.json`,
            JSON.stringify({ conversations: all }, null, 2), 'application/json');
          toast(`已导出 ${all.length} 条对话`);
        } catch (err) { toast('导出全部失败：' + err.message, true); }
      };
      $('clearAllBtn').onclick = async () => {
        if (!confirm('确定清空服务器上的全部对话？此操作不可撤销，建议先导出备份。')) return;
        try {
          const data = await api('/api/conversations', { method: 'DELETE' });
          await newChat();
          await refreshConvs();
          toast(`已清空 ${data.cleared} 条对话`);
        } catch (err) { toast('清空失败：' + err.message, true); }
      };
    } else if (panel === 'prompts') {
      $('drawerTitle').textContent = '提示词库';
      body.innerHTML = '<p style="color:var(--muted);font-size:12px">点击填入输入框，也可在输入框直接输入 <code>/</code> 快速选择。</p>'
        + (state.config?.prompts || []).map((p) => `
          <div class="prompt-card"><div class="p-title">${esc(p.title)}</div>
          <div class="p-text">${esc(p.prompt)}</div>
          <button class="btn" data-template="${esc(p.prompt)}">填入输入框</button></div>`).join('');
      body.querySelectorAll('[data-template]').forEach((b) => b.onclick = () => {
        $('input').value = b.dataset.template;
        $('input').focus(); closeDrawer();
      });
    } else if (panel === 'downloads') {
      $('drawerTitle').textContent = '下载 / 部署';
      body.innerHTML = '<div class="evo-note">正在加载下载清单…</div>';
      refreshDownloads();
    } else if (panel === 'evolution') {
      $('drawerTitle').textContent = '自进化';
      body.innerHTML = '<div class="evo-note">正在加载自进化状态…</div>';
      refreshEvolution();
    } else {
      $('drawerTitle').textContent = '关于 Sojourner AI';
      body.innerHTML = `
        <div class="about-hero"><img class="about-logo" src="/static/logo.svg" width="64" height="64" alt="Sojourner">
          <h3>Sojourner AI</h3><p>sojourner-ai.com · 开源、本地优先</p></div>
        <div class="section-title">能力</div>
        <ul class="about-list">
          <li>多会话管理、搜索、置顶、重命名与导入导出</li>
          <li>Markdown 渲染、代码块一键复制、工具调用展示</li>
          <li>SSE 流式输出、随时停止、重新生成</li>
          <li>本地模型 / 自定义 OpenAI 兼容接口 / 演示模式</li>
          <li>环境验证式自进化面板：干跑校验、基线测量、完整轮次与实时日志</li>
          <li>免费开源下载与跨设备部署：源码包、电脑/平板/手机启动脚本、模型权重流式下载、PWA</li>
          <li>本地数据工作台：CSV / Excel / JSON / Python 代码上传，清洗流水线、统计分析与图表、受限 Python 运行</li>
          <li>深度/浅色主题、快捷键、移动端适配</li>
        </ul>
        <div class="section-title">信息</div>
        <div class="kv"><span>域名</span><span>sojourner-ai.com</span></div>
        <div class="kv"><span>作者</span><span>Shaojun Gu</span></div>
        <div class="kv"><span>许可证</span><span>MIT</span></div>
        <div class="kv"><span>开源仓库</span><a href="https://github.com/SergeantKu/sojourner" target="_blank" rel="noopener">GitHub ↗</a></div>
        <div class="section-title">隐私与成本</div>
        <p style="font-size:12px;color:var(--muted)">会话数据保存在你访问的服务器或浏览器本地；选择「本地模型」时，推理完全在本机完成，不消耗任何 AI 平台 token，无限免费。自定义 API 的密钥仅保存在浏览器 localStorage，不会写入服务器数据库。</p>`;
    }
  }

  function closeDrawer() {
    $('drawer').classList.add('hidden');
    $('scrim').classList.add('hidden');
    if (state.evoStream) { state.evoStream.abort(); state.evoStream = null; }
    state.evoStreamId = null;
  }

  // -------------------------------------------------------------------------
  // Export / import / attachments / slash commands
  // -------------------------------------------------------------------------
  function download(name, content, type) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([content], { type }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  async function exportChat() {
    if (!state.messages.length) { toast('当前对话为空'); return; }
    const title = currentTitle();
    const md = `# ${title}\n\n` + state.messages.map((m) =>
      `## ${m.role === 'user' ? '用户' : 'Sojourner'}\n\n${m.content || ''}\n`).join('\n---\n\n');
    download(`${title}.md`, md, 'text/markdown;charset=utf-8');
    toast('已导出 Markdown');
  }

  function updateSlashMenu() {
    const v = $('input').value;
    const menu = $('slashMenu');
    if (!v.startsWith('/')) { menu.classList.add('hidden'); return; }
    const q = v.slice(1).toLowerCase();
    const items = (state.config?.prompts || []).filter((p) => p.title.toLowerCase().includes(q) || p.id.includes(q));
    if (state.slashIndex >= items.length) state.slashIndex = 0;
    menu.innerHTML = items.map((p, i) => `
      <div class="slash-item ${i === state.slashIndex ? 'sel' : ''}" data-idx="${i}">
        <span class="ico">✦</span><div><div class="s-title">/${p.id} · ${esc(p.title)}</div>
        <div class="s-desc">${esc(p.prompt.slice(0, 52))}</div></div></div>`).join('');
    menu.classList.toggle('hidden', !items.length);
    menu.querySelectorAll('.slash-item').forEach((el) => el.onclick = () => {
      $('input').value = items[Number(el.dataset.idx)].prompt;
      menu.classList.add('hidden'); $('input').focus();
    });
  }

  async function handleFiles(files) {
    for (const f of files) {
      if (f.size > 200 * 1024) { toast(`文件过大：${f.name}`, true); continue; }
      const text = await f.text();
      state.pendingFiles.push({ name: f.name, content: text });
    }
    $('attachments').innerHTML = state.pendingFiles.map((f, i) =>
      `<span class="attachment">📎 ${esc(f.name)} <button data-i="${i}" type="button">✕</button></span>`).join('');
    $('attachments').querySelectorAll('button').forEach((b) => b.onclick = () => {
      state.pendingFiles.splice(Number(b.dataset.i), 1);
      $('attachments').innerHTML = state.pendingFiles.map((f, i) =>
        `<span class="attachment">📎 ${esc(f.name)} <button data-i="${i}" type="button">✕</button></span>`).join('');
    });
  }

  // -------------------------------------------------------------------------
  // Event wiring
  // -------------------------------------------------------------------------
  function syncModeButtons() {
    $('deepThinkBtn').classList.toggle('on', !!state.settings.deep_think);
    $('webSearchBtn').classList.toggle('on', !!state.settings.web_search);
  }

  function wire() {
    $('deepThinkBtn').onclick = () => {
      state.settings.deep_think = !state.settings.deep_think;
      saveSettings(); syncModeButtons();
    };
    $('webSearchBtn').onclick = () => {
      state.settings.web_search = !state.settings.web_search;
      saveSettings(); syncModeButtons();
    };
    $('newChatBtn').onclick = newChat;
    $('sendBtn').onclick = () => state.streaming ? stopStream() : send();
    $('sidebarToggle').onclick = () => $('app').classList.toggle('sidebar-off');
    $('sidebarClose').onclick = () => $('app').classList.add('sidebar-off');
    $('exportBtn').onclick = exportChat;
    $('settingsBtn').onclick = $('openSettings').onclick = () => openDrawer('settings');
    $('welcomeDownload').onclick = () => openDrawer('downloads');
    $('welcomeData').onclick = $('dataBtn').onclick = () => openDrawer('data');
    $('drawerClose').onclick = $('scrim').onclick = closeDrawer;
    $('themeBtn').onclick = () => {
      state.theme = state.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = state.theme;
      localStorage.setItem('soj_theme', state.theme);
      $('themeBtn').textContent = state.theme === 'dark' ? '☾' : '☀';
    };
    document.querySelectorAll('.nav-item').forEach((b) => b.onclick = () => openDrawer(b.dataset.panel));
    $('searchInput').oninput = (e) => {
      state.search = e.target.value;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(refreshConvs, 180);
    };
    $('convList').onclick = async (e) => {
      const item = e.target.closest('.conv-item');
      if (!item) return;
      const id = item.dataset.id;
      const act = e.target.closest('[data-act]')?.dataset.act;
      if (act === 'delete') {
        if (!confirm('删除这条对话？')) return;
        await api('/api/conversations/' + encodeURIComponent(id), { method: 'DELETE' });
        if (state.currentId === id) await newChat();
        await refreshConvs(); toast('已删除');
      } else if (act === 'pin') {
        const c = state.convs.find((x) => x.id === id);
        await api('/api/conversations', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id, pinned: !c.pinned }) });
        await refreshConvs();
      } else if (act === 'rename') {
        const c = state.convs.find((x) => x.id === id);
        const title = prompt('重命名对话：', c.title);
        if (title?.trim()) {
          await api('/api/conversations', { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id, title: title.trim(), pinned: c.pinned }) });
          await refreshConvs();
        }
      } else await openConversation(id);
    };
    $('messages').onclick = async (e) => {
      const copy = e.target.closest('.copy-code');
      if (copy) {
        const code = copy.parentElement.nextElementSibling?.textContent || '';
        await copyText(code);
        copy.textContent = '已复制'; setTimeout(() => copy.textContent = '复制', 1500); return;
      }
      const btn = e.target.closest('[data-act]');
      if (!btn) return;
      const row = btn.closest('.msg');
      const idx = [...$('messages').children].indexOf(row);
      const act = btn.dataset.act;
      if (act === 'copy') {
        await copyText(state.messages[idx]?.content || ''); toast('已复制消息');
      } else if (act === 'edit') {
        const v = prompt('编辑消息：', state.messages[idx]?.content || '');
        if (v !== null) { state.messages[idx].content = v; row.querySelector('.md').innerHTML = renderMd(v); await saveConversation(); }
      } else if (act === 'regen') {
        if (state.streaming) return;
        const prior = state.messages.slice(0, idx);
        const lastUser = [...prior].reverse().find((m) => m.role === 'user');
        if (!lastUser) { toast('没有可重新生成的用户消息'); return; }
        state.messages = prior;
        $('messages').innerHTML = '';
        for (const m of state.messages) renderMessage(m);
        await send(lastUser.content, { userMessage: false });
      }
    };
    $('input').addEventListener('input', () => {
      const el = $('input');
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 180) + 'px';
      updateSlashMenu();
    });
    $('input').addEventListener('keydown', (e) => {
      if (!$('slashMenu').classList.contains('hidden')) {
        const items = $('slashMenu').querySelectorAll('.slash-item');
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
          e.preventDefault();
          state.slashIndex = (state.slashIndex + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
          updateSlashMenu(); return;
        }
        if (e.key === 'Enter' && items.length) { e.preventDefault(); items[state.slashIndex]?.click(); return; }
        if (e.key === 'Escape') { $('slashMenu').classList.add('hidden'); return; }
      }
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
    });
    $('attachBtn').onclick = () => $('fileInput').click();
    $('fileInput').onchange = (e) => { handleFiles([...e.target.files]); e.target.value = ''; };
    document.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault(); $('app').classList.remove('sidebar-off'); $('searchInput').focus();
      } else if (e.altKey && e.key.toLowerCase() === 'n') {
        e.preventDefault(); newChat();
      } else if (e.key === 'Escape') {
        if (!$('drawer').classList.contains('hidden')) closeDrawer();
        else if (state.streaming) stopStream();
      }
    });
  }

  async function init() {
    document.documentElement.dataset.theme = state.theme;
    $('themeBtn').textContent = state.theme === 'dark' ? '☾' : '☀';
    try {
      state.settings = { ...DEFAULTS, ...JSON.parse(localStorage.getItem('soj_settings') || '{}') };
    } catch { /* ignore corrupt settings */ }
    syncModeButtons();
    updateBackendBadge();
    wire();
    try {
      state.config = await api('/api/config');
      $('starterGrid').innerHTML = (state.config.starters || []).map((s) => `
        <div class="starter" data-prompt="${esc(s.prompt)}">
          <div class="st-title">${esc(s.title)}</div><div class="st-desc">${esc(s.prompt.slice(0, 56))}…</div>
        </div>`).join('');
      $('starterGrid').onclick = (e) => {
        const s = e.target.closest('.starter'); if (s) send(s.dataset.prompt);
      };
      if (state.config.default_model && !localStorage.getItem('soj_settings')) {
        state.settings.model = state.config.default_model;
      }
    } catch (e) { toast('加载配置失败：' + e.message, true); }
    await Promise.all([refreshConvs(), refreshHealth()]);
  }

  init();
})();
