/* Sojourner Data Lab — dependency-free local data workbench UI */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
  const fmtSize = (n) => n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(2)} MB`;

  const state = {
    caps: null,
    datasets: [],
    current: null,
    preview: null,
    analysis: null,
    run: null,
    tab: 'preview',
    ops: [],
    analyzeOpts: { group_by: '', agg: 'count', value_col: '', hist_col: '', bins: 8 },
    code: '',
    offset: 0,
    limit: 100,
    busy: false,
  };

  const TEMPLATES = {
    summary: `# 本地数据概览（df 已自动推断数值列）\nprint("行数:", len(df), "列数:", len(df.columns))\nprint(df.describe(include='all').to_string())\nresult = {"rows": len(df), "columns": list(df.columns)}`,
    group: `# 分组统计（修改列名即可）\nnum = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]\nif len(df.columns) >= 2 and num:\n    key = next(c for c in df.columns if c != num[0])\n    result = df.groupby(key, dropna=False)[num[0]].agg(['count', 'mean', 'sum']).reset_index().to_dict('records')\nelse:\n    result = "需要至少一列分类与一列数值"`,
    outliers: `# IQR 异常值检测\nnum = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]\nout = []\nfor c in num:\n    q1, q3 = df[c].quantile([0.25, 0.75])\n    iqr = q3 - q1\n    bad = df[(df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)]\n    out.append({"column": c, "outliers": len(bad), "low": round(q1 - 1.5 * iqr, 3), "high": round(q3 + 1.5 * iqr, 3)})\nresult = out`,
    corr: `# 数值列相关性矩阵\num = df.select_dtypes(include='number')\nresult = um.corr().round(3).reset_index().to_dict('records') if len(um.columns) > 1 else "数值列不足 2 列"`,
    clean: `# 自定义清洗并导出结果（result 可保存为新数据集）\nclean = df.dropna(how='all').drop_duplicates()\nfor c in clean.columns:\n    if clean[c].dtype == object:\n        clean[c] = clean[c].astype(str).str.strip()\nprint("清洗后行数:", len(clean))\nresult = clean.head(200).to_dict('records')`,
    custom: `# 在此编写 Python 分析代码\n# 可用变量：df (pandas DataFrame，若可用)、rows、columns、pd、np、math、statistics、re、csv、json\nprint("前 5 行：")\nprint(df.head().to_string())\nresult = df.head(20).to_dict('records')`,
  };

  const OP_META = {
    trim: { label: '清理首尾空白', fields: [] },
    drop_empty_rows: { label: '删除全空行', fields: [] },
    dedupe: { label: '按列去重', fields: [['columns', '去重依据列（留空=全部列）', 'cols_multi']] },
    drop_missing: { label: '删除指定列缺失行', fields: [['columns', '检查列', 'cols_multi']] },
    fill_missing: { label: '填充缺失值', fields: [['column', '列', 'col'], ['mode', '方式', 'fill_mode'], ['value', '固定值', 'text']] },
    rename: { label: '重命名列', fields: [['mapping', '旧名=新名（逗号分隔）', 'text']] },
    select: { label: '仅保留指定列', fields: [['columns', '保留列', 'cols_multi']] },
    drop_columns: { label: '删除指定列', fields: [['columns', '删除列', 'cols_multi']] },
    filter: { label: '条件筛选', fields: [['column', '列', 'col'], ['condition', '条件', 'condition'], ['value', '比较值', 'text']] },
    sort: { label: '排序', fields: [['column', '列', 'col'], ['desc', '降序', 'bool']] },
    type_cast: { label: '列类型转换', fields: [['column', '列', 'col'], ['type', '目标类型', 'cast_type']] },
    normalize: { label: '数值归一化', fields: [['column', '列', 'col'], ['mode', '方式', 'norm_mode']] },
    clip_outliers: { label: 'IQR 异常值缩尾', fields: [['column', '列', 'col'], ['factor', '系数（默认 1.5）', 'text']] },
    sample: { label: '随机抽样', fields: [['n', '行数', 'text']] },
  };

  function toast(msg, isErr = false) {
    const el = document.createElement('div');
    el.className = 'toast' + (isErr ? ' err' : '');
    el.textContent = msg;
    $('toastWrap').appendChild(el);
    setTimeout(() => el.remove(), 3800);
  }

  async function api(url, opts = {}) {
    const resp = await fetch(url, opts);
    let data = {};
    try { data = await resp.json(); } catch { /* ignore */ }
    if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
    return data;
  }

  let inited = false;
  function open() {
    $('dataLab').classList.remove('hidden');
    $('dataLabClose').onclick = close;
    if (!inited) {
      inited = true;
      bindStatic();
    }
    refresh();
  }
  function close() { $('dataLab').classList.add('hidden'); }

  function bindStatic() {
    $('dlDrop').onclick = () => $('dlFile').click();
    $('dlDrop').ondragover = (e) => { e.preventDefault(); $('dlDrop').classList.add('dragover'); };
    $('dlDrop').ondragleave = () => $('dlDrop').classList.remove('dragover');
    $('dlDrop').ondrop = (e) => {
      e.preventDefault();
      $('dlDrop').classList.remove('dragover');
      uploadFiles(e.dataTransfer.files);
    };
    $('dlFile').onchange = (e) => { uploadFiles(e.target.files); e.target.value = ''; };
    $('dlPasteBtn').onclick = pasteContent;
    $('dlClearBtn').onclick = async () => {
      if (!confirm('确定清空本机保存的全部数据集？此操作不可撤销。')) return;
      try {
        await api('/api/data/datasets', { method: 'DELETE' });
        state.datasets = []; state.current = null; state.preview = null; state.analysis = null; state.run = null;
        render(); toast('已清空本地数据集');
      } catch (err) { toast('清空失败：' + err.message, true); }
    };
  }

  async function refresh() {
    try {
      const d = await api('/api/data/capabilities');
      state.caps = d.capabilities;
      state.datasets = d.datasets || [];
      $('dlPrivacy').textContent = state.caps.code_execution
        ? '● 本地处理 · 零 token · 代码沙箱已开启'
        : '● 本地处理 · 零 token · 代码执行已禁用';
      if (!state.current || !state.datasets.some((x) => x.id === state.current.id)) {
        state.current = state.datasets[0] || null;
        state.offset = 0; state.ops = []; state.analysis = null; state.run = null;
      }
      await loadCurrent();
    } catch (err) { toast('加载数据工作台失败：' + err.message, true); }
  }

  async function loadCurrent() {
    if (!state.current) { render(); return; }
    try {
      const d = await api(`/api/data/datasets/${encodeURIComponent(state.current.id)}?limit=${state.limit}&offset=${state.offset}`);
      state.preview = d.dataset;
      state.current = d.dataset.meta;
      if (state.current.kind === 'code' && !state.code) state.code = state.preview.content || '';
      render();
    } catch (err) { toast('读取数据集失败：' + err.message, true); }
  }

  async function uploadFiles(files) {
    if (!files || !files.length) return;
    let ok = 0;
    for (const f of files) {
      try {
        const buf = await f.arrayBuffer();
        const d = await api('/api/data/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(f.name) },
          body: buf,
        });
        state.current = d.dataset; state.preview = d.preview; state.offset = 0;
        state.ops = []; state.analysis = null; state.run = null; state.code = '';
        ok++;
      } catch (err) { toast(`${f.name}：${err.message}`, true); }
    }
    if (ok) toast(`已导入 ${ok} 个文件`);
    await refresh();
  }

  async function pasteContent() {
    const name = $('dlPasteName').value.trim() || guessName($('dlPasteText').value);
    const content = $('dlPasteText').value;
    if (!content.trim()) { toast('请先粘贴内容', true); return; }
    try {
      const d = await api('/api/data/paste', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, content }),
      });
      state.current = d.dataset; state.preview = d.preview; state.offset = 0;
      state.ops = []; state.analysis = null; state.run = null; state.code = '';
      $('dlPasteName').value = ''; $('dlPasteText').value = '';
      toast('已导入粘贴内容');
      await refresh();
    } catch (err) { toast('导入失败：' + err.message, true); }
  }

  function guessName(text) {
    const t = text.trim();
    if (/^\s*(import |from |def |class |#)/m.test(t) && /[=():]/.test(t)) return 'snippet.py';
    if (t.startsWith('[') || t.startsWith('{')) return 'data.json';
    return 'data.csv';
  }

  function render() {
    renderList();
    renderMain();
  }

  function renderList() {
    $('dlCount').textContent = state.datasets.length;
    $('dlList').innerHTML = state.datasets.length ? state.datasets.map((d) => `
      <div class="dl-item ${state.current && state.current.id === d.id ? 'active' : ''}" data-id="${esc(d.id)}">
        <span class="dl-item-ico">${d.kind === 'code' ? '⌘' : '▦'}</span>
        <div class="dl-item-main">
          <div class="dl-item-name" title="${esc(d.name)}">${esc(d.name)}</div>
          <div class="dl-item-meta">${d.kind === 'code' ? `${esc(d.suffix || '代码')} · ${fmtSize(d.size || 0)}` :
            `${d.row_count} 行 × ${(d.columns || []).length} 列${d.derived_from ? ' · 派生' : ''}`}</div>
        </div>
        <button class="dl-item-del" title="删除" data-del="${esc(d.id)}">✕</button>
      </div>`).join('') : '<div class="dl-note">还没有数据集，上传文件或粘贴内容开始。</div>';
    $('dlList').querySelectorAll('.dl-item').forEach((el) => {
      el.onclick = async (e) => {
        if (e.target.dataset.del) {
          e.stopPropagation();
          try { await api('/api/data/datasets/' + encodeURIComponent(e.target.dataset.del), { method: 'DELETE' });
            toast('已删除数据集'); await refresh();
          } catch (err) { toast(err.message, true); }
          return;
        }
        state.current = state.datasets.find((x) => x.id === el.dataset.id) || null;
        state.offset = 0; state.ops = []; state.analysis = null; state.run = null; state.code = '';
        await loadCurrent();
      };
    });
  }

  function tableHtml(columns, rows, maxRows = 200, typeMap = null) {
    if (!columns || !columns.length) return '<div class="dl-note">没有表格数据</div>';
    return `<div class="dl-table-wrap"><table class="dl-table"><thead><tr>${
      columns.map((c) => `<th>${esc(c)}${typeMap?.[c] ? `<span class="dl-type">${esc(typeMap[c])}</span>` : ''}</th>`).join('')}</tr></thead><tbody>${
      (rows || []).slice(0, maxRows).map((r) => `<tr>${
        columns.map((c) => `<td title="${esc(r[c])}">${esc(r[c])}</td>`).join('')}</tr>`).join('')
    }</tbody></table></div>`;
  }

  function renderMain() {
    const m = state.current;
    if (!m) { $('dlContent').innerHTML = '<div class="dl-empty">请选择或上传一个数据集开始处理</div>'; return; }
    const tabs = m.kind === 'code'
      ? [['preview', '代码预览'], ['code', 'Python 运行']]
      : [['preview', '数据预览'], ['clean', '清洗处理'], ['analyze', '数据分析'], ['code', 'Python 代码']];
    if (!tabs.some(([k]) => k === state.tab)) state.tab = 'preview';
    let body = '';
    if (state.tab === 'preview') body = renderPreview();
    else if (state.tab === 'clean') body = renderClean();
    else if (state.tab === 'analyze') body = renderAnalyze();
    else if (state.tab === 'code') body = renderCode();

    $('dlContent').innerHTML = `
      <div class="dl-title-row"><h3>${esc(m.name)}</h3>
        <div class="dl-actions">
          ${m.kind === 'table' ? `<a class="btn" href="/api/data/datasets/${esc(m.id)}/export?format=csv" download>⬇ 导出 CSV</a>
          <a class="btn" href="/api/data/datasets/${esc(m.id)}/export?format=json" download>⬇ 导出 JSON</a>` : ''}
          <button class="btn" id="dlSendChat" type="button">发送到对话</button>
        </div></div>
      <div class="dl-tabs">${tabs.map(([k, label]) =>
        `<button class="dl-tab ${state.tab === k ? 'active' : ''}" data-tab="${k}" type="button">${label}</button>`).join('')}</div>
      ${body}`;
    $('dlContent').querySelectorAll('[data-tab]').forEach((b) => b.onclick = () => {
      state.tab = b.dataset.tab; renderMain();
    });
    $('dlSendChat').onclick = () => sendToChat();
    bindTab();
  }

  function renderPreview() {
    const p = state.preview || {};
    const m = state.current;
    if (m.kind === 'code') {
      const o = m.outline || {};
      return `<div class="dl-badges">
          <div class="dl-badge">类型<b>代码文件</b></div>
          <div class="dl-badge">行数<b>${o.line_count ?? 0}</b></div>
          <div class="dl-badge">语法<b>${o.syntax_ok === false ? '有错误' : o.syntax_ok ? '正常' : '—'}</b></div>
        </div>
        ${o.syntax_error ? `<div class="dl-issue warn">语法检查：${esc(o.syntax_error)}</div>` : ''}
        ${(o.functions || []).length ? `<div class="dl-note">函数：${o.functions.map(esc).join('、')}</div>` : ''}
        ${(o.classes || []).length ? `<div class="dl-note">类：${o.classes.map(esc).join('、')}</div>` : ''}
        <button class="btn primary" id="dlLoadCode" type="button">载入 Python 编辑器运行</button>
        <pre class="dl-out">${esc(p.content || '')}</pre>`;
    }
    const sheets = m.sheets_info || {};
    const sheetBar = Object.keys(sheets).length > 1 ? `<div class="dl-sheets">工作表：${
      Object.keys(sheets).map((s) => `<button class="btn ${s === m.name.split(' · ').pop() ? 'active' : ''}"
        data-sheet="${esc(s)}" type="button">${esc(s)} (${sheets[s].row_count} 行)</button>`).join('')}</div>` : '';
    const types = {};
    (state.analysis?.columns || []).forEach((c) => { types[c.name] = c.type; });
    return `${sheetBar}
      <div class="dl-badges">
        <div class="dl-badge">行数<b>${m.row_count}</b></div>
        <div class="dl-badge">列数<b>${(m.columns || []).length}</b></div>
        <div class="dl-badge">当前显示<b>${(p.rows || []).length}</b></div>
        ${m.truncated ? '<div class="dl-badge">已截断<b>前 20000 行</b></div>' : ''}
      </div>
      ${tableHtml(m.columns || [], p.rows || [], 200, types)}
      <div class="dl-actions" style="margin-top:10px">
        <button class="btn" id="dlPrevPage" type="button" ${state.offset <= 0 ? 'disabled' : ''}>← 上一页</button>
        <span class="dl-note" style="margin:0 6px;align-self:center">${state.offset + 1} - ${state.offset + (p.rows || []).length}</span>
        <button class="btn" id="dlNextPage" type="button" ${p.has_more ? '' : 'disabled'}>下一页 →</button>
      </div>`;
  }

  function renderClean() {
    const m = state.current;
    const cols = m.columns || [];
    const colOpts = cols.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
    const colMulti = `<select multiple size="${Math.min(5, Math.max(2, cols.length))}">${colOpts}</select>`;
    return `<div class="dl-title-row"><div><strong>一键标准清洗</strong>
        <div class="dl-note">自动去首尾空白、删全空行、按全部列去重、数值列中位数填充缺失。</div></div>
        <button class="btn primary" id="dlQuickClean" type="button">✦ 运行标准清洗</button></div>
      <div class="section-title">自定义清洗流水线</div>
      <div class="dl-op-row" id="dlOpBuilder">
        <div class="field"><label>算子</label><select id="dlOpKind">${
          Object.entries(OP_META).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join('')}</select></div>
        <div id="dlOpFields" style="display:contents"></div>
        <button class="btn" id="dlAddOp" type="button">＋ 添加</button>
      </div>
      <div class="dl-op-list">${state.ops.length ? state.ops.map((op, i) =>
        `<div class="dl-op-line"><span>${i + 1}. ${esc(OP_META[op.op]?.label || op.op)} ${esc(describeOp(op))}</span>
          <button class="dl-item-del" data-rmop="${i}" type="button">✕</button></div>`).join('')
        : '<div class="dl-note">尚未添加算子。所有操作都会生成新的派生数据集，不修改原始上传文件。</div>'}</div>
      <button class="btn primary" id="dlApplyOps" type="button" ${state.ops.length ? '' : 'disabled'}>应用算子并生成数据集</button>
      ${(m.transform_log || []).length ? `<div class="section-title">本数据集的清洗记录</div>
        ${m.transform_log.map((l) => `<div class="dl-note">· ${esc(l)}</div>`).join('')}` : ''}`;
  }

  function describeOp(op) {
    const bits = [];
    for (const k of ['column', 'columns', 'mode', 'value', 'type', 'condition', 'desc', 'n', 'mapping', 'factor']) {
      if (op[k] !== undefined && op[k] !== '' && op[k] !== false) bits.push(`${k}=${Array.isArray(op[k]) ? op[k].join('/') : op[k]}`);
    }
    return bits.length ? `(${bits.join(', ')})` : '';
  }

  function renderOpFields() {
    const kind = $('dlOpKind')?.value || 'trim';
    const cols = state.current?.columns || [];
    const html = (OP_META[kind]?.fields || []).map(([key, label, kindField]) => {
      let input = '';
      if (kindField === 'col') input = `<select name="${key}">${cols.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('')}</select>`;
      else if (kindField === 'cols_multi') input = `<select name="${key}" multiple size="${Math.min(4, Math.max(2, cols.length))}">${cols.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('')}</select>`;
      else if (kindField === 'fill_mode') input = `<select name="${key}"><option value="median">中位数</option><option value="mean">均值</option><option value="mode">众数</option><option value="forward">前向填充</option><option value="constant">固定值</option></select>`;
      else if (kindField === 'condition') input = `<select name="${key}"><option value="eq">等于</option><option value="ne">不等于</option><option value="contains">包含</option><option value="startswith">开头是</option><option value="gt">大于</option><option value="gte">大于等于</option><option value="lt">小于</option><option value="lte">小于等于</option><option value="empty">为空</option><option value="not_empty">非空</option></select>`;
      else if (kindField === 'cast_type') input = `<select name="${key}"><option value="number">数值</option><option value="integer">整数</option><option value="string">文本</option><option value="boolean">布尔</option></select>`;
      else if (kindField === 'norm_mode') input = `<select name="${key}"><option value="minmax">Min-Max (0~1)</option><option value="zscore">Z-Score</option></select>`;
      else if (kindField === 'bool') input = `<select name="${key}"><option value="false">升序</option><option value="true">降序</option></select>`;
      else input = `<input name="${key}" placeholder="${esc(label)}">`;
      return `<div class="field"><label>${esc(label)}</label>${input}</div>`;
    }).join('');
    if (html) $('dlOpFields').innerHTML = html;
  }

  function collectOp() {
    const op = { op: $('dlOpKind').value };
    const fields = $('dlOpFields');
    fields.querySelectorAll('[name]').forEach((el) => {
      const key = el.name;
      if (el.multiple) {
        const vals = Array.from(el.selectedOptions).map((o) => o.value);
        if (vals.length) op[key] = vals;
      } else if (el.value !== '') {
        op[key] = key === 'desc' ? el.value === 'true' : el.value;
      }
    });
    if (op.op === 'rename' && op.mapping) {
      op.mapping = Object.fromEntries(String(op.mapping).split(',').map((x) => x.split('='))
        .filter((p) => p.length === 2 && p[0].trim()).map((p) => [p[0].trim(), p[1].trim()]));
      delete op.mapping[''];
    }
    return op;
  }

  function barChart(title, bins) {
    const max = Math.max(1, ...bins.map((b) => b.count || 0));
    const w = 300, h = Math.max(110, 28 + bins.length * 20);
    const bars = bins.map((b, i) => {
      const y = 22 + i * 20;
      const bw = Math.round((b.count || 0) / max * 175);
      return `<text x="0" y="${y + 11}" font-size="10" fill="var(--muted)">${esc(String(b.label).slice(0, 14))}</text>
        <rect x="112" y="${y}" width="${bw}" height="13" rx="3" fill="var(--accent)"/>
        <text x="${120 + bw}" y="${y + 11}" font-size="10" fill="var(--fg-soft)">${b.count}</text>`;
    }).join('');
    return `<div class="dl-chart"><div class="dl-chart-title">${esc(title)}</div>
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img" aria-label="${esc(title)}">${bars}</svg></div>`;
  }

  function renderAnalyze() {
    const a = state.analysis;
    const o = state.analyzeOpts;
    const numCols = a?.group_options?.numeric_columns || [];
    const cols = a?.group_options?.columns || state.current?.columns || [];
    const opts = (list, selected) => `<option value="">— 无 —</option>` +
      list.map((c) => `<option value="${esc(c)}" ${c === selected ? 'selected' : ''}>${esc(c)}</option>`).join('');
    const controls = `<div class="dl-op-row">
        <div class="field"><label>分组列</label><select id="anGroup">${opts(cols, o.group_by)}</select></div>
        <div class="field"><label>聚合</label><select id="anAgg">${['count', 'sum', 'mean', 'median', 'min', 'max']
          .map((x) => `<option value="${x}" ${x === o.agg ? 'selected' : ''}>${x}</option>`).join('')}</select></div>
        <div class="field"><label>数值列</label><select id="anValue">${opts(numCols, o.value_col)}</select></div>
        <div class="field"><label>分布列</label><select id="anHist">${opts(cols, o.hist_col)}</select></div>
        <button class="btn primary" id="anRun" type="button">重新分析</button>
      </div>`;
    if (!a) return `${controls}<div class="dl-note">点击「重新分析」生成统计摘要与图表。</div>`;
    const ov = a.overview;
    const charts = [];
    if (a.histogram?.bins?.length) charts.push(barChart(`分布：${a.histogram.column}`, a.histogram.bins));
    const firstCat = (a.columns || []).find((c) => c.type === 'string' && c.top_values?.length);
    if (firstCat) charts.push(barChart(`类别频次：${firstCat.name}`, firstCat.top_values.map((x) => ({ label: x.value, count: x.count }))));
    return `${controls}
      <div class="dl-badges">
        <div class="dl-badge">行数<b>${ov.rows}</b></div>
        <div class="dl-badge">列数<b>${ov.columns}</b></div>
        <div class="dl-badge">缺失单元格<b>${ov.missing_cells} (${ov.missing_pct}%)</b></div>
        <div class="dl-badge">重复行<b>${ov.duplicate_rows}</b></div>
        <div class="dl-badge">数值列<b>${ov.numeric_columns}</b></div>
      </div>
      <div class="section-title">自动洞察</div>
      ${(a.insights || []).map((s) => `<div class="dl-insight">${esc(s)}</div>`).join('')}
      ${(a.quality_issues || []).length ? `<div class="section-title">数据质量提示</div>
        ${a.quality_issues.map((x) => `<div class="dl-issue ${x.level === 'warn' ? 'warn' : ''}">${esc(x.text)}</div>`).join('')}` : ''}
      ${charts.length ? `<div class="section-title">可视化</div><div class="dl-charts">${charts.join('')}</div>` : ''}
      <div class="section-title">列统计</div>
      ${tableHtml(['列名', '类型', '非空', '缺失%', '唯一值', '均值', '中位数', '最小', '最大', '异常值'],
        (a.columns || []).map((c) => ({ '列名': c.name, '类型': c.type, '非空': c.non_null,
          '缺失%': c.missing_pct, '唯一值': c.unique, '均值': c.mean ?? '—', '中位数': c.median ?? '—',
          '最小': c.min ?? '—', '最大': c.max ?? '—', '异常值': c.outliers ?? '—' })))}
      ${a.grouped ? `<div class="section-title">分组聚合：${esc(a.grouped.by)}</div>
        ${tableHtml(a.grouped.columns, a.grouped.rows)}` : ''}
      ${(a.correlations || []).length ? `<div class="section-title">强相关列对 (Pearson r)</div>
        ${tableHtml(['列 A', '列 B', '相关系数 r'], a.correlations.slice(0, 10).map((c) =>
          ({ '列 A': c.a, '列 B': c.b, '相关系数 r': c.r })))}` : ''}`;
  }

  function renderCode() {
    const caps = state.caps || {};
    return `${caps.code_execution ? '' : '<div class="dl-issue warn">当前为公开部署，代码执行默认关闭；如需开启请设置 SOJOURNER_DATA_CODE=1。清洗与统计分析仍可正常使用。</div>'}
      <div class="dl-op-row">
        <div class="field"><label>示例模板</label><select id="dlTpl">${
          Object.entries(TEMPLATES).map(([k, v]) => `<option value="${k}">${({
            summary: '描述性统计', group: '分组聚合', outliers: '异常值检测',
            corr: '相关性矩阵', clean: '自定义清洗', custom: '空白模板',
          })[k]}</option>`).join('')}</select></div>
        <button class="btn" id="dlLoadPy" type="button">⬆ 上传 .py 文件</button>
        <button class="btn primary" id="dlRunCode" type="button" ${caps.code_execution ? '' : 'disabled'}>▶ 运行代码</button>
      </div>
      <div class="dl-note">可用变量：<code>df</code>（自动推断数值列）、<code>rows</code>、<code>columns</code>、
        <code>pd</code>/<code>np</code>/<code>math</code>/<code>statistics</code>/<code>re</code>/<code>csv</code>/<code>json</code>；
        将结果赋值给 <code>result</code> 可显示为表格。允许导入的模块受限，执行超时 ${caps.code_timeout || 10} 秒。</div>
      <textarea class="dl-code" id="dlCode">${esc(state.code)}</textarea>
      ${state.run ? `<div class="section-title">运行结果（${state.run.duration_ms} ms）</div>
        ${state.run.stdout ? `<pre class="dl-out">${esc(state.run.stdout)}</pre>` : ''}
        ${state.run.error ? `<pre class="dl-out err">${esc(state.run.error)}</pre>` : ''}
        ${state.run.table ? `<div class="dl-title-row"><strong>result 表格</strong>
          <button class="btn" id="dlDownloadResult" type="button">⬇ 下载结果 CSV</button></div>
          ${tableHtml(state.run.table.columns, state.run.table.rows, 200)}` : ''}` : ''}`;
  }

  function bindTab() {
    const m = state.current;
    if (state.tab === 'preview') {
      if (m.kind === 'code' && $('dlLoadCode')) {
        $('dlLoadCode').onclick = () => { state.code = state.preview.content || ''; state.tab = 'code'; renderMain(); };
      }
      const sheets = m.sheets_info || {};
      $('dlContent').querySelectorAll('[data-sheet]').forEach((b) => b.onclick = async () => {
        try {
          const d = await api(`/api/data/datasets/${encodeURIComponent(m.id)}/sheet`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sheet: b.dataset.sheet }),
          });
          state.current = d.dataset; state.preview = d.preview; state.offset = 0; state.analysis = null;
          toast('已选择工作表'); await refresh();
        } catch (err) { toast(err.message, true); }
      });
      if ($('dlPrevPage')) $('dlPrevPage').onclick = () => { state.offset = Math.max(0, state.offset - state.limit); loadCurrent(); };
      if ($('dlNextPage')) $('dlNextPage').onclick = () => { if (state.preview?.has_more) { state.offset += state.limit; loadCurrent(); } };
    } else if (state.tab === 'clean') {
      renderOpFields();
      $('dlOpKind').onchange = renderOpFields;
      $('dlAddOp').onclick = () => {
        const op = collectOp();
        if (op.op === 'fill_missing' && op.mode !== 'constant' && op.mode !== 'forward') delete op.value;
        state.ops.push(op); renderMain();
      };
      $('dlContent').querySelectorAll('[data-rmop]').forEach((b) => b.onclick = () => {
        state.ops.splice(Number(b.dataset.rmop), 1); renderMain();
      });
      const apply = async (body) => {
        try {
          const d = await api(`/api/data/datasets/${encodeURIComponent(m.id)}/transform`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
          });
          state.current = d.dataset; state.preview = d.preview; state.ops = []; state.offset = 0;
          state.analysis = null; state.run = null;
          toast('已生成清洗数据集：' + d.log.length + ' 步');
          await refresh();
        } catch (err) { toast('清洗失败：' + err.message, true); }
      };
      $('dlQuickClean').onclick = () => apply({ preset: 'standard_clean' });
      $('dlApplyOps').onclick = () => apply({ ops: state.ops });
    } else if (state.tab === 'analyze') {
      const runAnalyze = async () => {
        try {
          const o = state.analyzeOpts = {
            group_by: $('anGroup')?.value || '', agg: $('anAgg')?.value || 'count',
            value_col: $('anValue')?.value || '', hist_col: $('anHist')?.value || '', bins: 8,
          };
          const q = new URLSearchParams(o).toString();
          const d = await api(`/api/data/datasets/${encodeURIComponent(m.id)}/analyze?${q}`);
          state.analysis = d.analysis; renderMain();
        } catch (err) { toast('分析失败：' + err.message, true); }
      };
      $('anRun').onclick = runAnalyze;
      if (!state.analysis) runAnalyze();
    } else if (state.tab === 'code') {
      $('dlCode').oninput = (e) => { state.code = e.target.value; };
      if ($('dlTpl')) $('dlTpl').onchange = (e) => {
        state.code = TEMPLATES[e.target.value] || ''; $('dlCode').value = state.code;
      };
      if ($('dlLoadPy')) $('dlLoadPy').onclick = () => {
        const inp = document.createElement('input'); inp.type = 'file'; inp.accept = '.py,.txt';
        inp.onchange = async () => {
          const f = inp.files?.[0]; if (!f) return;
          state.code = await f.text(); $('dlCode').value = state.code;
          toast('已载入 ' + f.name);
        };
        inp.click();
      };
      if ($('dlRunCode')) $('dlRunCode').onclick = async () => {
        try {
          state.code = $('dlCode').value;
          const d = await api('/api/data/run', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ code: state.code, dataset_id: m.id }),
          });
          state.run = d.run; renderMain();
          if (d.run.error) toast('代码出错：' + d.run.error, true);
        } catch (err) { toast('运行失败：' + err.message, true); }
      };
      if ($('dlDownloadResult') && state.run?.table) {
        $('dlDownloadResult').onclick = () => {
          const t = state.run.table;
          const lines = [t.columns.join(',')].concat(t.rows.map((r) => t.columns.map((c) =>
            `"${String(r[c] ?? '').replace(/"/g, '""')}"`).join(',')));
          const a = document.createElement('a');
          a.href = URL.createObjectURL(new Blob(['\ufeff' + lines.join('\n')], { type: 'text/csv;charset=utf-8' }));
          a.download = 'sojourner-analysis-result.csv'; a.click();
        };
      }
    }
  }

  function sendToChat() {
    const m = state.current;
    if (!m) return;
    const summary = m.kind === 'code'
      ? `请帮我分析下面这段 Python 代码，指出问题并给出改进建议：\n\n\`\`\`python\n${(state.preview?.content || '').slice(0, 4000)}\n\`\`\``
      : `请基于以下本地数据集（${m.name}，${m.row_count} 行 × ${(m.columns || []).length} 列，列名：${(m.columns || []).join('、')}）给出数据清洗与分析建议。${
          state.analysis?.insights?.length ? '\n\n已生成的统计摘要：\n' + state.analysis.insights.join('\n') : ''}`;
    const input = document.getElementById('input');
    if (!input) { toast('聊天输入框不可用', true); return; }
    input.value = summary;
    input.focus();
    close();
    toast('分析摘要已发送到对话输入框');
  }

  window.SojournerDataLab = { open, close };
})();
