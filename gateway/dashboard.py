"""Zero-dependency, offline single-page HTML monitoring dashboard served at GET /dashboard."""

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Video Factory — 16-Card Monitor</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --blue: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px 20px 32px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  input, select, button {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
  }
  button { cursor: pointer; }
  button:hover { border-color: var(--blue); }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
  }
  .kpi .label { color: var(--muted); font-size: 11px; margin-bottom: 4px; }
  .kpi .value { font-size: 20px; font-weight: 700; }
  .section {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 14px;
  }
  .section h2 {
    margin: 0 0 10px;
    font-size: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .gpu-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
    gap: 8px;
  }
  .gpu-card {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    background: #0b1220;
  }
  .gpu-card.online { border-left: 4px solid var(--green); }
  .gpu-card.busy { border-left: 4px solid var(--amber); }
  .gpu-card.offline { border-left: 4px solid var(--red); opacity: 0.78; }
  .gpu-top { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px; }
  .badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 600;
  }
  .b-online { background: rgba(34,197,94,0.18); color: #86efac; }
  .b-busy { background: rgba(245,158,11,0.2); color: #fcd34d; }
  .b-offline, .b-failed { background: rgba(239,68,68,0.2); color: #fca5a5; }
  .b-succeeded { background: rgba(34,197,94,0.18); color: #86efac; }
  .b-canceled, .b-queued { background: rgba(148,163,184,0.2); color: #cbd5e1; }
  .b-cache { background: rgba(56,189,248,0.2); color: #7dd3fc; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid #263244;
    vertical-align: top;
  }
  th { color: var(--muted); font-weight: 600; font-size: 11px; }
  .bar-bg { height: 6px; background: #0b1220; border-radius: 4px; overflow: hidden; margin-top: 4px; }
  .bar-fill { height: 100%; background: var(--blue); }
  .alert {
    display: none;
    background: rgba(239,68,68,0.16);
    border: 1px solid var(--red);
    color: #fecaca;
    padding: 8px 12px;
    border-radius: 6px;
    margin-bottom: 12px;
  }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 900px) { .row2 { grid-template-columns: 1fr; } }
  .muted { color: var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <h1>🎬 Video Factory — 16卡真武810E 监控面板</h1>
    <div class="muted" id="subtitle">等待数据加载…</div>
  </div>
  <div class="controls">
    <input type="password" id="tokenInput" placeholder="可选 Bearer Token" size="18" />
    <button id="saveTokenBtn">应用Token</button>
    <select id="windowSel">
      <option value="1">近 1 小时</option>
      <option value="6">近 6 小时</option>
      <option value="24" selected>近 24 小时</option>
      <option value="168">近 7 天</option>
    </select>
    <label class="muted"><input type="checkbox" id="autoRefresh" checked /> 3s自动刷新</label>
    <button id="refreshBtn">立即刷新</button>
    <a href="/v1/metrics/prometheus" target="_blank" style="color:#7dd3fc;font-size:12px;">Prometheus纯文本</a>
  </div>
</header>

<div id="alertBox" class="alert"></div>

<div class="kpis">
  <div class="kpi"><div class="label">集群模式</div><div class="value" id="kpiProfile">-</div></div>
  <div class="kpi"><div class="label">在线 / 忙碌 / 离线</div><div class="value" id="kpiGpus">-</div></div>
  <div class="kpi"><div class="label">总排队任务</div><div class="value" id="kpiQueued">-</div></div>
  <div class="kpi"><div class="label">活跃项目数</div><div class="value" id="kpiProjects">-</div></div>
  <div class="kpi"><div class="label">窗口任务记录</div><div class="value" id="kpiRecords">-</div></div>
  <div class="kpi"><div class="label">磁盘剩余 (GB)</div><div class="value" id="kpiDisk">-</div></div>
</div>

<div class="section">
  <h2>16 卡实时状态矩阵 <span class="muted" id="gpuTs"></span></h2>
  <div class="gpu-grid" id="gpuGrid"></div>
</div>

<div class="row2">
  <div class="section">
    <h2>资源池队列水位（P0 / P1 / P2）</h2>
    <table>
      <thead><tr><th>资源池</th><th>总排队</th><th>P0</th><th>P1</th><th>P2</th><th>在线/总卡</th></tr></thead>
      <tbody id="poolBody"></tbody>
    </table>
  </div>
  <div class="section">
    <h2>多项目公平轮询与占比</h2>
    <table>
      <thead><tr><th>项目 ID</th><th>排队</th><th>运行卡</th><th>占比</th><th>完成率</th><th>成/败/取</th></tr></thead>
      <tbody id="projectBody"></tbody>
    </table>
  </div>
</div>

<div class="section">
  <h2>按模型性能统计（基于服务端 audit/tasks.jsonl）</h2>
  <table>
    <thead>
      <tr>
        <th>模型 / 池</th><th>任务数</th><th>成功率</th><th>缓存命中率</th>
        <th>排队均值/P95(s)</th><th>推理均值/P95(s)</th><th>显存均值/峰值(GB)</th><th>最近报错</th>
      </tr>
    </thead>
    <tbody id="modelBody"></tbody>
  </table>
</div>

<div class="section">
  <h2>最近 30 条任务流水（含 owner 与来源 IP）</h2>
  <table>
    <thead>
      <tr><th>时间</th><th>状态</th><th>项目</th><th>模型</th><th>GPU</th><th>排队/推理(s)</th><th>显存(GB)</th><th>提交人 / IP</th><th>Task ID</th></tr>
    </thead>
    <tbody id="recentBody"></tbody>
  </table>
</div>

<script>
const tokenInput = document.getElementById("tokenInput");
const saveTokenBtn = document.getElementById("saveTokenBtn");
const windowSel = document.getElementById("windowSel");
const autoRefresh = document.getElementById("autoRefresh");
const refreshBtn = document.getElementById("refreshBtn");
const alertBox = document.getElementById("alertBox");

tokenInput.value = sessionStorage.getItem("vf_token") || "";
saveTokenBtn.onclick = () => {
  sessionStorage.setItem("vf_token", tokenInput.value.trim());
  loadAll();
};
windowSel.onchange = loadAll;
refreshBtn.onclick = loadAll;

function headers() {
  const tok = sessionStorage.getItem("vf_token") || "";
  return tok ? { "Authorization": "Bearer " + tok } : {};
}
function fmt(v, digits = 2) {
  return (v === null || v === undefined || Number.isNaN(Number(v))) ? "-" : Number(v).toFixed(digits);
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function showError(msg) {
  alertBox.style.display = "block";
  alertBox.textContent = msg;
}
function clearError() {
  alertBox.style.display = "none";
  alertBox.textContent = "";
}

async function fetchJson(url) {
  const r = await fetch(url, { headers: headers() });
  if (!r.ok) throw new Error(url + " -> HTTP " + r.status);
  return r.json();
}

async function loadAll() {
  try {
    const win = windowSel.value;
    const [sys, projs, metrics] = await Promise.all([
      fetchJson("/v1/system/status"),
      fetchJson("/v1/projects"),
      fetchJson("/v1/metrics/models?window_hours=" + encodeURIComponent(win)),
    ]);
    clearError();

    const totalQueued = sys.pools.reduce((acc, p) => acc + (p.total_queued || 0), 0);
    document.getElementById("subtitle").textContent =
      `profile=${sys.profile} · auth=${sys.auth_enabled ? "enabled" : "off"} · 更新于 ${new Date(sys.timestamp * 1000).toLocaleTimeString()}`;
    document.getElementById("kpiProfile").textContent = sys.profile;
    document.getElementById("kpiGpus").textContent = `${sys.online_gpus} / ${sys.busy_gpus} / ${sys.offline_gpus}`;
    document.getElementById("kpiQueued").textContent = totalQueued;
    document.getElementById("kpiProjects").textContent = projs.projects.length;
    document.getElementById("kpiRecords").textContent = metrics.total_records;
    document.getElementById("kpiDisk").textContent = fmt(sys.disk_free_gb, 1);

    const alerts = [];
    if (sys.disk_free_gb < 100) alerts.push(`磁盘剩余偏低: ${fmt(sys.disk_free_gb, 1)} GB`);
    if (sys.offline_gpus === sys.total_gpus) alerts.push("当前所有 GPU 心跳离线（尚未启动 Worker）");
    if (alerts.length) showError(alerts.join(" | "));

    // GPU matrix
    document.getElementById("gpuGrid").innerHTML = sys.gpus.map(g => `
      <div class="gpu-card ${esc(g.status)}">
        <div class="gpu-top">
          <span>Card ${g.gpu_id}</span>
          <span class="badge b-${esc(g.status)}">${esc(g.status)}</span>
        </div>
        <div class="mono">${esc(g.pool)} · ${esc(g.model_id || g.expected_model_id)}</div>
        <div class="mono">显存: ${fmt(g.vram_used_gb,1)} / ${fmt(g.vram_total_gb,0)} GB (peak ${fmt(g.peak_vram_gb,1)})</div>
        <div class="mono">任务: ${esc(g.current_task_id || "-")} ${g.current_project_id ? "(" + esc(g.current_project_id) + ")" : ""}</div>
        <div class="mono">成/败: ${g.completed_tasks}/${g.failed_tasks} · 心跳: ${g.heartbeat_age_sec !== null ? g.heartbeat_age_sec + "s" : "-"}</div>
      </div>
    `).join("");

    // Pools
    document.getElementById("poolBody").innerHTML = sys.pools.map(p => `
      <tr>
        <td><b>${esc(p.pool)}</b></td>
        <td>${p.total_queued}</td>
        <td>${p.by_priority.P0 || 0}</td>
        <td>${p.by_priority.P1 || 0}</td>
        <td>${p.by_priority.P2 || 0}</td>
        <td>${p.online_gpus} / ${p.total_gpus}</td>
      </tr>
    `).join("");

    // Projects
    document.getElementById("projectBody").innerHTML = projs.projects.length
      ? projs.projects.map(p => `
        <tr>
          <td class="mono">${esc(p.project_id)}</td>
          <td>${p.queued_tasks}</td>
          <td>${p.occupied_gpus}</td>
          <td style="min-width:80px;">${fmt(p.gpu_share_pct,1)}%<div class="bar-bg"><div class="bar-fill" style="width:${Math.min(p.gpu_share_pct,100)}%"></div></div></td>
          <td>${fmt(p.completion_rate,1)}%</td>
          <td class="mono">${p.succeeded}/${p.failed}/${p.canceled}</td>
        </tr>
      `).join("")
      : `<tr><td colspan="6" class="muted">暂无活跃项目</td></tr>`;

    // Model metrics
    document.getElementById("modelBody").innerHTML = metrics.by_model.length
      ? metrics.by_model.map(m => `
        <tr>
          <td><b>${esc(m.model_id)}</b><div class="mono">${esc(m.pool)}</div></td>
          <td>${m.task_count} <span class="muted">(${m.succeeded}/${m.failed}/${m.canceled})</span></td>
          <td>${fmt(m.success_rate,1)}%</td>
          <td>${fmt(m.cache_hit_rate,1)}% <span class="muted">(${m.cache_hit_count})</span></td>
          <td class="mono">${fmt(m.queue_wait_sec_avg,2)} / ${fmt(m.queue_wait_sec_p95,2)}</td>
          <td class="mono">${fmt(m.infer_sec_avg,2)} / ${fmt(m.infer_sec_p95,2)}</td>
          <td class="mono">${fmt(m.peak_vram_gb_avg,2)} / ${fmt(m.peak_vram_gb_max,2)}</td>
          <td class="mono">${m.recent_errors.length ? esc(m.recent_errors[0]).slice(0, 60) : "-"}</td>
        </tr>
      `).join("")
      : `<tr><td colspan="8" class="muted">时间窗口内暂无任务流水</td></tr>`;

    // Recent tasks
    document.getElementById("recentBody").innerHTML = metrics.recent_tasks.length
      ? metrics.recent_tasks.map(t => `
        <tr>
          <td class="mono">${new Date((t.ts || 0) * 1000).toLocaleTimeString()}</td>
          <td><span class="badge b-${esc(t.status)}">${esc(t.status)}</span> ${t.cache_hit ? '<span class="badge b-cache">CACHE</span>' : ""}</td>
          <td class="mono">${esc(t.project_id)}</td>
          <td class="mono">${esc(t.model_id)}</td>
          <td class="mono">${t.gpu_id !== null && t.gpu_id !== undefined ? t.gpu_id : "-"}</td>
          <td class="mono">${fmt(t.queue_wait_sec,2)} / ${fmt(t.infer_sec,2)}</td>
          <td class="mono">${fmt(t.peak_vram_gb,2)}</td>
          <td class="mono">${esc(t.owner || "-")} / ${esc(t.source_ip || "-")}</td>
          <td class="mono">${esc(t.task_id)}</td>
        </tr>
      `).join("")
      : `<tr><td colspan="9" class="muted">暂无记录</td></tr>`;
  } catch (err) {
    showError("拉取监控数据失败: " + err.message + "（如已开启鉴权，请在右上角填入 Bearer Token）");
  }
}

loadAll();
setInterval(() => {
  if (autoRefresh.checked) loadAll();
}, 3000);
</script>
</body>
</html>
"""
