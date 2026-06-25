/* ═══════════════════════════════════════════════════════════════
   MoLego — Frontend Application
   ═══════════════════════════════════════════════════════════════ */

let platformInfo = null;
let ws = null;
let logLines = [];
let wsReconnectDelay = 2000;

const API = window.location.origin;

// ─────────────────────────────────────
// Particle Background
// ─────────────────────────────────────
function initParticles() {
  const canvas = document.getElementById('particle-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let particles = [];
  let animId;

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);

  class Particle {
    constructor() { this.reset(); }
    reset() {
      this.x = Math.random() * canvas.width;
      this.y = Math.random() * canvas.height;
      this.vx = (Math.random() - 0.5) * 0.3;
      this.vy = (Math.random() - 0.5) * 0.3;
      this.r = Math.random() * 1.5 + 0.5;
      this.alpha = Math.random() * 0.3 + 0.1;
    }
    update() {
      this.x += this.vx;
      this.y += this.vy;
      if (this.x < 0 || this.x > canvas.width) this.vx *= -1;
      if (this.y < 0 || this.y > canvas.height) this.vy *= -1;
    }
    draw() {
      ctx.beginPath();
      ctx.arc(this.x, this.y, this.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(0, 212, 170, ${this.alpha})`;
      ctx.fill();
    }
  }

  const count = Math.min(80, Math.floor((canvas.width * canvas.height) / 15000));
  for (let i = 0; i < count; i++) particles.push(new Particle());

  function drawLines() {
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 150) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.strokeStyle = `rgba(0, 212, 170, ${0.06 * (1 - dist / 150)})`;
          ctx.lineWidth = 0.5;
          ctx.stroke();
        }
      }
    }
  }

  function animate() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles.forEach(p => { p.update(); p.draw(); });
    drawLines();
    animId = requestAnimationFrame(animate);
  }
  animate();
}

// ─────────────────────────────────────
// Toast Notifications
// ─────────────────────────────────────
function showToast(message, type = 'info', duration = 4000) {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.classList.add('toast-exit');
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

// ─────────────────────────────────────
// API Helpers
// ─────────────────────────────────────
async function fetchJSON(path) {
  const res = await fetch(API + path);
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const d = data && data.detail;
    const msg = typeof d === 'string' ? d : (d && JSON.stringify(d));
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return data;
}

async function postJSON(path, body) {
  const res = await fetch(API + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// ─────────────────────────────────────
// Tab Navigation
// ─────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab').forEach(t => {
    t.classList.remove('active');
    t.setAttribute('aria-selected', 'false');
  });
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  const tabBtn = document.querySelector(`.tab[data-tab="${name}"]`);
  const panel = document.getElementById('tab-' + name);
  if (tabBtn) { tabBtn.classList.add('active'); tabBtn.setAttribute('aria-selected', 'true'); }
  if (panel) panel.classList.add('active');
}

document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => switchTab(tab.dataset.tab));
});

// ─────────────────────────────────────
// Launch Warnings
// ─────────────────────────────────────
function setLaunchWarnings(visible) {
  const tw = document.getElementById('train-warning');
  const iw = document.getElementById('infer-warning');
  if (tw) tw.style.display = visible ? 'block' : 'none';
  if (iw) iw.style.display = visible ? 'block' : 'none';
}

// ─────────────────────────────────────
// Status Loading
// ─────────────────────────────────────
async function loadStatus() {
  try {
    platformInfo = await fetchJSON('/api/status');
    const badge = document.getElementById('platform-badge');
    if (platformInfo.is_linux) {
      badge.textContent = 'Linux';
      badge.className = 'badge badge-green';
      setLaunchWarnings(false);
      const bt = document.getElementById('btn-train');
      const bi = document.getElementById('btn-infer');
      if (bt) bt.disabled = false;
      if (bi) bi.disabled = false;
    } else {
      badge.textContent = platformInfo.platform;
      badge.className = 'badge badge-orange';
      setLaunchWarnings(true);
      const bt = document.getElementById('btn-train');
      const bi = document.getElementById('btn-infer');
      if (bt) bt.disabled = true;
      if (bi) bi.disabled = true;
    }

    const gb = document.getElementById('gpu-badge');
    if (platformInfo.gpu.available) {
      const g = platformInfo.gpu.gpus[0];
      gb.textContent = `GPU: ${platformInfo.gpu.count}x ${g.name} (${g.memory_free_mb}MB free)`;
      gb.className = 'badge badge-green';
    } else {
      gb.textContent = 'GPU: Not detected';
      gb.className = 'badge badge-red';
    }
  } catch (e) {
    console.error('Status load failed:', e);
  }
}

// ─────────────────────────────────────
// Project Info
// ─────────────────────────────────────
async function loadProject() {
  try {
    const proj = await fetchJSON('/api/project');
    const ck = document.getElementById('ckpt-count');
    if (ck) ck.textContent = proj.checkpoints.length;

    const dataDiv = document.getElementById('data-info');
    if (!dataDiv) return;
    let html = '';
    for (const [name, info] of Object.entries(proj.data_dirs)) {
      if (info.exists) {
        html += `<div style="margin-bottom:8px;font-size:13px"><b>${name}</b>: ${info.file_count} files, ${info.total_size_mb} MB</div>`;
      } else {
        html += `<div style="margin-bottom:8px;font-size:13px"><b>${name}</b>: <span style="color:var(--red)">Not found</span></div>`;
      }
    }
    if (proj.checkpoints.length > 0) {
      html += '<div style="margin-top:12px;font-size:13px"><b>Checkpoints:</b></div>';
      for (const ckpt of proj.checkpoints) {
        html += `<div style="font-size:12px;color:var(--text3);font-family:var(--mono)">${ckpt.name} (${ckpt.size_mb} MB)</div>`;
      }
    }
    dataDiv.innerHTML = html || 'No data directories detected';
  } catch (e) {
    console.error('Project load failed:', e);
  }
}

// ─────────────────────────────────────
// Architecture
// ─────────────────────────────────────
async function loadArchitecture() {
  try {
    const arch = await fetchJSON('/api/architecture');
    const view = document.getElementById('arch-view');
    const stagesEl = document.getElementById('arch-stages');
    if (arch.training_stages && stagesEl) {
      let sh = '<div class="arch-stages-row">';
      for (const s of arch.training_stages) {
        sh += `<div class="arch-stage-chip"><b>Stage ${s.stage}</b> ${escapeHtml(s.name)}<br>epochs=${s.epochs}, lr=${s.lr}</div>`;
      }
      sh += '</div>';
      stagesEl.innerHTML = sh;
    } else if (stagesEl) {
      stagesEl.innerHTML = '';
    }
    let html = '';
    for (const layer of arch.layers) {
      html += `<div class="arch-layer">`;
      html += `<div class="arch-layer-title">▸ ${escapeHtml(layer.name)}</div>`;
      for (const mod of layer.modules) {
        html += `<div class="arch-module">
          <span class="arch-module-name">${escapeHtml(mod.name)}</span>
          <span class="arch-module-right">
            <span class="arch-module-params">${escapeHtml(mod.params)}</span>
            <span class="arch-status ok">✓ ${escapeHtml(mod.status)}</span>
          </span>
        </div>`;
      }
      html += `</div>`;
    }
    view.innerHTML = html;
  } catch (e) {
    const view = document.getElementById('arch-view');
    if (view) view.innerHTML = '<div class="info-box" style="border-left-color:var(--red)">Failed to load architecture</div>';
  }
}

// ─────────────────────────────────────
// Config
// ─────────────────────────────────────
async function loadConfig() {
  try {
    const cfg = await fetchJSON('/api/config');
    if (cfg.model) document.getElementById('config-model').textContent = JSON.stringify(cfg.model, null, 2);
    if (cfg.training) document.getElementById('config-training').textContent = JSON.stringify(cfg.training, null, 2);
    if (cfg.data) document.getElementById('config-data').textContent = JSON.stringify(cfg.data, null, 2);

    const sys = await fetchJSON('/api/status');
    document.getElementById('config-system').textContent = JSON.stringify(sys, null, 2);
  } catch (e) {
    console.error('Config load failed:', e);
  }
}

// ─────────────────────────────────────
// Task Management
// ─────────────────────────────────────
function buildTaskRowHtml(t) {
  const color = t.status === 'running' ? 'var(--green)' :
                t.status === 'completed' ? 'var(--accent)' :
                t.status === 'failed' ? 'var(--red)' : 'var(--text3)';
  const safeId = String(t.task_id).replace(/\\/g, '\\\\').replace(/'/g, "\\'");
  return `<div style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:var(--bg3);border:1px solid var(--border);border-radius:var(--radius);font-size:13px;gap:8px;flex-wrap:wrap">
    <div>
      <span style="color:${color};font-weight:600;font-family:var(--mono);font-size:12px">● ${t.status}</span>
      <span style="margin-left:10px">${t.task_type} — ${escapeHtml(t.task_id)}</span>
      ${t.pid ? `<span style="margin-left:10px;font-size:11px;color:var(--text3);font-family:var(--mono)">PID: ${t.pid}</span>` : ''}
    </div>
    <div style="display:flex;gap:6px">
      <button type="button" class="btn btn-outline" style="padding:4px 10px;font-size:11px" onclick="viewTaskLogs('${safeId}')">Logs</button>
      ${t.status === 'running' ? `<button type="button" class="btn btn-danger" style="padding:4px 10px;font-size:11px" onclick="stopTask('${safeId}')">Stop</button>` : ''}
    </div>
  </div>`;
}

async function loadTasks() {
  try {
    const tasks = await fetchJSON('/api/tasks');
    const entries = Object.values(tasks);
    const trainEl = document.getElementById('task-list-train');
    const inferEl = document.getElementById('task-list-infer');
    const stat = document.getElementById('task-status');

    if (entries.length === 0) {
      if (trainEl) trainEl.innerHTML = 'No training tasks';
      if (inferEl) inferEl.innerHTML = 'No inference tasks';
      if (stat) stat.textContent = 'Idle';
      return;
    }
    const running = entries.filter(t => t.status === 'running');
    if (stat) stat.textContent = running.length > 0 ? `Running (${running.length})` : 'Idle';

    const trains = entries.filter(t => t.task_type === 'train');
    const infers = entries.filter(t => t.task_type === 'infer');

    if (trainEl) {
      trainEl.innerHTML = trains.length === 0 ? 'No training tasks'
        : '<div style="display:flex;flex-direction:column;gap:8px">' + trains.map(buildTaskRowHtml).join('') + '</div>';
    }
    if (inferEl) {
      inferEl.innerHTML = infers.length === 0 ? 'No inference tasks'
        : '<div style="display:flex;flex-direction:column;gap:8px">' + infers.map(buildTaskRowHtml).join('') + '</div>';
    }
  } catch (e) {
    console.error('Tasks load failed:', e);
  }
}

async function startTraining() {
  if (!platformInfo || !platformInfo.is_linux) {
    showToast('Training only supported on Linux with GPU.', 'error');
    return;
  }
  try {
    const res = await postJSON('/api/train', {
      device: document.getElementById('train-device').value,
      checkpoint_dir: document.getElementById('train-ckpt').value,
      stage: parseInt(document.getElementById('train-stage').value, 10),
    });
    showToast(`Training started: ${res.task_id}`, 'success');
    switchTab('logs');
    loadTasks();
  } catch (e) {
    showToast(`Start failed: ${e.message}`, 'error');
  }
}

async function startInference() {
  if (!platformInfo || !platformInfo.is_linux) {
    showToast('Inference only supported on Linux with GPU.', 'error');
    return;
  }
  try {
    const res = await postJSON('/api/infer', {
      device: document.getElementById('infer-device').value,
      checkpoint: document.getElementById('infer-ckpt').value || null,
      num_molecules: parseInt(document.getElementById('infer-num').value, 10),
    });
    showToast(`Inference started: ${res.task_id}`, 'success');
    switchTab('logs');
    loadTasks();
  } catch (e) {
    showToast(`Start failed: ${e.message}`, 'error');
  }
}

async function stopTask(taskId) {
  try {
    await postJSON(`/api/tasks/${taskId}/stop`, {});
    showToast(`Task ${taskId} stopped`, 'info');
    loadTasks();
  } catch (e) {
    showToast(`Stop failed: ${e.message}`, 'error');
  }
}

async function viewTaskLogs(taskId) {
  switchTab('logs');
  try {
    const data = await fetchJSON(`/api/tasks/${encodeURIComponent(taskId)}/logs`);
    logLines = data.lines;
    renderLogs();
  } catch (e) {
    console.error('Log load failed:', e);
  }
}

// ─────────────────────────────────────
// Log Viewer
// ─────────────────────────────────────
function renderLogs() {
  const viewer = document.getElementById('log-viewer');
  let html = '';
  for (const line of logLines) {
    let cls = 'log-line';
    if (line.includes('ERROR') || line.includes('error') || line.includes('Traceback')) cls += ' error';
    else if (line.includes('WARNING') || line.includes('warn')) cls += ' warn';
    else if (line.includes('Epoch') || line.includes('loss=')) cls += ' epoch';
    else if (line.includes('INFO') || line.includes('Stage')) cls += ' info';
    html += `<div class="${cls}">${escapeHtml(line)}</div>`;
  }
  viewer.innerHTML = html || '<div class="log-line info">Waiting for log output…</div>';
}

function addLogLine(line) {
  logLines.push(line);
  if (logLines.length > 2000) logLines = logLines.slice(-1500);
  renderLogs();
  scrollToBottom();
}

function clearLogs() { logLines = []; renderLogs(); }
function scrollToBottom() {
  const viewer = document.getElementById('log-viewer');
  if (viewer) viewer.scrollTop = viewer.scrollHeight;
}

// ─────────────────────────────────────
// WebSocket
// ─────────────────────────────────────
function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  try {
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => { wsReconnectDelay = 2000; };
    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'log') addLogLine(data.line);
        else if (data.type === 'task_update') loadTasks();
      } catch (e) { /* ignore parse errors */ }
    };
    ws.onclose = () => {
      setTimeout(() => {
        wsReconnectDelay = Math.min(wsReconnectDelay * 1.5, 30000);
        connectWS();
      }, wsReconnectDelay);
    };
    ws.onerror = () => { if (ws) ws.close(); };
  } catch (e) {
    setTimeout(connectWS, wsReconnectDelay);
  }
}

// ─────────────────────────────────────
// Fragment Gallery
// ─────────────────────────────────────
let fragmentPayload = null;

function fragHbTag(ht) {
  if (!ht || ht === 'none') return '<span class="frag-tag">No H-bond</span>';
  if (ht === 'donor') return '<span class="frag-tag hbond-donor">H-bond Donor</span>';
  if (ht === 'acceptor') return '<span class="frag-tag hbond-acc">H-bond Acceptor</span>';
  if (ht === 'both') return '<span class="frag-tag hbond-donor">Donor</span> <span class="frag-tag hbond-acc">Acceptor</span>';
  return `<span class="frag-tag">${escapeHtml(ht)}</span>`;
}

function fragCardHtml(frag) {
  let imgBlock;
  if (frag.img_url) {
    imgBlock = `<div class="frag-img-wrap"><img src="${frag.img_url}" alt="2D structure" loading="lazy"></div>`;
  } else if (frag.svg) {
    const u = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(frag.svg);
    imgBlock = `<div class="frag-img-wrap"><img src="${u}" alt="2D structure" loading="lazy"></div>`;
  } else {
    imgBlock = `<div class="frag-img-wrap"><div class="frag-placeholder">No structure image</div></div>`;
  }
  const act = frag.action ? `<span class="frag-tag action">${escapeHtml(frag.action)}</span>` : '';
  const imt = (frag.interaction_matching_types && frag.interaction_matching_types.length)
    ? frag.interaction_matching_types.slice(0, 3).map(t => `<span class="frag-tag">${escapeHtml(t)}</span>`).join(' ')
    : '';
  return `<div class="frag-card">
    ${imgBlock}
    <div class="frag-name">${escapeHtml(frag.name)}</div>
    <div class="frag-smiles">${escapeHtml(frag.smiles || '')}</div>
    <div class="frag-tags">${act} ${fragHbTag(frag.h_bond_type)} ${imt}</div>
  </div>`;
}

function fragMatches(frag, q) {
  if (!q) return true;
  const blob = [
    frag.name,
    frag.smiles || '',
    frag.h_bond_type || '',
    frag.action || '',
    (frag.interaction_matching_types || []).join(' '),
  ].join(' ').toLowerCase();
  return blob.includes(q);
}

function renderFragments(query) {
  const root = document.getElementById('frag-root');
  const nav = document.getElementById('frag-nav');
  const meta = document.getElementById('frag-meta-line');
  if (!root || !fragmentPayload || !fragmentPayload.categories) {
    if (root) root.innerHTML = '<div class="info-box">Data not loaded</div>';
    return;
  }
  const q = (query || '').trim().toLowerCase();
  let shown = 0;
  let parts = '';
  const navItems = [];

  for (const cat of fragmentPayload.categories) {
    const frags = (cat.fragments || []).filter(f => fragMatches(f, q));
    if (frags.length === 0) continue;
    shown += frags.length;
    navItems.push({ id: cat.id, title: cat.title_zh, n: frags.length });
    parts += `<section class="frag-section" id="frag-cat-${escapeHtml(cat.id)}">
      <div class="frag-section-head">
        <h2>${escapeHtml(cat.title_zh)} <span style="font-size:12px;color:var(--text3);font-weight:600">(${frags.length})</span></h2>
        <p>${escapeHtml(cat.blurb || '')}</p>
      </div>
      <div class="frag-grid">${frags.map(fragCardHtml).join('')}</div>
    </section>`;
  }

  if (meta) {
    const tot = fragmentPayload.stats && fragmentPayload.stats.total;
    const rk = fragmentPayload.rdkit_available ? 'RDKit OK' : 'No RDKit';
    meta.textContent = q ? `Filter "${q}" - ${shown} shown / ${tot || '?'} total - ${rk}` : `${tot || shown} fragments - ${rk}`;
  }

  if (nav) {
    if (navItems.length === 0) {
      nav.style.display = 'none';
      nav.innerHTML = '';
    } else {
      nav.style.display = 'flex';
      nav.innerHTML = navItems.map(
        it => `<a href="#frag-cat-${encodeURIComponent(it.id)}">${escapeHtml(it.title)} (${it.n})</a>`
      ).join('');
    }
  }

  if (shown === 0) {
    root.innerHTML = '<div class="info-box">No matching fragments. Try different keywords.</div>';
    return;
  }
  root.innerHTML = parts;
}

async function loadFragments() {
  const root = document.getElementById('frag-root');
  try {
    fragmentPayload = await fetchJSON('/api/fragments');
    const fs = document.getElementById('frag-search');
    if (fs) renderFragments(fs.value);
    else renderFragments('');
    if (fs && !fs._fragBound) {
      fs._fragBound = true;
      fs.addEventListener('input', () => renderFragments(fs.value));
    }
  } catch (e) {
    if (root) {
      root.innerHTML = `<div class="info-box" style="border-left-color:var(--red)"><strong>Cannot load fragments:</strong> ${escapeHtml(e.message)}</div>`;
    }
    const meta = document.getElementById('frag-meta-line');
    if (meta) meta.textContent = 'Load failed';
  }
}

// ─────────────────────────────────────
// Utility
// ─────────────────────────────────────
function escapeHtml(str) {
  const d = document.createElement('div');
  d.textContent = str;
  return d.innerHTML;
}

// ─────────────────────────────────────
// Init
// ─────────────────────────────────────
async function init() {
  initParticles();
  await loadStatus();
  await Promise.all([
    loadProject(),
    loadArchitecture(),
    loadConfig(),
    loadFragments(),
    loadTasks(),
  ]);
  connectWS();
  setInterval(loadTasks, 10000);
  setInterval(loadProject, 30000);
}

init();
