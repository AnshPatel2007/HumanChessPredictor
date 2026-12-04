"use strict";

const el = (id) => document.getElementById(id);
const text = (id, value) => { el(id).textContent = value; };
const count = (n) => Number.isFinite(n) ? n.toLocaleString() : "—";
const percent = (n, decimals = 0) => Number.isFinite(n) ? n.toFixed(decimals) + "%" : "—";
const time = (value) => new Date(value).toLocaleString("en-US", {timeZone: "America/Chicago", month: "short", day: "numeric", hour: "numeric", minute: "2-digit"}) + " CT";
let snapshot, draft, dirty = false, writing = false, selection = "logs", logText;
let cleanNotice = "";
let selectedEvaluation = "";

function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 60) return Math.ceil(seconds) + "s";
  const minutes = Math.ceil(seconds / 60);
  const hours = Math.floor(minutes / 60);
  return hours ? `${hours}h ${minutes % 60}m` : `${minutes}m`;
}

function notice(message) {
  text("notice", message);
  el("notice").hidden = !message;
}

function updateDraft() {
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", button.dataset.mode === draft.mode);
  }
  el("cpu-workers").value = draft.cpu_workers;
  el("gpu-duty").value = draft.gpu_duty;
  el("rate-limit").value = draft.position_rate ?? "";
  for (const id of ["cpu-workers", "gpu-duty", "rate-limit"]) el(id).disabled = draft.mode !== "custom";
  text("cpu-value", draft.cpu_workers + " / 14");
  text("gpu-value", draft.gpu_duty + "%");
  el("apply").disabled = !dirty || writing;
}

function readings(hardware) {
  const memory = hardware.vram_total_mib ? 100 * hardware.vram_used_mib / hardware.vram_total_mib : undefined;
  for (const [id, value] of Object.entries({cpu: hardware.cpu_pct, gpu: hardware.gpu_pct, ram: hardware.ram_pct, vram: memory})) {
    text(id, percent(value));
    el(id + "-bar").value = value || 0;
  }
  const gib = (used, total) => Number.isFinite(used) && Number.isFinite(total) ? `${(used / 1024).toFixed(1)} / ${(total / 1024).toFixed(1)} GiB` : "Sensor unavailable";
  text("ram-detail", gib(hardware.ram_used_mib, hardware.ram_total_mib));
  text("vram-detail", gib(hardware.vram_used_mib, hardware.vram_total_mib));
  text("gpu-name", hardware.gpu_name || "");
  text("gpu-temp", Number.isFinite(hardware.gpu_c) ? `${hardware.gpu_c} °C GPU` : "—");
  text("cpu-temp", Number.isFinite(hardware.cpu_c) ? `${hardware.cpu_c} °C CPU` : "CPU sensor unavailable");
}

function draw(id, rows, keys, axis, colors) {
  const canvas = el(id);
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const scale = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(rect.width * scale);
  canvas.height = Math.round(rect.height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const w = rect.width, h = rect.height, left = 43, bottom = h - 24, top = 13;
  const values = rows.flatMap((row) => keys.map((key) => row[key]).filter(Number.isFinite));
  el(id + "-empty").hidden = values.length > 0;
  if (!values.length) return;
  const min = Math.min(...values), max = Math.max(...values);
  const margin = Math.max((max - min) * .12, keys[0] === "top1" ? .001 : .01);
  const low = Math.max(0, min - margin), high = max + margin;
  const y = (value) => bottom - (value - low) / (high - low) * (bottom - top);
  const x = (index) => left + index * (w - left - 15) / Math.max(1, rows.length - 1);
  ctx.font = "12px Segoe UI, sans-serif";
  ctx.fillStyle = "#a4b0af";
  for (let i = 0; i < 4; i++) {
    const value = low + (high - low) * i / 3, level = y(value);
    ctx.beginPath(); ctx.strokeStyle = "#344044"; ctx.lineWidth = 1;
    ctx.moveTo(left, level); ctx.lineTo(w - 10, level); ctx.stroke();
    ctx.fillText(axis(value), 0, level + 4);
  }
  ctx.fillText("Epoch " + rows[0].epoch, left, h - 4);
  if (rows.length > 1) {
    const last = String(rows.at(-1).epoch);
    ctx.fillText(last, w - 13 - ctx.measureText(last).width, h - 4);
  }
  keys.forEach((key, index) => {
    const points = rows.flatMap((row, i) => Number.isFinite(row[key]) ? [[x(i), y(row[key])]] : []);
    if (!points.length) return;
    ctx.strokeStyle = colors[index]; ctx.fillStyle = colors[index]; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(...points[0]);
    for (const point of points.slice(1)) ctx.lineTo(...point);
    ctx.stroke();
    ctx.beginPath(); ctx.arc(...points.at(-1), 3.1, 0, 2 * Math.PI); ctx.fill();
  });
}

function charts() {
  if (!snapshot) return;
  const {rows} = snapshot.metrics;
  const last = rows.at(-1);
  text("accuracy-value", percent(last?.top1 * 100, 2));
  text("loss-value", Number.isFinite(last?.train_loss) ? last.train_loss.toFixed(4) : "—");
  const best = rows.filter(row => Number.isFinite(row.top1)).reduce((a, b) => !a || b.top1 > a.top1 ? b : a, null);
  text("accuracy-detail", last ? `Epoch ${last.epoch} · Top-3 ${percent(last.top3 * 100, 1)} · Top-5 ${percent(last.top5 * 100, 1)} · Best observed Top-1 ${percent(best?.top1 * 100, 2)}` : "");
  text("metric-updated", snapshot.metrics.updated ? "Saved " + time(snapshot.metrics.updated) : "Waiting for validation");
  text("metric-state", [snapshot.metrics.fitting ? "Updates after each completed validation epoch." : "No active fit reported; showing historical metrics. Extraction does not update model weights.", snapshot.metrics.split, Number.isFinite(snapshot.metrics.training_positions) ? count(snapshot.metrics.training_positions) + " training positions" : null, snapshot.metrics.selected ? "Selected checkpoint: epoch " + snapshot.metrics.selected.epoch : null].filter(Boolean).join(" · "));
  draw("accuracy", rows, ["top1"], (value) => percent(value * 100, 1), ["#d5f88b"]);
  draw("loss", rows, ["train_loss", "log_loss"], (value) => value.toFixed(2), ["#d5f88b", "#8bbafa"]);
}

function evaluationTable(id, rows, empty, columns) {
  const body = el(id);
  body.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr"), td = document.createElement("td");
    td.colSpan = columns; td.textContent = empty; tr.append(td); body.append(tr);
  }
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const value of row) {
      const td = document.createElement("td"); td.textContent = value; tr.append(td);
    }
    body.append(tr);
  }
}

function evaluations() {
  if (!snapshot) return;
  const data = snapshot.evaluations || {}, history = data.history || [], select = el("evaluation-select");
  const options = [new Option("Follow latest completed evaluation", ""), ...history.map(r => new Option(`${r.type} · ${r.label} · ${r.updated ? time(r.updated) : "Unknown date"}`, r.source))];
  if (selectedEvaluation && !history.some(r => r.source === selectedEvaluation)) selectedEvaluation = "";
  select.replaceChildren(...options); select.value = selectedEvaluation;
  const report = history.find(r => r.source === selectedEvaluation) || history[0];
  const number = v => Number.isFinite(v) ? v.toFixed(4) : "—";
  const pct = v => percent(Number.isFinite(v) ? v * 100 : NaN, 2);
  text("evaluation-source", report ? `${report.type} · ${report.label}` : "No saved evaluation available");
  text("evaluation-meta", report ? [report.updated ? "Saved " + time(report.updated) : null, Number.isFinite(report.positions) ? count(report.positions) + " training positions" : null, report.gate ? "Gate: " + report.gate : null, report.source].filter(Boolean).join(" · ") : "");
  evaluationTable("evaluation-rows", Object.entries(report?.splits || {}).map(([split, m]) => [split, count(m.n), pct(m.top1), pct(report.means?.[split]?.top1), pct(m.top3), pct(m.top5), number(m.log_loss), pct(m.ece)]), "No completed evaluation yet", 8);
  const players = report && Object.values(report.players || {}).some(v => v.length) ? report : data.latest_players;
  text("player-source", players ? `Historical player metrics · ${players.label} · ${players.updated ? time(players.updated) : "Unknown date"} · ${players.source}` : "No saved player breakdown available");
  evaluationTable("player-rows", Object.entries(players?.players || {}).flatMap(([split, rows]) => rows.map(p => [split, p.player, count(p.n), pct(p.top1), pct(p.dsc_top1)])), "Waiting for player-specific evaluation", 5);
}

function renderLog() {
  if (!snapshot) return;
  const area = el("log");
  const lines = selection === "logs" ? snapshot.logs : snapshot.errors.map((row) => `${row.stage || "WP-15"} · ${row.message}`);
  const value = lines.join("\n") || (selection === "logs" ? "No log entries for this task." : "No errors in recent runs.");
  if (value !== logText) {
    logText = value;
    const previous = area.scrollTop;
    area.textContent = value;
    area.scrollTop = el("follow").checked ? area.scrollHeight : previous;
  }
  el("all-logs").setAttribute("aria-pressed", selection === "logs");
  el("errors").setAttribute("aria-pressed", selection === "errors");
}

function render(data) {
  snapshot = data;
  const {task, settings} = data, shown = task.cohort || task;
  const share = shown.total > 0 ? Math.max(0, Math.min(1, (shown.processed ?? 0) / shown.total)) : 0;
  const state = task.state || "idle";
  text("window", data.blackout_round ? `Game ${data.blackout_round} blackout · work resumes after the verified report` :
    data.deadline ? `Compute window open · next checkpoint cutoff ${time(data.deadline)}` : "Compute window open");
  text("connection", "Local connection");
  el("connection-dot").classList.add("online");
  text("stage", [task.stage || "No active run", task.dataset].filter(Boolean).join(" · "));
  text("run-state", state[0].toUpperCase() + state.slice(1));
  el("run-state").className = "chip " + (state === "failed" ? "failed" : state === "running" ? "" : "wait");
  text("processed", count(shown.processed));
  text("goal-of", shown.total ? "/ " + count(shown.total) : "");
  text("pct", shown.total ? percent(100 * share, 1) : "—");
  el("progress").value = share;
  text("progress-label", task.cohort ? "Positions in the current engine budget" : "Current task");
  const saved = task.checkpointed == null ? null : task.cohort ? task.cohort.processed - task.processed + task.checkpointed : task.checkpointed;
  text("checkpoint", saved != null ? `${count(saved)} checkpointed` : "No checkpoint reported");
  text("speed", Number.isFinite(task.positions_per_s) ? task.positions_per_s.toFixed(2) + " pos/s" : "—");
  const remaining = shown.total ? Math.max(0, shown.total - (shown.processed ?? 0)) : null;
  text("remaining", count(remaining));
  text("eta-label", task.cohort ? "Budget ETA" : "Task ETA");
  text("eta", duration(task.cohort && task.positions_per_s > 0 ? remaining / task.positions_per_s : task.eta_s));
  const appliedMode = data.applied_mode || (data.worker_active ? null : settings.mode);
  text("applied-mode", appliedMode ? appliedMode[0].toUpperCase() + appliedMode.slice(1) : "Unconfirmed");
  const operating = {
    handoff: "This worker needs a checkpoint handoff",
    checkpoint: "Waiting for the worker to save and exit",
    apply: "Waiting for the worker to apply the new settings",
    dispatch: "Waiting for the resumable worker to start",
  }[data.pending] || (data.worker_active ? "Settings synchronized with the worker" : "Settings saved for the next worker");
  text("applied", operating);
  if (data.pending === "handoff") notice("The active worker predates these controls. The request needs a verified checkpoint handoff.");
  else if (data.pending === "checkpoint") notice(state === "pausing" ? "Pausing · finishing and saving the current work." : "Stopping · finishing and saving the current work.");
  else if (state === "paused" || state === "stopped") notice(`${state === "paused" ? "Paused" : "Stopped"} · no training worker is active. The checkpoint is retained.`);
  else if (data.pending === "dispatch") notice("Starting the worker from the latest verified checkpoint.");
  else if (cleanNotice) notice(cleanNotice);
  else notice("");
  const idle = !data.queue_active && !data.worker_active;
  for (const [id, show] of Object.entries({start: state === "stopped" || (idle && state !== "paused"),
    pause: settings.intent === "run" && !idle, resume: state === "paused",
    stop: settings.intent !== "stopped" && !idle})) {
    el(id).hidden = !show;
    el(id).disabled = writing || Boolean(data.terminal);
  }
  const milestones = data.stage.map((item) => {
    const unit = document.createElement("span");
    unit.className = "milestone" + (item.gate ? " complete" : item.admitted ? " current" : "");
    unit.textContent = `${item.positions / 1000}k`;
    unit.title = item.gate ? `Gate ${item.gate}` : item.admitted ? "In progress" : "Awaiting earlier gate";
    return unit;
  });
  el("milestones").replaceChildren(...milestones);
  if (!draft || !dirty) {
    draft = {...settings};
    updateDraft();
  }
  readings(data.hardware);
  text("model-source", data.metrics.source ? [data.metrics.source, data.metrics.model].filter(Boolean).join(" · ") : "Epoch validation");
  text("last-updated", "Updated " + time(data.data_time));
  charts();
  evaluations();
  renderLog();
}

async function readStatus() {
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    const data = await response.json();
    if (!response.ok) throw Error(data.error || "Telemetry unavailable");
    render(data);
  } catch (error) {
    text("connection", "Disconnected");
    el("connection-dot").classList.remove("online");
    for (const control of document.querySelectorAll("[data-action], #apply")) control.disabled = true;
    notice(error.message);
  }
}

async function write(changes) {
  if (!snapshot || writing) return;
  writing = true;
  el("apply").disabled = true;
  for (const control of document.querySelectorAll("[data-action]")) control.disabled = true;
  cleanNotice = "";
  notice("Sending the request to WP-15…");
  try {
    const response = await fetch("/api/control", {method: "POST",
      headers: {"Content-Type": "application/json", "X-Training-Control": snapshot.control_token},
      body: JSON.stringify({revision: snapshot.settings.revision, ...changes})});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || "The request failed");
    dirty = false;
    cleanNotice = changes.action ? "" : "Performance settings saved.";
  } catch (error) {
    cleanNotice = error.message;
  } finally {
    writing = false;
    await readStatus();
    if (draft) updateDraft();
  }
}

for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => {
    if (!draft) return;
    const mode = button.dataset.mode;
    draft = {...draft, ...snapshot.profiles[mode], mode};
    dirty = true;
    updateDraft();
  });
}
for (const [id, key] of Object.entries({"cpu-workers": "cpu_workers", "gpu-duty": "gpu_duty", "rate-limit": "position_rate"})) {
  el(id).addEventListener("input", (event) => {
    draft[key] = event.target.value === "" ? null : event.target.valueAsNumber;
    dirty = true;
    if (id === "cpu-workers") text("cpu-value", draft[key] + " / 14");
    if (id === "gpu-duty") text("gpu-value", draft[key] + "%");
    el("apply").disabled = writing;
  });
}
el("settings").addEventListener("submit", (event) => {
  event.preventDefault();
  const {mode, cpu_workers, gpu_duty, position_rate} = draft;
  write(mode === "custom" ? {mode, cpu_workers, gpu_duty, position_rate} : {mode});
});
for (const button of document.querySelectorAll("[data-action]")) button.addEventListener("click", () => write({action: button.dataset.action}));
el("all-logs").addEventListener("click", () => { selection = "logs"; renderLog(); });
el("errors").addEventListener("click", () => { selection = "errors"; renderLog(); });
el("follow").addEventListener("change", () => { logText = undefined; renderLog(); });
el("evaluation-select").addEventListener("change", event => { selectedEvaluation = event.target.value; evaluations(); });
new ResizeObserver(charts).observe(el("metrics"));
async function refresh() {
  if (!writing) await readStatus();
  setTimeout(refresh, document.hidden ? 12000 : 4000);
}
refresh();
