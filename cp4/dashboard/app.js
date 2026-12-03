const el = (id) => document.getElementById(id);
const set = (id, value) => { el(id).textContent = value; };
const number = (value, digits = 0) => Number.isFinite(value)
  ? value.toLocaleString(undefined, {maximumFractionDigits: digits}) : "—";
const percent = (value) => Number.isFinite(value) ? `${number(value, 1)}%` : "—";

function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const mins = Math.ceil(seconds / 60);
  if (seconds < 60) return `${Math.ceil(seconds)} sec`;
  if (mins < 60) return `${mins} min`;
  return `${Math.floor(mins / 60)} hr ${mins % 60} min`;
}

function metric(label, value, usage) {
  const field = document.createElement("div");
  const name = document.createElement("dt");
  name.textContent = label;
  const reading = document.createElement("dd");
  reading.textContent = value;
  field.append(name, reading);
  if (Number.isFinite(usage)) {
    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = 100;
    meter.value = usage;
    meter.setAttribute("aria-label", label);
    field.append(meter);
  }
  return field;
}

function render(data) {
  const [current, ...recent] = data.runs;
  const run = current ?? {};
  const hardware = data.hardware;
  const hostTime = data.stop_deadline ? new Date(data.stop_deadline).toLocaleString("en-US", {
    timeZone: "America/Chicago", weekday: "short", hour: "numeric", minute: "2-digit", timeZoneName: "short"
  }) : null;
  el("window").classList.toggle("closed", data.blackout);
  set("window", data.blackout ? "Game-day compute blackout" : hostTime ? `Compute stops ${hostTime}` : "Compute window open");
  set("stage", run.stage ?? "Waiting for a run");
  set("dataset", [run.dataset, run.family, run.seed == null ? null : `seed ${run.seed}`].filter(Boolean).join(" · "));
  set("state", run.state ?? "Idle");
  const max = run.total || 1;
  const progress = el("progress");
  progress.max = max;
  progress.value = run.processed ?? 0;
  set("positions", `${number(run.processed)} / ${number(run.total)}`);
  set("checkpoint", run.checkpointed == null ? "" : `${number(run.checkpointed)} checkpointed`);
  set("speed", number(run.positions_per_s, 1));
  set("eta", duration(run.eta_s));
  set("elapsed", run.elapsed_s == null ? "" : `${duration(run.elapsed_s)} elapsed`);
  set("error", run.error ?? "");
  el("error").hidden = !run.error;

  const available = data.runs.find((item) => item.metrics);
  el("training-empty").hidden = !!available;
  el("metrics").replaceChildren(...(available ? [
    metric("Epoch", `${available.epoch} / ${available.epochs}`),
    metric("Validation Top-1", percent(available.metrics.top1 * 100)),
    metric("Calibrated log loss", number(available.metrics.log_loss, 4)),
    metric("Training loss", number(available.metrics.train_loss, 4))
  ] : []));
  set("gpu-name", hardware.gpu_name ?? "");
  const memory = (used, total) => Number.isFinite(used) ? `${number(used / 1024, 1)} / ${number(total / 1024, 1)} GB` : "—";
  el("hardware-stats").replaceChildren(
    metric("CPU", percent(hardware.cpu_pct), hardware.cpu_pct),
    metric("GPU", percent(hardware.gpu_pct), hardware.gpu_pct),
    metric("RAM", memory(hardware.ram_used_mib, hardware.ram_total_mib), hardware.ram_pct),
    metric("VRAM", memory(hardware.vram_used_mib, hardware.vram_total_mib), 100 * hardware.vram_used_mib / hardware.vram_total_mib)
  );
  el("runs").replaceChildren(...recent.map((item) => {
    const entry = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = [item.stage, item.dataset].filter(Boolean).join(" · ");
    const status = document.createElement("small");
    status.textContent = `${item.state} · ${number(item.processed)} positions`;
    entry.append(name, status);
    return entry;
  }));
}

async function refresh() {
  if (!document.hidden) {
    try {
      const result = await fetch("/api/status", {cache: "no-store"});
      if (!result.ok) throw new Error(result.status);
      render(await result.json());
      set("connection", "Local · read-only");
      el("indicator").classList.add("ready");
    } catch {
      set("connection", "Reconnecting");
      el("indicator").classList.remove("ready");
    }
  }
  setTimeout(refresh, 4000);
}

refresh();
