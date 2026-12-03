import {Board, COLORS, pieceElement, pieceName} from "/board.js";

const el = (id) => document.getElementById(id);
const text = (id, value) => { el(id).textContent = value; };
const percent = (value, digits = 1) => Number.isFinite(value) ? (value * 100).toFixed(digits) + "%" : "—";
const prefsKey = "cp-analysis-preferences-v1";
const studyKey = "cp-analysis-workspace-v1";
const names = {gukesh: "Gukesh D", sindarov: "Javokhir Sindarov"};
const defaults = {theme: "dark", palette: "walnut", size: 100, flip: false, coordinates: true, policy: "v1",
  suggestions: 5, budget: 50000, lines: 3, automatic: true, human: true, white: "gukesh", black: "sindarov",
  layers: {model: true, engine: true, last: true, notes: true}};

function load(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}

function save(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* Private browsing can disable local storage. */ }
}

const stored = load(studyKey, {});
let sandbox = stored.sandbox?.nodes?.[stored.sandbox.anchor] ? stored.sandbox : null;
const notes = stored.notes && typeof stored.notes === "object" ? stored.notes : {};
const prefs = {...defaults, ...load(prefsKey, {})};
let mode = "live", live = null, etag = "", follow = true, liveCursor = "0", sandboxCursor = stored.cursor ?? sandbox?.anchor;
let connected = false, selectedTab = "moves", annotated = false, color = "rose";
let busy = false, request = null, activeAnalysis = null, resolvePromotion = null, graphPoints = [];
const branchOpen = new Set();
const analyses = new Map();
const preferred = new Map();

function nodeElement(tag, content, className) {
  const item = document.createElement(tag);
  if (content != null) item.textContent = content;
  if (className) item.className = className;
  return item;
}

function button(content, handler, className) {
  const item = nodeElement("button", content, className);
  item.type = "button";
  item.addEventListener("click", handler);
  return item;
}

function storeWork() {
  save(studyKey, {sandbox, cursor: sandboxCursor, notes});
}

function study() { return mode === "live" ? live : sandbox; }
function current() { return study()?.nodes[mode === "live" ? liveCursor : sandboxCursor]; }
function namespace() { return mode === "live" ? "live:" + (live?.round_id || "waiting") : "sandbox:" + sandbox?.scope; }
function keyFor(node = current()) { return namespace() + ":" + node?.id; }
function cacheKey(node = current()) {
  return JSON.stringify([keyFor(node), node?.fen, prefs.budget, prefs.lines, prefs.human, prefs.white, prefs.black, sandbox?.ratings]);
}

function analysisFor(node) {
  if (!node) return null;
  const result = mode === "live" ? node.analysis : analyses.get(cacheKey(node));
  return result && (!result.fen || result.fen === node.fen) ? result : null;
}

function lineTo(node, tree = study()) {
  const moves = [];
  for (let pos = node; pos?.parent != null; pos = tree.nodes[pos.parent]) moves.push(pos.move.uci);
  return moves.reverse();
}

async function post(url, data, signal) {
  const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data), signal});
  const payload = await response.json();
  if (!response.ok) {
    const error = Error(payload.error || "The analysis request failed.");
    error.status = response.status;
    throw error;
  }
  return payload;
}

function showNotice(message = "") {
  text("notice", message);
  el("notice").hidden = !message;
}

function renderPlayer(id, side, turn, material) {
  const details = mode === "live" ? live?.players?.[side] : null;
  const assigned = side === "white" ? prefs.white : prefs.black;
  const name = details?.name || (mode === "sandbox" ? names[assigned] : side === "white" ? "White" : "Black");
  const initials = name.split(" ").map((part) => part[0]).slice(0, 2).join("");
  const rating = details?.rating || (mode === "sandbox" ? sandbox.ratings?.[assigned] : null);
  const label = `${side === "white" ? "White" : "Black"}${rating ? " · " + rating : ""}`;
  const elements = [nodeElement("span", initials, "monogram"), nodeElement("span", name, "player-name"), nodeElement("span", label, "rating")];
  if (material > 0) {
    const balance = nodeElement("span", "+" + material, "material");
    balance.title = "Material advantage in pawn units";
    elements.push(balance);
  }
  if (turn === side[0]) elements.push(nodeElement("span", "To move", "turn-indicator"));
  el(id).replaceChildren(...elements);
}

const board = new Board(el("board"), el("arrows"), {
  note: (from, to) => {
    const key = keyFor();
    const drawings = notes[key] ??= [];
    const existing = drawings.findIndex((note) => note.from === from && note.to === to && note.color === color);
    if (existing >= 0) drawings.splice(existing, 1);
    else drawings.push({from, to, color});
    storeWork();
    renderBoard();
  },
  move: async (choices) => {
    const move = choices.length === 1 ? choices[0] : await promote(choices);
    if (move) await addLine([move]);
  },
});

function promote(choices) {
  const dialog = el("promotion-dialog");
  const side = current().turn;
  el("promotion-pieces").replaceChildren(...choices.map((uci) => {
    const code = side === "w" ? uci[4].toUpperCase() : uci[4];
    const choice = button("", () => {
      resolvePromotion?.(uci);
      resolvePromotion = null;
      dialog.close();
    }, "quiet");
    choice.setAttribute("aria-label", "Promote to " + pieceName(code));
    choice.append(pieceElement(code));
    return choice;
  }));
  dialog.showModal();
  return new Promise((resolve) => { resolvePromotion = resolve; });
}

function evaluations(analysis) {
  const best = analysis?.engine?.[0];
  const outcome = analysis?.wdl;
  const bar = el("wdl-bar");
  if (outcome?.length === 3) {
    const list = ["white-win", "draw", "black-win"].map((name, i) => {
      const label = ["White win", "Draw", "Black win"][i] + " " + percent(outcome[i]);
      const element = nodeElement("div", outcome[i] >= .06 ? percent(outcome[i], 0) : "", name);
      element.style.setProperty("--fraction", (outcome[i] * 100) + "%");
      element.title = label;
      element.setAttribute("aria-label", label);
      return element;
    });
    const label = `White win ${percent(outcome[0])} · Draw ${percent(outcome[1])} · Black win ${percent(outcome[2])}`;
    text("outcome-summary", label);
    bar.setAttribute("aria-label", label);
    bar.title = label;
    bar.replaceChildren(...(prefs.flip ? list : list.reverse()));
    text("wdl-name", analysis.wdl_source === "Human outcome model" ? "Human" : "Engine");
    el("wdl-name").title = analysis.wdl_source;
  } else {
    bar.replaceChildren(nodeElement("div", "—", "wdl-empty"));
    bar.title = "Outcome probabilities unavailable for this position";
    bar.setAttribute("aria-label", bar.title);
    text("wdl-name", "—");
    text("outcome-summary", "");
    el("wdl-name").removeAttribute("title");
  }
  const white = el("eval-white"), score = el("eval-value");
  white.style.height = best ? (best.mate != null ? best.mate > 0 ? 100 : 0 : 50 + 49 * Math.tanh((best.centipawns ?? 0) / 450)) + "%" : "0";
  white.style.top = prefs.flip ? "0" : "auto";
  white.style.bottom = prefs.flip ? "auto" : "0";
  const favorsWhite = (best?.mate ?? best?.centipawns ?? 0) >= 0;
  const placeTop = favorsWhite === prefs.flip;
  score.style.top = placeTop ? "0" : "auto";
  score.style.bottom = placeTop ? "auto" : "0";
  score.className = best ? favorsWhite ? "" : "black" : "na";
  score.textContent = evalText(best);
  el("eval-bar").setAttribute("aria-label", best ? "Stockfish, White perspective " + evalText(best) : "Engine evaluation unavailable");
}

function evalText(line) {
  if (!line) return "—";
  if (line.mate != null) return (line.mate < 0 ? "−" : "") + "M" + Math.abs(line.mate);
  if (!Number.isFinite(line.centipawns)) return "—";
  return (line.centipawns < 0 ? "−" : "+") + (Math.abs(line.centipawns) / 100).toFixed(2);
}

function renderBoard() {
  const node = current();
  if (!node) return;
  const analysis = analysisFor(node);
  const upper = prefs.flip ? "white" : "black";
  const pieces = [...node.fen.split(" ")[0]], values = {p: 1, n: 3, b: 3, r: 5, q: 9};
  const whiteBalance = pieces.reduce((sum, piece) => sum + (values[piece.toLowerCase()] || 0) * (piece === piece.toUpperCase() ? 1 : -1), 0);
  renderPlayer("player-top", upper, node.result ? null : node.turn, upper === "white" ? whiteBalance : -whiteBalance);
  renderPlayer("player-bottom", prefs.flip ? "black" : "white", node.result ? null : node.turn, prefs.flip ? -whiteBalance : whiteBalance);
  board.set({node, key: keyFor(node), flip: prefs.flip, coordinates: prefs.coordinates, layers: prefs.layers,
    notes: notes[keyFor(node)] || [], model: analysis?.[prefs.policy]?.[0]?.uci, engine: analysis?.engine?.[0]?.uci,
    annotating: annotated, color});
  evaluations(analysis);
  text("board-position", node.move ? `${node.move.number}${node.move.side === "w" ? "." : "…"} ${node.move.san}` : "Starting position");
  for (const id of ["first", "prev"]) el(id).disabled = node.parent == null;
  for (const id of ["next", "last"]) el(id).disabled = !node.children.length;
  el("reset").disabled = node.id === (mode === "sandbox" ? sandbox.anchor : live.latest);
}

function previewButton(item, uci) {
  for (const event of ["mouseenter", "focus"]) item.addEventListener(event, () => board.setPreview(uci));
  for (const event of ["mouseleave", "blur"]) item.addEventListener(event, () => board.setPreview(null));
}

function renderForecast() {
  const node = current();
  if (!node) return;
  const result = analysisFor(node);
  const human = result?.[prefs.policy] || [], engine = result?.engine || [];
  const p = human[0], best = engine[0];
  const running = activeAnalysis?.key === cacheKey(node) ? activeAnalysis : null;
  const busyText = running?.message;
  const side = node.turn === "w" ? "White" : "Black";
  text("analysis-context", node.result ? "This position is terminal" :
    [side + " to move", result?.source, result?.profile, result?.device?.toUpperCase()].filter(Boolean).join(" · "));
  text("analysis-progress", busyText || result?.model_error || "");
  el("analysis-progress").hidden = !(busyText || result?.model_error);
  el("analyze-now").hidden = mode !== "sandbox" || !!node.result;
  el("analyze-now").disabled = !!busyText && !running?.error;
  text("model-san", p?.san ?? "—"); text("model-pct", p ? percent(p.probability) + " likelihood" : "Forecast unavailable");
  text("engine-san", best?.san ?? "—"); text("engine-cp", best ? evalText(best) + " · White perspective" : "Evaluation unavailable");
  const compare = el("contrast");
  compare.hidden = mode !== "live" || !node.played;
  if (!compare.hidden) {
    const score = node.comparison;
    const detail = score ? score.hit ? " · V1 predicted the move" : ` · V1 ranked it #${score.rank}` : " · No eligible forecast";
    compare.replaceChildren(nodeElement("strong", "Played " + node.played.san), nodeElement("span", detail));
  }
  text("rank-label", prefs.policy === "v1" ? "V1 predictions" : "DSC predictions");
  const linesByMove = new Map(engine.map((line) => [line.uci, line]));
  el("predictions").replaceChildren(...human.slice(0, prefs.suggestions).map((row, index) => {
    const action = button(null, () => addLine([row.uci]), "prediction");
    action.title = "Explore " + row.san + " in Sandbox";
    const label = nodeElement("span");
    label.append(nodeElement("span", String(index + 1).padStart(2, "0"), "rank"), nodeElement("span", row.san, "prediction-san"));
    const prob = nodeElement("span", null, "prob-cell"), track = nodeElement("span", null, "prob-track"), fill = nodeElement("span");
    fill.style.setProperty("--fill", (row.probability * 100) + "%");
    track.append(fill); prob.append(track, nodeElement("span", percent(row.probability)));
    action.append(label, prob, nodeElement("span", evalText(linesByMove.get(row.uci)), "line-score"));
    previewButton(action, row.uci);
    return action;
  }));
  el("predictions-empty").hidden = human.length > 0;
  text("predictions-empty", busyText && !running?.error ? "Waiting for results for this position." : "No forecast for the selected position.");
  text("engine-depth", best?.depth ? "Depth " + best.depth : "");
  el("continuations").replaceChildren(...engine.slice(0, prefs.lines).map((line) => {
    const item = nodeElement("div", null, "continuation");
    const moves = nodeElement("div", null, "pv");
    for (const [index, move] of line.pv.slice(0, 7).entries()) {
      const choice = button(move.san, () => addLine(line.pv.slice(0, index + 1).map((step) => step.uci)));
      choice.title = "Explore through " + move.san;
      if (!index) previewButton(choice, line.uci);
      moves.append(choice);
    }
    item.append(nodeElement("span", evalText(line), "value"), moves, button("Play line", () => addLine(line.pv.map((move) => move.uci)), "quiet"));
    return item;
  }));
  el("continuations-empty").hidden = engine.length > 0;
}

function nextNode(node) {
  const selected = preferred.get(keyFor(node));
  return node.children.includes(selected) ? selected : node.children[0];
}

function moveTree() {
  const tree = study(), currentNode = current();
  if (!tree || !currentNode) return;
  const ancestry = new Set();
  for (let node = currentNode; node; node = tree.nodes[node.parent]) ancestry.add(node.id);
  function build(parent, first) {
    const list = nodeElement("div", null, "move-list");
    for (let name = first, branch = !!first && first !== parent.children[0]; name; ) {
      const node = tree.nodes[name];
      if (node.move.side === "w" || !list.childNodes.length) list.append(nodeElement("span", node.move.number + (node.move.side === "w" ? "." : "…")));
      const move = button(node.move.san, () => navigate(node.id), node.id === currentNode.id ? "current" : undefined);
      move.dataset.node = node.id;
      move.title = `Go to ${node.move.number} ${node.move.san}`;
      list.append(move);
      if (!branch) {
        for (const alt of parent.children.filter((id) => id !== name)) {
          const variation = nodeElement("details", null, "branch");
          variation.open = ancestry.has(alt) || branchOpen.has(keyFor(tree.nodes[alt]));
          variation.addEventListener("toggle", () => variation.open ? branchOpen.add(keyFor(tree.nodes[alt])) : branchOpen.delete(keyFor(tree.nodes[alt])));
          variation.append(nodeElement("summary", "Variation · " + tree.nodes[alt].move.san), build(parent, alt));
          list.append(variation);
        }
      }
      parent = node;
      name = node.children[0];
      branch = false;
    }
    return list;
  }
  el("move-tree").replaceChildren(tree.nodes[tree.root_id].children.length ? build(tree.nodes[tree.root_id], tree.nodes[tree.root_id].children[0])
    : nodeElement("p", "Play a move to begin a variation.", "empty"));
  const active = el("move-tree").querySelector(".current");
  if (active) {
    const scroller = el("move-tree"), bounds = scroller.getBoundingClientRect(), selected = active.getBoundingClientRect();
    if (selected.bottom > bounds.bottom) scroller.scrollTop += selected.bottom - bounds.bottom + 5;
    else if (selected.top < bounds.top) scroller.scrollTop -= bounds.top - selected.top + 5;
  }
  const accuracy = el("accuracy");
  if (mode !== "live" || !live.accuracy?.n) {
    accuracy.replaceChildren(nodeElement("p", mode === "live" ? "Accuracy appears as eligible forecasts are revealed." : "Sandbox analysis uses hypothetical positions. Live-game accuracy is available in Live game."));
    return;
  }
  const metrics = live.accuracy;
  const rates = nodeElement("div", null, "accuracy-list");
  for (const [label, value] of [["V1 Top-1", percent(metrics.top1)], ["Forecasts", metrics.n], ["Log loss", metrics.ll?.toFixed(3) ?? "—"]]) {
    const item = nodeElement("div");
    item.append(nodeElement("strong", value), nodeElement("span", label));
    rates.append(item);
  }
  const byPlayer = nodeElement("div", null, "player-accuracy");
  for (const profile of ["gukesh", "sindarov"]) {
    const forecasts = (live.scores || []).filter((row) => row.player === profile);
    if (forecasts.length) {
      const hits = forecasts.filter((row) => row.hit).length;
      const line = nodeElement("div", null, "player-accuracy-line");
      line.append(nodeElement("span", names[profile]), nodeElement("strong", `${hits}/${forecasts.length} · ${percent(hits / forecasts.length)}`));
      byPlayer.append(line);
    }
  }
  accuracy.replaceChildren(rates, nodeElement("p", `${metrics.hits} correct · ${metrics.n} eligible public-receipt forecasts`), byPlayer);
}

function graph() {
  const tree = study(), canvas = el("graph"), height = canvas.clientHeight, width = canvas.clientWidth;
  if (!tree || !width) return;
  const path = [];
  let node = current();
  while (node) { path.unshift(node); node = tree.nodes[node.parent]; }
  node = current();
  while (node && nextNode(node)) { node = tree.nodes[nextNode(node)]; path.push(node); }
  const ratio = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio);
  const styles = getComputedStyle(document.documentElement);
  const left = 30, right = width - 10, top = 8, bottom = height - 20;
  const y = (value) => top + (8 - Math.max(-8, Math.min(8, value))) * (bottom - top) / 16;
  const x = (index) => left + index * (right - left) / Math.max(1, path.length - 1);
  ctx.font = "12px Segoe UI, sans-serif"; ctx.fillStyle = styles.getPropertyValue("--quiet"); ctx.strokeStyle = styles.getPropertyValue("--line");
  for (const value of [8, 0, -8]) {
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
    ctx.fillText(value > 0 ? "+" + value : value, 2, y(value) + 4);
  }
  graphPoints = path.map((item, i) => ({id: item.id, x: x(i), line: analysisFor(item)?.engine?.[0], ply: item.ply}));
  const evaluated = graphPoints.filter((item) => item.line);
  el("graph-empty").hidden = evaluated.length > 0;
  if (!path.length) return;
  let previous = null;
  for (const point of graphPoints) {
    if (!point.line) { previous = null; continue; }
    const line = point.line;
    const axis = line.mate != null ? line.mate < 0 ? -8 : 8 : line.centipawns / 100;
    const height = y(axis);
    ctx.fillStyle = ctx.strokeStyle = styles.getPropertyValue("--engine");
    ctx.lineWidth = 2;
    if (previous) { ctx.beginPath(); ctx.moveTo(...previous); ctx.lineTo(point.x, height); ctx.stroke(); }
    ctx.beginPath(); ctx.arc(point.x, height, point.id === current()?.id ? 3.6 : 1.8, 0, 2 * Math.PI); ctx.fill();
    previous = [point.x, height];
  }
  const location = graphPoints.find((point) => point.id === current()?.id);
  if (location) {
    ctx.strokeStyle = styles.getPropertyValue("--model");
    ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(location.x, top); ctx.lineTo(location.x, bottom); ctx.stroke();
  }
  ctx.fillStyle = styles.getPropertyValue("--quiet");
  ctx.fillText("Move " + (Math.floor(path[0].ply / 2) + 1), left, height - 4);
  const end = String(Math.floor(path.at(-1).ply / 2) + 1);
  if (path.length > 1) ctx.fillText(end, right - ctx.measureText(end).width, height - 4);
}

function render() {
  const boardState = current();
  if (!boardState) return;
  const badge = el("feed-state");
  let state = connected ? live?.result && live.result !== "*" ? "Match replay" : live?.round && live?.phase !== "off hours" ? "Public feed" : "Awaiting game" : "Feed unavailable";
  if (mode === "sandbox") state = "Sandbox";
  badge.className = "badge " + (mode === "live" && !connected ? "error" : state === "Public feed" ? "live" : "neutral");
  badge.textContent = state;
  const result = live?.result === "1/2-1/2" ? "½–½" : live?.result;
  text("event-label", mode === "sandbox" ? sandbox.headers?.Event || "Local variations" :
    live?.round ? [`World Championship · Game ${live.round}`, result && result !== "*" ? result : null].filter(Boolean).join(" · ") : "World Championship");
  el("mode-live").setAttribute("aria-pressed", mode === "live");
  el("mode-sandbox").setAttribute("aria-pressed", mode === "sandbox");
  el("annotation").setAttribute("aria-pressed", annotated);
  el("annotation-tools").hidden = !annotated;
  el("tab-moves").setAttribute("aria-pressed", selectedTab === "moves");
  el("tab-accuracy").setAttribute("aria-pressed", selectedTab === "accuracy");
  el("move-tree").hidden = selectedTab !== "moves";
  el("accuracy").hidden = selectedTab !== "accuracy";
  renderBoard();
  renderForecast();
  moveTree();
  graph();
}

function stopAnalysis() {
  if (request) {
    clearTimeout(request.timer);
    request.abort();
  }
  request = null;
  activeAnalysis = null;
}

function navigate(id, track = false) {
  if (!study()?.nodes[id]) return;
  stopAnalysis();
  if (mode === "live") {
    liveCursor = id;
    follow = track;
  } else {
    sandboxCursor = id;
    storeWork();
  }
  let node = current();
  while (node?.parent != null) {
    const parent = study().nodes[node.parent];
    preferred.set(keyFor(parent), node.id);
    node = parent;
  }
  render();
  scheduleAnalysis();
}

function sandboxFromLive(atPosition) {
  const source = live;
  if (!source) return false;
  const sourceId = source.round_id || "start";
  const nodes = Object.fromEntries(Object.entries(source.nodes).map(([id, node]) => {
    const {analysis: _analysis, comparison: _comparison, played: _played, ...position} = node;
    return [id, position];
  }));
  if (sandbox?.scope === sourceId && !Object.entries(nodes).some(([id, node]) => sandbox.nodes[id] && sandbox.nodes[id].fen !== node.fen)) {
    for (const [id, node] of Object.entries(nodes)) {
      const branches = sandbox.nodes[id]?.children || [];
      sandbox.nodes[id] = {...node, children: [...new Set([...node.children, ...branches])]};
    }
    if (atPosition) sandboxCursor = liveCursor;
    storeWork();
    return true;
  }
  sandbox = {root: source.root, root_id: source.root_id, scope: sourceId, headers: {...source.headers}, nodes,
    anchor: liveCursor, ratings: championshipRatings()};
  sandboxCursor = liveCursor;
  if (source.players.white?.key && source.players.black?.key) {
    prefs.white = source.players.white.key;
    prefs.black = source.players.black.key;
    applyPrefs();
  }
  storeWork();
  return true;
}

function switchMode(target, fromPosition = false) {
  if (target === "sandbox" && (!sandbox || fromPosition) && !sandboxFromLive(fromPosition)) return false;
  stopAnalysis();
  mode = target;
  if (target === "sandbox" && !sandbox.nodes[sandboxCursor]) sandboxCursor = sandbox.anchor;
  showNotice();
  render();
  scheduleAnalysis();
  return true;
}

async function addLine(moves) {
  if (busy || !current() || !moves.length || !current().legal.includes(moves[0])) return;
  if (mode === "live" && !switchMode("sandbox", true)) return;
  const node = current(), tree = sandbox, start = keyFor(node);
  busy = true;
  stopAnalysis();
  try {
    const body = {root: tree.root, moves: lineTo(node, tree)};
    const positions = moves.length === 1 ? [await post("/api/move", {...body, move: moves[0]})] :
      (await post("/api/line", {...body, line: moves})).positions;
    if (mode !== "sandbox" || sandbox !== tree || start !== keyFor()) return;
    if (Object.keys(tree.nodes).length + positions.length > 1_600) throw Error("Export this study before adding more positions.");
    let parent = node;
    for (const position of positions) {
      let id = parent.children.find((key) => tree.nodes[key].move.uci === position.move.uci);
      if (!id) {
        id = "branch-" + crypto.randomUUID();
        tree.nodes[id] = {...position, id, parent: parent.id};
        parent.children = [...parent.children, id];
      }
      parent = tree.nodes[id];
    }
    showNotice();
    navigate(parent.id);
  } catch (error) {
    showNotice(error.message);
    scheduleAnalysis();
  } finally {
    busy = false;
  }
}

function scheduleAnalysis(force = false) {
  if (mode !== "sandbox" || !current() || current().result || (!prefs.automatic && !force)) return;
  const key = cacheKey(), node = current();
  if ((!force && analyses.has(key)) || (request && activeAnalysis?.key === key)) return;
  stopAnalysis();
  const controller = new AbortController();
  request = controller;
  activeAnalysis = {key, message: "Analyzing this position…"};
  renderForecast();
  const payload = {root: sandbox.root, moves: lineTo(node), nodes: prefs.budget, lines: prefs.lines, predict: prefs.human,
    profiles: {white: prefs.white, black: prefs.black}, ratings: {white: sandbox.ratings?.[prefs.white], black: sandbox.ratings?.[prefs.black]}};
  const stillCurrent = () => request === controller && mode === "sandbox" && cacheKey() === key;

  async function analyze(attempt) {
    if (!stillCurrent()) return;
    try {
      const result = await post("/api/analyze", payload, controller.signal);
      if (!stillCurrent()) return;
      if (result.fen !== node.fen) throw Error("The engine returned results for a different position.");
      analyses.set(key, result);
      if (analyses.size > 250) analyses.delete(analyses.keys().next().value);
      request = activeAnalysis = null;
      renderBoard();
      renderForecast();
      graph();
    } catch (error) {
      if (!stillCurrent()) return;
      if (error.status === 409 && attempt < 20) {
        controller.timer = setTimeout(() => analyze(attempt + 1), 450);
        return;
      }
      request = null;
      activeAnalysis = {key, message: error.message, error: true};
      renderForecast();
    }
  }
  controller.timer = setTimeout(() => analyze(0), 190);
}

function championshipRatings() {
  return Object.fromEntries(Object.values(live?.players || {}).filter((player) => player.key && player.rating).map((player) => [player.key, player.rating]));
}

async function readLive() {
  try {
    const response = await fetch("/api/live", {cache: "no-store", headers: etag ? {"If-None-Match": etag} : {}});
    if (response.status !== 304) {
      const data = await response.json();
      if (!response.ok) throw Error(data.error || "The championship journal is unavailable.");
      const freshGame = !live || live.round_id !== data.round_id;
      const finished = data.result && data.result !== "*";
      if (freshGame) {
        liveCursor = finished ? data.review : data.latest;
        follow = !finished;
      } else if (follow || !data.nodes[liveCursor]) {
        liveCursor = data.latest;
      }
      live = data;
      etag = response.headers.get("ETag") || "";
      connected = true;
      if (mode === "live") { showNotice(); render(); }
    } else if (!connected) {
      connected = true;
      if (mode === "live") { showNotice(); render(); }
    }
  } catch (error) {
    connected = false;
    if (mode === "live") {
      showNotice(error.message);
      if (live) render();
      else text("feed-state", "Feed unavailable");
    }
  }
  setTimeout(readLive, document.hidden ? 12000 : 3500);
}

function applyPrefs() {
  document.documentElement.dataset.theme = prefs.theme;
  document.documentElement.dataset.palette = prefs.palette;
  document.documentElement.style.setProperty("--board-width", prefs.size + "%");
  text("theme", prefs.theme === "dark" ? "☼" : "☾");
  for (const [id, key] of Object.entries({"policy": "policy", "suggestions": "suggestions", "budget": "budget",
    "line-count": "lines", "white-profile": "white", "black-profile": "black", "palette": "palette", "board-size": "size"})) {
    el(id).value = prefs[key];
  }
  el("auto-analyze").checked = prefs.automatic;
  el("human-model").checked = prefs.human;
  el("coordinates").checked = prefs.coordinates;
  for (const [layer, enabled] of Object.entries(prefs.layers)) el("layer-" + layer).checked = enabled;
  save(prefsKey, prefs);
}

function latest() {
  let node = current();
  if (!node) return;
  if (mode === "live") return navigate(live.latest, true);
  while (nextNode(node)) node = study().nodes[nextNode(node)];
  navigate(node.id);
}

function previous() { const node = current(); if (node?.parent != null) navigate(node.parent); }
function next() { const node = current(); if (node && nextNode(node)) navigate(nextNode(node)); }
function toggleNotes() { annotated = !annotated; render(); }
function toggleFlip() { prefs.flip = !prefs.flip; applyPrefs(); renderBoard(); }

function localDownload(content, kind) {
  const url = URL.createObjectURL(new Blob([content], {type: "text/plain;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url; link.download = "chess-analysis." + kind;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

async function workspaceFile() {
  const tree = study(), kind = el("file-kind").value;
  if (!tree) throw Error("Open a game or position first.");
  if (kind === "fen") return current().fen;
  const nodes = Object.fromEntries(Object.entries(tree.nodes).map(([id, node]) => [id, {
    children: node.children, move: node.move, comment: node.comment, starting_comment: node.starting_comment, nags: node.nags,
  }]));
  return (await post("/api/export", {root: tree.root, root_id: tree.root_id, headers: tree.headers, nodes})).pgn;
}

for (const [id, callback] of Object.entries({
  "mode-live": () => switchMode("live"), "mode-sandbox": () => switchMode("sandbox"),
  first: () => navigate(study()?.root_id), prev: previous, next, last: latest,
  reset: () => navigate(mode === "live" ? live?.latest : sandbox?.anchor, mode === "live"),
  flip: toggleFlip, annotation: toggleNotes, "clear-notes": () => { delete notes[keyFor()]; storeWork(); renderBoard(); },
  "analyze-now": () => scheduleAnalysis(true), "open-settings": () => el("settings-dialog").showModal(),
  "open-file": () => { text("file-error", ""); el("file-dialog").showModal(); },
  shortcuts: () => el("help-dialog").showModal(),
  "tab-moves": () => { selectedTab = "moves"; render(); },
  "tab-accuracy": () => { selectedTab = "accuracy"; render(); },
  theme: () => { prefs.theme = prefs.theme === "dark" ? "light" : "dark"; applyPrefs(); render(); },
  fullscreen: async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (el("board-frame").requestFullscreen) await el("board-frame").requestFullscreen();
      else showNotice("This browser does not support board fullscreen.");
    } catch (error) { showNotice(error.message); }
  },
})) el(id).addEventListener("click", callback);

el("promotion-dialog").addEventListener("close", () => {
  resolvePromotion?.(null);
  resolvePromotion = null;
});

for (const [id, key, numeric, refresh] of [
  ["policy", "policy", false, false], ["suggestions", "suggestions", true, false], ["budget", "budget", true, true],
  ["line-count", "lines", true, true], ["white-profile", "white", false, true], ["black-profile", "black", false, true],
  ["palette", "palette", false, false], ["board-size", "size", true, false],
]) {
  el(id).addEventListener(id === "board-size" ? "input" : "change", (event) => {
    prefs[key] = numeric ? Number(event.target.value) : event.target.value;
    if (refresh) stopAnalysis();
    applyPrefs(); render();
    if (refresh) scheduleAnalysis();
  });
}

for (const [id, key] of [["auto-analyze", "automatic"], ["human-model", "human"], ["coordinates", "coordinates"]]) {
  el(id).addEventListener("change", (event) => {
    prefs[key] = event.target.checked;
    if (key !== "coordinates") stopAnalysis();
    applyPrefs(); render();
    if (key !== "coordinates") scheduleAnalysis();
  });
}
for (const layer of Object.keys(prefs.layers)) el("layer-" + layer).addEventListener("change", (event) => {
  prefs.layers[layer] = event.target.checked; save(prefsKey, prefs); renderBoard();
});

const colorButtons = new Map(Object.entries(COLORS).map(([name, value]) => {
  const option = button("", () => {
    color = name;
    for (const [key, item] of colorButtons) item.setAttribute("aria-pressed", key === color);
    renderBoard();
  });
  option.title = name; option.setAttribute("aria-label", name + " annotation color");
  option.setAttribute("aria-pressed", name === color);
  option.style.setProperty("--swatch", value);
  return [name, option];
}));
el("colors").append(...colorButtons.values());

el("file-input").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (file.size > 150_000) return text("file-error", "Choose a file under 150,000 bytes.");
  if (/\.fen$/i.test(file.name)) el("file-kind").value = "fen";
  if (/\.pgn$/i.test(file.name)) el("file-kind").value = "pgn";
  el("file-text").value = await file.text();
});
el("import").addEventListener("click", async () => {
  try {
    const tree = await post("/api/import", {kind: el("file-kind").value, text: el("file-text").value});
    sandbox = {...tree, scope: "import-" + crypto.randomUUID(), anchor: tree.root_id, ratings: championshipRatings()};
    sandboxCursor = tree.root_id;
    storeWork();
    el("file-dialog").close();
    switchMode("sandbox");
  } catch (error) { text("file-error", error.message); }
});
for (const [id, download] of [["export", true], ["copy", false]]) el(id).addEventListener("click", async () => {
  try {
    const data = await workspaceFile();
    el("file-text").value = data;
    if (download) localDownload(data, el("file-kind").value);
    else if (navigator.clipboard) await navigator.clipboard.writeText(data);
    else { el("file-text").select(); return text("file-error", "Select Copy in your browser."); }
    text("file-error", "");
  } catch (error) { text("file-error", error.message); }
});

el("graph").addEventListener("pointermove", (event) => {
  const x = event.clientX - el("graph").getBoundingClientRect().left;
  const point = graphPoints.reduce((best, item) => Math.abs(x - item.x) < Math.abs(x - best.x) ? item : best, {x: Infinity});
  text("graph-caption", point.id ? "Ply " + point.ply + " · " + evalText(point.line) : "White perspective");
});
el("graph").addEventListener("pointerleave", () => text("graph-caption", "White perspective · click to navigate"));
el("graph").addEventListener("click", (event) => {
  const x = event.clientX - el("graph").getBoundingClientRect().left;
  const point = graphPoints.reduce((best, item) => Math.abs(x - item.x) < Math.abs(x - best.x) ? item : best, {x: Infinity});
  if (point.id) navigate(point.id);
});
new ResizeObserver(graph).observe(el("graph"));

document.addEventListener("keydown", (event) => {
  if (document.querySelector("dialog[open]") || event.target.matches("input,textarea,select,[contenteditable]") || event.altKey || event.metaKey) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  const action = event.ctrlKey ? {z: previous, y: next}[key] : {
    ArrowLeft: previous, ArrowRight: next, Home: () => navigate(study()?.root_id), End: latest,
    f: toggleFlip, r: () => el("reset").click(), a: toggleNotes, l: () => switchMode("live"), s: () => switchMode("sandbox"),
    "?": () => el("help-dialog").showModal(),
  }[key];
  if (action) { event.preventDefault(); action(); }
});

applyPrefs();
readLive();
