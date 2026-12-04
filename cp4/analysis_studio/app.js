import {Board, COLORS, pieceElement, pieceName} from "/board.js";
import {cachedAnalysis, clockReading, exactPosition, lineTo as historyLine, playedComparison, refreshLive} from "/position-state.js";
import {renderScorecard} from "/scorecard.js";
import {openPlayerAnalysis} from "/players.js";

const el = (id) => document.getElementById(id);
const text = (id, value) => { if (el(id).textContent !== String(value)) el(id).textContent = value; };
const percent = (value, digits = 1) => Number.isFinite(value) ? (value * 100).toFixed(digits) + "%" : "—";
const prefsKey = "cp-analysis-preferences-v1";
const studyKey = "cp-analysis-workspace-v1";
const names = {gukesh: "Gukesh D", sindarov: "Javokhir Sindarov"};
const defaults = {theme: "dark", palette: "tournament", pieces: "etched", size: 100, flip: false, coordinates: true, policy: "v1",
  suggestions: 5, budget: 50000, lines: 3, automatic: true, human: true, white: "gukesh", black: "sindarov",
  layers: {model: true, alternatives: false, engine: true, last: true, notes: true}};

function load(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}

function save(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
}

const stored = load(studyKey, {});
let sandbox = stored.sandbox?.nodes?.[stored.sandbox.anchor] ? stored.sandbox : null;
const studies = new Map(Object.entries(stored.studies || {}));
const notes = stored.notes && typeof stored.notes === "object" ? stored.notes : {};
const storedPrefs = load(prefsKey, {});
const prefs = {...defaults, ...storedPrefs, layers: {...defaults.layers, ...storedPrefs.layers}};
let focusBoard = false;
let mode = "live", live = null, etag = "", follow = true, liveCursor = "0", sandboxCursor = stored.cursor ?? sandbox?.anchor;
let connected = false, selectedTab = "moves", annotated = false, color = "rose";
let feedDisconnectedAt = null;
let busy = false, request = null, activeAnalysis = null, resolvePromotion = null, graphPoints = [], displayedBars = null;
const branchOpen = new Set();
const engineResults = new Map();
const quickResults = new Map();
const forecastResults = new Map();
const preferred = new Map();
const rendered = new Map();

function changed(part, values) {
  const signature = JSON.stringify(values);
  if (rendered.get(part) === signature) return false;
  rendered.set(part, signature);
  return true;
}

function remember(cache, key, result) {
  cache.delete(key);
  cache.set(key, result);
  if (cache.size > 250) cache.delete(cache.keys().next().value);
}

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
  const others = Object.fromEntries([...studies].filter(([scope]) => scope !== sandbox?.scope));
  if (!save(studyKey, {sandbox, cursor: sandboxCursor, notes, studies: others})) {
    showNotice("This browser could not save the workspace. Export your study to keep your changes.");
  }
}

function study() { return mode === "live" ? live : sandbox; }
function current() { return study()?.nodes[mode === "live" ? liveCursor : sandboxCursor]; }
function namespace() { return mode === "live" ? "live:" + (live?.round_id || "waiting") : "sandbox:" + sandbox?.scope; }
function keyFor(node = current()) { return namespace() + ":" + node?.id; }
function boardKey(node) { return keyFor(node) + ":" + exactPosition(study(), node); }
function drawingsFor(node = current()) { return notes[keyFor(node)] ?? node?.annotations ?? []; }

function sandboxInputs(node) {
  const position = exactPosition(sandbox, node);
  const profiles = {white: prefs.white, black: prefs.black};
  const ratings = {white: sandbox.ratings?.[prefs.white], black: sandbox.ratings?.[prefs.black]};
  const clocks = node.clocks || {};
  const engineKey = JSON.stringify([position, prefs.budget, prefs.lines]);
  const forecastKey = JSON.stringify([position, profiles, ratings, clocks]);
  return {position, engineKey, forecastKey, key: JSON.stringify([keyFor(node), engineKey, prefs.human && forecastKey]),
    payload: {root: sandbox.root, moves: lineTo(node, sandbox), nodes: prefs.budget, lines: prefs.lines, profiles, ratings, clocks}};
}

function analysisFor(node) {
  if (!node) return null;
  if (mode === "live") return node.analysis?.fen === node.fen && node.analysis.position_key === node.position_key ? node.analysis : null;
  const {engineKey, forecastKey} = sandboxInputs(node);
  return cachedAnalysis(node, engineResults.get(engineKey), prefs.human ? forecastResults.get(forecastKey) : null);
}

function displayedResult(node) {
  if (mode === "live" && node.id === live?.latest && live.result && live.result !== "*") return live.result;
  return node.result;
}

function lineTo(node, tree = study()) {
  return historyLine(node, tree);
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
  const label = side === "white" ? "White" : "Black";
  const hasClock = Number.isFinite(current()?.clocks?.[side]);
  if (!changed(id, [name, side, rating, turn, material, hasClock])) return;
  el(id).dataset.side = side;
  el(id).classList.toggle("has-turn", turn === side[0]);
  const colorLabel = nodeElement("span", label, "rating");
  if (rating) colorLabel.append(nodeElement("span", " · " + rating, "elo"));
  const marker = nodeElement("span", initials, "monogram");
  marker.setAttribute("aria-hidden", "true");
  const elements = [marker, nodeElement("span", name, "player-name"), colorLabel];
  if (material > 0) {
    const balance = nodeElement("span", "+" + material, "material");
    balance.title = "Material advantage in pawn units";
    elements.push(balance);
  }
  if (hasClock) elements.push(nodeElement("time", "", "clock"));
  if (turn === side[0]) {
    const indicator = nodeElement("span", "To move", "turn-indicator");
    indicator.title = "Side to move";
    elements.push(indicator);
  }
  el(id).replaceChildren(...elements);
}

function renderClocks() {
  const node = current();
  if (!node) return;
  const clock = live?.live_clock;
  const estimate = mode === "live" && follow && live.result === "*" && node.id === live.latest &&
    clock?.position_key === node.position_key ? clock : null;
  const now = Date.now() / 1000;
  for (const id of ["match-white", "match-black", "player-top", "player-bottom"]) {
    const player = el(id), time = player.querySelector(".clock"), side = player.dataset.side;
    if (!time) continue;
    const {seconds, state} = clockReading(node.clocks[side], estimate?.side === side ? estimate : null, now, feedDisconnectedAt);
    const display = `${Math.floor(seconds / 3600)}:${String(Math.floor(seconds / 60) % 60).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
    const label = state === "estimated" ? "Estimated broadcast clock" : state === "stale" ? "Clock estimate paused while waiting for the feed" :
      node.clock_inherited ? "Clock carried over from the recorded game" : "Recorded clock at this position";
    if (time.textContent !== display) time.textContent = display;
    if (time.title !== label) time.title = label;
    if (time.dataset.clockState !== state) time.dataset.clockState = state;
  }
}

const board = new Board(el("board"), el("arrows"), {
  note: (from, to) => {
    const key = keyFor();
    const drawings = notes[key] ??= [...drawingsFor()];
    const existing = drawings.findIndex((note) => note.from === from && note.to === to && note.color === color);
    if (existing >= 0) drawings.splice(existing, 1);
    else drawings.push({from, to, color});
    storeWork();
    renderBoard();
  },
  move: async (choices) => {
    const fromPosition = keyFor();
    const move = choices.length === 1 ? choices[0] : await promote(choices);
    if (move && fromPosition === keyFor()) await addLine([move]);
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

function waitingForAnalysis(node) {
  if (node.result) return false;
  if (mode === "live") return !!(connected && follow && live.round_id && live.result === "*" && node.id === live.latest);
  const status = activeAnalysis?.key === sandboxInputs(node).key ? activeAnalysis : null;
  return !status?.error && (prefs.automatic || !!status);
}

function outcomePercentages(outcome) {
  const sum = outcome.reduce((total, value) => total + value, 0);
  const tenths = outcome.map((value) => 1000 * value / sum);
  const displayed = tenths.map(Math.floor);
  const remaining = 1000 - displayed.reduce((total, value) => total + value, 0);
  const byRemainder = [0, 1, 2].sort((a, b) => (tenths[b] - displayed[b]) - (tenths[a] - displayed[a]));
  for (const index of byRemainder.slice(0, remaining)) displayed[index]++;
  return displayed.map((value) => (value / 10).toFixed(1) + "%");
}

function evaluations(node, analysis) {
  const scope = namespace(), position = exactPosition(study(), node);
  const quick = mode === "sandbox" ? quickResults.get(position) : null;
  const fullScore = analysis?.engine?.[0], best = fullScore || quick?.engine?.[0];
  const quickScore = !fullScore && !!best;
  const probabilities = analysis?.wdl || quick?.wdl;
  const outcome = probabilities?.length === 3 && probabilities.every((value) => Number.isFinite(value) && value >= 0) &&
    probabilities.some((value) => value > 0) ? probabilities : null;
  const outcomeSource = analysis?.wdl ? analysis.wdl_source : quick?.wdl && "Stockfish WDL from the quick search";
  const waiting = waitingForAnalysis(node);
  const available = !!best && (best.mate != null || Number.isFinite(best.centipawns));
  if (!changed("evaluations", [scope, position, prefs.flip, waiting, outcome, outcomeSource, quickScore, best?.depth, best?.mate, best?.centipawns])) return;

  const bar = el("wdl-bar");
  const evalBar = el("eval-bar");
  const segments = ["wdl-white", "wdl-draw", "wdl-black"].map(el);
  const white = el("eval-white"), score = el("eval-value");
  const continuous = displayedBars && (displayedBars.scope === scope || displayedBars.position === position);
  const previousWdl = continuous && displayedBars.wdl;
  const previousEval = continuous && displayedBars.eval;
  const waitingWdl = waiting && !outcome, waitingEval = waiting && !available;
  const keepWdl = !outcome && previousWdl, keepEval = !available && previousEval;

  // Freeze the visible level if another move arrives mid-transition.
  const heldSegments = keepWdl && segments.some((segment) => segment.getAnimations().length) ?
    segments.map((segment) => segment.getBoundingClientRect().height) : [];
  const heldTotal = heldSegments.reduce((sum, height) => sum + height, 0);
  const heldHeight = keepEval && white.getAnimations().length && evalBar.clientHeight ?
    (100 * white.getBoundingClientRect().height / evalBar.clientHeight) + "%" : null;

  for (const [track, ready, pending, retained, drawn] of [
    [bar, !!outcome, waitingWdl, keepWdl, previousWdl], [evalBar, available, waitingEval, keepEval, previousEval],
  ]) {
    track.classList.toggle("is-empty", !ready && !retained);
    track.classList.toggle("animated", ready && drawn);
    track.setAttribute("aria-busy", pending);
  }
  bar.classList.toggle("flipped", prefs.flip);
  displayedBars = {scope, position, wdl: !!outcome || keepWdl, eval: available || keepEval};

  const labels = ["White win", "Draw", "Black win"];
  const percentages = outcome && outcomePercentages(outcome);
  for (const [index, key] of ["white", "draw", "black"].entries()) {
    text("summary-" + key, percentages?.[index] ?? "—");
  }
  text("result-origin", outcome ? outcomeSource || "Recorded probabilities" : waitingWdl ? "Calculating probabilities…" : "Probabilities unavailable");
  text("position-eval", available ? evalText(best) : "—");
  text("position-depth", best?.depth ? "Depth " + best.depth : "");
  text("position-verdict", !available ? waitingEval ? "Evaluating this position…" : "Evaluation unavailable" : quickScore ? "Preliminary · White perspective" :
    best.mate != null ? "Mate score · White perspective" : Math.abs(best.centipawns) < 25 ? "Near equality · White perspective" :
    best.centipawns > 0 ? "Advantage to White" : "Advantage to Black");
  for (const [index, segment] of segments.entries()) {
    const value = outcome?.[index] ?? 0;
    if (!keepWdl) segment.style.setProperty("--fraction", value * 100 + "%");
    else if (heldTotal) segment.style.setProperty("--fraction", (100 * heldSegments[index] / heldTotal) + "%");
    segment.firstElementChild.textContent = value >= .045 ? percent(value, 0) : "";
    segment.title = outcome ? labels[index] + " " + percentages[index] : "";
  }
  const summary = outcome ? labels.map((label, index) => label + " " + percentages[index]).join(" · ") :
    waitingWdl ? "Calculating outcome probabilities…" : "Outcome probabilities unavailable";
  text("outcome-summary", summary);
  bar.title = keepWdl ? summary + " · Previous fill held" : summary;
  bar.setAttribute("aria-label", bar.title);
  bar.querySelector(".bar-empty").textContent = waitingWdl ? "…" : "—";
  text("wdl-name", outcome ? outcomeSource === "Human outcome model" ? "Human" : "Engine" :
    waitingWdl ? "Updating" : keepWdl ? "Previous" : "—");
  el("wdl-name").title = outcome ? outcomeSource || "Outcome probabilities" : bar.title;
  text("eval-name", waitingEval ? "Updating" : keepEval ? "Previous" : quickScore ? "Quick" : "Stockfish");
  const value = best?.mate ?? best?.centipawns;
  if (!keepEval) {
    white.style.height = !available ? "0" : (best.mate != null ? value > 0 ? 100 : 0 : 50 + 49 * Math.tanh(value / 450)) + "%";
  } else if (heldHeight) {
    white.style.height = heldHeight;
  }
  white.style.top = prefs.flip ? "0" : "auto";
  white.style.bottom = prefs.flip ? "auto" : "0";
  const favorsWhite = value >= 0;
  const placeTop = favorsWhite === prefs.flip;
  score.style.top = available ? placeTop ? "3px" : "auto" : "";
  score.style.bottom = available ? placeTop ? "auto" : "3px" : "";
  score.className = available ? favorsWhite ? "" : "black" : "na";
  text("eval-value", waitingEval ? "…" : evalText(best));
  const description = !available ? waitingEval ? "Stockfish is evaluating this position" : "Stockfish evaluation unavailable" : best.mate != null ?
    `${favorsWhite ? "White" : "Black"} can mate in ${Math.abs(value)}` : "Stockfish evaluation from White’s perspective " + evalText(best);
  const label = quickScore ? "Preliminary search · " + description : keepEval ? description + " · Previous fill held" : description;
  evalBar.setAttribute("aria-label", label);
  evalBar.title = label;
}

function evalText(line) {
  if (!line) return "—";
  if (line.mate != null) return (line.mate < 0 ? "−" : "") + "M" + Math.abs(line.mate);
  if (!Number.isFinite(line.centipawns)) return "—";
  return (line.centipawns < 0 ? "−" : line.centipawns > 0 ? "+" : "") + (Math.abs(line.centipawns) / 100).toFixed(2);
}

function renderBoard() {
  const node = current();
  if (!node) return;
  const analysis = analysisFor(node);
  const upper = prefs.flip ? "white" : "black";
  const pieces = [...node.fen.split(" ")[0]], values = {p: 1, n: 3, b: 3, r: 5, q: 9};
  const whiteBalance = pieces.reduce((sum, piece) => sum + (values[piece.toLowerCase()] || 0) * (piece === piece.toUpperCase() ? 1 : -1), 0);
  const turn = displayedResult(node) ? null : node.turn;
  renderPlayer("match-white", "white", turn, whiteBalance);
  renderPlayer("match-black", "black", turn, -whiteBalance);
  const sideLabel = turn === "w" ? "White" : turn === "b" ? "Black" : "Game over";
  text("board-side", turn ? sideLabel + " to move" : "Final position");
  text("fact-turn", sideLabel);
  text("fact-material", whiteBalance > 0 ? "White +" + whiteBalance : whiteBalance < 0 ? "Black +" + (-whiteBalance) : "Equal");
  text("fact-legal", node.legal.length);
  const recent = [];
  for (let step = node; step?.move && recent.length < 4; step = study().nodes[step.parent]) recent.unshift(step.move);
  text("match-line", recent.map((m, i) => (m.side === "w" ? m.number + ". " : !i ? m.number + "… " : "") + m.san).join("  ") || "Starting position");
  renderPlayer("player-top", upper, turn, upper === "white" ? whiteBalance : -whiteBalance);
  renderPlayer("player-bottom", prefs.flip ? "black" : "white", turn, prefs.flip ? -whiteBalance : whiteBalance);
  renderClocks();
  const parent = study().nodes[node.parent], predictions = analysis?.[prefs.policy] || [];
  board.set({node, key: boardKey(node), parentKey: parent && boardKey(parent), flip: prefs.flip, coordinates: prefs.coordinates, layers: prefs.layers,
    notes: drawingsFor(node), model: predictions[0]?.uci, alternatives: predictions.slice(1, 3).map((move) => move.uci), engine: analysis?.engine?.[0]?.uci,
    annotating: annotated, color});
  evaluations(node, analysis);
  text("board-position", node.move ? `${node.move.number}${node.move.side === "w" ? "." : "…"} ${node.move.san}` : "Starting position");
  for (const id of ["first", "prev"]) el(id).disabled = node.parent == null;
  el("next").disabled = !node.children.length;
  el("last").disabled = mode === "live" ? node.id === live.latest : !node.children.length;
  el("reset").disabled = node.id === (mode === "sandbox" ? sandbox.anchor : live.latest);
  el("go-live").disabled = !live?.round_id || (mode === "live" && node.id === live.latest);
  const replay = live?.result && live.result !== "*";
  text("go-live", mode === "sandbox" ? replay ? "Replay" : "Live" : replay ? "Latest" : "Go live");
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
  const running = mode === "sandbox" && activeAnalysis?.key === sandboxInputs(node).key ? activeAnalysis : null;
  const side = node.turn === "w" ? "White" : "Black";
  const player = mode === "live" ? live?.players?.[side.toLowerCase()]?.name : names[prefs[side.toLowerCase()]];
  let message = running?.message || result?.model_error || "";
  if (!message && mode === "live") {
    if (!connected) message = "Reconnecting to the public feed";
    else if (node.refreshing || live.feedPending) message = "Refreshing · showing results for this position";
  }
  const outcome = displayedResult(node);
  if (!message && outcome && mode === "live" && p) message = "Recorded forecast · No subsequent move to score";
  if (!message && p && best) message = p.uci === best.uci ? "Model and Stockfish agree" : "Model and Stockfish prefer different moves";
  const terminal = outcome === "1/2-1/2" ? "Draw" : outcome === "1-0" ? "White wins" : "Black wins";
  text("forecast-title", outcome ? "Final position" : "Candidate moves");
  text("analysis-context", outcome ? (node.check && !node.legal.length && outcome !== "1/2-1/2" ? "Checkmate · " : "") + terminal :
    [player && player !== side ? `${player} to move` : `${side} to move`, result?.source].filter(Boolean).join(" · "));
  text("analysis-progress", message);
  el("analysis-progress").classList.toggle("working", !!request && !!running);
  el("analysis-progress").classList.toggle("warning", !!running?.error || !!result?.model_error);
  el("analyze-now").hidden = mode !== "sandbox" || !!node.result;
  el("analyze-now").disabled = !!request && !!running;
  text("analyze-now", running?.error ? "Retry" : "Analyze");
  text("model-san", p?.san ?? "—");
  text("compact-model", p?.san ?? "—");
  text("compact-engine", best?.san ?? "—");
  text("model-pct", p ? percent(p.probability) + " likelihood" : running && !running.error && prefs.human ? "Forecast pending" : "Forecast unavailable");
  text("engine-san", best?.san ?? "—");
  text("engine-cp", best ? evalText(best) + " · White perspective" : running && !running.error ? "Evaluation pending" : "Evaluation unavailable");
  for (const [id, item] of [["explore-model", p], ["explore-engine", best]]) {
    const action = el(id);
    action.dataset.uci = item?.uci || "";
    action.disabled = !item?.uci;
    action.title = item ? "Explore " + item.san + " in Sandbox" : "Analysis unavailable";
  }
  const compare = el("contrast");
  compare.hidden = mode !== "live" || !node.played;
  const {rank, probability: playedProbability} = compare.hidden ? {} : playedComparison(node, result, live.scorecard?.records, prefs.policy);
  if (!compare.hidden && changed("comparison", [keyFor(node), node.played, prefs.policy, rank, playedProbability])) {
    const model = prefs.policy.toUpperCase();
    const detail = rank === 1 ? model + "’s first choice" : rank ? model + " choice #" + rank : "No verified " + model + " rank";
    const comparison = Number.isFinite(playedProbability) ? detail + " · " + percent(playedProbability) : detail;
    compare.replaceChildren(nodeElement("strong", "Played " + node.played.san), nodeElement("span", comparison));
  }
  text("rank-label", prefs.policy === "v1" ? "V1 predictions" : "DSC predictions");
  const linesByMove = new Map(engine.map((line) => [line.uci, line]));
  const shown = human.slice(0, prefs.suggestions);
  el("ranked-head").hidden = !shown.length;
  const review = mode === "live" && live.result && live.result !== "*" && live.nodes[live.review];
  el("replay-forecast").hidden = (!!p && !outcome) || !review || review.id === node.id || !analysisFor(review)?.[prefs.policy]?.length;
  if (changed("predictions", [board.state?.key, prefs.policy, shown.map((row) => [row.uci, row.san, row.probability])])) {
    if (el("predictions").matches(":hover") || el("predictions").contains(document.activeElement)) board.setPreview(null);
    el("predictions").replaceChildren(...shown.map((row, index) => {
      const action = button(null, () => addLine([row.uci]), "prediction");
      action.title = "Explore " + row.san + " in Sandbox";
      const label = nodeElement("span");
      label.append(nodeElement("span", String(index + 1), "rank"), nodeElement("span", row.san, "prediction-san"));
      const prob = nodeElement("span", null, "prob-cell"), track = nodeElement("span", null, "prob-track"), fill = nodeElement("span");
      fill.style.setProperty("--fill", (row.probability * 100) + "%");
      track.append(fill); prob.append(track, nodeElement("span", percent(row.probability)));
      action.append(label, prob, nodeElement("span", null, "line-score"));
      previewButton(action, row.uci);
      return action;
    }));
  }
  for (const [index, label] of el("predictions").querySelectorAll(".line-score").entries()) {
    const line = linesByMove.get(shown[index].uci);
    const score = evalText(line);
    label.title = line ? "Stockfish after this move · White perspective" : "Explore the move to analyze its position";
    if (label.textContent !== score) label.textContent = score;
  }
  el("predictions-empty").hidden = human.length > 0;
  text("predictions-empty", running && !running.error && prefs.human ? "Waiting for a forecast for this position." :
    mode === "sandbox" && !prefs.human ? "Human forecasts are disabled in Sandbox settings." : "No forecast for the selected position.");
  text("engine-depth", best?.depth ? "Depth " + best.depth : "");
  const continuations = engine.slice(0, prefs.lines);
  if (changed("continuations", [board.state?.key, continuations])) el("continuations").replaceChildren(...continuations.map((line) => {
    const item = nodeElement("div", null, "continuation");
    const moves = nodeElement("div", null, "pv");
    for (const [index, move] of (line.pv || []).slice(0, 7).entries()) {
      const choice = button(move.san, () => addLine(line.pv.slice(0, index + 1).map((step) => step.uci)));
      choice.title = "Explore through " + move.san;
      if (!index) previewButton(choice, line.uci);
      moves.append(choice);
    }
    item.append(nodeElement("span", evalText(line), "value"), moves);
    if (line.pv?.length) item.append(button("Play line", () => addLine(line.pv.map((move) => move.uci)), "quiet"));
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
  const contents = Object.values(tree.nodes).map((node) => [node.id, node.children, node.move, node.name, node.comment, node.nags, node.comparison]);
  const scroller = el("move-tree");
  const canName = mode === "sandbox" && currentNode.parent != null;
  el("rename-branch").hidden = !canName;
  text("rename-branch", currentNode.name ? "Rename branch" : "Name branch");
  if (!changed("move-tree", [namespace(), contents])) {
    markCurrentMove(scroller, currentNode);
    return;
  }
  const scroll = scroller.scrollTop;
  const focused = scroller.contains(document.activeElement) ? document.activeElement.dataset.node : null;
  const ancestry = new Set();
  for (let node = currentNode; node; node = tree.nodes[node.parent]) ancestry.add(node.id);
  function build(parent, first) {
    const list = nodeElement("div", null, "move-list");
    let turn = null, variations = [];
    for (let name = first, branch = !!first && first !== parent.children[0]; name; ) {
      const node = tree.nodes[name];
      if (!turn || node.move.side === "w") {
        turn = nodeElement("div", null, "turn-row");
        turn.append(nodeElement("span", node.move.number + ".", "turn-number"));
        list.append(turn);
      }
      const move = button(node.move.san, () => navigate(node.id));
      move.dataset.node = node.id;
      move.dataset.side = node.move.side;
      const scored = mode === "live" && parent.played?.uci === node.move.uci && parent.comparison;
      if (scored) move.dataset.scored = scored.hit ? "hit" : "miss";
      move.title = [node.name, node.comment, scored ? scored.hit ? "V1 predicted this move" : `V1 rank #${scored.rank}` : ""]
        .filter(Boolean).join(" · ") || `Go to ${node.move.number} ${node.move.san}`;
      turn.append(move);
      if (!branch) {
        for (const alt of parent.children.filter((id) => id !== name)) {
          const branchKey = keyFor(tree.nodes[alt]);
          const variation = nodeElement("details", null, "branch");
          variation.open = ancestry.has(alt) || branchOpen.has(branchKey);
          variation.addEventListener("toggle", () => variation.open ? branchOpen.add(branchKey) : branchOpen.delete(branchKey));
          variation.append(nodeElement("summary", tree.nodes[alt].name || "Variation · " + tree.nodes[alt].move.san), build(parent, alt));
          variations.push(variation);
        }
      }
      parent = node;
      name = node.children[0];
      branch = false;
      if (!name || node.move.side === "b") {
        list.append(...variations);
        variations = [];
        turn = null;
      }
    }
    return list;
  }
  scroller.replaceChildren(tree.nodes[tree.root_id].children.length ? build(tree.nodes[tree.root_id], tree.nodes[tree.root_id].children[0])
    : nodeElement("p", "Play a move to begin a variation.", "empty"));
  scroller.scrollTop = scroll;
  if (focused) scroller.querySelector(`[data-node="${CSS.escape(focused)}"]`)?.focus({preventScroll: true});
  markCurrentMove(scroller, currentNode, true);
}

function markCurrentMove(scroller, node, rebuilt = false) {
  if (!changed("selected-move", [namespace(), node.id, selectedTab]) && !rebuilt) return;
  const previous = scroller.querySelector(".current");
  previous?.classList.remove("current");
  previous?.removeAttribute("aria-current");
  const active = scroller.querySelector(`[data-node="${CSS.escape(node.id)}"]`);
  if (!active) return;
  active.classList.add("current");
  active.setAttribute("aria-current", "step");
  for (let detail = active.closest("details"); detail; detail = detail.parentElement.closest("details")) detail.open = true;
  if (selectedTab !== "moves") return;
  const bounds = scroller.getBoundingClientRect(), selected = active.getBoundingClientRect();
  if (selected.bottom > bounds.bottom) scroller.scrollTop += selected.bottom - bounds.bottom + 5;
  else if (selected.top < bounds.top) scroller.scrollTop -= bounds.top - selected.top + 5;
}

function renderAccuracy() {
  if (!changed("accuracy", [mode, live?.round_id, live?.scorecard])) return;
  renderScorecard(el("accuracy"), mode === "live" ? live : null, (id) => navigate(id));
}

function graph() {
  const tree = study(), canvas = el("graph"), height = canvas.clientHeight, width = canvas.clientWidth;
  if (!tree || !width) return;
  const path = [];
  let node = current();
  while (node) { path.unshift(node); node = tree.nodes[node.parent]; }
  node = current();
  while (node && nextNode(node)) { node = tree.nodes[nextNode(node)]; path.push(node); }
  const scores = path.map((item) => analysisFor(item)?.engine?.[0]);
  if (!changed("graph", [namespace(), width, height, prefs.theme, current()?.id, path.map((item, index) => [item.id, item.ply, evalText(scores[index])])])) return;
  const ratio = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio);
  const styles = getComputedStyle(document.documentElement);
  const left = 30, right = width - 10, top = 8, bottom = height - 20;
  const extent = Math.max(1, ...scores.map((score) => score?.mate != null ? 8 : Math.abs(score?.centipawns || 0) / 100));
  const limit = Math.min(8, Math.ceil(extent));
  const y = (value) => top + (limit - Math.max(-limit, Math.min(limit, value))) * (bottom - top) / (2 * limit);
  const x = (index) => left + index * (right - left) / Math.max(1, path.length - 1);
  ctx.font = "12px Segoe UI, sans-serif"; ctx.fillStyle = styles.getPropertyValue("--quiet"); ctx.strokeStyle = styles.getPropertyValue("--line");
  for (const value of [limit, 0, -limit]) {
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
    ctx.fillText(value > 0 ? "+" + value : value, 2, y(value) + 4);
  }
  graphPoints = path.map((item, i) => ({id: item.id, x: x(i), line: scores[i], ply: item.ply}));
  const evaluated = graphPoints.filter((item) => item.line && evalText(item.line) !== "—");
  el("graph-empty").hidden = evaluated.length > 0;
  if (!path.length) return;
  let previous = null;
  for (const point of graphPoints) {
    if (!point.line || evalText(point.line) === "—") { previous = null; continue; }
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

function adjacentDisagreement(direction) {
  const node = current();
  if (!node) return null;
  const candidates = direction < 0 ? [...graphPoints].reverse() : graphPoints;
  return candidates.find((point) => {
    if ((point.ply - node.ply) * direction <= 0) return false;
    const analysis = analysisFor(study().nodes[point.id]);
    const model = analysis?.[prefs.policy]?.[0]?.uci, engine = analysis?.engine?.[0]?.uci;
    return model && engine && model !== engine;
  })?.id;
}

function render() {
  const boardState = current();
  const badge = el("feed-state");
  let state = !connected ? "Reconnecting" : live?.feedPending ? "Refreshing" : live?.result && live.result !== "*" ? "Match replay" : live?.round && live?.phase !== "off hours" ? "Public feed" : "Awaiting game";
  if (mode === "sandbox") state = sandbox.manual ? "Manual · unscored" : "Sandbox";
  badge.className = "badge " + (mode === "live" && !connected ? "error" : state === "Public feed" ? "live" : "neutral");
  text("feed-state", state);
  const result = live?.result === "1/2-1/2" ? "½–½" : live?.result;
  text("event-label", mode === "sandbox" ? "Analysis studio" : live?.headers?.Event || "World Chess Championship");
  text("workspace-title", mode === "sandbox" ? sandbox.name || "Sandbox analysis" : "Human Chess Predictor");
  el("game-label").hidden = mode !== "live" || !live?.round;
  text("game-label", live?.round ? "Game " + live.round : "");
  el("game-result").hidden = mode !== "live" || !result || result === "*";
  text("game-result", result === "½–½" ? "½–½ Draw" : result === "1-0" ? "1–0 White wins" : result === "0-1" ? "0–1 Black wins" : "");
  el("mode-live").setAttribute("aria-pressed", mode === "live");
  el("mode-sandbox").setAttribute("aria-pressed", mode === "sandbox");
  el("nav-review").setAttribute("aria-current", mode === "live" && selectedTab === "accuracy" && !focusBoard ? "page" : "false");
  el("manual-entry").disabled = !live?.round_id;
  el("manual-form").hidden = mode !== "sandbox" || !sandbox.manual;
  el("annotation").setAttribute("aria-pressed", annotated);
  el("annotation-tools").hidden = !annotated;
  for (const name of ["moves", "lines", "accuracy"]) el("tab-" + name).setAttribute("aria-pressed", selectedTab === name);
  el("moves-body").hidden = selectedTab !== "moves";
  el("lines-body").hidden = selectedTab !== "lines";
  el("accuracy").hidden = selectedTab !== "accuracy";
  el("board-load").hidden = !!boardState;
  if (!boardState) {
    text("board-load", "Game feed unavailable");
    text("analysis-context", "Waiting for the public feed.");
    return;
  }
  renderBoard();
  renderForecast();
  renderAccuracy();
  moveTree();
  graph();
  el("moment-prev").disabled = !adjacentDisagreement(-1);
  el("moment-next").disabled = !adjacentDisagreement(1);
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
  if (id !== current()?.id) stopAnalysis();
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

function copyPublicPositions(source) {
  return Object.fromEntries(Object.entries(source.nodes).map(([id, node]) => {
    const {analysis: _analysis, comparison: _comparison, played: _played, refreshing: _refreshing, ...position} = node;
    position.children = [...node.children];
    return [id, position];
  }));
}

function sandboxFromLive(atPosition) {
  const source = live;
  if (!source) return false;
  const sourceId = source.round_id || "start";
  const nodes = copyPublicPositions(source);
  const existing = sandbox?.scope === sourceId ? sandbox : studies.get(sourceId)?.sandbox;
  if (existing && existing.root === source.root && !Object.entries(nodes).some(([id, node]) => {
    const retained = existing.nodes[id];
    return retained && (retained.fen !== node.fen || JSON.stringify(lineTo(retained, existing)) !== JSON.stringify(lineTo(node, source)));
  })) {
    if (sandbox && sandbox !== existing) archiveStudy();
    sandbox = existing;
    for (const [id, node] of Object.entries(nodes)) {
      const branches = sandbox.nodes[id]?.children || [];
      sandbox.nodes[id] = {...sandbox.nodes[id], ...node, children: [...new Set([...node.children, ...branches])]};
    }
    sandboxCursor = atPosition ? liveCursor : studies.get(sourceId)?.cursor || sandbox.anchor;
    if (atPosition) sandbox.anchor = liveCursor;
    useLiveProfiles(source);
    storeWork();
    return true;
  }
  archiveStudy();
  sandbox = {root: source.root, root_id: source.root_id, scope: existing ? crypto.randomUUID() : sourceId,
    name: source.round ? `Game ${source.round} sandbox` : "Sandbox analysis", headers: {...source.headers}, nodes,
    anchor: liveCursor, ratings: championshipRatings()};
  sandboxCursor = liveCursor;
  useLiveProfiles(source);
  storeWork();
  return true;
}

function openManual() {
  if (!live?.round_id) return;
  const scope = "manual-" + live.round_id;
  const savedStudy = sandbox?.scope === scope ? {sandbox, cursor: sandboxCursor} : studies.get(scope);
  archiveStudy();
  sandbox = savedStudy?.sandbox || {root: live.root, root_id: live.root_id, scope, manual: true, anchor: live.latest,
    name: "Game " + live.round + " manual entry", headers: {...live.headers, Result: "*"},
    nodes: copyPublicPositions(live), ratings: championshipRatings()};
  sandboxCursor = savedStudy?.cursor || sandbox.anchor;
  useLiveProfiles(live);
  stopAnalysis();
  switchMode("sandbox");
  storeWork();
  showNotice("Manual moves are saved locally. The public feed and its official scores continue independently.");
}

function useLiveProfiles(source) {
  if (source.players.white?.key && source.players.black?.key) {
    prefs.white = source.players.white.key;
    prefs.black = source.players.black.key;
    applyPrefs();
  }
}

function archiveStudy() {
  if (sandbox) studies.set(sandbox.scope, {sandbox, cursor: sandboxCursor});
}

function openFiles() {
  const options = new Map(studies);
  if (sandbox) options.set(sandbox.scope, {sandbox, cursor: sandboxCursor});
  const picker = el("saved-studies");
  picker.replaceChildren(new Option("Choose a study", ""), ...[...options].reverse().map(([scope, entry]) =>
    new Option(entry.sandbox.name || entry.sandbox.headers?.Event || "Sandbox study", scope)));
  el("studies-field").hidden = !options.size;
  text("file-error", "");
  el("file-dialog").showModal();
}

function goLive() {
  if (!live?.round_id) return;
  stopAnalysis();
  mode = "live";
  navigate(live.latest, true);
}

function switchMode(target, fromPosition = false) {
  if (target === "live" && !live && mode !== "live") {
    showNotice("Waiting for the public feed. Your study is still open.");
    return false;
  }
  if (target === "sandbox" && (!sandbox || fromPosition) && !sandboxFromLive(fromPosition)) {
    openFiles();
    return false;
  }
  if (target !== mode || fromPosition) stopAnalysis();
  mode = target;
  if (target === "sandbox" && !sandbox.nodes[sandboxCursor]) sandboxCursor = sandbox.anchor;
  render();
  if (!fromPosition) scheduleAnalysis();
  return true;
}

async function addLine(moves) {
  if (busy || !current() || !moves.length || !current().legal.includes(moves[0])) return;
  if (mode === "live" && !switchMode("sandbox", true)) return;
  const node = current(), tree = sandbox, start = exactPosition(tree, node);
  busy = true;
  stopAnalysis();
  try {
    const body = {root: tree.root, moves: lineTo(node, tree)};
    const positions = moves.length === 1 ? [await post("/api/move", {...body, move: moves[0]})] :
      (await post("/api/line", {...body, line: moves})).positions;
    let parent = node;
    let index = 0;
    for (; index < positions.length; index++) {
      const existing = parent.children.find((key) => tree.nodes[key].move.uci === positions[index].move.uci);
      if (!existing) break;
      parent = tree.nodes[existing];
    }
    if (Object.keys(tree.nodes).length + positions.length - index > 1_600) throw Error("Export this study before adding more positions.");
    for (const position of positions.slice(index)) {
      const id = "branch-" + crypto.randomUUID();
      tree.nodes[id] = {...position, id, parent: parent.id, clocks: parent.clocks, clock_inherited: !!parent.clocks};
      parent.children = [...parent.children, id];
      parent = tree.nodes[id];
    }
    showNotice();
    if (mode === "sandbox" && sandbox === tree && current() && start === exactPosition(tree, current())) navigate(parent.id);
    else storeWork();
  } catch (error) {
    showNotice(error.message);
    scheduleAnalysis();
  } finally {
    busy = false;
  }
}

function scheduleAnalysis(force = false) {
  const node = current();
  if (mode !== "sandbox" || !node || node.result || (!prefs.automatic && !force)) return;
  const {position, engineKey, forecastKey, key, payload} = sandboxInputs(node);
  const needEngine = force || !engineResults.has(engineKey);
  const needForecast = prefs.human && (force || !forecastResults.has(forecastKey));
  if ((!needEngine && !needForecast) || (request && activeAnalysis?.key === key)) return;
  stopAnalysis();
  const controller = new AbortController();
  request = controller;
  activeAnalysis = {key, message: needEngine ? "Evaluating with Stockfish…" : "Generating human forecast…"};
  renderBoard();
  renderForecast();
  const stillCurrent = () => request === controller && mode === "sandbox" && sandboxInputs(current()).key === key;

  async function fetchAnalysis(path, body, retries = 24) {
    for (let attempt = 0; stillCurrent(); attempt++) {
      try {
        const result = await post(path, body, controller.signal);
        if (result.fen !== node.fen || (node.position_key && result.position_key !== node.position_key)) {
          throw Error("Analysis returned a different position. Retry to analyze this board.");
        }
        return result;
      } catch (error) {
        if (!stillCurrent()) return null;
        if (error.status !== 409 || attempt >= retries) throw error;
        if (attempt === 4) {
          activeAnalysis.message = "Waiting for the previous search to finish…";
          renderForecast();
        }
        await new Promise((resolve) => setTimeout(resolve, attempt < 4 ? 80 * (attempt + 1) : Math.min(1800, 320 * (attempt - 2))));
      }
    }
    return null;
  }

  async function analyze() {
    try {
      if (needEngine) {
        if (!engineResults.has(engineKey)) {
          if (!quickResults.has(position)) {
            const quick = await fetchAnalysis("/api/quick-eval", {root: payload.root, moves: payload.moves}, 2).catch(() => null);
            if (!stillCurrent()) return;
            if (quick?.engine?.length) remember(quickResults, position, quick);
          }
          if (quickResults.has(position)) {
            activeAnalysis.message = "Quick Stockfish evaluation · refining…";
            renderBoard();
            renderForecast();
          }
        }
        const engine = await fetchAnalysis("/api/analyze", {...payload, predict: false});
        if (!engine || !stillCurrent()) return;
        remember(engineResults, engineKey, engine);
      }
      if (needForecast) {
        activeAnalysis = {key, message: "Generating human forecast…"};
        render();
        const result = await fetchAnalysis("/api/analyze", {...payload, predict: true});
        if (!result || !stillCurrent()) return;
        if (result.model_error) throw Error(result.model_error);
        const humanWdl = result.wdl_source === "Human outcome model";
        remember(forecastResults, forecastKey, {v1: result.v1, dsc: result.dsc, profile: result.profile, device: result.device,
          wdl: humanWdl ? result.wdl : null, wdl_source: humanWdl ? result.wdl_source : null});
      }
      request = activeAnalysis = null;
    } catch (error) {
      if (!stillCurrent()) return;
      request = null;
      activeAnalysis = {key, message: error.message, error: true};
    }
    render();
  }
  controller.timer = setTimeout(analyze, needEngine ? 40 : 165);
}

function championshipRatings() {
  return Object.fromEntries(Object.values(live?.players || {}).filter((player) => player.key && player.rating).map((player) => [player.key, player.rating]));
}

async function readLive() {
  try {
    const response = await fetch("/api/live", {cache: "no-store", headers: etag ? {"If-None-Match": etag} : {}});
    if (response.status !== 304) {
      const incoming = await response.json();
      if (!response.ok) throw Error(incoming.error || "The championship journal is unavailable.");
      const data = refreshLive(live, incoming);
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
      feedDisconnectedAt = null;
      if (mode === "live") render();
    } else if (!connected) {
      connected = true;
      feedDisconnectedAt = null;
      if (mode === "live") render();
    }
  } catch {
    if (connected) feedDisconnectedAt = Date.now() / 1000;
    connected = false;
    if (mode === "live") render();
  }
  const followingGame = mode === "live" && follow && live?.round_id && live.result === "*";
  setTimeout(readLive, document.hidden ? 12000 : followingGame ? 1000 : 3500);
}

function applyPrefs() {
  document.documentElement.dataset.theme = prefs.theme;
  document.documentElement.dataset.palette = prefs.palette;
  document.documentElement.dataset.pieces = prefs.pieces;
  document.querySelector('meta[name="theme-color"]').content = prefs.theme === "light" ? "#f4f2e9" : "#101712";
  document.documentElement.style.setProperty("--board-scale", prefs.size / 100);
  el("theme").title = prefs.theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
  for (const [id, key] of Object.entries({"policy": "policy", "suggestions": "suggestions", "budget": "budget",
    "line-count": "lines", "white-profile": "white", "black-profile": "black", "palette": "palette", "piece-style": "pieces", "board-size": "size"})) {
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
function toggleFocus() {
  focusBoard = !focusBoard;
  el("workspace").classList.toggle("focus-board", focusBoard);
  el("focus-board").setAttribute("aria-pressed", focusBoard);
}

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
    children: node.children, move: node.move, comment: [node.name, node.comment].filter(Boolean).join("\n"),
    starting_comment: node.starting_comment, nags: node.nags, annotations: drawingsFor(node),
  }]));
  return (await post("/api/export", {root: tree.root, root_id: tree.root_id, headers: tree.headers, nodes})).pgn;
}

for (const [id, callback] of Object.entries({
  "mode-live": () => { if (selectedTab === "accuracy") selectedTab = "moves"; switchMode("live"); window.scrollTo(0, 0); },
  "mode-sandbox": () => { switchMode("sandbox"); window.scrollTo(0, 0); },
  first: () => navigate(study()?.root_id), prev: previous, next, last: latest,
  "go-live": goLive,
  "nav-review": () => {
    if (!switchMode("live")) return;
    if (focusBoard) toggleFocus();
    selectedTab = "accuracy"; render();
    el("tab-accuracy").focus(); el("accuracy").scrollIntoView({block: "nearest"});
  },
  "replay-forecast": () => navigate(live?.review),
  "manual-entry": openManual, "focus-board": toggleFocus,
  "player-analysis": () => openPlayerAnalysis(el("player-dialog")),
  reset: () => navigate(mode === "live" ? live?.latest : sandbox?.anchor, mode === "live"),
  flip: toggleFlip, annotation: toggleNotes, "clear-notes": () => { notes[keyFor()] = []; storeWork(); renderBoard(); },
  "analyze-now": () => scheduleAnalysis(true), "open-settings": () => el("settings-dialog").showModal(),
  "open-file": openFiles,
  "open-status": async () => {
    text("status-message", "Loading status…");
    el("status-dialog").showModal();
    try {
      const response = await fetch("/api/supervisor", {cache: "no-store"});
      if (!response.ok) throw Error("Championship status is unavailable.");
      const status = await response.json();
      text("status-message", [status.round && "Game " + status.round, status.message].filter(Boolean).join(" · "));
    } catch {
      text("status-message", "Championship status is unavailable.");
    }
  },
  shortcuts: () => el("help-dialog").showModal(),
  "tab-moves": () => { selectedTab = "moves"; render(); },
  "tab-lines": () => { selectedTab = "lines"; render(); },
  "tab-accuracy": () => { selectedTab = "accuracy"; render(); },
  "moment-prev": () => navigate(adjacentDisagreement(-1)),
  "moment-next": () => navigate(adjacentDisagreement(1)),
  "rename-branch": () => {
    if (mode !== "sandbox" || !current()?.parent) return;
    const dialog = el("branch-dialog");
    dialog.dataset.position = keyFor();
    el("branch-name").value = current().name || "";
    dialog.showModal();
  },
  "copy-position": async () => {
    if (!current()) return;
    try {
      await navigator.clipboard.writeText(current().fen);
      showNotice("FEN copied to clipboard.");
    } catch {
      el("file-kind").value = "fen";
      el("file-text").value = current().fen;
      openFiles();
      el("file-text").select();
    }
  },
  theme: () => { prefs.theme = prefs.theme === "dark" ? "light" : "dark"; applyPrefs(); render(); },
  fullscreen: async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (el("board-frame").requestFullscreen) await el("board-frame").requestFullscreen();
      else showNotice("This browser does not support board fullscreen.");
    } catch (error) { showNotice(error.message); }
  },
})) el(id).addEventListener("click", callback);

el("manual-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (mode !== "sandbox" || !sandbox.manual || !current()) return;
  const field = el("manual-move"), formButton = el("manual-submit"), start = boardKey(current());
  const notation = field.value.trim();
  if (!notation || formButton.disabled) return;
  formButton.disabled = true;
  try {
    const {uci} = await post("/api/parse-move", {root: sandbox.root, moves: lineTo(current()), notation});
    if (mode === "sandbox" && current() && boardKey(current()) === start) {
      field.value = "";
      await addLine([uci]);
    }
  } catch (error) {
    showNotice(error.message);
  } finally {
    formButton.disabled = false;
  }
});

for (const id of ["explore-model", "explore-engine"]) {
  const pick = el(id);
  pick.addEventListener("click", () => addLine([pick.dataset.uci]));
  for (const event of ["mouseenter", "focus"]) pick.addEventListener(event, () => board.setPreview(pick.dataset.uci || null));
  for (const event of ["mouseleave", "blur"]) pick.addEventListener(event, () => board.setPreview(null));
}

el("branch-form").addEventListener("submit", (event) => {
  if (event.submitter?.value !== "save" || mode !== "sandbox" || el("branch-dialog").dataset.position !== keyFor()) return;
  current().name = el("branch-name").value.trim();
  storeWork();
  render();
});

el("promotion-dialog").addEventListener("close", () => {
  resolvePromotion?.(null);
  resolvePromotion = null;
});

for (const [id, key, numeric, refresh] of [
  ["policy", "policy", false, false], ["suggestions", "suggestions", true, false], ["budget", "budget", true, true],
  ["line-count", "lines", true, true], ["white-profile", "white", false, true], ["black-profile", "black", false, true],
  ["palette", "palette", false, false], ["piece-style", "pieces", false, false], ["board-size", "size", true, false],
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
  const action = el("import");
  if (action.disabled) return;
  action.disabled = true;
  try {
    const kind = el("file-kind").value;
    const tree = await post("/api/import", {kind, text: el("file-text").value});
    stopAnalysis();
    archiveStudy();
    const event = tree.headers?.Event;
    sandbox = {...tree, scope: "import-" + crypto.randomUUID(), anchor: tree.root_id, ratings: championshipRatings(),
      name: event && event !== "?" ? event : kind === "fen" ? "Imported position" : "Imported game"};
    sandboxCursor = tree.root_id;
    storeWork();
    el("file-dialog").close();
    switchMode("sandbox");
  } catch (error) { text("file-error", error.message); }
  finally { action.disabled = false; }
});
el("saved-studies").addEventListener("change", (event) => {
  const scope = event.target.value;
  const saved = scope === sandbox?.scope ? {sandbox, cursor: sandboxCursor} : studies.get(scope);
  if (!saved?.sandbox?.nodes[saved.sandbox.anchor]) return;
  stopAnalysis();
  archiveStudy();
  sandbox = saved.sandbox;
  sandboxCursor = saved.cursor;
  el("file-dialog").close();
  switchMode("sandbox");
  storeWork();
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
  const node = study()?.nodes[point.id];
  text("graph-caption", node ? (node.move?.san || "Start") + " · " + (point.line ? evalText(point.line) : "No evaluation") : "White perspective");
});
el("graph").addEventListener("pointerleave", () => text("graph-caption", "White perspective · click to navigate"));
el("graph").addEventListener("click", (event) => {
  const x = event.clientX - el("graph").getBoundingClientRect().left;
  const point = graphPoints.reduce((best, item) => Math.abs(x - item.x) < Math.abs(x - best.x) ? item : best, {x: Infinity});
  if (point.id) navigate(point.id);
});
new ResizeObserver(graph).observe(el("graph"));

document.addEventListener("fullscreenchange", () => {
  const full = document.fullscreenElement === el("board-frame");
  el("fullscreen").title = full ? "Exit board fullscreen" : "Fullscreen board";
  el("fullscreen").setAttribute("aria-pressed", full);
});

document.addEventListener("keydown", (event) => {
  if (document.querySelector("dialog[open]") || event.target.matches("input,textarea,select,[contenteditable]") || event.altKey || event.metaKey) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  const action = event.ctrlKey ? {z: previous, y: next}[key] : {
    ArrowLeft: previous, ArrowRight: next, Home: () => navigate(study()?.root_id), End: latest,
    f: toggleFlip, r: () => el("reset").click(), a: toggleNotes, l: () => switchMode("live"), s: () => switchMode("sandbox"),
    d: toggleFocus,
    "?": () => el("help-dialog").showModal(),
  }[key];
  if (action) { event.preventDefault(); action(); }
});

applyPrefs();
readLive();
setInterval(() => {
  if (mode === "live" && follow && live?.live_clock && !document.hidden) renderClocks();
}, 250);
