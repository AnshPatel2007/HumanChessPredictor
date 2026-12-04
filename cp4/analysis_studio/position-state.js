const ANALYSIS_ARRAYS = ["engine", "v1", "dsc", "wdl"];

export function lineTo(node, tree) {
  const moves = [];
  for (let current = node; current?.parent != null; current = tree.nodes[current.parent]) {
    moves.push(current.move.uci);
  }
  return moves.reverse();
}

export function exactPosition(tree, node) {
  return node.position_key || JSON.stringify([tree.root, lineTo(node, tree), node.fen]);
}

export function clockReading(recorded, estimate, now, disconnectedAt = null) {
  const baseline = {seconds: Math.round(recorded), state: "recorded"};
  if (!estimate) return baseline;
  const {anchor_epoch: anchor, last_snapshot_epoch: snapshot, stale_after_seconds: staleAfter} = estimate;
  if (![anchor, snapshot, staleAfter, now].every(Number.isFinite) || snapshot < anchor || staleAfter <= 0) return baseline;
  const deadline = Math.min(snapshot + staleAfter, disconnectedAt ?? Infinity);
  const elapsed = Math.max(0, Math.min(now, deadline) - anchor);
  return {seconds: Math.max(0, Math.ceil(recorded - elapsed)),
    state: now >= deadline ? "stale" : "estimated"};
}

export function playedComparison(node, analysis, records, policy) {
  if (!node.played) return {};
  const receipt = records?.find((row) => row.node === node.id && row.position_key === node.position_key &&
    row.played_uci === node.played.uci);
  const matched = !!receipt?.committed_at && analysis?.recorded_at === receipt.committed_at;
  return {
    rank: policy === "v1" ? node.comparison?.rank : matched ? receipt.comparison?.[policy]?.rank : null,
    probability: matched ? analysis[policy]?.find((move) => move.uci === node.played.uci)?.probability : null,
  };
}

function compatible(previous, current) {
  if (previous == null || current == null) return true;
  if (Array.isArray(previous) || Array.isArray(current)) return JSON.stringify(previous) === JSON.stringify(current);
  if (typeof previous !== "object" || typeof current !== "object") return previous === current;
  return Object.keys(current).every((key) => compatible(previous[key], current[key]));
}

function knownFields(previous, current) {
  const merged = {...previous};
  for (const [key, value] of Object.entries(current || {})) {
    if (value != null) merged[key] = value;
  }
  return merged;
}

function playerContext(players) {
  return Object.fromEntries(Object.entries(players || {}).map(([side, player]) => [
    side, {key: player.key, rating: player.rating, score: player.score},
  ]));
}

function samePosition(previous, current, oldNode, newNode) {
  if (oldNode.fen !== newNode.fen || previous.root !== current.root) return false;
  if (oldNode.position_key && newNode.position_key) return oldNode.position_key === newNode.position_key;
  return JSON.stringify(lineTo(oldNode, previous)) === JSON.stringify(lineTo(newNode, current));
}

function recordedAnalysis(previous, current) {
  if (!previous) return {analysis: current, refreshing: false};
  const analysis = {...previous, ...current};
  let refreshing = !current;
  for (const key of ANALYSIS_ARRAYS) {
    if (previous[key]?.length && !current?.[key]?.length) {
      analysis[key] = previous[key];
      refreshing = true;
    }
  }
  const partialOutcome = previous.wdl?.length && previous.wdl_source === "Human outcome model" && current?.wdl_source !== previous.wdl_source;
  if (analysis.wdl === previous.wdl || partialOutcome) {
    analysis.wdl = previous.wdl;
    analysis.wdl_source = previous.wdl_source;
    refreshing ||= !!partialOutcome;
  }
  if (!analysis.recorded_at) analysis.recorded_at = previous.recorded_at;
  return {analysis, refreshing};
}

export function refreshLive(previous, incoming) {
  if (!previous?.round_id) return incoming;
  if (!incoming.round_id) {
    return {...previous, feedPending: true, message: incoming.message, next_round: incoming.next_round};
  }
  if (previous.round_id !== incoming.round_id ||
      !compatible(previous.pipeline, incoming.pipeline) ||
      !compatible(playerContext(previous.players), playerContext(incoming.players))) return incoming;

  const players = {};
  for (const side of ["white", "black"]) {
    players[side] = knownFields(previous.players?.[side], incoming.players?.[side]);
    if (!incoming.players?.[side]?.key && previous.players?.[side]?.key) players[side].name = previous.players[side].name;
  }
  const nodes = {};
  for (const [id, node] of Object.entries(incoming.nodes)) {
    const before = previous.nodes[id];
    const committed = node.comparison?.committed_at;
    const replaced = node.comparison?.forecast_verified === false || (committed && before?.analysis?.recorded_at !== committed);
    if (!before || replaced || !samePosition(previous, incoming, before, node) || !compatible(before.clocks, node.clocks)) {
      nodes[id] = node;
      continue;
    }
    nodes[id] = {...node, clocks: knownFields(before.clocks, node.clocks), ...recordedAnalysis(before.analysis, node.analysis)};
  }
  return {...incoming, nodes, players, pipeline: knownFields(previous.pipeline, incoming.pipeline)};
}

export function cachedAnalysis(node, engine, forecast) {
  if (!engine && !forecast) return null;
  return {fen: node.fen, source: "Sandbox analysis", engine: engine?.engine || [], v1: forecast?.v1 || [],
          dsc: forecast?.dsc || [], wdl: forecast?.wdl || engine?.wdl,
          wdl_source: forecast?.wdl_source || engine?.wdl_source, device: forecast?.device, profile: forecast?.profile};
}
