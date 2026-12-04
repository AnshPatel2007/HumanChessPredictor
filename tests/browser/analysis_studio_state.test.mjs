import assert from "node:assert/strict";
import test from "node:test";
import {cachedAnalysis, clockReading, playedComparison, refreshLive} from "../../cp4/analysis_studio/position-state.js";

const analysis = {fen: "exact FEN", engine: [{centipawns: -20}], v1: [{uci: "e2e4"}], dsc: [{uci: "d2d4"}],
  wdl: [.06, .78, .16], wdl_source: "Human outcome model", recorded_at: "2026-12-03T16:00:00Z"};

test("a live clock counts from first receipt, holds when stale and never goes below zero", () => {
  const estimate = {anchor_epoch: 100, last_snapshot_epoch: 130, stale_after_seconds: 45};
  assert.deepEqual(clockReading(90, estimate, 140), {seconds: 50, state: "estimated"});
  assert.deepEqual(clockReading(90, {...estimate, last_snapshot_epoch: 140}, 141), {seconds: 49, state: "estimated"});
  assert.deepEqual(clockReading(90, estimate, 180), {seconds: 15, state: "stale"});
  assert.deepEqual(clockReading(90, estimate, 150, 140), {seconds: 50, state: "stale"});
  assert.deepEqual(clockReading(20, estimate, 140), {seconds: 0, state: "estimated"});
  assert.deepEqual(clockReading(90, null, 140), {seconds: 90, state: "recorded"});
});

test("played move uses the selected policy and only the receipt-bound probability", () => {
  const node = {id: "8", position_key: "position", played: {uci: "d2d4"}, comparison: {rank: 2}};
  const result = {recorded_at: "time", v1: [{uci: "d2d4", probability: .34}], dsc: [{uci: "d2d4", probability: .52}]};
  const receipt = {node: "8", position_key: "position", committed_at: "time", played_uci: "d2d4", comparison: {dsc: {rank: 1}}};
  assert.deepEqual(playedComparison(node, result, [receipt], "v1"), {rank: 2, probability: .34});
  assert.deepEqual(playedComparison(node, result, [receipt], "dsc"), {rank: 1, probability: .52});
  for (const changed of [{position_key: "other"}, {committed_at: "later"}, {played_uci: "e2e4"}, {node: "7"}]) {
    assert.deepEqual(playedComparison(node, result, [{...receipt, ...changed}], "dsc"), {rank: null, probability: null});
  }
});

function snapshot() {
  return {round_id: "match-game", root: "starting FEN", pipeline: {model: "frozen A"},
    players: {white: {key: "gukesh", rating: 2710}, black: {key: "sindarov", rating: 2782}},
    nodes: {0: {id: "0", fen: "exact FEN", parent: null, position_key: "verifiable path", clocks: {white: 800}, analysis}}, latest: "0"};
}

test("an incomplete refresh preserves analysis for the exact recorded position", () => {
  const previous = snapshot(), current = snapshot();
  delete current.nodes[0].analysis;
  const waiting = refreshLive(previous, current);
  assert.deepEqual(waiting.nodes[0].analysis, analysis);
  assert.equal(waiting.nodes[0].refreshing, true);
  const ready = refreshLive(waiting, snapshot());
  assert.deepEqual(ready.nodes[0].analysis, analysis);
  assert.equal(ready.nodes[0].refreshing, false);
});

test("one missing channel or a temporary engine-only WDL keeps the verified data", () => {
  const current = snapshot();
  current.nodes[0].analysis = {...analysis, v1: [], wdl: [.1, .8, .1], wdl_source: "Stockfish WDL"};
  const merged = refreshLive(snapshot(), current);
  assert.deepEqual(merged.nodes[0].analysis, analysis);
  assert.equal(merged.nodes[0].refreshing, true);
  const waiting = refreshLive(merged, {round_id: null, nodes: {}, message: "Awaiting feed"});
  assert.equal(waiting.feedPending, true);
  assert.deepEqual(waiting.nodes[0].analysis, analysis);
});

test("an exact FEN cannot reuse forecasts across histories, rounds, profiles, clocks, or model releases", () => {
  for (const change of [
    (current) => { current.nodes[0].position_key = "different history"; },
    (current) => { current.round_id = "different round"; },
    (current) => { current.players.white.rating = 2700; },
    (current) => { current.nodes[0].clocks.white = 900; },
    (current) => { current.pipeline.model = "frozen B"; },
  ]) {
    const current = snapshot();
    delete current.nodes[0].analysis;
    change(current);
    assert.equal(refreshLive(snapshot(), current).nodes[0].analysis, undefined);
  }
});

test("engine results can appear before the model, with their own WDL provenance", () => {
  const node = snapshot().nodes[0];
  const engine = {engine: analysis.engine, wdl: [.02, .95, .03], wdl_source: "Stockfish WDL"};
  const initial = cachedAnalysis(node, engine, null);
  assert.deepEqual(initial.v1, []);
  assert.equal(initial.wdl_source, "Stockfish WDL");
  const combined = cachedAnalysis(node, engine, analysis);
  assert.equal(combined.engine, engine.engine);
  assert.equal(combined.v1, analysis.v1);
  assert.equal(combined.wdl_source, "Human outcome model");
});

test("the live cache cannot restore a different forecast over a strict receipt", () => {
  const current = snapshot();
  current.nodes[0].comparison = {committed_at: "2026-12-03T16:00:01Z", forecast_verified: true};
  delete current.nodes[0].analysis;
  assert.equal(refreshLive(snapshot(), current).nodes[0].analysis, undefined);
  current.nodes[0].comparison = {committed_at: analysis.recorded_at, forecast_verified: true};
  assert.equal(refreshLive(snapshot(), current).nodes[0].analysis.v1[0].uci, "e2e4");
});
