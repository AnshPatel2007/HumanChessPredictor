const scopes = {
  all: "All positions",
  gukesh: "Gukesh",
  sindarov: "Sindarov",
  opening: "Opening",
  middlegame: "Middlegame",
  endgame: "Endgame",
};

const models = {v1: "V1 personalized", dsc: "DSC", stockfish: "Stockfish"};
const percent = (value) => Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "—";
const decimal = (value) => Number.isFinite(value) ? value.toFixed(3) : "—";

function element(tag, text, className) {
  const result = document.createElement(tag);
  if (text != null) result.textContent = text;
  if (className) result.className = className;
  return result;
}

function table(columns, rows, label) {
  const result = element("table", null, "scorecard-table");
  result.setAttribute("aria-label", label);
  const headings = result.createTHead().insertRow();
  for (const name of columns) {
    const heading = element("th", name);
    heading.scope = "col";
    headings.append(heading);
  }
  const body = result.createTBody();
  for (const [name, ...values] of rows) {
    const row = body.insertRow();
    const heading = element("th", name);
    heading.scope = "row";
    row.append(heading);
    for (const value of values) row.insertCell().textContent = value;
  }
  return result;
}

function exportScorecard(live, report) {
  const records = report.records.map((record) => {
    const node = live.nodes?.[record.node];
    const valid = record.position_key === node?.position_key;
    const bound = valid && record.played_probability != null && node.analysis?.recorded_at === record.committed_at;
    const forecasts = bound ? {v1: node.analysis.v1, dsc: node.analysis.dsc, stockfish: node.analysis.engine} : null;
    return {...record, fen: valid ? node.fen : null, forecasts};
  });
  const payload = {round: live.round, round_id: live.round_id, players: live.players, result: live.result, ...report, records};
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2) + "\n"], {type: "application/json"}));
  const link = element("a");
  link.href = url;
  link.download = "game-" + live.round + "-verified-predictions.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function renderScorecard(container, live, navigate) {
  const report = live?.scorecard;
  if (!live || !report?.records?.length) {
    container.replaceChildren(element("p", live ? "Accuracy appears as eligible forecasts are revealed." :
      "Open Game review to see scored championship forecasts.", "empty"));
    return;
  }

  const existingSelect = container.querySelector("select");
  const previous = existingSelect?.value || "all";
  const restoreFocus = existingSelect === document.activeElement;
  const controls = element("div", null, "scorecard-controls");
  const label = element("label", "Positions");
  const select = element("select");
  for (const [key, name] of Object.entries(scopes)) {
    const option = element("option", name + " (" + report.groups[key].verified.n + ")");
    option.value = key;
    select.append(option);
  }
  select.value = previous;
  label.append(select);
  const download = element("button", "Export JSON", "quiet");
  download.type = "button";
  download.title = "Export all eligible forecasts and their recorded policies";
  download.addEventListener("click", () => exportScorecard(live, report));
  controls.append(label, download);
  const summary = element("div");

  function update() {
    const group = select.value;
    const {verified, matched, models: results} = report.groups[group];
    const records = report.records.filter((record) => group === "all" || record.player === group || record.phase === group);
    const contents = [];
    if (!verified.n) {
      summary.replaceChildren(element("p", "No eligible forecasts in this group.", "empty"));
      return;
    }
    const tiles = element("div", null, "accuracy-list");
    for (const [name, value] of [["V1 Top 1", verified.hits + "/" + verified.n], ["V1 Top 3", percent(verified.top3)],
      ["V1 Top 5", percent(verified.top5)]]) {
      const tile = element("div");
      tile.append(element("strong", value), element("span", name));
      tiles.append(tile);
    }
    contents.push(tiles, element("p", percent(verified.top1) + " Top 1 · Log loss " + decimal(verified.log_loss) +
      " · " + verified.n + (group === "all" ? "/" + report.played : "") + " plies with eligible forecasts", "scorecard-note"));
    if (group === "all" && report.recorded != null && report.recorded !== verified.n) {
      contents.push(element("p", report.recorded + " forecasts recorded in verified sessions", "scorecard-note"));
    }

    if (matched) {
      contents.push(element("h3", "Matched models · " + matched + " positions"));
      contents.push(table(["Model", "Top 1", "Top 3", "Top 5"], Object.entries(models).map(([key, name]) =>
        [name, percent(results[key].top1), percent(results[key].top3), percent(results[key].top5)]), "Matched move rankings"));
      const calibration = element("details");
      calibration.append(element("summary", "Log loss and calibration"));
      calibration.append(table(["Model", "Log loss", "ECE"], ["v1", "dsc"].map((key) =>
        [models[key], decimal(results[key].log_loss), percent(results[key].ece)]), "Matched human move probabilities"));
      calibration.append(element("p", "ECE compares top-move confidence and hit rate across five probability bands. Stockfish supplies ranked moves. This game is a small sample.", "scorecard-note"));
      contents.push(calibration);
    } else {
      contents.push(element("p", "Matched baseline forecasts are unavailable for these positions.", "scorecard-note"));
    }

    contents.push(element("h3", "Verified prediction history"));
    const history = element("ol", null, "scorecard-history");
    for (const record of records.slice().reverse()) {
      const item = element("li");
      const move = element("button", null, "scorecard-entry quiet");
      move.type = "button";
      const notation = record.move_number + (record.side === "w" ? ". " : "… ");
      move.append(element("strong", notation + record.predicted_san + " → " + record.actual_san),
        element("span", scopes[record.player] + " · " +
          (record.played_probability == null ? "probability unavailable" : percent(record.played_probability) + " on played move") +
          " · V1 rank " + record.rank));
      move.title = "Review the position before " + record.actual_san + ". Forecast committed " + record.committed_at;
      move.disabled = live.nodes?.[record.node]?.position_key !== record.position_key;
      move.addEventListener("click", () => navigate(record.node));
      item.append(move);
      history.append(item);
    }
    contents.push(history, element("p", [report.version, "Committed before public move receipt"].filter(Boolean).join(" · "), "scorecard-note"));
    summary.replaceChildren(...contents);
  }

  select.addEventListener("change", update);
  update();
  container.replaceChildren(controls, summary);
  if (restoreFocus) select.focus({preventScroll: true});
}
