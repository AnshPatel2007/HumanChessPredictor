const phases = ["opening", "middlegame", "endgame"];
const names = {gukesh: "Gukesh", sindarov: "Sindarov"};
const rate = (value) => Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "—";
const decimal = (value) => Number.isFinite(value) ? value.toFixed(3) : "—";
const capitalize = (value) => value[0].toUpperCase() + value.slice(1);
const count = (value) => Number.isFinite(value) ? value.toLocaleString() : "—";
let evidence;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function block(title, ...content) {
  const section = element("section", null, "evidence-block");
  section.append(element("h3", title), ...content);
  return section;
}

function list(rows) {
  const ul = element("ul");
  for (const row of rows) ul.append(element("li", row));
  return ul;
}

function table(label, headings, values) {
  const wrapper = element("div", null, "evidence-table-scroll");
  const grid = element("table", null, "scorecard-table");
  grid.setAttribute("aria-label", label);
  const heading = grid.createTHead().insertRow();
  for (const value of headings) {
    const cell = element("th", value);
    cell.scope = "col";
    heading.append(cell);
  }
  const body = grid.createTBody();
  for (const [name, ...valuesForRow] of values) {
    const row = body.insertRow();
    const title = element("th", name);
    title.scope = "row";
    row.append(title);
    for (const value of valuesForRow) row.insertCell().textContent = value;
  }
  wrapper.append(grid);
  return wrapper;
}

function render(dialog, data) {
  const key = dialog.querySelector("#evidence-player").value;
  const profile = data.players[key], evaluation = data.evaluation;
  const target = dialog.querySelector("#player-analysis-body");
  const facts = element("div", null, "evidence-grid");
  facts.append(
    block("Classical results", element("p", count(profile.games) + " games · " + profile.dates.from + " to " + profile.dates.to),
      table("Results by color", ["Color", "Games", "Wins", "Draws", "Losses"], ["white", "black"].map((side) => {
        const result = profile.results[side];
        return [capitalize(side), result.games, result.wins, result.draws, result.losses];
      }))),
    block("White first moves", list(profile.opening.white.map((row) => row.move + " · " + row.games + " games"))),
    block("Black first replies", list(profile.opening.black.map((row) => "1." + row.against + " " + row.move + " · " + row.games + " games"))),
    block("Observed move choices", table("Captures and checks by phase", ["Phase", "Moves", "Captures", "Checks"],
      phases.map((name) => [capitalize(name), count(profile.phases[name].n), count(profile.phases[name].captures),
        count(profile.phases[name].checks)])),
      element("p", "Clock records cover " + count(profile.clock.recorded) + " moves, including " +
        count(profile.clock.under_five_minutes) + " under five minutes.")),
  );

  const compared = evaluation.models.map((model) => {
    const metrics = model.by_player[key];
    return [model.label, rate(metrics.top1), rate(metrics.top3), rate(metrics.top5), decimal(metrics.ll), rate(metrics.ece)];
  });
  const support = evaluation.models[0].by_player[key].n;
  const comparison = block("Inspected development comparison",
    element("p", evaluation.split + " · " + count(support) + " matched positions for " + names[key] +
      " · " + count(evaluation.games) + " games across both players"),
    table("Offline metrics on identical positions", ["Model", "Top 1", "Top 3", "Top 5", "Log loss", "ECE"], compared));
  const byPhase = element("details");
  byPhase.append(element("summary", "Top-1 by phase"));
  if (evaluation.models.every((model) => model.by_player_phase?.[key])) {
    byPhase.append(table("Top-1 by phase", ["Model", ...phases.map(capitalize)], evaluation.models.map((model) =>
      [model.label, ...phases.map((phase) => rate(model.by_player_phase[key][phase].top1))])));
  } else {
    byPhase.append(element("p", "Both players combined in the phase comparison."), table("Top-1 by phase", ["Model", ...phases.map(capitalize)],
      evaluation.models.map((model) => [model.label, ...phases.map((phase) => rate(model.by_phase[phase].top1))])));
  }
  comparison.append(byPhase, element("p", evaluation.phase_method));
  const head = element("details");
  head.append(element("summary", "Head-to-head results · " + profile.head_to_head.length + " games"),
    table("Historical head-to-head games", ["Date", "White", "Black", "Result"],
      profile.head_to_head.map((game) => [game.date, names[game.white], names[game.black], game.result])),
    element("p", data.profile_source.head_to_head_scope, "evidence-note"));
  const source = element("p", null, "evidence-note");
  const archive = element("a", data.profile_source.source);
  archive.href = data.profile_source.url;
  archive.rel = "noreferrer";
  source.append(archive, " · " + data.profile_source.license + " · " + data.profile_source.split);
  target.replaceChildren(comparison, facts, head, element("p", data.limitations.join(" "), "evidence-note"), source);
}

export async function openPlayerAnalysis(dialog) {
  const target = dialog.querySelector("#player-analysis-body");
  const picker = dialog.querySelector("#evidence-player");
  dialog.showModal();
  target.replaceChildren(element("p", "Loading archived player evidence…", "empty"));
  picker.onchange = null;
  try {
    evidence ??= fetch("/api/evidence").then((response) => {
      if (!response.ok) throw Error("Archived player evidence is unavailable.");
      return response.json();
    });
    const data = await evidence;
    picker.onchange = () => render(dialog, data);
    render(dialog, data);
  } catch (error) {
    evidence = null;
    target.replaceChildren(element("p", error.message, "empty"));
  }
}
