// Bets on players with reasons, used on the ticket page and on the page of one game
const STATS = {pts: "points", reb: "rebounds", ast: "assists"};
const teamBets = Object.fromEntries(BETS.map(b => [b.id, b]));
const lines = Object.fromEntries(LINES.map(l => [l.key, l]));
const pct = x => (x * 100).toFixed(x < 0.1 ? 1 : 0) + "%";
const strong = chance => chance >= 0.65 ? "good" : "";
const price = b => b.odds.toFixed(2);
const average = values => values.reduce((a, x) => a + x, 0) / values.length;
const above = (values, line) => values.filter(x => x > line).length;

function el(tag, text, className = "") {
  return Object.assign(document.createElement(tag), {textContent: text, className});
}

function whyButton(id) {
  const button = el("button", "Why?", "link");
  button.dataset.why = id;
  return button;
}

// How often did he do it? The reasons why today are made in player_bets.py
function habit(l, line) {
  const season = l.splits[0].values, last = season.slice(-10);
  return `${Math.ceil(line)} or more ${STATS[l.stat]} in ${above(season, line)} of ${season.length} games this season `
    + `and in ${above(last, line)} of the last ${last.length}`;
}

// Bet for any line. The odds are ours: 1 / chance.
function playerBet(l, side, line) {
  const chance = l.chances[line.toFixed(1)], model = side === "over" ? chance : 1 - chance;
  const season = l.splits[0].values;
  const facts = [...l.reasons, {text: habit(l, line), over: above(season, line) / season.length > 0.5}];
  return {
    id: `${l.key}-${side}-${line.toFixed(1)}`, type: l.stat, game: l.game, team: l.team, line: l, number: line,
    text: `${l.player} ${side} ${line} ${STATS[l.stat]}`, odds: 1 / model, model,
    offer: side === "over" ? l.offers[line.toFixed(1)] : undefined,
    for: facts.filter(f => f.over === (side === "over")).map(f => f.text),
    against: facts.filter(f => f.over !== (side === "over")).map(f => f.text),
  };
}

function getBet(id) {
  if (teamBets[id]) return teamBets[id];
  const [, key, side, line] = id.match(/^(.+)-(over|under)-([\d.]+)$/) || [];
  if (!lines[key] || lines[key].chances[line] === undefined) return null;
  return playerBet(lines[key], side, Number(line));
}

// One row: photo, name, over/under, line with - and +, stat, our chance, odds and the main reason.
// details = element for all reasons (game page), without it there is a Why? button
function playerRow(l, details) {
  const row = el("div", "", "prop");
  let line = l.line, side = "over";
  row.style.borderColor = TEAMS[l.team][0];

  const draw = () => {
    const b = playerBet(l, side, line);
    const face = Object.assign(el("img", "", "face"), {alt: "", src: `https://cdn.nba.com/headshots/nba/latest/260x190/${l.player_id}.png`});
    face.onerror = () => face.style.visibility = "hidden";
    const name = el("div", "");
    const link = Object.assign(el("a", l.player), {href: "/player/" + l.player_id});
    const badge = Object.assign(el("img", "", "logo"), {alt: l.team, src: `https://cdn.nba.com/logos/nba/${TEAMS[l.team][1]}/primary/L/logo.svg`});
    name.append(badge, " ", link);

    const step = el("div", "", "step");
    const swap = el("button", side, "swap");
    swap.title = "Change over / under";
    swap.onclick = () => { side = side === "over" ? "under" : "over"; draw(); };
    const move = (text, change, label) => {
      const button = el("button", text);
      button.setAttribute("aria-label", label);
      button.disabled = l.chances[(line + change).toFixed(1)] === undefined;
      button.onclick = () => { line += change; draw(); };
      return button;
    };
    const stat = el("select", "");
    stat.setAttribute("aria-label", "Statistic");
    for (const [key, name] of Object.entries(STATS)) {
      if (lines[`${l.player_id}-${key}`]) stat.append(new Option(name, key, false, key === l.stat));
    }
    stat.onchange = () => { l = lines[`${l.player_id}-${stat.value}`]; line = l.line; draw(); };
    step.append(swap, move("\u2212", -1, "Lower line"), el("b", line), move("+", 1, "Higher line"), stat);

    const odds = el("button", price(b), "odds");
    odds.dataset.bet = b.id;
    const text = el("p", "");
    const add = (list, className) => list.forEach(x => text.append(el("span", x, "reason " + className)));
    if (!details) {
      add(b.for.slice(0, 3), "plus");
      add(b.against.slice(0, 2), "minus");
      text.append(whyButton(b.id));
    }
    row.replaceChildren(face, name, step, el("b", pct(b.model), strong(b.model)), odds, text);
    if (details) details.replaceChildren(...reasons(b));
    markButtons();
  };
  draw();
  return row;
}

function reasonList(title, items, className) {
  const box = el("div", ""), ul = el("ul", "");
  ul.append(...(items.length ? items : ["Nothing special."]).map(x => el("li", x)));
  box.append(el("h3", title, className), ul);
  return box;
}

function table(head, rows, className = "") {
  const box = el("table", "", className);
  const line = (cells, tag) => {
    const tr = el("tr", "");
    tr.append(...cells.map(x => el(tag, x)));
    return tr;
  };
  box.append(line(head, "th"), ...rows.map(cells => line(cells, "td")));
  return box;
}

// For, against and the exact numbers for the chosen line
function reasons(b) {
  const two = el("div", "", "two");
  two.append(reasonList("For", b.for, "good"), reasonList("Against", b.against, "bad"));
  if (!b.line) return [two];
  const rows = b.line.splits.map(s => [s.name, s.values.length, average(s.minutes).toFixed(1), average(s.values).toFixed(1),
    `${above(s.values, b.number)} of ${s.values.length}`, s.values.slice(-10).reverse().join(", ")]);
  const box = el("div", "", "scroll");
  box.append(table(["", "Games", "Minutes", STATS[b.type], `Over ${b.number}`, "Newest first"], rows));
  return [two, box];
}

function showWhy(b) {
  const numbers = el("div", "", "stats");
  const add = (value, text, className = "") => {
    const box = el("div", "");
    box.append(el("span", value, "big " + className), el("span", text, "muted"));
    numbers.append(box);
  };
  if (b.line) {
    add(b.line.expected.toFixed(1), "we expect");
    add(b.line.minutes, "minutes, from his last 10 and last 3 games");
  }
  add(pct(b.model), "our chance", strong(b.model));
  add(price(b), "our odds");
  if (b.offer) add(b.offer.toFixed(2), "DraftKings pays");
  sheetContent.replaceChildren(el("h2", b.text), el("p", b.game, "muted"), numbers, ...reasons(b));
  if (!sheet.open) sheet.showModal();
}

document.addEventListener("click", e => {
  const why = e.target.closest("[data-why]");
  if (why) showWhy(getBet(why.dataset.why));
});
