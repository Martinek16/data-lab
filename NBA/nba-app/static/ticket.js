// Ticket page: best player bets, your ticket and the generator (player bets and reasons are in bets.js)
const $ = id => document.getElementById(id);
const product = (bets, value) => bets.reduce((total, b) => total * value(b), 1);

// Up to 5 best player bets of the game, chosen in player_bets.py
function fillProps(details) {
  const box = details.querySelector(".props");
  if (box.childElementCount) return;
  const best = TOP[details.dataset.home];
  box.append(...best.map(key => playerRow(lines[key])));
  if (!best.length) box.append(el("p", "No player bet is good enough here. You can still choose a player.", "muted"));

  const others = LINES.filter(l => l.home === details.dataset.home)
    .sort((a, b) => a.team.localeCompare(b.team) || a.player.localeCompare(b.player));
  if (!others.length) {
    box.append(el("p", "We do not know yet who will play.", "muted"));
    return;
  }
  const select = el("select", "");
  select.setAttribute("aria-label", "Add another player");
  select.append(new Option("Add another player", ""));
  const seen = new Set();   // the statistic is chosen later in the row
  others.filter(l => !seen.has(l.player_id) && seen.add(l.player_id))
    .forEach(l => select.append(new Option(`${l.team}: ${l.player}`, l.key)));
  select.onchange = () => {
    if (select.value) select.before(playerRow(lines[select.value]));
    select.value = "";
  };
  box.append(select);
}

// ---------- your ticket ----------

function showTicket() {
  const bets = ticket.map(getBet).filter(Boolean);
  $("slip").replaceChildren(...bets.map(b => {
    const li = el("li", "");
    const text = el("div", "");
    const details = el("small", b.game + ", our chance ", "muted");
    details.append(el("b", pct(b.model), strong(b.model)));
    if (generated.includes(b.id)) details.append(", suggested");
    text.append(el("b", b.text), details);
    const remove = el("button", "\u2715", "remove");
    remove.dataset.bet = b.id;
    remove.setAttribute("aria-label", "Remove " + b.text);
    li.append(text, whyButton(b.id), el("b", price(b)), remove);
    return li;
  }));
  $("sum").hidden = !bets.length;
  if (!bets.length) {
    $("slip").append(el("p", "Empty. Click the odds or generate a ticket.", "muted"));
    return;
  }
  const odds = product(bets, b => b.odds), stake = Math.max(Number($("stake").value), 0);
  $("total").textContent = odds.toFixed(2);
  $("payout").textContent = (odds * stake).toFixed(2);
  $("ours").textContent = pct(product(bets, b => b.model));
  let verdict = `A good ticket only if your bookmaker pays more than ${odds.toFixed(2)}.`;
  if (new Set(bets.map(b => b.game)).size < bets.length) {
    verdict += " Bets from the same game depend on each other, so the chance is only an estimate.";
  }
  $("verdict").textContent = verdict;
}

// ---------- generator ----------

function combinations(list, size, start = 0) {
  if (size === 0) return [[]];
  const result = [];
  for (let i = start; i <= list.length - size; i++) {
    for (const rest of combinations(list, size - 1, i + 1)) {
      if (!rest.some(b => b.game === list[i].game)) result.push([list[i], ...rest]);   // one bet per game
    }
  }
  return result;
}

// for players also how often he already did it this season
const strength = b => b.line ? b.line.strength : b.model;

let made = [], next = 0, lastSettings = "";

function generate() {
  const message = text => $("message").textContent = text;
  const target = Number($("target").value), picks = Number($("picks").value);
  const kinds = [...document.querySelectorAll("[name=kind]:checked")].map(x => x.value);
  if (!(target >= 1.2 && target <= 100)) return message("Total odds must be between 1.2 and 100.");

  const own = ticket.filter(id => !generated.includes(id)).map(getBet).filter(Boolean);
  const rest = target / product(own, b => b.odds);   // what we still have to add
  if (rest < 1.15) return message("Your own picks already have these odds.");
  if (picks && picks <= own.length) return message("You already have that many picks.");

  const settings = [target, picks, kinds, own.map(b => b.id)].join("|");
  if (settings !== lastSettings) {
    // Only our best bets: today.py chose them for every game. So high total odds
    // come from more picks, not from bets that will probably lose.
    const best = [...PICKS.map(id => teamBets[id]), ...Object.values(TOP).flat().map(key => playerBet(lines[key], "over", lines[key].line))];
    const good = best.filter(b => kinds.includes(b.type) && b.model >= 0.65 && !own.some(o => o.game === b.game));
    const sizes = picks ? [picks - own.length] : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].filter(n => n + own.length >= 2);
    const all = sizes.flatMap(size => {
      // 3 picks for odds 3 need about 1.44 each, so we try the bets closest to that, at most 2 from one game
      const distance = b => Math.abs(Math.log(b.odds) - Math.log(rest) / size), perGame = {};
      const near = good.sort((a, b) => distance(a) - distance(b))
        .filter(b => (perGame[b.game] = (perGame[b.game] || 0) + 1) <= 2).slice(0, 16);
      return combinations(near, size);
    }).map(bets => ({bets, miss: Math.abs(Math.log(product(bets, b => b.odds) / rest)),
      worth: bets.reduce((sum, b) => sum + strength(b), 0) / bets.length}));
    const close = all.filter(t => t.miss < 0.1);   // about 10 % from the wanted odds
    // the bets with the strongest reasons first
    made = close.length ? close.sort((a, b) => b.worth - a.worth) : all.sort((a, b) => a.miss - b.miss);
    // suggestions must be different: at most half of the picks can be the same
    made = made.slice(0, 2000).reduce((chosen, t) => {
      const same = c => t.bets.filter(b => c.bets.includes(b)).length > t.bets.length / 2;
      return chosen.length < 10 && !chosen.some(same) ? [...chosen, t] : chosen;
    }, []);
    next = 0;
    lastSettings = settings;
  }
  if (!made.length) return message("No good bets for this today. Try other settings.");
  const best = made[next % made.length];
  message((best.miss < 0.1 ? "" : "Nothing good is closer to these odds. ")
    + `Suggestion ${next % made.length + 1} of ${made.length}. Press again for another one.`);
  next++;
  generated = best.bets.map(b => b.id);
  ticket = [...own.map(b => b.id), ...generated];
  saveTicket();
}

function markTarget() {
  document.querySelectorAll("[data-target]").forEach(b => b.classList.toggle("on", b.dataset.target === $("target").value));
}

if (BETS.length) {
  document.addEventListener("click", e => {
    const target = e.target.closest("[data-target]");
    if (target) {
      $("target").value = target.dataset.target;
      markTarget();
      generate();
    }
  });
  $("target").addEventListener("input", markTarget);
  markTarget();
  document.querySelectorAll("details[data-home]").forEach(d => d.addEventListener("toggle", () => d.open && fillProps(d)));
  document.addEventListener("ticket", showTicket);
  $("stake").addEventListener("input", showTicket);
  $("generate").addEventListener("click", generate);
  $("clear").addEventListener("click", () => { ticket = []; generated = []; saveTicket(); });
  showTicket();
}
