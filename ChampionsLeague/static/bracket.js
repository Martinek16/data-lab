// Clickable bracket. data.tie[a][b] = chance that team a beats team b, calculated in Python.
const data = JSON.parse(document.getElementById("bracket-data").textContent);
const box = document.getElementById("bracket");
const champion = document.getElementById("champion");
const picks = {};     // "round-pair" -> team the user clicked

const percent = p => p < 0.01 ? "< 1 %" : p > 0.99 ? "> 99 %" : Math.round(p * 100) + " %";

function add(parent, tag, text = "") {
  const element = parent.appendChild(document.createElement(tag));
  element.textContent = text;
  return element;
}

function draw() {
  box.replaceChildren();
  let winners = [];
  ["Play-off", "Last 16", "Quarter-finals", "Semi-finals", "Final"].forEach((name, round) => {
    // the first team of a pair is on the better path and plays the second match at home
    const pairs = round === 0 ? data.playoff
      : round === 1 ? data.top.map((team, i) => [team, winners[i]])
      : Array.from({length: winners.length / 2}, (_, i) => [winners[2 * i], winners[2 * i + 1]]);
    const chances = name === "Final" ? data.final : data.tie;
    const section = add(box, "section");
    add(section, "h3", name);
    const ties = add(section, "div");
    ties.className = "ties";
    winners = pairs.map(([a, b], i) => {
      const key = `${round}-${i}`;
      // a pick stays while the team is still in this pair
      const winner = picks[key] === a || picks[key] === b ? picks[key] : chances[a][b] >= 0.5 ? a : b;
      const tie = add(ties, "div");
      tie.className = "tie";
      for (const [team, chance] of [[a, chances[a][b]], [b, 1 - chances[a][b]]]) {
        const button = add(tie, "button");
        button.type = "button";
        button.id = `${key}-${team}`;
        button.className = team === winner ? "win" : "";
        button.setAttribute("aria-pressed", team === winner);
        add(button, "span", data.teams[team]);
        add(button, "span", percent(chance));
        button.addEventListener("click", () => {
          picks[key] = team;
          draw();
          document.getElementById(button.id).focus();    // the keyboard stays on the same button
        });
      }
      return winner;
    });
  });
  champion.textContent = `Winner of this bracket: ${data.teams[winners[0]]}`;
}

document.getElementById("reset").addEventListener("click", () => {
  Object.keys(picks).forEach(key => delete picks[key]);
  draw();
});
draw();
