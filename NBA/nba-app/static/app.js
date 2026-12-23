// Game time in the time zone of the visitor
document.querySelectorAll("time").forEach(t => {
  t.textContent = new Date(t.dateTime).toLocaleString("en-GB", {weekday: "short", hour: "2-digit", minute: "2-digit"});
});

// Window from the bottom: <tr data-sheet="/box/123">
const sheet = document.querySelector("#sheet");
const sheetContent = document.querySelector("#sheet-content");

document.addEventListener("click", async e => {
  if (e.target === sheet || e.target.closest(".close")) return sheet.close();
  const opener = e.target.closest("[data-sheet]");
  if (!opener || e.target.closest("a")) return;
  const answer = await fetch(opener.dataset.sheet);
  sheetContent.innerHTML = answer.ok ? await answer.text() : "<p>This game could not be loaded.</p>";
  if (!sheet.open) sheet.showModal();
  sheet.scrollTop = 0;
});

// Tables: click on the header sorts
function cellValue(row, i) {
  const text = (row.cells[i].dataset.sort ?? row.cells[i].textContent).trim().replace("\u2212", "-");
  const number = parseFloat(text);
  return Number.isNaN(number) ? text : number;
}

document.querySelectorAll("table.sortable").forEach(table => {
  const heads = [...table.tHead.rows[0].cells];
  heads.forEach((th, i) => {
    if (!th.textContent.trim()) return;
    const button = document.createElement("button");
    button.textContent = th.textContent;
    th.replaceChildren(button);
    button.addEventListener("click", () => {
      if ("toggle" in th.dataset) {   // points: show or hide the quarters
        table.querySelectorAll(".q").forEach(cell => cell.hidden = !cell.hidden);
        return;
      }
      const down = th.getAttribute("aria-sort") !== "descending";
      heads.forEach(h => h.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", down ? "descending" : "ascending");
      const rows = [...table.tBodies[0].rows].sort((a, b) => {
        const x = cellValue(a, i), y = cellValue(b, i);
        if (x === "-" || y === "-") return (x === "-") - (y === "-");   // empty is always last
        const order = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
        return down ? -order : order;
      });
      table.tBodies[0].append(...rows);
    });
  });
});

// same rule as name_key in features.py: "Dončić" -> "doncic", without Jr. and III
function nameKey(text) {
  return text.trim().replace(/\s+(jr\.?|sr\.?|iii|ii|iv)$/i, "").normalize("NFKD").toLowerCase().replace(/[^a-z]/g, "");
}

// Filters above a table
const filters = [...document.querySelectorAll("[data-filter]")];
function filterRows() {
  let count = 0;
  const name = filters.find(f => f.dataset.filter === "name");
  document.querySelectorAll("#list tbody tr").forEach(row => {
    row.hidden = !filters.every(f => {
      const value = row.dataset[f.dataset.filter];
      if (f.dataset.filter === "min") return name.value || Number(value) >= Number(f.value);   // a name finds everybody
      if (f.dataset.filter === "name") return value.includes(nameKey(f.value));
      return value.includes(f.value);
    });
    if (!row.hidden) count++;
  });
  const shown = document.querySelector("#shown");
  if (shown) shown.textContent = count + " players";
}
filters.forEach(f => f.addEventListener("input", filterRows));

// Buttons All / East / West
document.querySelectorAll("[data-conference-button]").forEach(button => button.addEventListener("click", () => {
  document.querySelectorAll("[data-conference-button]").forEach(b => b.classList.toggle("on", b === button));
  document.querySelectorAll("#list tbody tr").forEach(row => {
    row.hidden = !row.dataset.conference.includes(button.dataset.conferenceButton);
    // All = place in the whole league, East and West = place in the conference
    const place = row.querySelector(".seed");
    place.textContent = button.dataset.conferenceButton ? place.dataset.conference : place.dataset.all;
  });
  document.querySelector("#places").hidden = !!button.dataset.conferenceButton;
}));
if (filters.length) filterRows();

// Ticket: ids of the chosen bets, saved in the browser for today.
// "generated" are the ones from the generator, they are replaced when a new ticket is made.
let ticket = [], generated = [];
try {
  const saved = JSON.parse(localStorage.getItem("ticket"));
  if (saved && saved.date === DATE) {
    ticket = saved.ids;
    generated = saved.generated || [];
  }
} catch { /* broken or blocked storage: start with an empty ticket */ }

function markButtons() {
  document.querySelectorAll("[data-bet]").forEach(b => b.classList.toggle("on", ticket.includes(b.dataset.bet)));
}

function saveTicket() {
  try { localStorage.setItem("ticket", JSON.stringify({date: DATE, ids: ticket, generated})); } catch { /* works without it too */ }
  markButtons();
  const count = document.querySelector("#count");
  count.textContent = ticket.length;
  count.hidden = !ticket.length;
  document.dispatchEvent(new Event("ticket"));
}

document.addEventListener("click", e => {
  const button = e.target.closest("[data-bet]");
  if (!button) return;
  const id = button.dataset.bet;
  if (ticket.includes(id)) {
    ticket = ticket.filter(x => x !== id);
  } else {
    // over and under of one player, or both teams of one game, cannot both win
    const start = x => x.replace(/-(over|under|home|away)(-[\d.]+)?$/, "");
    ticket = ticket.filter(x => start(x) !== start(id));
    ticket.push(id);
  }
  generated = generated.filter(x => x !== id && ticket.includes(x));
  saveTicket();
});
saveTicket();

// The app downloads new data when it is opened. The page is loaded again when they are ready.
async function checkUpdate() {
  let status;
  try { status = await (await fetch("/status")).json(); } catch { return; }   // the app was closed
  if (status.version !== VERSION) return location.reload();
  const note = document.querySelector("#update");
  note.hidden = !status.text;
  note.textContent = status.text;
  if (status.running) setTimeout(checkUpdate, 3000);
}
checkUpdate();
