// click on a column header sorts the table, the second click turns the order around
function value(row, column) {
  const cell = row.cells[column];
  const text = cell.dataset.value ?? cell.textContent.trim();
  return text !== "" && !isNaN(text) ? Number(text) : text;
}

for (const table of document.querySelectorAll("table.sort")) {
  const headers = [...table.tHead.rows[table.tHead.rows.length - 1].cells]   // the last header row;
  headers.forEach((header, column) => header.addEventListener("click", () => {
    const body = table.tBodies[0];
    const rows = [...body.rows];
    const up = header.getAttribute("aria-sort") !== "ascending";
    rows.sort((a, b) => {
      const x = value(a, column), y = value(b, column);
      if (x === "-" || y === "-") return (x === "-") - (y === "-");   // no data is always last
      const order = typeof x === "number" ? x - y : x.localeCompare(y);
      return up ? order : -order;
    });
    headers.forEach(h => h.removeAttribute("aria-sort"));
    header.setAttribute("aria-sort", up ? "ascending" : "descending");
    body.append(...rows);
  }));
}
