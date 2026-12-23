"""Copy the latest injuries_parsed.csv into the injuries table (keeps history)."""
import re
import sqlite3
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "nba-injury" / "injuries_parsed.csv"


def main():
    # first line: "# Updated: ... | Source: Injury-Report_2026-12-18_09_45AM.pdf"
    first_line = CSV.read_text(encoding="utf-8").splitlines()[0]
    date, hour, minute, ampm = re.search(
        r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)", first_line).groups()
    hour = int(hour) % 12 + (12 if ampm == "PM" else 0)
    report = f"{date} {hour:02d}:{minute}"  # sorts correctly as text

    df = pd.read_csv(CSV, skiprows=1).fillna("")
    con = sqlite3.connect(HERE / "nba.db", timeout=60)
    con.executescript((HERE / "schema.sql").read_text())
    con.executemany("INSERT OR REPLACE INTO injuries VALUES (?,?,?,?,?)",
                    [(report, r.team, r.player, r.status, r.reason) for r in df.itertuples()])
    con.commit()
    con.close()
    print(f"injuries: {len(df)} rows from report {report}")


if __name__ == "__main__":
    main()
