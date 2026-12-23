"""Download results of the Champions League and of the leagues its teams play in, into cl.db.

The data comes from the public ESPN API, everything is downloaded again on every run (about a minute).
The API is not documented and can change.
"""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import requests

DB = Path(__file__).resolve().parent / "cl.db"
URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{}/scoreboard"
FIRST_YEAR = 2018

# ESPN has no Czech, Slovak, Ukrainian and Azerbaijani league, so Slavia Prague, Slovan Bratislava,
# Shakhtar Donetsk and Sabah have only European matches
COMPETITIONS = ["uefa.champions", "uefa.champions_qual", "uefa.europa", "uefa.europa.conf",
                "eng.1", "esp.1", "ger.1", "ita.1", "fra.1", "por.1", "ned.1", "bel.1", "tur.1",
                "aut.1", "gre.1", "nor.1"]

TABLE = """
CREATE TABLE matches (
    match_id    INTEGER PRIMARY KEY,
    competition TEXT NOT NULL,     -- 'uefa.champions', 'eng.1', ...
    season      TEXT NOT NULL,      -- '2026-27'
    stage       TEXT NOT NULL,      -- 'league-phase', 'round-of-16', 'final', ...
    match_date  TEXT NOT NULL,
    home        TEXT NOT NULL,
    away        TEXT NOT NULL,
    home_goals  INTEGER,           -- after 90 minutes, NULL = not played yet
    away_goals  INTEGER,
    winner      TEXT               -- after extra time and penalties, NULL = draw or not played
)"""

session = requests.Session()     # keeps the connection open, much faster than requests.get


def get_year(competition, year):
    """Stops the script if a request fails 3 times, so no data is missing without me knowing."""
    for _ in range(3):
        try:
            r = session.get(URL.format(competition), params={"dates": year, "limit": 1000}, timeout=30)
            r.raise_for_status()
            return [(competition, event) for event in r.json().get("events", [])]
        except requests.RequestException as error:
            last_error = error
    raise SystemExit(f"request failed: {last_error}")


def extra_time_goals(match, team_id):
    """Goals after minute 90. Added time (90+3) has clock 5400, so it is not counted."""
    return sum(1 for d in match.get("details", [])
               if d.get("scoringPlay") and not d.get("shootout")
               and d["clock"]["value"] > 5400 and d["team"]["id"] == team_id)


def parse_match(competition, event):
    """One row for the table, or None if the match was cancelled or postponed."""
    match = event["competitions"][0]
    status = event["status"]["type"]["name"]
    extra_time = status in ("STATUS_FINAL_AET", "STATUS_FINAL_PEN")
    played = extra_time or status == "STATUS_FULL_TIME"
    if not played and status != "STATUS_SCHEDULED":
        return None
    name, goals, winner = {}, {}, None
    for team in match["competitors"]:
        side = team["homeAway"]
        name[side] = team["team"]["displayName"]
        goals[side] = int(team["score"]) if played else None
        if played and team.get("winner"):
            winner = name[side]
        if extra_time:
            goals[side] -= extra_time_goals(match, team["team"]["id"])
    year = event["season"]["year"]
    return (int(event["id"]), competition, f"{year}-{(year + 1) % 100:02d}", event["season"]["slug"],
            event["date"][:10], name["home"], name["away"], goals["home"], goals["away"],
            winner)


def main():
    jobs = [(c, year) for c in COMPETITIONS for year in range(FIRST_YEAR, date.today().year + 2)]
    with ThreadPoolExecutor(6) as pool:
        events = [e for job in pool.map(lambda job: get_year(*job), jobs) for e in job]
    rows = [row for row in (parse_match(c, e) for c, e in events) if row]

    con = sqlite3.connect(DB)
    con.execute("DROP TABLE IF EXISTS matches")
    con.execute(TABLE)
    con.executemany("INSERT OR REPLACE INTO matches VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    print(pd.read_sql("""SELECT competition, COUNT(home_goals) AS played, MIN(match_date) AS first_match,
                         COUNT(*) - COUNT(home_goals) AS not_played FROM matches GROUP BY competition""", con).to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
