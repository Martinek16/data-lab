"""Load opening and closing odds from the public ESPN API into nba.db.

The API is not documented and can change. Only games without odds are requested,
so the first run takes a few minutes and later runs a few seconds.
"""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

HERE = Path(__file__).resolve().parent
DB = HERE / "nba.db"
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ODDS = ("https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
        "/events/{0}/competitions/{0}/odds")

# ESPN uses different short names for some teams
ESPN_TO_NBA = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
PROVIDERS = ["DraftKings", "ESPN BET", "Caesars Sportsbook (New Jersey)", "MGM"]
WORKERS = 5


def get_json(url, params=None):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            return r.json()
        except requests.RequestException as error:
            last_error = error
    print("request failed:", last_error)
    return {}


def get_events(date):
    """All games on one day: [{espn_id, home, away, status}]"""
    events = []
    data = get_json(SCOREBOARD, {"dates": date.replace("-", "")})
    for event in data.get("events", []):
        teams = {}
        for t in event["competitions"][0]["competitors"]:
            abbr = t["team"]["abbreviation"]
            teams[t["homeAway"]] = ESPN_TO_NBA.get(abbr, abbr)
        events.append({"espn_id": event["id"], "home": teams["home"], "away": teams["away"],
                       "start": event["date"], "status": event["status"]["type"]["name"]})
    return events


def moneyline(item, side, moment):
    return item.get(side, {}).get(moment, {}).get("moneyLine", {}).get("decimal")


def american_to_decimal(odds):
    """-110 -> 1.91, +150 -> 2.50"""
    if not odds:
        return None
    return round(1 + (odds / 100 if odds > 0 else 100 / -odds), 2)


def get_odds(espn_id):
    """Odds from one bookmaker. Live odds are skipped, they already know the score."""
    items = [i for i in get_json(ODDS.format(espn_id)).get("items", [])
             if "live" not in i["provider"]["name"].lower()]
    for item in items:
        # before the game starts "close" can be missing, then use the current price
        item["home_now"] = (moneyline(item, "homeTeamOdds", "close")
                            or moneyline(item, "homeTeamOdds", "current"))
        item["away_now"] = (moneyline(item, "awayTeamOdds", "close")
                            or moneyline(item, "awayTeamOdds", "current"))
    items = [i for i in items if i["home_now"] and i["away_now"]]
    if not items:
        return None

    def order(item):
        name = item["provider"]["name"]
        return PROVIDERS.index(name) if name in PROVIDERS else len(PROVIDERS)

    best = min(items, key=order)
    return {"provider": best["provider"]["name"],
            "home_open": moneyline(best, "homeTeamOdds", "open"),
            "away_open": moneyline(best, "awayTeamOdds", "open"),
            "home_close": best["home_now"], "away_close": best["away_now"],
            "spread": best.get("spread"), "total": best.get("overUnder"),
            "over_odds": american_to_decimal(best.get("overOdds")),
            "under_odds": american_to_decimal(best.get("underOdds")),
            "home_spread_odds": american_to_decimal(best.get("homeTeamOdds", {}).get("spreadOdds")),
            "away_spread_odds": american_to_decimal(best.get("awayTeamOdds", {}).get("spreadOdds"))}


def load_season(con, season):
    missing = con.execute("""
        SELECT game_id, game_date, home_team, away_team FROM games
        LEFT JOIN odds USING (game_id)
        WHERE season = ? AND odds.game_id IS NULL""", (season,)).fetchall()
    if not missing:
        return

    with ThreadPoolExecutor(WORKERS) as pool:
        dates = sorted({row[1] for row in missing})
        espn = {}
        for date, events in zip(dates, pool.map(get_events, dates)):
            for e in events:
                # frozenset: on neutral courts ESPN can swap home and away
                espn[(date, frozenset([e["home"], e["away"]]))] = e

        found = [(row, espn.get((row[1], frozenset(row[2:])))) for row in missing]
        found = [(row, e) for row, e in found if e]
        all_odds = pool.map(get_odds, [e["espn_id"] for _, e in found])

        saved = 0
        for (row, e), o in zip(found, all_odds):
            if o is None:
                continue
            if e["home"] != row[2]:  # swapped home and away
                o["home_open"], o["away_open"] = o["away_open"], o["home_open"]
                o["home_close"], o["away_close"] = o["away_close"], o["home_close"]
                o["spread"] = -o["spread"] if o["spread"] is not None else None
            con.execute("INSERT OR REPLACE INTO odds VALUES (?,?,?,?,?,?,?,?)",
                        (row[0], o["provider"], o["home_open"], o["away_open"],
                         o["home_close"], o["away_close"], o["spread"], o["total"]))
            saved += 1
            if saved % 100 == 0:
                con.commit()
    con.commit()
    print(f"{season}: odds saved for {saved} of {len(missing)} missing games")


def load_upcoming(con):
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    events = [e for e in get_events(today) if e["status"] == "STATUS_SCHEDULED"]
    for e in events:
        o = get_odds(e["espn_id"]) or {}
        con.execute("INSERT INTO upcoming VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (today, e["home"], e["away"], e["start"], o.get("home_close"),
                     o.get("away_close"), o.get("spread"), o.get("total"),
                     o.get("over_odds"), o.get("under_odds"),
                     o.get("home_spread_odds"), o.get("away_spread_odds")))
    con.commit()
    print(f"upcoming: {len(events)} games on {today}")


def main():
    con = sqlite3.connect(DB, timeout=60)
    con.execute("DROP TABLE IF EXISTS upcoming")   # only today's games are in it
    con.executescript((HERE / "schema.sql").read_text())
    load_upcoming(con)
    seasons = [r[0] for r in con.execute(
        "SELECT DISTINCT season FROM games WHERE season >= '2025-26' ORDER BY season DESC")]
    for season in seasons:
        load_season(con, season)
    con.close()


if __name__ == "__main__":
    main()
