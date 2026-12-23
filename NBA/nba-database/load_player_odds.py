"""Load bookmaker lines for points, rebounds and assists of players from the public ESPN API.

This season only: finished games are used to test the model, today's games for predictions.
"""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

from load_odds import DB, HERE, WORKERS, get_events, get_json

DRAFTKINGS = 100
BASE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
PROPS = BASE + "/events/{0}/competitions/{0}/odds/" + str(DRAFTKINGS) + "/propBets"
TOTALS = {"Total Points": "pts", "Total Rebounds": "reb", "Total Assists": "ast"}
MILESTONES = {"Points Milestones": "pts", "Rebounds Milestones": "reb", "Assists Milestones": "ast"}


def get_lines(espn_id):
    """Returns {(espn player id, stat): (line, over odds, under odds)} and
    {(espn player id, stat, line): over odds} for the other lines."""
    items, page, pages = [], 1, 1
    while page <= pages:
        data = get_json(PROPS.format(espn_id), {"limit": 1000, "page": page})
        items += data.get("items", [])
        pages = data.get("pageCount", 1)
        page += 1

    prices, other = {}, {}
    for item in items:
        name = item["type"]["name"]
        if name not in TOTALS and name not in MILESTONES or "athlete" not in item:
            continue
        player = int(item["athlete"]["$ref"].split("/athletes/")[1].split("?")[0])
        line = item.get("current", {}).get("target", {}).get("value")
        odds = item["odds"].get("decimal", {}).get("value")
        if line and odds and name in TOTALS:
            prices.setdefault((player, TOTALS[name]), []).append((float(line), float(odds)))
        elif line and odds:
            other[(player, MILESTONES[name], float(line) - 0.5)] = float(odds)
    # two prices with the same line: the first is over, the second is under
    lines = {key: (p[0][0], p[0][1], p[1][1]) for key, p in prices.items()
             if len(p) == 2 and p[0][0] == p[1][0]}
    return lines, other


def get_name(espn_id):
    return espn_id, get_json(f"{BASE}/athletes/{espn_id}").get("fullName")


def main():
    con = sqlite3.connect(DB, timeout=60)
    con.executescript((HERE / "schema.sql").read_text())
    done = "SELECT game_date, home_team FROM player_lines"
    games = con.execute(f"""
        SELECT game_date, home_team FROM games
        WHERE season = (SELECT MAX(season) FROM games) AND (game_date, home_team) NOT IN ({done})
        UNION SELECT game_date, home_team FROM upcoming""").fetchall()
    today = set(con.execute("SELECT game_date, home_team FROM upcoming"))
    con.execute("DELETE FROM other_lines")
    names = dict(con.execute("SELECT espn_id, name FROM espn_players"))

    with ThreadPoolExecutor(WORKERS) as pool:
        dates = sorted({date for date, _ in games})
        espn = {(date, e["home"]): e["espn_id"]
                for date, events in zip(dates, pool.map(get_events, dates)) for e in events}
        games = [g for g in games if g in espn]
        rows = 0
        # 50 games at a time, so nothing is lost if the script is stopped
        for i in range(0, len(games), 50):
            part = games[i:i + 50]
            lines = list(pool.map(get_lines, [espn[g] for g in part]))
            new = {key[0] for game, _ in lines for key in game} - set(names)
            for espn_id, name in pool.map(get_name, new):
                if name:
                    names[espn_id] = name
                    con.execute("INSERT OR REPLACE INTO espn_players VALUES (?,?)", (espn_id, name))
            for (date, home), (game, other) in zip(part, lines):
                for (player, stat), values in game.items():
                    if player in names:
                        con.execute("INSERT OR REPLACE INTO player_lines VALUES (?,?,?,?,?,?,?)",
                                    (date, home, names[player], stat, *values))
                        rows += 1
                if (date, home) in today:
                    con.executemany("INSERT OR REPLACE INTO other_lines VALUES (?,?,?,?)",
                                    [(names[p], stat, line, odds)
                                     for (p, stat, line), odds in other.items() if p in names])
            con.commit()
    con.close()
    print(f"player odds: {rows} lines from {len(games)} games")


if __name__ == "__main__":
    main()
