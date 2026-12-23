"""Data analysis of this season: home court, days off and how good the bookmaker odds are."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parent.parent / "nba-database" / "nba.db"
SEASON = "2026-27"

HOME_COURT = """
SELECT COUNT(*) AS games,
       AVG(home_pts > away_pts) AS home_win,
       AVG(home_pts - away_pts) AS home_margin,
       AVG(home_pts + away_pts) AS total_points
FROM games WHERE season = :season
"""

# LAG gives the date of the previous game of the same team
REST = """
WITH team_games AS (
    SELECT game_date, home_team AS team, home_pts - away_pts AS margin, 1 AS is_home FROM games WHERE season = :season
    UNION ALL
    SELECT game_date, away_team, away_pts - home_pts, 0 FROM games WHERE season = :season
), with_rest AS (
    SELECT *, julianday(game_date) - julianday(LAG(game_date) OVER (
        PARTITION BY team ORDER BY game_date)) - 1 AS days_off
    FROM team_games
)
SELECT CASE WHEN days_off >= 3 THEN '3+' ELSE CAST(CAST(days_off AS INT) AS TEXT) END AS days_off,
       is_home, COUNT(*) AS games, AVG(margin > 0) AS win, AVG(margin) AS margin
FROM with_rest WHERE days_off IS NOT NULL
GROUP BY 1, 2
"""

ODDS = "SELECT * FROM odds JOIN games USING (game_id) WHERE season = :season"


def title(text):
    print(f"\n=== {text} ===")


def home_court(con):
    title("Home court ")
    print(pd.read_sql(HOME_COURT, con, params={"season": SEASON}).round(3).to_string(index=False))


def rest(con):
    title("Days off before the game")
    df = pd.read_sql(REST, con, params={"season": SEASON})
    print(df.round(3).to_string(index=False))


def bookmaker(con):
    title("Bookmaker odds")
    df = pd.read_sql(ODDS, con, params={"season": SEASON})
    df["home_win"] = df["home_pts"] > df["away_pts"]
    total = 1 / df["home_close"] + 1 / df["away_close"]
    df["prob"] = 1 / df["home_close"] / total
    print(f"{len(df)} games, bookmaker margin {(total - 1).mean():.1%}")
    print(f"favourite wins {((df['prob'] > 0.5) == df['home_win']).mean():.1%}")
    spread_error = (df["home_pts"] - df["away_pts"] + df["spread"]).abs().mean()
    total_error = (df["home_pts"] + df["away_pts"] - df["total"]).abs().mean()
    print(f"average error: spread {spread_error:.1f} points, total {total_error:.1f} points")

    # one unit on every team in the group
    sides = pd.concat([
        pd.DataFrame({"odds": df["home_close"], "prob": df["prob"], "win": df["home_win"]}),
        pd.DataFrame({"odds": df["away_close"], "prob": 1 - df["prob"], "win": ~df["home_win"]})])
    sides["profit"] = np.where(sides["win"], sides["odds"] - 1, -1)
    groups = pd.cut(sides["odds"], [1, 1.25, 1.5, 2, 3, 5, 100])
    print(sides.groupby(groups, observed=True).agg(
        bets=("odds", "size"), expected=("prob", "mean"), won=("win", "mean"),
        roi=("profit", "mean")).round(3).to_string())


def odds_movement(con):
    """Big moves are the first thing to check when looking for suspicious betting.

    Usually there is a normal reason, most often news about an injury.
    """
    title("Biggest odds movements")
    df = pd.read_sql(ODDS + " AND home_open IS NOT NULL AND away_open IS NOT NULL", con, params={"season": SEASON})
    before = 1 / df["home_open"] / (1 / df["home_open"] + 1 / df["away_open"])
    after = 1 / df["home_close"] / (1 / df["home_close"] + 1 / df["away_close"])
    df["move"] = after - before

    # e.g. SAS-DAL 2026-11-04: ESPN has the opening odds of both teams swapped (6.03 -> 1.16)
    wrong = df["move"].abs() > 0.4
    print(f"removed because the opening odds are probably wrong: {wrong.sum()}")
    df, before, after = df[~wrong].copy(), before[~wrong], after[~wrong]
    df["z"] = (df["move"] - df["move"].mean()) / df["move"].std()
    df["home_win"] = (df["home_pts"] > df["away_pts"]).astype(int)
    print(f"{len(df)} games, usual move {df['move'].std():.1%}, more than 3 std: "
          f"{(df['z'].abs() > 3).sum()} games")
    print(f"brier: opening {((before - df['home_win']) ** 2).mean():.4f}, "
          f"closing {((after - df['home_win']) ** 2).mean():.4f}")
    biggest = df.reindex(df["z"].abs().sort_values(ascending=False).index).head(10)
    print(biggest[["game_date", "home_team", "away_team", "home_open", "home_close",
                   "move", "z", "home_win"]].round(2).to_string(index=False))


def main():
    con = sqlite3.connect(DB, timeout=60)
    home_court(con)
    rest(con)
    bookmaker(con)
    odds_movement(con)
    con.close()


if __name__ == "__main__":
    main()
