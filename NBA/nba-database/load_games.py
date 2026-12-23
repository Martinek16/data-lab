"""Load teams, games, team stats and player stats (whole game + quarters) into nba.db."""
import sqlite3
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, playergamelogs, playerindex

HERE = Path(__file__).resolve().parent
DB = HERE / "nba.db"
TEAMS_CSV = HERE.parent / "nba-data" / "nba.data.csv"

SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
CURRENT_SEASON = SEASONS[-1]

TEAM_COLS = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
             "ast", "stl", "blk", "tov", "pf"]
PLAYER_COLS = ["min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
               "ast", "stl", "blk", "tov", "pf", "plus_minus"]


def save(con, table, df):
    """INSERT OR REPLACE, so running the script twice gives the same result."""
    cols = ", ".join(df.columns)
    marks = ", ".join("?" * len(df.columns))
    rows = df.astype(object).where(df.notna(), None).values.tolist()
    con.executemany(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({marks})", rows)


def load_teams(con):
    teams = pd.read_csv(TEAMS_CSV)
    save(con, "teams", teams[["team_id", "abbr", "name", "city", "conference",
                              "division", "arena", "timezone"]])


def load_team_games(con, season):
    df = leaguegamelog.LeagueGameLog(season=season, timeout=60).get_data_frames()[0]
    df.columns = df.columns.str.lower()
    df = df.rename(columns={"team_abbreviation": "team"})
    df = df[df["wl"].notna()]  # finished games only

    # "BOS vs. NYK" = Boston at home, "NYK @ BOS" = New York away.
    # On neutral courts both rows can have the same text, so read it only once per game.
    first = df.drop_duplicates("game_id").copy()
    away_home = first["matchup"].str.extract(r"^(\w+) @ (\w+)$")
    home_away = first["matchup"].str.extract(r"^(\w+) vs\. (\w+)$")
    first["home_team"] = home_away[0].fillna(away_home[1])
    first["away_team"] = home_away[1].fillna(away_home[0])
    first["season"] = season

    pts = df.set_index(["game_id", "team"])["pts"]
    first["home_pts"] = [pts[(g, t)] for g, t in zip(first["game_id"], first["home_team"])]
    first["away_pts"] = [pts[(g, t)] for g, t in zip(first["game_id"], first["away_team"])]

    save(con, "games", first[["game_id", "season", "game_date", "home_team", "away_team",
                              "home_pts", "away_pts"]])
    save(con, "team_stats", df[["game_id", "team"] + TEAM_COLS])
    return set(first["game_id"])


def load_player_games(con, season, game_ids):
    for period in range(5):
        df = playergamelogs.PlayerGameLogs(
            season_nullable=season, season_type_nullable="Regular Season",
            period_nullable=period, timeout=60).get_data_frames()[0]
        df.columns = df.columns.str.lower()
        df = df.rename(columns={"team_abbreviation": "team"})
        df = df[df["game_id"].isin(game_ids)].copy()
        df["period"] = period
        save(con, "player_stats",
             df[["game_id", "player_id", "player_name", "team", "period"] + PLAYER_COLS])
        time.sleep(1)  # stats.nba.com blocks fast clients


def load_player_info(con):
    df = playerindex.PlayerIndex(season=CURRENT_SEASON, timeout=60).get_data_frames()[0]
    df.columns = df.columns.str.lower()
    df = df.rename(columns={"person_id": "player_id", "jersey_number": "jersey"})
    save(con, "players", df[["player_id", "position", "height", "weight", "jersey", "country"]])


def main():
    con = sqlite3.connect(DB)
    con.executescript((HERE / "schema.sql").read_text())
    load_teams(con)
    load_player_info(con)

    # a season is complete only if quarter 4 is there too (it is loaded last)
    done = {row[0] for row in con.execute(
        "SELECT DISTINCT season FROM games JOIN player_stats USING (game_id) WHERE period = 4")}

    for season in SEASONS:
        if season in done and season != CURRENT_SEASON:
            continue
        game_ids = load_team_games(con, season)
        load_player_games(con, season, game_ids)
        con.commit()
        print(f"{season}: {len(game_ids)} games")
    con.close()


if __name__ == "__main__":
    main()
