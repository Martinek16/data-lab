"""Features for the models. Everything is calculated only from games BEFORE the game."""
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parent.parent / "nba-database" / "nba.db"

WINDOW = 10          # rolling averages use the last 10 games
MIN_GAMES = 5        # skip the first games of a season, averages are not useful yet
ELO_K = 20
ELO_HOME = 60        # home court in Elo points
ELO_KEEP = 0.75      # between seasons teams move 25 % back to the average

GAME_FEATURES = ["elo_diff", "margin_diff", "rest_diff", "missing_diff"]
PLAYER_FEATURES = ["pts_avg", "min_avg", "pts_season", "fga_avg", "opp_allowed",
                   "team_missing", "is_home", "rest", "pts_last3", "min_last3"]


def name_key(name):
    """'Luka Dončić' and 'Luka Doncic' must be the same player, also with or without Jr."""
    name = re.sub(r"\s*(Jr\.?|Sr\.?|III|II|IV)$", "", name.strip())
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", ascii_name.lower())


def read_db():
    con = sqlite3.connect(DB, timeout=60)
    games = pd.read_sql("SELECT * FROM games ORDER BY game_date, game_id", con)
    players = pd.read_sql("SELECT * FROM player_stats", con)
    odds = pd.read_sql("SELECT * FROM odds", con)
    upcoming = pd.read_sql("SELECT * FROM upcoming", con)
    injuries = pd.read_sql(
        "SELECT * FROM injuries WHERE report = (SELECT MAX(report) FROM injuries)", con)
    con.close()
    return games, players, odds, upcoming, injuries


def read_player_odds():
    con = sqlite3.connect(DB, timeout=60)
    lines = pd.read_sql("SELECT * FROM player_lines", con)
    other = pd.read_sql("SELECT * FROM other_lines", con)
    con.close()
    return (lines.assign(key=lines["player"].map(name_key)),
            other.assign(key=other["player"].map(name_key)))


def add_upcoming(games, upcoming):
    """Upcoming games are added as rows without a result, so they get the same features."""
    new = upcoming[["game_date", "home_team", "away_team"]].copy()
    new["game_id"] = "next_" + new["home_team"]
    new["season"] = games["season"].iloc[-1]
    return pd.concat([games, new], ignore_index=True)


def run_elo(games):
    """Returns (elo difference before every game, ratings after the last game)."""
    elo = defaultdict(lambda: 1500.0)
    season = None
    diffs = []
    for g in games.itertuples():
        if g.season != season:
            for team in elo:
                elo[team] = 1500 + ELO_KEEP * (elo[team] - 1500)
            season = g.season
        diff = elo[g.home_team] - elo[g.away_team] + ELO_HOME
        diffs.append(diff)
        if pd.isna(g.home_pts):
            continue
        expected = 1 / (1 + 10 ** (-diff / 400))
        home_won = g.home_pts > g.away_pts
        margin = abs(g.home_pts - g.away_pts)
        # big wins count more, but less if the favourite wins (same idea as FiveThirtyEight)
        winner_diff = diff if home_won else -diff
        size = (margin + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)
        change = ELO_K * size * (home_won - expected)
        elo[g.home_team] += change
        elo[g.away_team] -= change
    return diffs, dict(elo)


def add_elo(games):
    return games.assign(elo_diff=run_elo(games)[0])


def team_table(games):
    """Two rows per game, one for each team."""
    home = games.rename(columns={"home_team": "team", "away_team": "opp",
                                 "home_pts": "pts", "away_pts": "opp_pts"}).assign(is_home=1)
    away = games.rename(columns={"away_team": "team", "home_team": "opp",
                                 "away_pts": "pts", "home_pts": "opp_pts"}).assign(is_home=0)
    cols = ["game_id", "season", "game_date", "team", "opp", "is_home", "pts", "opp_pts"]
    t = pd.concat([home[cols], away[cols]]).sort_values(["game_date", "game_id"])
    t["margin"] = t["pts"] - t["opp_pts"]

    # shift(1) = the current game is not in its own average
    by_team = t.groupby(["team", "season"])
    t["margin_avg"] = by_team["margin"].transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_GAMES).mean())
    t["allowed_avg"] = by_team["opp_pts"].transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_GAMES).mean())
    t["scored_avg"] = by_team["pts"].transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_GAMES).mean())
    dates = pd.to_datetime(t["game_date"])
    t["rest"] = dates.groupby([t["team"], t["season"]]).diff().dt.days.clip(upper=4)
    return t


def add_missing_points(teams, players, injuries):
    """Points, rebounds and assists per game of the regular players who are not playing.

    Past games: a regular player (20+ min, played in one of the last 5 team games)
    who is not in the box score. The NBA does not publish old injury reports as data.
    Upcoming games: the same players, if the injury report says OUT or DOUBTFUL.
    """
    full = players[players["period"] == 0]
    box = defaultdict(list)   # (game_id, team) -> [(player_id, name, min, pts, reb, ast), ...]
    for game_id, team, *line in full[["game_id", "team", "player_id", "player_name",
                                      "min", "pts", "reb", "ast"]].itertuples(index=False):
        box[(game_id, team)].append(line)
    out = {(r.team, name_key(r.player)) for r in injuries.itertuples()
           if r.status in ("OUT", "DOUBTFUL")}

    result = {}
    for (team, season), team_games in teams.groupby(["team", "season"]):
        history = defaultdict(list)   # player_id -> [(min, pts, reb, ast), ...]
        last_game = {}                # player_id -> number of the last team game he played
        names = {}
        for n, g in enumerate(team_games.itertuples()):
            boxscore = box.get((g.game_id, team))
            played = {row[0] for row in boxscore or []}
            missing = np.zeros(3)
            missing_names = []
            for pid, last in last_game.items():
                if n - last > 5:
                    continue
                recent = history[pid][-WINDOW:]
                if sum(row[0] for row in recent) / len(recent) < 20:
                    continue
                if boxscore is None:
                    is_out = (team, name_key(names[pid])) in out
                else:
                    is_out = pid not in played
                if is_out:
                    missing += np.mean([row[1:] for row in recent], axis=0)
                    missing_names.append(names[pid])
            result[(g.game_id, team)] = (missing, missing_names)
            for pid, name, *line in boxscore or []:
                history[pid].append(line)
                last_game[pid] = n
                names[pid] = name
    keys = list(zip(teams["game_id"], teams["team"]))
    return teams.assign(missing=[result[k][0][0] for k in keys],
                        missing_reb=[result[k][0][1] for k in keys],
                        missing_ast=[result[k][0][2] for k in keys],
                        missing_names=[result[k][1] for k in keys])


def build_games(games, players, injuries):
    """One row per game with features for the win model."""
    games = add_elo(games)
    teams = add_missing_points(team_table(games), players, injuries)
    cols = ["game_id", "margin_avg", "rest", "missing"]
    home = teams[teams["is_home"] == 1][cols].set_index("game_id")
    away = teams[teams["is_home"] == 0][cols].set_index("game_id")
    diff = (home - away).rename(columns={"margin_avg": "margin_diff", "rest": "rest_diff",
                                         "missing": "missing_diff"})
    df = games.merge(diff, left_on="game_id", right_index=True)
    df["home_win"] = (df["home_pts"] > df["away_pts"]).astype(int)
    return df.dropna(subset=GAME_FEATURES), teams


def last_games_average(df, col, window, min_games):
    """Average of the previous games of each player, without the current game."""
    keys = [df["player_id"], df["season"]]
    before = df.groupby(keys)[col].shift(1)
    average = before.groupby(keys).rolling(window, min_periods=min_games).mean()
    return average.reset_index(level=[0, 1], drop=True)


def build_players(teams, players, period, next_players=None, stat="pts"):
    """One row per player and game. period 0 = whole game, 1-4 = quarter.

    stat: pts, reb or ast. The columns are always called pts, so the same model works for all three.
    next_players: rows (game_id, player_id, player_name, team) for upcoming games.
    """
    full = players[players["period"] == 0][["game_id", "player_id", "player_name", "team"]]
    part = players[players["period"] == period][["game_id", "player_id", stat, "min", "fga"]]
    part = part.rename(columns={stat: "pts"})
    # played in the game but not in this quarter = 0 points
    df = full.merge(part, on=["game_id", "player_id"], how="left").fillna(
        {"pts": 0, "min": 0, "fga": 0})
    if next_players is not None:
        df = pd.concat([df, next_players], ignore_index=True)

    if stat != "pts":   # how many rebounds or assists the opponent allows and how many are missing in the team
        total = players[players["period"] == 0].groupby(["game_id", "team"], as_index=False)[stat].sum()
        teams = teams.merge(total.rename(columns={"team": "opp", stat: "opp_stat"}), on=["game_id", "opp"], how="left")
        teams["allowed_avg"] = teams.groupby(["team", "season"])["opp_stat"].transform(
            lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_GAMES).mean())
        teams["missing"] = teams["missing_" + stat]
    info = teams[["game_id", "team", "opp", "season", "game_date", "is_home", "rest", "missing"]]
    df = df.merge(info.rename(columns={"missing": "team_missing"}), on=["game_id", "team"])
    allowed = teams[["game_id", "team", "allowed_avg"]].rename(
        columns={"team": "opp", "allowed_avg": "opp_allowed"})
    df = df.merge(allowed, on=["game_id", "opp"]).sort_values(["game_date", "game_id"])

    for col in ["pts", "min", "fga"]:
        df[col + "_avg"] = last_games_average(df, col, WINDOW, MIN_GAMES)
    for col in ["pts", "min"]:
        df[col + "_last3"] = last_games_average(df, col, 3, 1)
    df["pts_season"] = last_games_average(df, "pts", 100, 1)   # 100 = whole season
    return df.dropna(subset=PLAYER_FEATURES)
