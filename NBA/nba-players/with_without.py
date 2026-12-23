"""How much is a player worth? Compares games with him and without him (this season).

python nba-players/with_without.py                                        best players by value
python nba-players/with_without.py "Luka Doncic"                          his team and teammates
python nba-players/with_without.py "Austin Reaves" --without "Luka Doncic"
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nba-model"))
from features import DB, name_key

MIN_GAMES = 5    # fewer games with or without him say almost nothing


def load_season():
    """Games and box scores of this season, with quarter points as columns q1-q4."""
    con = sqlite3.connect(DB, timeout=60)
    games = pd.read_sql("SELECT * FROM games WHERE season = (SELECT MAX(season) FROM games) "
                        "ORDER BY game_date", con)
    players = pd.read_sql("SELECT p.* FROM player_stats p JOIN games USING (game_id) "
                          "WHERE season = (SELECT MAX(season) FROM games)", con)
    con.close()
    box = players[players["period"] == 0].drop(columns="period")
    quarters = players[players["period"] > 0].pivot(
        index=["game_id", "player_id"], columns="period", values="pts")
    quarters.columns = [f"q{q}" for q in quarters.columns]
    box = box.merge(quarters.reset_index(), on=["game_id", "player_id"], how="left")
    box[["q1", "q2", "q3", "q4"]] = box[["q1", "q2", "q3", "q4"]].fillna(0)
    box = box.merge(games[["game_id", "game_date"]], on="game_id")
    return games, box.sort_values("game_date")


def find_player(box, name):
    """Returns (player_id, full name, current team) or None."""
    rows = box[box["player_name"].map(name_key) == name_key(name)]
    if rows.empty:
        return None
    last = rows.iloc[-1]
    return last["player_id"], last["player_name"], last["team"]


def team_results(games, team):
    """All games of one team: date, opponent, points, margin."""
    g = games[(games["home_team"] == team) | (games["away_team"] == team)].copy()
    home = g["home_team"] == team
    g["opp"] = g["away_team"].where(home, g["home_team"])
    g["where"] = home.map({True: "home", False: "away"})
    g["scored"] = g["home_pts"].where(home, g["away_pts"])
    g["allowed"] = g["away_pts"].where(home, g["home_pts"])
    g["margin"] = g["scored"] - g["allowed"]
    return g[["game_id", "game_date", "opp", "where", "scored", "allowed", "margin"]]


def split_games(games, box, player_id, team):
    """Games of the team with column 'played' (did this player play?)"""
    results = team_results(games, team)
    mine = box[box["player_id"] == player_id]
    if mine["team"].nunique() > 1:  # traded: ignore team games before he came
        first = mine[mine["team"] == team]["game_date"].min()
        results = results[results["game_date"] >= first]
    return results.assign(played=results["game_id"].isin(mine["game_id"]))


def team_with_without(split):
    t = split.assign(win=split["margin"] > 0).groupby("played").agg(
        games=("win", "size"), wins=("win", "mean"), scored=("scored", "mean"),
        allowed=("allowed", "mean"), margin=("margin", "mean"))
    return t.rename(index={True: "with him", False: "without him"}).sort_index(ascending=False)


def teammate_with_without(split, box, player_id):
    """Averages of one player in games with and without the other player."""
    mine = box[box["player_id"] == player_id].merge(split[["game_id", "played"]], on="game_id")
    t = mine.groupby("played")[["min", "pts", "q1", "q2", "q3", "q4", "reb", "ast", "fga"]].mean()
    t.insert(0, "games", mine.groupby("played").size())
    return t.rename(index={True: "with him", False: "without him"}).sort_index(ascending=False)


def teammates_change(split, box, team, player_id):
    """Who scores more when he does not play?"""
    mates = box[(box["team"] == team) & (box["player_id"] != player_id)]
    mates = mates.merge(split[["game_id", "played"]], on="game_id")
    t = mates.pivot_table(index="player_name", columns="played", values=["pts", "min"],
                          aggfunc=["mean", "count"])
    if len(split["played"].unique()) < 2:
        return pd.DataFrame()
    out = pd.DataFrame({
        "games with": t[("count", "pts", True)], "games without": t[("count", "pts", False)],
        "pts with": t[("mean", "pts", True)], "pts without": t[("mean", "pts", False)],
        "min with": t[("mean", "min", True)], "min without": t[("mean", "min", False)]})
    out["pts change"] = out["pts without"] - out["pts with"]
    # one or two games would only show luck
    out = out[(out["games with"] >= 3) & (out["games without"] >= 3)]
    return out.sort_values("pts change", ascending=False)


def value_table(games, box):
    """Value = team margin with the player minus team margin without him.

    It is not adjusted for the opponent or for other missing players.
    """
    rows = []
    regulars = box.groupby("player_id").filter(lambda d: len(d) >= MIN_GAMES and d["min"].mean() >= 20)
    for player_id, mine in regulars.groupby("player_id"):
        team = mine["team"].iloc[-1]
        split = split_games(games, box, player_id, team)
        with_him, without = split[split["played"]], split[~split["played"]]
        if len(with_him) < MIN_GAMES or len(without) < MIN_GAMES:
            continue
        rows.append({"player": mine["player_name"].iloc[-1], "team": team,
                     "pts": mine["pts"].mean(), "min": mine["min"].mean(),
                     "games with": len(with_him), "games without": len(without),
                     "wins with": (with_him["margin"] > 0).mean(),
                     "wins without": (without["margin"] > 0).mean(),
                     "value": with_him["margin"].mean() - without["margin"].mean()})
    return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player", nargs="?")
    parser.add_argument("--without")
    args = parser.parse_args()

    games, box = load_season()
    if not args.player:
        print(value_table(games, box).head(25).round(2).to_string())
        return

    names = [args.player] + ([args.without] if args.without else [])
    found = [find_player(box, n) for n in names]
    if None in found:
        raise SystemExit(f"Player not found this season: {names[found.index(None)]}")
    player_id, name, team = found[0]

    if args.without:
        other_id, other, other_team = found[1]
        if other_team != team:
            raise SystemExit(f"{name} ({team}) and {other} ({other_team}) are not teammates.")
        print(f"{name}, games with and without {other}")
        split = split_games(games, box, other_id, team)
        print(teammate_with_without(split, box, player_id).round(2).to_string())
    else:
        print(f"{team} with and without {name}")
        split = split_games(games, box, player_id, team)
        print(team_with_without(split).round(2).to_string())
        print()
        print(teammates_change(split, box, team, player_id).round(1).to_string())


if __name__ == "__main__":
    main()
