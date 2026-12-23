"""Our picks for the games that are already finished.

today.py saves the picks before the games. If the script did not run on some day, the picks are
calculated here later: the models learn only from past seasons and every feature is from before
the game. One thing is still easier than in real life: we know who did not play.
"""
import sqlite3

import numpy as np
import pandas as pd

from features import (DB, GAME_FEATURES, PLAYER_FEATURES, build_games, build_players, name_key,
                      read_db, read_player_odds)
from game_model import train_model as train_winner
from player_bets import STATS, best_over, top_bets
from player_model import regulars, similar_games
from player_model import train_model as train_player
from simulation import predict_game
from total_model import TOTAL_FEATURES, build_totals
from total_model import train_model as train_total

COLUMNS = ["game_date", "home_team", "away_team", "kind", "player_id", "name", "side", "line",
           "odds", "model", "saved"]


def game_picks(df, teams, odds, now):
    """Winner, our spread and our total for every game of this season."""
    totals = build_totals(teams)
    test = df[df["season"] == now].merge(odds, on="game_id").merge(
        totals[TOTAL_FEATURES], left_on="game_id", right_index=True)
    prob = train_winner(df[df["season"] != now]).predict_proba(test[GAME_FEATURES])[:, 1]
    past = totals[totals["season"] != now]
    points = train_total(past)[0].predict(test[TOTAL_FEATURES])
    rows = []
    for g, chance, total in zip(test.itertuples(), prob, points):
        p = predict_game(chance, total, past["points"].mean())
        side, over = p["winner"], p["total_side"]
        home = side == "home"
        team = g.home_team if home else g.away_team
        bets = [("winner", team, side, None, p["win"] if home else 1 - p["win"], g.home_close if home else g.away_close),
                ("handicap", team, side, *p[side + "_line"], None),
                ("total", over.capitalize(), over, *p[over + "_line"], None)]
        rows += [{"game_date": g.game_date, "home_team": g.home_team, "away_team": g.away_team, "player_id": 0,
                  "kind": kind, "name": name, "side": side, "line": line, "model": model, "odds": price}
                 for kind, name, side, line, model, price in bets]
    return pd.DataFrame(rows)


def player_picks(teams, players, games, now):
    """The best line of every player with a bookmaker line, for every game of this season."""
    lines, _ = read_player_odds()
    lines = set(zip(lines["game_date"], lines["key"], lines["stat"]))
    home_team = games.set_index("game_id")[["home_team", "away_team"]].to_dict("index")
    rows = []
    for stat in STATS:
        df = build_players(teams, players, 0, stat=stat)
        df = regulars(df, players)
        model, history = train_player(df[df["season"] != now])
        test = df[df["season"] == now].copy()
        test["expected"] = model.predict(test[PLAYER_FEATURES])
        box = players[(players["period"] == 0) & players["game_id"].isin(games[games["season"] == now]["game_id"])]
        box = box.merge(games[["game_id", "game_date"]], on="game_id").sort_values("game_date")
        seasons = {pid: (mine["game_date"].to_numpy(), mine[stat].to_numpy()) for pid, mine in box.groupby("player_id")}
        for p in test.itertuples():
            if (p.game_date, name_key(p.player_name), stat) not in lines:
                continue
            dates, values = seasons[p.player_id]
            bet = best_over(similar_games(p.expected, history), values[dates < p.game_date], stat)
            rows.append({"game_date": p.game_date, **home_team[p.game_id], "player_id": p.player_id,
                         "name": p.player_name, "kind": stat, "side": "over", "odds": None, **bet})
    return pd.DataFrame(rows)


def save_picks(picks, saved):
    con = sqlite3.connect(DB, timeout=60)
    rows = picks.assign(saved=saved)[COLUMNS].astype(object)
    for day, home in set(zip(rows["game_date"], rows["home_team"])):
        con.execute("DELETE FROM picks WHERE game_date = ? AND home_team = ?", (day, home))
    con.executemany(f"INSERT INTO picks VALUES ({','.join('?' * len(COLUMNS))})",
                    rows.where(rows.notna(), None).values.tolist())
    con.commit()
    con.close()


def grade(picks, games, box):
    """Adds the result: won (True, False or None if the bet does not count), real number, profit of 1 unit"""
    df = picks.merge(games[["game_id", "game_date", "home_team", "home_pts", "away_pts"]],
                     on=["game_date", "home_team"])
    df = df.merge(box[["game_id", "player_id", *STATS]], on=["game_id", "player_id"], how="left")
    margin, total = df["home_pts"] - df["away_pts"], df["home_pts"] + df["away_pts"]
    own_margin = margin.where(df["side"] == "home", -margin)
    df["real"] = np.select([df["kind"].isin(["winner", "handicap"]), df["kind"] == "total",
                            *[df["kind"] == s for s in STATS]], [own_margin, total, *[df[s] for s in STATS]], np.nan)
    line = df["line"].astype(float)
    # winner: margin > 0, handicap: margin + line > 0, others: number compared with the line
    above = np.select([df["kind"] == "winner", df["kind"] == "handicap"], [df["real"], df["real"] + line], df["real"] - line)
    above = pd.Series(above, index=df.index).where(df["side"] != "under", -above)
    counts = above.notna() & (above != 0)   # the player did not play, or exactly on the line
    df["won"] = (above > 0).astype(object).where(counts, None)
    df["profit"] = np.where(above > 0, df["odds"].astype(float) - 1, -1.0)
    df["profit"] = df["profit"].where(counts & df["odds"].notna())
    return df


def main():
    games, players, odds, _, injuries = read_db()
    now = games["season"].max()
    con = sqlite3.connect(DB, timeout=60)
    done = set(con.execute("SELECT game_date, home_team FROM picks"))
    con.close()
    df, teams = build_games(games, players, injuries)
    test = df[(df["season"] == now) & df["game_id"].isin(odds["game_id"])]
    missing = {(g.game_date, g.home_team) for g in test.itertuples()} - done
    if not missing:
        print("picks: nothing new")
        return
    picks = pd.concat([game_picks(df, teams, odds, now), top_bets(player_picks(teams, players, games, now))])
    keep = [key in missing for key in zip(picks["game_date"], picks["home_team"])]
    save_picks(picks[keep], "after")
    print(f"picks: {sum(keep)} picks for {len(missing)} finished games")


if __name__ == "__main__":
    main()
