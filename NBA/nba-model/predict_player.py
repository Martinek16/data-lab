"""Points of one player in today's game.

python nba-model/predict_player.py "LeBron James" --period 1 --line 6.5
"""
import argparse

import numpy as np
import pandas as pd

from features import (PLAYER_FEATURES, add_upcoming, build_games, build_players, name_key,
                      read_db)
from player_model import prob_over, regulars, similar_games, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player")
    parser.add_argument("--period", type=int, default=0, choices=range(5),
                        help="0 = whole game, 1-4 = quarter")
    parser.add_argument("--line", type=float, help="for example 24.5")
    args = parser.parse_args()

    games, players, _, upcoming, injuries = read_db()
    key = name_key(args.player)
    rows = players[(players["period"] == 0) & (players["player_name"].map(name_key) == key)]
    if rows.empty:
        raise SystemExit(f"Player not found: {args.player}")
    rows = rows.merge(games[["game_id", "game_date"]], on="game_id").sort_values("game_date")
    last = rows.iloc[-1]

    game = upcoming[(upcoming["home_team"] == last["team"]) | (upcoming["away_team"] == last["team"])]
    if game.empty:
        raise SystemExit(f"{last['team']} has no upcoming game today.")
    game = game.iloc[0]

    report = injuries[injuries["player"].map(name_key) == key]
    status = report["status"].iloc[0] if len(report) else "not on the injury report"
    if status == "OUT":
        raise SystemExit(f"{last['player_name']} is OUT: {report['reason'].iloc[0]}")

    _, teams = build_games(add_upcoming(games, upcoming), players, injuries)
    next_player = pd.DataFrame([{"game_id": "next_" + game["home_team"],
                                 "player_id": last["player_id"],
                                 "player_name": last["player_name"], "team": last["team"]}])
    df = build_players(teams, players, args.period, next_player)
    is_new = df["game_id"].str.startswith("next_")
    if not is_new.any():
        raise SystemExit("Not enough games this season for a prediction.")

    model, history = train_model(regulars(df[~is_new], players))
    row = df[is_new].iloc[0]
    mean = model.predict(df[is_new][PLAYER_FEATURES])[0]
    low, high = np.percentile(similar_games(mean, history), [10, 90])

    part = "whole game" if args.period == 0 else f"quarter {args.period}"
    print(f"{row['player_name']} ({row['team']}) vs {row['opp']}, {part}, status: {status}")
    print(f"expected {mean:.1f} points, 80 % interval {low:.0f}-{high:.0f}, last 10 games {row['pts_avg']:.1f}")
    print(f"missing teammates: {row['team_missing']:.0f} points per game")
    line = args.line if args.line is not None else int(row["pts_avg"]) + 0.5
    p = prob_over(mean, history, line)
    print(f"P(over {line}) = {p:.0%}" + (f"   fair odds {1 / p:.2f}" if p > 0 else ""))


if __name__ == "__main__":
    main()
