"""Points of a player in a game or a quarter, as a distribution.

The model predicts the average. For P(over line) we look at 1000 past games with a similar
prediction and count how many times the player scored more than the line.
(A negative binomial distribution was tried first. It was wrong for low numbers,
because points come in twos and threes: it said 65 % when the real number was 52 %.)
"""
import os
import sys

# without this scikit-learn prints a long warning on Windows 11 (must be below the real count)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(os.cpu_count() - 1, 1)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error

from features import (PLAYER_FEATURES, build_games, build_players, last_games_average,
                      read_db)
from game_model import TEST, TRAIN

MIN_MINUTES = 15     # only players who play enough to have a betting line
SIMILAR = 1000       # number of past games used for the distribution


def regulars(df, players):
    """Players with 15+ minutes per game in the last 10 games."""
    minutes = players[players["period"] == 0][["game_id", "player_id", "min"]]
    minutes = minutes.rename(columns={"min": "game_min"})
    df = df.merge(minutes, on=["game_id", "player_id"], how="left")
    df = df.sort_values(["game_date", "game_id"])
    df["game_min_avg"] = last_games_average(df, "game_min", 10, 1)
    return df[df["game_min_avg"] >= MIN_MINUTES]


def train_model(train):
    """Returns the model and its history: predictions on past games and the real points."""
    model = HistGradientBoostingRegressor(loss="poisson", max_iter=150, learning_rate=0.05,
                                          max_leaf_nodes=15, random_state=1)
    model.fit(train[PLAYER_FEATURES], train["pts"])
    predicted = model.predict(train[PLAYER_FEATURES])
    order = np.argsort(predicted)
    return model, (predicted[order], train["pts"].to_numpy()[order])


def similar_games(mean, history):
    """Real points from the past games with the most similar prediction."""
    predicted, points = history
    start = np.searchsorted(predicted, mean) - SIMILAR // 2
    start = np.clip(start, 0, max(len(predicted) - SIMILAR, 0))
    return points[start:start + SIMILAR]


def prob_over(mean, history, line):
    """P(points > line) = how often it happened in similar games"""
    return (similar_games(mean, history) > line).mean()


def evaluate(period):
    games, players, _, _, injuries = read_db()
    _, teams = build_games(games, players, injuries)
    df = regulars(build_players(teams, players, period), players)
    train = df[df["season"].isin(TRAIN)]
    test = df[df["season"].isin(TEST)]
    y = test["pts"]

    model, history = train_model(train)
    mean = model.predict(test[PLAYER_FEATURES])
    # baseline: the player scores his average of the last 10 games
    base = test["pts_avg"]

    # we have no player odds, so the line is the last-10 average rounded to .5
    line = np.floor(base) + 0.5
    over = (y > line).astype(int)
    p_model = np.array([prob_over(m, history, x) for m, x in zip(mean, line)])

    print(f"\n{'Whole game' if period == 0 else f'Quarter {period}'} ({len(test)} rows)")
    print(f"  average error   baseline {mean_absolute_error(y, base):.3f}   "
          f"model {mean_absolute_error(y, mean):.3f}")
    print(f"  brier (over)    always 50 % {brier_score_loss(over, np.full(len(over), 0.5)):.4f}   "
          f"model {brier_score_loss(over, p_model):.4f}")
    print("  model says over -> really over")
    for low in np.arange(0.2, 0.8, 0.1):
        rows = (p_model >= low) & (p_model < low + 0.1)
        if rows.sum() > 100:
            print(f"    {p_model[rows].mean():.0%} -> {over[rows].mean():.0%}  ({rows.sum()} rows)")


if __name__ == "__main__":
    for p in [int(x) for x in sys.argv[1:]] or [0, 1]:
        evaluate(p)
