"""Over/under: how many points will both teams score together? Linear regression."""
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LinearRegression

from features import build_games, read_db
from game_model import TEST, TRAIN

TOTAL_FEATURES = ["home_scored", "home_allowed", "away_scored", "away_allowed", "missing_sum"]


def build_totals(teams):
    """One row per game with the averages of both teams from the last 10 games."""
    home = teams[teams["is_home"] == 1].set_index("game_id")
    away = teams[teams["is_home"] == 0].set_index("game_id")
    df = home[["season", "game_date"]].copy()
    df["home_scored"], df["home_allowed"] = home["scored_avg"], home["allowed_avg"]
    df["away_scored"], df["away_allowed"] = away["scored_avg"], away["allowed_avg"]
    df["missing_sum"] = home["missing"] + away["missing"]
    df["points"] = home["pts"] + away["pts"]
    return df.dropna(subset=TOTAL_FEATURES)


def train_model(train):
    """Returns the model and the usual size of its error."""
    model = LinearRegression().fit(train[TOTAL_FEATURES], train["points"])
    error = (train["points"] - model.predict(train[TOTAL_FEATURES])).std()
    return model, error


def prob_over(expected, error, line):
    return norm.sf(line, expected, error)


def main():
    games, players, odds, _, injuries = read_db()
    _, teams = build_games(games, players, injuries)
    df = build_totals(teams)
    model, error = train_model(df[df["season"].isin(TRAIN)])
    df = df.merge(odds[["game_id", "total"]], on="game_id").dropna(subset=["total"])

    for season in TEST:
        test = df[(df["season"] == season) & (df["points"] != df["total"])]
        expected = model.predict(test[TOTAL_FEATURES])
        over = test["points"] > test["total"]
        right = ((expected > test["total"]) == over).mean()
        print(f"{season} ({len(test)} games): average error model "
              f"{np.abs(expected - test['points']).mean():.1f}, bookmaker "
              f"{np.abs(test['total'] - test['points']).mean():.1f}, "
              f"right side of the line {right:.1%} (about 52.4 % is needed for profit)")


if __name__ == "__main__":
    main()
