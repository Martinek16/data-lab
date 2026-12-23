"""Who wins the game? Logistic regression, compared with the bookmaker."""
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import GAME_FEATURES, build_games, read_db

TRAIN = ["2022-23", "2023-24", "2024-25"]
TEST = ["2025-26", "2026-27"]
MARGIN_ERROR = 13    # usual error (std) of the predicted point difference
MIN_EDGE = 0.05      # bet only if the model expects at least 5 % profit


def train_model(df, features=GAME_FEATURES):
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(df[features], df["home_win"])


def expected_margin(prob):
    """Win chance of the home team -> points. 50 % is 0 points, 68 % is about 6."""
    return norm.ppf(prob) * MARGIN_ERROR


def prob_cover(margin, spread):
    """Chance that the home team wins against the handicap (spread -4.5 = must win by 5)."""
    return norm.cdf((margin + spread) / MARGIN_ERROR)


def fair_prob(home_odds, away_odds):
    """Remove the bookmaker margin: 1/odds for both teams adds up to more than 1."""
    return (1 / home_odds) / (1 / home_odds + 1 / away_odds)


def simulate_bets(df, prob):
    """One unit on every bet where the model sees value. Returns profit of each bet."""
    home_edge = prob * df["home_close"] - 1
    away_edge = (1 - prob) * df["away_close"] - 1
    home_profit = np.where(df["home_win"] == 1, df["home_close"] - 1, -1)
    away_profit = np.where(df["home_win"] == 0, df["away_close"] - 1, -1)
    bet_home = (home_edge > MIN_EDGE) & (home_edge >= away_edge)
    bet_away = (away_edge > MIN_EDGE) & ~bet_home
    return np.concatenate([home_profit[bet_home], away_profit[bet_away]])


def simulate_favourites(df, prob, market, limit=0.6):
    """The green percentages on the website: the model and the bookmaker both give the team 60 % or more."""
    home = (prob >= limit) & (market >= limit)
    away = (prob <= 1 - limit) & (market <= 1 - limit)
    home_profit = np.where(df["home_win"] == 1, df["home_close"] - 1, -1)
    away_profit = np.where(df["home_win"] == 0, df["away_close"] - 1, -1)
    return np.concatenate([home_profit[home], away_profit[away]])


def show(name, y, prob):
    print(f"  {name:<22} accuracy {accuracy_score(y, prob > 0.5):.3f}   "
          f"brier {brier_score_loss(y, prob):.4f}   log loss {log_loss(y, prob):.4f}")


def main():
    games, players, odds, _, injuries = read_db()
    df, _ = build_games(games, players, injuries)
    train = df[df["season"].isin(TRAIN)]
    model = train_model(train)
    elo_model = train_model(train, ["elo_diff"])

    print("Weights (standardized features):")
    for name, w in zip(GAME_FEATURES, model[-1].coef_[0]):
        print(f"  {name:<14} {w:+.3f}")

    df = df.merge(odds, on="game_id")
    for season in TEST:
        test = df[df["season"] == season]
        y = test["home_win"]
        prob = model.predict_proba(test[GAME_FEATURES])[:, 1]
        market = fair_prob(test["home_close"], test["away_close"])

        print(f"\n{season} ({len(test)} games)")
        show("always same prob.", y, np.full(len(y), train["home_win"].mean()))
        show("only elo", y, elo_model.predict_proba(test[["elo_diff"]])[:, 1])
        show("our model", y, prob)
        show("bookmaker", y, market)

        result = test["home_pts"] - test["away_pts"] + test["spread"]
        cover = prob_cover(expected_margin(prob), test["spread"]) > 0.5
        valid = test["spread"].notna() & (result != 0)
        print(f"  handicap: right side in {(cover == (result > 0))[valid].mean():.1%} of {valid.sum()} games")

        safe = simulate_favourites(test, prob, market)
        print(f"  both at least 60 %: {len(safe)} bets, won {(safe > 0).mean():.1%}, ROI {safe.mean():+.1%}")

        profit = simulate_bets(test, prob)
        # bootstrap: how much could ROI change just because of luck
        rng = np.random.default_rng(1)
        rois = rng.choice(profit, (2000, len(profit))).mean(axis=1)
        low, high = np.percentile(rois, [2.5, 97.5])
        print(f"  value bets: {len(profit)}, ROI {profit.mean():+.1%} "
              f"(95 % interval {low:+.1%} to {high:+.1%})")


if __name__ == "__main__":
    main()
