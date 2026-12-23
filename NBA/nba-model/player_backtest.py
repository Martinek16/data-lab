"""Points, rebounds and assists against real bookmaker lines of this season."""
import numpy as np
from sklearn.metrics import brier_score_loss

from features import (PLAYER_FEATURES, build_games, build_players, name_key, read_db,
                      read_player_odds)
from game_model import TEST
from player_bets import best_over
from player_model import prob_over, regulars, similar_games, train_model


def test_stat(stat, teams, players, odds):
    df = regulars(build_players(teams, players, 0, stat=stat), players)
    this_season = df["season"] == df["season"].max()
    model, history = train_model(df[~this_season])   # only past seasons

    test = df[this_season].copy()
    test["key"] = test["player_name"].map(name_key)
    odds = odds[odds["stat"] == stat].drop(columns=["player", "home_team"])
    test = test.merge(odds, on=["game_date", "key"])
    test["expected"] = model.predict(test[PLAYER_FEATURES])
    test["prob"] = [prob_over(m, history, x) for m, x in zip(test["expected"], test["line"])]
    test["over"] = test["pts"] > test["line"]
    market = (1 / test["over_odds"]) / (1 / test["over_odds"] + 1 / test["under_odds"])

    print(f"\n{stat}: {len(test)} lines, {test['game_date'].min()} to {test['game_date'].max()}")
    print(f"average error: model {(test['expected'] - test['pts']).abs().mean():.2f}, "
          f"bookmaker line {(test['line'] - test['pts']).abs().mean():.2f}")
    print(f"brier: model {brier_score_loss(test['over'], test['prob']):.4f}, "
          f"bookmaker {brier_score_loss(test['over'], market):.4f}")
    print(f"over happened {test['over'].mean():.1%}, bookmaker expected {market.mean():.1%}")

    # bet on the side the model prefers
    bet_over = test["prob"] > 0.5
    won = bet_over == test["over"]
    profit = np.where(won, np.where(bet_over, test["over_odds"], test["under_odds"]) - 1, -1)
    sure = np.maximum(test["prob"], 1 - test["prob"])
    for low in [0.5, 0.55, 0.6, 0.65]:
        rows = (sure >= low).to_numpy()
        if rows.sum() >= 30:
            print(f"  model at least {low:.0%} sure: {rows.sum()} bets, "
                  f"won {won[rows].mean():.1%}, ROI {profit[rows].mean():+.1%}")


def test_best_bets(stat, teams, players):
    """The rule from player_bets.best_over on two seasons: do these bets win as often as we say?"""
    df = regulars(build_players(teams, players, 0, stat=stat), players)
    for season in TEST:
        model, history = train_model(df[df["season"] < season])
        test = df[df["season"] == season]
        before, bets = {}, []
        for p, expected in zip(test.itertuples(), model.predict(test[PLAYER_FEATURES])):
            values = before.setdefault(p.player_id, [])
            if len(values) >= 10:
                bet = best_over(similar_games(expected, history), values, stat)
                if bet["good"]:
                    bets.append((bet["model"], p.pts > bet["line"]))
            values.append(p.pts)
        said, won = np.array(bets).T
        print(f"  best bets {season}: {len(bets)}, we said {said.mean():.1%}, won {won.mean():.1%}")


def main():
    games, players, _, _, injuries = read_db()
    _, teams = build_games(games, players, injuries)
    odds, _ = read_player_odds()
    for stat in ["pts", "reb", "ast"]:
        test_stat(stat, teams, players, odds)
        test_best_bets(stat, teams, players)


if __name__ == "__main__":
    main()
