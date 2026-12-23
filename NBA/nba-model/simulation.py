"""Every game is played 100,000 times, only with our own numbers.

Winner, spread and total come from the same simulations, so they always agree with the expected score.
"""
import numpy as np

from game_model import expected_margin

SIMULATIONS = 100_000
MARGIN_ERROR = 14    # how much real results differ (std) from our expected margin, past seasons 13.9-14.2
TOTAL_ERROR = 18.7   # the same for the total points, 18.5-19.2
SAFE = 0.70          # our spread and total are the hardest lines with at least this chance


def simulate(margin, total):
    """Points of the home and the away team in every simulation."""
    rng = np.random.default_rng(1)
    margins = rng.normal(margin, MARGIN_ERROR, SIMULATIONS)
    totals = rng.normal(total, TOTAL_ERROR, SIMULATIONS)
    home, away = np.rint((totals + margins) / 2), np.rint((totals - margins) / 2)
    tie = home == away   # overtime
    home += np.where(tie & (margins > 0), rng.integers(1, 10, SIMULATIONS), 0)
    away += np.where(tie & (margins <= 0), rng.integers(1, 10, SIMULATIONS), 0)
    return home, away


def share(values):
    """How often is the value above 0? Exactly 0 (the bet does not count) is left out."""
    return float((values > 0).sum() / (values != 0).sum())


def hardest_over(values):
    """The highest line x.5 that the values beat with a chance of at least SAFE."""
    values = np.sort(values)
    return float(values[int((1 - SAFE) * len(values))] - 0.5)


def predict_game(prob, points, usual):
    """prob = win chance of the home team, points = expected total points, both from our models.
    usual = average total points of past games
    """
    home, away = simulate(expected_margin(prob), points)
    margin, total = home - away, home + away
    result = {"win": share(margin), "home": float(home.mean()), "away": float(away.mean()),
              "margin": float(margin.mean()), "total": float(total.mean())}
    # every side has its own best line, so the two are not opposite: {side: (line, chance)}
    for side, values in [("home", margin), ("away", -margin), ("over", total), ("under", -total)]:
        line = hardest_over(values)
        result[side + "_line"] = (line if side == "over" else -line, share(values - line))

    result["winner"] = "home" if result["margin"] > 0 else "away"
    # Over if we expect more points than usual. Not "more than the bookmaker": where we disagree with him
    # he was right more often, so those bets won only 60 % instead of 70 % (three seasons).
    result["total_side"] = "over" if result["total"] > usual else "under"
    return result
