"""The model and the simulation: predict the goals, then play the rest of the season 10,000 times."""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from features import FEATURES, build_rows, pair_features, read_matches
from teams import SEASON

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")   # hides a scikit-learn warning on Windows 11
FIRST_TRAIN_DAY = "2019-07-01"      # before this day the averages and Elo are only warming up
SIMS = 10_000
# (top pair in the table, its opponent in the play-off from places 9-16, from places 17-24)
PARTS = [(1, 15, 17), (7, 9, 23), (3, 13, 19), (5, 11, 21)]
ROUNDS = ["top 8", "top 24", "last 16", "quarter", "semi", "final", "winner"]


def predict_goals(model, rows):
    return np.maximum(model.predict(rows[FEATURES]), 0.05)     # goals can not be negative


def goals_table(model, state, teams):
    """Expected goals for every possible pair: home[i, j] are goals of i at home against j."""
    pairs = [(h, a) for h in teams for a in teams]
    rows = [row for h, a in pairs for row in pair_features(state, h, a)]
    mean = predict_goals(model, pd.DataFrame(rows, columns=FEATURES)).reshape(len(teams), len(teams), 2)
    return mean[:, :, 0], mean[:, :, 1]


def play(home_team, away_team, goals, rng, length=1):
    """Random goals of one match in every simulation, teams are arrays of numbers."""
    home, away = goals
    return (rng.poisson(home[home_team, away_team] * length),
            rng.poisson(away[home_team, away_team] * length))


def make_tables(league, goals, teams, rng):
    """Play the missing league matches. Returns the order of the teams and their points in every simulation.

    order[s, 0] is the first team in simulation s. Teams are numbers, 0 to 35.
    """
    number = {team: i for i, team in enumerate(teams)}
    points, diff, scored, away_scored, wins = np.zeros((5, SIMS, len(teams)))
    for m in league.itertuples():
        if pd.isna(m.home_goals):
            home_goals, away_goals = play(np.full(SIMS, number[m.home]), np.full(SIMS, number[m.away]), goals, rng)
        else:
            home_goals, away_goals = np.full(SIMS, m.home_goals), np.full(SIMS, m.away_goals)
        for team, own, other in [(number[m.home], home_goals, away_goals),
                                 (number[m.away], away_goals, home_goals)]:
            points[:, team] += np.where(own > other, 3, np.where(own == other, 1, 0))
            diff[:, team] += own - other
            scored[:, team] += own
            wins[:, team] += own > other
        away_scored[:, number[m.away]] += away_goals
    # UEFA rules: points, goal difference, goals, away goals, wins. The rest is random here.
    # lexsort sorts by the LAST key first, minus = from the biggest
    luck = rng.random(points.shape)
    return np.lexsort((luck, -wins, -away_scored, -scored, -diff, -points), axis=1), points


def play_tie(first_home, second_home, goals, rng):
    """Two matches, then extra time, then penalties (50-50). Returns the winners."""
    b1, a1 = play(first_home, second_home, goals, rng)
    a2, b2 = play(second_home, first_home, goals, rng)
    a_extra, b_extra = play(second_home, first_home, goals, rng, length=1 / 3)     # 30 of 90 minutes
    total = (a1 + a2) - (b1 + b2)
    total = np.where(total != 0, total, a_extra - b_extra)
    total = np.where(total != 0, total, rng.choice([-1, 1], len(total)))
    return np.where(total > 0, second_home, first_home)


def play_final(one, two, goals, rng):
    """One match on a neutral field = average of the home and the away match."""
    home, away = goals
    mean_one = (home[one, two] + away[two, one]) / 2
    mean_two = (home[two, one] + away[one, two]) / 2
    total = rng.poisson(mean_one) - rng.poisson(mean_two)
    extra = rng.poisson(mean_one / 3) - rng.poisson(mean_two / 3)
    total = np.where(total != 0, total, extra)
    total = np.where(total != 0, total, rng.choice([-1, 1], len(total)))
    return np.where(total > 0, one, two)


def draw(order, place, rng):
    """Places like 9 and 10 are drawn: one goes to the left half of the bracket, one to the right."""
    swap = rng.random(len(order)) < 0.5
    a, b = order[:, place - 1], order[:, place]
    return np.where(swap, b, a), np.where(swap, a, b)


def play_knockout(order, goals, rng):
    """The bracket is fixed by the places in the table. Returns {round: teams in this round}."""
    reached = {"top 8": order[:, :8], "top 24": order[:, :24]}
    last16, quarter = [[], []], [[], []]
    for top, seeded, unseeded in PARTS:
        tops, seeds, others = (draw(order, p, rng) for p in (top, seeded, unseeded))
        for half in (0, 1):
            playoff = play_tie(others[half], seeds[half], goals, rng)
            last16[half] += [tops[half], playoff]
            quarter[half].append(play_tie(playoff, tops[half], goals, rng))
    # quarter-finals: places 1-2 against 7-8 and 3-4 against 5-6
    semi = [[play_tie(q[1], q[0], goals, rng), play_tie(q[3], q[2], goals, rng)] for q in quarter]
    final = [play_tie(s[1], s[0], goals, rng) for s in semi]
    winner = play_final(final[0], final[1], goals, rng)
    reached["last 16"] = np.column_stack(last16[0] + last16[1])
    reached["quarter"] = np.column_stack(quarter[0] + quarter[1])
    reached["semi"] = np.column_stack(semi[0] + semi[1])
    reached["final"] = np.column_stack(final)
    reached["winner"] = winner.reshape(-1, 1)
    return reached


def train_before(matches, season):
    """A random forest that predicts the goals of a team in a match. It learns only from matches
    before this season, so it is the same for every round."""
    rows, _ = build_rows(matches)
    rows = rows[(rows["match_date"] >= FIRST_TRAIN_DAY) & (rows["match_date"] < f"{season[:4]}-07-01")]
    model = RandomForestRegressor(200, max_depth=8, min_samples_leaf=50, n_jobs=4, random_state=1)
    return model.fit(rows[FEATURES], rows["goals"])


def simulate(matches, season, model, seed=1):
    """Chance of every team for every round. Matches without goals are simulated."""
    rng = np.random.default_rng(seed)
    _, state = build_rows(matches)
    league = matches[(matches["competition"] == "uefa.champions") & (matches["season"] == season)
                     & (matches["stage"] == "league-phase")]
    teams = sorted(set(league["home"]))
    goals = goals_table(model, state, teams)

    order, points = make_tables(league, goals, teams, rng)
    reached = play_knockout(order, goals, rng)
    result = pd.DataFrame({"place": (order.argsort(axis=1) + 1).mean(axis=0),
                           "expected_points": points.mean(axis=0)}, index=teams)
    for name in ROUNDS:
        result[name] = np.bincount(reached[name].ravel(), minlength=len(teams)) / SIMS
    return result.sort_values("place"), goals_table(model, state, list(result.sort_values("place").index))


def pair_chances(goals, rng, final=False):
    """chance[a][b] = chance that a beats b, teams are expected places 0-23.

    In two matches a plays the second one at home.
    """
    chance = np.zeros((24, 24))
    for a in range(24):
        for b in range(24):
            if a == b or (final and a > b):
                continue
            one, two = np.full(SIMS, a), np.full(SIMS, b)
            winners = play_final(one, two, goals, rng) if final else play_tie(two, one, goals, rng)
            chance[a, b] = (winners == a).mean()
            if final:
                chance[b, a] = 1 - chance[a, b]
    return chance.tolist()


def bracket_data(result, goals):
    """Bracket if every team finishes the league phase as expected. The website lets you pick winners."""
    rng = np.random.default_rng(1)
    playoff, top = [], []
    for half in (0, 1):
        for place, seeded, unseeded in PARTS:
            playoff.append((seeded - 1 + half, unseeded - 1 + half))
            top.append(place - 1 + half)
    return {"teams": list(result.index[:24]), "playoff": playoff, "top": top,
            "tie": pair_chances(goals, rng), "final": pair_chances(goals, rng, final=True)}
