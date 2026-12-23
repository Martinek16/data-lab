"""How strong is a team before a match? Only results are used: goals, opponent, home or away."""
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parent / "cl.db"
LAST = 20            # averages use the last 20 matches
NORMAL = 1.4         # goals of an average team in an average match
ELO_K = 20
ELO_HOME = 60        # home advantage in Elo points

# one row = one team in one match, the model predicts its goals
FEATURES = ["elo_diff",             # difference in strength, home advantage included
            "is_home",
            "attack",               # 1.5 = scores 50 % more than its opponents usually allow
            "opp_defence",          # 0.7 = opponent allows 30 % less than its opponents usually score
            "scored_here",          # goals per match of the team at home (or away)
            "opp_allowed_here"]     # goals the opponent allows per match away (or at home)


class Team:
    """Everything I know about a team until now."""

    def __init__(self):
        self.elo = 1500.0
        self.scored, self.allowed = [], []
        self.attack, self.defence = [], []
        self.scored_at = {True: [], False: []}      # True = at home
        self.allowed_at = {True: [], False: []}


def average(values, normal):
    """Average of the last matches. 3 normal matches are added, so 1 match does not decide everything."""
    last = values[-LAST:]
    return (sum(last) + 3 * normal) / (len(last) + 3)


def read_matches():
    con = sqlite3.connect(DB)
    matches = pd.read_sql("SELECT * FROM matches ORDER BY match_date, match_id", con)
    con.close()
    return matches


def pair_features(state, home, away, neutral=False):
    """Features for both teams: [home row, away row]."""
    diff = state[home].elo - state[away].elo + (0 if neutral else ELO_HOME)
    rows = []
    for team, opp, is_home, elo_diff in [(state[home], state[away], True, diff),
                                         (state[away], state[home], False, -diff)]:
        rows.append([elo_diff, int(is_home), average(team.attack, 1), average(opp.defence, 1),
                     average(team.scored_at[is_home], NORMAL), average(opp.allowed_at[not is_home], NORMAL)])
    return rows


def update(state, home, away, home_goals, away_goals, neutral):
    """Add a finished match to both teams."""
    h, a = state[home], state[away]
    margin = home_goals - away_goals
    result = 0.5 if margin == 0 else float(margin > 0)
    expected = 1 / (1 + 10 ** (-(h.elo - a.elo + (0 if neutral else ELO_HOME)) / 400))
    change = ELO_K * max(abs(margin), 1) ** 0.5 * (result - expected)    # big wins count more
    h.elo += change
    a.elo -= change

    # what both teams usually do, from the matches before this one
    usual = {id(t): (average(t.scored, NORMAL), average(t.allowed, NORMAL)) for t in (h, a)}
    for team, opp, goals, allowed, is_home in [(h, a, home_goals, away_goals, True),
                                               (a, h, away_goals, home_goals, False)]:
        opp_scores, opp_allows = usual[id(opp)]
        team.attack.append(goals / opp_allows)
        team.defence.append(allowed / opp_scores)
        team.scored.append(goals)
        team.allowed.append(allowed)
        team.scored_at[is_home].append(goals)
        team.allowed_at[is_home].append(allowed)


def build_rows(matches):
    """Two rows per finished match, features are taken BEFORE the match is added.

    The last four columns are the result of the match itself, so they are NOT features.
    Also returns the state of all teams after the last match.
    """
    state = defaultdict(Team)
    rows = []
    for m in matches.itertuples():
        if np.isnan(m.home_goals):
            continue
        neutral = m.stage == "final"
        pair = pair_features(state, m.home, m.away, neutral)
        elo_before = state[m.home].elo
        update(state, m.home, m.away, m.home_goals, m.away_goals, neutral)
        change = state[m.home].elo - elo_before     # the other team loses the same
        for team, features, goals, allowed in [(m.home, pair[0], m.home_goals, m.away_goals),
                                               (m.away, pair[1], m.away_goals, m.home_goals)]:
            rows.append([m.match_id, m.competition, m.season, m.match_date, team, *features, goals,
                         allowed, state[team].attack[-1], state[team].defence[-1],
                         change if team == m.home else -change])
    return pd.DataFrame(rows, columns=["match_id", "competition", "season", "match_date", "team",
                                       *FEATURES, "goals", "allowed", "match_attack", "match_defence",
                                       "elo_change"]), state
