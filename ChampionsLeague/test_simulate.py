"""Run: pytest"""
from collections import defaultdict

import numpy as np
import pandas as pd

from features import FEATURES, Team, build_rows, read_matches, update
from predict import known_after
from simulate import SEASON, bracket_data, simulate, train_before
from teams import SEASON_START, champions, standings, team_tables


SEASONS = ["2024-25", "2025-26"]     # the finished seasons with this format


def test_features_have_no_leakage():
    """If results of one day change, features of that day stay the same and later ones do not."""
    matches = read_matches()
    matches = matches[matches["match_date"] >= "2025-07-01"].reset_index(drop=True)
    day = champions(matches, "2025-26")["match_date"].iloc[50]
    changed = matches.copy()
    changed.loc[changed["match_date"] == day, "home_goals"] += 5
    before, after = build_rows(matches)[0], build_rows(changed)[0]
    until = before["match_date"] <= day
    pd.testing.assert_frame_equal(before.loc[until, FEATURES], after.loc[until, FEATURES])
    assert not before.loc[~until, FEATURES].equals(after.loc[~until, FEATURES])


def test_old_prediction_does_not_know_the_future():
    """Later results must not be in the data. Round 0 is the prediction from the start of the season."""
    matches = read_matches()
    for season, rounds in [(SEASONS[-1], 6), (SEASON, 0)]:
        known = known_after(matches, season, rounds)
        played = known.dropna(subset=["home_goals"])
        assert len(champions(played, season)) == rounds * 18
        changed = matches.copy()
        later = changed["match_date"] > played["match_date"].max()
        changed.loc[later & changed["home_goals"].notna(), ["home_goals", "winner"]] = [9, "nobody"]
        pd.testing.assert_frame_equal(known, known_after(changed, season, rounds))


def test_attack_coefficient():
    """3 goals against a team that usually allows the normal 1.4 is an attack of 3 / 1.4."""
    state = defaultdict(Team)
    update(state, "A", "B", 3, 0, neutral=False)
    assert np.isclose(state["A"].attack[0], 3 / 1.4)
    assert state["A"].defence[0] == 0
    assert state["A"].elo > 1500 > state["B"].elo


def test_bracket_is_like_the_real_one():
    """Places in the table that met in the last two seasons must be allowed by my bracket."""
    playoff = [({9, 10}, {23, 24}), ({11, 12}, {21, 22}), ({13, 14}, {19, 20}), ({15, 16}, {17, 18})]
    last16 = [({1, 2}, {15, 16, 17, 18}), ({3, 4}, {13, 14, 19, 20}),
              ({5, 6}, {11, 12, 21, 22}), ({7, 8}, {9, 10, 23, 24})]
    quarter = [({1, 2, 15, 16, 17, 18}, {7, 8, 9, 10, 23, 24}),
               ({3, 4, 13, 14, 19, 20}, {5, 6, 11, 12, 21, 22})]
    stages = {"knockout-round-playoffs": playoff, "round-of-16": last16, "quarterfinals": quarter}
    matches = read_matches()
    for season in SEASONS:
        place = {team: i + 1 for i, team in enumerate(standings(matches, season)["team"])}
        for stage, allowed in stages.items():
            games = champions(matches, season)
            games = games[games["stage"] == stage]
            assert len(games) > 0
            for m in games.itertuples():
                pair = place[m.home], place[m.away]
                assert any((pair[0] in a and pair[1] in b) or (pair[1] in a and pair[0] in b)
                           for a, b in allowed), (season, stage, m.home, m.away, pair)


def test_chances_add_up():
    matches = read_matches()
    result, _ = simulate(known_after(matches, SEASONS[0], 0), SEASONS[0], train_before(matches, SEASONS[0]))
    for name, teams in [("top 8", 8), ("top 24", 24), ("last 16", 16), ("final", 2), ("winner", 1)]:
        assert np.isclose(result[name].sum(), teams)


def test_standings():
    """A win gives 3 points together and a draw gives 2."""
    matches = read_matches()
    table = standings(matches, SEASONS[-1])
    assert len(table) == 36 and (table["played"] == 8).all()
    assert table["points"].sum() == 3 * table["wins"].sum() + table["draws"].sum()
    assert table["wins"].sum() == table["losses"].sum()
    assert table["points"].is_monotonic_decreasing


def test_same_period_for_every_team():
    """Norway plays from spring to winter, its matches before July must not be counted."""
    matches = read_matches()
    early = (matches["competition"] == "nor.1") & (matches["match_date"] < SEASON_START)
    assert early.any()
    a = team_tables(matches)["national"].set_index("team")["played"]
    b = team_tables(matches[~early])["national"].set_index("team")["played"]
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


def test_bracket():
    """Every team of the top 24 is in the bracket once, and place 1 can meet place 2 only in the final."""
    result = pd.DataFrame(index=[f"team {i}" for i in range(36)])
    goals = np.full((36, 36), 1.4), np.full((36, 36), 1.1)
    data = bracket_data(result, goals)
    assert sorted([t for pair in data["playoff"] for t in pair] + data["top"]) == list(range(24))
    assert data["top"].index(0) < 4 <= data["top"].index(1)     # different halves


def test_elo_changes_add_up():
    """Elo of a team is 1500 plus everything it won and lost."""
    matches = read_matches()
    rows, state = build_rows(matches)
    total = rows.groupby("team")["elo_change"].sum()
    for team in ["Barcelona", "Viking FK", "Slavia Prague"]:
        assert np.isclose(state[team].elo, 1500 + total[team])
