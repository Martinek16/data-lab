"""Run: pytest nba-model"""
import pandas as pd

from features import build_games, name_key, read_db


def test_names():
    assert name_key("Luka Dončić") == name_key("Luka Doncic")
    assert name_key("Jimmy Butler III") == name_key("Jimmy ButlerIII")
    assert name_key("Terrence Shannon Jr") == name_key("Terrence Shannon Jr.")
    assert name_key("Bobby Portis Jr.") == name_key("Bobby Portis")


def test_no_leakage():
    """If the result of the last day changes, features of that day must not change."""
    games, players, _, _, injuries = read_db()
    games = games[games["season"] == "2023-24"].reset_index(drop=True)
    players = players[players["game_id"].isin(games["game_id"])]
    before, _ = build_games(games, players, injuries)

    last_day = games["game_date"] == games["game_date"].max()
    changed = games.copy()
    changed.loc[last_day, "home_pts"] += 50
    after, _ = build_games(changed, players, injuries)

    cols = ["elo_diff", "margin_diff", "rest_diff", "missing_diff"]
    pd.testing.assert_frame_equal(before[cols], after[cols])
