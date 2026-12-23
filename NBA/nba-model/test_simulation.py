"""Winner, spread and total must agree with each other."""
import pytest

from simulation import SAFE, predict_game


@pytest.mark.parametrize("prob", [0.15, 0.48, 0.55, 0.9])
def test_same_story(prob):
    g = predict_game(prob, points=231, usual=228)
    assert abs(g["home"] - g["away"] - g["margin"]) < 0.01
    assert (g["win"] > 0.5) == (g["margin"] > 0) == (g["winner"] == "home")
    assert g["total_side"] == "over" and g["over_line"][0] < g["total"] < g["under_line"][0]
    assert g["home_line"][0] > -g["margin"] and g["away_line"][0] > g["margin"]   # easier than our expected margin
    for side in ["home", "away", "over", "under"]:
        assert SAFE <= g[side + "_line"][1] < SAFE + 0.04


def test_under():
    assert predict_game(0.5, points=221, usual=228)["total_side"] == "under"
