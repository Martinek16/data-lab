"""Calculate everything the website shows and save it to predictions.json.

One simulation for the start of the season and one after every round, each knows only
the results until then. Run it after load_matches.py, the website only reads the file.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from features import FEATURES, build_rows, pair_features, read_matches
from simulate import bracket_data, predict_goals, simulate, train_before
from teams import SEASON, champions, standings, team_tables

FILE = Path(__file__).resolve().parent / "predictions.json"
MATCHES_PER_ROUND = 18


def known_after(matches, season, rounds):
    """What we would know after this many rounds of the league phase, the rest has no result."""
    league = champions(matches, season)
    league = league[league["stage"] == "league-phase"]
    played = league.iloc[:rounds * MATCHES_PER_ROUND]
    if rounds == 0:
        before = matches[matches["match_date"] < league["match_date"].min()]
    else:
        before = matches[matches["match_date"] <= played["match_date"].max()]
    future = league.iloc[rounds * MATCHES_PER_ROUND:].copy()
    future[["home_goals", "away_goals"]] = np.nan
    future["winner"] = None
    return pd.concat([before, future], ignore_index=True)


def result_chances(home_mean, away_mean):
    """Chances of home win, draw and away win from the expected goals of both teams."""
    goals = np.arange(15)
    score = poisson.pmf(goals, home_mean[:, None])[:, :, None] * poisson.pmf(goals, away_mean[:, None])[:, None, :]
    home = np.tril(score, -1).sum(axis=(1, 2))
    draw = np.trace(score, axis1=1, axis2=2)
    chances = np.column_stack([home, draw, 1 - home - draw])
    return chances


def zone(place):
    """What a place in the league phase means."""
    return "Top 8" if place <= 8 else "Play-off" if place <= 24 else "Out"


def make_table(result, real):
    """Simulation result with the real place of every team until now next to it."""
    table = result.reset_index(names="team")
    table["predicted"] = table.index + 1
    table = table.merge(real[["team", "place", "points"]], on="team", suffixes=("_avg", ""))
    table["zone"] = table["predicted"].map(zone)
    rows = table.to_dict("records")
    return rows


def score(start, then):
    """How much of the prediction from before the season is true in the table after a round."""
    pairs = [(t["predicted"], then.at[t["team"], "place"]) for t in start]
    return {"top8": sum(predicted <= 8 and place <= 8 for predicted, place in pairs),
            "top24": sum(predicted <= 24 and place <= 24 for predicted, place in pairs),
            "error": sum(abs(predicted - place) for predicted, place in pairs) / len(pairs)}


def compare_with_reality(start, now):
    """The prediction from the start of the season next to the real table."""
    after = {t["team"]: t for t in now}
    rows = [{"team": t["team"], "predicted": t["predicted"], "place": t["place"], "points": t["points"],
             "difference": t["predicted"] - t["place"],
             "zone_start": t["zone"], "zone_now": zone(t["place"]),
             "top8_start": t["top 8"], "top8_now": after[t["team"]]["top 8"],
             "winner_start": t["winner"], "winner_now": after[t["team"]]["winner"]} for t in start]
    return sorted(rows, key=lambda r: r["place"])


def round_matches(matches, model, number):
    """The matches of one round, with the chances calculated before the round."""
    league = champions(matches, SEASON)
    games = league[league["stage"] == "league-phase"].iloc[(number - 1) * MATCHES_PER_ROUND:number * MATCHES_PER_ROUND]
    _, state = build_rows(known_after(matches, SEASON, number - 1))
    rows = [row for m in games.itertuples() for row in pair_features(state, m.home, m.away)]
    mean = predict_goals(model, pd.DataFrame(rows, columns=FEATURES))
    result = []
    for m, chances in zip(games.itertuples(), result_chances(mean[::2], mean[1::2])):
        real = 0 if m.home_goals > m.away_goals else 1 if m.home_goals == m.away_goals else 2
        result.append({"home": m.home, "away": m.away, "score": f"{m.home_goals:.0f} - {m.away_goals:.0f}",
                       "chances": chances.tolist(), "real": real, "right": int(chances.argmax()) == real})
    return result


def main():
    matches = read_matches()
    season = champions(matches, SEASON)
    league = season[season["stage"] == "league-phase"]
    real = standings(matches, SEASON)
    model = train_before(matches, SEASON)
    done = int(real["played"].min())      # finished rounds

    tables, brackets, rounds, history = [], {}, [], []
    for number in range(done + 1):
        print(f"simulating after round {number}...", flush=True)
        # the last one is "now": it also knows the national matches after the last round
        data = matches if number == done else known_after(matches, SEASON, number)
        result, goals = simulate(data, SEASON, model)
        tables.append(make_table(result, real))
        then = standings(data, SEASON).set_index("team")      # real table after this round
        history.append({t["team"]: {"zone": t["zone"], "expected": t["expected_points"],
                                    "place": then.at[t["team"], "place"], "points": then.at[t["team"], "points"],
                                    "winner": t["winner"], "top8": t["top 8"]} for t in tables[-1]})
        if number in (0, done):
            brackets["start" if number == 0 else "now"] = bracket_data(result, goals)
        if number:
            rounds.append({"number": number, **score(tables[0], then),
                           "favourite": max(tables[-1], key=lambda t: t["winner"])["team"],
                           "matches": round_matches(matches, model, number)})

    teams = team_tables(matches)
    played = int(league["home_goals"].notna().sum())
    data = {
        "info": {"season": SEASON, "played": played, "total": len(league),
                 "rounds": done, "knockout": bool((season["stage"] != "league-phase").any())},
        "views": {"now": {"table": tables[-1], "bracket": brackets["now"]},
                  "start": {"table": tables[0], "bracket": brackets["start"]}},
        "compared": compare_with_reality(tables[0], tables[-1]),
        "rounds": rounds,
        "history": history,      # every team after each round
        "teams": {games: table.to_dict("records") for games, table in teams.items()},
        "no_league": list(teams["national"].query("played == 0")["team"]),
    }
    FILE.write_text(json.dumps(data, default=lambda x: x.item()), encoding="utf-8")
    print(f"saved {FILE.name}")


if __name__ == "__main__":
    main()
