"""Prepare everything the website needs for today and save it to nba-app/today.pkl.

Training takes about half a minute. It is done here once, so the website starts fast.
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nba-players"))
import pandas as pd

import total_model
from features import ELO_HOME, GAME_FEATURES, read_db
from game_model import expected_margin
from simulation import predict_game
from season import predict_all
from predict_games import predict_today, save_predictions
from player_bets import player_lines, predict_players, top_bets
from results import save_picks
from team_bets import game_bets, head_to_head
from with_without import load_season

OUT = ROOT / "nba-app" / "today.pkl"
FACTORS = {"elo_diff": "Team strength (Elo)", "margin_diff": "Last 10 games",
           "rest_diff": "Rest", "missing_diff": "Missing players"}


def factors(model, row):
    """How much every feature moves the home win chance, compared with two equal teams."""
    prob = model.predict_proba(row[GAME_FEATURES])[0, 1]
    no_home = row[GAME_FEATURES].copy()
    no_home["elo_diff"] -= ELO_HOME
    result = [{"name": "Home court", "change": prob - model.predict_proba(no_home)[0, 1]}]
    for feature, name in FACTORS.items():
        equal = row[GAME_FEATURES].copy()
        equal[feature] = ELO_HOME if feature == "elo_diff" else 0
        result.append({"name": name, "change": prob - model.predict_proba(equal)[0, 1]})
    return result


def make_games(today, teams, model, games, box, odds):
    """Returns (cards for the website, all bets on games)"""
    totals = total_model.build_totals(teams)
    is_new = totals.index.str.startswith("next_")
    total, _ = total_model.train_model(totals[~is_new])
    usual = totals[~is_new]["points"].mean()
    cards, bets = [], []
    for i, row in enumerate(today.itertuples()):
        table = today.iloc[[i]]
        g = table.astype(object).where(table.notna(), None).to_dict("records")[0]
        points = total.predict(totals.loc[[row.game_id], total_model.TOTAL_FEATURES])[0]
        p = predict_game(row.prob, points, usual)
        g.update(prob=p["win"], prob_alone=row.prob, home_expected=p["home"], away_expected=p["away"],
                 margin=p["margin"], total_expected=p["total"], usual=usual)
        g["factors"] = factors(model, table)
        g["meetings"] = head_to_head(teams, row.home_team, row.away_team)[
            ["game_date", "is_home", "pts", "opp_pts", "margin"]].iloc[::-1].to_dict("records")
        pairs = game_bets(row, teams, games, box, odds, p)
        g["picks"] = [b for pair in pairs for b in pair if b["pick"]]
        bets += [b for pair in pairs for b in pair]
        cards.append(g)
    return sorted(cards, key=lambda g: g["start_utc"]), bets


def make_players(tables, others):
    """{player_id: {..., "periods": {0: {...}, 1: {...}}}}, tables = points in the game and the 4 quarters,
    others = {"reb": table, "ast": table}"""
    result = {}
    for period, (table, _) in enumerate(tables):
        for p in table.to_dict("records"):
            info = result.setdefault(p["player_id"], {
                "player_id": p["player_id"], "name": p["player_name"], "team": p["team"],
                "opp": p["opp"], "game_id": p["game_id"], "periods": {}})
            if period == 0:
                info.update(minutes=p["exp_min"], last10=p["pts_avg"])
            info["periods"][period] = {"expected": p["expected"]}
    for stat, table in others.items():
        for p in table.itertuples():
            if p.player_id in result:
                result[p.player_id][stat] = p.expected
    return result


def find_top_bets(lines, day):
    """The best player bets of today as a table"""
    if not lines:
        return pd.DataFrame()
    df = pd.DataFrame(lines).rename(columns={"home": "home_team", "away": "away_team", "player": "name"})
    df = df.assign(game_date=day, kind=df["stat"], side="over",
                   odds=[offers.get(f"{line:.1f}") for offers, line in zip(df["offers"], df["line"])])
    # the numbers are not enough: something today must speak for it, and not more against it
    speaks_for = df["reasons"].map(lambda reasons: sum(r["over"] for r in reasons))
    df["good"] &= (speaks_for > 0) & (speaks_for * 2 >= df["reasons"].map(len))
    return top_bets(df)


def save_today(cards, top, day):
    """Our picks are saved before the games, the website compares them with the results later."""
    rows = [{"game_date": day, "home_team": g["home_team"], "away_team": g["away_team"],
             "kind": b["type"], "player_id": 0, "side": b["side"], "line": b["line"],
             "name": b["team"] or b["side"].capitalize(), "odds": b["offer"], "model": b["model"]} for g in cards for b in g["picks"]]
    save_picks(pd.concat([pd.DataFrame(rows), top]), "before")


def main():
    all_games, players, odds, upcoming, injuries = read_db()
    games, box = load_season()
    pool = ProcessPoolExecutor(1)   # the season is simulated at the same time as the player models learn
    season_job = pool.submit(predict_all)
    data = {"date": None, "games": [], "players": {}, "bets": [], "lines": [], "teams": None, "model": None}
    if len(upcoming):
        today, teams, model = predict_today(all_games, players, upcoming, injuries)
        save_predictions(today)
        tables = [predict_players(teams, players, box, injuries, period) for period in range(5)]
        margins = {}
        for g in today.itertuples():
            margins[g.home_team] = expected_margin(g.prob)
            margins[g.away_team] = -margins[g.home_team]
        cache = {}
        lines = player_lines(*tables[0], "pts", teams, games, box, margins, cache)
        others = {}
        for stat in ["reb", "ast"]:
            table, history = predict_players(teams, players, box, injuries, stat=stat)
            others[stat] = table
            lines += player_lines(table, history, stat, teams, games, box, margins, cache)
        cards, bets = make_games(today, teams, model, games, box, odds)
        day = upcoming["game_date"].iloc[0]
        top = find_top_bets(lines, day)
        for g in cards:
            mine = top[top["home_team"] == g["home_team"]] if len(top) else top
            g["top"] = [p.key for p in mine.itertuples()]
        save_today(cards, top, day)
        data.update(date=day, games=cards, players=make_players(tables, others),
                    bets=bets, lines=lines,
                    teams=teams[teams["game_id"].str.startswith("next_")], model=model)
    data.update(season_job.result())
    pool.shutdown()
    with open(OUT, "wb") as f:
        pickle.dump(data, f)
    print(f"saved for the website: {len(data['games'])} games, {len(data['players'])} players, "
          f"{len(data['bets'])} bets on games, {len(data['lines'])} player lines")


if __name__ == "__main__":
    main()
