"""Bets on points, rebounds and assists of players, with the reasons for and against."""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nba-players"))
from features import DB, PLAYER_FEATURES, build_players, name_key, read_player_odds
from player_model import regulars, similar_games, train_model
from simulation import hardest_over
from with_without import (MIN_GAMES, find_player, split_games, team_with_without,
                          teammate_with_without)

STATS = {"pts": "points", "reb": "rebounds", "ast": "assists"}
MIN_LINE = {"pts": 7.5, "reb": 2.5, "ast": 1.5}   # lower lines are not interesting


def today_players(box, teams, injuries):
    """Players who can play today: played lately and not OUT or DOUBTFUL."""
    out = {(r.team, name_key(r.player)) for r in injuries.itertuples()
           if r.status in ("OUT", "DOUBTFUL")}
    new_games = teams[teams["game_id"].str.startswith("next_")]
    current_team = box.groupby("player_id")["team"].last()
    rows = []
    for g in new_games.itertuples():
        last_games = box[box["team"] == g.team]["game_id"].unique()[-5:]
        recent = box[(box["team"] == g.team) & box["game_id"].isin(last_games)]
        for p in recent.drop_duplicates("player_id").itertuples():
            if current_team[p.player_id] == g.team and (g.team, name_key(p.player_name)) not in out:
                rows.append({"game_id": g.game_id, "player_id": p.player_id,
                             "player_name": p.player_name, "team": g.team})
    return pd.DataFrame(rows)


def best_over(similar, values, stat):
    """The best bet for one player: the hardest line with at least a 70 % chance.

    similar = what happened in 1000 similar games, values = what he did this season before this game.
    "good" = he also beat that line in 80 % of his games this season and in 8 of the last 10. In the
    test (player_backtest.py) such bets really won about as often as we said.
    """
    line = hardest_over(similar)
    values = np.asarray(values)
    chance = float((similar > line).mean())
    season, last10 = float((values > line).mean()), float((values[-10:] > line).mean())
    return {"line": line, "model": chance, "strength": (chance + season + last10) / 3,
            "good": bool(len(values) >= 10 and season >= 0.8 and last10 >= 0.8 and chance <= 0.9 and line >= MIN_LINE[stat])}


def top_bets(bets):
    """Up to 5 good bets for every game, one for each player. strength = our chance + how often he did it"""
    good = bets[bets["good"].astype(bool)].sort_values("strength", ascending=False)
    return good.drop_duplicates(["game_date", "player_id"]).groupby(["game_date", "home_team"]).head(5)


def predict_players(teams, players, box, injuries, period=0, stat="pts"):
    """Expected points (or rebounds, assists) today. Returns the table and the history for similar_games."""
    df = build_players(teams, players, period, today_players(box, teams, injuries), stat)
    df = regulars(df, players)
    is_new = df["game_id"].str.startswith("next_")
    model, history = train_model(df[~is_new])
    today = df[is_new].copy()
    today["expected"] = model.predict(today[PLAYER_FEATURES]) if len(today) else 0.0
    if period == 0:
        # best simple guess for minutes: between the last 10 and the last 3 games
        minutes = box.groupby("player_id")["min"]
        today["exp_min"] = [(minutes.get_group(p).tail(10).mean()
                             + minutes.get_group(p).tail(3).mean()) / 2 for p in today["player_id"]]
        lines, _ = read_player_odds()
        lines = lines[lines["stat"] == stat][["game_date", "key", "line", "over_odds", "under_odds"]]
        today["key"] = today["player_name"].map(name_key)
        today = today.merge(lines, on=["game_date", "key"], how="left")
    return today, history


def defense_by_position(games, box, stat="pts"):
    """Points (or rebounds, assists) per game each team allows to guards, forwards and centers.

    Returns {(team, group): (points, difference to the league average, place)}, place 1 = best.
    """
    con = sqlite3.connect(DB, timeout=60)
    positions = dict(con.execute("SELECT player_id, substr(position, 1, 1) FROM players"))
    con.close()
    df = box.assign(group=box["player_id"].map(positions)).merge(
        games[["game_id", "home_team", "away_team"]], on="game_id")
    df["opp"] = df["away_team"].where(df["team"] == df["home_team"], df["home_team"])
    per_game = df.groupby(["opp", "group", "game_id"])[stat].sum()
    table = per_game.groupby(["opp", "group"]).mean().unstack()
    result = {}
    for group in table.columns:
        place = table[group].rank()
        for team in table.index:
            points = table.loc[team, group]
            result[(team, group)] = (points, points - table[group].mean(), int(place[team]))
    return result, positions


def missing_split(games, box, team, name, cache):
    """Games of the team with and without a missing player, None if he did not play this season."""
    if (team, name) not in cache:
        found = find_player(box, name)
        cache[team, name] = split_games(games, box, found[0], team) if found else None
    return cache[team, name]


def player_splits(p, stat, games, box, teams, cache):
    """Exact numbers behind the reasons: [{name, values, minutes}], one value for every game"""
    mine = box[box["player_id"] == p.player_id].merge(games[["game_id", "home_team", "away_team"]], on="game_id")
    at_home = mine["home_team"] == mine["team"]
    is_home = p.game_id == f"next_{p.team}"
    opp = mine["away_team"].where(at_home, mine["home_team"])
    rows = [("Season", mine), ("Last 10", mine.tail(10)), ("Last 5", mine.tail(5)),
            ("Home" if is_home else "Away", mine[at_home == is_home]), (f"Against {p.opp}", mine[opp == p.opp])]
    row = teams[(teams["game_id"] == p.game_id) & (teams["team"] == p.team)].iloc[0]
    for missing in row["missing_names"]:
        split = missing_split(games, box, p.team, missing, cache)
        if split is not None:
            rows.append((f"Without {missing}", mine[mine["game_id"].isin(split[~split["played"]]["game_id"])]))
    return [{"name": name, "values": [int(x) for x in df[stat]], "minutes": [round(float(x)) for x in df["min"]]}
            for name, df in rows if len(df)]


def matchup_table(games, box):
    """Per game this season for every team: what it allows, how fast it plays, and the place in the league (1 = most)"""
    own = box.groupby(["game_id", "team"], as_index=False)[["pts", "reb", "ast", "fga", "fta", "oreb", "tov"]].sum()
    own["pace"] = own["fga"] + 0.44 * own["fta"] - own["oreb"] + own["tov"]   # possessions, the usual formula
    both = own.merge(own, on="game_id", suffixes=("", "_allowed"))
    both = both[both["team"] != both["team_allowed"]]
    table = both.groupby("team")[["pts_allowed", "reb_allowed", "ast_allowed", "pace"]].mean()
    return table.join(table.rank(ascending=False).astype(int), rsuffix="_place")


def ranked(place, word):
    """(1, "most") -> "the most", (22, "most") -> "22nd most" (only for places up to 30)"""
    if place == 1:
        return f"the {word}"
    return f"{place}{'th' if 11 <= place <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(place % 10, 'th')} {word}"


def player_reasons(p, stat, margin, matchups, games, box, teams, cache):
    """Why more or less than usual today? [{text, over}], the most important first.

    margin = how much we expect his team to win by
    """
    reasons = []
    name = STATS[stat]
    mine = box[box["player_id"] == p.player_id]
    usual = mine[stat].mean()
    enough = max(usual * 0.1, 0.3)   # smaller differences are not a reason
    row = teams[(teams["game_id"] == p.game_id) & (teams["team"] == p.team)].iloc[0]
    opponent = teams[(teams["game_id"] == p.game_id) & (teams["team"] == p.opp)].iloc[0]

    def add(text, over):
        reasons.append({"text": text, "over": bool(over)})

    # teammates who are out: what did he do in the games without them?
    for missing in row["missing_names"]:
        split = missing_split(games, box, p.team, missing, cache)
        table = teammate_with_without(split, box, p.player_id) if split is not None else []
        if len(table) == 2 and table["games"].min() >= MIN_GAMES:
            without, with_him = table.loc["without him"], table.loc["with him"]
            if abs(without[stat] - with_him[stat]) >= enough:
                more = without[stat] > with_him[stat]
                text = (f"{missing} is out. Without him he has {without[stat]:.1f} {name}, with him {with_him[stat]:.1f} "
                        f"({without['games']:.0f} games without)")
                if more and stat == "pts" and without["fga"] - with_him["fga"] >= 1:
                    text += f", because he shoots {without['fga'] - with_him['fga']:.0f} times more"
                elif more and without["min"] - with_him["min"] >= 2:
                    text += f", because he plays {without['min'] - with_him['min']:.0f} minutes more"
                add(text, more)
        elif len(table) == 2 and table.loc["without him", "games"] < MIN_GAMES:
            found = find_player(box, missing)
            his = box[box["player_id"] == found[0]][stat].mean()
            if his >= {"pts": 15, "reb": 7, "ast": 5}[stat]:
                add(f"{missing} is out and somebody has to replace his {his:.0f} {name} per game", True)

    # the opponent
    team = matchups.loc[p.opp]
    allowed, place = team[stat + "_allowed"], int(team[stat + "_allowed_place"])
    texts = {"pts": ("has a weak defense", "has a strong defense"),
             "reb": ("lets others get many rebounds", "is strong on the boards"),
             "ast": ("allows many assists", "allows few assists")}[stat]
    if place <= 10:
        add(f"{p.opp} {texts[0]}: {allowed:.1f} {name} allowed per game, {ranked(place, 'most')} in the league", True)
    elif place >= 21:
        add(f"{p.opp} {texts[1]}: {allowed:.1f} {name} allowed per game, {ranked(31 - place, 'fewest')} in the league", False)
    for missing in opponent["missing_names"]:
        split = missing_split(games, box, p.opp, missing, cache)
        if split is None:
            continue
        table = team_with_without(split)
        if stat == "reb":
            his = box[box["player_id"] == find_player(box, missing)[0]]["reb"].mean()
            if his >= 7:
                add(f"{missing}, who gets {his:.0f} rebounds per game for {p.opp}, is out", True)
        elif stat == "pts" and len(table) == 2 and table["games"].min() >= MIN_GAMES:
            more = table.loc["without him", "allowed"] - table.loc["with him", "allowed"]
            if abs(more) >= 3:
                add(f"{p.opp} plays without {missing} and allows {abs(more):.0f} points {'more' if more > 0 else 'less'} "
                    f"without him ({table.loc['without him', 'games']:.0f} games)", more > 0)

    # his role and form
    minutes, lately = mine["min"].mean(), mine["min"].tail(5).mean()
    if abs(lately - minutes) >= 2.5:
        add(f"he plays {'more' if lately > minutes else 'less'} lately: {lately:.0f} minutes in the last 5 games, "
            f"{minutes:.0f} in the season", lately > minutes)
    form = mine[stat].tail(5).mean()
    if abs(form - usual) >= max(usual * 0.15, 0.5):
        add(f"he is in {'good' if form > usual else 'bad'} form: {form:.1f} {name} in the last 5 games, "
            f"{usual:.1f} in the season", form > usual)
    before = mine.merge(games[["game_id", "home_team", "away_team"]], on="game_id")
    before = before[(before["home_team"] == p.opp) | (before["away_team"] == p.opp)]
    if len(before) and abs(before[stat].mean() - usual) >= enough:
        add(f"he already had {' and '.join(str(int(x)) for x in before[stat])} {name} against {p.opp} this season, his average is {usual:.1f}",
            before[stat].mean() > usual)

    # the game
    fast = int(team["pace_place"])
    if fast <= 8 or fast >= 23:
        add(f"{p.opp} plays {'fast' if fast <= 8 else 'slowly'} ({team['pace']:.0f} attacks per game, "
            f"{ranked(fast, 'most') if fast <= 8 else ranked(31 - fast, 'fewest')}), so there are "
            f"{'more' if fast <= 8 else 'fewer'} chances for everybody", fast <= 8)
    if opponent["rest"] == 1 and row["rest"] != 1:
        add(f"{p.opp} played yesterday and is tired", True)
    if row["rest"] == 1:
        add(f"{p.team} played yesterday, he can be tired or play less", False)
    if abs(margin) >= 9 and minutes >= 28:
        add(f"we expect {p.team if margin > 0 else p.opp} to win by {abs(margin):.0f}, "
            "in such games the best players often sit at the end", False)
    return reasons


def player_lines(today, history, stat, teams, games, box, margins, cache):
    """Everything the website needs for one stat: one dictionary for every player.

    Only players with a bookmaker line, because then we know that he is expected to play.
    margins = {team: how much we expect it to win by}, cache = empty dictionary, the same one for all stats
    """
    _, other = read_player_odds()
    other = other[other["stat"] == stat]
    matchups = matchup_table(games, box)
    result = []
    for p in today.dropna(subset=["line", "over_odds"]).itertuples():
        home = p.game_id.removeprefix("next_")
        similar = similar_games(p.expected, history)
        splits = player_splits(p, stat, games, box, teams, cache)
        chances = {x + 0.5: float((similar > x).mean()) for x in range(int(similar.max()) + 1)}
        offers = {f"{o.line:.1f}": o.over_odds for o in other[other["key"] == p.key].itertuples()}
        offers[f"{p.line:.1f}"] = p.over_odds
        result.append({
            "key": f"{p.player_id}-{stat}", "player_id": p.player_id, "player": p.player_name,
            "team": p.team, "home": home, "away": p.opp if p.team == home else p.team, "stat": stat,
            "game": f"{p.opp} @ {home}" if p.team == home else f"{p.team} @ {home}",
            "expected": round(float(p.expected), 1), "minutes": round(p.exp_min),
            "chances": {f"{x:.1f}": round(c, 3) for x, c in chances.items() if 0.05 <= c <= 0.97},
            "offers": offers, "splits": splits,
            "reasons": player_reasons(p, stat, margins[p.team], matchups, games, box, teams, cache),
            **best_over(similar, splits[0]["values"], stat)})
        result[-1]["chances"][f"{result[-1]['line']:.1f}"] = round(result[-1]["model"], 3)
    return result
